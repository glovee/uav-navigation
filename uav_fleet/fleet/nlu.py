"""Разбор русских команд (текст или результат распознавания речи) без внешних моделей.

parse(text, fleet) -> Parsed: намерение, адресаты (uid), цель полёта, переопределения параметров, имя/группа.
Правила, а не нейросеть: поведение предсказуемо и работает офлайн. Для свободной речи сюда можно поставить LLM
(см. README_fleet.md): она должна возвращать ту же структуру Parsed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .registry import Fleet, default_name, stem_eq

_UNITS = {"ноль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
          "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
          "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
          "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
          "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200,
          "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
          "девятьсот": 900}


def words_to_numbers(text: str) -> str:
    """«дрон сто двадцать три» -> «дрон 123» (распознавание речи иногда выдаёт числа словами)."""
    out, total, cur, active, last_cat = [], 0, 0, False, 4

    def flush():
        nonlocal total, cur, active, last_cat
        last_cat = 4
        if active:
            out.append(str(total + cur))
        total, cur, active = 0, 0, False

    for tok in text.split():
        w = tok.strip(",.;:!?").lower().replace("ё", "е")
        if w in _UNITS:
            v = _UNITS[w]
            cat = 3 if v >= 100 else 2 if v >= 10 else 1  # сотни > десятки > единицы: внутри числа порядок убывает
            if active and cat >= last_cat:
                flush()
            cur += v
            active, last_cat = True, cat
        elif w.startswith("тысяч") and active:
            total += max(cur, 1) * 1000
            cur, last_cat = 0, 4
        elif w == "минус":
            flush()
            out.append("-")
        else:
            flush()
            out.append(tok)
    flush()
    return re.sub(r"-\s+(?=\d)", "-", " ".join(out))


@dataclass
class Parsed:
    intent: str = "unknown"
    text: str = ""
    uids: list = field(default_factory=list)  # адресаты (дроны)
    group: str | None = None  # имя группы (существующей или нового названия)
    groups: list = field(default_factory=list)  # все названные существующие группы (адресаты нескольких групп)
    unknown_groups: list = field(default_factory=list)  # названные группы, которых нет (для адресатов)
    ref_group: bool = False  # «эту группу», «её»: имеется в виду группа, о которой шла речь в диалоге
    group_exists: bool = False
    group_members: list = field(default_factory=list)  # uid участников существующей группы
    name: str | None = None  # новое имя дрона
    goal: tuple | None = None  # (x, y)
    rel_goal: bool = False  # goal - смещение от текущего положения («на север 300 метров»), а не точка карты
    overrides: dict = field(default_factory=dict)  # поля SimConfig
    choice: int | None = None  # номер варианта в диалоге
    all_fleet: bool = False
    unknown_refs: list = field(default_factory=list)  # номера, которых нет в реестре
    go_home: bool = False  # «вернись домой»: цель - площадка дрона
    reply: str | None = None  # ответ модели на вопрос (intent chat)


_NUM = r"-?\d+(?:\.\d+)?"
# слова, которые после слова «группа» не могут быть названием («создай группу из дронов…»)
_NOT_NAMES = {"из", "для", "с", "со", "в", "во", "на", "и", "по", "под", "дрон", "дрона", "дроны", "дронов", "дронам",
              "все", "всех", "всем", "эту", "эта", "этой", "этих", "этот", "её", "ее", "их", "его", "текущую", "нашу",
              "новую", "новая", "моя", "мою", "потом", "тогда", "сейчас", "пожалуйста"}
_LIST = r"\d+(?:\s*-\s*\d+)?(?:\s*(?:,|и)\s*\d+(?:\s*-\s*\d+)?)*"
# для множественного числа («дронов 5 6 7», «из 20-22»): номера можно перечислять и через пробел (только 1..100)
_LIST_SP = r"\d+(?:\s*-\s*\d+)?(?:(?:\s*,\s*|\s+и\s+|\s+)(?:[1-9]\d?|100)(?!\d)(?:\s*-\s*(?:[1-9]\d?|100)(?!\d))?)*"
_PLURAL = r"(?:дроны|дронов|дронам|дронами|борты|бортов|бортам)"


def _expand_list(s: str) -> list[int]:
    res = []
    for part in re.split(r"\s*(?:,|и)\s*|\s+", re.sub(r"\s*-\s*", "-", s.strip())):
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        if m:
            a, b = int(m[1]), int(m[2])
            res.extend(range(min(a, b), max(a, b) + 1))
        elif part.isdigit():
            res.append(int(part))
    return res


def _cut(text: str, m: re.Match) -> str:
    return text[:m.start()] + " " + text[m.end():]


def _dedupe(seq):
    seen = set()
    return [x for x in seq if not (x in seen or seen.add(x))]


def _extract_params(t: str, ov: dict) -> str:
    """Выделяет параметры полёта, возвращает текст без них."""
    def num(s):
        return float(s.replace(",", "."))

    specs = [
        (r"на\s+высот\w*\s*(\d+)|высот\w*(?:\s+полет\w*)?\s*(?:до|на)?\s*(\d+)|(\d+)\s*(?:м|метр\w*)\s+высот\w*",
         "cruise_alt", lambda m: num(next(g for g in m.groups() if g))),
        (r"груз\w*\s*(?:весом|массой|в)?\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*(?:кг|килограмм\w*)",
         "payload_kg", lambda m: num(m[1] or m[2])),
        (r"ветер\w*\s*(?:до|в|около)?\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*м/с", "wind_speed",
         lambda m: num(m[1] or m[2])),
        (r"порыв\w*\s*(?:до|в)?\s*(\d+(?:[.,]\d+)?)", "gust_std", lambda m: num(m[1])),
        (r"радиус\w*\s*(?:зоны\s*)?(\d+)", "zone_radius", lambda m: num(m[1])),
        (r"карт\w*\s*(?:размер\w*\s*)?(\d+)", "map_size", lambda m: num(m[1])),
        (r"лимит\w*\s*(?:времени\s*)?(\d+)", "t_max", lambda m: num(m[1])),
    ]
    for pat, key, conv in specs:
        m = re.search(pat, t)
        if m:
            ov[key] = conv(m)
            t = _cut(t, m)
    for pat, key, val in ((r"без\s+(?:оптическ\w+\s+)?поток\w*", "flow_enabled", False),
                          (r"без\s+(?:зон\w*\s+)?(?:помех\w*|gnss|гнсс|глонасс\w*|gps|джипиэс)", "gnss_zone", False),
                          (r"без\s+(?:смен\w+\s+погод\w*|шквал\w*)", "weather_change_time", -1.0)):
        m = re.search(pat, t)
        if m:
            ov[key] = val
            t = _cut(t, m)
    return t


_DIRS = (("сев", (0, 1)), ("юг|юго|южн", (0, -1)), ("вост", (1, 0)), ("запад", (-1, 0)))


_CORNERS = (
    (r"(?:лев\w+|запад\w*)\s+нижн\w+|нижн\w+\s+лев\w+|юго-?запад\w*", (0.05, 0.05)),
    (r"(?:прав\w+|восточн\w+)\s+нижн\w+|нижн\w+\s+прав\w+|юго-?восток|юго-?восточн\w*", (0.95, 0.05)),
    (r"(?:лев\w+|запад\w*)\s+верхн\w+|верхн\w+\s+лев\w+|северо-?запад\w*", (0.05, 0.95)),
    (r"(?:прав\w+|восточн\w+)\s+верхн\w+|верхн\w+\s+прав\w+|северо-?восток|северо-?восточн\w*", (0.95, 0.95)),
    (r"центр\w*|середин\w*", (0.5, 0.5)),
)


def _landmark(t: str, size: float):
    """«в левый нижний угол карты», «в центр»: точка B без чисел (карта: x вправо, y вверх)."""
    if not re.search(r"угол|углу|центр|середин|край|сторон", t) and not re.search(r"юго|северо", t):
        return None
    for pat, (fx, fy) in _CORNERS:
        if re.search(pat, t):
            return (round(fx * size), round(fy * size))
    return None


def _direction(t: str):
    v = [0.0, 0.0]
    for pat, (dx, dy) in _DIRS:
        if re.search(rf"\b(?:{pat})\w*", t):
            v[0] += dx
            v[1] += dy
    n = (v[0] ** 2 + v[1] ** 2) ** 0.5
    return None if n == 0 else (v[0] / n, v[1] / n)


def parse(text: str, fleet: Fleet) -> Parsed:
    raw = words_to_numbers(text.strip())
    t = raw.lower().replace("ё", "е")
    p = Parsed(text=raw)

    # --- номер варианта в диалоге
    m = re.search(r"вариант\w*\s*(?:номер\s*)?(\d)|(?:^|\s)(?:номер|№)\s*(\d)\b", t)
    if m:
        p.choice = int(m[1] or m[2])

    # --- группа: «группа Альфа» (существующая или новое название)
    rn = re.match(r"\s*(?:назови|переименуй|назначь\s+имя|присвой\s+имя)\s+(?:(?:эту|текущую|нашу|новую)\s+)?групп\w*\s+(.+?)\s*$", raw, re.I)
    if rn:  # «назови эту группу Альфонс» / «переименуй группу Альфа в Браво»: это группа, а не дрон
        rest = rn[1].strip(" .!»«\"'")
        old = None
        mm = re.match(r"(\S+)\s+(?:в|на|как)\s+[«\"']?(.+)$", rest)
        if mm and fleet.find_group(mm[1]):
            old, rest = fleet.find_group(mm[1]), mm[2].strip(" .!»«\"'")
        p.intent, p.name, p.group = "group_rename", rest, old
        p.group_exists = old is not None
        p.ref_group = old is None
        return p
    m = re.search(r"групп\w*\s+(?:под\s+названием\s+|называется\s+|назови\s+)?[«\"']?([^\s»\"',.]+)", t)
    if m and m[1] in _NOT_NAMES:  # «создай группу из дронов 1, 2»: названия не назвали
        t = t[:m.start()] + " " + t[m.start() + len(re.match(r"групп\w*", t[m.start():])[0]):]
        m = None
    if m:
        token = raw[m.start(1):m.end(1)]
        g = fleet.find_group(token)
        p.group, p.group_exists = (g or token), g is not None
        if g:
            p.group_members = list(fleet.groups[g])
            p.groups.append(g)
        t = _cut(t, m)
    # остальные названные существующие группы («Альфа и Браво лети…»), в том числе без слова «группа»
    for tok in re.findall(r"[\w-]+", t):
        g = fleet.find_group(tok) if len(tok) >= 3 and not tok.isdigit() else None
        if g and g not in p.groups:
            p.groups.append(g)
            t = re.sub(rf"(?<!\w){re.escape(tok)}", " ", t, count=1)
    if p.groups and not p.group:
        p.group, p.group_exists, p.group_members = p.groups[0], True, list(fleet.groups[p.groups[0]])
    if not p.group and re.search(r"\b(?:эт\w+|текущ\w+)\s+(?:групп|команд|звен|отряд)|\bгруппу\b", t):
        p.ref_group = True

    # --- параметры полёта
    t = _extract_params(t, p.overrides)

    # --- имя при переименовании: «назови дрон 5 Орёл»
    m = re.search(r"(?:назови|переименуй|назначь\s+имя|присвой\s+имя|имя)\s+(?:дрон\w*\s+)?(?:№\s*)?(\d+|\S+)\s+"
                  r"(?:в\s+|как\s+|именем\s+)?[«\"']?(.+?)[»\"']?\s*$", raw, re.I)
    if m and re.match(r"(?:назови|переименуй|назначь|присвой|имя)", t):
        p.intent = "rename"
        p.name = m[2].strip()
        ref = m[1]
        d = fleet.by_slot(int(ref)) if ref.isdigit() else (fleet.by_name(ref) or _by_stem(fleet, ref))
        if d:
            p.uids = [d["uid"]]
        elif ref.isdigit():
            p.unknown_refs.append(int(ref))
        return p

    # --- адресаты
    if re.search(r"\b(?:все|всех|весь|всем|всему)\b\s*(?:дрон\w*|флот\w*|борт\w*)?", t):
        p.all_fleet = True
        p.uids = list(fleet.drones)
    for m in re.finditer(rf"(?:дрон\w*|борт\w*|uav)\s*(?:номер\s*|№\s*)?({_LIST})", t):
        for n in _expand_list(m[1]):
            d = fleet.by_slot(n)
            (p.uids.append(d["uid"]) if d else p.unknown_refs.append(n))
    grp = bool(re.search(r"групп|отряд|звено", raw.lower()))
    for m in [*re.finditer(rf"{_PLURAL}\s*(?:номер\w*\s*|№\s*)?({_LIST_SP})", t), *(re.finditer(rf"\bиз\s+({_LIST_SP})", t) if grp else [])]:
        for n in _expand_list(m[1]):
            d = fleet.by_slot(n)
            (p.uids.append(d["uid"]) if d else p.unknown_refs.append(n))
    p.unknown_refs = _dedupe(p.unknown_refs)
    for m in re.finditer(r"uav-[0-9a-f]{8}", t):
        uid = m[0].upper()
        if uid in fleet.drones:
            p.uids.append(uid)
    t = re.sub(rf"{_PLURAL}\s*(?:номер\w*\s*|№\s*)?{_LIST_SP}", " ", t)
    if grp:
        t = re.sub(rf"\bиз\s+{_LIST_SP}", " ", t)
    t = re.sub(rf"(?:дрон\w*|борт\w*)\s*(?:номер\s*|№\s*)?{_LIST}", " ", t)
    t = re.sub(r"(?:дрон\w*|борт\w*)\s+(?:номер\s*|№\s*)?\d+", " ", t)
    for d in fleet.drones.values():  # по собственным именам
        if d["name"] != default_name(d["slot"]) and d["uid"] not in p.uids:
            mm = re.search(rf"(?<!\w){re.escape(d['name'].lower().replace('ё', 'е'))}", t)
            if not mm and len(d["name"]) >= 5:
                mm = re.search(rf"(?<!\w){re.escape(d['name'].lower().replace('ё', 'е')[:-2])}\w*", t)
            if mm:
                p.uids.append(d["uid"])
                t = _cut(t, mm)
    if p.groups and not p.all_fleet and not _is_group_edit(t):
        for g in p.groups:
            p.uids = p.uids + list(fleet.groups[g])
    p.uids = _dedupe(p.uids)

    # --- цель: «на северо-восток 300 м» либо две координаты
    nums = re.findall(_NUM, t)
    direction = _direction(t)
    if direction and nums:
        dist = float(nums[0])
        p.goal = (round(direction[0] * dist, 1), round(direction[1] * dist, 1))
        p.rel_goal = True
    elif len(nums) >= 2:
        p.goal = (float(nums[0]), float(nums[1]))

    if p.goal is None:
        p.goal = _landmark(t, float(fleet.environment.get("map_size", 600.0)))
    p.go_home = bool(re.search(r"домой|на базу|вернис\w*|возвращай\w*|возврат\w*", t)) and not re.search(r"в\s+строй", t)
    p.intent = _intent(t, p)
    return p


def _by_stem(fleet: Fleet, token: str):
    return next((d for d in fleet.drones.values() if stem_eq(d["name"], token)), None)


def _is_group_edit(t: str) -> bool:
    return bool(re.search(r"добав|включи|помест|убери|исключи|удали|созда|собери|сформир|объедини", t))


def _intent(t: str, p: Parsed) -> str:
    s = t.strip()
    if re.search(r"(?:созда\w*|откро\w*|начни|начать|нов\w+|добав\w*)\s+(?:нов\w+\s+)?(?:чат|диалог|беседу)\b", t) \
            or re.fullmatch(r"\s*нов\w+\s+(?:чат|диалог)[\s.!]*", t):
        return "chat_new"
    if re.search(r"(?:удали|закрой|убери|сотри)\w*\s+(?:этот\s+|текущий\s+|весь\s+|данный\s+)?(?:чат|диалог|беседу)\b", t):
        return "chat_delete"
    if re.search(r"(?:переименуй|назови)\s+(?:этот\s+|текущий\s+)?(?:чат|диалог)", t):
        return "chat_rename"
    if re.search(r"(?:перейди|переключись|открой|покажи|вернись)\s+(?:в\s+|на\s+|к\s+)?(?:чат|диалог)\b", t):
        return "chat_switch"
    if re.match(r"\s*(?:подтвержда\w*|разреша\w*|одобря\w*|взлетай\w*|запускай\w*|пуск\b|поехали|вылет\s+разреш\w*)", t):
        return "apply"
    if re.search(r"отмен\w*\s+(?:миссию|миссии|полёт|полет|вылет|задание)|прекрати\s+(?:миссию|полёт|полет)|не\s+лети", t):
        return "cancel"
    if re.search(r"список\s+миссий|какие\s+(?:сейчас\s+)?миссии|покажи\s+миссии|^\s*миссии\s*$|что\s+в\s+воздухе", t):
        return "missions"
    if re.search(r"\b3\s*d\b|\b3\s*д\b|тр[её]хмерн\w*|\b2\s*d\b|\b2\s*д\b|вид\s+сверху|общий\s+вид|перестань\s+след\w*|"
                 r"покажи\s+(?:всю\s+)?карту|не\s+след\w*", t):
        return "view"
    if re.search(r"след(?!ующ)\w*|слеж\w*|наблюд\w*|проследи|покажи\s+(?:мне\s+)?(?:дрон\w*|борт\w*|группу)|камер\w*\s+на", t):
        return "follow"
    if not p.goal and ("wind_speed" in p.overrides or "gust_std" in p.overrides) and re.search(r"погод|ветер|порыв", p.text.lower()) \
            and not re.search(r"лет\w*|отправ\w*|полет\w*", t) and not p.uids:
        return "weather"
    if re.search(r"восстанов\w*|верни\w*\s+в\s+строй|замени\w*|эвакуир\w*", t):
        return "recover"
    if re.search(r"перенес\w*|переставь|размест\w*|новая\s+площадк\w*|площадк\w*\s+дрон", t) and p.goal:
        return "sethome"
    if p.go_home:
        return "fly"
    if re.search(r"удали\w*\s+групп|расформир\w*|распусти", t) or (re.search(r"удали", t) and p.group and not p.uids):
        return "group_delete"
    if re.search(r"убери|исключи|удали|выведи", t) and p.group:
        return "group_remove"
    if re.search(r"созда\w*|собери|сформир\w*|объедини\w*|сделай", t) and (p.group or re.search(r"групп|отряд|звено", p.text.lower())):
        return "group_create"
    if re.search(r"добав\w*|включи|помест\w*|определи|закрепи", t) and p.group and p.uids:
        return "group_add"
    if re.search(r"список\s+групп|какие\s+групп|покажи\s+групп", t):
        return "group_list"
    if re.match(r"\s*(?:а\s+)?(?:что\s+если|если|попробуй|пересчитай)", t):
        return "whatif"
    if re.search(r"повтори|ещ[её]\s+раз|заново", t):
        return "repeat"
    if re.search(r"почему|причин\w*|разбери\w*|что\s+случилось|объясни|что\s+пошло|что\s+не\s+так", t):
        return "why"
    if re.search(r"\bлет\w*|отправ\w*|направ\w*|достав\w*|слета\w*|перемест\w*|вылет\w*|взлет\w*|"
                 r"полет\w*|полёт\w*|выполни|задание|миссия", t):
        return "fly"
    if re.search(r"статус|состояни\w*|что\s+с\b|как\s+(?:там|дела)|где\b|результат\w*", t):
        return "status"
    if re.search(r"помо[щг]\w*|что\s+ты\s+умеешь|какие\s+команды|команды", t):
        return "help"
    if re.fullmatch(r"(?:да|давай|ага|ок|окей|применяй|применить|принимаю|согласен|согласна|беру|хорошо|подходит)[\s.!]*", s) \
            or re.search(r"примен\w*|принима\w*|оставь|сохрани|беру|давай", t):
        return "apply"
    if re.fullmatch(r"(?:нет|отмена|отмени|не надо|не нужно|стоп)[\s.!]*", s):
        return "deny"
    if p.choice:
        return "apply"
    return "unknown"
