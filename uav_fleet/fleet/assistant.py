"""Диалоговый ассистент флота: команда -> миссия -> расчёт -> расписание вылета -> результат -> разбор отказов.

Миссия = одна команда оператора. Дроны миссии вылетают вместе и идут строем рядом (совместная доставка), разные
миссии разводятся по эшелонам высоты и окнам вылета (см. airspace.py). Результат полёта сообщается, когда дрон
по часам сервера закончил полёт, а не когда посчитан расчёт.
"""
from __future__ import annotations

import contextlib
import math
import numpy as np
import re
import threading
import time
from collections import Counter
from dataclasses import asdict

from app.server import FLAGS, LIMITS, parse_config
from uavnav.simulation import SimConfig, make_gnss_zone
from uavnav.world_map import WorldMap

from . import advisor, airspace as air, llm, nlu
from .chats import Chat, ChatStore
from .jobs import JobManager
from .registry import Fleet
from .route import DRAIN_PCT_PER_S, Navigator

MAX_AUTO_ADVICE = 3  # сколько неудач в одной миссии разбирать автоматически (каждая = до 6 контрфактических прогонов)
LAYERS = (40.0, 50.0, 60.0, 70.0)  # эшелоны высоты, м: миссии по очереди получают разные
FORMATION_STEP = 7.0  # м между дронами в строю у цели
MAX_FORMATION = 61

HELP = ("Умею:\n"
        "• имя дрона: «назови дрон 5 Орёл»\n"
        "• группы: «создай группу Альфа из дронов 1-5 и 8» (без названия - спрошу), «назови эту группу Браво», "
        "«переименуй группу Альфа в Браво», «добавь дрон 7 в группу Альфа», «убери дрон 3 из группы Альфа»\n"
        "• миссия: «группа Альфа лети в точку 300 200» (дроны одной группы летят строем вместе); сразу нескольким: "
        "«Альфа лети в 300 200, а Браво в 100 400». Разные группы разводятся по высоте и времени вылета; "
        "план сначала показываю на карте и жду «подтверждаю»\n"
        "• «дрон 5 вернись домой», «перенеси дрон 5 на площадку 200 100», «восстанови дрон 5» (после аварии)\n"
        "• после неудачи: «почему разбился дрон 5», «а если груз 1 кг», «применить вариант 2», «повтори»\n"
        "• «статус дрона 5» / «статус групп Альфа и Браво» (координаты, скорость, заряд), «следи за группой Альфа», «3D вид»\n"
        "• чаты: «новый чат», «перейди в чат 2», «удали этот чат». В каждом чате свой контекст, группы и дроны общие\n"
        "Говорить можно и свободно: языковая модель переведёт фразу в команды или ответит на вопрос. Полный список: COMMANDS.md.")

FAST_INTENTS = {"apply", "deny", "help", "group_list", "missions", "view", "cancel",
                "chat_new", "chat_delete", "chat_switch", "chat_rename"}


def _chat_prop(name: str):
    """Рабочее состояние текущего чата (self.cur) доступно как обычный атрибут ассистента."""
    return property(lambda s: getattr(s.cur, name), lambda s, v: setattr(s.cur, name, v))


PHASE_SHORT = {"idle": "на площадке", "computing": "в расчёте", "waiting": "ждут вылета", "airborne": "в воздухе",
               "landed": "на земле", "lost": "потеряно"}


class Assistant:
    msgs = _chat_prop("msgs")
    ctx_uids = _chat_prop("ctx_uids")
    ctx_group = _chat_prop("ctx_group")
    partial = _chat_prop("partial")
    pending_plan = _chat_prop("plan")  # {"parts": [...]}: планы миссий, ожидающие подтверждения оператором
    history = _chat_prop("history")  # последние реплики для LLM: ("user"|"assistant", текст)
    focus_advice = _chat_prop("focus_advice")

    def __init__(self, fleet: Fleet, space: air.Airspace | None = None, workers: int | None = None,
                 store: ChatStore | None = None):
        self.fleet = fleet
        self.space = space or air.Airspace()
        self.jobs = JobManager(self.on_job_done, workers)
        self.lock = threading.RLock()
        self.store = store or ChatStore()
        self.cur: Chat = next(iter(self.store.chats.values()))  # чат, в контексте которого сейчас идёт обработка
        self.job_chat: dict[str, str] = {}  # расчёт -> чат, в который сообщить результат
        self.missions: dict[str, dict] = {}
        # номера миссий сквозные: продолжаем после последнего в расписании, иначе после перезапуска номера
        # совпали бы со старыми полётами
        self.mission_counter = max((int(f["mission"][1:]) for f in self.space.flights.values()
                                    if f["mission"][1:].isdigit()), default=0)
        self.advice: dict[str, dict] = {}
        self._world = None
        self._nav: Navigator | None = None
        self._nav_lock = threading.Lock()
        self._scene = None
        self._switch_to: str | None = None  # чат, в который после команды переходит оператор
        self._plan_texts: list[str] = []  # описания планов миссий, добавленных текущей репликой
        self._pa: dict | None = None  # недоговорённая команда, которую текущая реплика дополняет
        for d in fleet.drones.values():  # после перезапуска расчёты, не дошедшие до расписания, потеряны
            if d["status"] == "busy" and not d["flight"]:
                d["status"] = "idle"
        threading.Thread(target=self._reporter, daemon=True).start()
        threading.Thread(target=self._warm, daemon=True).start()  # карта и планировщик строятся заранее (около 5 с)

    # ---------- чаты
    @contextlib.contextmanager
    def in_chat(self, chat: Chat | str | None):
        """Выполнить блок в контексте чата (состояние диалога и сообщения - этого чата)."""
        with self.lock:
            ch = chat if isinstance(chat, Chat) else self.store.chats.get(chat or "")
            ch = ch if ch is not None and ch.id in self.store.chats else self.cur
            old, self.cur = self.cur, ch
            try:
                yield ch
            finally:
                self.cur = old if old.id in self.store.chats else list(self.store.chats.values())[-1]

    def chat(self, cid: str | None) -> Chat:
        """Чат по идентификатору; несуществующий (удалённый) -> самый новый из оставшихся."""
        return self.store.chats.get(cid or "") or list(self.store.chats.values())[-1]

    def new_chat(self, title: str | None = None) -> Chat:
        with self.lock:
            return self.store.create(title)

    def delete_chat(self, cid: str) -> Chat:
        """Удаляет чат (его план, ждущий подтверждения, отменяется); возвращает чат, на который перейти."""
        with self.lock:
            self.store.delete(cid)
            if self.cur.id == cid:
                self.cur = list(self.store.chats.values())[-1]
            for jid, c in list(self.job_chat.items()):
                if c == cid:
                    del self.job_chat[jid]
            for m in self.missions.values():
                if m.get("chat") == cid:
                    m["chat"] = None
            return list(self.store.chats.values())[-1]

    def rename_chat(self, cid: str, title: str) -> str | None:
        title = " ".join(title.split())[:40]
        if not title:
            return "пустое название"
        with self.lock:
            ch = self.store.chats.get(cid)
            if ch is None:
                return "нет такого чата"
            ch.title, ch.auto_title = title, False
            self.store.dirty = True
        return None

    def chat_list(self) -> list[dict]:
        with self.lock:
            return self.store.listing()

    # ---------- сообщения
    def say(self, text: str, speak: str | None = None, role: str = "assistant", action: dict | None = None,
            plan: bool = False) -> dict:
        """action - команда интерфейсу (слежение, смена вида); plan - у сообщения есть кнопки подтверждения плана."""
        with self.lock:
            m = {"id": (self.msgs[-1]["id"] if self.msgs else 0) + 1, "role": role, "text": text, "speak": speak,
                 "ts": time.time(), "action": action, "plan": plan}
            self.msgs.append(m)
            if len(self.msgs) > 500:
                del self.msgs[:100]
            self.store.dirty = True
            return m

    def messages_after(self, after: int, chat_id: str | None = None) -> list[dict]:
        with self.lock:
            msgs = self.chat(chat_id).msgs if chat_id else self.msgs
            return [m for m in msgs if m["id"] > after]

    # ---------- состояние дронов
    def phase(self, uid: str, now: float | None = None) -> str:
        """idle | computing | waiting | airborne | landed | lost"""
        now = time.time() if now is None else now
        d = self.fleet.drones[uid]
        f = self.space.flights.get(d["flight"]) if d["flight"] else None
        if f is None:
            return "computing" if d["status"] == "busy" else "idle"
        if now < f["t0"]:
            return "waiting"
        if now < f["t0"] + f["dur"]:
            return "airborne"
        return "lost" if f["outcome"] == "crash" else "landed"

    def position(self, uid: str) -> list:
        d = self.fleet.drones[uid]
        f = self.space.flights.get(d["flight"]) if d["flight"] else None
        return list(f["track"][-1][1:3]) if f is not None else list(d["home"])

    def available(self, uid: str) -> str | None:
        """None, если дрон может получить задание, иначе причина отказа."""
        ph = self.phase(uid)
        return {"computing": "миссия в расчёте", "waiting": "ждёт вылета", "airborne": "в воздухе",
                "lost": "потерян в аварии (скажи «восстанови дрон N»)"}.get(ph)

    def snapshot(self) -> dict:
        now = time.time()
        snap = self.fleet.snapshot()
        for d in snap["drones"]:
            d["phase"] = self.phase(d["uid"], now)
            d["pos"] = self.position(d["uid"])
        return snap

    def _warm(self) -> None:
        try:
            self.navigator()
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()

    def _sim_cfg(self) -> SimConfig:
        env = self.fleet.environment
        return SimConfig(**{k: v for k, v in env.items() if k in SimConfig.__dataclass_fields__})

    def navigator(self) -> Navigator:
        """Планировщик маршрутов на общей карте города (строится один раз)."""
        with self._nav_lock:
            if self._nav is None:
                cfg = self._sim_cfg()
                homes = tuple(tuple(d["home"]) for d in self.fleet.drones.values())
                self._world = WorldMap.generate(seed=cfg.world_seed, n_buildings=cfg.n_buildings,
                                                bounds_min=cfg.bounds_min, bounds_max=cfg.bounds_max, keepout=homes)
                self._nav = Navigator(self._world, cfg.bounds_max[2] - 5.0, make_gnss_zone(cfg))
            return self._nav

    def scene(self) -> dict:
        """Статика города для карты: здания, зона без GNSS, площадки."""
        if self._scene is None:
            nav = self.navigator()
            cfg = self._sim_cfg()
            self._scene = {"bounds_min": list(cfg.bounds_min), "bounds_max": list(cfg.bounds_max),
                           "buildings": [[b.x0, b.y0, b.x1, b.y1, b.h] for b in self._world.boxes],
                           "zone": list(nav.zone) if nav.zone else None}
        return self._scene

    def preview(self, chat_id: str | None = None) -> dict | None:
        """План чата, ожидающий подтверждения (для показа маршрутов на карте и в 3D)."""
        with self.lock:
            pp = self.chat(chat_id).plan
            if not pp or not pp["parts"]:
                return None
            parts = pp["parts"]
            return {"goal": parts[0]["goal"], "goals": [p["goal"] for p in parts if p["goal"]], "layer": parts[0]["layer"],
                    "go_home": all(p["go_home"] for p in parts),
                    "routes": [{"uid": u, "slot": self.fleet.drones[u]["slot"], "route": r, "part": i}
                               for i, p in enumerate(parts) for u, r in p["routes"].items()]}

    # ---------- заряд и телеметрия
    RECHARGE_PCT_PER_S = 0.05  # зарядка на площадке: 3 % в минуту (модель)

    def battery(self, uid: str, now: float | None = None) -> float:
        """Заряд, %. Модель: расход пропорционален времени полёта и массе, на земле дрон заряжается."""
        now = time.time() if now is None else now
        f = self.space.flights.get(self.fleet.drones[uid]["flight"]) if self.fleet.drones[uid]["flight"] else None
        if f is None or "bat0" not in f:
            return 100.0
        end = f["t0"] + f["dur"]
        if now < f["t0"]:
            return f["bat0"]
        if now < end:
            return max(0.0, f["bat0"] - f["drain"] * (now - f["t0"]) / max(f["dur"], 1e-6))
        return min(100.0, max(0.0, f["bat0"] - f["drain"]) + self.RECHARGE_PCT_PER_S * (now - end))

    def telemetry(self, uid: str, now: float | None = None) -> dict:
        """Текущая телеметрия дрона: положение, скорость, курс, режим, GNSS, ошибка навигации, ветер, заряд."""
        now = time.time() if now is None else now
        d = self.fleet.drones[uid]
        ph = self.phase(uid, now)
        f = self.space.flights.get(d["flight"]) if d["flight"] else None
        out = {"uid": uid, "slot": d["slot"], "name": d["name"], "phase": ph, "battery": round(self.battery(uid, now), 1),
               "ts": now}
        if f is not None and ph != "computing":
            r = self.space.telemetry_row(f, now)
            out.update(mission=f["mission"], goal=f["goal"], x=r["x"], y=r["y"], z=r["z"])
            for k in ("speed", "heading", "mode", "gnss", "nav_err", "pos_std"):
                if r.get(k) is not None:
                    out[k] = r[k]
            if r.get("wind"):
                out["wind"] = (r["wind"][0] ** 2 + r["wind"][1] ** 2) ** 0.5
            out["dist_to_goal"] = math.dist((r["x"], r["y"]), f["goal"])
            out["eta"] = max(0.0, f["t0"] + f["dur"] - now) if ph in ("waiting", "airborne") else 0.0
            if ph == "waiting":
                out["starts_in"] = max(0.0, f["t0"] - now)
        else:
            x, y = self.position(uid)
            out.update(x=x, y=y, z=0.0)
        return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in out.items()}

    def telemetry_line(self, t: dict) -> str:
        name = self.fleet.label(t["uid"])
        ph = self.PHASE_RU[t["phase"]]
        if t["phase"] in ("airborne", "waiting", "landed", "lost") and "mode" in t:
            head = f" [{t['mission']}]" if t["phase"] in ("airborne", "waiting") else ""
            s = (f"{name} — {ph}{head}: X {t['x']:.1f}, Y {t['y']:.1f}, высота {t['z']:.1f} м")
            if t["phase"] == "airborne":
                s += (f"; скорость {t.get('speed', 0):.1f} м/с, курс {t['heading']:.0f}°" if t.get("heading") is not None
                      else f"; скорость {t.get('speed', 0):.1f} м/с")
                s += f"; режим {t.get('mode', '?')}; GNSS {'есть' if t.get('gnss') else 'НЕТ'}"
                s += f" (ошибка навигации {t.get('nav_err', 0):.1f} м)" if not t.get("gnss") else ""
                s += f"; ветер {t.get('wind', 0):.1f} м/с"
                s += f"; до точки B {t['dist_to_goal']:.0f} м, осталось ≈ {t['eta']:.0f} с"
            elif t["phase"] == "waiting":
                s += f"; вылет через {t.get('starts_in', 0):.0f} с"
            s += f"; заряд {t['battery']:.0f}%"
            return s
        return f"{name} — {ph}: X {t['x']:.1f}, Y {t['y']:.1f}; заряд {t['battery']:.0f}%"

    # ---------- конфигурация полёта
    def build_cfg(self, uid: str, goal: tuple, overrides: dict, layer_alt: float | None = None) -> dict:
        base = {k: getattr(SimConfig(), k) for k in list(LIMITS) + list(FLAGS)}
        base.update({k: v for k, v in self.fleet.environment.items() if k in base})
        base["sensor_seed"] = int(uid[4:], 16) % 10 ** 9  # свой шум датчиков у каждого борта
        if layer_alt is not None:
            base["cruise_alt"] = layer_alt
        base.update(self.fleet.drones[uid]["profile"])
        base.update(overrides)
        x, y = self.position(uid)
        base["start_x"], base["start_y"] = x, y
        base["goal_x"], base["goal_y"] = float(goal[0]), float(goal[1])
        cfg = asdict(parse_config(base))
        cfg["keepouts"] = [list(d["home"]) for d in self.fleet.drones.values()]  # общий город для всех бортов
        return cfg

    def _targets(self, p: nlu.Parsed, selection: list[str], allow_ctx: bool = True) -> tuple[list[str], str]:
        if p.uids:
            return p.uids, ""
        if p.ref_group and self.ctx_group in self.fleet.groups:
            return list(self.fleet.groups[self.ctx_group]), f" (группа «{self.ctx_group}»)"
        if selection:
            return selection, " (по выделению в списке)"
        if self.ctx_uids and allow_ctx:
            return self.ctx_uids, " (те же, что в прошлой команде)"
        return [], ""

    def _names(self, uids: list[str], cap: int = 6) -> str:
        names = [self.fleet.label(u) for u in uids[:cap]]
        return ", ".join(names) + (f" и ещё {len(uids) - cap}" if len(uids) > cap else "")

    # ---------- обработка реплики
    def _autotitle(self, text: str) -> None:
        ch = self.cur
        if ch.auto_title and sum(1 for m in ch.msgs if m["role"] == "user") == 1:
            s = " ".join(text.split())
            ch.title, ch.auto_title = (s[:26] + "…" if len(s) > 26 else s), False

    def _group_name_answer(self, text: str) -> str | None:
        """Мы спросили, как назвать группу, а оператор ответил названием («Альфонс», «назови её Альфонс»)."""
        pa = self.partial
        if not pa or pa.get("kind") != "group_name":
            return None
        s = re.sub(r"^(?:назови(?:те)?\s+(?:её|ее|их|группу|эту\s+группу|новую\s+группу)|пусть\s+(?:будет|называется)|"
                   r"называется|название|имя|назову|пусть)\s+", "", text.strip(" .!?»«\"'"), flags=re.I).strip(" .!»«\"'")
        if not s or len(s.split()) > 3 or re.search(r"\d", s) or re.fullmatch(r"(?:нет|отмена|отмени|не надо|не нужно|стоп)", s.lower()):
            return None
        if nlu.parse(s, self.fleet).intent in FAST_INTENTS:  # «подтверждаю», «помощь», «новый чат»: это команда, а не название
            return None
        return s

    @staticmethod
    def _is_fast(p: nlu.Parsed, text: str) -> bool:
        """Короткие однозначные команды правила разбирают сами; всё остальное - языковая модель."""
        n = len(text.split())
        if p.intent == "apply":
            return not (p.goal or p.uids or p.groups) and n <= 5
        if p.intent in FAST_INTENTS:
            return True
        return p.intent in ("status", "follow") and bool(p.uids or p.groups or p.all_fleet) and n <= 8 and not p.unknown_refs

    @staticmethod
    def _rules_complete(p: nlu.Parsed, text: str) -> bool:
        """Правила разобрали строгую команду целиком (все нужные поля названы): модель не нужна."""
        if re.search(r"\bа\s|потом|затем|после\s|;|\bтакже\b|\bещё\b|\bеще\b", text.lower()) or p.unknown_refs:
            return False
        i = p.intent
        if i in ("group_create", "group_add", "group_remove"):
            return bool(p.group and p.uids)
        if i == "group_delete":
            return bool(p.group_exists)
        if i == "rename":
            return bool(p.name) and len(p.uids) == 1
        if i == "group_rename":
            return bool(p.name)
        if i == "fly":
            return len(p.groups) <= 1 and bool(p.uids) and bool(p.goal or p.go_home)
        return False

    @staticmethod
    def _merge_group_ops(cmds: list) -> list:
        """Модель иногда делит «создай группу Орлы из 70-73» на две команды (название и состав): склеиваем."""
        out = []
        for p in cmds:
            q = out[-1] if out else None
            if q and q.intent == p.intent and p.intent in ("group_create", "group_add", "group_remove"):
                q.uids = list(dict.fromkeys(q.uids + p.uids))
                if not q.group and p.group:
                    q.group, q.group_exists, q.group_members = p.group, p.group_exists, p.group_members
                q.unknown_refs = list(dict.fromkeys(q.unknown_refs + p.unknown_refs))
            else:
                out.append(p)
        return out

    def handle(self, text: str, selection: list[str] | None = None, chat_id: str | None = None) -> dict:
        """Реплика оператора в чате -> {"messages": [...новые сообщения чата], "chat": id чата, в котором теперь оператор}."""
        selection = [u for u in (selection or []) if u in self.fleet.drones]
        chat = self.chat(chat_id)
        with self.lock, self.in_chat(chat):
            start = self.msgs[-1]["id"] if self.msgs else 0
            self._switch_to, self._plan_texts, self._pa = None, [], None
            self.say(text, role="user")
            self._autotitle(text)
            p0, need_llm, cmds = None, False, []
            name = self._group_name_answer(text)
            if name:
                cmds = [nlu.Parsed(intent="group_create", text=text, group=name)]
            else:
                p0 = nlu.parse(text, self.fleet)
                pa = self.partial
                fillable = bool(pa and pa.get("kind", "fly") == "fly" and (p0.goal or p0.uids or selection or p0.overrides))
                need_llm = llm.enabled() and not (fillable or self._is_fast(p0, text) or self._rules_complete(p0, text))
                cmds = [p0]
            ctx = self._context(selection) if need_llm else ""
            hist = list(self.history)
        if need_llm:  # вызов модели - вне блокировки: он долгий, а лента сообщений не должна зависать
            d = llm.interpret(text, ctx, hist)
            with self.lock, self.in_chat(chat):
                if d is None and p0.intent == "unknown":
                    self.say("Языковая модель сейчас недоступна, а по шаблонам я не поняла команду. Скажи «помощь», "
                             "чтобы увидеть примеры.")
                    return self._result(chat, start)
                if d is not None:
                    cmds = self._merge_group_ops([self._parsed_from_llm(c, text, p0, len(d["commands"]) == 1)
                                                  for c in d["commands"]])
                    if not cmds:
                        self.say((d.get("reply") or "").strip() or "Не уверена, что поняла. Скажи «помощь», чтобы увидеть, что я умею.")
        with self.lock, self.in_chat(chat):
            for p in cmds:
                try:
                    self._dispatch(text, selection, p)
                except ValueError as e:
                    self.say(f"Не получилось: {e}")
            self._finish_plan()
            mine = self.messages_after(start, chat.id) if chat.id in self.store.chats else []
            self.history = (self.history + [("user", text), ("assistant", " ".join(m["text"] for m in mine if m["role"] == "assistant")[:300] or "ок")])[-8:]
            return self._result(chat, start)

    def _result(self, chat: Chat, start: int) -> dict:
        alive = chat.id in self.store.chats
        return {"messages": self.messages_after(start, chat.id) if alive else [],
                "chat": self._switch_to or (chat.id if alive else self.cur.id)}

    @staticmethod
    def _fmt_slots(slots: list[int], cap: int = 14) -> str:
        """[1,2,3,5,9] -> «1-3, 5, 9»."""
        s, out, i = sorted(slots), [], 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[j] + 1:
                j += 1
            out.append(str(s[i]) if j == i else (f"{s[i]}, {s[j]}" if j == i + 1 else f"{s[i]}-{s[j]}"))
            i = j + 1
        return ", ".join(out[:cap]) + (" …" if len(out) > cap else "")

    def _context(self, selection: list[str]) -> str:
        f = self.fleet
        dr = f.drones
        slots = lambda us: self._fmt_slots([dr[u]["slot"] for u in us if u in dr])  # noqa: E731
        named = ", ".join(f"{d['slot']}={d['name']}" for d in dr.values() if d["name"] != f"Дрон {d['slot']}")
        groups = "; ".join(f"{g}: дроны {slots(m) or 'нет'}" for g, m in f.groups.items())
        c = Counter(self.phase(u) for u in dr)
        last = [f"дрон {dr[u]['slot']}: {advisor.OUTCOME_RU.get(dr[u]['last']['outcome'], '?')}"
                for u in self.ctx_uids[:5] if dr[u]["last"]]
        m = f.environment["map_size"]
        lines = [f"Карта {m:g}x{m:g} м, дроны 1..{len(dr)}.",
                 f"Именованные дроны: {named or 'нет'}.", f"Группы: {groups or 'нет'}."]
        g = self.ctx_group if self.ctx_group in f.groups else None
        lines.append(f"Группа в фокусе диалога: {g or 'нет'}. Последние адресаты: "
                     f"{('дроны ' + slots(self.ctx_uids)) if self.ctx_uids else 'нет'}"
                     f"{' (' + ', '.join(last) + ')' if last else ''}.")
        if selection:
            lines.append(f"Выделены оператором в списке: дроны {slots(selection)}.")
        pa = self.partial
        if pa and pa.get("kind") == "group_name":
            lines.append(f"Система ждёт ответ: как назвать новую группу из дронов {slots(pa['uids'])}.")
        elif pa:
            lines.append("Система ждёт ответ: " + ("куда лететь (точка B)." if not pa.get("goal") else "кому поручить полёт."))
        if self.pending_plan and self.pending_plan["parts"]:
            lines.append(f"Ждёт подтверждения план: {len(self.pending_plan['parts'])} миссий.")
        lines.append(f"Фазы: в воздухе {c['airborne']}, ждут {c['waiting'] + c['computing']}, "
                     f"на земле {c['landed'] + c['idle']}, потеряно {c['lost']}.")
        lines.append("Чаты: " + "; ".join(f"{i}) {ch.title}" for i, ch in enumerate(self.store.chats.values(), 1))
                     + f". Текущий: {self.cur.title}.")
        return "\n".join(lines)

    _OV_KEYS = {"cruise_alt": float, "payload_kg": float, "wind_speed": float, "gust_std": float,
                "flow_enabled": bool, "gnss_zone": bool}
    _GROUP_OPS = {"group_create", "group_add", "group_remove", "group_delete", "group_rename"}
    _MEMBERS_TARGET = {"fly", "status", "follow", "why", "whatif", "repeat", "recover", "cancel", "sethome"}

    @staticmethod
    def _text_numbers(text: str) -> set[float]:
        """Числа, которые оператор действительно назвал (слова -> цифры, диапазоны «20-22» раскрыты)."""
        t = nlu.words_to_numbers(text)
        out = {float(v.replace(",", ".")) for v in re.findall(r"\d+(?:[.,]\d+)?", t)}
        for a, b in re.findall(r"(\d+)\s*-\s*(\d+)", t):
            out.update(float(k) for k in range(int(a), int(b) + 1))
        return out

    def _parsed_from_llm(self, c: dict, text: str, rules: nlu.Parsed | None = None, single: bool = True) -> nlu.Parsed:
        """Команда LLM -> Parsed. Модель только выбирает смысл: числа, цели, названия и параметры должны быть названы
        оператором (иначе отбрасываются), а где правила разобрали их однозначно, берутся из правил. Дальше те же
        обработчики и проверки, что и для правил."""
        f = self.fleet
        intent = c["intent"]
        low = text.lower().replace("ё", "е")
        nums = self._text_numbers(text)
        said = lambda s: bool(s) and s.lower().replace("ё", "е")[:max(3, len(s) - 2)] in low  # noqa: E731
        p = nlu.Parsed(intent=intent, text=text, reply=(c.get("reply") or None))
        for n in c.get("drones") or []:
            dr = f.by_slot(n) if isinstance(n, int) and not isinstance(n, bool) else None
            named = dr and dr["name"] != f"Дрон {dr['slot']}" and said(dr["name"])
            if isinstance(n, int) and (float(n) in nums or named):
                (p.uids.append(dr["uid"]) if dr else p.unknown_refs.append(n))
        if c.get("all_fleet") and re.search(r"\bвс[еёих]\w*|флот", low):
            p.all_fleet, p.uids = True, list(f.drones)
        names = [str(g).strip() for g in (c.get("groups") or []) if str(g).strip()]
        g1 = str(c.get("group") or "").strip()
        if g1 and intent not in self._GROUP_OPS:
            names.append(g1)
        elif intent in self._GROUP_OPS and not g1 and names:
            g1 = names[0]
        every = bool(re.search(r"\bобе\b|\bобеих\b|\bвсе\s+групп|\bвсех\s+групп|\bкаждой\b", low))
        for nme in dict.fromkeys(names):
            ex = f.find_group(nme)
            if ex and ex not in p.groups and (said(ex) or said(nme) or every):  # группа должна быть названа (или «обе группы»)
                p.groups.append(ex)
            elif not ex and intent not in ("group_create",) and said(nme):
                p.unknown_groups.append(nme)
        if g1:
            ex = f.find_group(g1)
            if ex or said(g1):  # новое название группы должно прозвучать
                p.group, p.group_exists = ex or g1, ex is not None
                if ex:
                    p.group_members = list(f.groups[ex])
        p.name = (c.get("name") or "").strip() or None
        if p.name and not said(p.name) and intent != "chat_switch":
            p.name = None
        goal = c.get("goal") or []
        if len(goal) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in goal):
            if all(float(v) in nums for v in goal) or re.search(r"угол|центр|середин|край|карт", low):
                p.goal = (float(goal[0]), float(goal[1]))
        p.go_home = bool(c.get("go_home")) and bool(re.search(r"дом|баз|площадк|назад|обратно|вернис|возвращ|возврат", low))
        p.choice = c.get("choice") if isinstance(c.get("choice"), int) and c.get("choice") else None
        if p.choice and float(p.choice) not in nums:
            p.choice = None
        flag_words = {"flow_enabled": r"поток", "gnss_zone": r"помех|gnss|гнсс|глонасс|gps|зон"}
        for k, v in (c.get("overrides") or {}).items():
            t = self._OV_KEYS.get(k)
            if t is bool and isinstance(v, bool) and re.search(flag_words.get(k, "$^"), low):
                p.overrides[k] = v
            elif t is float and isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) in nums:
                p.overrides[k] = float(v)
        p.ref_group = not p.groups and not p.group and bool(re.search(r"\b(?:эт\w+|текущ\w+|ту\s+же)\s+групп|\bгруппу\b", low))
        if rules is not None and single:  # правила понимают числа и названия точнее: их разбор главный
            if rules.uids and (not p.uids or rules.all_fleet):
                p.uids, p.all_fleet = list(rules.uids), rules.all_fleet
            p.unknown_refs = list(dict.fromkeys(p.unknown_refs + rules.unknown_refs))
            p.goal = rules.goal or p.goal
            p.rel_goal = rules.rel_goal if rules.goal else False
            p.overrides = {**p.overrides, **rules.overrides}
            p.go_home = p.go_home or (rules.go_home and intent == "fly")
            p.choice = p.choice or rules.choice
            if intent in self._GROUP_OPS and rules.group and not p.group:
                p.group, p.group_exists, p.group_members = rules.group, rules.group_exists, list(rules.group_members)
            if rules.name and not p.name and intent in ("rename", "group_rename", "chat_rename", "chat_new"):
                p.name = rules.name
            for g in rules.groups:
                if g not in p.groups and intent in self._MEMBERS_TARGET:
                    p.groups.append(g)
        if intent in self._MEMBERS_TARGET and not p.all_fleet:
            for g in p.groups:
                p.uids += f.groups[g]
        p.uids = list(dict.fromkeys(p.uids))
        return p
    def _dispatch(self, text: str, selection: list[str], p: nlu.Parsed) -> None:
        f = self.fleet
        if p.unknown_refs:
            self.say(f"Дрона с номером {', '.join(map(str, p.unknown_refs))} нет: во флоте номера 1-{len(f.drones)}.")
            return
        if p.unknown_groups:
            self.say(f"Группы «{'», «'.join(p.unknown_groups)}» нет. Есть: {', '.join(f.groups) or 'ни одной'}.")
            return
        pa = self._pa = self.partial
        if pa and pa.get("kind", "fly") == "fly" and p.intent in ("unknown", "fly") and (p.goal or p.uids or selection or p.overrides):
            p.intent = "fly"
            p.uids = p.uids or pa["uids"]
            if not p.goal:
                p.goal, p.rel_goal = pa["goal"], pa.get("rel", False)
            p.overrides = {**pa["overrides"], **p.overrides}
        keep_name_q = bool(pa and pa.get("kind") == "group_name" and p.intent in ("apply", "help", "view", "missions", "status", "follow", "group_list"))
        if p.intent not in ("fly", "unknown") and not keep_name_q:  # вопрос «как назвать группу?» не снимается посторонней репликой
            self.partial = None
        if p.groups and p.intent not in ("group_delete",):
            self.ctx_group = p.groups[-1]
        handler = getattr(self, f"_do_{p.intent}", None)
        if handler is None:
            self.say(f"Не поняла команду «{p.text}». Скажи «помощь», чтобы увидеть примеры.")
            return
        handler(p, selection)
    # ---------- имена, группы, площадки
    def _do_rename(self, p, sel):
        if len(p.uids) != 1:
            self.say("Скажи, какой именно дрон переименовать: «назови дрон 5 Орёл». "
                     "Для группы: «назови эту группу Альфа» или «переименуй группу Альфа в Браво».")
            return
        old = self.fleet.label(p.uids[0])
        err = self.fleet.rename(p.uids[0], p.name)
        self.say(f"Не получилось: {err}." if err else f"Готово: {old} теперь «{p.name}» (ID {p.uids[0]}).")

    def _group_ref(self, p) -> str | None:
        """Существующая группа из команды либо та, о которой шла речь в этом чате («эту группу»)."""
        if p.group and p.group_exists:
            return p.group
        if not p.group and self.ctx_group in self.fleet.groups:
            return self.ctx_group
        return None

    def _do_group_create(self, p, sel):
        pa = self._pa if self._pa and self._pa.get("kind") == "group_name" else None
        if p.uids:
            uids, how = p.uids, ""
        elif pa:
            uids, how = pa["uids"], ""
        else:
            uids, how = self._targets(p, sel, allow_ctx=bool(re.search(r"\b(?:их|его|её|ее|эти\w*|тех|теми)\b", p.text.lower())))
        if p.intent == "group_add" and not p.group:
            p.group = self._group_ref(p)
            p.group_exists = p.group is not None
        if not uids:
            self.say(f"Кого включить в группу «{p.group}»? Например: «создай группу {p.group} из дронов 1-5»." if p.group else
                     "Какие дроны объединить? Например: «создай группу из дронов 1-5» или выдели дроны в списке.")
            return
        if not p.group:  # состав известен, названия нет: спрашиваем и помним состав
            self.partial = {"kind": "group_name", "uids": list(uids)}
            self.ctx_uids = list(uids)
            self.say(f"Как назвать группу из {len(uids)} дронов ({self._names(uids)})? Скажи название, например «Альфа».",
                     speak=f"Как назвать группу из {len(uids)} дронов?")
            return
        was = p.group_exists
        self.fleet.set_group(p.group, uids)
        self.ctx_uids = list(self.fleet.groups[p.group])
        self.ctx_group = p.group
        self.say(f"Группа «{p.group}» {'дополнена' if was else 'создана'}: {len(self.ctx_uids)} дронов "
                 f"({self._names(self.ctx_uids)}).")

    _do_group_add = _do_group_create

    def _do_group_rename(self, p, sel):
        old = self._group_ref(p)
        gs = ", ".join(self.fleet.groups) or "ни одной"
        if not old:
            self.say(f"Какую группу переименовать? Скажи: «переименуй группу Альфа в Браво». Сейчас есть: {gs}.")
            return
        if not p.name:
            self.say(f"Как назвать группу «{old}»?")
            return
        err = self.fleet.rename_group(old, p.name)
        if err:
            self.say(f"Не получилось: {err}.")
            return
        self.ctx_group = " ".join(p.name.split())[:40]
        self.say(f"Группа «{old}» теперь называется «{self.ctx_group}» ({len(self.fleet.groups[self.ctx_group])} дронов).")

    def _do_group_remove(self, p, sel):
        g = self._group_ref(p)
        if not g:
            self.say(f"Из какой группы убрать? Есть: {', '.join(self.fleet.groups) or 'ни одной'}.")
            return
        uids, _ = self._targets(p, sel)
        self.fleet.remove_from_group(g, uids)
        self.say(f"Убрала {len(uids)} из группы «{g}», осталось {len(self.fleet.groups[g])}.")

    def _do_group_delete(self, p, sel):
        g = self._group_ref(p)
        if not g:
            self.say(f"Какую группу удалить? Есть: {', '.join(self.fleet.groups) or 'ни одной'}.")
            return
        self.fleet.delete_group(g)
        self.say(f"Группа «{g}» удалена. Сами дроны остались во флоте.")

    def _do_group_list(self, p, sel):
        g = self.fleet.groups
        if not g:
            self.say("Групп пока нет. Скажи: «создай группу Альфа из дронов 1-5».")
            return
        rows = []
        for n, m in g.items():
            c = Counter(self.phase(u) for u in m)
            st = ", ".join(f"{PHASE_SHORT[k]} {v}" for k, v in c.items())
            rows.append(f"«{n}»: {len(m)} дронов ({self._fmt_slots([self.fleet.drones[u]['slot'] for u in m])}); {st}")
        self.say("\n".join(rows))

    def _do_help(self, p, sel):
        self.say(HELP)

    # ---------- чаты
    @staticmethod
    def _chat_arg(p, word: str) -> str:
        if p.name:
            return p.name
        m = re.search(rf"(?:{word})\w*\s*(?:номер\s*|№\s*)?[«\"']?(.+?)[»\"']?\s*$", p.text, re.I)
        arg = m[1].strip(" .!") if m else ""
        return re.sub(r"^(?:в|на|к|как|название)\s+", "", arg, flags=re.I)

    def _do_chat_new(self, p, sel):
        ch = self.new_chat(p.name or None)
        self._switch_to = ch.id
        self.say(f"Создала чат «{ch.title}» и перешла в него. Флот и группы общие, а контекст диалога у чата свой.")

    def _do_chat_delete(self, p, sel):
        if len(self.store.chats) == 1:
            ch = self.cur
            ch.msgs.clear()
            ch.ctx_uids, ch.ctx_group, ch.partial, ch.plan, ch.history = [], None, None, None, []
            ch.title, ch.auto_title = "Чат 1", True
            self.say("Это единственный чат, поэтому я его очистила.")
            return
        gone = self.cur
        self.cur = self.delete_chat(gone.id)
        self._switch_to = self.cur.id
        self.say(f"Чат «{gone.title}» удалён"
                 f"{' вместе с неподтверждённым планом' if gone.plan and gone.plan['parts'] else ''}. Перешла в «{self.cur.title}».")

    def _do_chat_switch(self, p, sel):
        arg = self._chat_arg(p, "чат|диалог|беседу")
        ch = self.store.find(arg)
        if ch is None:
            self.say("Какой чат открыть? " + "; ".join(f"{i}) {c.title}" for i, c in enumerate(self.store.chats.values(), 1))
                     + ". Скажи, например: «перейди в чат 2».")
            return
        self._switch_to = ch.id
        self.say(f"Перешла в чат «{ch.title}».")

    def _do_chat_rename(self, p, sel):
        title = self._chat_arg(p, "чат|диалог")
        err = self.rename_chat(self.cur.id, title) if title else "не назвала новое название"
        self.say(f"Не получилось: {err}." if err else f"Чат теперь называется «{self.cur.title}».")
    def _do_sethome(self, p, sel):
        uids, _ = self._targets(p, sel)
        bad = [u for u in uids if self.phase(u) not in ("idle", "landed")]
        if not uids or len(uids) > 1 or bad:
            self.say("Площадку можно переставить одному свободному дрону: «перенеси дрон 5 на площадку 200 100».")
            return
        m = self.fleet.environment["map_size"]
        if not (0 <= p.goal[0] <= m and 0 <= p.goal[1] <= m):
            self.say(f"Площадка должна быть в пределах карты 0-{m:g} м.")
            return
        self.fleet.set_home(uids[0], p.goal)
        self._scene = None
        self.say(f"Площадка {self.fleet.label(uids[0])}: ({p.goal[0]:g}, {p.goal[1]:g}).")

    def _do_recover(self, p, sel):
        uids, _ = self._targets(p, sel)
        done = [u for u in uids if self.phase(u) == "lost"]
        for u in done:
            self.fleet.set_flight(u, None)
            self.fleet.set_status(u, "idle")
        self.say(f"Вернула в строй (замена борта, старт с площадки): {self._names(done)}." if done else
                 "Нет потерянных дронов среди названных.")

    # ---------- миссия
    def _formation(self, goal: tuple, uids: list[str]) -> dict[str, tuple]:
        n = len(uids)
        if n == 1:
            return {uids[0]: goal}
        slots, ring = ([] if self._blocked(*goal) else [goal]), 1
        while len(slots) < n and ring <= 14:  # места строя только на свободной земле, не внутри зданий
            k = 6 * ring
            for j in range(k):
                a = 2 * math.pi * j / k
                s = (goal[0] + FORMATION_STEP * ring * math.cos(a), goal[1] + FORMATION_STEP * ring * math.sin(a))
                if not self._blocked(*s):
                    slots.append(s)
            ring += 1
        if len(slots) < n:
            raise ValueError("у точки B нет места для строя: вокруг здания. Назови другую точку")
        slots, free, out = slots[:n], list(range(n)), {}
        for u in sorted(uids, key=lambda u: -math.dist(self.position(u), goal)):  # дальние берут ближайшие места первыми
            x, y = self.position(u)
            j = min(free, key=lambda j: math.dist((x, y), slots[j]))
            free.remove(j)
            out[u] = (round(slots[j][0], 1), round(slots[j][1], 1))
        return out

    def _blocks(self, p, uids: list[str]) -> list[tuple[str | None, list[str]]]:
        """Адресаты -> миссии. Каждая из нескольких названных групп летит отдельной миссией (строем внутри группы)."""
        gs = [g for g in p.groups if g in self.fleet.groups]
        if len(gs) < 2 or p.all_fleet:
            return [(gs[0] if len(gs) == 1 else None, uids)]
        seen, out = set(), []
        for g in gs:
            us = [u for u in self.fleet.groups[g] if u in uids and u not in seen]
            seen.update(us)
            if us:
                out.append((g, us))
        rest = [u for u in uids if u not in seen]
        return out + ([(None, rest)] if rest else [])

    def _blocked(self, x: float, y: float) -> bool:
        """Точка внутри здания или вплотную к нему (посадка и строй должны быть на свободной земле)."""
        self.navigator()
        return float(self._world.distance_boxes(np.array([x, y, 1.0]))) < 8.0

    @staticmethod
    def _ring_radius(n: int) -> float:
        r = 0
        while n > 1 and 1 + 3 * r * (r + 1) < n:
            r += 1
        return r * FORMATION_STEP

    def _occupied(self, keep: list[dict]) -> list[tuple]:
        """Точки B, уже занятые другими планами и миссиями: (цель, радиус строя)."""
        occ = [(pt["goal"], self._ring_radius(len(pt["uids"]))) for pt in keep if pt["goal"]]
        for ch in self.store.chats.values():
            if ch is not self.cur and ch.plan:
                occ += [(pt["goal"], self._ring_radius(len(pt["uids"]))) for pt in ch.plan["parts"] if pt["goal"]]
        occ += [(m["goal"], self._ring_radius(len(m["uids"]))) for m in self.missions.values()
                if m["goal"] and not m["reported"] and not m.get("cancelled")]
        return occ

    def _spread(self, goal: tuple, n: int, keep: list[dict]) -> tuple[tuple, bool]:
        """Разные миссии не садятся друг на друга: если точка B занята, сдвигаем на свободное место рядом."""
        occ, r, size = self._occupied(keep), self._ring_radius(n), self.fleet.environment["map_size"]
        free = lambda g: not self._blocked(*g) and all(math.dist(g, o) >= r + ro + 20 for o, ro in occ)  # noqa: E731
        if free(goal):
            return goal, False
        for dist in (45, 90, 135, 180):
            for ang in range(0, 360, 45):
                g = (round(goal[0] + dist * math.cos(math.radians(ang))), round(goal[1] + dist * math.sin(math.radians(ang))))
                if 25 <= g[0] <= size - 25 and 25 <= g[1] <= size - 25 and free(g):
                    return g, True
        return goal, False

    def _do_fly(self, p, sel):
        uids, how = self._targets(p, sel)
        if not uids or not (p.goal or p.go_home):
            self.partial = {"kind": "fly", "uids": uids, "goal": p.goal, "rel": p.rel_goal, "overrides": p.overrides}
            if uids:
                self.ctx_uids = list(uids)
            self.say("Какому дрону или группе поручить полёт?" if not uids else
                     f"Куда лететь {self._names(uids, 3)}? Назови точку B в метрах: «в точку 300 200», «на север 300 метров» или «домой».")
            return
        self.partial = None
        if p.rel_goal and p.goal:  # «на северо-восток 300 метров»: от текущего положения (центра группы)
            size = self.fleet.environment["map_size"]
            ps = [self.position(u) for u in uids]
            p.goal = (round(min(max(sum(a for a, _ in ps) / len(ps) + p.goal[0], 25.0), size - 25.0), 1),
                      round(min(max(sum(b for _, b in ps) / len(ps) + p.goal[1], 25.0), size - 25.0), 1))
            p.rel_goal = False
        for label, us in self._blocks(p, uids):
            self._plan_part(us, p, label, how)

    def _plan_part(self, uids: list[str], p, label: str | None, how: str) -> None:
        """Одна миссия: проверка доступности, строй у цели, маршрут A -> B, заряд. Готовый план ждёт подтверждения."""
        if label:
            self.ctx_group = label
        refused = {u: self.available(u) for u in uids if self.available(u)}
        uids = [u for u in uids if u not in refused]
        who = f"«{label}»: " if label else ""
        if p.go_home:  # дроны, которые уже на своей площадке, возвращать некуда
            home = [u for u in uids if math.dist(self.position(u), self.fleet.drones[u]["home"]) < 5.0]
            uids = [u for u in uids if u not in home]
            if not uids and home:
                self.say(f"{who}{self._names(home, 3)} уже на своей площадке: возвращаться некуда.")
                return
        if not uids:
            self.say(f"Не могу отправить {who.rstrip(': ')}: " + "; ".join(f"{self.fleet.label(u)} — {r}" for u, r in list(refused.items())[:5]) + ".")
            return
        if len(uids) > MAX_FORMATION and not p.go_home:
            self.say(f"В одной миссии строем может лететь не больше {MAX_FORMATION} дронов (у цели расчищено 30 м). "
                     "Разбейте на две команды: разные миссии разводятся по высоте и времени.")
            return
        parts = self.pending_plan["parts"] if self.pending_plan else []
        keep = [pt for pt in parts if not set(pt["uids"]) & set(uids)]  # новый план для тех же дронов заменяет прежний
        layer = LAYERS[(self.mission_counter + len(keep)) % len(LAYERS)]
        goal, shifted = (None, False) if p.go_home else self._spread(p.goal, len(uids), keep)
        goals = ({u: tuple(self.fleet.drones[u]["home"]) for u in uids} if p.go_home else self._formation(goal, uids))
        try:
            cfgs = {u: self.build_cfg(u, goals[u], p.overrides, layer) for u in uids}  # ошибка параметров - до плана
        except ValueError as e:
            self.say(f"{who}не получилось: {e}. " + ("Дроны уже стоят у этой точки? Назови другую." if "ближе" in str(e) else ""))
            return
        # --- маршрут A -> B (предполётный план): индивидуально для небольших групп, иначе по ведущему дрону
        nav = self.navigator()
        lead = min(uids, key=lambda u: math.dist(self.position(u), goals[u]))
        routes, plans, errors = {}, {}, []
        for u in (uids if len(uids) <= 3 else [lead]):
            alt = cfgs[u]["cruise_alt"]
            pl = nav.plan(self.position(u), goals[u], alt, cfgs[u]["payload_kg"])
            if pl["ok"]:
                routes[u], plans[u] = pl["route"], pl
            else:
                errors.append(f"{self.fleet.label(u)}: {pl['reason']}")
        if errors:
            self.say(f"{who}маршрут не построен, вылет невозможен: " + "; ".join(errors) + ".")
            return
        for u in uids:
            if u not in routes:  # остальным в строю: свой старт, путь ведущего, своя точка у цели
                a, b = self.position(u), goals[u]
                alt = cfgs[u]["cruise_alt"]
                mid = [[x, y, alt] for x, y, _ in plans[lead]["route"][1:-1]]
                routes[u] = [[a[0], a[1], 0.0], [a[0], a[1], alt], *mid[1:-1], [b[0], b[1], alt], [b[0], b[1], 0.0]]
        # --- заряд: нужен расход на маршрут с запасом 30 % и остаток не меньше 15 %
        short = []
        for u in uids:
            need = (plans.get(u) or plans[lead])["battery_pct"] * (cfgs[u]["payload_kg"] + 4.0) / (cfgs[lead]["payload_kg"] + 4.0)
            have = self.battery(u)
            if have < need * 1.3 + 15.0:
                short.append((u, have, need))
        if short:
            self.say(f"{who}заряда не хватает: " + "; ".join(f"{self.fleet.label(u)} {h:.0f}% (нужно ≈ {n * 1.3 + 15:.0f}%)"
                                                            for u, h, n in short[:5]) + ". Дроны заряжаются на площадке (≈ 3% в минуту).")
            uids = [u for u in uids if u not in {x[0] for x in short}]
            if not uids:
                return
        pl = plans.get(lead) or next(iter(plans.values()))
        zone = f"; ВНИМАНИЕ: {pl['zone_m']:.0f} м пути в зоне без GNSS" if pl["zone_m"] else "; зону помех маршрут не пересекает"
        clear = f", минимальный зазор до зданий {pl['min_clearance']:g} м" if pl["min_clearance"] is not None else ""
        bat_after = min(self.battery(u) for u in uids) - pl["battery_pct"]
        what = "домой" if p.go_home else f"точка B ({goal[0]:g}, {goal[1]:g})"
        extra = ", ".join(f"{k}={v:g}" if not isinstance(v, bool) else f"{k}={v}" for k, v in p.overrides.items())
        part = {"uids": list(uids), "goals": goals, "cfgs": {u: cfgs[u] for u in uids}, "overrides": p.overrides,
                "layer": layer, "goal": goal, "go_home": p.go_home, "routes": {u: routes[u] for u in uids},
                "label": label}
        self.pending_plan = {"parts": keep + [part], "created": time.time()}
        self.ctx_uids = list(uids)
        text = (f"План{how}: {who}{self._names(uids)} → {what}" + (", строем" if len(uids) > 1 and not p.go_home else "")
                + f". Маршрут {pl['length']:.0f} м, ≈ {pl['eta']:.0f} с, высота "
                + (f"{p.overrides['cruise_alt']:g} м (задана оператором)" if "cruise_alt" in p.overrides else f"{layer:g} м (эшелон)")
                + clear + zone + f"; заряд после полёта ≈ {max(bat_after, 0):.0f}%"
                + (f"; параметры: {extra}" if extra else "")
                + (f"; точка B сдвинута с ({p.goal[0]:g}, {p.goal[1]:g}): там здание или уже занято другой миссией" if shifted else "")
                + ("; заменила прежний план для тех же дронов" if len(keep) < len(parts) else "")
                + (". Не взяла: " + "; ".join(f"{self.fleet.label(u)} — {r}" for u, r in list(refused.items())[:4]) if refused else "")
                + ".")
        self._plan_texts.append(text)

    @staticmethod
    def _plural(n: int, one: str, few: str, many: str) -> str:
        return one if n % 10 == 1 and n % 100 != 11 else few if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else many

    def _finish_plan(self) -> None:
        """В конце реплики: если добавлены планы миссий - одно сообщение с маршрутами и кнопками подтверждения."""
        texts, self._plan_texts = self._plan_texts, []
        if not texts or not self.pending_plan or not self.pending_plan["parts"]:
            return
        n = len(self.pending_plan["parts"])
        noun = f"{n} {self._plural(n, 'миссия', 'миссии', 'миссий')}"
        total = f" Всего в плане {noun}." if n > len(texts) else ""
        self.say("\n".join(texts) + total + " Маршруты показаны на карте. Подтвердить вылет? Скажи «подтверждаю» или «отмена».",
                 speak=f"План готов: {noun}. Подтвердить вылет?", plan=True)

    def _launch_plan(self) -> None:
        """Оператор подтвердил план: запускаем расчёт полётов (дальше расписание и вылет)."""
        pp, self.pending_plan = self.pending_plan, None
        launched, stale = [], []
        for part in pp["parts"]:
            uids = [u for u in part["uids"] if not self.available(u)]
            if not uids:
                stale.append(part["label"] or self._names(part["uids"], 2))
                continue
            self.mission_counter += 1
            mid = f"M{self.mission_counter}"
            self.missions[mid] = {"id": mid, "jobs": set(), "done": {}, "uids": list(uids), "goal": part["goal"],
                                  "layer": part["layer"], "scheduled": False, "reported": False, "t_end": None,
                                  "routes": {u: part["routes"][u] for u in uids}, "chat": self.cur.id,
                                  "label": part["label"]}
            what = "домой" if part["go_home"] else f"точка B ({part['goal'][0]:g}, {part['goal'][1]:g})"
            for u in uids:
                jid = self.jobs.submit(u, part["cfgs"][u], "main", f"{self.fleet.label(u)} → {what}")
                self.job_chat[jid] = self.cur.id
                self.missions[mid]["jobs"].add(jid)
                self.fleet.set_status(u, "busy")
            launched.append((mid, part["label"], uids))
        if not launched:
            self.say("План устарел: дроны уже заняты. Дайте команду заново.")
            return
        n_jobs = sum(len(u) for _, _, u in launched)
        eta = math.ceil(n_jobs / max(1, self.jobs.stats()["workers"])) * 30
        desc = "; ".join(f"{mid}{' «' + lb + '»' if lb else ''}: {self._names(us, 3)}" for mid, lb, us in launched)
        self.say(f"Вылет подтверждён. {desc}. Считаю полёты в полной модели (≈ {eta} с), затем назначу окна вылета и разведу "
                 "миссии между собой." + (f" Устарели и не запущены: {', '.join(stale)}." if stale else ""),
                 speak=f"Вылет подтверждён, миссий: {len(launched)}.")
    def _do_repeat(self, p, sel):
        uids, _ = self._targets(p, sel)
        last = [(u, self.fleet.drones[u]["last"]) for u in uids if self.fleet.drones[u]["last"]]
        if not last:
            self.say("Нечего повторять: у этих дронов не было полётов.")
            return
        p.uids, p.goal = [u for u, _ in last], tuple(last[0][1]["goal"])
        self._do_fly(p, sel)

    def _do_whatif(self, p, sel):
        uids, _ = self._targets(p, sel)
        if len(uids) != 1 or not self.fleet.drones[uids[0]]["last"]:
            self.say("Для «а если» нужен один дрон с прошлым полётом: «а если дрон 5 полетит на 80 м».")
            return
        if not p.overrides:
            self.say("Что изменить? Например: «а если груз 1 кг», «а если высота 80», «а если без зоны помех».")
            return
        u = uids[0]
        cfg = {**self.fleet.drones[u]["last"]["cfg"], **p.overrides}
        cfg = {**asdict(parse_config(cfg)), "keepouts": cfg.get("keepouts", [])}
        self.job_chat[self.jobs.submit(u, cfg, "probe", f"а если {p.overrides}")] = self.cur.id
        self.say(f"Проверяю для {self.fleet.label(u)}: {p.overrides} при тех же карте, ветре и датчиках.")
        self.ctx_uids = [u]

    # ---------- статус и разбор
    PHASE_RU = {"idle": "на площадке", "computing": "миссия в расчёте", "waiting": "ждёт окна вылета",
                "airborne": "в воздухе", "landed": "на земле", "lost": "потерян"}

    def _do_status(self, p, sel):
        uids, _ = self._targets(p, sel)
        if not uids:
            c = Counter(self.phase(u) for u in self.fleet.drones)
            self.say(f"Флот {len(self.fleet.drones)}: в воздухе {c['airborne']}, ждут вылета {c['waiting'] + c['computing']}, "
                     f"на земле {c['landed'] + c['idle']}, потеряно {c['lost']}. Групп: {len(self.fleet.groups)}.")
            return
        now = time.time()
        if len(p.groups) >= 2 or (p.groups and len(uids) > 3):  # группы целиком: сводка по каждой
            self.say("\n".join(self._group_status(g, now) for g in p.groups)
                     + "\nПодробно по борту: «статус дрона N» (координаты, скорость, курс, заряд).")
            self.ctx_uids = list(uids)
            return
        lines = []
        for u in uids[:8]:
            la = self.fleet.drones[u]["last"]
            line = self.telemetry_line(self.telemetry(u, now))
            if la and self.phase(u, now) in ("landed", "lost", "idle"):
                line += f"; последний полёт: {advisor.OUTCOME_RU.get(la['outcome'], la['outcome'])}, {la['reason']}"
            lines.append(line)
        self.say("\n".join(lines) + (f"\n… и ещё {len(uids) - 8}" if len(uids) > 8 else ""))
        self.ctx_uids = list(uids)

    def _group_status(self, g: str, now: float) -> str:
        """Сводка по группе: сколько в каком состоянии, заряд, центр строя и время до цели."""
        us = self.fleet.groups[g]
        c = Counter(self.phase(u, now) for u in us)
        tel = [self.telemetry(u, now) for u in us]
        s = f"«{g}», {len(us)} дрон.: " + ", ".join(f"{PHASE_SHORT[k]} {v}" for k, v in c.items())
        bats = [t["battery"] for t in tel]
        s += f"; заряд {min(bats):.0f}-{max(bats):.0f}%" if min(bats) != max(bats) else f"; заряд {bats[0]:.0f}%"
        if c["airborne"] or c["waiting"]:
            act = [t for t in tel if t["phase"] in ("airborne", "waiting")]
            cx, cy, cz = (sum(t[k] for t in act) / len(act) for k in ("x", "y", "z"))
            s += (f"; центр строя X {cx:.0f}, Y {cy:.0f}, высота {cz:.0f} м; "
                  f"до цели ещё ≈ {max(t.get('eta', 0) for t in act):.0f} с")
        elif c["lost"]:
            s += "; есть потерянные: «восстанови группу»"
        return s

    def _do_follow(self, p, sel):
        uids, _ = self._targets(p, sel)
        if not uids:
            self.say("За каким дроном следить? Например: «следи за дроном 5» или «покажи группу Альфа».")
            return
        self.ctx_uids = list(uids)
        self.say(f"Слежу за: {self._names(uids)}. Камера и телеметрия переключены на них (кнопка «Общий вид» снимает слежение).",
                 action={"type": "follow", "uids": list(uids)})

    def _do_view(self, p, sel):
        t = p.text.lower()
        if re.search(r"3\s*d|3\s*д|тр[её]х\s*[dд]\b|три\s*[dд]\b|тр[её]хмерн", t):
            mode, txt = "3d", "Включила 3D-вид."
        elif re.search(r"2\s*d|2\s*д|сверху|плоск", t):
            mode, txt = "2d", "Включила карту (вид сверху)."
        else:
            mode, txt = "overview", "Общий вид: слежение снято."
        self.say(txt, action={"type": "view", "mode": mode})

    def _do_missions(self, p, sel):
        now = time.time()
        rows = []
        for m in list(self.missions.values())[-8:]:
            if m.get("cancelled"):
                st = "отменена"
            elif not m["scheduled"]:
                st = "считается" if not m["reported"] else "не состоялась"
            elif now < min(f["t0"] for f in self.space.flights.values() if f["mission"] == m["id"]):
                st = "ждёт вылета"
            elif now < m["t_end"]:
                st = f"в воздухе, ещё ≈ {m['t_end'] - now:.0f} с"
            else:
                st = "завершена"
            rows.append(f"{m['id']}: {len(m['uids'])} дрон., {st}")
        pp = self.pending_plan
        for pt in (pp["parts"] if pp else []):
            rows.append(f"план ждёт подтверждения: {pt['label'] or self._names(pt['uids'], 2)}, {len(pt['uids'])} дрон.")
        self.say("\n".join(rows) if rows else "Миссий пока не было.")

    def _do_cancel(self, p, sel):
        if self.pending_plan:
            return self._do_deny(p, sel)
        m = None
        mm = re.search(r"(?:миссию|миссии|полёт|полет)?\s*[mм]\s*(\d+)", p.text.lower())
        if mm:
            m = self.missions.get(f"M{mm.group(1)}")
        else:
            uids, _ = self._targets(p, sel)
            m = next((x for x in reversed(list(self.missions.values())) if set(uids) & set(x["uids"]) and not x["reported"]), None)
        if m is None:
            self.say("Не нашла, что отменять. Скажи номер: «отмени миссию M2».")
            return
        now = time.time()
        fl = [f for f in self.space.flights.values() if f["mission"] == m["id"]]
        if fl and now >= min(f["t0"] for f in fl):
            self.say(f"Миссия {m['id']} уже в воздухе или завершена. Остановить дрон в полёте нельзя: траектория считается "
                     "заранее, а не в реальном времени. Прервать полёт можно будет после перехода на онлайн-управление.")
            return
        m["cancelled"], m["reported"] = True, True
        for f in fl:
            self.fleet.set_flight(f["uid"], f.get("prev"))
        self.space.remove_mission(m["id"])
        for u in m["uids"]:
            if self.fleet.drones[u]["status"] == "busy":
                self.fleet.set_status(u, "idle")
        self.say(f"Миссия {m['id']} отменена до вылета, дроны свободны.")

    def _do_weather(self, p, sel):
        ov = p.overrides
        env = self.fleet.environment
        for k in ("wind_speed", "gust_std"):
            if k in ov:
                env[k] = float(ov[k])
        if "wind_speed" in ov:
            env["new_wind_speed"] = float(ov["wind_speed"])
            env["weather_change_time"] = -1.0
        self.fleet.save()
        self.say(f"Погода для новых полётов: ветер {env['wind_speed']:g} м/с, порывы {env['gust_std']:g} м/с, "
                 "смена погоды в полёте отключена. Уже летящие миссии идут по прежней погоде.")

    def _do_why(self, p, sel):
        uids, _ = self._targets(p, sel)
        uids = [u for u in uids if self.fleet.drones[u]["last"]] or [
            u for u in self.ctx_uids if self.fleet.drones[u]["last"]]
        if not uids:
            self.say("Не вижу полёта, который надо разбирать. Скажи, о каком дроне речь.")
            return
        for u in uids[:3]:
            la = self.fleet.drones[u]["last"]
            res = self.jobs.load_result(la["job_id"])
            if res is None:
                self.say(f"{self.fleet.label(u)}: журнал полёта не найден.")
                continue
            if res["outcome"] == "success":
                self.say(f"{self.fleet.label(u)}: полёт был успешным, разбирать нечего.")
                continue
            diag = advisor.diagnose(la["cfg"], res)
            self.say(advisor.describe(diag, self.fleet.label(u), res))
            if u in self.advice and self.advice[u]["left"] == 0:
                self._post_options(u)
            elif u not in self.advice:
                self._start_advice(u, la["job_id"], la["cfg"], diag)
        self.ctx_uids = uids

    def _do_apply(self, p, sel):
        if self.pending_plan and self.pending_plan["parts"]:
            return self._launch_plan()
        uids = p.uids or sel or ([self.focus_advice] if self.focus_advice else [])
        uids = [u for u in uids if u in self.advice and self.advice[u]["left"] == 0]
        if not uids:
            self.say("Сейчас нечего применять: нет готовых вариантов. Они появляются после неудачного полёта.")
            return
        for u in uids:
            vs = self.advice[u]["variants"]
            idx = (p.choice - 1) if p.choice else next((i for i, v in enumerate(vs) if v["ok"]), None)
            if idx is None or not (0 <= idx < len(vs)):
                self.say(f"{self.fleet.label(u)}: ни один вариант не сработал, выбирать нечего. "
                         "Скажи, что изменить: «а если высота 100».")
                continue
            v = vs[idx]
            self.fleet.update_profile(u, v["overrides"])
            self.say(f"Применила для {self.fleet.label(u)}: {v['label']}. Сохранено в профиле дрона "
                     f"({v['overrides']}): со следующего задания дрон летит так. В проверке этот вариант дал: "
                     f"«{advisor.OUTCOME_RU.get(v['summary']['outcome'])}».")
            del self.advice[u]
        self.focus_advice = None

    def _do_deny(self, p, sel):
        n = len(self.pending_plan["parts"]) if self.pending_plan else 0
        self.partial = None
        self.pending_plan = None
        self.focus_advice = None
        self.say((f"План отменён ({n} {self._plural(n, 'миссия', 'миссии', 'миссий')}), дроны остаются на месте." if n
                  else "План отменён, дроны остаются на месте.") if n or self._pa else "Хорошо, ничего не меняю.")

    def _do_chat(self, p, sel):
        self.say(p.reply or "Не уверена, что поняла вопрос. Скажи «помощь», чтобы увидеть, что я умею.")

    def _do_unknown(self, p, sel):
        self.say(f"Не поняла команду «{p.text}». Скажи «помощь», чтобы увидеть примеры.")

    # ---------- завершение расчётов
    def on_job_done(self, job: dict, res: dict | None) -> None:
        with self.lock, self.in_chat(self.job_chat.pop(job["id"], None) if job["kind"] != "main" else self.job_chat.get(job["id"])):
            kind = job["kind"]
            if kind == "main":
                self._main_done(job, res)
            elif kind == "whatif":
                self._whatif_done(job, res)
            elif kind == "probe":
                if res is None:
                    self.say(f"Прогон не удался: {job['error']}")
                else:
                    s = job["summary"]
                    self.say(f"{self.fleet.label(job['uid'])}, «{job['label']}»: {advisor.OUTCOME_RU.get(s['outcome'])}. "
                             f"{s['reason']}. Полёт {s['flight_time']:.0f} с, минимальный зазор до зданий {s['min_clearance']} м.")

    def _main_done(self, job: dict, res: dict | None) -> None:
        m = next((m for m in self.missions.values() if job["id"] in m["jobs"]), None)
        if m is None:
            return
        if res is None:
            self.say(f"{self.fleet.label(job['uid'])}: ошибка расчёта: {job['error']}")
        else:
            job["diag"] = advisor.diagnose(job["cfg"], res) if res["outcome"] != "success" else None
        m["done"][job["id"]] = job
        if len(m["done"]) == len(m["jobs"]):
            self._schedule(m)

    def _schedule(self, m: dict) -> None:
        """Расчёты миссии готовы: общий вылет, проверка расхождения с чужими дронами, сообщение оператору."""
        flights = []
        for job in m["done"].values():
            if job["summary"] is None:
                self.fleet.set_status(job["uid"], "idle")
                continue
            res = self.jobs.load_result(job["id"])
            track, dur, modes = air.make_track(res)
            flights.append({"id": job["id"], "uid": job["uid"], "mission": m["id"], "t0": 0.0, "dur": dur,
                            "outcome": res["outcome"], "reason": res["reason"], "track": track,
                            "label": self.fleet.label(job["uid"]), "goal": [res["B"][0], res["B"][1]], "modes": modes,
                            "route": m.get("routes", {}).get(job["uid"]),
                            "global_path": res.get("global_path") or [],
                            "prev": self.fleet.drones[job["uid"]]["flight"],
                            "drain": round(dur * DRAIN_PCT_PER_S * (4.0 + job["cfg"]["payload_kg"]) / 7.0, 2)})
        if not flights:
            m["reported"] = True
            return
        if m.get("cancelled"):
            for job in m["done"].values():
                self.fleet.set_status(job["uid"], "idle")
            return
        for f in flights:  # заряд на момент вылета считаем до того, как дрон привяжется к новому полёту
            f["bat0"] = round(self.battery(f["uid"], time.time() + air.PREP), 2)
        plan = self.space.add_mission(m["id"], flights)
        for f in flights:
            f["bat0"] = round(self.battery(f["uid"], f["t0"]), 2)
        self.space.save()
        m["scheduled"], m["plan"] = True, plan
        m["t_end"] = max(f["t0"] + f["dur"] for f in flights)
        for f in flights:
            self.fleet.set_flight(f["uid"], f["id"])
        wait = plan["delay"]
        txt = [f"Миссия {m['id']}: маршруты рассчитаны, {len(flights)} дрон(ов), вылет через {wait + air.PREP:.0f} с"]
        if wait > 1:
            txt.append(f"(жду окна: траектории пересекаются с миссией {', '.join(plan['waited_for']) or 'чужих дронов'}; "
                       f"разведение по времени, {wait:.0f} с ожидания)")
        if not plan["clear"]:
            txt.append(f"ВНИМАНИЕ: за {air.MAX_WAIT:.0f} с окна нет, расхождение с чужими дронами {plan['min_sep_other']} м "
                       f"(норма ≥ {air.SEP_DIFF:g} м)")
        elif plan["min_sep_other"] is not None:
            txt.append(f"минимальная дистанция до чужих дронов {plan['min_sep_other']} м")
        if len(flights) > 1:
            same = plan["min_sep_same"]
            txt.append("внутри строя " + (f"не ближе {same} м" if same is not None else f"дальше {air.SEP_DIFF:g} м")
                       + (" (ниже нормы 3 м!)" if same is not None and same < air.SEP_SAME else ""))
        self.say(" · ".join(txt) + ".", speak=f"Миссия {m['id']} рассчитана, вылет через {wait + air.PREP:.0f} секунд.")

    def _reporter(self) -> None:
        """Раз в секунду: если миссия по часам сервера закончилась - сообщить итог и запустить разбор неудач."""
        while True:
            time.sleep(1.0)
            try:
                with self.lock:
                    now = time.time()
                    for m in list(self.missions.values()):
                        if m["scheduled"] and not m["reported"] and now >= m["t_end"]:
                            m["reported"] = True
                            with self.in_chat(m.get("chat")):
                                self._mission_report(m)
                    if self.store.dirty:
                        self.store.save()
            except Exception:  # noqa: BLE001
                import traceback
                traceback.print_exc()

    def _mission_report(self, m: dict) -> None:
        jobs = [j for j in m["done"].values() if j["summary"]]
        for j in jobs:
            s = j["summary"]
            self.fleet.set_status(j["uid"], "ok" if s["outcome"] == "success" else "fail",
                                  {"job_id": j["id"], "cfg": j["cfg"], "outcome": s["outcome"], "reason": s["reason"],
                                   "flight_time": s["flight_time"], "goal": [j["cfg"]["goal_x"], j["cfg"]["goal_y"]]})
        ok = [j for j in jobs if j["summary"]["outcome"] == "success"]
        bad = [j for j in jobs if j not in ok]
        if len(jobs) == 1 and ok:
            j = ok[0]
            s = j["summary"]
            self.say(f"Миссия {m['id']}, {self.fleet.label(j['uid'])}: долетел. {s['reason']}, время полёта "
                     f"{s['flight_time']:.0f} с, путь {s['path_length']:.0f} м, минимальный зазор до зданий "
                     f"{s['min_clearance']} м.", speak="Дрон долетел.")
            return
        if len(jobs) > 1:
            times = [j["summary"]["flight_time"] for j in ok]
            head = f"Миссия {m['id']} завершена: {len(ok)} из {len(jobs)} долетели"
            if times:
                head += f" (время полёта {min(times):.0f}-{max(times):.0f} с)"
            self.say(head + ("." if not bad else f"; не долетели: {self._names([j['uid'] for j in bad])}."), speak=head)
            if not bad:
                return
        if len(bad) <= MAX_AUTO_ADVICE:
            for j in bad:
                res = self.jobs.load_result(j["id"])
                self.say(advisor.describe(j["diag"], self.fleet.label(j["uid"]), res),
                         speak=f"{self.fleet.label(j['uid'])}: {advisor.OUTCOME_RU.get(res['outcome'])}.")
                self._start_advice(j["uid"], j["id"], j["cfg"], j["diag"])
        else:
            c = Counter(j["summary"]["outcome"] for j in bad)
            causes = Counter(j["diag"]["causes"][0].split(":")[0][:60] for j in bad if j.get("diag") and j["diag"]["causes"])
            self.say("Неудачи по исходам: " + ", ".join(f"{advisor.OUTCOME_RU.get(k, k)} — {v}" for k, v in c.items())
                     + ". Главные причины: " + "; ".join(f"{k} ({v})" for k, v in causes.most_common(3))
                     + ". Подробный разбор по одному: «почему разбился дрон N».")

    # ---------- контрфактические прогоны
    def _start_advice(self, uid: str, parent: str, cfg: dict, diag: dict) -> None:
        variants = [dict(v) for v in diag["variants"]]
        if len(variants) >= 2:
            comb: dict = {}
            for v in variants:
                comb.update(v["overrides"])
            variants.append({"label": "всё перечисленное сразу", "why": "изменения могут помогать только вместе",
                             "overrides": comb})
        if not variants:
            self.say(f"{self.fleet.label(uid)}: простых вариантов из доступных мне параметров не вижу. "
                     "Можно задать свой: «а если высота 100, груз 1 кг».")
            return
        adv = {"variants": variants, "parent": parent, "left": len(variants)}
        self.advice[uid] = adv
        for v in variants:
            try:
                full = {**cfg, **v["overrides"]}
                v["cfg"] = {**asdict(parse_config(full)), "keepouts": cfg.get("keepouts", [])}
            except ValueError:
                v["cfg"] = None
                adv["left"] -= 1
                v["ok"], v["summary"] = False, {"outcome": "invalid", "reason": "вне допустимых диапазонов",
                                                "flight_time": 0.0}
                continue
            v["job_id"] = self.jobs.submit(uid, v["cfg"], "whatif", v["label"], parent=parent)
            self.job_chat[v["job_id"]] = self.cur.id
        self.say(f"Проверяю {len(variants)} вариантов для {self.fleet.label(uid)} на тех же карте, ветре и датчиках "
                 f"(по одному изменению, затем все вместе)…")
        if adv["left"] == 0:
            self._post_options(uid)

    def _whatif_done(self, job: dict, res: dict | None) -> None:
        uid = job["uid"]
        adv = self.advice.get(uid)
        if not adv or adv["parent"] != job["parent"]:
            return
        v = next(v for v in adv["variants"] if v.get("job_id") == job["id"])
        v["summary"] = job["summary"] or {"outcome": "error", "reason": job["error"], "flight_time": 0.0,
                                          "min_clearance": None}
        v["ok"] = v["summary"]["outcome"] == "success"
        adv["left"] -= 1
        if adv["left"] == 0:
            self._post_options(uid)

    def _post_options(self, uid: str) -> None:
        adv = self.advice[uid]
        lines, best = [], None
        for i, v in enumerate(adv["variants"], 1):
            s, ok = v["summary"], v["ok"]
            best = best or (i if ok else None)
            tail = (f"долетел, {s['flight_time']:.0f} с, зазор {s['min_clearance']} м" if ok
                    else f"{advisor.OUTCOME_RU.get(s['outcome'], s['outcome'])} ({s['reason']})")
            lines.append(f"{i}. {v['label']} — {'✔' if ok else '✘'} {tail}. Зачем: {v['why']}.")
        name = self.fleet.label(uid)
        if best:
            tail = (f"Рекомендую вариант {best}. Скажи «применить вариант {best}» (запомню в профиле дрона) "
                    "или назови свой: «а если высота 100».")
            sp = f"{name}: нашла рабочий вариант {best}. Применить?"
        else:
            near = []
            for i, v in enumerate(adv["variants"], 1):
                m = re.search(r"в ([\d.]+) м от точки B", v["summary"].get("reason", ""))
                if m:
                    near.append((float(m[1]), i))
            hint = (f" Ближе всего вариант {min(near)[1]}: промах {min(near)[0]:g} м (допуск 5 м), "
                    "значит направление верное, но одного изменения мало." if near and min(near)[0] < 30 else "")
            tail = ("Ни один вариант не довёл дрон до B." + hint +
                    " Остальное упирается в то, чего системе не хватает (см. выше). Можно задать свой: "
                    "«а если высота 100, груз 1 кг».")
            sp = f"{name}: ни один из вариантов не помог."
        self.focus_advice = uid
        self.say(f"{name}, результаты проверки:\n" + "\n".join(lines) + "\n" + tail, speak=sp)
