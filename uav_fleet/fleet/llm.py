"""Языковая модель (ollama) и распознавание речи (Whisper) - необязательные внешние сервисы.

LLM ничего не исполняет сама: она переводит свободную фразу в список команд той же структуры, что и правила
(nlu.py), либо отвечает на вопрос. Дальше каждая команда идёт через те же обработчики и проверки. Если сервисы
недоступны, система работает на правилах.

Переменные окружения: OLLAMA_URL (http://ollama:11434), LLM_MODEL, ASR_URL (http://uav-asr:9000).
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "").rstrip("/")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3.5:9b-q4_K_M")
ASR_URL = os.environ.get("ASR_URL", "").rstrip("/")

INTENTS = ["rename", "group_create", "group_add", "group_remove", "group_delete", "group_rename", "group_list",
           "fly", "whatif", "repeat", "why", "status", "help", "apply", "deny", "recover", "sethome", "follow", "view",
           "cancel", "missions", "weather", "chat_new", "chat_delete", "chat_switch", "chat_rename", "chat"]

_CMD = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": INTENTS},
        "drones": {"type": "array", "items": {"type": "integer"}},
        "groups": {"type": "array", "items": {"type": "string"}},
        "group": {"type": "string"},
        "all_fleet": {"type": "boolean"},
        "name": {"type": "string"},
        "goal": {"type": "array", "items": {"type": "number"}},
        "go_home": {"type": "boolean"},
        "choice": {"type": "integer"},
        "overrides": {"type": "object", "properties": {
            "cruise_alt": {"type": "number"}, "payload_kg": {"type": "number"}, "wind_speed": {"type": "number"},
            "gust_std": {"type": "number"}, "flow_enabled": {"type": "boolean"}, "gnss_zone": {"type": "boolean"}}},
    },
    "required": ["intent"],
}
SCHEMA = {
    "type": "object",
    "properties": {"commands": {"type": "array", "items": _CMD, "maxItems": 6}, "reply": {"type": "string"}},
    "required": ["commands"],
}

SYSTEM = """Ты - голосовой ассистент оператора флота из 100 беспилотников. Оператор говорит по-русски (текст из распознавания речи, возможны ошибки). Твоя задача - превратить фразу в список команд JSON. Ты только разбираешь фразу, исполняет система.

Ответ: {"commands":[...], "reply":"..."}. В одной фразе может быть несколько команд (по порядку). reply - короткий ответ, только для вопросов и разговора (commands пустой), по-русски, до трёх предложений, без выдуманных фактов.

Команда: intent + поля. Заполняй ТОЛЬКО то, что оператор сказал или что однозначно следует из блока «Текущее состояние».
Поля: drones - номера дронов (целые 1..100); groups - названия групп-адресатов; group - название одной группы для операций с группой; all_fleet - весь флот; name - новое имя; goal - [x, y] метры, карта 0..600; go_home - вернуться на площадку; choice - номер варианта; overrides - cruise_alt (высота, м), payload_kg (груз, кг), wind_speed, gust_std (м/с), flow_enabled=false (без оптического потока), gnss_zone=false (без зоны помех).

intent:
- rename: переименовать ДРОН (drones=[N], name)
- group_create: создать группу (group=название, drones). Если оператор НЕ назвал название - group оставь пустым, не выдумывай
- group_add / group_remove: добавить в группу / убрать из неё (group, drones); group_delete: удалить группу (group); group_list: список групп
- group_rename: переименовать ГРУППУ (group=старое название, name=новое; если старое не названо («эту группу») - group пустой)
- fly: полёт (адресаты: drones, groups или all_fleet; goal или go_home=true; overrides). Разным группам с разными целями - отдельные команды fly
- status: состояние, «где», координаты, телеметрия, заряд (drones/groups/all_fleet, без адресатов - весь флот)
- follow: следить за дроном/группой; view: сменить вид («3D», «карта», «общий вид»)
- whatif: «а если» с другими параметрами для последнего дрона; repeat: повторить полёт; why: объяснить неудачу
- apply: подтвердить («да», «подтверждаю», «вылет разрешаю») или применить вариант (choice); deny: отказ
- cancel: отменить миссию; missions: список миссий; weather: погода для новых полётов (overrides.wind_speed, gust_std)
- recover: вернуть в строй разбитый дрон; sethome: площадка дрона (drones, goal)
- chat_new: создать новый чат; chat_delete: удалить текущий чат; chat_switch: перейти в чат (name=номер или название); chat_rename: переименовать чат (name)
- help: возможности системы

Правила:
1. «их», «её», «эту группу», «те же», «они»: подставь группу или дронов из блока «Текущее состояние» (группа в фокусе, последние адресаты). Не знаешь - оставь пустым.
2. «обе группы», «все группы»: перечисли в groups названия групп из состояния.
3. Фраза с «лети/отправь/полетит» и местом - это fly, а не chat. Любой вопрос про флот («сколько», «какие группы») - ответь в reply по данным состояния, не выдумывай.
4. Если система ждёт ответ на свой вопрос (см. состояние), а оператор ответил коротко - собери из ответа команду-продолжение.
5. Числа словами переведи в цифры. Не придумывай номера, группы и параметры, которых не было.
6. Никогда не утверждай в reply, что действие выполнено; reply пустой, если есть команды.
7. drones - ВСЕ названные номера списком («дроны 5 6 7» -> [5,6,7], «из 20-22» -> [20,21,22], «дрон 8 и 9» -> [8,9]). name заполняй только для rename, group_rename, chat_rename, chat_switch; название новой группы пиши в group. goal и overrides - только числа из фразы, не из примеров.

Примеры:
«создай группу из дронов 1, 13, 26, 47» -> {"commands":[{"intent":"group_create","drones":[1,13,26,47]}]}
(система ждёт название группы для дронов 1,13,26,47) «Альфонс» -> {"commands":[{"intent":"group_create","group":"Альфонс"}]}
«назови эту группу Альфонс» -> {"commands":[{"intent":"group_rename","name":"Альфонс"}]}
«переименуй группу Альфа в Браво» -> {"commands":[{"intent":"group_rename","group":"Альфа","name":"Браво"}]}
«сделай группу Сокол из дронов пять шесть семь» -> {"commands":[{"intent":"group_create","group":"Сокол","drones":[5,6,7]}]}
«включи в группу Альфа дроны 8 и 9» -> {"commands":[{"intent":"group_add","group":"Альфа","drones":[8,9]}]}
«сделай группу Орлы из 20-22» -> {"commands":[{"intent":"group_create","group":"Орлы","drones":[20,21,22]}]}
«дрон 20 назови Сокол» -> {"commands":[{"intent":"rename","drones":[20],"name":"Сокол"}]}
«отправь дроны один и два в точку триста двести» -> {"commands":[{"intent":"fly","drones":[1,2],"goal":[300,200]}]}
«Альфа лети в 300 200, а Браво в 100 400 на высоте 60» -> {"commands":[{"intent":"fly","groups":["Альфа"],"goal":[300,200]},{"intent":"fly","groups":["Браво"],"goal":[100,400],"overrides":{"cruise_alt":60}}]}
«обе группы вернитесь домой» -> {"commands":[{"intent":"fly","groups":["Альфа","Браво"],"go_home":true}]}
«а теперь верни их обратно на базу» -> {"commands":[{"intent":"fly","go_home":true}]}
«Альфа, статус» -> {"commands":[{"intent":"status","groups":["Альфа"]}]}
«покажи Браво в трёх d и следи за ними» -> {"commands":[{"intent":"view"},{"intent":"follow","groups":["Браво"]}]}
«а что если груз полкило» -> {"commands":[{"intent":"whatif","overrides":{"payload_kg":0.5}}]}
«создай новый чат» -> {"commands":[{"intent":"chat_new"}]}
«перейди в чат два» -> {"commands":[{"intent":"chat_switch","name":"2"}]}
«удали этот чат» -> {"commands":[{"intent":"chat_delete"}]}
«что такое зона помех» -> {"commands":[],"reply":"Это область, где нет сигнала GNSS: дрон там идёт по инерциальным датчикам и оптическому потоку, поэтому ошибка накапливается."}
«сколько у меня групп» (группы: Альфа, Браво) -> {"commands":[],"reply":"Две группы: Альфа и Браво."}

Отвечай только JSON."""


def enabled() -> bool:
    return bool(OLLAMA_URL)


def asr_enabled() -> bool:
    return bool(ASR_URL)


def _post(url: str, data: bytes, ctype: str, timeout: float, headers: dict | None = None) -> dict:
    req = urllib.request.Request(url, data, {"Content-Type": ctype, **(headers or {})})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def interpret(text: str, context: str, history: list[tuple[str, str]] | None = None, timeout: float = 60.0) -> dict | None:
    """Свободная фраза -> {"commands": [...], "reply": ...} по SCHEMA (None, если модель недоступна или ответила мусором)."""
    if not enabled():
        return None
    messages = [{"role": "system", "content": SYSTEM + "\n\nТекущее состояние:\n" + context}]
    for h in (history or [])[-6:]:
        messages.append({"role": h[0], "content": h[1]})
    messages.append({"role": "user", "content": text})
    body = {"model": LLM_MODEL, "messages": messages, "stream": False, "think": False, "format": SCHEMA,
            "keep_alive": "30m", "options": {"temperature": 0, "num_predict": 600, "num_ctx": 6144}}
    try:
        out = _post(f"{OLLAMA_URL}/api/chat", json.dumps(body).encode(), "application/json", timeout)
        data = json.loads(out["message"]["content"])
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("commands"), list):
        return None
    data["commands"] = [c for c in data["commands"] if isinstance(c, dict) and c.get("intent") in INTENTS]
    return data


def transcribe(audio: bytes, hint: str = "", timeout: float = 60.0) -> dict:
    """Аудио -> {"text": ...} через сервис Whisper; hint - слова, которые стоит ждать (названия групп, имена дронов)."""
    if not asr_enabled():
        raise RuntimeError("сервис распознавания речи не подключён")
    headers = {"X-Prompt": urllib.parse.quote(hint[:400])} if hint else {}
    try:
        return _post(f"{ASR_URL}/transcribe", audio, "application/octet-stream", timeout, headers)
    except urllib.error.HTTPError as e:
        raise RuntimeError(json.loads(e.read() or b"{}").get("error", f"ошибка {e.code}")) from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RuntimeError("сервис распознавания речи недоступен") from e


def status() -> dict:
    out = {"llm": False, "asr": False}
    for key, url in (("llm", f"{OLLAMA_URL}/api/tags" if OLLAMA_URL else ""), ("asr", f"{ASR_URL}/" if ASR_URL else "")):
        if url:
            try:
                urllib.request.urlopen(url, timeout=2).read()
                out[key] = True
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
    return out