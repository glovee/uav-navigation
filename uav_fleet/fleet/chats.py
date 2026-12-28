"""Чаты оператора: у каждого свой журнал сообщений и своё рабочее состояние (кого имели в виду, какой план ждёт
подтверждения, на какой вопрос ждём ответ). Флот, группы и воздушное пространство у всех чатов общие.

Хранятся в fleet/data/chats.json (только переписка; план, ждущий подтверждения, после перезапуска теряется).
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field

from .registry import DATA

DEFAULT_TITLE = "Новый чат"
MAX_MSGS = 400  # сообщений на чат в памяти и на диске


@dataclass
class Chat:
    id: str
    title: str = DEFAULT_TITLE
    created: float = field(default_factory=time.time)
    auto_title: bool = True  # название ещё не задано оператором: возьмём из первой команды
    msgs: list = field(default_factory=list)
    # рабочее состояние диалога (на диск не пишется)
    ctx_uids: list = field(default_factory=list)  # кого имели в виду в прошлой команде
    ctx_group: str | None = None  # о какой группе шла речь («назови эту группу…»)
    partial: dict | None = None  # недоговорённая команда: ждём недостающее (куда лететь / как назвать группу)
    plan: dict | None = None  # {"parts": [...]}: план миссий, ожидающий подтверждения
    history: list = field(default_factory=list)  # последние реплики для LLM
    focus_advice: str | None = None

    def brief(self) -> dict:
        return {"id": self.id, "title": self.title, "n": self.msgs[-1]["id"] if self.msgs else 0,
                "plan": bool(self.plan and self.plan["parts"]), "created": self.created,
                "last": (self.msgs[-1]["text"][:60] if self.msgs else "")}


class ChatStore:
    def __init__(self, path=None):
        self.path = path or DATA / "chats.json"
        self.chats: dict[str, Chat] = {}
        self.counter = 0
        self.dirty = False
        self.io_lock = threading.Lock()
        self._load()
        if not self.chats:
            self.create("Чат 1", auto=True)

    def _load(self) -> None:
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.counter = int(saved.get("counter", 0))
        for c in saved.get("chats", []):
            ch = Chat(id=c["id"], title=c.get("title", DEFAULT_TITLE), created=c.get("created", time.time()),
                      auto_title=c.get("auto_title", False), msgs=c.get("msgs", []))
            for m in ch.msgs:
                m["plan"] = False  # кнопки подтверждения после перезапуска неактуальны: план потерян
            self.chats[ch.id] = ch

    def save(self) -> None:
        with self.io_lock:
            self.dirty = False
            data = {"counter": self.counter,
                    "chats": [{"id": c.id, "title": c.title, "created": c.created, "auto_title": c.auto_title,
                               "msgs": c.msgs[-MAX_MSGS:]} for c in self.chats.values()]}
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self.path)
            except OSError:
                pass

    def create(self, title: str | None = None, auto: bool = True) -> Chat:
        self.counter += 1
        ch = Chat(id=f"C{self.counter}", title=title or f"Чат {self.counter}", auto_title=auto and not title)
        if title is None:
            ch.auto_title = True
        self.chats[ch.id] = ch
        self.dirty = True
        return ch

    def delete(self, cid: str) -> None:
        self.chats.pop(cid, None)
        if not self.chats:
            self.create()
        self.dirty = True

    def find(self, ref: str) -> Chat | None:
        """По номеру («2» - второй в списке), идентификатору или названию (часть названия)."""
        ref = (ref or "").strip().lower()
        if not ref:
            return None
        order = list(self.chats.values())
        if ref.isdigit() and 1 <= int(ref) <= len(order):
            return order[int(ref) - 1]
        if ref.upper() in self.chats:
            return self.chats[ref.upper()]
        return next((c for c in order if ref in c.title.lower()), None)

    def listing(self) -> list[dict]:
        return [c.brief() for c in self.chats.values()]
