"""Сервер управления флотом: python fleet/server.py -> http://127.0.0.1:8770

Переменные окружения:
  FLEET_PASSWORD  пароль оператора (если не задан - вход без пароля, только для локальной отладки)
  FLEET_HOST      адрес прослушивания (по умолчанию 127.0.0.1; в контейнере 0.0.0.0)
  FLEET_PORT      порт (8770)
  FLEET_WORKERS   число процессов расчёта полётов
  OLLAMA_URL, LLM_MODEL, ASR_URL  языковая модель и сервис Whisper (необязательно, см. fleet/llm.py)
  FLEET_DATA      папка данных (реестр, расписание, результаты, журнал команд)
  UAV_NAV_PATH    папка системы uav_nav

API (все, кроме /api/login, требуют вход):
  POST /api/login {password}          GET /api/fleet     GET /api/messages?chat=ID&after=N
  POST /api/say {text, selection, chat} -> {messages, chat}     POST /api/rename   POST /api/group
  GET  /api/chats                     POST /api/chats {op: new|delete|rename, id, title} -> {chat, chats}
  POST /api/transcribe?hint=слова (тело - аудио) -> {text}
  GET  /api/airspace?known=id,id&chat=ID  воздушная обстановка (треки новых полётов отдаются один раз) + план чата
  GET  /api/result?job=ID             полный результат полёта
"""
from __future__ import annotations

import hmac
import json
import os
import secrets
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from fleet import llm  # noqa: E402
from fleet.airspace import Airspace  # noqa: E402
from fleet.assistant import Assistant  # noqa: E402
from fleet.registry import DATA, Fleet  # noqa: E402

HOST = os.environ.get("FLEET_HOST", "127.0.0.1")
PORT = int(os.environ.get("FLEET_PORT", "8770"))
PASSWORD = os.environ.get("FLEET_PASSWORD", "")
SESSION_TTL = 12 * 3600
SESSIONS: dict[str, float] = {}
FAILS: list[float] = []
_FEATURES = {"t": 0.0, "v": {"llm": False, "asr": False}}


def features() -> dict:
    """Доступность LLM и распознавания речи (проверка не чаще раза в 15 с)."""
    if time.time() - _FEATURES["t"] > 15:
        _FEATURES.update(t=time.time(), v=llm.status())
    return _FEATURES["v"]
FLEET: Fleet
BOT: Assistant
SPACE: Airspace

LOGIN_PAGE = """<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><title>UAV Fleet Control — вход</title>
<style>body{background:#0f1318;color:#e6ebf2;font:15px system-ui;display:grid;place-items:center;height:100vh;margin:0}
form{background:#171d25;border:1px solid #2a3340;border-radius:12px;padding:24px;width:300px}h1{font-size:18px;margin:0 0 14px}
input,button{width:100%;box-sizing:border-box;padding:9px;margin-top:8px;border-radius:6px;border:1px solid #2a3340;background:#222b37;color:#e6ebf2;font:inherit}
button{background:#4da3ff;color:#06121f;font-weight:600;cursor:pointer}#e{color:#d6504a;min-height:18px;margin-top:8px}</style>
<form id="f"><h1>UAV Fleet Control</h1><input id="p" type="password" placeholder="Пароль оператора" autofocus>
<button>Войти</button><div id="e"></div></form>
<script>f.onsubmit=async e=>{e.preventDefault();const r=await fetch('/api/login',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({password:p.value})});if(r.ok)location.reload();else document.getElementById('e').textContent=(await r.json()).error;}</script></html>"""


def audit(ip: str, text: str) -> None:
    """Журнал команд оператора (кто, когда, что): в эксплуатации обязателен."""
    try:
        DATA.mkdir(parents=True, exist_ok=True)
        with open(DATA / "audit.log", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "ip": ip, "text": text}, ensure_ascii=False) + "\n")
    except OSError:
        pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    @property
    def ip(self) -> str:
        return self.headers.get("X-Real-IP") or self.client_address[0]

    def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj, headers: dict | None = None) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", headers)

    def _authed(self) -> bool:
        if not PASSWORD:
            return True
        tok = ""
        for part in self.headers.get("Cookie", "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == "fleet_session":
                tok = v
        exp = SESSIONS.get(tok)
        if exp and exp > time.time():
            return True
        SESSIONS.pop(tok, None)
        return False

    def _login(self, data: dict) -> None:
        now = time.time()
        FAILS[:] = [t for t in FAILS if now - t < 60]
        if len(FAILS) >= 5:
            return self._json(429, {"error": "слишком много попыток, подождите минуту"})
        if not hmac.compare_digest(str(data.get("password", "")).encode(), PASSWORD.encode()):
            FAILS.append(now)
            audit(self.ip, "НЕУДАЧНЫЙ ВХОД")
            return self._json(401, {"error": "неверный пароль"})
        tok = secrets.token_urlsafe(32)
        SESSIONS[tok] = now + SESSION_TTL
        secure = "; Secure" if self.headers.get("X-Forwarded-Proto") == "https" else ""
        audit(self.ip, "вход оператора")
        self._json(200, {"ok": True}, {"Set-Cookie": f"fleet_session={tok}; HttpOnly; SameSite=Strict; Path=/; "
                                                     f"Max-Age={SESSION_TTL}{secure}"})

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        path = u.path.rstrip("/") or "/"
        if path == "/healthz":
            return self._json(200, {"ok": True})
        if not self._authed():
            if path in ("/", "/index.html"):
                return self._send(200, LOGIN_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return self._json(401, {"error": "требуется вход"})
        if path in ("/", "/index.html"):
            self._send(200, (ROOT / "static" / "fleet.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/fleet":
            self._json(200, {**BOT.snapshot(), "queue": BOT.jobs.stats(), "now": time.time(), "features": features(),
                             "chats": BOT.chat_list()})
        elif path == "/api/chats":
            self._json(200, BOT.chat_list())
        elif path == "/api/messages":
            cid = q.get("chat", [""])[0]
            if cid and cid not in BOT.store.chats:
                return self._json(404, {"error": "чат удалён"})
            self._json(200, BOT.messages_after(int(q.get("after", ["0"])[0]), cid or None))
        elif path == "/api/telemetry":  # телеметрия в реальном времени: ?uid=UAV-...&uid=... или ?slot=5
            uids = [u for u in q.get("uid", []) if u in FLEET.drones]
            uids += [d["uid"] for s in q.get("slot", []) if s.isdigit() and (d := FLEET.by_slot(int(s)))]
            if not uids and q.get("all"):  # все, кто не на земле
                uids = [u for u in FLEET.drones if BOT.phase(u) in ("airborne", "waiting")]
            self._json(200, {"now": time.time(), "drones": [BOT.telemetry(u) for u in uids[:200]]})
        elif path.startswith("/static/vendor/") and path.endswith(".js"):  # three.js лежит рядом, а не на внешнем CDN
            f = (ROOT / "static" / "vendor" / Path(path).name)
            if f.is_file():
                self._send(200, f.read_bytes(), "text/javascript; charset=utf-8", {"Cache-Control": "public, max-age=86400"})
            else:
                self._json(404, {"error": "нет файла"})
        elif path == "/api/airspace":
            known = set(filter(None, q.get("known", [""])[0].split(",")))
            fl = [{k: v for k, v in f.items() if k != "track" or f["id"] not in known} for f in SPACE.snapshot()]
            out = {"now": time.time(), "flights": fl, "preview": BOT.preview(q.get("chat", [""])[0] or None)}
            if q.get("scene"):
                out["scene"] = BOT.scene()
            self._json(200, out)
        elif path == "/api/result":
            res = BOT.jobs.load_result(q.get("job", [""])[0])
            self._json(200 if res else 404, res or {"error": "результат не найден"})
        else:
            self._json(404, {"error": f"неизвестный адрес {self.path}"})

    def do_POST(self):
        path = urlparse(self.path).path.rstrip("/")
        try:
            n = int(self.headers.get("Content-Length", 0))
            if path == "/api/transcribe":  # аудио с микрофона (webm/ogg/wav) -> текст через Whisper
                if not self._authed():
                    return self._json(401, {"error": "требуется вход"})
                if not 0 < n <= 8_000_000:
                    return self._json(413, {"error": "аудио пустое или слишком длинное"})
                hint = parse_qs(urlparse(self.path).query).get("hint", [""])[0]
                try:
                    out = llm.transcribe(self.rfile.read(n), hint)
                except RuntimeError as e:
                    return self._json(503, {"error": str(e)})
                return self._json(200 if "text" in out else 400, out)
            if n > 20000:
                return self._json(413, {"error": "слишком большой запрос"})
            data = json.loads(self.rfile.read(n) or b"{}")
            if path == "/api/login":
                return self._login(data) if PASSWORD else self._json(200, {"ok": True})
            if not self._authed():
                return self._json(401, {"error": "требуется вход"})
            if path == "/api/say":
                text = str(data.get("text", "")).strip()
                if not text:
                    return self._json(400, {"error": "пустая команда"})
                audit(self.ip, text[:500])
                return self._json(200, BOT.handle(text[:500], data.get("selection"), str(data.get("chat") or "") or None))
            if path == "/api/chats":
                op, cid = data.get("op"), str(data.get("id") or "")
                audit(self.ip, f"chat {op} {cid}")
                if op == "new":
                    ch = BOT.new_chat(str(data.get("title") or "").strip()[:40] or None)
                elif op == "delete":
                    if cid not in BOT.store.chats:
                        return self._json(404, {"error": "нет такого чата"})
                    ch = BOT.delete_chat(cid)
                elif op == "rename":
                    err = BOT.rename_chat(cid, str(data.get("title") or ""))
                    if err:
                        return self._json(400, {"error": err})
                    ch = BOT.chat(cid)
                else:
                    return self._json(400, {"error": "op: new | delete | rename"})
                return self._json(200, {"chat": ch.id, "chats": BOT.chat_list()})
            if path == "/api/rename":
                uid = data.get("uid")
                if uid not in FLEET.drones:
                    return self._json(404, {"error": "нет такого дрона"})
                err = FLEET.rename(uid, str(data.get("name", "")))
                audit(self.ip, f"rename {uid} -> {data.get('name')}")
                return self._json(400 if err else 200, {"error": err} if err else {"ok": True})
            if path == "/api/group":
                name = " ".join(str(data.get("name", "")).split())[:40]
                if not name:
                    return self._json(400, {"error": "пустое имя группы"})
                audit(self.ip, f"group {name} {json.dumps(data, ensure_ascii=False)[:200]}")
                if data.get("delete"):
                    FLEET.delete_group(name)
                else:
                    ok = [x for x in data.get("add", []) if x in FLEET.drones]
                    if ok:
                        FLEET.set_group(name, ok)
                    if name in FLEET.groups and data.get("remove"):
                        FLEET.remove_from_group(name, data["remove"])
                return self._json(200, {"ok": True})
        except (ValueError, TypeError) as e:
            return self._json(400, {"error": str(e)})
        self._json(404, {"error": f"неизвестный адрес {self.path}"})


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # см. app/server.py: на Windows иначе второй процесс молча делит порт
    daemon_threads = True


def main():
    global FLEET, BOT, SPACE
    FLEET = Fleet()
    SPACE = Airspace()
    BOT = Assistant(FLEET, SPACE, int(os.environ["FLEET_WORKERS"]) if os.environ.get("FLEET_WORKERS") else None)
    url = f"http://{HOST if HOST != '0.0.0.0' else '127.0.0.1'}:{PORT}"
    try:
        srv = Server((HOST, PORT), Handler)
    except OSError:
        print(f"Порт {PORT} занят: управление флотом уже запущено. Открываю {url}")
        webbrowser.open(url)
        return
    print(f"UAV Fleet Control: {url} ({len(FLEET.drones)} дронов, {BOT.jobs.stats()['workers']} процессов расчёта, "
          f"{'пароль включён' if PASSWORD else 'БЕЗ ПАРОЛЯ'}, Ctrl+C - выход)", flush=True)
    if "--no-browser" not in sys.argv and HOST == "127.0.0.1":
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
