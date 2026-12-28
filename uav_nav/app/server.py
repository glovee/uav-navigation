"""Приложение: локальный веб-сервер (только стандартная библиотека + numpy).

Запуск:  cd uav_nav && python app/server.py      -> откроется http://127.0.0.1:8765
API:
  POST /api/run       JSON с полями SimConfig -> {"ok": true}  (запуск в фоне, один прогон за раз)
  GET  /api/status    {"running", "progress", "error", "has_result"}
  GET  /api/result    результат uavnav.simulation.run (JSON)
"""
from __future__ import annotations

import json
import os
import sys
import threading
import traceback
import webbrowser
from dataclasses import fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from uavnav.simulation import SimConfig, run  # noqa: E402

PORT = int(os.environ.get("UAV_PORT", "8765"))
HOST = os.environ.get("UAV_HOST", "127.0.0.1")  # в контейнере 0.0.0.0
STATE = {"running": False, "progress": 0.0, "error": None, "result": None}
LOCK = threading.Lock()

# допустимые диапазоны параметров (защита от бессмысленного ввода, не физические пределы дрона:
# например, ветер сильнее 15 м/с превышает возможности аппарата - это допустимый эксперимент)
LIMITS = {
    "map_size": (200.0, 1000.0), "world_seed": (0, 10 ** 9), "n_buildings": (0, 400),
    "start_x": (0.0, 1000.0), "start_y": (0.0, 1000.0), "goal_x": (-40.0, 1040.0), "goal_y": (-40.0, 1040.0), "cruise_alt": (10.0, 150.0),
    "wind_seed": (0, 10 ** 9), "wind_speed": (0.0, 20.0), "wind_dir_deg": (-360.0, 360.0), "gust_std": (0.0, 5.0),
    "sensor_seed": (0, 10 ** 9), "zone_radius": (10.0, 600.0), "zone_seed": (0, 10 ** 9), "t_max": (60.0, 1800.0),
    "weather_change_time": (-1.0, 1800.0), "new_wind_speed": (0.0, 20.0), "new_wind_dir_deg": (-360.0, 360.0),
    "weather_ramp": (1.0, 120.0), "imu_noise_factor": (0.1, 100.0),
    "payload_kg": (0.0, 5.0), "drag_factor": (0.5, 8.0), "launch_heading_std_deg": (0.0, 45.0),
}
FLAGS = ("gnss_zone", "zone_on_route", "flow_enabled", "recovery")
NAMES = {"goal_x": "точка B: X", "goal_y": "точка B: Y", "map_size": "размер карты", "cruise_alt": "высота полёта",
         "wind_speed": "скорость ветра", "gust_std": "порывы", "zone_radius": "радиус зоны",
         "n_buildings": "число зданий", "t_max": "лимит миссии"}


def parse_config(data: dict) -> SimConfig:
    kw = {}
    types = {f.name: f.type for f in fields(SimConfig)}
    for k, (lo, hi) in LIMITS.items():
        if k not in data:
            continue
        v = float(data[k])
        if not (lo <= v <= hi):
            raise ValueError(f"{NAMES.get(k, k)} = {v:g} вне диапазона [{lo:g}, {hi:g}]")
        kw[k] = int(v) if types[k] in ("int", int) else v
    for k in FLAGS:
        if k in data:
            kw[k] = bool(data[k])
    cfg = SimConfig(**kw)
    lo, hi = cfg.bounds_min, cfg.bounds_max
    for k, v in (("goal_x", cfg.goal_x), ("goal_y", cfg.goal_y)):
        if not (lo[0] + 10 <= v <= hi[0] - 10):
            raise ValueError(f"{NAMES[k]} = {v:g} вне карты: при размере {cfg.map_size:g} м допустимо "
                             f"[{lo[0] + 10:g}, {hi[0] - 10:g}]")
    if np.hypot(cfg.goal_x - cfg.start_x, cfg.goal_y - cfg.start_y) < 30:
        raise ValueError("точка B ближе 30 м к точке A")
    return cfg


def worker(cfg: SimConfig) -> None:
    def prog(f):
        STATE["progress"] = f
    try:
        res = run(cfg, progress=prog)
        with LOCK:
            STATE["result"] = res
    except Exception as e:  # noqa: BLE001 - ошибку показываем пользователю
        traceback.print_exc()
        STATE["error"] = f"{type(e).__name__}: {e}"
    finally:
        STATE["progress"] = 1.0
        STATE["running"] = False


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # тише в консоли
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    @property
    def route(self) -> str:
        return urlparse(self.path).path.rstrip("/") or "/"

    def do_GET(self):
        path = self.route
        if path in ("/", "/index.html"):
            self._send(200, (ROOT / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path in ("/vendor/three.module.js", "/vendor/OrbitControls.js"):
            self._send(200, (ROOT / "static" / path[1:]).read_bytes(), "text/javascript")
        elif path == "/api/status":
            self._json(200, {"running": STATE["running"], "progress": STATE["progress"], "error": STATE["error"],
                             "has_result": STATE["result"] is not None})
        elif path == "/api/result":
            with LOCK:
                res = STATE["result"]
            self._json(200 if res else 404, res or {"error": "нет результата"})
        elif path == "/healthz":
            self._json(200, {"ok": True})
        elif path == "/api/defaults":
            d = SimConfig()
            self._json(200, {"values": {f.name: getattr(d, f.name) for f in fields(SimConfig)
                                        if f.name in LIMITS or f.name in FLAGS},
                             "limits": LIMITS})
        else:
            self._json(404, {"error": f"неизвестный адрес {self.path}"})

    def do_POST(self):
        if self.route != "/api/run":
            return self._json(404, {"error": f"неизвестный адрес {self.path}"})
        if STATE["running"]:
            return self._json(409, {"error": "симуляция уже идёт"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            cfg = parse_config(json.loads(self.rfile.read(n) or b"{}"))
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e)})
        STATE.update(running=True, progress=0.0, error=None, result=None)
        threading.Thread(target=worker, args=(cfg,), daemon=True).start()
        self._json(200, {"ok": True})


class Server(ThreadingHTTPServer):
    # На Windows SO_REUSEADDR позволяет второму процессу молча занять тот же порт, и запросы
    # расходятся между процессами. Запрещаем: второй запуск получит ошибку "порт занят".
    allow_reuse_address = False


def main():
    url = f"http://127.0.0.1:{PORT}"  # адрес для печати/браузера
    try:
        srv = Server((HOST, PORT), Handler)
    except OSError:
        print(f"Порт {PORT} занят: приложение уже запущено (или порт занят другой программой). Открываю {url}")
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)
        return
    print(f"UAV Navigation Simulator: {url}  (Ctrl+C - выход)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

