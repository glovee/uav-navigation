"""Воздушная обстановка: расписание вылетов, разведение разных миссий, живая картина.

Каждый полёт считается в полной модели uav_nav независимо (дрон видит здания, но не других дронов). Взаимодействие
дронов решается на уровне флота, как в системах управления воздушным движением БПЛА:
  - дроны одной миссии (одна команда: совместная доставка) вылетают вместе и идут строем рядом, миним. дистанция SEP_SAME;
  - разные миссии разводятся: разные высотные эшелоны (назначает ассистент) и окно вылета: по реальным траекториям
    ищется ближайший момент старта, при котором дистанция до чужих дронов не меньше SEP_DIFF;
  - траектории всех полётов лежат на общей шкале времени (часы сервера), карта показывает всех одновременно.
"""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np

from .registry import DATA

DT = 0.5  # шаг сетки проверки, с
TAIL = 30.0  # сколько секунд после конца полёта дрон считается занимающим точку посадки/падения
SEP_DIFF = 12.0  # м, минимум между дронами разных миссий
SEP_SAME = 3.0  # м, минимум внутри одной миссии
PREP = 8.0  # с от команды до вылета (предполётная подготовка)
MAX_WAIT = 900.0  # с, предел ожидания окна


class Airspace:
    def __init__(self, path: Path | None = None):
        self.path = path or DATA / "airspace.json"
        self.lock = threading.RLock()
        self.flights: dict[str, dict] = {}
        self._grid: dict[str, np.ndarray] = {}
        if self.path.exists():
            try:
                self.flights = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.flights = {}

    def save(self) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.flights, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)

    # ---------- геометрия
    def grid(self, f: dict) -> np.ndarray:
        """Положения полёта на сетке DT от его старта, плюс хвост TAIL (дрон остаётся на месте)."""
        g = self._grid.get(f["id"])
        if g is None:
            tr = np.asarray(f["track"], float)
            n = int(np.ceil((f["dur"] + TAIL) / DT)) + 1
            tt = np.arange(n) * DT
            g = np.stack([np.interp(tt, tr[:, 0], tr[:, k]) for k in (1, 2, 3)], axis=1)
            self._grid[f["id"]] = g
        return g

    def separation(self, a: dict, b: dict, t0_a: float | None = None, t0_b: float | None = None) -> float:
        """Минимальное расстояние между двумя полётами (м) при их стартах t0_a, t0_b (по умолчанию - назначенные)."""
        ta = a["t0"] if t0_a is None else t0_a
        tb = b["t0"] if t0_b is None else t0_b
        ga, gb = self.grid(a), self.grid(b)
        if (ga.min(0)[:2] - SEP_DIFF > gb.max(0)[:2]).any() or (gb.min(0)[:2] - SEP_DIFF > ga.max(0)[:2]).any():
            return np.inf  # пути в плане дальше SEP_DIFF друг от друга при любом времени: конфликта нет
        off = int(round((tb - ta) / DT))  # индекс в a, с которого начинается b
        lo, hi = max(0, off), min(len(ga), off + len(gb))
        if hi <= lo:
            return np.inf
        d = np.linalg.norm(ga[lo:hi] - gb[lo - off:hi - off], axis=1)
        return float(d.min())

    # ---------- планирование
    def add_mission(self, mission: str, flights: list[dict], now: float | None = None) -> dict:
        """Добавляет полёты одной миссии, подбирает общий момент вылета. Возвращает сводку планирования."""
        now = time.time() if now is None else now
        with self.lock:
            others = [f for f in self.flights.values() if f["mission"] != mission
                      and f["t0"] + f["dur"] + TAIL > now]
            best = (-1.0, now + PREP)
            t0 = now + PREP
            chosen, waited_for = None, set()
            while t0 <= now + PREP + MAX_WAIT:
                worst, conflicting = np.inf, set()
                for f in flights:
                    for o in others:
                        s = self.separation(f, o, t0, o["t0"])
                        worst = min(worst, s)
                        if s < SEP_DIFF:
                            conflicting.add(o["mission"])
                if t0 == now + PREP:
                    waited_for = conflicting
                if worst > best[0]:
                    best = (worst, t0)
                if worst >= SEP_DIFF:
                    chosen = t0
                    break
                t0 += 5.0
            clear = chosen is not None
            t0 = chosen if clear else best[1]
            for f in flights:
                f["t0"] = t0
                self.flights[f["id"]] = f
            same = np.inf
            for i, a in enumerate(flights):
                for b in flights[i + 1:]:
                    same = min(same, self.separation(a, b))
            self.save()
            return {"t0": t0, "delay": t0 - (now + PREP), "clear": clear, "waited_for": sorted(waited_for),
                    "min_sep_other": None if not others else round(best[0] if not clear else
                                                                   min(self.separation(f, o) for f in flights for o in others), 1),
                    "min_sep_same": None if np.isinf(same) else round(float(same), 1)}

    def snapshot(self, now: float | None = None, keep: float = 300.0) -> list[dict]:
        now = time.time() if now is None else now
        with self.lock:
            return [f for f in self.flights.values() if f["t0"] + f["dur"] + TAIL > now - keep]

    def remove_mission(self, mission: str) -> None:
        """Снимает с расписания полёты миссии (отмена до вылета)."""
        with self.lock:
            for fid in [i for i, f in self.flights.items() if f["mission"] == mission]:
                self.flights.pop(fid, None)
                self._grid.pop(fid, None)
            self.save()

    def telemetry_row(self, f: dict, now: float) -> dict:
        """Телеметрия полёта f на момент now (интерполяция по треку): положение, скорость, курс, режим, GNSS, ошибка."""
        tr = f["track"]
        s = min(max(now - f["t0"], 0.0), f["dur"])
        lo, hi = 0, len(tr) - 1
        while hi - lo > 1:
            m = (lo + hi) // 2
            if tr[m][0] <= s:
                lo = m
            else:
                hi = m
        a, b = tr[lo], tr[hi]
        u = (s - a[0]) / max(b[0] - a[0], 1e-6)
        lerp = lambda k: a[k] + u * (b[k] - a[k])  # noqa: E731
        out = {"x": lerp(1), "y": lerp(2), "z": lerp(3), "t": s}
        if len(a) >= 13:
            out.update(speed=lerp(4), ex=lerp(5), ey=lerp(6), ez=lerp(7), gnss=bool(a[8]),
                       mode=f["modes"][int(a[9])] if f.get("modes") else "", wind=(lerp(10), lerp(11)), pos_std=lerp(12),
                       nav_err=((lerp(1) - lerp(5)) ** 2 + (lerp(2) - lerp(6)) ** 2) ** 0.5)
        dx, dy = b[1] - a[1], b[2] - a[2]
        out["heading"] = (90.0 - math.degrees(math.atan2(dy, dx))) % 360 if (dx or dy) else None
        return out


TRACK_FIELDS = ("t", "x", "y", "z", "v", "ex", "ey", "ez", "gnss", "mode", "wx", "wy", "std")


def make_track(result: dict, step: int = 5) -> tuple[list, float, list]:
    """Из журнала полёта (10 Гц): строки телеметрии с шагом 0.5 с по TRACK_FIELDS (положение, скорость, оценка
    навигации, GNSS, режим, ветер). Возвращает (строки, длительность, список названий режимов)."""
    L = result["log"]
    t0 = L["t"][0]
    idx = list(range(0, len(L["t"]), step))
    if idx[-1] != len(L["t"]) - 1:
        idx.append(len(L["t"]) - 1)
    modes: list = []
    track = []
    for i in idx:
        m = L["mode"][i]
        if m not in modes:
            modes.append(m)
        track.append([round(L["t"][i] - t0, 2), *L["p"][i], L["v"][i], *L["p_est"][i], 1 if L["gnss"][i] else 0,
                      modes.index(m), L["wind"][i][0], L["wind"][i][1], L["pos_std"][i]])
    return track, track[-1][0], modes

