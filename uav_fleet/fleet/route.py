"""Предполётное планирование маршрута A -> B для показа и подтверждения оператором.

Используется тот же глобальный планировщик uav_nav (A* по воксельной сетке с зазором до зданий), что и в самом
полёте, на общей карте города. Это план «на бумаге»: реальный полёт идёт по нему с учётом ветра, шума датчиков и
локального облёта, поэтому траектория полёта немного отличается.
"""
from __future__ import annotations

import math

import numpy as np
from uavnav.global_planner import GlobalPlanner

R_REQ = 5.0  # м, требуемый зазор до зданий при планировании
CRUISE_SPEED = 7.0  # м/с - средняя горизонтальная скорость (калибровка по прогонам)
VERT_SPEED = 4.0  # м/с - средняя вертикальная скорость взлёта и посадки
DRAIN_PCT_PER_S = 0.11  # % заряда в секунду при полной массе 7 кг (модель; масса масштабирует расход)
BODY_KG = 4.0


class Navigator:
    def __init__(self, world, z_max: float, zone: tuple | None):
        self.world, self.zone = world, zone
        self.gp = GlobalPlanner(world, z_max=z_max)

    def in_zone(self, x: float, y: float) -> bool:
        return bool(self.zone) and (x - self.zone[0]) ** 2 + (y - self.zone[1]) ** 2 <= self.zone[2] ** 2

    def plan(self, a_xy, b_xy, alt: float, payload_kg: float = 3.0) -> dict:
        """Маршрут для одного дрона: взлёт, полёт на высоте alt по пути планировщика, посадка."""
        r = self.gp.plan([a_xy[0], a_xy[1], alt], [b_xy[0], b_xy[1], alt], R_REQ)
        if not r.ok:
            return {"ok": False, "reason": r.reason or "маршрут не найден", "route": []}
        path = [list(map(float, p)) for p in r.path]
        route = [[a_xy[0], a_xy[1], 0.0], *path, [b_xy[0], b_xy[1], 0.0]]
        pts = np.asarray(route)
        length = float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum())
        # доля пути в зоне без GNSS (выборка каждые 5 м) и минимальный зазор до зданий вдоль пути
        n = max(int(length // 5), 1)
        seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        s = np.linspace(0, cum[-1], n + 1)
        xs, ys = np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])
        zone_m = 5.0 * sum(self.in_zone(x, y) for x, y in zip(xs, ys))
        clear = float(self.gp.path_clearance(r.path)) if len(r.path) > 1 else float("inf")
        eta = length / CRUISE_SPEED + 2 * alt / VERT_SPEED + 5.0
        battery = eta * DRAIN_PCT_PER_S * (BODY_KG + payload_kg) / (BODY_KG + 3.0)
        return {"ok": True, "route": [[round(v, 1) for v in p] for p in route], "length": round(length, 0),
                "min_clearance": None if math.isinf(clear) else round(clear, 1), "zone_m": round(zone_m, 0),
                "eta": round(eta, 0), "battery_pct": round(battery, 1), "reason": r.reason}
