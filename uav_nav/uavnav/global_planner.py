"""Шаг 7. Глобальное планирование: A* по трёхмерной воксельной сетке известной статичной карты.

Вход: карта (ESDF), старт и цель (ENU), требуемый зазор r_req (радиус дрона + запас + неопределённость).
Выход: полилиния waypoints (N,3) и признак успеха.

Алгоритм:
  1. Воксель допустим, если ESDF в центре >= r_req + 0.87*cell (запас на диагональ вокселя: ESDF -
     1-липшицева, значит любой отрезок между центрами допустимых соседей имеет зазор >= r_req).
  2. A* (26 соседей), стоимость = длина * (1 + k_clear * штраф_близости) + штраф высоты; эвристика -
     евклидово расстояние (допустима, т.к. стоимость >= длины).
  3. Спрямление по лучу видимости с точной проверкой зазора по ESDF (>= r_req).
Ограничение: ветер в стоимости не учитывается; оптимальность - в пределах дискретизации сетки.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .world_map import WorldMap


@dataclass
class PlanResult:
    ok: bool
    path: np.ndarray  # (N,3) после спрямления
    raw_path: np.ndarray
    expanded: int
    reason: str = ""

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.path, axis=0), axis=1).sum()) if len(self.path) > 1 else 0.0


class GlobalPlanner:
    def __init__(self, world: WorldMap, cell: float = 5.0, z_min: float = 5.0, z_max: float = 115.0,
                 soft_clearance: float = 15.0, k_clear: float = 1.0, max_expansions: int = 600000):
        self.world = world
        self.cell = cell
        self.z_min, self.z_max = z_min, z_max
        self.soft = soft_clearance
        self.k_clear = k_clear
        self.max_exp = max_expansions
        self.origin = world.bmin.copy()
        self.n = np.floor((world.bmax - world.bmin) / cell).astype(int) + 1
        ax = [self.origin[i] + np.arange(self.n[i]) * cell for i in range(3)]
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        self.centers = np.stack([X, Y, Z], axis=-1)  # (nx,ny,nz,3)
        self.esdf_c = world.esdf_at(self.centers.reshape(-1, 3)).reshape(tuple(self.n))
        self._offsets = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
        self._steps = np.array([np.linalg.norm(o) * cell for o in self._offsets])

    def _idx(self, p):
        return tuple(np.clip(np.rint((np.asarray(p, float) - self.origin) / self.cell).astype(int), 0, self.n - 1))

    def plan(self, start, goal, r_req: float) -> PlanResult:
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        r_mask = r_req + 0.87 * self.cell
        free = (self.esdf_c >= r_mask)
        free[:, :, self.centers[0, 0, :, 2] < self.z_min] = False
        free[:, :, self.centers[0, 0, :, 2] > self.z_max] = False
        si, gi = self._idx(start), self._idx(goal)
        if not free[si]:  # старт может лежать чуть внутри запретного слоя: берём ближайший допустимый воксель
            si = self._nearest_free(free, si)
        if not free[gi]:
            gi = self._nearest_free(free, gi)
        if si is None or gi is None:
            return PlanResult(False, np.zeros((0, 3)), np.zeros((0, 3)), 0, "нет свободных вокселей рядом со стартом/целью")
        n = self.n
        gpos = self.centers[gi]
        soft = self.soft
        pen = np.where(self.esdf_c < soft, (soft - self.esdf_c) / soft, 0.0)  # 0..1, ближе к препятствию -> больше
        g = {}
        parent = {}
        open_ = []
        g[si] = 0.0
        heapq.heappush(open_, (float(np.linalg.norm(self.centers[si] - gpos)), 0.0, si))
        closed = set()
        expanded = 0
        found = False
        while open_:
            f, gc, cur = heapq.heappop(open_)
            if cur in closed:
                continue
            closed.add(cur)
            expanded += 1
            if cur == gi:
                found = True
                break
            if expanded > self.max_exp:
                break
            for (di, dj, dk), step in zip(self._offsets, self._steps):
                nb = (cur[0] + di, cur[1] + dj, cur[2] + dk)
                if nb[0] < 0 or nb[1] < 0 or nb[2] < 0 or nb[0] >= n[0] or nb[1] >= n[1] or nb[2] >= n[2]:
                    continue
                if not free[nb] or nb in closed:
                    continue
                cost = gc + step * (1.0 + self.k_clear * 0.5 * (pen[cur] + pen[nb]))
                if cost < g.get(nb, np.inf):
                    g[nb] = cost
                    parent[nb] = cur
                    h = float(np.linalg.norm(self.centers[nb] - gpos))
                    heapq.heappush(open_, (cost + h, cost, nb))
        if not found:
            return PlanResult(False, np.zeros((0, 3)), np.zeros((0, 3)), expanded, "путь не найден")
        cells = [gi]
        while cells[-1] != si:
            cells.append(parent[cells[-1]])
        raw = np.array([self.centers[c] for c in reversed(cells)])
        # реальный старт на начале: дрон уже там, путь обязан начинаться из его положения
        raw[0] = start
        # реальная цель - только если она допустима и к ней есть свободный отрезок; иначе путь кончается в
        # ближайшем допустимом вокселе, и это явно сообщается (аудит 2026-12-09: раньше недопустимая цель
        # молча становилась концом пути, последний отрезок проходил сквозь стену)
        reason = ""
        if self.world.distance(goal) >= r_req and self.world.segment_free(raw[-1], goal, r_req, step=1.0):
            raw[-1] = goal
        else:
            reason = f"цель недопустима при зазоре {r_req:.1f} м, путь закончен в ближайшей допустимой точке {raw[-1].round(1).tolist()}"
        path = self._shortcut(raw, r_req)
        return PlanResult(True, path, raw, expanded, reason)

    def _nearest_free(self, free, idx, radius: int = 6):
        best, bd = None, 1e18
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                for dk in range(-radius, radius + 1):
                    c = (idx[0] + di, idx[1] + dj, idx[2] + dk)
                    if all(0 <= c[a] < self.n[a] for a in range(3)) and free[c]:
                        d = di * di + dj * dj + dk * dk
                        if d < bd:
                            best, bd = c, d
        return best

    def _shortcut(self, pts: np.ndarray, r_req: float) -> np.ndarray:
        """Жадное спрямление: из текущей точки идём к самой дальней видимой (зазор >= r_req по точной ESDF)."""
        w = self.world
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not w.segment_free(pts[i], pts[j], r_req, step=1.0):
                j -= 1
            out.append(pts[j])
            i = j
        return np.array(out)

    def path_clearance(self, path: np.ndarray, step: float = 1.0) -> float:
        """Минимальный истинный (точный) зазор вдоль пути."""
        m = np.inf
        for a, b in zip(path[:-1], path[1:]):
            n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
            pts = a[None] + (b - a)[None] * np.linspace(0, 1, n + 1)[:, None]
            m = min(m, float(self.world.distance(pts).min()))
        return m
