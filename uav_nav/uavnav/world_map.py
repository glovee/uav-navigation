"""Шаг 6. Карта среды: известная заранее, статичная (ASSUMPTIONS.md, п. 7).

Здания и прочие препятствия - вертикальные параллелепипеды (ось-выровненные боксы) от земли
до высоты h; земля плоская z=0. Карта строится один раз по seed.

Интерфейс:
  distance(p)            точное знаковое расстояние до ближайшего препятствия/земли (м), p: (3,) или (N,3);
  is_collision(p, r)     расстояние < r;
  segment_free(a,b,r)    отрезок не ближе r к препятствиям (выборка с шагом step);
  surface_height(x, y)   высота поверхности под точкой (крыша или 0) - для высотомера;
  esdf                   сетка расстояний (res м), быстрая билинейная выборка esdf_at(p) для планировщиков.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    h: float  # высота, м


class WorldMap:
    def __init__(self, boxes: list[Box], bounds_min=(-50, -50, 0), bounds_max=(550, 550, 120),
                 esdf_res: float = 2.5):
        self.boxes = list(boxes)
        self.bmin = np.asarray(bounds_min, float)
        self.bmax = np.asarray(bounds_max, float)
        if self.boxes:
            self.lo = np.array([[b.x0, b.y0, 0.0] for b in self.boxes])
            self.hi = np.array([[b.x1, b.y1, b.h] for b in self.boxes])
        else:
            self.lo = np.zeros((0, 3))
            self.hi = np.zeros((0, 3))
        self.res = float(esdf_res)
        self._build_esdf()

    # ------------------------------------------------------------ генерация
    @staticmethod
    def generate(seed: int = 0, n_buildings: int = 45, bounds_min=(-50, -50, 0), bounds_max=(550, 550, 120),
                 keepout=((0.0, 0.0), (450.0, 450.0)), keepout_radius: float = 30.0,
                 esdf_res: float = 2.5) -> "WorldMap":
        """Случайная застройка. Вокруг точек keepout (A и B) здания не строятся."""
        rng = np.random.default_rng(seed)
        boxes: list[Box] = []
        tries = 0
        while len(boxes) < n_buildings and tries < 10000:
            tries += 1
            cx = rng.uniform(bounds_min[0] + 20, bounds_max[0] - 20)
            cy = rng.uniform(bounds_min[1] + 20, bounds_max[1] - 20)
            w, d = rng.uniform(12, 40, 2)
            h = float(rng.choice([rng.uniform(8, 30), rng.uniform(30, 60), rng.uniform(60, 100)],
                                 p=[0.5, 0.35, 0.15]))
            b = Box(cx - w / 2, cy - d / 2, cx + w / 2, cy + d / 2, h)
            ok = True
            for kx, ky in keepout:  # расстояние от точки до прямоугольника в плане
                dx = max(b.x0 - kx, 0, kx - b.x1)
                dy = max(b.y0 - ky, 0, ky - b.y1)
                if np.hypot(dx, dy) < keepout_radius:
                    ok = False
            if ok:
                boxes.append(b)
        return WorldMap(boxes, bounds_min, bounds_max, esdf_res)

    # ------------------------------------------------------------ точная геометрия
    def distance_boxes(self, p) -> np.ndarray:
        """Знаковое расстояние до ближайшего здания (inf, если зданий нет). p: (3,) или (N,3)."""
        P = np.asarray(p, float)
        single = P.ndim == 1
        P2 = P.reshape(-1, 3)
        if len(self.boxes) == 0:
            out = np.full(len(P2), np.inf)
            return out[0] if single else out
        q = np.maximum(self.lo[None] - P2[:, None], P2[:, None] - self.hi[None])  # (N,B,3)
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=2)
        inside = np.minimum(q.max(axis=2), 0.0)
        d = (outside + inside).min(axis=1)
        return d[0] if single else d

    def distance(self, p) -> np.ndarray:
        """Расстояние до ближайшего препятствия или земли (z=0), знаковое."""
        P = np.asarray(p, float)
        z = P[..., 2]
        return np.minimum(self.distance_boxes(P), z)

    def is_collision(self, p, r: float):
        return self.distance(p) < r

    def segment_free(self, a, b, r: float, step: float = 1.0) -> bool:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        pts = a[None] + (b - a)[None] * np.linspace(0, 1, n + 1)[:, None]
        return bool(np.all(self.distance(pts) >= r))

    def surface_height(self, x: float, y: float) -> float:
        """Высота поверхности под (x,y): крыша здания или 0."""
        h = 0.0
        for b in self.boxes:
            if b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1:
                h = max(h, b.h)
        return h

    def surface_range(self, x0: float, x1: float, y0: float, y1: float) -> tuple[float, float]:
        """(min, max) высоты поверхности в прямоугольнике [x0,x1]x[y0,y1].
        max - точно (наибольшая крыша, пересекающая прямоугольник). min - консервативно: высота крыши,
        если прямоугольник целиком внутри одного здания, иначе 0 (покрытие несколькими зданиями
        не учитывается, это занижает min и только увеличивает число отброшенных измерений)."""
        if not self.boxes:
            return 0.0, 0.0
        lo, hi = self.lo, self.hi
        overlap = (lo[:, 0] <= x1) & (hi[:, 0] >= x0) & (lo[:, 1] <= y1) & (hi[:, 1] >= y0)
        h_max = float(hi[overlap, 2].max()) if overlap.any() else 0.0
        inside = (lo[:, 0] <= x0) & (hi[:, 0] >= x1) & (lo[:, 1] <= y0) & (hi[:, 1] >= y1)
        h_min = float(hi[inside, 2].max()) if inside.any() else 0.0
        return h_min, h_max

    # ------------------------------------------------------------ ESDF (сетка)
    def _build_esdf(self) -> None:
        r = self.res
        self.eorigin = self.bmin.copy()
        self.en = np.ceil((self.bmax - self.bmin) / r).astype(int) + 1
        xs = self.bmin[0] + np.arange(self.en[0]) * r
        ys = self.bmin[1] + np.arange(self.en[1]) * r
        zs = self.bmin[2] + np.arange(self.en[2]) * r
        d = np.broadcast_to(zs[None, None, :], tuple(self.en)).astype(np.float32).copy()  # земля
        for lo, hi in zip(self.lo, self.hi):  # по зданию: осевое разделение, без массива (N,B,3)
            qx = np.maximum(lo[0] - xs, xs - hi[0])[:, None, None]
            qy = np.maximum(lo[1] - ys, ys - hi[1])[None, :, None]
            qz = np.maximum(lo[2] - zs, zs - hi[2])[None, None, :]
            out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
            ins = np.minimum(np.maximum(np.maximum(qx, qy), qz), 0)
            np.minimum(d, (out + ins).astype(np.float32), out=d)
        self.esdf = d

    def esdf_at(self, p) -> np.ndarray:
        """Трилинейная интерполяция ESDF (быстро). Вне сетки - значение у границы."""
        P = np.asarray(p, float)
        single = P.ndim == 1
        P2 = P.reshape(-1, 3)
        u = np.clip((P2 - self.eorigin) / self.res, 0, self.en - 1.000001)
        i0 = np.floor(u).astype(int)
        f = u - i0
        out = 0.0
        for dx in (0, 1):
            wx = f[:, 0] if dx else 1 - f[:, 0]
            for dy in (0, 1):
                wy = f[:, 1] if dy else 1 - f[:, 1]
                for dz in (0, 1):
                    wz = f[:, 2] if dz else 1 - f[:, 2]
                    out = out + wx * wy * wz * self.esdf[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
        return out[0] if single else out

    def esdf_grad(self, p, eps: float = None) -> np.ndarray:
        """Градиент расстояния (направление от препятствия), центральные разности по ESDF."""
        e = eps or self.res
        p = np.asarray(p, float)
        g = np.zeros(3)
        for k in range(3):
            d = np.zeros(3)
            d[k] = e
            g[k] = (self.esdf_at(p + d) - self.esdf_at(p - d)) / (2 * e)
        n = np.linalg.norm(g)
        return g / n if n > 1e-9 else g
