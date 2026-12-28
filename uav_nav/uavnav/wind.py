"""WindField: облегчённая пространственно-временная модель ветра.

Соглашения (см. ASSUMPTIONS.md):
  * мировая система ENU: x=восток, y=север, z=вверх, СИ;
  * возвращается скорость воздушной массы ОТНОСИТЕЛЬНО ЗЕМЛИ (м/с);
    скорость относительно воздуха считает только динамика БПЛА;
  * время t - виртуальное время симуляции (с), без состояния: ветер является
    чистой функцией (x, y, z, t), поэтому не зависит от шага и частоты запросов.

Модель: регулярная сетка узлов с шагом cell_size (по умолчанию 5 м).
В каждом узле по каждой оси хранится 1 + 2K чисел: среднее значение и
коэффициенты (a_k, b_k) K гармоник порыва:

    w_axis(node, t) = m + sum_k [ a_k*cos(2*pi*f_k*t) + b_k*sin(2*pi*f_k*t) ]

Частоты f_k общие для оси, коэффициенты - гладкие случайные поля по
пространству. Так как формула линейна по коэффициентам, достаточно один раз
трилинейно проинтерполировать коэффициенты между 8 соседними узлами и затем
свернуть их с временным базисом. Стоимость запроса не зависит от размера сетки.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindParams:
    """Параметры ветра. Все скорости в м/с."""

    mean_wind: tuple = (4.0, 2.0, 0.0)  # осреднённый ветер на опорной высоте (E, N, U)
    mean_spatial_std: float = 1.2  # пространственная неоднородность среднего (горизонт.)
    gust_std: float = 1.2  # среднеквадратичная амплитуда порывов (горизонт.)
    vertical_ratio: float = 0.2  # доля вертикальной составляющей от горизонтальной
    gust_period_range: tuple = (4.0, 20.0)  # периоды порывов, с
    n_harmonics: int = 2  # K
    smoothing_passes: int = 3  # степень пространственной сглаженности
    shear_exponent: float = 0.14  # степенной профиль ветра по высоте
    ref_height: float = 10.0  # опорная высота, м
    min_height: float = 1.0  # нижний предел высоты для профиля, м


def _smooth(field: np.ndarray, passes: int) -> np.ndarray:
    """Сглаживание окном 3 вдоль осей 0,1,2 (края дублируются)."""
    out = field
    for _ in range(passes):
        for axis in range(3):
            pad = [(0, 0)] * out.ndim
            pad[axis] = (1, 1)
            p = np.pad(out, pad, mode="edge")
            sl = [slice(None)] * out.ndim
            lo, mid, hi = list(sl), list(sl), list(sl)
            lo[axis], mid[axis], hi[axis] = slice(0, -2), slice(1, -1), slice(2, None)
            out = (p[tuple(lo)] + p[tuple(mid)] + p[tuple(hi)]) / 3.0
    return out


def _standardize(field: np.ndarray) -> np.ndarray:
    """Привести к нулевому среднему и единичному std (после сглаживания std падает)."""
    f = field - field.mean()
    s = f.std()
    return f / s if s > 0 else f


class WindField:
    def __init__(self, bounds_min, bounds_max, cell_size: float = 5.0, seed: int = 0,
                 params: WindParams | None = None):
        self.params = params or WindParams()
        self.cell = float(cell_size)
        self.origin = np.asarray(bounds_min, dtype=float).reshape(3)
        bmax = np.asarray(bounds_max, dtype=float).reshape(3)
        extent = bmax - self.origin
        if cell_size <= 0 or np.any(extent <= 0):
            raise ValueError("cell_size > 0 и bounds_max > bounds_min по всем осям")
        self.n = np.ceil(extent / self.cell).astype(int) + 1  # число узлов по осям
        self.bounds_min = self.origin
        self.bounds_max = self.origin + (self.n - 1) * self.cell  # покрытая область
        self.seed = seed
        self._build()

    # ---------------------------------------------------------------- build
    def _build(self) -> None:
        P = self.params
        K = P.n_harmonics
        rng = np.random.default_rng(self.seed)
        nx, ny, nz = self.n
        C = 1 + 2 * K
        axis_scale = np.array([1.0, 1.0, P.vertical_ratio])

        # 1) среднее: глобальный ветер * профиль по высоте + гладкое случайное поле
        z = self.origin[2] + np.arange(nz) * self.cell
        shear = (np.maximum(z, P.min_height) / P.ref_height) ** P.shear_exponent
        mean = np.zeros((nx, ny, nz, 3))
        mean += np.asarray(P.mean_wind, dtype=float)[None, None, None, :]
        mean[..., 0:2] *= shear[None, None, :, None]
        noise = _standardize(_smooth(rng.standard_normal((nx, ny, nz, 3)), P.smoothing_passes))
        mean += noise * (P.mean_spatial_std * axis_scale)

        # 2) порывы: гладкие поля коэффициентов a_k, b_k
        s = P.gust_std / np.sqrt(K)  # std одной компоненты, суммарная std порыва = gust_std
        coef = np.zeros((nx, ny, nz, 3, C))
        coef[..., 0] = mean
        for j in range(2 * K):
            g = _standardize(_smooth(rng.standard_normal((nx, ny, nz, 3)), P.smoothing_passes))
            coef[..., 1 + j] = g * (s * axis_scale)
        self._coef = coef.astype(np.float32)  # экономия памяти

        # 3) частоты порывов (общие для оси), из диапазона периодов
        pmin, pmax = P.gust_period_range
        periods = rng.uniform(pmin, pmax, size=(3, K))
        self._omega = 2.0 * np.pi / periods  # рад/с, форма (3, K)

    # ---------------------------------------------------------------- query
    def _basis(self, t: float) -> np.ndarray:
        """Временной базис (3, 1+2K): [1, cos(w1 t)..., sin(w1 t)...]."""
        wt = self._omega * float(t)
        return np.concatenate([np.ones((3, 1)), np.cos(wt), np.sin(wt)], axis=1)

    def _interp_coef(self, pos: np.ndarray) -> np.ndarray:
        """Трилинейная интерполяция коэффициентов -> (N, 3, C). Вне области: зажим к границе."""
        u = (pos - self.origin) / self.cell
        u = np.clip(u, 0.0, (self.n - 1).astype(float))
        i0 = np.minimum(np.floor(u).astype(int), self.n - 2)
        f = u - i0
        out = 0.0
        for dx in (0, 1):
            wx = f[:, 0] if dx else 1.0 - f[:, 0]
            for dy in (0, 1):
                wy = f[:, 1] if dy else 1.0 - f[:, 1]
                for dz in (0, 1):
                    wz = f[:, 2] if dz else 1.0 - f[:, 2]
                    node = self._coef[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]  # (N,3,C)
                    out = out + (wx * wy * wz)[:, None, None] * node
        return out

    def wind(self, pos, t: float) -> np.ndarray:
        """Скорость воздушной массы относительно земли, ENU, м/с.

        pos: (3,) или (N,3), м. t: скаляр, с. Результат той же формы, что pos.
        Вне покрытой области позиция зажимается к границе (константная экстраполяция).
        """
        p = np.asarray(pos, dtype=float)
        single = p.ndim == 1
        p2 = p.reshape(-1, 3)
        c = self._interp_coef(p2)
        w = np.einsum("nac,ac->na", c, self._basis(t))
        return w[0] if single else w

    def mean_wind_at(self, pos) -> np.ndarray:
        """Осреднённый (без порывов) ветер в точке."""
        p = np.asarray(pos, dtype=float)
        single = p.ndim == 1
        c = self._interp_coef(p.reshape(-1, 3))[..., 0]
        return c[0] if single else c

    def contains(self, pos) -> np.ndarray:
        p = np.asarray(pos, dtype=float)
        return np.all((p >= self.bounds_min) & (p <= self.bounds_max), axis=-1)

    @property
    def memory_bytes(self) -> int:
        return int(self._coef.nbytes)
