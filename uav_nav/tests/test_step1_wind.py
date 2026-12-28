import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uavnav.wind import WindField, WindParams  # noqa: E402

BMIN, BMAX = (0, 0, 0), (100, 100, 50)


@pytest.fixture(scope="module")
def wf():
    return WindField(BMIN, BMAX, cell_size=5.0, seed=42)


# ------------------------------------------------------------ математика
def test_grid_size_and_cell(wf):
    assert wf.cell == 5.0
    assert tuple(wf.n) == (21, 21, 11)
    assert np.allclose(wf.bounds_max, [100, 100, 50])


def test_grid_covers_non_multiple_bounds():
    w = WindField((0, 0, 0), (12, 7, 3), cell_size=5.0)
    assert np.all(w.bounds_max >= [12, 7, 3])


def test_value_at_node_equals_node_value(wf):
    """В узле сетки интерполяция даёт значение узла (в пределах float32)."""
    t = 3.7
    pos = np.array([[10, 20, 15], [0, 0, 0], [100, 100, 50]], float)
    got = wf.wind(pos, t)
    basis = wf._basis(t)
    for p, g in zip(pos, got):
        i = (p / 5).astype(int)
        exp = np.einsum("ac,ac->a", wf._coef[tuple(i)].astype(float), basis)
        assert np.allclose(g, exp, atol=1e-9)


def test_trilinear_exact_midpoint(wf):
    """Середина ребра между узлами = среднее двух узлов (линейность)."""
    t = 1.3
    a = wf.wind([10, 20, 15], t)
    b = wf.wind([15, 20, 15], t)
    m = wf.wind([12.5, 20, 15], t)
    assert np.allclose(m, (a + b) / 2, atol=1e-6)


def test_cell_centre_equals_mean_of_8_corners(wf):
    t = 2.2
    corners = [[10 + dx, 20 + dy, 15 + dz] for dx in (0, 5) for dy in (0, 5) for dz in (0, 5)]
    c = wf.wind(corners, t).mean(axis=0)
    assert np.allclose(wf.wind([12.5, 22.5, 17.5], t), c, atol=1e-6)


def test_temporal_gust_std_matches_parameter():
    """Среднеквадратичная амплитуда порыва по времени ~ gust_std."""
    p = WindParams(gust_std=1.2)
    w = WindField((0, 0, 0), (60, 60, 60), seed=3, params=p)
    g = np.stack([(i, j, k) for i in range(0, 61, 5) for j in range(0, 61, 5)
                  for k in range(0, 61, 5)]).astype(float)
    ts = np.linspace(0, 3000, 6000)
    series = np.stack([w.wind(g, t)[:, 0] for t in ts])  # (T, N)
    var_t = series.var(axis=0).mean()
    assert np.sqrt(var_t) == pytest.approx(1.2, rel=0.10)


# ------------------------------------------------------------ программный
def test_shapes(wf):
    assert wf.wind([1, 2, 3], 0.0).shape == (3,)
    assert wf.wind(np.zeros((7, 3)), 0.0).shape == (7, 3)
    assert wf.mean_wind_at([1, 2, 3]).shape == (3,)


def test_deterministic_same_seed_and_different_seed():
    a = WindField(BMIN, BMAX, seed=7)
    b = WindField(BMIN, BMAX, seed=7)
    c = WindField(BMIN, BMAX, seed=8)
    p = np.array([[33.3, 12.1, 20.0], [77.7, 55.5, 5.0]])
    assert np.array_equal(a.wind(p, 12.3), b.wind(p, 12.3))
    assert not np.allclose(a.wind(p, 12.3), c.wind(p, 12.3))


def test_stateless_query_order_does_not_matter(wf):
    p = [40.0, 40.0, 20.0]
    first = wf.wind(p, 10.0)
    wf.wind(p, 99.0)
    wf.wind([1, 1, 1], 0.5)
    assert np.array_equal(first, wf.wind(p, 10.0))


def test_batch_equals_single(wf):
    pts = np.random.default_rng(0).uniform([0, 0, 0], [100, 100, 50], (50, 3))
    batch = wf.wind(pts, 4.4)
    single = np.stack([wf.wind(p, 4.4) for p in pts])
    assert np.allclose(batch, single)


def test_out_of_bounds_is_clamped_and_finite(wf):
    far = wf.wind([-1e4, 1e4, 1e5], 5.0)
    edge = wf.wind([0, 100, 50], 5.0)
    assert np.all(np.isfinite(far)) and np.allclose(far, edge)
    assert not wf.contains([-1, 0, 0])
    assert wf.contains([50, 50, 25])


def test_invalid_arguments():
    with pytest.raises(ValueError):
        WindField((0, 0, 0), (10, 10, 10), cell_size=0)
    with pytest.raises(ValueError):
        WindField((0, 0, 0), (0, 10, 10))


def test_performance_and_memory():
    w = WindField((0, 0, 0), (500, 500, 120), seed=1)
    pts = np.random.default_rng(1).uniform([0, 0, 0], [500, 500, 120], (10000, 3))
    t0 = time.perf_counter()
    w.wind(pts, 1.0)
    dt = time.perf_counter() - t0
    assert dt < 0.5, f"слишком медленно: {dt:.3f} с на 10000 точек"
    assert w.memory_bytes < 50e6, "поле 500x500x120 м не должно занимать >50 МБ"
    one = np.array([250.0, 250.0, 60.0])
    t0 = time.perf_counter()
    for k in range(2000):
        w.wind(one, k * 0.005)
    per_call = (time.perf_counter() - t0) / 2000
    assert per_call < 2e-3, f"запрос одной точки {per_call*1e6:.0f} мкс"


# ------------------------------------------------------------ физический
def test_spatial_nonuniformity(wf):
    pts = np.random.default_rng(2).uniform([0, 0, 10], [100, 100, 50], (500, 3))
    w = wf.mean_wind_at(pts)
    assert w[:, 0].std() > 0.3 and w[:, 1].std() > 0.3


def test_time_variation_at_fixed_point(wf):
    p = [50, 50, 25]
    series = np.array([wf.wind(p, t) for t in np.linspace(0, 120, 400)])
    assert series[:, 0].std() > 0.5


def test_continuity_in_space_and_time(wf):
    """Малое смещение (1 см) или малый шаг времени (5 мс) даёт малое изменение."""
    pts = np.random.default_rng(3).uniform([1, 1, 1], [99, 99, 49], (500, 3))
    d = wf.wind(pts + [0.01, 0, 0], 5.0) - wf.wind(pts, 5.0)
    assert np.abs(d).max() < 0.05  # градиент < 5 м/с на метр
    dt_change = wf.wind(pts, 5.005) - wf.wind(pts, 5.0)
    assert np.abs(dt_change).max() < 0.05  # ускорение ветра < 10 м/с^2


def test_vertical_shear_mean_wind_grows_with_height():
    p = WindParams(mean_spatial_std=0.0, gust_std=0.0)
    w = WindField((0, 0, 0), (50, 50, 100), seed=5, params=p)
    s_low = np.linalg.norm(w.mean_wind_at([25, 25, 5])[:2])
    s_high = np.linalg.norm(w.mean_wind_at([25, 25, 100])[:2])
    assert s_high > s_low
    expected = (100 / 5) ** 0.14
    assert s_high / s_low == pytest.approx(expected, rel=0.02)


def test_vertical_component_smaller_than_horizontal(wf):
    pts = np.random.default_rng(4).uniform([0, 0, 0], [100, 100, 50], (2000, 3))
    w = wf.wind(pts, 7.0)
    assert np.abs(w[:, 2]).mean() < 0.5 * np.abs(w[:, :2]).mean()


def test_plausible_magnitude_for_courier_drone(wf):
    """Скорость ветра в пределах рабочего диапазона дрона (порывы до ~15 м/с)."""
    pts = np.random.default_rng(5).uniform([0, 0, 0], [100, 100, 50], (2000, 3))
    speeds = [np.linalg.norm(wf.wind(pts, t), axis=1) for t in np.linspace(0, 200, 40)]
    speeds = np.concatenate(speeds)
    assert speeds.max() < 15.0
    assert 2.0 < speeds.mean() < 8.0


def test_calm_when_all_zero_params():
    p = WindParams(mean_wind=(0, 0, 0), mean_spatial_std=0.0, gust_std=0.0)
    w = WindField(BMIN, BMAX, params=p)
    assert np.allclose(w.wind([10, 10, 10], 3.0), 0.0)
