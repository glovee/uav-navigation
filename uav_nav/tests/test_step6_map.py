import numpy as np

from uavnav.world_map import Box, WorldMap

BMIN, BMAX = (-50, -50, 0), (150, 150, 100)


def simple():
    return WorldMap([Box(40, 40, 60, 60, 30.0)], BMIN, BMAX, esdf_res=2.5)


def test_distance_outside_face_edge_corner_inside():
    m = simple()
    assert np.isclose(m.distance([30, 50, 10]), 10.0)  # до грани
    assert np.isclose(m.distance([50, 50, 40]), 10.0)  # над крышей: min(до крыши 10, до земли 40)
    assert np.isclose(m.distance([30, 30, 25]), np.hypot(10, 10))  # до ребра
    assert np.isclose(m.distance([30, 30, 40]), min(np.sqrt(10**2 + 10**2 + 10**2), 40))  # до угла
    assert m.distance([50, 50, 15]) < 0  # внутри здания
    assert np.isclose(m.distance([50, 50, 15]), -10.0)  # до ближайшей грани (x=40/60 -> 10)


def test_ground_is_obstacle():
    m = simple()
    assert np.isclose(m.distance([0, 0, 5]), 5.0)
    assert m.is_collision([0, 0, 0.3], 0.5) and not m.is_collision([0, 0, 1.0], 0.5)


def test_vectorized_matches_scalar():
    m = WorldMap.generate(seed=1, n_buildings=10, bounds_min=BMIN, bounds_max=BMAX)
    rng = np.random.default_rng(0)
    pts = rng.uniform(BMIN, BMAX, (50, 3))
    d = m.distance(pts)
    assert np.allclose(d, [m.distance(p) for p in pts])


def test_surface_height():
    m = simple()
    assert m.surface_height(50, 50) == 30.0 and m.surface_height(0, 0) == 0.0


def test_surface_range_matches_sampling_and_is_conservative():
    m = WorldMap.generate(seed=3, n_buildings=20, bounds_min=BMIN, bounds_max=BMAX)
    rng = np.random.default_rng(0)
    for _ in range(200):
        x0, y0 = rng.uniform(-40, 140, 2)
        x1, y1 = x0 + rng.uniform(0, 30), y0 + rng.uniform(0, 30)
        lo, hi = m.surface_range(x0, x1, y0, y1)
        hs = [m.surface_height(x, y) for x in np.linspace(x0, x1, 25) for y in np.linspace(y0, y1, 25)]
        assert hi >= max(hs) - 1e-9 and lo <= min(hs) + 1e-9  # охватывает выборку (консервативно)
        assert np.isclose(hi, max(hs)) or hi > max(hs)
    simple_m = simple()
    assert simple_m.surface_range(45, 55, 45, 55) == (30.0, 30.0)  # целиком на крыше: однозначно
    assert simple_m.surface_range(30, 50, 45, 55) == (0.0, 30.0)  # край крыши: неоднозначно


def test_segment_free_detects_wall():
    m = simple()
    assert not m.segment_free([0, 50, 10], [100, 50, 10], 1.0)
    assert m.segment_free([0, 50, 50], [100, 50, 50], 1.0)  # над крышей
    assert not m.segment_free([0, 50, 50], [100, 50, 50], 25.0)  # но не с таким запасом


def test_esdf_matches_exact_within_resolution_bound():
    m = WorldMap.generate(seed=2, n_buildings=15, bounds_min=BMIN, bounds_max=BMAX, esdf_res=2.5)
    rng = np.random.default_rng(1)
    pts = rng.uniform(np.array(BMIN) + 1, np.array(BMAX) - 1, (3000, 3))
    err = m.esdf_at(pts) - m.distance(pts)
    # граница погрешности билинейной интерполяции 1-Липшицевой функции: <= res*sqrt(3)/2
    assert np.abs(err).max() <= m.res * np.sqrt(3) / 2 + 1e-6
    # на узлах сетки совпадение точное (float32)
    node = np.array(BMIN) + np.array([10, 20, 8]) * m.res
    assert np.isclose(m.esdf_at(node), m.distance(node), atol=1e-3)


def test_esdf_grad_points_away_from_obstacle():
    m = simple()
    g = m.esdf_grad([30, 50, 20])
    assert g[0] < -0.8  # от здания в -x


def test_generate_is_reproducible_and_keeps_keepout():
    a = WorldMap.generate(seed=5)
    b = WorldMap.generate(seed=5)
    c = WorldMap.generate(seed=6)
    assert [x.__dict__ for x in a.boxes] == [x.__dict__ for x in b.boxes]
    assert [x.__dict__ for x in a.boxes] != [x.__dict__ for x in c.boxes]
    for pt in [(0, 0), (450, 450)]:
        for bx in a.boxes:
            dx = max(bx.x0 - pt[0], 0, pt[0] - bx.x1)
            dy = max(bx.y0 - pt[1], 0, pt[1] - bx.y1)
            assert np.hypot(dx, dy) >= 30.0
    assert all(b.h <= 100.0 for b in a.boxes)  # ниже потолка 120 м

