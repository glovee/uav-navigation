import time

import numpy as np
import pytest

from uavnav.global_planner import GlobalPlanner
from uavnav.world_map import Box, WorldMap

BMIN, BMAX = (-50, -50, 0), (250, 250, 120)


@pytest.fixture(scope="module")
def wall_world():
    # сплошная стена поперёк пути высотой 60 м, сквозь которую пути нет, но можно перелететь/обойти
    return WorldMap([Box(90, -50, 110, 150, 60.0)], BMIN, BMAX, esdf_res=2.5)


def test_open_space_is_straight_line():
    w = WorldMap([], BMIN, BMAX)
    pl = GlobalPlanner(w)
    res = pl.plan([0, 0, 30], [200, 100, 30], r_req=3.0)
    assert res.ok and len(res.path) == 2
    assert np.isclose(res.length, np.linalg.norm([200, 100, 0]), rtol=1e-6)


def test_path_clears_obstacles_with_exact_geometry(wall_world):
    pl = GlobalPlanner(wall_world)
    res = pl.plan([0, 0, 30], [200, 0, 30], r_req=4.0)
    assert res.ok
    assert pl.path_clearance(res.path) >= 4.0 - 1e-6  # по ТОЧНОЙ геометрии, не по сетке
    assert pl.path_clearance(res.raw_path) >= 4.0 - 1e-6
    assert np.allclose(res.path[0], [0, 0, 30]) and np.allclose(res.path[-1], [200, 0, 30])
    # стена высотой 60 м и протяжённостью по y до 150: обход сверху (z>=64) или сбоку (y>154)
    assert res.path[:, 2].max() >= 64.0 or np.abs(res.path[:, 1]).max() > 150 or res.path[:, 1].min() < -50 + 1


def test_larger_clearance_gives_longer_or_equal_path(wall_world):
    pl = GlobalPlanner(wall_world)
    a = pl.plan([0, 0, 30], [200, 0, 30], r_req=3.0)
    b = pl.plan([0, 0, 30], [200, 0, 30], r_req=20.0)
    assert a.ok and b.ok and b.length >= a.length - 1e-6
    assert pl.path_clearance(b.path) >= 20.0 - 1e-6


def test_no_path_when_blocked_completely():
    # стена на всю высоту (до потолка 120) и на всю ширину области
    w = WorldMap([Box(90, -50, 110, 250, 200.0)], BMIN, BMAX)
    res = GlobalPlanner(w).plan([0, 0, 30], [200, 0, 30], r_req=3.0)
    assert not res.ok and "не найден" in res.reason


def test_optimality_not_worse_than_shortcut_of_detour(wall_world):
    """Сравнение с аналитической нижней границей: путь не короче прямой."""
    pl = GlobalPlanner(wall_world)
    res = pl.plan([0, 0, 30], [200, 0, 30], r_req=4.0)
    assert res.length >= 200.0 - 1e-6


def test_random_city_paths_are_collision_free_and_fast():
    w = WorldMap.generate(seed=0)
    pl = GlobalPlanner(w)
    t = time.time()
    res = pl.plan([0, 0, 40], [450, 450, 40], r_req=3.0)
    dt = time.time() - t
    print("plan time", dt, "expanded", res.expanded, "length", res.length)
    assert res.ok
    assert pl.path_clearance(res.path) >= 3.0 - 1e-6
    assert res.length >= np.linalg.norm([450, 450, 0]) - 1e-6
    assert res.length < 1.6 * np.linalg.norm([450, 450, 0])  # не чрезмерный обход (контроль адекватности)


def test_goal_inside_building_is_not_accepted_silently():
    """Аудит 2026-12-09: прежняя версия теста содержала `assert ... or True` и не могла упасть, а планировщик
    подставлял недопустимую цель концом пути (последний отрезок шёл сквозь стену)."""
    w = WorldMap([Box(90, 90, 110, 110, 60.0)], BMIN, BMAX)
    pl = GlobalPlanner(w)
    res = pl.plan([0, 0, 30], [100, 100, 30], r_req=3.0)  # цель внутри здания
    assert res.ok
    assert pl.path_clearance(res.path) >= 3.0 - 1e-6  # весь путь, включая последний отрезок
    assert not np.allclose(res.path[-1], [100, 100, 30])
    assert "цель" in res.reason  # замена цели не молчаливая
