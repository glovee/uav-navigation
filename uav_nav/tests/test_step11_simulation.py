"""Шаг 11 (smoke). Сквозная миссия с потерей GNSS на штатных параметрах долетает и садится в B.
Это не критерий приёмки, а проверка, что контур собран правильно."""
import numpy as np

from uavnav.simulation import SimConfig, run


def test_default_mission_through_gnss_zone_lands_at_goal():
    r = run(SimConfig())
    print(r["outcome"], r["reason"], "flight", r["flight_time"], "s")
    assert r["outcome"] == "success", r["reason"]
    assert r["min_clearance"] > 0.6  # корпус не касался зданий (истинная геометрия)
    log = r["log"]
    assert not all(log["gnss"]) and log["gnss"][-1]  # дрон прошёл зону без GNSS и вышел из неё
    assert any("смена погоды" in e for _, e in r["events"])
    # дрон знал не истину: оценка отличается от истины (иначе - утечка истины в контур)
    diff = np.linalg.norm(np.array(log["p"]) - np.array(log["p_est"]), axis=1)
    assert diff.max() > 0.05


def test_lands_when_path_ends_above_goal_altitude():
    """Регрессия 2026-12-09: при порывах 4 м/с глобальный путь кончался на 50 м над B (цель 40 м),
    по 3D-критерию прибытия дрон висел над B до t_max. Прибытие теперь по горизонтали."""
    r = run(SimConfig(gust_std=4.0, t_max=250))
    assert r["outcome"] == "success", r["reason"]


def test_recovery_maneuvers_logged_and_incidents_have_truth():
    r = run(SimConfig(payload_kg=5, gust_std=3, recovery=True, t_max=150))
    ev = " ".join(e for _, e in r["events"])
    assert "восстановление 1/3" in ev and "ABORT_LAND" in ev  # тяги не хватает: манёвры не помогли, посадка
    kinds = [x["type"] for x in r["incidents"]]
    assert "hold" in kinds and "recovery" in kinds and "abort_land" in kinds
    assert all("true_pos" in x and "nav_error" in x for x in r["incidents"])

