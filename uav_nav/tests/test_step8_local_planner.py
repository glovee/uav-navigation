"""Шаг 8. Локальный планировщик: математическая, программная и физическая проверка.

Пороги здесь - численные допуски дискретизации и следствия самих ограничений (v_max, a_max, r_req),
а не критерии приёмки (см. ASSUMPTIONS п.8).
"""
import math

import numpy as np
import pytest

from uavnav.common import DT, G, GRAV, quat_to_rot, rot_to_quat
from uavnav.dynamics import QuadParams, Quadrotor, State
from uavnav.local_planner import LocalPlanner, LocalPlannerParams, Trajectory
from uavnav.world_map import Box, WorldMap
from uavnav.wind import WindField

BMIN, BMAX = (-50, -50, 0), (250, 250, 120)
PRM = LocalPlannerParams()


@pytest.fixture(scope="module")
def empty():
    return WorldMap([], BMIN, BMAX)


def full(lp, pts, v0=0.0, r_req=3.0, wind=None):
    tr, info = lp.build_trajectory(pts, v0, 0.0, r_req, wind, horizon=1e9)
    assert tr is not None, info["reason"]
    return tr, info


def speeds(tr):
    return np.linalg.norm(tr.v, axis=1)


# ================================================================ математика
def test_straight_line_matches_analytic_trapezoid(empty):
    """Разгон-крейсер-торможение: T = L/v + v/a (L >= v^2/a); треугольный профиль: T = 2*sqrt(L/a)."""
    lp = LocalPlanner(empty, [200, 0, 30])
    tr, info = full(lp, [[0, 0, 30], [200, 0, 30]])
    assert info["total_time"] == pytest.approx(200 / 15 + 15 / 5, rel=1e-9)
    assert speeds(tr).max() == pytest.approx(15.0, rel=1e-9)
    tr, info = full(lp, [[0, 0, 30], [20, 0, 30]])
    assert info["total_time"] == pytest.approx(2 * math.sqrt(20 / 5), rel=1e-6)
    assert np.allclose(tr.p[0], [0, 0, 30]) and np.allclose(tr.p[-1], [20, 0, 30])
    assert np.allclose(tr.v[-1], 0) and np.allclose(tr.v[0], 0)


def test_trajectory_is_kinematically_consistent(empty):
    """p, v, a согласованы: интеграл a даёт v, интеграл v даёт p (метод трапеций)."""
    lp = LocalPlanner(empty, [0, 0, 0])
    tr, _ = full(lp, [[0, 0, 20], [80, 0, 20], [80, 60, 50], [0, 120, 50]])
    dt = np.diff(tr.t)
    assert np.allclose(dt[:-1], DT) and dt[-1] <= DT + 1e-12  # единый шаг 5 мс
    v_int = tr.v[0] + np.r_[np.zeros((1, 3)), np.cumsum(0.5 * (tr.a[1:] + tr.a[:-1]) * dt[:, None], axis=0)]
    p_int = tr.p[0] + np.r_[np.zeros((1, 3)), np.cumsum(0.5 * (tr.v[1:] + tr.v[:-1]) * dt[:, None], axis=0)]
    assert np.abs(v_int - tr.v).max() < 0.05  # м/с на ~30 с полёта
    assert np.abs(p_int - tr.p).max() < 0.5  # м


def test_limits_hold_on_random_3d_polylines(empty):
    rng = np.random.default_rng(1)
    lp = LocalPlanner(empty, [0, 0, 0])
    for _ in range(8):
        pts = np.c_[rng.uniform(0, 200, (5, 2)), rng.uniform(10, 100, 5)]
        v0 = float(rng.uniform(0, 10))
        tr, _ = full(lp, pts, v0=v0)
        assert speeds(tr).max() <= PRM.v_max_ground + 1e-6
        # первый отсчёт может нести скачок, если v0 не согласована с кривизной; проверяем остальное
        assert np.linalg.norm(tr.a[1:], axis=1).max() <= PRM.a_max * 1.01
        assert np.allclose(tr.p[0], pts[0]) and np.allclose(tr.p[-1], pts[-1], atol=1e-9)
        assert speeds(tr)[0] == pytest.approx(v0, abs=1e-9) and speeds(tr)[-1] == 0.0


def test_corner_blend_is_G2(empty):
    """Касательная непрерывна, кривизна на стыках с прямыми ~0 (нет скачка ускорения от геометрии)."""
    lp = LocalPlanner(empty, [0, 0, 0])
    _, info = full(lp, [[0, 0, 30], [100, 0, 30], [100, 100, 30]])
    D = info["dense"]
    turn = np.arccos(np.clip(np.einsum("ij,ij->i", D.T[1:], D.T[:-1]), -1, 1))
    assert turn.max() <= D.kappa.max() * (D.s[1] - D.s[0]) * 1.5 + 1e-9  # нет изломов
    blend = np.flatnonzero(D.piece == 1)
    i0, i1 = blend[0], blend[-1]
    kmax = D.kappa[blend].max()
    assert D.kappa[i0] < 0.05 * kmax and D.kappa[i1] < 0.05 * kmax
    assert np.abs(np.diff(D.kappa[blend])).max() < 0.05 * kmax  # кривизна меняется плавно


def test_blend_shrinks_to_keep_exact_clearance():
    """Здание во внутреннем углу: большое сглаживание прошло бы сквозь него -> длина сглаживания уменьшается."""
    w = WorldMap([Box(80, 5, 95, 20, 60.0)], BMIN, BMAX)
    lp = LocalPlanner(w, [0, 0, 0])
    poly = [[0, 0, 30], [100, 0, 30], [100, 100, 30]]
    tr, info = full(lp, poly, r_req=3.0)
    D = info["dense"]
    assert w.distance(D.p).min() >= 3.0 - 1e-6
    assert w.distance(tr.p).min() >= 3.0 - 0.05  # отсчёты по времени - интерполяция плотного пути
    assert len(D.stops) == 0 and speeds(tr).min() == 0.0 and np.sort(speeds(tr))[2] > 0
    # без здания сглаживание длиннее (угол срезается сильнее)
    _, info0 = full(LocalPlanner(WorldMap([], BMIN, BMAX), [0, 0, 0]), poly)
    assert (info0["dense"].piece == 1).sum() > (D.piece == 1).sum()


# ================================================================ ветер
@pytest.mark.parametrize("wind,expect", [((-6, 0, 0), 9.0), ((6, 0, 0), 15.0), ((0, 9, 0), 12.0)])
def test_wind_limits_air_and_ground_speed(empty, wind, expect):
    lp = LocalPlanner(empty, [0, 0, 0])
    tr, _ = full(lp, [[0, 0, 30], [220, 0, 30]], wind=np.array(wind, float))
    v_air = np.linalg.norm(tr.v - np.array(wind), axis=1)
    assert speeds(tr).max() == pytest.approx(expect, rel=1e-6)  # аналитика: |v*T - w| = 15
    assert v_air.max() <= PRM.v_max_air + 1e-6
    assert speeds(tr).max() <= PRM.v_max_ground + 1e-9


def test_gust_margin_reduces_airspeed(empty):
    lp = LocalPlanner(empty, [0, 0, 0], LocalPlannerParams(gust_margin=2.4))
    tr, _ = full(lp, [[0, 0, 30], [220, 0, 30]], wind=np.array([-6.0, 0, 0]))
    assert speeds(tr).max() == pytest.approx(15 - 2.4 - 6, rel=1e-6)


def test_wind_stronger_than_airspeed_limit_is_reported(empty):
    lp = LocalPlanner(empty, [200, 0, 30])
    plan = lp.update(0.0, [0, 0, 30], [3, 0, 0], [0.3] * 3, [0.02] * 3, wind=np.array([-16.0, 0, 0]))
    assert not plan.ok and "ветер" in plan.reason
    assert speeds(plan.traj)[-1] == 0.0  # выдана траектория торможения
    assert np.allclose(plan.traj.p[0], [0, 0, 30])


# ================================================================ физика (модель dynamics.py)
def test_drag_model_matches_dynamics(empty):
    lp = LocalPlanner(empty, [0, 0, 0])
    quad = Quadrotor(QuadParams())
    rng = np.random.default_rng(0)
    for vb in rng.normal(0, 8, (20, 3)):
        assert np.allclose(lp.aero_force_body(vb[None])[0], quad.aero_force_body(vb), atol=1e-12)


def test_required_thrust_balances_dynamics(empty):
    """Тяга и ориентация из required_thrust, подставленные в Quadrotor._deriv, дают заданное ускорение."""
    lp = LocalPlanner(empty, [0, 0, 0])
    qp = QuadParams()
    thr, tilt = lp.required_thrust(np.zeros(3), np.zeros(3), np.zeros(3))
    assert thr[0] == pytest.approx(qp.mass * G) and tilt[0] == pytest.approx(0.0, abs=1e-12)
    cases = [((12, 0, 0), (0, 0, 0), (4, 2, 0)), ((5, 8, 2), (1, -2, 0.5), (-3, 1, 0)),
             ((0, 10, 0), (0, 0, 3), (0, 0, 0))]
    for v, a, wnd in cases:
        v, a, wnd = map(lambda x: np.array(x, float), (v, a, wnd))
        thr, _ = lp.required_thrust(v, a, wnd)
        # восстановим ориентацию так же, как в планировщике, и проверим динамику
        m = qp.mass
        f = m * (a - GRAV)
        psi = math.atan2(v[1], v[0])
        xc = np.array([math.cos(psi), math.sin(psi), 0])
        for _ in range(30):
            zb = f / np.linalg.norm(f)
            yb = np.cross(zb, xc)
            yb /= np.linalg.norm(yb)
            R = np.c_[np.cross(yb, zb), yb, zb]
            f = m * (a - GRAV) - R @ lp.aero_force_body((R.T @ (v - wnd))[None])[0]
        quad = Quadrotor(qp, wind_fn=lambda p, t, w=wnd: w)
        x = np.concatenate([np.zeros(3), v, rot_to_quat(R), np.zeros(3), np.full(4, thr[0] / 4)])
        d, _, _ = quad._deriv(x, np.full(4, thr[0] / 4), 0.0)
        assert np.allclose(d[3:6], a, atol=1e-3)  # фикс. точка: 4 итерации в планировщике


def test_vertical_climb_respects_thrust_reserve(empty):
    """Набор высоты с a=5 м/с^2 требует 6*(9.81+5)=88.9 Н > 0.75*4*T_max=88.3 Н -> ускорение снижается."""
    lp = LocalPlanner(empty, [0, 0, 0])
    tr, info = full(lp, [[0, 0, 5], [0, 0, 100]])
    assert info["reason"] == ""
    assert info["max_thrust_ratio"] <= 1 - PRM.thrust_reserve + 1e-9
    assert tr.a[:, 2].max() < PRM.a_max  # разгон вверх ограничен тягой, а не a_max


# ================================================================ неопределённость и риск
def test_required_clearance_grows_with_uncertainty(empty):
    lp = LocalPlanner(empty, [0, 0, 0])
    r0 = lp.required_clearance([0.1] * 3, [0.0] * 3)
    assert r0 == pytest.approx(PRM.body_radius + PRM.tracking_margin + 3 * 0.1)
    r1 = lp.required_clearance([0.1] * 3, [0.2] * 3)  # без GNSS ошибка скорости разносит положение
    assert r1 == pytest.approx(PRM.body_radius + PRM.tracking_margin + 3 * math.hypot(0.1, 0.2 * 10))
    assert r1 > r0


def test_collision_risk_matches_gaussian_tail(empty):
    """Полёт на высоте h над землёй: P = Phi(-(h - r_body)/sigma_z) (аналитически)."""
    lp = LocalPlanner(empty, [0, 0, 0])
    tr, _ = full(lp, [[0, 0, 6.0], [100, 0, 6.0]])
    for sz in (1.0, 2.0, 3.0):
        mc, risk, margin = lp.collision_risk(tr, [0.5, 0.5, sz], [0, 0, 0])
        exp = 0.5 * math.erfc((6.0 - PRM.body_radius) / sz / math.sqrt(2))
        assert mc == pytest.approx(6.0, abs=1e-9)
        assert risk == pytest.approx(exp, rel=1e-6)
        assert margin == pytest.approx((6.0 - PRM.body_radius) / sz, rel=1e-6)


# ================================================================ цикл перепланирования
@pytest.fixture(scope="module")
def wall():
    return WorldMap([Box(90, -50, 110, 150, 60.0)], BMIN, BMAX)


def test_replan_rate_is_5hz(wall):
    lp = LocalPlanner(wall, [200, 0, 30])
    a = lp.update(0.0, [0, 0, 30], [0, 0, 0], [0.3] * 3, [0.02] * 3)
    assert lp.update(0.1, [0, 0, 30], [0, 0, 0], [0.3] * 3, [0.02] * 3) is a
    b = lp.update(0.2, *a.traj.sample(0.2)[:2], [0.3] * 3, [0.02] * 3)
    assert b is not a and b.traj.t0 == pytest.approx(0.2)
    # продолжение опорной траектории без скачка
    p_prev, v_prev, _ = a.traj.sample(0.2)
    assert np.allclose(b.traj.p[0], p_prev) and np.allclose(b.traj.v[0], v_prev, atol=1e-9)


def test_wall_path_is_clear_and_global_replan_on_uncertainty_growth(wall):
    lp = LocalPlanner(wall, [200, 0, 30])
    a = lp.update(0.0, [0, 0, 30], [0, 0, 0], [0.3] * 3, [0.02] * 3)
    assert a.ok and a.replanned_global
    tr, info = lp.build_trajectory(np.vstack([[0, 0, 30], lp.global_path[1:]]), 0.0, 0.0, a.r_req, horizon=1e9)
    assert wall.distance(info["dense"].p).min() >= a.r_req - 0.5 * PRM.seg_check_step - 1e-6
    # GNSS потерян: sigma выросла -> прежний путь не проходит с новым зазором -> глобальный перепланировщик
    big = lp.update(0.2, *a.traj.sample(0.2)[:2], [6.0] * 3, [0.3] * 3, force=True)
    assert big.r_req > a.r_req + 15
    assert big.replanned_global and lp.n_global_replans == 2
    assert big.ok, big.reason
    assert big.min_clearance >= big.r_req - 0.5 * PRM.seg_check_step - 0.05


def test_update_from_estimator_output(wall):
    from uavnav.estimator import Estimate
    lp = LocalPlanner(wall, [200, 0, 30])
    est = Estimate(0.0, np.array([0, 0, 30.0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3),
                   np.array([0.4, 0.4, 0.1]), np.array([0.05, 0.05, 0.02]), 30.0, np.inf)
    plan = lp.update_from_estimate(est)
    assert plan.ok and plan.r_req == pytest.approx(lp.required_clearance(est.pos_std, est.vel_std))
    assert 0.0 <= plan.risk_max <= 1.0


def test_large_deviation_restarts_from_estimate(wall):
    lp = LocalPlanner(wall, [200, 0, 30])
    a = lp.update(0.0, [0, 0, 30], [0, 0, 0], [0.3] * 3, [0.02] * 3)
    off = a.traj.sample(0.2)[0] + np.array([0, 5.0, 0])  # оценка ушла на 5 м > reinit_dist
    b = lp.update(0.2, off, [0, 0, 0], [0.3] * 3, [0.02] * 3)
    assert np.allclose(b.traj.p[0], off)


def test_random_city_full_route_clear():
    w = WorldMap.generate(seed=0)
    lp = LocalPlanner(w, [450, 450, 40])
    plan = lp.update(0.0, [0, 0, 40], [0, 0, 0], [0.5] * 3, [0.05] * 3, wind=np.array([4.0, 2.0, 0.0]))
    assert plan.ok
    tr, info = lp.build_trajectory(np.vstack([[0, 0, 40], lp.global_path[1:]]), 0.0, 0.0, plan.r_req,
                                   wind=np.array([4.0, 2.0, 0.0]), horizon=1e9)
    assert w.distance(tr.p).min() >= plan.r_req - 0.5 * PRM.seg_check_step - 0.05
    assert speeds(tr).max() <= PRM.v_max_ground + 1e-6
    assert np.linalg.norm(tr.v - np.array([4.0, 2.0, 0.0]), axis=1).max() <= PRM.v_max_air + 1e-6
    assert info["max_thrust_ratio"] <= 1 - PRM.thrust_reserve + 1e-9


def test_trajectory_sample_interface():
    t = np.array([0.0, 0.005, 0.01])
    p = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float)
    v = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 0]], float)
    tr = Trajectory(t, p, v, np.zeros((3, 3)))
    assert np.allclose(tr.sample(0.0025)[0], [0.5, 0, 0])
    assert np.allclose(tr.sample(5.0)[0], [2, 0, 0]) and np.allclose(tr.sample(5.0)[1], 0)
    assert np.allclose(tr.sample(-1.0)[0], [0, 0, 0])


# ================================================================ замкнутый контур (физика)
class StubController:
    """ЗАГЛУШКА регулятора ТОЛЬКО для этого теста (шаг 9 делается отдельно): позиционный PD +
    геометрический регулятор ориентации, без знания ветра, на истинном состоянии."""

    def __init__(self, quad: Quadrotor):
        self.q = quad
        J = np.asarray(quad.P.inertia)
        wn = 12.0
        self.kR, self.kw = J * wn ** 2, 2 * 0.9 * wn * J
        self.kp, self.kd = 3.0, 3.5

    def __call__(self, s: State, p_ref, v_ref, a_ref):
        m = self.q.P.mass
        a_cmd = a_ref + self.kp * (p_ref - s.p) + self.kd * (v_ref - s.v)
        f = m * (a_cmd - GRAV)
        R = quat_to_rot(s.q)
        zb = f / np.linalg.norm(f)
        thrust = float(f @ R[:, 2])
        yb = np.cross(zb, [1.0, 0, 0])
        yb /= np.linalg.norm(yb)
        Rd = np.c_[np.cross(yb, zb), yb, zb]
        E = 0.5 * (Rd.T @ R - R.T @ Rd)
        eR = np.array([E[2, 1], E[0, 2], E[1, 0]])
        tau = -self.kR * eR - self.kw * s.w + np.cross(s.w, np.asarray(self.q.P.inertia) * s.w)
        return self.q.command_to_motors(thrust, tau)


def test_closed_loop_flight_in_wind_reaches_goal_without_collision():
    world = WorldMap([Box(60, -40, 80, 40, 45.0), Box(130, 10, 150, 60, 80.0)], BMIN, BMAX)
    wf = WindField(BMIN, BMAX, cell_size=5.0, seed=3)
    start, goal = np.array([0.0, 0.0, 20.0]), np.array([200.0, 20.0, 20.0])
    quad = Quadrotor(QuadParams(), wind_fn=wf.wind,
                     state=State(start.copy(), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3),
                                 np.full(4, QuadParams().mass * G / 4), 0.0))
    ctrl = StubController(quad)
    lp = LocalPlanner(world, goal, LocalPlannerParams(gust_margin=2 * 1.2))  # sigma порыва 1.2 (ASSUMPTIONS п.4)
    pos_std, vel_std = [0.3, 0.3, 0.1], [0.02] * 3
    min_d, max_dev, n = np.inf, 0.0, 0
    T_cmd = quad.s.T.copy()
    plan = None
    while quad.s.t < 90.0:
        s = quad.s
        if n % 2 == 0:  # управление 100 Гц
            plan = lp.update(s.t, s.p, s.v, pos_std, vel_std, wind=wf.mean_wind_at)
            assert plan.ok, plan.reason
            pr, vr, ar = plan.traj.sample(s.t)
            max_dev = max(max_dev, float(np.linalg.norm(pr - s.p)))
            T_cmd = ctrl(s, pr, vr, ar)
        quad.step(T_cmd, DT)
        n += 1
        min_d = min(min_d, float(world.distance(quad.s.p)))
        if plan.reached:
            break
    print(f"t={quad.s.t:.1f} c, мин. расстояние {min_d:.2f} м, макс. отклонение от опорной {max_dev:.2f} м, "
          f"r_req={plan.r_req:.2f} м, глобальных перепланирований {lp.n_global_replans}")
    assert min_d > PRM.body_radius  # нет столкновения корпуса
    assert max_dev < plan.r_req  # отклонение слежения не съело зазор
    assert np.linalg.norm(quad.s.p - goal) < PRM.goal_tol + PRM.reinit_dist

