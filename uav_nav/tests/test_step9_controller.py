"""Шаг 9. Контроллер, замкнутый на динамику (в качестве оценки подаётся истинное состояние;
влияние шумов оценки проверяется в комплексных испытаниях, шаг 11)."""
import numpy as np

from uavnav.common import G, quat_to_euler, quat_to_rot
from uavnav.controller import Controller
from uavnav.dynamics import QuadParams, Quadrotor, State
from uavnav.wind import WindField

DT = 0.005


def make(wind=None, p0=(0, 0, 50.0), v0=(0, 0, 0)):
    P = QuadParams()
    s = State(np.array(p0, float), np.array(v0, float), np.array([1.0, 0, 0, 0]), np.zeros(3),
              np.full(4, P.mass * G / 4), 0.0)
    return Quadrotor(P, wind, s), Controller(P)


def fly(d, c, ref_fn, T, log=None):
    cmd = np.full(4, d.P.mass * G / 4)
    n = int(T / DT)
    for i in range(n):
        if i % 2 == 0:  # 100 Гц, ZOH
            t = d.s.t
            p_ref, v_ref, yaw = ref_fn(t)
            cmd = c.update(d.s.p, d.s.v, d.s.q, d.s.w, p_ref, v_ref, yaw)
        d.step(cmd, DT)
        if log is not None:
            log.append((d.s.t, d.s.p.copy(), d.s.v.copy(), quat_to_euler(d.s.q), d.acceleration()))
    return log


def test_hover_hold_no_wind():
    d, c = make(p0=(3, -2, 48))
    fly(d, c, lambda t: (np.array([0, 0, 50.0]), None, 0.0), 15.0)
    assert np.linalg.norm(d.s.p - [0, 0, 50]) < 0.05
    assert np.linalg.norm(d.s.v) < 0.02


def test_step_response_respects_limits():
    d, c = make()
    log = fly(d, c, lambda t: (np.array([100.0, 0, 50.0]), None, 0.0), 30.0, [])
    sp = np.array([np.linalg.norm(l[2][:2]) for l in log])
    ac = np.array([np.linalg.norm(l[4][:2]) for l in log])
    tilt = np.array([max(abs(l[3][0]), abs(l[3][1])) for l in log])
    assert sp.max() <= c.cp.v_max_h * 1.1
    assert ac.max() <= c.cp.a_max_h * 1.3  # допуск на отставание контура ориентации
    assert tilt.max() <= c.cp.tilt_max * 1.1
    assert np.linalg.norm(d.s.p - [100, 0, 50]) < 0.2


def test_constant_wind_rejected_and_tilt_matches_analytic():
    w = np.array([10.0, 0.0, 0.0])
    d, c = make(wind=lambda p, t: w)
    fly(d, c, lambda t: (np.array([0, 0, 50.0]), None, 0.0), 40.0)
    assert np.linalg.norm(d.s.p - [0, 0, 50]) < 0.1  # интегратор убрал статическую ошибку
    # равновесие: тяга компенсирует вес и сопротивление; наклон навстречу ветру
    R = quat_to_rot(d.s.q)
    F_drag_w = R @ d.aero_force_body(R.T @ (d.s.v - w))
    tilt_expected = np.arctan2(-F_drag_w[0], d.P.mass * G)  # тяга должна быть направлена против силы ветра
    roll, pitch, yaw = quat_to_euler(d.s.q)
    # ветер дует в +x (сила +x) -> нос вверх (pitch<0), угол по модулю совпадает с аналитическим
    assert pitch < 0 and np.isclose(abs(pitch), abs(tilt_expected), rtol=0.05)


def test_yaw_tracking():
    d, c = make()
    fly(d, c, lambda t: (np.array([0, 0, 50.0]), None, 1.0), 10.0)
    assert abs(quat_to_euler(d.s.q)[2] - 1.0) < 0.02


def test_turbulent_wind_tracking_error_reported():
    wf = WindField((-50, -50, 0), (550, 550, 130), seed=4)
    d, c = make(wind=wf.wind, p0=(200, 200, 50))
    log = fly(d, c, lambda t: (np.array([200, 200, 50.0]), None, 0.0), 60.0, [])
    err = np.array([np.linalg.norm(l[1] - [200, 200, 50]) for l in log if l[0] > 20])
    print("hover in wind: rms", np.sqrt((err ** 2).mean()), "max", err.max())
    assert err.max() < 3.0  # грубая проверка, что порывы не уводят дрон (фиксированный пороговый критерий не вводится)


def test_commands_within_motor_limits():
    d, c = make()
    for ref in ([200, 0, 100], [-200, 100, 5]):
        T = c.update(d.s.p, d.s.v, d.s.q, d.s.w, np.array(ref, float))
        assert np.all(T >= 0) and np.all(T <= d.P.t_max + 1e-9)


def test_uses_estimate_only_signature():
    d, c = make()
    # контроллер не обращается к динамике: подмена оценки приводит к ожидаемой реакции
    T1 = c.update([0, 0, 50.0], [0, 0, 0], d.s.q, np.zeros(3), np.array([0, 0, 60.0]))
    T2 = c.update([0, 0, 50.0], [0, 0, 0], d.s.q, np.zeros(3), np.array([0, 0, 40.0]))
    assert T1.sum() > T2.sum()
