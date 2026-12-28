"""Шаг 3. Проверка влияния ветра на движение (динамика + WindField).

Проверяется: единственный учёт ветра через v_air; знак и направление; аналитическое решение
квадратичного сопротивления; ветер берётся в позиции и времени дрона; независимость от шага;
согласованность с WindField.
"""
import numpy as np

from uavnav.common import G
from uavnav.dynamics import QuadParams, Quadrotor, State
from uavnav.wind import WindField

DT = 0.005
ISO = QuadParams(cda=(0.05, 0.05, 0.05), k_lin=(0, 0, 0))  # изотропное, чисто квадратичное
HOV = lambda P: np.full(4, P.mass * G / 4)  # noqa: E731


def make(P, wind, p=(0, 0, 100.0), v=(0, 0, 0)):
    s = State(np.array(p, float), np.array(v, float), np.array([1.0, 0, 0, 0]), np.zeros(3), HOV(P), 0.0)
    return Quadrotor(P, wind, s)


def test_no_wind_no_drift():
    d = make(ISO, lambda p, t: np.zeros(3))
    for _ in range(1000):
        d.step(HOV(ISO), DT)
    assert np.linalg.norm(d.s.v) < 1e-9


def test_drone_moving_with_the_wind_feels_no_force():
    """Нет двойного учёта: v_ground = v_wind => v_air = 0 => ускорения нет."""
    w = np.array([8.0, -3.0, 0.0])
    d = make(ISO, lambda p, t: w, v=w)
    for _ in range(400):
        d.step(HOV(ISO), DT)
    assert np.allclose(d.s.v, w, atol=1e-9)
    assert np.allclose(d.s.p[:2], np.array([0, 0]) + w[:2] * 2.0, atol=1e-8)


def test_same_ground_speed_without_wind_decelerates():
    d = make(ISO, lambda p, t: np.zeros(3), v=(8.0, 0, 0))
    d.step(HOV(ISO), DT)
    assert d.acceleration()[0] < -0.1


def test_quadratic_drag_in_uniform_wind_matches_analytic():
    """Покоящийся дрон в ветре w вдоль +x: u = v - w, du/dt = -c*u*|u|, c = 0.5*rho*CdA/m."""
    w0 = 8.0
    c = 0.5 * ISO.rho * ISO.cda[0] / ISO.mass
    d = make(ISO, lambda p, t: np.array([w0, 0, 0]))
    T = 6.0
    for _ in range(int(T / DT)):
        d.step(HOV(ISO), DT)
    u = -w0 / (1 + c * w0 * T)
    assert np.isclose(d.s.v[0], w0 + u, rtol=1e-6)
    # положение: x(t) = w0*t + (1/c)*ln(1 + c*u0*t) для u0=-w0 -> знак: u0 = -w0 => x = w0 t - ln(1+c w0 t)/c
    x = w0 * T - np.log(1 + c * w0 * T) / c
    assert np.isclose(d.s.p[0], x, rtol=1e-6)
    assert d.s.v[0] > 0  # снос по ветру
    assert abs(d.s.v[1]) < 1e-9 and abs(d.s.v[2]) < 1e-9


def test_wind_is_sampled_at_drone_position_and_time():
    calls = []

    def wind(p, t):
        calls.append((np.array(p, float), t))
        return np.zeros(3)

    d = make(ISO, wind, p=(10, 20, 30), v=(5, 0, 0))
    d.step(HOV(ISO), DT)
    ts = sorted({round(t, 9) for _, t in calls})
    assert ts == [0.0, 0.0025, 0.005]
    assert np.allclose(calls[0][0], [10, 20, 30])  # первая стадия - в позиции дрона
    assert calls[1][0][0] > 10  # дальнейшие стадии - в смещённой позиции (дрон летит +x)


def test_spatially_varying_wind_gives_different_forces():
    wind = lambda p, t: np.array([p[0] * 0.1, 0, 0])  # noqa: E731
    d1 = make(ISO, wind, p=(0, 0, 50))
    d2 = make(ISO, wind, p=(100, 0, 50))
    d1.step(HOV(ISO), DT)
    d2.step(HOV(ISO), DT)
    assert d2.acceleration()[0] > d1.acceleration()[0] + 0.5


def test_time_varying_wind_pushes_with_time():
    wind = lambda p, t: np.array([5.0 * np.sin(2 * np.pi * t / 4.0), 0, 0])  # noqa: E731
    d = make(ISO, wind)
    xs = []
    for i in range(int(8.0 / DT)):
        d.step(HOV(ISO), DT)
        if i % 200 == 0:
            xs.append(d.s.v[0])
    # тяжёлый дрон (6 кг) сильно сглаживает порыв периодом 4 с, но реагирует в обе стороны
    assert max(xs) > 0.05 and min(xs) < 0.0


def test_timestep_independence():
    wf = WindField((-50, -50, 0), (250, 250, 130), seed=3)
    res = []
    for dt in (0.005, 0.0025, 0.001):
        d = make(ISO, wf.wind, p=(100, 100, 60))
        for _ in range(int(10.0 / dt)):
            d.step(HOV(ISO), dt)
        res.append(d.s.p.copy())
    assert np.linalg.norm(res[0] - res[2]) < 1e-3
    assert np.linalg.norm(res[1] - res[2]) < 1e-3


def test_drift_with_windfield_is_downwind_and_bounded_by_wind_speed():
    wf = WindField((-50, -50, 0), (550, 550, 130), seed=1)
    d = make(QuadParams(), wf.wind, p=(100, 100, 60))
    p0 = d.s.p.copy()
    vmax = 0.0
    for i in range(int(30.0 / DT)):
        d.step(HOV(d.P), DT)
        vmax = max(vmax, np.linalg.norm(d.s.v))
    mean_w = wf.mean_wind_at(p0)
    disp = d.s.p - p0
    assert disp[:2] @ mean_w[:2] > 0  # снос по среднему ветру
    # дрейф без управления не может превзойти ветер заметно (он тянется к скорости воздуха)
    assert vmax < 16.0
    assert np.linalg.norm(d.s.w) < 1e-9  # аэродинамика приложена в ЦМ: моментов от ветра нет (ограничение модели)


def test_wind_force_scales_with_square_of_airspeed():
    forces = []
    for w0 in (4.0, 8.0):
        d = make(ISO, lambda p, t, w0=w0: np.array([w0, 0, 0]))
        d.step(HOV(ISO), DT)
        forces.append(abs(d.acceleration()[0]) * ISO.mass)
    assert np.isclose(forces[1] / forces[0], 4.0, rtol=1e-3)
