import numpy as np

from uavnav.common import (G, quat_conj, quat_exp, quat_from_euler, quat_mul, quat_to_euler,
                           quat_to_rot, rot_to_quat)
from uavnav.dynamics import QuadParams, Quadrotor, State

DT = 0.005
NODRAG = QuadParams(cda=(0, 0, 0), k_lin=(0, 0, 0))


def make(params=None, p=(0, 0, 100.0), v=(0, 0, 0), q=None, w=(0, 0, 0), T=None, wind=None):
    P = params or QuadParams()
    T = np.full(4, P.mass * G / 4) if T is None else np.asarray(T, float)
    s = State(np.array(p, float), np.array(v, float), np.array([1.0, 0, 0, 0]) if q is None else q,
              np.array(w, float), T, 0.0)
    return Quadrotor(P, wind, s)


# ---------------------------------------------------------- математика: кватернионы
def test_quat_rot_roundtrip_and_orthonormal():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.standard_normal(4)
        q /= np.linalg.norm(q)
        R = quat_to_rot(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)
        q2 = rot_to_quat(R)
        assert np.allclose(q2, q if q[0] >= 0 else -q, atol=1e-9)


def test_euler_conventions():
    # yaw +90 град: ось x корпуса (вперёд) -> север (+y в ENU)
    R = quat_to_rot(quat_from_euler(0, 0, np.pi / 2))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    # pitch +: ось z корпуса отклоняется вперёд (+x)
    R = quat_to_rot(quat_from_euler(0, 0.3, 0))
    assert (R @ [0, 0, 1])[0] > 0
    # roll +: ось z отклоняется к -y (вправо)
    R = quat_to_rot(quat_from_euler(0.3, 0, 0))
    assert (R @ [0, 0, 1])[1] < 0
    r, p, y = quat_to_euler(quat_from_euler(0.1, -0.2, 0.7))
    assert np.allclose([r, p, y], [0.1, -0.2, 0.7])


def test_quat_mul_matches_matrix():
    a = quat_from_euler(0.3, 0.1, -0.5)
    b = quat_exp(np.array([0.2, -0.4, 0.1]))
    assert np.allclose(quat_to_rot(quat_mul(a, b)), quat_to_rot(a) @ quat_to_rot(b), atol=1e-12)
    assert np.allclose(quat_mul(a, quat_conj(a)), [1, 0, 0, 0], atol=1e-12)


# ---------------------------------------------------------- математика/физика: динамика
def test_hover_equilibrium():
    d = make(NODRAG)
    for _ in range(2000):
        d.step(np.full(4, d.P.mass * G / 4), DT)
    assert np.linalg.norm(d.s.p - [0, 0, 100]) < 1e-8
    assert np.linalg.norm(d.s.v) < 1e-9


def test_free_fall_matches_analytic():
    d = make(NODRAG, T=np.zeros(4))
    n = 400
    for _ in range(n):
        d.step(np.zeros(4), DT)
    t = n * DT
    assert np.isclose(d.s.p[2], 100 - 0.5 * G * t * t, atol=1e-9)
    assert np.isclose(d.s.v[2], -G * t, atol=1e-9)


def test_linear_drag_matches_exponential_and_rk4_order():
    """Только линейное сопротивление, горизонтальный полёт: v(t)=v0*exp(-k t/m)."""
    k = 0.5
    P = QuadParams(cda=(0, 0, 0), k_lin=(k, k, 0))
    errs = []
    for dt in (0.04, 0.02):
        d = make(P, v=(10, 0, 0))
        n = int(round(2.0 / dt))
        for _ in range(n):
            d.step(np.full(4, P.mass * G / 4), dt)
        errs.append(abs(d.s.v[0] - 10 * np.exp(-k * 2.0 / P.mass)))
    assert errs[1] < 1e-8
    assert errs[0] / max(errs[1], 1e-30) > 8  # порядок > 3 (RK4: ~16)


def test_torque_free_rotation_about_principal_axis():
    d = make(NODRAG, w=(0, 0, 1.5))
    for _ in range(400):
        d.step(np.full(4, d.P.mass * G / 4), DT)
    yaw = quat_to_euler(d.s.q)[2]
    assert np.isclose(yaw, 1.5 * 2.0, atol=1e-7) or np.isclose(yaw, 1.5 * 2.0 - 2 * np.pi, atol=1e-7)


def test_torque_free_conserves_angular_momentum_and_energy():
    d = make(NODRAG, p=(0, 0, 5000.0), w=(2.0, 3.0, 1.0), T=np.zeros(4))  # высоко: без контакта с землёй
    # без тяги и моментов (тело падает, вращение независимо)
    J = d.J
    H0 = quat_to_rot(d.s.q) @ (J @ d.s.w)
    E0 = 0.5 * d.s.w @ J @ d.s.w
    for _ in range(1000):
        d.step(np.zeros(4), DT)
    H1 = quat_to_rot(d.s.q) @ (J @ d.s.w)
    E1 = 0.5 * d.s.w @ J @ d.s.w
    assert np.allclose(H0, H1, atol=1e-7)
    assert np.isclose(E0, E1, rtol=1e-8)
    assert np.isclose(np.linalg.norm(d.s.q), 1.0, atol=1e-12)


def test_mixer_roundtrip_and_signs():
    d = make()
    u = np.array([60.0, 1.0, -0.8, 0.2])
    T = d.command_to_motors(u[0], u[1:])
    assert np.allclose(d.A @ T, u, atol=1e-9)
    # положительный tau_x -> бóльшая тяга слева (y>0)
    T = d.command_to_motors(60.0, [1.0, 0, 0])
    assert T[0] > T[3] and T[1] > T[2]
    # положительный tau_y -> бóльшая тяга сзади (x<0): нос вниз по определению tau_y = -sum x T
    T = d.command_to_motors(60.0, [0, 1.0, 0])
    assert T[1] > T[0] and T[2] > T[3]


def test_mixer_saturation_prioritizes_roll_pitch_over_thrust():
    """Аудит 2026-12-09: при нехватке тяги моменты крена/тангажа сохраняются, уступает суммарная тяга
    (прежний приоритет тяги приводил к перевороту тяжёлого дрона в порыве)."""
    d = make()
    tmax = d.P.t_max
    # почти полная тяга + умеренный момент крена: момент должен пройти полностью, тяга уменьшиться
    tau_x = 2.0
    T = d.command_to_motors(4 * tmax * 0.98, [tau_x, 0.0, 0.0])
    assert np.all(T >= -1e-12) and np.all(T <= tmax + 1e-12)
    u = d.A @ T
    assert np.isclose(u[1], tau_x, rtol=1e-9)  # крен сохранён
    assert u[0] < 4 * tmax * 0.98  # тяга уступила
    # запредельные моменты: масштабируются, но знак и пропорция крен/тангаж сохраняются
    T = d.command_to_motors(60.0, [50.0, 50.0, 5.0])
    assert np.all(T >= -1e-12) and np.all(T <= tmax + 1e-12)
    u = d.A @ T
    assert u[1] > 0 and u[2] > 0 and np.isclose(u[1] / u[2], 1.0, rtol=1e-6)
    # без насыщения - точное воспроизведение
    T = d.command_to_motors(60.0, [0.5, -0.3, 0.1])
    assert np.allclose(d.A @ T, [60.0, 0.5, -0.3, 0.1], atol=1e-9)


def test_torque_gives_expected_angular_acceleration():
    d = make(NODRAG)
    # мгновенный момент: берём моторы уже в нужном состоянии
    T = d.command_to_motors(d.P.mass * G, [0.5, 0, 0])
    d.s.T = T.copy()
    d.step(T, DT)
    assert np.isclose(d.s.w[0], 0.5 / d.P.inertia[0] * DT, rtol=1e-6)
    assert abs(d.s.w[1]) < 1e-12


def test_tilted_thrust_accelerates_in_expected_direction():
    d = make(NODRAG, q=quat_from_euler(0, 0.2, 0))  # нос вниз -> вперёд (+x)
    d.step(np.full(4, d.P.mass * G / 4), DT)
    a = d.acceleration()
    assert np.isclose(a[0], G * np.sin(0.2), rtol=1e-6)
    assert np.isclose(a[2], G * np.cos(0.2) - G, rtol=1e-6)


def test_motor_lag_step_response():
    d = make(NODRAG, T=np.full(4, 5.0))
    cmd = np.full(4, 15.0)
    for _ in range(100):
        d.step(cmd, DT)
    t = 100 * DT
    exp = 15.0 + (5.0 - 15.0) * np.exp(-t / d.P.tau_motor)
    assert np.allclose(d.s.T, exp, rtol=1e-5)


def test_motor_saturation():
    d = make()
    d.step(np.full(4, 1e6), DT)
    assert np.all(d.s.T <= d.P.t_max + 1e-12)
    d.step(np.full(4, -1e6), DT)
    assert np.all(d.s.T >= 0)


def test_specific_force_is_minus_g_in_hover_and_on_ground():
    d = make(NODRAG)
    d.step(np.full(4, d.P.mass * G / 4), DT)
    assert np.allclose(d.specific_force, [0, 0, G], atol=1e-9)
    g = make(NODRAG, p=(0, 0, 0), T=np.zeros(4))
    g.step(np.zeros(4), DT)
    assert g.on_ground and np.allclose(g.s.p, 0) and np.allclose(g.specific_force, [0, 0, G])


def test_takeoff_from_ground():
    d = make(NODRAG, p=(0, 0, 0), T=np.full(4, 1.2 * 6 * G / 4))
    for _ in range(200):
        d.step(np.full(4, 1.2 * 6 * G / 4), DT)
    assert d.s.p[2] > 0.1 and not d.on_ground


def test_thrust_to_weight():
    P = QuadParams()
    assert np.isclose(4 * P.t_max / (P.mass * G), 2.0)
