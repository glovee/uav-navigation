"""Шаг 2. Динамика курьерского квадрокоптера, 6 DoF.

Состояние: p, v (мир ENU, относительно земли), q (body->world), w (рад/с, корпус FLU),
T (тяга 4 моторов, Н). Вход: команды тяги моторов T_cmd (4), Н.

Силы/моменты:
  * тяга: F_b = (0, 0, sum T_i) в корпусе;
  * аэродинамика зависит ТОЛЬКО от v_air = v_ground - v_wind(p, t) (в корпусе):
        F_drag_i = -0.5*rho*CdA_i*|v_air|*v_air_i - k_lin_i*v_air_i;
  * моменты моторов: tau_x = sum y_i T_i, tau_y = -sum x_i T_i, tau_z = sum s_i*c_tq*T_i;
  * уравнение Эйлера: J w' = tau - w x J w;
  * мотор: апериодическое звено T' = (T_cmd - T)/tau_m, 0 <= T <= T_max.
Интегрирование: RK4 с фиксированным шагом, ветер запрашивается в каждой стадии
(в позиции и во время стадии). Параметры - допущения (ASSUMPTIONS.md, п. 5).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import G, GRAV, quat_mul, quat_normalize, quat_to_rot


@dataclass(frozen=True)
class QuadParams:
    mass: float = 6.0  # кг, с грузом [ДОПУЩЕНИЕ]
    inertia: tuple = (0.14, 0.14, 0.25)  # кг*м^2, диагональ [ДОПУЩЕНИЕ, оценка]
    arm: float = 0.35  # м, центр -> мотор [ДОПУЩЕНИЕ]
    c_tq: float = 0.016  # м, момент рыскания на единицу тяги [ДОПУЩЕНИЕ]
    thrust_to_weight: float = 2.0  # [ДОПУЩЕНИЕ]
    tau_motor: float = 0.03  # с, постоянная времени мотора [ДОПУЩЕНИЕ]
    rho: float = 1.225  # кг/м^3
    cda: tuple = (0.045, 0.045, 0.09)  # м^2, Cd*A по осям корпуса [ДОПУЩЕНИЕ]
    k_lin: tuple = (0.2, 0.2, 0.0)  # Н*с/м, линейное сопротивление винтов [ДОПУЩЕНИЕ]

    @property
    def t_max(self) -> float:
        return self.thrust_to_weight * self.mass * G / 4.0

    @property
    def motor_xy(self) -> np.ndarray:
        """Положения моторов в FLU (4,2): FL, RL, RR, FR."""
        d = self.arm / np.sqrt(2.0)
        return np.array([[d, d], [-d, d], [-d, -d], [d, -d]])

    @property
    def spin(self) -> np.ndarray:
        return np.array([1.0, -1.0, 1.0, -1.0])

    def mixer(self) -> np.ndarray:
        """[T_total, tau_x, tau_y, tau_z] = A @ T_motors."""
        xy = self.motor_xy
        return np.array([
            np.ones(4),
            xy[:, 1],
            -xy[:, 0],
            self.spin * self.c_tq,
        ])


@dataclass
class State:
    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    w: np.ndarray
    T: np.ndarray
    t: float = 0.0

    def copy(self) -> "State":
        return State(self.p.copy(), self.v.copy(), self.q.copy(), self.w.copy(), self.T.copy(), self.t)


class Quadrotor:
    def __init__(self, params: QuadParams | None = None, wind_fn=None, state: State | None = None):
        self.P = params or QuadParams()
        self.J = np.diag(self.P.inertia)
        self.Jinv = np.diag(1.0 / np.asarray(self.P.inertia))
        self.A = self.P.mixer()
        self.Ainv = np.linalg.inv(self.A)
        self.wind_fn = wind_fn if wind_fn is not None else (lambda pos, t: np.zeros(3))
        hover = self.P.mass * G / 4.0
        self.s = state or State(np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3),
                                np.full(4, hover), 0.0)
        self.specific_force = np.array([0.0, 0.0, G])  # f_b = R^T (a - g), м/с^2 (для акселерометра)
        self.last_wind = np.zeros(3)
        self.on_ground = False
        self._last_impact_speed = 0.0  # м/с, скорость в момент последнего касания земли

    # ---------------------------------------------------------------- mixing
    def command_to_motors(self, thrust: float, torque) -> np.ndarray:
        """Суммарная тяга и моменты -> команды моторов с десатурацией. Приоритет: моменты крена и тангажа,
        затем суммарная тяга, затем момент рыскания (как в микшерах PX4/ArduPilot).
        Аудит 2026-12-09: прежний приоритет тяги урезал моменты при нехватке тяги (тяжёлый груз, порыв):
        дрон терял управление ориентацией и переворачивался. Ориентация важнее: без неё теряется и тяга."""
        lo, hi = 0.0, self.P.t_max
        T0 = np.clip(thrust, 0.0, 4 * hi) / 4.0
        d_rp = self.Ainv @ np.array([0.0, torque[0], torque[1], 0.0])
        d_y = self.Ainv @ np.array([0.0, 0.0, 0.0, torque[2]])
        # 1) крен/тангаж: если разброс не помещается в диапазон моторов - масштабируем только их
        span = d_rp.max() - d_rp.min()
        if span > hi - lo:
            d_rp = d_rp * ((hi - lo) / span)
        # 2) сдвигаем общую тягу так, чтобы моменты крена/тангажа поместились (тяга уступает)
        T0 = float(np.clip(T0, lo - d_rp.min(), hi - d_rp.max()))
        T = T0 + d_rp
        # 3) рыскание - сколько осталось запаса
        alpha = 1.0
        for i in range(4):
            if d_y[i] > 1e-12:
                alpha = min(alpha, (hi - T[i]) / d_y[i])
            elif d_y[i] < -1e-12:
                alpha = min(alpha, (lo - T[i]) / d_y[i])
        T = T + max(alpha, 0.0) * d_y
        return np.clip(T, lo, hi)

    # ---------------------------------------------------------------- physics
    def aero_force_body(self, v_air_b: np.ndarray) -> np.ndarray:
        P = self.P
        speed = np.linalg.norm(v_air_b)
        return -0.5 * P.rho * np.asarray(P.cda) * speed * v_air_b - np.asarray(P.k_lin) * v_air_b

    def _deriv(self, x: np.ndarray, T_cmd: np.ndarray, t: float):
        P = self.P
        p, v, q, w, T = x[0:3], x[3:6], x[6:10], x[10:13], x[13:17]
        R = quat_to_rot(q)
        wind = self.wind_fn(p, t)
        v_air_b = R.T @ (v - wind)  # v_air = v_ground - v_wind, единственное место учёта ветра
        F_b = np.array([0.0, 0.0, T.sum()]) + self.aero_force_body(v_air_b)
        a = R @ F_b / P.mass + GRAV
        tau = self.A[1:] @ T
        wdot = self.Jinv @ (tau - np.cross(w, self.J @ w))
        qdot = 0.5 * quat_mul(q, np.array([0.0, *w]))
        Tdot = (T_cmd - T) / P.tau_motor
        d = np.concatenate([v, a, qdot, wdot, Tdot])
        return d, F_b / P.mass, wind

    def step(self, T_cmd, dt: float) -> State:
        s = self.s
        T_cmd = np.clip(np.asarray(T_cmd, float), 0.0, self.P.t_max)
        x = np.concatenate([s.p, s.v, s.q, s.w, s.T])
        t = s.t
        k1, f_b, wind = self._deriv(x, T_cmd, t)
        k2, _, _ = self._deriv(x + 0.5 * dt * k1, T_cmd, t + 0.5 * dt)
        k3, _, _ = self._deriv(x + 0.5 * dt * k2, T_cmd, t + 0.5 * dt)
        k4, _, _ = self._deriv(x + dt * k3, T_cmd, t + dt)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.specific_force = f_b  # на начале шага
        self.last_wind = wind
        s.p, s.v, s.q, s.w = x[0:3], x[3:6], quat_normalize(x[6:10]), x[10:13]
        s.T = np.clip(x[13:17], 0.0, self.P.t_max)
        s.t = t + dt
        self._ground(s)
        if self.on_ground:  # опора компенсирует вес: акселерометр показывает -g в корпусе
            self.specific_force = quat_to_rot(s.q).T @ (-GRAV)
        return s

    def _ground(self, s: State) -> None:
        """Контакт с землёй: z>=0, на земле скорость и угловая скорость гасятся."""
        if s.p[2] <= 0.0 and s.v[2] <= 0.0:
            if not self.on_ground:  # момент касания: скорость удара (для определения аварии в симуляции)
                self._last_impact_speed = float(np.linalg.norm(s.v))
            s.p[2] = 0.0
            s.v[:] = 0.0
            s.w[:] = 0.0
            self.on_ground = True
        else:
            self.on_ground = False

    def acceleration(self) -> np.ndarray:
        """Истинное ускорение относительно земли (мир), м/с^2."""
        R = quat_to_rot(self.s.q)
        return R @ self.specific_force + GRAV
