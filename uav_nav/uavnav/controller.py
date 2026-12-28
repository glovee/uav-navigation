"""Шаг 9. Управление: каскад положение -> скорость -> ускорение/тяга -> ориентация -> угловая скорость -> моменты.

Использует ТОЛЬКО оценку состояния (p, v, q, w), не истину. Выполняется на 100 Гц (dt_ctrl=0.01 с).
Ветер не измеряется: его постоянную составляющую компенсирует интегратор контура скорости,
быстрые порывы подавляются контурами обратной связи (остаточная ошибка - см. тесты и отчёт).

Ограничения (допущения п.5 + управление, все параметры - допущения, не требования приёмки):
  v_max_h = 15 м/с, a_max_h = 5 м/с^2, вертикаль: вверх 4 м/с, вниз 3 м/с, tilt_max = 35 град.
Выход: команды тяги 4 моторов (Н).
Ориентация: желаемая z-ось корпуса = направление требуемой силы (m*(a - g)); рыскание из yaw_ref.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import GRAV, G, quat_conj, quat_mul, quat_to_rot, rot_to_quat
from .dynamics import QuadParams, Quadrotor


@dataclass(frozen=True)
class ControlParams:
    dt: float = 0.01
    kp_pos: float = 0.8  # 1/с
    kv: float = 3.0  # (м/с^2)/(м/с)
    ki: float = 0.8  # (м/с^2)/(м) интегратор по ошибке скорости
    i_max: float = 3.0  # м/с^2, предел интегратора
    v_max_h: float = 15.0
    v_up: float = 4.0
    v_down: float = 3.0
    a_max_h: float = 5.0
    a_up: float = 4.0
    a_down: float = 3.0
    tilt_max: float = np.deg2rad(35.0)
    k_att: float = 8.0  # 1/с
    k_rate: float = 20.0  # 1/с
    rate_max_rp: float = 3.5  # рад/с
    rate_max_yaw: float = 1.5
    thrust_margin: float = 0.95  # доля максимальной суммарной тяги


class Controller:
    def __init__(self, qp: QuadParams | None = None, cp: ControlParams | None = None):
        self.qp = qp or QuadParams()
        self.cp = cp or ControlParams()
        self._mix = Quadrotor(self.qp)  # только для микшера
        self.J = np.diag(self.qp.inertia)
        self.integ = np.zeros(3)
        self.last = {}

    def reset(self) -> None:
        self.integ[:] = 0.0

    def update(self, p, v, q, w, p_ref, v_ref=None, yaw_ref: float = 0.0, integrate: bool = True,
               a_ref=None) -> np.ndarray:
        c, m = self.cp, self.qp.mass
        p, v, w = np.asarray(p, float), np.asarray(v, float), np.asarray(w, float)
        v_ref = np.zeros(3) if v_ref is None else np.asarray(v_ref, float)
        # 1. положение -> желаемая скорость
        vc = v_ref + c.kp_pos * (np.asarray(p_ref, float) - p)
        vh = np.linalg.norm(vc[:2])
        if vh > c.v_max_h:
            vc[:2] *= c.v_max_h / vh
        vc[2] = np.clip(vc[2], -c.v_down, c.v_up)
        # 2. скорость -> ускорение (+ интегратор с ограничением)
        ev = vc - v
        if integrate:
            self.integ += c.ki * ev * c.dt
            self.integ = np.clip(self.integ, -c.i_max, c.i_max)
        a = c.kv * ev + self.integ
        if a_ref is not None:  # прямая подача ускорения траектории (шаг 8)
            a = a + np.asarray(a_ref, float)
        ah = np.linalg.norm(a[:2])
        if ah > c.a_max_h:
            a[:2] *= c.a_max_h / ah
        a[2] = np.clip(a[2], -c.a_down, c.a_up)
        # 3. требуемая сила и ограничение угла наклона
        f = m * (a - GRAV)
        f[2] = max(f[2], 0.1 * m * G)
        fh = np.linalg.norm(f[:2])
        lim = np.tan(c.tilt_max) * f[2]
        if fh > lim:
            f[:2] *= lim / fh
        fmag = np.linalg.norm(f)
        zb = f / fmag
        # 4. желаемая ориентация
        xc = np.array([np.cos(yaw_ref), np.sin(yaw_ref), 0.0])
        yb = np.cross(zb, xc)
        yb /= np.linalg.norm(yb)
        xb = np.cross(yb, zb)
        qd = rot_to_quat(np.column_stack([xb, yb, zb]))
        R = quat_to_rot(q)
        thrust = float(np.clip(f @ R[:, 2], 0.0, 4 * self.qp.t_max * c.thrust_margin))
        # 5. ориентация -> угловая скорость
        qe = quat_mul(quat_conj(q), qd)
        if qe[0] < 0:
            qe = -qe
        w_des = 2.0 * c.k_att * qe[1:]
        w_des[:2] = np.clip(w_des[:2], -c.rate_max_rp, c.rate_max_rp)
        w_des[2] = np.clip(w_des[2], -c.rate_max_yaw, c.rate_max_yaw)
        # 6. угловая скорость -> моменты (с компенсацией гироскопического члена)
        tau = self.J @ (c.k_rate * (w_des - w)) + np.cross(w, self.J @ w)
        self.last = {"a_cmd": a, "thrust": thrust, "att_err": 2 * np.linalg.norm(qe[1:]), "vel_cmd": vc}
        return self._mix.command_to_motors(thrust, tau)
