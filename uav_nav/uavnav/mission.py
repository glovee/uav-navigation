"""Шаг 10. Mission Manager: конечный автомат миссии A -> B.

Состояния: PREFLIGHT (выставка датчиков на земле) -> TAKEOFF (вертикальный набор над A) ->
CRUISE (полёт по траектории локального планировщика к точке над B) -> LAND (вертикальное снижение над B)
-> LANDED. Аварийные: HOLD (план невозможен: висим/тормозим по траектории торможения планировщика),
ABORT_LAND (HOLD слишком долго: посадка в текущей точке), FAILED_TIMEOUT.

Менеджер видит ТОЛЬКО оценку состояния (Estimate) и вывод планировщика, не истину.
Потеря GNSS определяется по возрасту последнего обновления GNSS в оценке (gnss_age > gnss_lost_after);
действие: событие в журнал + планировщик сам увеличивает зазор через pos_std/vel_std (шаг 8).
Все параметры - допущения (не критерии приёмки).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from .estimator import Estimate
from .local_planner import LocalPlanner


class Mode(str, Enum):
    PREFLIGHT = "PREFLIGHT"
    TAKEOFF = "TAKEOFF"
    CRUISE = "CRUISE"
    LAND = "LAND"
    LANDED = "LANDED"
    HOLD = "HOLD"
    ABORT_LAND = "ABORT_LAND"
    FAILED_TIMEOUT = "FAILED_TIMEOUT"


@dataclass(frozen=True)
class MissionParams:
    preflight_time: float = 2.0  # с, выставка
    takeoff_alt: float = 30.0  # м над точкой A [ДОПУЩЕНИЕ]
    climb_rate: float = 2.0  # м/с
    takeoff_done_tol: float = 0.5  # м
    approach_alt: float = 30.0  # высота зависания над B перед посадкой
    arrive_dist: float = 1.0  # м до точки над B для начала посадки
    arrive_speed: float = 0.5  # м/с
    descent_fast: float = 1.5  # м/с выше low_alt
    descent_slow: float = 0.6  # м/с ниже low_alt
    low_alt: float = 3.0  # м
    touchdown_height: float = 0.3  # м, по оценке высоты над поверхностью: отключение моторов
    gnss_lost_after: float = 1.0  # с без обновлений GNSS -> считаем потерянным
    hold_timeout: float = 10.0  # с непрерывного отказа планировщика до ABORT_LAND
    t_max: float = 400.0  # с, лимит миссии
    # прибытие: по горизонтали (высоту отрабатывает снижение). Конец глобального пути может быть выше цели
    # на шаг сетки A* (5 м), и по 3D-расстоянию дрон висел над B до t_max (найдено 2026-12-09, порывы 4 м/с)
    arrive_xy: float = 1.5  # м по горизонтали до B
    arrive_settle: float = 3.0  # с подряд в arrive_xy при скорости < arrive_speed_gusty -> посадка (порывы не дают 0.5 м/с)
    arrive_speed_gusty: float = 1.5  # м/с
    stall_time: float = 5.0  # с после конца опорной траектории без прибытия -> "маршрут закончился до цели"
    stall_land_xy: float = 15.0  # м: если при этом B ближе - подлёт к B на малой скорости и посадка
    approach_speed: float = 1.0  # м/с горизонтального подлёта в режиме LAND
    # манёвры восстановления в HOLD (вкл. флагом recovery): по очереди, на каждый recovery_try с
    recovery: bool = False
    recovery_wait: float = 2.0  # с в HOLD до первой попытки
    recovery_try: float = 6.0  # с на попытку
    slow_factor: float = 0.6  # замедление: доля исходных v_max и a_max
    alt_step_down: float = 15.0  # м снижения (у земли ветер слабее: степенной профиль)
    alt_step_up: float = 20.0  # м набора (выше застройки - больше свободного пространства)
    alt_min: float = 15.0
    alt_max: float = 110.0
    restore_after: float = 20.0  # с устойчивого CRUISE после замедления -> возврат к крейсерской скорости


@dataclass
class MissionCmd:
    p_ref: np.ndarray
    v_ref: np.ndarray
    a_ref: np.ndarray
    yaw_ref: float
    motors_on: bool
    integrate: bool = True


class MissionManager:
    def __init__(self, planner: LocalPlanner, A, B, params: MissionParams | None = None):
        self.pl = planner
        self.A = np.asarray(A, float)
        self.B = np.asarray(B, float)
        self.P = params or MissionParams()
        self.mode = Mode.PREFLIGHT
        self.events: list[tuple[float, str]] = []
        self.gnss_lost = False
        self.t_mode = 0.0
        self.yaw = 0.0
        self._z_ref = 0.0
        self._bad_since = None
        self._land_xy = None
        self.goal = np.array([self.B[0], self.B[1], self.P.approach_alt])
        planner.goal = self.goal
        self.last_plan = None
        self._near_since = None
        self._prm0 = planner.prm  # исходные ограничения скорости
        self._slowed = False
        self._good_since = None
        self._tries = 0
        self._try_t = None
        self.incidents: list[dict] = []  # аварийные эпизоды: дополняются в simulation (истина)

    # ------------------------------------------------------------ манёвры восстановления
    def _force_replan(self, geometry: bool) -> None:
        self.pl.last_plan_t = -np.inf
        self.pl._geom = None
        if geometry:
            self.pl.global_path = None
            self.pl.plan = None

    def _try_recovery(self, est: Estimate, t: float) -> bool:
        """Следующий манёвр. False - манёвры исчерпаны."""
        P = self.P
        tries = ["slow", "down", "up"]
        while self._tries < len(tries):
            kind = tries[self._tries]
            self._tries += 1
            z = float(self.goal[2])
            if kind == "slow" and not self._slowed:
                p0 = self._prm0
                self.pl.prm = replace(self.pl.prm, v_max_ground=p0.v_max_ground * P.slow_factor,
                                      v_max_air=p0.v_max_air * P.slow_factor, a_max=p0.a_max * P.slow_factor)
                self._slowed = True
                self._force_replan(False)
                what = (f"замедление: v_max {p0.v_max_ground:.0f} -> {self.pl.prm.v_max_ground:.0f} м/с, "
                        f"a_max {p0.a_max:.0f} -> {self.pl.prm.a_max:.1f} м/с²")
            elif kind == "down" and z - P.alt_step_down >= P.alt_min - 1e-6:
                self._set_alt(z - P.alt_step_down)
                what = f"снижение эшелона {z:.0f} -> {self.goal[2]:.0f} м (ветер у земли слабее)"
            elif kind == "up" and z + P.alt_step_up <= P.alt_max + 1e-6:
                self._set_alt(z + P.alt_step_up)
                what = f"набор эшелона {z:.0f} -> {self.goal[2]:.0f} м (выше застройки)"
            else:
                continue
            self._try_t = t
            self.events.append((t, f"восстановление {self._tries}/{len(tries)}: {what}"))
            self.incidents.append({"t": round(t, 2), "type": "recovery", "action": what})
            return True
        return False

    def _set_alt(self, z: float) -> None:
        self.goal = np.array([self.B[0], self.B[1], z])
        self.pl.goal = self.goal
        self._force_replan(True)

    def _incident(self, t: float, kind: str, est: Estimate, why: str) -> None:
        self.incidents.append({"t": round(t, 2), "type": kind, "reason": why,
                               "est_pos": np.round(est.p, 1).tolist(),
                               "est_speed": round(float(np.linalg.norm(est.v)), 2),
                               "pos_std": round(float(np.linalg.norm(est.pos_std[:2])), 2),
                               "gnss": bool(not self.gnss_lost or est.gnss_age < self.P.gnss_lost_after),
                               "dist_to_B_est": round(float(np.linalg.norm(est.p[:2] - self.B[:2])), 1),
                               "thrust_ratio": round(float(getattr(self.last_plan, "max_thrust_ratio", 0.0) or 0.0), 2)
                               if self.last_plan is not None else None,
                               "r_req": round(float(self.last_plan.r_req), 2) if self.last_plan is not None else None})

    def _set(self, mode: Mode, t: float, why: str = "") -> None:
        self.events.append((t, f"{self.mode.value} -> {mode.value}" + (f": {why}" if why else "")))
        self.mode, self.t_mode = mode, t

    @property
    def done(self) -> bool:
        return self.mode in (Mode.LANDED, Mode.FAILED_TIMEOUT)

    def step(self, est: Estimate, dt: float = 0.01) -> MissionCmd:
        P, t = self.P, est.t
        z0 = np.zeros(3)
        if not self.gnss_lost and est.gnss_age > P.gnss_lost_after and t > P.preflight_time + 1.0:
            self.gnss_lost = True
            self.events.append((t, f"GNSS потерян (нет обновлений {est.gnss_age:.1f} с), pos_std={est.pos_std.round(2).tolist()}"))
        if t > P.t_max and not self.done:
            self._set(Mode.FAILED_TIMEOUT, t, "превышено t_max")
        m = self.mode
        if m == Mode.PREFLIGHT:
            if t >= P.preflight_time:
                self._z_ref = est.p[2]
                self._set(Mode.TAKEOFF, t)
            return MissionCmd(est.p.copy(), z0, z0, self.yaw, False, False)
        if m == Mode.TAKEOFF:
            self._z_ref = min(self._z_ref + P.climb_rate * dt, self.A[2] + P.takeoff_alt)
            p_ref = np.array([self.A[0], self.A[1], self._z_ref])
            vz = P.climb_rate if self._z_ref < self.A[2] + P.takeoff_alt else 0.0
            if est.p[2] > self.A[2] + P.takeoff_alt - P.takeoff_done_tol and abs(est.v[2]) < 0.5:
                self._set(Mode.CRUISE, t)
            return MissionCmd(p_ref, np.array([0, 0, vz]), z0, self.yaw, True)
        if m in (Mode.CRUISE, Mode.HOLD):
            plan = self.pl.update_from_estimate(est)
            self.last_plan = plan
            p_ref, v_ref, a_ref = plan.traj.sample(t)
            if np.linalg.norm(v_ref[:2]) > 1.5:
                self.yaw = float(np.arctan2(v_ref[1], v_ref[0]))
            d_xy = float(np.linalg.norm(est.p[:2] - self.B[:2]))
            speed = float(np.linalg.norm(est.v))
            ok, reason = plan.ok, plan.reason
            # траектория закончилась, а прибытия нет: путь оборвался до цели (цель недопустима с текущим запасом)
            if ok and t > plan.traj.t[-1] + P.stall_time and d_xy >= P.arrive_xy:
                if d_xy <= P.stall_land_xy:
                    return self._start_land(est, t, Mode.LAND, self.B[:2],
                                            f"маршрут закончился в {d_xy:.1f} м от B: подлёт на "
                                            f"{P.approach_speed:.0f} м/с и посадка")
                ok, reason = False, f"маршрут закончился в {d_xy:.0f} м от B"
            if not ok:
                self._good_since = None
                if self._bad_since is None:
                    self._bad_since = t
                    self._tries, self._try_t = 0, None
                    self._set(Mode.HOLD, t, reason)
                    self._incident(t, "hold", est, reason)
                elif P.recovery and ((self._try_t is None and t - self._bad_since > P.recovery_wait)
                                     or (self._try_t is not None and t - self._try_t > P.recovery_try)):
                    if not self._try_recovery(est, t):
                        return self._start_land(est, t, Mode.ABORT_LAND, est.p[:2],
                                                f"манёвры восстановления не помогли ({reason})", reason)
                elif not P.recovery and t - self._bad_since > P.hold_timeout:
                    return self._start_land(est, t, Mode.ABORT_LAND, est.p[:2],
                                            f"план недоступен дольше {P.hold_timeout:.0f} с ({reason})", reason)
            else:
                if self._bad_since is not None:
                    held = t - self._bad_since
                    self._bad_since = None
                    how = f" после манёвра {self._tries}" if self._try_t is not None else ""
                    self._set(Mode.CRUISE, t, f"план восстановлен{how}, удержание {held:.1f} с")
                    if held < 1.0 and self._try_t is None and self.incidents and self.incidents[-1]["type"] == "hold":
                        self.incidents.pop()  # кратковременный отказ одного цикла планировщика - не инцидент
                    else:
                        self.incidents.append({"t": round(t, 2), "type": "recovered", "held_s": round(held, 1),
                                               "attempts": self._tries if self._try_t is not None else 0})
                if self._good_since is None:
                    self._good_since = t
                if self._slowed and t - self._good_since > P.restore_after:  # условия позволяют - снова быстрее
                    self.pl.prm = self._prm0
                    self._slowed = False
                    self._force_replan(False)
                    self.events.append((t, f"ускорение: возврат к крейсерской скорости {self._prm0.v_max_ground:.0f} м/с "
                                           f"после {P.restore_after:.0f} с устойчивого полёта"))
                if d_xy < P.arrive_xy and speed < P.arrive_speed_gusty:
                    self._near_since = self._near_since if self._near_since is not None else t
                else:
                    self._near_since = None
                arrived = (plan.reached or d_xy < P.arrive_dist) and speed < P.arrive_speed
                if arrived or (self._near_since is not None and t - self._near_since >= P.arrive_settle):
                    return self._start_land(est, t, Mode.LAND, self.B[:2],
                                            f"прибыли, оценка: {d_xy:.2f} м от B по горизонтали, "
                                            f"высота {est.p[2]:.0f} м, скорость {speed:.1f} м/с, "
                                            f"pos_std={est.pos_std.round(2).tolist()}")
            return MissionCmd(p_ref, v_ref, a_ref, self.yaw, True)
        if m in (Mode.LAND, Mode.ABORT_LAND):
            # горизонтальный подлёт к точке посадки на малой скорости, снижение - когда над ней
            dxy = self._land_xy - self._xy_ref
            dist = float(np.linalg.norm(dxy))
            step = P.approach_speed * dt
            v_xy = np.zeros(2)
            if dist > step:
                v_xy = dxy / dist * P.approach_speed
                self._xy_ref = self._xy_ref + dxy / dist * step
            else:
                self._xy_ref = self._land_xy.copy()
            over = float(np.linalg.norm(self._land_xy - est.p[:2])) < 2.0 and dist <= step
            rate = (P.descent_fast if est.height > P.low_alt else P.descent_slow) if over else 0.0
            self._z_ref -= rate * dt
            p_ref = np.array([self._xy_ref[0], self._xy_ref[1], self._z_ref])
            if est.height < P.touchdown_height and t - self.t_mode > 1.0:
                self._set(Mode.LANDED, t, f"касание по оценке, высота {est.height:.2f} м")
                return MissionCmd(est.p.copy(), z0, z0, self.yaw, False, False)
            return MissionCmd(p_ref, np.array([v_xy[0], v_xy[1], -rate]), z0, self.yaw, True)
        return MissionCmd(est.p.copy(), z0, z0, self.yaw, False, False)

    def _start_land(self, est: Estimate, t: float, mode: Mode, xy, why: str, cause: str = "") -> MissionCmd:
        self._land_xy = np.asarray(xy, float).copy()
        self._xy_ref = est.p[:2].copy()
        self._z_ref = est.p[2]
        self._near_since = None
        self._set(mode, t, why)
        if mode == Mode.ABORT_LAND:
            self._incident(t, "abort_land", est, cause or why)
        return MissionCmd(np.array([self._xy_ref[0], self._xy_ref[1], self._z_ref]), np.zeros(3), np.zeros(3),
                          self.yaw, True)
