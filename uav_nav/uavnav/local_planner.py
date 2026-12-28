"""Шаг 8. Локальное планирование: сглаживание, профиль скорости, ветер, неопределённость, риск.

Вход (5 Гц): оценка состояния (p, v, pos_std, vel_std из ESKF), оценка среднего ветра,
известная карта (WorldMap) и цель. Выход: траектория - точки ENU с метками времени, скоростями
и ускорениями (Trajectory), шаг DT = 5 мс, горизонт horizon_time.

Алгоритм на каждом цикле:
  1. Требуемый зазор r_req = радиус корпуса + запас слежения + k_sigma * sigma(горизонт), где
     sigma(tau) = sqrt(sigma_p^2 + (sigma_v*tau)^2) - рост неопределённости за горизонт
     (ошибка скорости считается постоянной на горизонте; без GNSS она не убывает).
  2. Глобальный путь (GlobalPlanner, шаг 7) переиспользуется, пока его остаток проходит с зазором
     r_req по точной геометрии; иначе (зазор вырос, дрон ушёл с пути, путь заблокирован) - глобальное
     перепланирование из текущего положения.
  3. Ломаная [старт, (точка вдоль текущей скорости), остаток пути] сглаживается в углах кривыми
     Безье 5-го порядка: три первые и три последние контрольные точки лежат на прилегающих отрезках,
     поэтому касательная и кривизна (=0) на стыках непрерывны (G2). Кривая лежит в треугольнике
     (V - d*u1, V, V + d*u2). Зазор проверяется по ТОЧНОЙ геометрии; при нарушении длина
     сглаживания d угла уменьшается вдвое (при d -> 0 кривая стремится к исходной допустимой ломаной);
     если d стало ~0, в вершине ставится остановка (v = 0).
  4. Профиль скорости по длине дуги (прямой и обратный проходы):
       |v| <= v_max_ground;  |v*T - w| <= v_max_air - gust_margin (воздушная скорость, w - ветер);
       |a|^2 = a_t^2 + (v^2*kappa)^2 <= a_max^2;  v(0) = v0, v(конец) = 0.
  5. Физическая проверка: по модели сопротивления из dynamics.py (тот же расчёт, что в Quadrotor)
     решается требуемая тяга m*(a - g) - R*F_aero(R^T*(v - w)) при курсе вдоль скорости;
     где тяга > (1 - thrust_reserve) * 4 * T_max, локально снижаются допустимые a и v, профиль
     пересчитывается.
  6. Оценка риска столкновения: P_i = Phi(-(d_i - body_radius) / sigma_n), d_i - точное расстояние
     до препятствия/земли, sigma_n - СКО ошибки положения вдоль нормали к ближайшему препятствию
     (градиент ESDF). Отдаётся максимум по горизонту (см. ограничения в README_step8.md).

Если допустимой траектории нет - отдаётся траектория торможения (ok=False, reason).
Ветер учитывается только как ограничение по воздушной скорости и тяге; сам ветер к траектории
не прибавляется (ASSUMPTIONS.md п.3). Скорость и ускорение траектории - относительно земли.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .common import DT, GRAV
from .dynamics import QuadParams
from .global_planner import GlobalPlanner
from .world_map import WorldMap


# ===================================================================== параметры
@dataclass(frozen=True)
class LocalPlannerParams:
    v_max_ground: float = 15.0  # м/с, ASSUMPTIONS п.5 (макс. скорость) [ДОПУЩЕНИЕ]
    v_max_air: float = 15.0  # м/с, то же значение как предел воздушной скорости [ДОПУЩЕНИЕ, трактовка п.5]
    a_max: float = 5.0  # м/с^2, п.5 (~5 м/с^2); применяется к полному ускорению [ДОПУЩЕНИЕ]
    thrust_reserve: float = 0.25  # доля тяги, оставляемая регулятору и порывам [ДОПУЩЕНИЕ]
    body_radius: float = 0.6  # м: плечо 0.35 (dynamics) + радиус винта ~0.25 [ДОПУЩЕНИЕ]
    tracking_margin: float = 1.0  # м, запас на ошибку слежения регулятора [ДОПУЩЕНИЕ, уточнить по шагу 9]
    k_sigma: float = 3.0  # множитель СКО неопределённости положения [ДОПУЩЕНИЕ]
    gust_margin: float = 0.0  # м/с, запас воздушной скорости на порыв (вход, напр. 2*sigma порыва)
    horizon_time: float = 10.0  # с, длина выдаваемой траектории [ДОПУЩЕНИЕ]
    replan_period: float = 0.2  # с, 5 Гц (ASSUMPTIONS п.2)
    ds: float = 0.25  # м, шаг дискретизации пути по длине дуги
    blend_max: float = 20.0  # м, макс. длина сглаживания угла
    reinit_dist: float = 2.0  # м: если оценка дальше от опорной точки - старт от оценки [ДОПУЩЕНИЕ]
    goal_tol: float = 0.5  # м, цель считается достигнутой (для выдачи зависания)
    max_feas_iter: int = 20  # итерации снижения a/v по тяге
    global_extra_clearance: float = 1.0  # м, гистерезис: глобальный путь строится с r_req + это [ДОПУЩЕНИЕ]
    seg_check_step: float = 1.0  # м, шаг выборочной проверки отрезков (как в GlobalPlanner._shortcut)


# ===================================================================== траектория
@dataclass
class Trajectory:
    """Интерфейс траектории для управления (шаг 9).

    t (N,) с - виртуальное время, монотонно, шаг DT; p, v, a (N,3) - ENU относительно земли (м, м/с, м/с^2).
    После t[-1] траектория продолжается постоянной точкой p[-1] (v = a = 0, если в конце v[-1] = 0).
    """
    t: np.ndarray
    p: np.ndarray
    v: np.ndarray
    a: np.ndarray
    s: np.ndarray | None = None  # длина дуги вдоль геометрии планировщика (служебное)

    def s_at(self, t: float) -> float | None:
        return None if self.s is None else float(np.interp(t, self.t, self.s))

    @property
    def t0(self) -> float:
        return float(self.t[0])

    @property
    def t_end(self) -> float:
        return float(self.t[-1])

    def sample(self, t: float):
        """(p, v, a) в момент t: линейная интерполяция между отсчётами, вне диапазона - зажим к краю."""
        if t <= self.t[0]:
            return self.p[0].copy(), self.v[0].copy(), self.a[0].copy()
        if t >= self.t[-1]:
            stop = np.linalg.norm(self.v[-1]) < 1e-9
            return self.p[-1].copy(), self.v[-1].copy() if not stop else np.zeros(3), \
                self.a[-1].copy() if not stop else np.zeros(3)
        i = int(np.searchsorted(self.t, t) - 1)
        i = min(max(i, 0), len(self.t) - 2)
        f = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        lerp = lambda x: x[i] + f * (x[i + 1] - x[i])  # noqa: E731
        return lerp(self.p), lerp(self.v), lerp(self.a)


@dataclass
class LocalPlan:
    ok: bool
    traj: Trajectory
    r_req: float  # требуемый зазор, использованный при планировании, м
    min_clearance: float  # мин. точное расстояние траектории до препятствий/земли, м
    risk_max: float  # макс. по горизонту вероятность столкновения в точке (оценка, см. README)
    sigma_margin_min: float  # мин. (d - body_radius) / sigma_n
    replanned_global: bool
    reason: str = ""
    max_thrust_ratio: float = 0.0  # макс. требуемая тяга / (4*T_max)
    reached: bool = False


# ===================================================================== геометрия
def _bezier5(V, u1, u2, d, n):
    """Квинтическая кривая сглаживания угла в вершине V (G2 стыковка с прямыми)."""
    B = np.array([V - d * u1, V - 2 * d / 3 * u1, V - d / 3 * u1, V + d / 3 * u2, V + 2 * d / 3 * u2, V + d * u2])
    u = np.linspace(0.0, 1.0, n)[:, None]
    coef = [1, 5, 10, 10, 5, 1]
    return sum(coef[k] * (1 - u) ** (5 - k) * u ** k * B[k] for k in range(6))


def _clean_polyline(pts):
    pts = np.asarray(pts, float)
    out = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - out[-1]) > 1e-6:
            out.append(p)
    return np.array(out)


@dataclass
class _Dense:
    s: np.ndarray  # (N,) длина дуги
    p: np.ndarray  # (N,3)
    T: np.ndarray  # (N,3) единичная касательная
    kN: np.ndarray  # (N,3) вектор кривизны dT/ds
    kappa: np.ndarray  # (N,)
    piece: np.ndarray  # (N,) номер вершины сглаживания, -1 - прямая
    stops: np.ndarray  # индексы обязательных остановок
    dist: np.ndarray | None = None  # точное расстояние до препятствий в точках


def _densify(pts, d, ds):
    M = len(pts)
    seg = pts[1:] - pts[:-1]
    L = np.linalg.norm(seg, axis=1)
    U = seg / L[:, None]
    fine, ids = [pts[0][None]], [np.array([-1])]
    stop_pts = []
    h = ds / 4.0
    for i in range(M - 1):
        a = pts[i] + d[i] * U[i]
        b = pts[i + 1] - d[i + 1] * U[i]
        n = max(int(np.ceil(np.linalg.norm(b - a) / h)), 1)
        lin = a[None] + (b - a)[None] * np.linspace(0, 1, n + 1)[1:, None]
        fine.append(lin)
        ids.append(np.full(len(lin), -1))
        j = i + 1
        if j < M - 1:
            if d[j] > 0:
                nb = max(int(np.ceil(2 * d[j] / (h / 2))), 16)
                cur = _bezier5(pts[j], U[i], U[j], d[j], nb)[1:]
                fine.append(cur)
                ids.append(np.full(len(cur), j))
            elif np.dot(U[i], U[j]) < 1 - 1e-6:
                stop_pts.append(pts[j])
    F = np.vstack(fine)
    I = np.concatenate(ids)
    keep = np.r_[True, np.linalg.norm(np.diff(F, axis=0), axis=1) > 1e-9]
    F, I = F[keep], I[keep]
    sf = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(F, axis=0), axis=1))]
    S = sf[-1]
    n = max(int(np.ceil(S / ds)), 2)
    s = np.linspace(0.0, S, n + 1)
    P = np.stack([np.interp(s, sf, F[:, k]) for k in range(3)], axis=1)
    piece = I[np.clip(np.searchsorted(sf, s), 0, len(I) - 1)]
    dsu = s[1] - s[0]
    T = np.zeros_like(P)
    T[1:-1] = P[2:] - P[:-2]
    T[0] = P[1] - P[0]
    T[-1] = P[-1] - P[-2]
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    kN = np.zeros_like(P)
    kN[1:-1] = (P[2:] - 2 * P[1:-1] + P[:-2]) / dsu ** 2
    kappa = np.linalg.norm(kN, axis=1)
    stops = []
    for sp in stop_pts:
        stops.append(int(np.argmin(np.linalg.norm(P - sp, axis=1))))
    return _Dense(s, P, T, kN, kappa, piece, np.array(stops, int))


# ===================================================================== планировщик
class LocalPlanner:
    def __init__(self, world: WorldMap, goal, params: LocalPlannerParams | None = None,
                 quad: QuadParams | None = None, global_planner: GlobalPlanner | None = None):
        self.world = world
        self.goal = np.asarray(goal, float)
        self.prm = params or LocalPlannerParams()
        self.quad = quad or QuadParams()
        self._gp = global_planner
        self.global_path: np.ndarray | None = None
        self.plan: LocalPlan | None = None
        self.last_plan_t = -np.inf
        self.n_global_replans = 0
        self._geom: _Dense | None = None  # текущая сглаженная геометрия (сохраняется между циклами)

    @property
    def gp(self) -> GlobalPlanner:
        if self._gp is None:
            self._gp = GlobalPlanner(self.world)
        return self._gp

    # ------------------------------------------------------------ неопределённость
    def sigma_over_horizon(self, pos_std, vel_std, tau):
        """СКО положения по осям через tau секунд: sqrt(sp^2 + (sv*tau)^2)."""
        ps, vs = np.asarray(pos_std, float), np.asarray(vel_std, float)
        tau = np.atleast_1d(np.asarray(tau, float))
        return np.sqrt(ps[None] ** 2 + (vs[None] * tau[:, None]) ** 2)

    def required_clearance(self, pos_std, vel_std) -> float:
        prm = self.prm
        sig = self.sigma_over_horizon(pos_std, vel_std, prm.horizon_time)[0].max()
        return prm.body_radius + prm.tracking_margin + prm.k_sigma * float(sig)

    # ------------------------------------------------------------ физическая модель
    def aero_force_body(self, vb: np.ndarray) -> np.ndarray:
        """Векторизованная копия Quadrotor.aero_force_body (те же параметры QuadParams)."""
        q = self.quad
        sp = np.linalg.norm(vb, axis=-1, keepdims=True)
        return -0.5 * q.rho * np.asarray(q.cda) * sp * vb - np.asarray(q.k_lin) * vb

    def required_thrust(self, v: np.ndarray, a: np.ndarray, wind: np.ndarray, return_aero: bool = False):
        """Требуемая суммарная тяга (Н) и наклон (рад) для (v, a) при ветре; курс вдоль скорости.
        return_aero=True - также аэродинамическая сила в мире (N,3), Н."""
        m = self.quad.mass
        v = np.atleast_2d(v)
        a = np.atleast_2d(a)
        w = np.broadcast_to(np.asarray(wind, float), v.shape)
        v_air = v - w
        base = m * (a - GRAV)
        f = base.copy()
        hs = np.linalg.norm(v[:, :2], axis=1)
        psi = np.where(hs > 0.1, np.arctan2(v[:, 1], v[:, 0]), 0.0)
        xc = np.stack([np.cos(psi), np.sin(psi), np.zeros_like(psi)], axis=1)
        for _ in range(4):
            zb = f / np.linalg.norm(f, axis=1, keepdims=True)
            yb = np.cross(zb, xc)
            yb /= np.linalg.norm(yb, axis=1, keepdims=True)
            xb = np.cross(yb, zb)
            R = np.stack([xb, yb, zb], axis=2)  # столбцы - оси корпуса в мире
            vb = np.einsum("nji,nj->ni", R, v_air)
            Fw = np.einsum("nij,nj->ni", R, self.aero_force_body(vb))
            f = base - Fw
        thrust = np.linalg.norm(f, axis=1)
        tilt = np.arccos(np.clip(f[:, 2] / thrust, -1, 1))
        return (thrust, tilt, Fw) if return_aero else (thrust, tilt)

    def _wind_at(self, wind, pts):
        if wind is None:
            return np.zeros_like(pts)
        if callable(wind):
            return np.asarray(wind(pts), float).reshape(pts.shape)
        return np.broadcast_to(np.asarray(wind, float), pts.shape).copy()

    # ------------------------------------------------------------ профиль скорости
    def _speed_profile(self, D: _Dense, v0, v_cap, a_lim):
        n = len(D.s)
        ds = np.diff(D.s)
        k = D.kappa
        vl = v_cap.copy()
        with np.errstate(divide="ignore"):
            vk = np.where(k > 1e-9, np.sqrt(a_lim / np.maximum(k, 1e-12)), np.inf)
        vl = np.minimum(vl, vk)
        vl[D.stops] = 0.0
        vl[-1] = 0.0
        v = vl.copy()
        v[0] = v0  # старт задан текущей скоростью
        v2 = v ** 2
        # прямой проход (разгон)
        for i in range(n - 1):
            km = max(k[i], k[i + 1])
            am = min(a_lim[i], a_lim[i + 1])
            at = math.sqrt(max(am * am - (v2[i] * km) ** 2, 0.0))
            c = v2[i] + 2 * ds[i] * at
            at = math.sqrt(max(am * am - (c * km) ** 2, 0.0))
            c = min(c, v2[i] + 2 * ds[i] * at) if at > 0 else v2[i]
            if v2[i + 1] > c:
                v2[i + 1] = c
        # обратный проход (торможение)
        for i in range(n - 2, -1, -1):
            km = max(k[i], k[i + 1])
            am = min(a_lim[i], a_lim[i + 1])
            at = math.sqrt(max(am * am - (v2[i + 1] * km) ** 2, 0.0))
            c = v2[i + 1] + 2 * ds[i] * at
            at = math.sqrt(max(am * am - (c * km) ** 2, 0.0))
            c = min(c, v2[i + 1] + 2 * ds[i] * at) if at > 0 else v2[i + 1]
            if i == 0:
                break  # v(0) задана состоянием, не уменьшаем
            if v2[i] > c:
                v2[i] = c
        return np.sqrt(np.maximum(v2, 0.0))

    def _air_speed_cap(self, T, w):
        """Макс. путевая скорость вдоль T при ветре w: |v*T - w| <= Va."""
        Va = self.prm.v_max_air - self.prm.gust_margin
        b = np.einsum("ij,ij->i", T, w)
        disc = b * b - (np.einsum("ij,ij->i", w, w) - Va * Va)
        cap = np.where(disc >= 0, b + np.sqrt(np.maximum(disc, 0.0)), -1.0)
        return cap  # < 0 - лететь вдоль T нельзя

    # ------------------------------------------------------------ построение траектории
    def build_trajectory(self, waypoints, v0: float, t0: float, r_req: float, wind=None,
                         horizon: float | None = None):
        """Ломаная (с зазором r_req) -> гладкая траектория. Возвращает (Trajectory|None, info dict)."""
        pts = _clean_polyline(waypoints)
        if len(pts) < 2:
            tr = Trajectory(np.array([t0]), pts[:1].copy(), np.zeros((1, 3)), np.zeros((1, 3)))
            return tr, {"reason": "", "max_thrust_ratio": 0.0}
        D, reason = self._geometry(pts, r_req)
        if D is None:
            return None, {"reason": reason, "max_thrust_ratio": 0.0}
        return self._timing(D, v0, t0, wind, horizon)

    def _geometry(self, pts, r_req):
        """Сглаженная геометрия пути с зазором r_req по точной карте: (_Dense | None, причина)."""
        prm = self.prm
        M = len(pts)
        seg = pts[1:] - pts[:-1]
        L = np.linalg.norm(seg, axis=1)
        d = np.zeros(M)
        for j in range(1, M - 1):
            u1, u2 = seg[j - 1] / L[j - 1], seg[j] / L[j]
            if np.dot(u1, u2) > 1 - 1e-9:
                continue  # коллинеарно
            lim_in = L[j - 1] if j - 1 == 0 else L[j - 1] / 2
            lim_out = L[j] if j == M - 2 else L[j] / 2
            d[j] = min(prm.blend_max, 0.95 * lim_in, 0.95 * lim_out)
        # зазор по точной геометрии, уменьшение сглаживания при нарушении
        for _ in range(30):
            D = _densify(pts, d, prm.ds)
            dist = self.world.distance(D.p)
            # прямые отрезки проверены выборкой с шагом seg_check_step: расстояние 1-липшицево,
            # поэтому между отсчётами зазор может быть меньше на <= seg_check_step/2
            tol = np.where(D.piece < 0, 0.5 * prm.seg_check_step, 0.0) + 1e-6
            bad = dist < r_req - tol
            if not bad.any():
                break
            bad_pieces = set(D.piece[bad].tolist())
            if -1 in bad_pieces or (len(bad_pieces) and all(d[j] == 0 for j in bad_pieces)):
                return None, f"отрезок ломаной ближе r_req={r_req:.2f} м к препятствию"
            for j in bad_pieces:
                d[j] = d[j] / 2 if d[j] > 0.05 else 0.0
        else:
            return None, "не удалось сгладить с требуемым зазором"
        D.dist = dist
        return D, ""

    def _timing(self, D: "_Dense", v0: float, t0: float, wind=None, horizon: float | None = None):
        """Профиль скорости + проверка тяги + параметризация временем (шаг DT)."""
        prm = self.prm
        info = {"reason": "", "max_thrust_ratio": 0.0}
        w = self._wind_at(wind, D.p)
        cap_air = self._air_speed_cap(D.T, w)
        if np.any(cap_air[:-1] <= 0):
            info["reason"] = "ветер превышает допустимую воздушную скорость: движение по пути невозможно"
            return None, info
        v_cap = np.minimum(prm.v_max_ground, np.maximum(cap_air, 0.0))
        a_lim = np.full(len(D.s), prm.a_max)
        thr_max = (1 - prm.thrust_reserve) * 4 * self.quad.t_max
        for it in range(prm.max_feas_iter):
            vs = self._speed_profile(D, v0, v_cap, a_lim)
            at = np.zeros(len(vs))
            at[:-1] = (vs[1:] ** 2 - vs[:-1] ** 2) / (2 * np.diff(D.s))
            at[-1] = at[-2] if len(at) > 1 else 0.0
            acc = at[:, None] * D.T + (vs ** 2)[:, None] * D.kN
            thrust, _, F_aero = self.required_thrust(vs[:, None] * D.T, acc, w, return_aero=True)
            over = thrust > thr_max * (1 + 1e-9)
            info["max_thrust_ratio"] = float(thrust.max() / (4 * self.quad.t_max))
            if not over.any():
                break
            # допустимое касательное ускорение при текущей скорости: |m*a_t*T + c| <= F_max,
            # c = m*(v^2*kN - g) - F_aero (сопротивление и центростремительная часть фиксированы)
            m = self.quad.mass
            c = m * ((vs ** 2)[:, None] * D.kN - GRAV) - F_aero
            b = np.einsum("ij,ij->i", D.T, c) / m
            disc = b * b - (np.einsum("ij,ij->i", c, c) - thr_max ** 2) / m ** 2
            at_max = np.where(disc >= 0, -b + np.sqrt(np.maximum(disc, 0.0)), 0.0)
            a_lim = np.minimum(a_lim, np.maximum(at_max * 0.98, 0.05))
            v_cap[(disc < 0) | (at_max <= 0)] *= 0.95  # не удержать даже скорость: снизить её
        else:
            info["reason"] = "требуемая тяга превышает доступную"
        # параметризация временем: на каждом отрезке ds - постоянное касательное ускорение
        ds = np.diff(D.s)
        vm = np.maximum(vs[:-1] + vs[1:], 1e-6)
        dtn = 2 * ds / vm
        tn = np.r_[0.0, np.cumsum(dtn)]
        aseg = np.where(dtn > 0, (vs[1:] - vs[:-1]) / dtn, 0.0)
        H = prm.horizon_time if horizon is None else horizon
        t_end = min(tn[-1], H)
        tt = np.arange(0.0, t_end + 1e-12, DT)
        if tt[-1] < t_end - 1e-9 and t_end == tn[-1]:
            tt = np.r_[tt, t_end]
        i = np.clip(np.searchsorted(tn, tt, side="right") - 1, 0, len(ds) - 1)
        tau = tt - tn[i]
        s = np.minimum(D.s[i] + vs[i] * tau + 0.5 * aseg[i] * tau ** 2, D.s[i + 1])
        sp = np.minimum(np.maximum(vs[i] + aseg[i] * tau, 0.0), max(vs.max(), 0.0))
        P = np.stack([np.interp(s, D.s, D.p[:, k]) for k in range(3)], axis=1)
        Tt = np.stack([np.interp(s, D.s, D.T[:, k]) for k in range(3)], axis=1)
        Tt /= np.linalg.norm(Tt, axis=1, keepdims=True)
        kNt = np.stack([np.interp(s, D.s, D.kN[:, k]) for k in range(3)], axis=1)
        Vt = sp[:, None] * Tt
        At = aseg[i][:, None] * Tt + (sp ** 2)[:, None] * kNt
        if tt[-1] >= tn[-1] - 1e-9:  # конец пути: остановка
            P[-1], Vt[-1], At[-1] = D.p[-1], 0.0, 0.0
        info["dense"] = D
        info["total_time"] = float(tn[-1])
        return Trajectory(t0 + tt, P, Vt, At, s), info

    @staticmethod
    def _tail(D: _Dense, s0: float) -> _Dense:
        """Часть геометрии от длины дуги s0 (первая точка - точно в s0, s остаётся абсолютной)."""
        j = int(np.searchsorted(D.s, s0 + 1e-9))
        j = min(j, len(D.s) - 1)
        ip = lambda X: np.array([np.interp(s0, D.s, X[:, k]) for k in range(X.shape[1])])  # noqa: E731
        T0 = ip(D.T)
        T0 /= np.linalg.norm(T0)
        kN0 = ip(D.kN)
        cat = lambda a, X: np.vstack([a[None], X[j:]])  # noqa: E731
        stops = D.stops[D.stops >= j] - j + 1
        dist = None if D.dist is None else np.r_[np.interp(s0, D.s, D.dist), D.dist[j:]]
        return _Dense(np.r_[s0, D.s[j:]], cat(ip(D.p), D.p), cat(T0, D.T), cat(kN0, D.kN),
                      np.r_[np.linalg.norm(kN0), D.kappa[j:]], np.r_[D.piece[max(j - 1, 0)], D.piece[j:]],
                      stops.astype(int), dist)

    # ------------------------------------------------------------ риск
    def collision_risk(self, traj: Trajectory, pos_std, vel_std, stride: int = 10):
        """(min_clearance, risk_max, sigma_margin_min) по точной геометрии и ESDF-нормали."""
        P = traj.p[::stride]
        if len(traj.p) and not np.allclose(P[-1], traj.p[-1]):
            P = np.vstack([P, traj.p[-1]])
        tau = np.r_[traj.t[::stride], traj.t[-1]][:len(P)] - traj.t[0]
        dist = np.asarray(self.world.distance(P), float).reshape(-1)
        n = self._esdf_normals(P)
        sig = self.sigma_over_horizon(pos_std, vel_std, tau)
        sn = np.sqrt(np.einsum("ij,ij->i", n ** 2, sig ** 2))
        sn = np.maximum(sn, 1e-9)
        m = (dist - self.prm.body_radius) / sn
        risk = 0.5 * np.array([math.erfc(x / math.sqrt(2)) for x in m])
        return float(dist.min()), float(risk.max()), float(m.min())

    def _esdf_normals(self, P):
        e = self.world.res
        offs = np.vstack([np.eye(3) * e, -np.eye(3) * e])
        Q = (P[:, None, :] + offs[None]).reshape(-1, 3)
        v = self.world.esdf_at(Q).reshape(len(P), 6)
        g = (v[:, :3] - v[:, 3:]) / (2 * e)
        nn = np.linalg.norm(g, axis=1, keepdims=True)
        g = np.where(nn > 1e-9, g / np.maximum(nn, 1e-9), np.array([0.0, 0.0, 1.0]))
        return g

    # ------------------------------------------------------------ вспомогательное
    def _path_clear(self, path, r_req, step=1.0) -> bool:
        if len(path) < 2:
            return True
        pts = []
        for a, b in zip(path[:-1], path[1:]):
            n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
            pts.append(a[None] + (b - a)[None] * np.linspace(0, 1, n + 1)[:, None])
        return bool(np.all(self.world.distance(np.vstack(pts)) >= r_req - 1e-6))

    @staticmethod
    def _project(path, p):
        """Ближайшая точка ломаной к p: (индекс отрезка, точка, расстояние)."""
        best = (0, path[0], np.inf)
        for k, (a, b) in enumerate(zip(path[:-1], path[1:])):
            ab = b - a
            L2 = float(ab @ ab)
            u = 0.0 if L2 < 1e-12 else float(np.clip((p - a) @ ab / L2, 0, 1))
            q = a + u * ab
            dd = float(np.linalg.norm(p - q))
            if dd < best[2]:
                best = (k, q, dd)
        return best

    def _global_replan(self, start, r_req):
        """Сначала с запасом (гистерезис, чтобы не перепланировать на каждом цикле при росте sigma)."""
        self.n_global_replans += 1
        for r in (r_req + self.prm.global_extra_clearance, r_req):
            res = self.gp.plan(start, self.goal, r)
            if res.ok and self._path_clear(res.path, r_req - 0.5 * self.prm.seg_check_step):
                return res.path
        return None

    def _local_polyline(self, start, v0vec, r_req):
        path = self.global_path
        k, q, _ = self._project(path, start)
        rest = path[k + 1:]
        for cand in ([start, *rest], [start, q, *rest]):
            cand = _clean_polyline(cand)
            if self.world.segment_free(cand[0], cand[1], r_req, step=0.5):
                break
        else:
            return None
        sp = float(np.linalg.norm(v0vec))
        if sp > 0.1 and len(cand) >= 2:  # продолжение вдоль текущей скорости (непрерывность касательной)
            lead = max(sp * sp / self.prm.a_max, 1.0)
            u = v0vec / sp
            for _ in range(6):
                pl = start + u * lead
                if (self.world.segment_free(start, pl, r_req, step=0.5)
                        and self.world.segment_free(pl, cand[1], r_req, step=0.5)):
                    cand = np.vstack([start, pl, cand[1:]])
                    break
                lead /= 2
        return cand

    def _stop_trajectory(self, t, p0, v0vec, r_req, wind):
        sp = float(np.linalg.norm(v0vec))
        if sp < 0.1:
            return Trajectory(np.array([t, t + DT]), np.vstack([p0, p0]), np.zeros((2, 3)), np.zeros((2, 3)))
        L = sp * sp / (2 * self.prm.a_max) * 1.05 + 0.1
        traj, _ = self.build_trajectory([p0, p0 + v0vec / sp * L], sp, t, r_req=-np.inf, wind=None)
        return traj

    # ------------------------------------------------------------ основной цикл 5 Гц
    def update(self, t: float, p_est, v_est, pos_std, vel_std, wind=None, force: bool = False) -> LocalPlan:
        """Цикл планировщика. Вызывать с частотой управления; пересчёт идёт раз в replan_period."""
        if (not force and self.plan is not None
                and t - self.last_plan_t < self.prm.replan_period - 1e-9):
            return self.plan
        prm = self.prm
        p_est, v_est = np.asarray(p_est, float), np.asarray(v_est, float)
        r_req = self.required_clearance(pos_std, vel_std)
        # точка старта: продолжение предыдущей опорной траектории, если оценка рядом с ней
        start, v0vec = p_est, v_est
        s_ref = None
        if self.plan is not None and self.plan.traj is not None:
            pr, vr, _ = self.plan.traj.sample(t)
            if np.linalg.norm(p_est - pr) <= prm.reinit_dist:
                start, v0vec = pr, vr
                if self.plan.ok and self._geom is not None:
                    s_ref = self.plan.traj.s_at(t)
        self.last_plan_t = t
        if np.linalg.norm(start - self.goal) < prm.goal_tol and np.linalg.norm(v0vec) < 0.2:
            tr = Trajectory(np.array([t, t + DT]), np.vstack([self.goal, self.goal]), np.zeros((2, 3)),
                            np.zeros((2, 3)))
            self.plan = self._finish(True, tr, r_req, False, "цель достигнута", pos_std, vel_std, 0.0, True)
            return self.plan
        # (а) продолжение: та же геометрия, новый профиль скорости (новые ветер/ограничения) от точки s_ref.
        # Геометрия сохраняется, пока проходит с текущим r_req: иначе receding-horizon "уводит" путь.
        if s_ref is not None:
            D = self._tail(self._geom, s_ref)
            tol = np.where(D.piece < 0, 0.5 * prm.seg_check_step, 0.0) + 1e-6
            if np.all(D.dist >= r_req - tol):
                traj, info = self._timing(D, float(np.linalg.norm(v0vec)), t, wind)
                self.plan = self._finish(not info["reason"], traj, r_req, False, info["reason"], pos_std,
                                         vel_std, info["max_thrust_ratio"], False)
                return self.plan
        # (б) новая геометрия: от оценки/опорной точки через остаток глобального пути
        self._geom = None
        replanned = False
        if self.global_path is None or not self._path_clear(self._remaining(start),
                                                            r_req - 0.5 * prm.seg_check_step):
            self.global_path = self._global_replan(start, r_req)
            replanned = True
        traj, info = None, {"reason": "глобальный путь не найден", "max_thrust_ratio": 0.0}
        if self.global_path is not None:
            poly = self._local_polyline(start, v0vec, r_req)
            if poly is None and not replanned:
                self.global_path = self._global_replan(start, r_req)
                replanned = True
                poly = self._local_polyline(start, v0vec, r_req) if self.global_path is not None else None
            if poly is not None:
                D, reason = self._geometry(_clean_polyline(poly), r_req)
                if D is not None:
                    self._geom = D
                    traj, info = self._timing(D, float(np.linalg.norm(v0vec)), t, wind)
                else:
                    info["reason"] = reason
            else:
                info["reason"] = "нет допустимого соединения с глобальным путём"
        if traj is None:
            stop = self._stop_trajectory(t, start, v0vec, r_req, wind)
            self.plan = self._finish(False, stop, r_req, replanned, info["reason"], pos_std, vel_std,
                                     0.0, False)
            return self.plan
        self.plan = self._finish(not info["reason"], traj, r_req, replanned, info["reason"], pos_std, vel_std,
                                 info["max_thrust_ratio"], False)
        return self.plan

    def update_from_estimate(self, est, wind=None, force: bool = False) -> LocalPlan:
        """Удобная обёртка для uavnav.estimator.Estimate."""
        return self.update(est.t, est.p, est.v, est.pos_std, est.vel_std, wind, force)

    def _remaining(self, start):
        if self.global_path is None:
            return np.zeros((0, 3))
        k, q, _ = self._project(self.global_path, start)
        return _clean_polyline(np.vstack([q[None], self.global_path[k + 1:]]))

    def _finish(self, ok, traj, r_req, replanned, reason, pos_std, vel_std, thr, reached):
        mc, risk, sm = self.collision_risk(traj, pos_std, vel_std)
        return LocalPlan(ok, traj, r_req, mc, risk, sm, replanned, reason, thr, reached)
