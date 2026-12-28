"""Шаг 5. Локализация: ESKF (error-state EKF), 20 состояний ошибки.

Номинальное состояние: p, v (ENU), q (body->world), b_a, b_g, e_gnss, b_mag, s_flow.
Ошибка: dx = [dp, dv, dtheta (в корпусе), db_a, db_g, e_gnss, db_mag, ds_flow],  R = R_hat * Exp(dtheta).
e_gnss - коррелированная (Гаусса-Маркова) ошибка положения GNSS: z_gnss = p + e_gnss + шум.
b_mag  - постоянное смещение курса магнитометра (рад): z_mag = yaw + b_mag + шум.
s_flow - постоянная ошибка масштаба оптического потока: z_flow = (1 + s_flow) (R^T v)_xy + шум.
Постоянные ошибки ОБЯЗАНЫ быть состояниями: если считать их белым шумом, каждое обновление
"усредняет" их и фильтр становится переуверенным. Аудит 2026-12-09: без b_mag и s_flow после
потери GNSS фильтр заявлял СКО 3.3 м при фактической ошибке 20-110 м (NEES ~430 вместо 2).

Предсказание по IMU (200 Гц):  a = R (f_m - b_a) + g;  q <- q (x) Exp((w_m - b_g) dt).
Ветер в фильтре НЕ участвует: акселерометр измеряет удельную силу, включающую аэродинамику.

Обновления (если датчик исправен):
  GNSS (положение, скорость) - только пока есть связь;
  радиовысотомер: z - S(x,y) = r*R33  (S - высота поверхности из известной карты), с проверкой
    неоднозначности S в пределах ±3 сигма горизонтальной ошибки и chi^2-гейтом;
  оптический поток: (1 + s_flow) (R^T v)_{xy} = v_flow;
  магнитометр: курс + b_mag.
Наблюдаемость (ТЗ 3.5): b_mag и s_flow наблюдаемы только при GNSS; после потери связи они
замораживаются вместе с неопределённостью. Горизонтальное положение без GNSS не наблюдаемо
вообще (нет привязки к карте по горизонтали) - дрейф неограничен, фильтр отдаёт честную
ковариацию, чтобы планировщик/менеджер миссии увеличили запасы.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import GRAV, quat_exp, quat_mul, quat_normalize, quat_to_rot, skew, wrap_pi, yaw_of
from .sensors import AltSample, FlowSample, GnssSample, ImuSample, MagSample, SensorParams

N_ERR = 21  # размер вектора ошибки
I_BM, I_SF, I_MD = 18, 19, 20  # индексы b_mag, s_flow и магнитной помехи d_mag (Гаусс-Марков)
CHI2_1_999 = 10.83  # порог chi^2 (1 степень свободы, 99.9 %)


@dataclass
class Estimate:
    t: float
    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    w: np.ndarray  # угловая скорость с поправкой смещения, рад/с
    pos_std: np.ndarray  # 1-сигма по осям ENU, м
    vel_std: np.ndarray
    height: float  # оценка высоты над поверхностью (для посадки)
    gnss_age: float  # с с момента последнего обновления GNSS (inf, если не было)


class ESKF:
    def __init__(self, sp: SensorParams | None = None, surface_height=None, surface_range=None):
        """surface_height(x, y) -> м; surface_range(x0, x1, y0, y1) -> (min, max) высоты поверхности в
        прямоугольнике (необязательно, быстрее; WorldMap.surface_range). Без карты поверхность плоская z=0."""
        self.sp = sp or SensorParams()
        self.surface = surface_height or (lambda x, y: 0.0)
        self.surface_range = surface_range if surface_range is not None else (
            None if surface_height is not None else (lambda x0, x1, y0, y1: (0.0, 0.0)))
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.q = np.array([1.0, 0, 0, 0])
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        self.gb = np.zeros(3)
        self.bm = 0.0  # смещение курса магнитометра, рад
        self.sf = 0.0  # ошибка масштаба потока (безразм.)
        self.md = 0.0  # медленная магнитная помеха, рад (процесс Гаусса-Маркова; 0, если mag_dist_std = 0)
        self.P = np.eye(N_ERR) * 1e-4
        self.t = 0.0
        self.w = np.zeros(3)
        self.last_gnss_t = -np.inf
        self.height = np.nan  # высота над поверхностью по высотомеру; nan - ещё не измерена
        self.last_alt_t = -np.inf
        self.stats = {"gnss": 0, "alt": 0, "alt_ambiguous": 0, "alt_gated": 0, "flow": 0,
                      "flow_no_height": 0, "mag": 0}
        sp = self.sp
        dt = 1.0 / sp.imu_rate
        # плотности шума процесса (дискретные, на шаг IMU)
        s_a = sp.acc_noise_density * np.sqrt(sp.imu_rate / 2.0)  # как в модели датчика
        s_g = sp.gyro_noise_density * np.sqrt(sp.imu_rate / 2.0)
        self._qa = (s_a * dt) ** 2  # приращение скорости за шаг
        self._qg = (s_g * dt) ** 2  # приращение угла за шаг
        self._qba = sp.acc_bias_walk ** 2 * dt
        self._qbg = sp.gyro_bias_walk ** 2 * dt

    # ---------------------------------------------------------------- инициализация
    def init_static(self, p0, imu_samples: list[ImuSample], mag_yaw: float | None = None, p_std: float = 0.1,
                    yaw0: float = 0.0, yaw_std: float = np.deg2rad(5.0)) -> None:
        """Начальная выставка на земле, дрон неподвижен: крен/тангаж по акселерометру, смещение гироскопа -
        среднее показаний. Смещение акселерометра не наблюдаемо (остаётся нулевым).
        Курс: по магнитометру (mag_yaw), либо, без магнитометра (mag_yaw=None), - известный курс установки
        yaw0 с точностью yaw_std (дрон ставят на площадку по разметке). Затем курс уточняется по GNSS в разгоне."""
        self.use_mag = mag_yaw is not None
        if mag_yaw is None:
            mag_yaw = yaw0
        f = np.mean([s.accel for s in imu_samples], axis=0)
        g = np.mean([s.gyro for s in imu_samples], axis=0)
        roll = np.arctan2(f[1], f[2])
        pitch = np.arctan2(-f[0], np.hypot(f[1], f[2]))
        from .common import quat_from_euler
        self.q = quat_from_euler(roll, pitch, mag_yaw)
        self.p = np.asarray(p0, float).copy()
        self.v = np.zeros(3)
        self.bg = g.copy()
        self.bm = 0.0
        self.sf = 0.0
        self.md = 0.0
        self.t = imu_samples[-1].t
        sp = self.sp
        n = len(imu_samples)
        # СКО среднего n отсчётов гироскопа (рад/с) + блуждание смещения за время выставки
        s_g = sp.gyro_noise_density * np.sqrt(sp.imu_rate / 2.0)
        var_bg = s_g ** 2 / n + sp.gyro_bias_walk ** 2 * (n / sp.imu_rate) + (1e-4) ** 2
        P = np.zeros((N_ERR, N_ERR))
        P[0:3, 0:3] = np.eye(3) * p_std ** 2
        P[3:6, 3:6] = np.eye(3) * 0.01 ** 2
        # ориентация: крен/тангаж по акселерометру; курс = показание магнитометра = yaw + b_mag + шум,
        # поэтому ошибка курса и ошибка b_mag полностью коррелированы: d_yaw = -d_bmag - шум.
        r = quat_to_rot(self.q)[2, :]  # d_yaw = r . dtheta
        sb2, sm2, sd2 = sp.mag_yaw_bias_std ** 2, sp.mag_yaw_sigma ** 2, sp.mag_dist_std ** 2
        tilt = np.eye(3) - np.outer(r, r)
        # курс = показание = yaw + b_mag + d_mag + шум: ошибка курса коррелирована с обеими составляющими
        if self.use_mag:
            P[6:9, 6:9] = 0.02 ** 2 * tilt + (sb2 + sd2 + sm2) * np.outer(r, r)
            P[6:9, I_BM] = P[I_BM, 6:9] = -sb2 * r
            P[I_BM, I_BM] = sb2
            P[6:9, I_MD] = P[I_MD, 6:9] = -sd2 * r
            P[I_MD, I_MD] = sd2
        else:  # курс установки; состояния магнитометра не участвуют (нулевая дисперсия)
            P[6:9, 6:9] = 0.02 ** 2 * tilt + yaw_std ** 2 * np.outer(r, r)
        P[9:12, 9:12] = np.eye(3) * sp.acc_bias_std ** 2
        P[12:15, 12:15] = np.eye(3) * var_bg
        P[15:18, 15:18] = np.diag(np.asarray(sp.gnss_pos_sigma) ** 2)
        P[I_SF, I_SF] = sp.flow_scale_std ** 2
        self.P = P

    # ---------------------------------------------------------------- предсказание
    def predict(self, imu: ImuSample) -> None:
        dt = imu.t - self.t
        if dt <= 0:
            return
        R = quat_to_rot(self.q)
        f = imu.accel - self.ba
        w = imu.gyro - self.bg
        q_new = quat_normalize(quat_mul(self.q, quat_exp(w * dt)))
        R_mid = quat_to_rot(quat_normalize(quat_mul(self.q, quat_exp(0.5 * w * dt))))  # поворот в середине шага
        a = R_mid @ f + GRAV
        self.p = self.p + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt
        # ковариация (F = I + A*dt)
        F = np.eye(N_ERR)  # b_mag, s_flow - постоянные: F = 1, Q = 0
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R @ skew(f) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 6:9] = np.eye(3) - skew(w) * dt
        F[6:9, 12:15] = -np.eye(3) * dt
        Q = np.zeros((N_ERR, N_ERR))
        Q[3:6, 3:6] = np.eye(3) * self._qa
        Q[6:9, 6:9] = np.eye(3) * self._qg
        Q[9:12, 9:12] = np.eye(3) * self._qba
        Q[12:15, 12:15] = np.eye(3) * self._qbg
        a_gm = np.exp(-dt / self.sp.gnss_corr_time)
        F[15:18, 15:18] = np.eye(3) * a_gm
        Q[15:18, 15:18] = np.diag((1 - a_gm ** 2) * np.asarray(self.sp.gnss_pos_sigma) ** 2)
        if self.sp.mag_dist_std > 0 and getattr(self, "use_mag", True):
            a_md = np.exp(-dt / self.sp.mag_dist_tau)
            F[I_MD, I_MD] = a_md
            Q[I_MD, I_MD] = (1 - a_md ** 2) * self.sp.mag_dist_std ** 2
            self.md *= a_md
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        self.q = q_new
        self.w = w
        self.t = imu.t

    # ---------------------------------------------------------------- коррекция
    def _update(self, innov: np.ndarray, H: np.ndarray, Rm: np.ndarray) -> None:
        S = H @ self.P @ H.T + Rm
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ innov
        I_KH = np.eye(N_ERR) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ Rm @ K.T  # форма Джозефа
        self.P = 0.5 * (self.P + self.P.T)
        self.p += dx[0:3]
        self.v += dx[3:6]
        self.q = quat_normalize(quat_mul(self.q, quat_exp(dx[6:9])))
        self.ba += dx[9:12]
        self.bg += dx[12:15]
        self.gb += dx[15:18]
        self.bm += dx[I_BM]
        self.sf += dx[I_SF]
        self.md += dx[I_MD]
        # сброс ошибки ориентации: P <- G P G^T, G = I - [dtheta/2]x  (малая поправка, учтена)
        G_ = np.eye(N_ERR)
        G_[6:9, 6:9] = np.eye(3) - skew(0.5 * dx[6:9])
        self.P = G_ @ self.P @ G_.T

    def update_gnss(self, m: GnssSample) -> None:
        H = np.zeros((3, N_ERR))
        H[:, 0:3] = np.eye(3)
        H[:, 15:18] = np.eye(3)
        Rm = np.eye(3) * 0.3 ** 2  # белая составляющая (допущение)
        self._update(m.pos - self.p - self.gb, H, Rm)
        H = np.zeros((3, N_ERR))
        H[:, 3:6] = np.eye(3)
        self._update(m.vel - self.v, H, np.eye(3) * self.sp.gnss_vel_sigma ** 2)
        self.last_gnss_t = m.t
        self.stats["gnss"] += 1

    def _surface_spread(self, k: float = 3.0) -> float:
        """Разброс высоты поверхности (max - min) в прямоугольнике ±k сигма горизонтальной ошибки."""
        sx = k * np.sqrt(max(self.P[0, 0], 0.0))
        sy = k * np.sqrt(max(self.P[1, 1], 0.0))
        x, y = self.p[0], self.p[1]
        if self.surface_range is not None:
            lo, hi = self.surface_range(x - sx, x + sx, y - sy, y + sy)
            return hi - lo
        xs = x + np.linspace(-sx, sx, 7)
        ys = y + np.linspace(-sy, sy, 7)
        h = [self.surface(a, b) for a in xs for b in ys]
        return max(h) - min(h)

    def update_altimeter(self, m: AltSample) -> None:
        """Высотомер измеряет высоту над поверхностью ПОД ДРОНОМ. Высота поверхности берётся из карты в
        ОЦЕНЁННОЙ точке. Если в пределах горизонтальной неопределённости под дроном может быть и крыша,
        и земля, измерение неоднозначно и отбрасывается (иначе фильтр примет высоту здания за ошибку
        своей высоты; аудит 2026-12-09: ошибка до 45 м). Остальное проходит chi^2-гейт."""
        if not m.valid:
            return
        R = quat_to_rot(self.q)
        h_meas = m.range * R[2, 2]  # наклонная дальность -> вертикальная
        sigma = self.sp.alt_sigma0 + self.sp.alt_sigma_rel * m.range
        # неопределённость пересчёта наклона: d(h)/d(tilt) = range*sin(tilt), tilt-sigma берём из P
        sig_tilt = np.sqrt(max(self.P[6, 6] + self.P[7, 7], 0.0))
        sigma = np.hypot(sigma, m.range * np.hypot(R[2, 0], R[2, 1]) * sig_tilt)
        self.height = h_meas  # высота над поверхностью нужна потоку независимо от привязки к карте
        self.last_alt_t = m.t
        if self._surface_spread() > max(3.0 * sigma, 0.5):
            self.stats["alt_ambiguous"] += 1
            return
        z_pred = self.p[2] - self.surface(self.p[0], self.p[1])
        H = np.zeros((1, N_ERR))
        H[0, 2] = 1.0
        innov = h_meas - z_pred
        S = self.P[2, 2] + sigma ** 2
        if innov * innov / S > CHI2_1_999:
            self.stats["alt_gated"] += 1
            return
        self._update(np.array([innov]), H, np.array([[sigma ** 2]]))
        self.stats["alt"] += 1

    FLOW_MAX_HEIGHT_AGE = 0.5  # с

    def update_flow(self, m: FlowSample) -> None:
        """Шум потока по скорости = шум угловой скорости потока * высота. Высоту даёт только высотомер;
        без свежего измерения высоты поток не используется (аудит 2026-12-09: при height=0 фильтр брал
        h=1 м, считал первое измерение в 60 раз точнее реального и становился переуверенным по курсу)."""
        if not m.valid:
            return
        if not np.isfinite(self.height) or m.t - self.last_alt_t > self.FLOW_MAX_HEIGHT_AGE:
            self.stats["flow_no_height"] += 1
            return
        R = quat_to_rot(self.q)
        vb = R.T @ self.v
        k = 1.0 + self.sf
        H = np.zeros((2, N_ERR))
        H[:, 3:6] = k * (R.T)[0:2]
        H[:, 6:9] = k * skew(vb)[0:2]
        H[:, I_SF] = vb[:2]  # ошибка масштаба - состояние, а не шум
        h = max(self.height, 1.0)
        sigma = max(self.sp.flow_rate_sigma * h, 0.02)
        self._update(m.vel_body_xy - k * vb[:2], H, np.eye(2) * sigma ** 2)
        self.stats["flow"] += 1

    def update_mag(self, m: MagSample) -> None:
        R = quat_to_rot(self.q)
        yaw = yaw_of(self.q)
        H = np.zeros((1, N_ERR))
        H[0, 6:9] = R[2, :]
        H[0, I_BM] = 1.0  # смещение курса - состояние, а не шум
        H[0, I_MD] = 1.0  # медленная помеха - тоже состояние
        self._update(np.array([wrap_pi(m.yaw - yaw - self.bm - self.md)]), H, np.array([[self.sp.mag_yaw_sigma ** 2]]))
        self.stats["mag"] += 1

    # ---------------------------------------------------------------- выход
    def estimate(self) -> Estimate:
        sd = np.sqrt(np.maximum(np.diag(self.P), 0.0))
        return Estimate(self.t, self.p.copy(), self.v.copy(), self.q.copy(), self.w.copy(),
                        sd[0:3].copy(), sd[3:6].copy(), float(self.height), float(self.t - self.last_gnss_t))

