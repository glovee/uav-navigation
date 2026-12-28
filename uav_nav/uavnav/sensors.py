"""Шаг 4. Модели датчиков. Все выдают сообщения с меткой времени t (виртуальное время).

Базовые датчики: акселерометр, радиовысотомер, GNSS (до потери связи).
Дополнительные модели датчиков: гироскоп, оптический поток, магнитометр: добавлены, т.к. без гироскопа
нет ориентации, без потока и магнитометра неограниченно растут дрейф скорости и ошибка курса.
Числовые параметры - типовые значения недорогих MEMS/радиодатчиков, НЕ измерения конкретных изделий.

Модель погрешностей: смещение (постоянное на полёт, случайное) + случайное блуждание смещения +
масштабный коэффициент + белый шум; для GNSS - коррелированная (Гаусса-Маркова) ошибка.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import G, quat_to_rot, wrap_pi, yaw_of


@dataclass(frozen=True)
class SensorParams:
    # IMU (200 Гц)
    acc_noise_density: float = 0.002  # м/с^2/sqrt(Гц)  (~200 мкg/sqrt(Гц))
    acc_bias_std: float = 0.05  # м/с^2, постоянное смещение на полёт
    acc_bias_walk: float = 5e-4  # м/с^2/sqrt(с)
    acc_scale_std: float = 0.002
    acc_range: float = 16 * G
    gyro_noise_density: float = 2e-4  # рад/с/sqrt(Гц)
    gyro_bias_std: float = 0.005  # рад/с (~0.3 град/с)
    gyro_bias_walk: float = 1e-5  # рад/с/sqrt(с)
    gyro_scale_std: float = 0.002
    imu_rate: float = 200.0
    # радиовысотомер (20 Гц), луч вдоль оси -z корпуса
    alt_rate: float = 20.0
    alt_sigma0: float = 0.05  # м
    alt_sigma_rel: float = 0.002  # доля дальности
    alt_min: float = 0.2
    alt_max: float = 150.0
    # GNSS (5 Гц)
    gnss_rate: float = 5.0
    gnss_pos_sigma: tuple = (1.5, 1.5, 3.0)  # м (ENU)
    gnss_vel_sigma: float = 0.1  # м/с
    gnss_corr_time: float = 60.0  # с, время корреляции ошибки положения
    # магнитометр -> курс (20 Гц)
    mag_rate: float = 20.0
    mag_yaw_bias_std: float = 0.03  # рад (~1.7 град), помехи/склонение
    mag_yaw_sigma: float = 0.02  # рад
    # магнитные помехи (сталь, ЛЭП, транспорт): медленно меняющееся искажение курса, процесс Гаусса-Маркова
    mag_dist_std: float = 0.0  # рад; 0 - помех нет
    mag_dist_tau: float = 20.0  # с, время корреляции
    # оптический поток вниз (20 Гц); измеряет горизонтальную скорость в корпусе
    flow_rate: float = 20.0
    flow_rate_sigma: float = 0.01  # рад/с, шум угловой скорости потока => погрешность скорости ~ sigma*h
    flow_scale_std: float = 0.02  # постоянная ошибка масштаба
    flow_min_h: float = 0.5
    flow_max_h: float = 100.0


@dataclass
class ImuSample:
    t: float
    accel: np.ndarray  # удельная сила в корпусе (FLU), м/с^2
    gyro: np.ndarray  # угловая скорость в корпусе, рад/с


@dataclass
class AltSample:
    t: float
    range: float  # наклонная дальность вдоль оси -z корпуса, м
    valid: bool


@dataclass
class GnssSample:
    t: float
    pos: np.ndarray  # ENU, м
    vel: np.ndarray  # ENU, м/с


@dataclass
class MagSample:
    t: float
    yaw: float  # рад


@dataclass
class FlowSample:
    t: float
    vel_body_xy: np.ndarray  # горизонтальная скорость относительно земли в осях корпуса (x, y), м/с
    height: float  # дальность до поверхности (используется для R); от высотомера
    valid: bool


class SensorSuite:
    def __init__(self, params: SensorParams | None = None, seed: int = 0, surface_height=None,
                 gnss_loss_time: float | None = None, gnss_denied=None):
        """gnss_loss_time - GNSS пропадает навсегда с этого момента; gnss_denied(pos, t) -> bool - зона без
        сигнала в пространстве (помехи, городской каньон): внутри зоны GNSS нет, при выходе восстанавливается."""
        self.P = params or SensorParams()
        self.rng = np.random.default_rng(seed)
        self.surface_height = surface_height or (lambda x, y: 0.0)
        self.gnss_loss_time = gnss_loss_time
        self.gnss_denied = gnss_denied
        P, r = self.P, self.rng
        self.acc_bias = r.normal(0, P.acc_bias_std, 3)
        self.gyro_bias = r.normal(0, P.gyro_bias_std, 3)
        self.acc_scale = 1 + r.normal(0, P.acc_scale_std, 3)
        self.gyro_scale = 1 + r.normal(0, P.gyro_scale_std, 3)
        self.mag_bias = r.normal(0, P.mag_yaw_bias_std)
        self.mag_dist = r.normal(0, P.mag_dist_std) if P.mag_dist_std > 0 else 0.0
        self._mag_t = None
        self.flow_scale = 1 + r.normal(0, P.flow_scale_std)
        self.gnss_err = r.normal(0, 1, 3) * np.asarray(P.gnss_pos_sigma)

    # ---------------------------------------------------------------- IMU
    def imu(self, t: float, specific_force_b: np.ndarray, omega_b: np.ndarray, dt: float) -> ImuSample:
        P, r = self.P, self.rng
        self.acc_bias += r.normal(0, P.acc_bias_walk * np.sqrt(dt), 3)
        self.gyro_bias += r.normal(0, P.gyro_bias_walk * np.sqrt(dt), 3)
        s_a = P.acc_noise_density * np.sqrt(P.imu_rate / 2.0)
        s_g = P.gyro_noise_density * np.sqrt(P.imu_rate / 2.0)
        a = self.acc_scale * specific_force_b + self.acc_bias + r.normal(0, s_a, 3)
        g = self.gyro_scale * omega_b + self.gyro_bias + r.normal(0, s_g, 3)
        return ImuSample(t, np.clip(a, -P.acc_range, P.acc_range), g)

    # ---------------------------------------------------------------- высотомер
    def altimeter(self, t: float, pos: np.ndarray, q: np.ndarray) -> AltSample:
        P = self.P
        h = pos[2] - self.surface_height(pos[0], pos[1])  # высота над поверхностью под дроном
        cos_tilt = quat_to_rot(q)[2, 2]  # луч вдоль -z корпуса
        if cos_tilt < 0.2 or h <= 0:
            return AltSample(t, np.nan, False)
        rng_true = h / cos_tilt
        if not (P.alt_min <= rng_true <= P.alt_max):
            return AltSample(t, np.nan, False)
        sigma = P.alt_sigma0 + P.alt_sigma_rel * rng_true
        return AltSample(t, rng_true + self.rng.normal(0, sigma), True)

    # ---------------------------------------------------------------- GNSS
    def gnss_available(self, t: float, pos=None) -> bool:
        if self.gnss_loss_time is not None and t >= self.gnss_loss_time:
            return False
        if self.gnss_denied is not None and pos is not None and self.gnss_denied(pos, t):
            return False
        return True

    def gnss(self, t: float, pos: np.ndarray, vel: np.ndarray, dt: float):
        """Возвращает GnssSample или None (связь потеряна). Ошибка эволюционирует и в простое."""
        P, r = self.P, self.rng
        a = np.exp(-dt / P.gnss_corr_time)
        sig = np.asarray(P.gnss_pos_sigma)
        self.gnss_err = a * self.gnss_err + np.sqrt(1 - a * a) * r.normal(0, 1, 3) * sig
        if not self.gnss_available(t, pos):
            return None
        return GnssSample(t, pos + self.gnss_err, vel + r.normal(0, P.gnss_vel_sigma, 3))

    # ---------------------------------------------------------------- магнитометр
    def magnetometer(self, t: float, q: np.ndarray) -> MagSample:
        P = self.P
        if P.mag_dist_std > 0:
            dt = 0.0 if self._mag_t is None else max(t - self._mag_t, 0.0)
            a = np.exp(-dt / P.mag_dist_tau)
            self.mag_dist = a * self.mag_dist + np.sqrt(1 - a * a) * self.rng.normal(0, P.mag_dist_std)
        self._mag_t = t
        return MagSample(t, wrap_pi(yaw_of(q) + self.mag_bias + self.mag_dist + self.rng.normal(0, P.mag_yaw_sigma)))

    # ---------------------------------------------------------------- оптический поток
    def optical_flow(self, t: float, pos: np.ndarray, vel: np.ndarray, q: np.ndarray) -> FlowSample:
        P = self.P
        h = pos[2] - self.surface_height(pos[0], pos[1])
        if not (P.flow_min_h <= h <= P.flow_max_h) or quat_to_rot(q)[2, 2] < 0.5:
            return FlowSample(t, np.full(2, np.nan), h, False)
        vb = quat_to_rot(q).T @ vel
        sigma = P.flow_rate_sigma * h  # шум потока (рад/с) -> скорость через высоту
        v = self.flow_scale * vb[:2] + self.rng.normal(0, max(sigma, 0.02), 2)
        return FlowSample(t, v, h, True)


