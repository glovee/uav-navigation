"""Шаг 5. Тесты локализации на кинематической (аналитической) траектории - независимо от динамики."""
import numpy as np

from uavnav.common import GRAV, quat_from_euler, quat_mul, quat_conj, quat_to_rot, wrap_pi, yaw_of
from uavnav.estimator import ESKF
from uavnav.sensors import SensorParams, SensorSuite

DT = 0.005


def traj(t):
    """Гладкая аналитическая траектория, ~8-10 м/с, с наклонами и рысканием."""
    p = np.array([200 + 80 * np.sin(0.12 * t) + 6 * t, 150 + 60 * np.sin(0.09 * t + 1.0), 60 + 10 * np.sin(0.1 * t)])
    return p


def pose(t):
    return quat_from_euler(0.15 * np.sin(0.5 * t), 0.12 * np.cos(0.4 * t), 0.6 * np.sin(0.07 * t))


def truth_at(t, h=1e-3):
    p = traj(t)
    v = (traj(t + h) - traj(t - h)) / (2 * h)
    a = (traj(t + h) - 2 * p + traj(t - h)) / h ** 2
    q = pose(t)
    R = quat_to_rot(q)
    dq = quat_mul(quat_conj(pose(t - h)), pose(t + h))  # приращение в корпусе
    w = 2 * dq[1:] / (2 * h) * np.sign(dq[0])
    f_b = R.T @ (a - GRAV)
    return p, v, q, w, f_b


def run(T=60.0, gnss_loss=None, seed=0, params=None, use_flow=True, use_mag=True, noiseless=False):
    sp = params or SensorParams()
    fp = sp  # параметры, которые фильтр считает истинными
    if noiseless:
        sp = SensorParams(acc_noise_density=0, acc_bias_std=0, acc_bias_walk=0, acc_scale_std=0,
                          gyro_noise_density=0, gyro_bias_std=0, gyro_bias_walk=0, gyro_scale_std=0,
                          gnss_pos_sigma=(1e-9,) * 3, gnss_vel_sigma=0, mag_yaw_bias_std=0, mag_yaw_sigma=0,
                          alt_sigma0=0, alt_sigma_rel=0, flow_rate_sigma=0, flow_scale_std=0)
    ss = SensorSuite(sp, seed=seed, gnss_loss_time=gnss_loss)
    kf = ESKF(fp)
    # статичная выставка на земле (отдельно от траектории): используем IMU покоящегося дрона
    q0 = pose(0.0)
    rest = [ss.imu(-1 + i * DT, quat_to_rot(q0).T @ (-GRAV), np.zeros(3), DT) for i in range(400)]
    kf.init_static(traj(0.0), rest, ss.magnetometer(0, q0).yaw)
    kf.t = 0.0
    kf.v = truth_at(0.0)[1].copy()  # траектория стартует в движении (в миссии - со старта с земли v=0)
    log = []
    n = int(T / DT)
    for i in range(1, n + 1):
        t = i * DT
        p, v, q, w, f_b = truth_at(t)
        kf.predict(ss.imu(t, f_b, w, DT))
        if i % 10 == 0:
            if use_mag:
                kf.update_mag(ss.magnetometer(t, q))
            if use_flow:
                kf.update_flow(ss.optical_flow(t, p, v, q))
            kf.update_altimeter(ss.altimeter(t, p, q))
        if i % 40 == 0:
            g = ss.gnss(t, p, v, 0.2)
            if g is not None:
                kf.update_gnss(g)
        if i % 20 == 0:
            e = kf.estimate()
            log.append((t, e.p - p, e.v - v, e.pos_std.copy(), np.arccos(np.clip(
                (quat_to_rot(e.q).T @ quat_to_rot(q))[2, 2], -1, 1))))
    return log, kf


def test_truth_generator_is_self_consistent():
    p, v, q, w, f = truth_at(10.0)
    # f_b = R^T (a - g): проверим, что интеграл удельной силы даёт скорость
    t = np.arange(0, 2, 0.005) + 10.0
    acc = np.array([quat_to_rot(truth_at(x)[2]) @ truth_at(x)[4] + GRAV for x in t])
    dv = acc.sum(axis=0) * 0.005
    assert np.allclose(dv, truth_at(12.0)[1] - truth_at(10.0)[1], atol=2e-2)


def test_noise_free_prediction_is_accurate():
    log, _ = run(T=20.0, noiseless=True)
    errs = np.array([np.linalg.norm(l[1]) for l in log])
    assert errs.max() < 0.3  # только предсказание+ идеальные измерения: ошибка схемы интегрирования мала


def test_with_gnss_error_is_of_gnss_order():
    log, _ = run(T=90.0, seed=1)
    e = np.array([l[1] for l in log])[len(log) // 4:]
    rms = np.sqrt((e ** 2).mean(axis=0))
    sp = SensorParams()
    assert np.all(rms < 2.0 * np.array(sp.gnss_pos_sigma))
    att = np.array([l[4] for l in log])
    assert att.max() < 0.05  # наклон корпуса ошибается < ~3 град


def test_gnss_loss_drift_is_bounded_by_flow_dead_reckoning_and_better_than_without_flow():
    log_f, _ = run(T=120.0, gnss_loss=30.0, seed=2)
    log_n, _ = run(T=120.0, gnss_loss=30.0, seed=2, use_flow=False)
    ef = np.linalg.norm(log_f[-1][1][:2])
    en = np.linalg.norm(log_n[-1][1][:2])
    print("drift with flow", ef, "without", en)
    assert ef < en
    # вертикаль ограничена высотомером независимо от потери GNSS
    assert abs(log_f[-1][1][2]) < 2.0


def test_covariance_grows_without_gnss_and_shrinks_with_it():
    log, kf = run(T=100.0, gnss_loss=40.0, seed=3)
    std = np.array([l[3][:2].mean() for l in log])
    t = np.array([l[0] for l in log])
    assert std[(t > 80) & (t < 100)].mean() > std[(t > 20) & (t < 40)].mean()  # растёт после потери
    assert kf.estimate().gnss_age > 50.0


def test_nees_consistency_with_gnss():
    """Усреднённая нормированная ошибка положения (3 степени свободы) около 3 (для консистентного фильтра)."""
    nees = []
    for seed in range(6):
        log, _ = run(T=60.0, seed=seed)
        for l in log[len(log) // 3:]:
            nees.append(np.sum((l[1] / l[3]) ** 2))
    m = float(np.mean(nees))
    print("mean NEES", m)
    assert 0.3 < m < 12.0  # нестрогий коридор: GNSS-ошибка коррелирована, фильтр её считает белой


def _run_full(T, gnss_loss, seed, surface=None, offset=None):
    """Полный набор датчиков; offset=(t, dxy) - искусственный сдвиг оценки (имитация накопленной ошибки)."""
    sp = SensorParams()
    ss = SensorSuite(sp, seed=seed, gnss_loss_time=gnss_loss, surface_height=surface)
    kf = ESKF(sp, surface_height=surface)
    q0 = pose(0.0)
    rest = [ss.imu(-1 + i * DT, quat_to_rot(q0).T @ (-GRAV), np.zeros(3), DT) for i in range(400)]
    kf.init_static(traj(0.0), rest, ss.magnetometer(0, q0).yaw)
    kf.t = 0.0
    kf.v = truth_at(0.0)[1].copy()
    log = []
    for i in range(1, int(T / DT) + 1):
        t = i * DT
        p, v, q, w, f_b = truth_at(t)
        kf.predict(ss.imu(t, f_b, w, DT))
        if i % 10 == 0:
            kf.update_mag(ss.magnetometer(t, q))
            kf.update_flow(ss.optical_flow(t, p, v, q))
            kf.update_altimeter(ss.altimeter(t, p, q))
        if i % 40 == 0:
            g = ss.gnss(t, p, v, 0.2)
            if g is not None:
                kf.update_gnss(g)
        if offset is not None and abs(t - offset[0]) < DT / 2:
            kf.p[:2] += offset[1]
        if i % 100 == 0:
            yaw_err = wrap_pi(yaw_of(kf.q) - yaw_of(q))
            log.append((t, kf.p - p, np.sqrt(np.diag(kf.P)[0:3]), yaw_err, np.sqrt(kf.P[8, 8])))
    return log, kf


def test_consistency_after_gnss_loss_constant_errors_are_states():
    """Регрессия аудита 2026-12-09. Смещение магнитометра и масштаб потока - постоянные ошибки; если фильтр
    считает их белым шумом, после потери GNSS он заявлял СКО 3.3 м при ошибке до 113 м (NEES ~430).
    Проверяем NEES положения (2 ст. свободы, идеал 2) и курса (идеал 1) через 120-200 с после потери."""
    nees_p, nees_y = [], []
    for seed in range(4):
        log, _ = _run_full(200.0, 30.0, seed)
        for t, dp, sd, ye, ys in log:
            if t > 150:
                nees_p.append(np.sum((dp[:2] / sd[:2]) ** 2))
                nees_y.append((ye / ys) ** 2)
    mp, my = float(np.mean(nees_p)), float(np.mean(nees_y))
    print("NEES horiz", mp, "NEES yaw", my)
    assert 0.3 < mp < 6.0  # коридор для 4 прогонов (статистический разброс, не порог приёмки)
    assert 0.1 < my < 4.0


def test_altimeter_rejects_ambiguous_surface_under_position_error():
    """Регрессия: при сдвиге оценки на 15 м у края крыши высотой 40 м фильтр принимал высоту здания за
    ошибку своей высоты (ошибка z до 45 м). Теперь неоднозначное измерение отбрасывается."""
    surf = lambda x, y: 40.0 if 300 <= x <= 340 else 0.0  # noqa: E731
    log, kf = _run_full(80.0, 10.0, 1, surface=surf, offset=(15.0, np.array([15.0, 0.0])))
    zerr = np.array([l[1][2] for l in log])
    assert np.abs(zerr).max() < 1.0
    assert kf.stats["alt_ambiguous"] > 0


def test_flow_requires_fresh_height():
    """Регрессия: без измерения высоты фильтр подставлял h=1 м и считал поток в 60 раз точнее реального."""
    from uavnav.sensors import FlowSample
    kf = ESKF()
    kf.v = np.array([10.0, 0, 0])
    P0 = kf.P.copy()
    kf.update_flow(FlowSample(0.1, np.array([10.0, 0.0]), 60.0, True))
    assert kf.stats["flow_no_height"] == 1 and kf.stats["flow"] == 0
    assert np.allclose(kf.P, P0)


def test_static_init_attitude_and_gyro_bias():
    sp = SensorParams()
    ss = SensorSuite(sp, seed=7)
    q = quat_from_euler(0.05, -0.03, 0.8)
    samples = [ss.imu(i * DT, quat_to_rot(q).T @ (-GRAV), np.zeros(3), DT) for i in range(400)]
    kf = ESKF(sp)
    kf.init_static(np.zeros(3), samples, 0.8)
    err = np.arccos(np.clip((quat_to_rot(kf.q).T @ quat_to_rot(q))[2, 2], -1, 1))
    assert err < 0.02
    assert np.allclose(kf.bg, ss.gyro_bias, atol=3e-3)


