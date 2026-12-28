import numpy as np

from uavnav.common import G, quat_from_euler, quat_to_rot
from uavnav.sensors import SensorParams, SensorSuite

DT = 0.005
Q0 = np.array([1.0, 0, 0, 0])


def test_imu_noise_statistics_match_density():
    P = SensorParams(acc_bias_walk=0, gyro_bias_walk=0)
    s = SensorSuite(P, seed=1)
    acc = np.array([s.imu(i * DT, np.array([0, 0, G]), np.zeros(3), DT).accel for i in range(40000)])
    gyr = np.array([s.imu(i * DT, np.array([0, 0, G]), np.zeros(3), DT).gyro for i in range(40000)])
    exp_a = P.acc_noise_density * np.sqrt(P.imu_rate / 2)
    exp_g = P.gyro_noise_density * np.sqrt(P.imu_rate / 2)
    assert np.allclose(acc.std(axis=0), exp_a, rtol=0.05)
    assert np.allclose(gyr.std(axis=0), exp_g, rtol=0.05)
    # среднее = масштаб*вход + смещение
    assert np.allclose(acc.mean(axis=0), s.acc_scale * [0, 0, G] + s.acc_bias, atol=5 * exp_a / np.sqrt(40000))


def test_bias_random_walk_variance_grows_linearly():
    P = SensorParams()
    finals = []
    for seed in range(300):
        s = SensorSuite(P, seed=seed)
        b0 = s.gyro_bias.copy()
        for i in range(400):  # 2 с
            s.imu(i * DT, np.zeros(3), np.zeros(3), DT)
        finals.append((s.gyro_bias - b0)[0])
    assert np.isclose(np.std(finals), P.gyro_bias_walk * np.sqrt(2.0), rtol=0.15)


def test_bias_is_random_per_seed_and_reproducible():
    a, b, c = SensorSuite(seed=1), SensorSuite(seed=1), SensorSuite(seed=2)
    assert np.allclose(a.acc_bias, b.acc_bias) and not np.allclose(a.acc_bias, c.acc_bias)
    sa = a.imu(0, np.array([0, 0, G]), np.zeros(3), DT)
    sb = b.imu(0, np.array([0, 0, G]), np.zeros(3), DT)
    assert np.allclose(sa.accel, sb.accel)


def test_imu_saturates():
    s = SensorSuite(seed=0)
    out = s.imu(0, np.array([1e4, 0, 0]), np.zeros(3), DT)
    assert out.accel[0] <= s.P.acc_range + 1e-9


def test_altimeter_range_tilt_noise_and_limits():
    s = SensorSuite(seed=0)
    pos = np.array([0, 0, 50.0])
    r = np.array([s.altimeter(0, pos, Q0).range for _ in range(4000)])
    assert np.isclose(r.mean(), 50.0, atol=0.01)
    assert np.isclose(r.std(), s.P.alt_sigma0 + s.P.alt_sigma_rel * 50, rtol=0.08)
    q = quat_from_euler(0.3, 0.0, 0.0)
    rt = np.mean([s.altimeter(0, pos, q).range for _ in range(2000)])
    assert np.isclose(rt, 50.0 / quat_to_rot(q)[2, 2], atol=0.02)  # наклонная дальность
    assert not s.altimeter(0, np.array([0, 0, 200.0]), Q0).valid  # выше предела
    assert not s.altimeter(0, np.array([0, 0, 0.05]), Q0).valid  # ниже предела


def test_altimeter_measures_height_above_surface_below():
    s = SensorSuite(surface_height=lambda x, y: 30.0 if x > 10 else 0.0)
    a = np.mean([s.altimeter(0, np.array([0, 0, 50.0]), Q0).range for _ in range(500)])
    b = np.mean([s.altimeter(0, np.array([20, 0, 50.0]), Q0).range for _ in range(500)])
    assert np.isclose(a, 50, atol=0.05) and np.isclose(b, 20, atol=0.05)


def test_gnss_error_statistics_and_dropout():
    s = SensorSuite(seed=5, gnss_loss_time=1000.0)
    errs = []
    for i in range(20000):  # 5 Гц * 4000 c -> до потери связи только первые 1000 c
        t = i * 0.2
        m = s.gnss(t, np.zeros(3), np.zeros(3), 0.2)
        if m is not None:
            errs.append(m.pos.copy())
    errs = np.array(errs)
    assert np.allclose(errs.std(axis=0), s.P.gnss_pos_sigma, rtol=0.25)
    assert len(errs) == 5000  # после t=1000 с сообщений нет
    assert s.gnss(1000.0, np.zeros(3), np.zeros(3), 0.2) is None


def test_gnss_error_is_time_correlated():
    s = SensorSuite(seed=2)
    e = np.array([s.gnss(i * 0.2, np.zeros(3), np.zeros(3), 0.2).pos[0] for i in range(2000)])
    assert np.corrcoef(e[:-1], e[1:])[0, 1] > 0.99  # за 0.2 с при T=60 с ошибка почти не меняется


def test_magnetometer_yaw_and_bias():
    biases = [SensorSuite(seed=i).mag_bias for i in range(400)]
    assert np.isclose(np.std(biases), SensorParams().mag_yaw_bias_std, rtol=0.15)
    s = SensorSuite(seed=0)
    m = np.mean([s.magnetometer(0, quat_from_euler(0, 0, 1.0)).yaw for _ in range(2000)])
    assert np.isclose(m, 1.0 + s.mag_bias, atol=0.003)
    # переход через ±pi
    y = s.magnetometer(0, quat_from_euler(0, 0, 3.14)).yaw
    assert -np.pi <= y <= np.pi


def test_optical_flow_body_frame_and_validity():
    s = SensorSuite(seed=0)
    s.flow_scale = 1.0
    q = quat_from_euler(0, 0, np.pi / 2)  # нос на север
    v = np.mean([s.optical_flow(0, np.array([0, 0, 10.0]), np.array([5.0, 0, 0]), q).vel_body_xy
                 for _ in range(500)], axis=0)
    assert np.allclose(v, [0, -5.0], atol=0.05)  # восток = правый борт = -y корпуса
    assert not s.optical_flow(0, np.array([0, 0, 500.0]), np.zeros(3), Q0).valid
    assert not s.optical_flow(0, np.array([0, 0, 0.1]), np.zeros(3), Q0).valid


def test_optical_flow_error_grows_with_height():
    s = SensorSuite(seed=0)
    low = np.std([s.optical_flow(0, np.array([0, 0, 5.0]), np.zeros(3), Q0).vel_body_xy[0] for _ in range(2000)])
    high = np.std([s.optical_flow(0, np.array([0, 0, 80.0]), np.zeros(3), Q0).vel_body_xy[0] for _ in range(2000)])
    assert high > 5 * low
