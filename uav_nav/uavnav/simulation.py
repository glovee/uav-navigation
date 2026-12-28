"""Шаг 11 (основа). Сквозная симуляция миссии A -> B на едином виртуальном времени.

Контур (ASSUMPTIONS п.2): динамика + ветер 200 Гц, IMU 200 Гц -> ESKF; поток и высотомер 20 Гц;
GNSS 5 Гц до потери связи; Mission Manager + регулятор 100 Гц; локальный планировщик 5 Гц (внутри менеджера).

Разделение истины и оценки (ТЗ 3.12): регулятор, менеджер и планировщик получают ТОЛЬКО Estimate.
Истина (Quadrotor.s, WindField) используется только для датчиков, проверки столкновений и журнала.

Исход определяется по ИСТИНЕ:
  crash   - корпус ближе body_radius к зданию, удар о землю со скоростью > crash_speed, переворот;
  success - менеджер перешёл в LANDED и истинная точка посадки ближе landing_tol к B;
  landed_off_target - сел, но не в B (аварийная посадка или ошибка навигации);
  timeout - превышено t_max.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace

import numpy as np

from .common import DT, G, quat_from_euler, quat_to_rot
from .controller import Controller
from .dynamics import QuadParams, Quadrotor, State
from .estimator import ESKF
from .global_planner import GlobalPlanner
from .local_planner import LocalPlanner, LocalPlannerParams
from .mission import MissionManager, MissionParams, Mode
from .sensors import SensorParams, SensorSuite
from .wind import WindField, WindParams
from .world_map import WorldMap


@dataclass
class SimConfig:
    """Параметры запуска (задаёт пользователь в приложении). Значения по умолчанию - допущения."""
    map_size: float = 500.0  # м, сторона квадрата застройки [0, map_size]^2 (+50 м поля по краям)
    world_seed: int = 0
    n_buildings: int = 45
    start_x: float = 0.0  # точка A, м (ENU); по умолчанию (0, 0)
    start_y: float = 0.0
    keepouts: tuple = ()  # доп. точки без застройки ((x, y), ...): площадки других дронов флота в той же карте
    goal_x: float = 450.0  # точка B, м (ENU)
    goal_y: float = 450.0
    cruise_alt: float = 40.0  # м, высота подхода к B и набора над A
    wind_seed: int = 1
    wind_speed: float = 4.5  # м/с, средний горизонтальный ветер на 10 м
    wind_dir_deg: float = 26.6  # направление вектора скорости ветра (куда дует), град от востока к северу
    gust_std: float = 2.0  # м/с
    # смена погоды в полёте: средний ветер плавно (за weather_ramp с) меняется на новый
    weather_change_time: float = 50.0  # с от включения; < 0 - погода не меняется
    new_wind_speed: float = 7.0  # м/с на 10 м
    new_wind_dir_deg: float = 120.0  # град, куда дует
    weather_ramp: float = 3.0  # с (3 с - шквал)
    sensor_seed: int = 0
    # дрон: корпус 4 кг, моторы фиксированы (тяга 4 x 29.4 Н, как у базовых 6 кг с T/W = 2)
    payload_kg: float = 3.0  # масса груза, кг
    drag_factor: float = 3.0  # парусность (Cd*A) относительно голого дрона: коробка с грузом 2-4
    flow_enabled: bool = True  # False - оптический поток не работает (ночь, вода, туман): только IMU + высотомер (курс - по установке на площадке)
    imu_noise_factor: float = 10.0  # множитель шума и блуждания смещений IMU: 1 - хороший MEMS, 10-50 - бюджетный с вибрацией
    # магнитометра нет: курс задаётся при установке на площадку
    launch_heading_std_deg: float = 5.0  # точность установки дрона носом в известную сторону, град
    # зона без GNSS (помехи / городской каньон): вертикальный цилиндр в случайном месте карты
    gnss_zone: bool = True  # False - GNSS доступен весь полёт (эталон)
    zone_radius: float = 220.0  # м
    zone_seed: int = 0
    zone_on_route: bool = True  # True - центр зоны случайно у линии A-B (зона гарантированно пересекает маршрут)
    gnss_loss_time: float = -1.0  # с; >= 0 - дополнительно GNSS пропадает навсегда с этого момента (для CLI)
    t_max: float = 400.0  # с
    # манёвры восстановления в HOLD перед аварийной посадкой: замедление, снижение, набор высоты (MissionParams)
    recovery: bool = False
    log_rate: float = 10.0  # Гц, частота записи журнала для анимации

    @property
    def bounds_min(self) -> tuple:
        return (-50.0, -50.0, 0.0)

    @property
    def bounds_max(self) -> tuple:
        return (self.map_size + 50.0, self.map_size + 50.0, max(120.0, self.cruise_alt + 40.0))


BODY_KG = 4.0
MOTOR_THRUST_TOTAL = 2.0 * 6.0 * G  # Н: базовый дрон 6 кг с тяговооружённостью 2 [ДОПУЩЕНИЕ, ASSUMPTIONS п.5]


def make_quad_params(cfg: SimConfig) -> QuadParams:
    """Груз меняет массу и инерцию, но не моторы: тяговооружённость падает с ростом груза.
    Парусность масштабирует квадратичное сопротивление (коробка груза)."""
    base = QuadParams()
    m = BODY_KG + cfg.payload_kg
    k = cfg.drag_factor
    return replace(base, mass=m, inertia=tuple(np.asarray(base.inertia) * m / base.mass),
                   thrust_to_weight=MOTOR_THRUST_TOTAL / (m * G),
                   cda=tuple(np.asarray(base.cda) * k))


def make_wind_fn(cfg: SimConfig, wf: WindField):
    """Ветер с возможной сменой погоды. После смены средний ветер = новый вектор (с тем же профилем по высоте),
    пространственная неоднородность и порывы сохраняются. Вклад смены одинаков по горизонтали (допущение)."""
    if cfg.weather_change_time < 0:
        return wf.wind
    d0, d1 = np.deg2rad(cfg.wind_dir_deg), np.deg2rad(cfg.new_wind_dir_deg)
    old = cfg.wind_speed * np.array([np.cos(d0), np.sin(d0), 0.0])
    new = cfg.new_wind_speed * np.array([np.cos(d1), np.sin(d1), 0.0])
    delta = new - old
    P = wf.params
    tc, ramp = cfg.weather_change_time, max(cfg.weather_ramp, 1e-3)

    def wind(pos, t):
        w = wf.wind(pos, t)
        u = np.clip((t - tc) / ramp, 0.0, 1.0)
        if u <= 0.0:
            return w
        s = u * u * (3 - 2 * u)  # плавный переход без скачка ускорения
        z = np.maximum(np.asarray(pos, float)[..., 2], P.min_height)
        shear = (z / P.ref_height) ** P.shear_exponent  # тот же степенной профиль, что в WindField
        return w + s * np.multiply.outer(shear, delta) if np.ndim(z) else w + s * shear * delta

    return wind


def make_gnss_zone(cfg: SimConfig):
    """Центр и радиус зоны без GNSS (воспроизводимо по zone_seed) или None."""
    if not cfg.gnss_zone:
        return None
    rng = np.random.default_rng(cfg.zone_seed)
    r = cfg.zone_radius
    if cfg.zone_on_route:
        a0 = np.array([cfg.start_x, cfg.start_y])
        ab = np.array([cfg.goal_x, cfg.goal_y]) - a0
        L = np.linalg.norm(ab)
        u = ab / L if L > 0 else np.array([1.0, 0.0])
        off = rng.uniform(-0.5, 0.5) * r
        # центр вдоль A-B так, чтобы зона не накрывала A и B (взлёт и посадка с GNSS), если это возможно
        margin = 20.0
        reach = np.sqrt(max(r * r - off * off, 0.0)) + margin  # полухорда зоны на линии A-B + запас
        lo_s, hi_s = reach, L - reach
        s = rng.uniform(lo_s, hi_s) if hi_s > lo_s else 0.5 * L  # зона больше маршрута: ставим посередине
        c = a0 + u * s + np.array([-u[1], u[0]]) * off
    else:
        c = rng.uniform(0.0, cfg.map_size, 2)
    return float(c[0]), float(c[1]), float(r)


@dataclass(frozen=True)
class OutcomeParams:
    crash_speed: float = 2.0  # м/с, удар о землю быстрее - авария [ДОПУЩЕНИЕ]
    max_tilt_deg: float = 80.0  # переворот
    landing_tol: float = 5.0  # м до B для успешной посадки [ДОПУЩЕНИЕ]


def run(cfg: SimConfig | None = None, progress=None) -> dict:
    """Прогон миссии. progress(доля 0..1) вызывается ~раз в секунду симуляции. Возвращает JSON-совместимый dict."""
    cfg = cfg or SimConfig()
    oc = OutcomeParams()
    wall0 = time.time()
    A = np.array([cfg.start_x, cfg.start_y, 0.0])
    B = np.array([cfg.goal_x, cfg.goal_y, 0.0])

    if cfg.keepouts:
        # общий город для флота: застройка зависит только от seed и площадок keepouts и одинакова для всех бортов
        # (здания у A и B не убираются: иначе на общей карте дрон «пролетал» бы сквозь дома, которых в его расчёте нет)
        world = WorldMap.generate(seed=cfg.world_seed, n_buildings=cfg.n_buildings, bounds_min=cfg.bounds_min,
                                  bounds_max=cfg.bounds_max, keepout=tuple(tuple(k) for k in cfg.keepouts))

        def near(b, p):
            return np.hypot(max(b.x0 - p[0], 0, p[0] - b.x1), max(b.y0 - p[1], 0, p[1] - b.y1)) < 30.0
        world = WorldMap([b for b in world.boxes if not (near(b, A) or near(b, B))], cfg.bounds_min, cfg.bounds_max)
    else:
        world = WorldMap.generate(seed=cfg.world_seed, n_buildings=cfg.n_buildings, bounds_min=cfg.bounds_min,
                                  bounds_max=cfg.bounds_max, keepout=((A[0], A[1]), (B[0], B[1])))
    d = np.deg2rad(cfg.wind_dir_deg)
    wp = WindParams(mean_wind=(cfg.wind_speed * np.cos(d), cfg.wind_speed * np.sin(d), 0.0), gust_std=cfg.gust_std)
    wf = WindField(cfg.bounds_min, cfg.bounds_max, cell_size=5.0, seed=cfg.wind_seed, params=wp)

    qp = make_quad_params(cfg)
    wind_fn = make_wind_fn(cfg, wf)
    # истинный курс установки = номинал 0 + случайная ошибка установки (воспроизводимо по sensor_seed)
    yaw_err = np.random.default_rng(cfg.sensor_seed + 7919).normal(0.0, np.deg2rad(cfg.launch_heading_std_deg))
    quad = Quadrotor(qp, wind_fn=wind_fn,
                     state=State(A.copy(), np.zeros(3), quat_from_euler(0.0, 0.0, yaw_err), np.zeros(3), np.zeros(4), 0.0))
    k = cfg.imu_noise_factor
    base = SensorParams()
    # фильтр получает те же параметры: он знает класс своего датчика (паспорт), но не конкретные смещения
    sp = replace(base, acc_noise_density=base.acc_noise_density * k, gyro_noise_density=base.gyro_noise_density * k,
                 acc_bias_walk=base.acc_bias_walk * k, gyro_bias_walk=base.gyro_bias_walk * k)
    loss = cfg.gnss_loss_time if cfg.gnss_loss_time >= 0 else None
    zone = make_gnss_zone(cfg)
    denied = None
    if zone is not None:
        zx, zy, zr = zone
        denied = lambda pos, t: (pos[0] - zx) ** 2 + (pos[1] - zy) ** 2 <= zr * zr  # noqa: E731
    sensors = SensorSuite(sp, seed=cfg.sensor_seed, surface_height=world.surface_height, gnss_loss_time=loss,
                          gnss_denied=denied)
    kf = ESKF(sp, surface_height=world.surface_height, surface_range=world.surface_range)
    # запас на ошибку слежения растёт с порывами: при σ порыва 2 м/с отклонение от опорной достигало 2.5-3 м,
    # а фиксированный δ = 1 м приводил к касанию зданий (прогоны 2026-12-09). δ = 1 м + 1 м на каждый м/с σ порыва.
    lpp = LocalPlannerParams(gust_margin=2.0 * cfg.gust_std, tracking_margin=1.0 + 1.0 * cfg.gust_std)
    gp = GlobalPlanner(world, z_max=cfg.bounds_max[2] - 5.0)
    planner = LocalPlanner(world, [B[0], B[1], cfg.cruise_alt], lpp, qp, global_planner=gp)
    mp = MissionParams(takeoff_alt=cfg.cruise_alt, approach_alt=cfg.cruise_alt, t_max=cfg.t_max,
                       recovery=cfg.recovery, alt_max=cfg.bounds_max[2] - 10.0)
    mission = MissionManager(planner, A, B, mp)
    ctrl = Controller(qp)

    # --- выставка на земле (2 с): моторы выключены, IMU в покое
    rest = []
    T_off = np.zeros(4)
    while quad.s.t < mp.preflight_time - 1e-9:
        quad.step(T_off, DT)
        rest.append(sensors.imu(quad.s.t, quad.specific_force, quad.s.w, DT))
    # курс: дрон поставлен носом на восток (yaw = 0) с ошибкой установки; фильтр знает только номинал и её СКО
    kf.init_static(A, rest, None, yaw0=0.0, yaw_std=np.deg2rad(max(cfg.launch_heading_std_deg, 0.1)))

    log = {k: [] for k in ("t", "p", "p_est", "p_ref", "q", "v", "mode", "pos_std", "wind", "gnss")}
    log_every = max(int(round(1.0 / (cfg.log_rate * DT))), 1)
    outcome, reason = None, ""
    min_clear, max_speed, energy = np.inf, 0.0, 0.0
    T_cmd = T_off.copy()
    n = 0
    last_prog = 0.0
    est = kf.estimate()
    gnss_prev = sensors.gnss_available(quad.s.t, quad.s.p)
    max_nav_err, max_ref_dev = 0.0, 0.0
    weather_logged = cfg.weather_change_time < 0
    cmd = None
    n_inc = 0

    def truth_info(s, est):
        """Истина на момент аварийного эпизода (дрон её не знает): для разбора."""
        w = np.asarray(quad.last_wind, float)
        return {"true_pos": np.round(s.p, 1).tolist(),
                "nav_error": round(float(np.linalg.norm(est.p - s.p)), 2),
                "true_speed": round(float(np.linalg.norm(s.v)), 2),
                "height_agl": round(float(s.p[2] - world.surface_height(s.p[0], s.p[1])), 1),
                "clearance": round(float(world.distance_boxes(s.p)), 2),
                "wind": round(float(np.linalg.norm(w[:2])), 1),
                "wind_dir": round(float(np.degrees(np.arctan2(w[1], w[0]))), 0),
                "tilt": round(float(np.degrees(np.arccos(np.clip(quat_to_rot(s.q)[2, 2], -1, 1)))), 1),
                "thrust_used": round(float(np.sum(s.T)) / MOTOR_THRUST_TOTAL, 2),
                "gnss_signal": bool(sensors.gnss_available(s.t, s.p)),
                "dist_to_B": round(float(np.linalg.norm(s.p[:2] - B[:2])), 1)}
    while True:
        s = quad.s
        t = s.t
        # ---------- управление 100 Гц (только оценка)
        if n % 2 == 0:
            est = kf.estimate()
            cmd = mission.step(est, dt=2 * DT)
            if cmd.motors_on:
                T_cmd = ctrl.update(est.p, est.v, est.q, est.w, cmd.p_ref, cmd.v_ref, cmd.yaw_ref,
                                    integrate=cmd.integrate, a_ref=cmd.a_ref)
            else:
                T_cmd = T_off
                ctrl.reset()
            if len(mission.incidents) != n_inc:  # новые эпизоды (менеджер может и убрать кратковременный)
                for inc in mission.incidents:
                    if "true_pos" not in inc:
                        inc.update(truth_info(quad.s, est))
                n_inc = len(mission.incidents)
        # ---------- физика 200 Гц
        quad.step(T_cmd, DT)
        s = quad.s
        t = s.t
        energy += float(np.sum(s.T)) * DT  # интеграл тяги, Н*с (прокси энергозатрат; КПД винтов не моделируется)
        # ---------- датчики -> оценка
        kf.predict(sensors.imu(t, quad.specific_force, s.w, DT))
        if n % 10 == 0:
            if cfg.flow_enabled:
                kf.update_flow(sensors.optical_flow(t, s.p, s.v, s.q))
            kf.update_altimeter(sensors.altimeter(t, s.p, s.q))
        if n % 40 == 0:
            g = sensors.gnss(t, s.p, s.v, 40 * DT)
            if g is not None:
                kf.update_gnss(g)
        if not weather_logged and t >= cfg.weather_change_time:
            weather_logged = True
            mission.events.append((t, f"смена погоды: ветер {cfg.wind_speed:.1f} -> {cfg.new_wind_speed:.1f} м/с, "
                                      f"направление {cfg.wind_dir_deg:.0f} -> {cfg.new_wind_dir_deg:.0f} град "
                                      f"(за {cfg.weather_ramp:.0f} с)"))
        # реальные отклонения (по истине): дрон о них не знает
        max_nav_err = max(max_nav_err, float(np.linalg.norm(est.p - s.p)))
        if cmd is not None and mission.mode in (Mode.CRUISE, Mode.HOLD):
            max_ref_dev = max(max_ref_dev, float(np.linalg.norm(cmd.p_ref - s.p)))
        gnss_now = sensors.gnss_available(t, s.p)
        if gnss_now != gnss_prev:
            mission.events.append((t, "вход в зону без GNSS" if not gnss_now else
                                   f"GNSS восстановлен, ошибка оценки была {np.linalg.norm(est.p[:2] - s.p[:2]):.1f} м"))
            gnss_prev = gnss_now
        # ---------- истина: столкновения и исход
        d_box = float(world.distance_boxes(s.p))
        min_clear = min(min_clear, d_box)  # до зданий; земля - через скорость удара
        speed = float(np.linalg.norm(s.v))
        max_speed = max(max_speed, speed)
        tilt = np.degrees(np.arccos(np.clip(quat_to_rot(s.q)[2, 2], -1, 1)))
        if d_box < lpp.body_radius:
            outcome, reason = "crash", f"столкновение со зданием (расстояние {d_box:.2f} м)"
        elif quad.on_ground and quad._last_impact_speed > oc.crash_speed:
            outcome, reason = "crash", f"удар о землю на скорости {quad._last_impact_speed:.1f} м/с"
        elif tilt > oc.max_tilt_deg:
            outcome, reason = "crash", f"потеря ориентации (наклон {tilt:.0f} град)"
        elif not (np.all(s.p[:2] >= np.asarray(cfg.bounds_min[:2])) and np.all(s.p[:2] <= np.asarray(cfg.bounds_max[:2]))):
            outcome, reason = "crash", "вылет за границы карты"
        elif mission.mode == Mode.LANDED:
            err = float(np.linalg.norm(s.p[:2] - B[:2]))
            if err <= oc.landing_tol:
                outcome, reason = "success", f"посадка в {err:.2f} м от точки B"
            else:
                outcome, reason = "landed_off_target", f"посадка в {err:.1f} м от точки B"
        elif mission.mode == Mode.FAILED_TIMEOUT:
            outcome, reason = "timeout", f"миссия не завершена за {cfg.t_max:.0f} с"
        # ---------- журнал
        if n % log_every == 0 or outcome:
            log["t"].append(round(t, 3))
            log["p"].append(np.round(s.p, 2).tolist())
            log["p_est"].append(np.round(est.p, 2).tolist())
            log["p_ref"].append(np.round(cmd.p_ref if cmd is not None and cmd.motors_on else est.p, 2).tolist())
            log["q"].append(np.round(s.q, 4).tolist())
            log["v"].append(round(speed, 2))
            log["mode"].append(mission.mode.value)
            log["pos_std"].append(round(float(np.linalg.norm(est.pos_std[:2])), 2))
            log["wind"].append(np.round(quad.last_wind, 2).tolist())
            log["gnss"].append(bool(gnss_now))
        if outcome:
            if outcome in ("crash", "timeout", "landed_off_target"):
                inc = {"t": round(t, 2), "type": outcome, "reason": reason, "mode": mission.mode.value,
                       "est_pos": np.round(est.p, 1).tolist(), "pos_std": round(float(np.linalg.norm(est.pos_std[:2])), 2),
                       "impact_speed": round(float(quad._last_impact_speed), 2) if quad.on_ground else None}
                inc.update(truth_info(s, est))
                # последние 5 с: режимы и наибольшее отклонение от плана - что предшествовало исходу
                k0 = max(0, len(log["t"]) - int(5 * cfg.log_rate))
                inc["modes_last_5s"] = sorted(set(log["mode"][k0:]))
                inc["max_ref_dev_last_5s"] = round(max((float(np.linalg.norm(np.subtract(a, b)))
                                                        for a, b in zip(log["p"][k0:], log["p_ref"][k0:])),
                                                       default=0.0), 2)
                mission.incidents.append(inc)
            break
        n += 1
        if progress and t - last_prog >= 1.0:
            last_prog = t
            progress(min(t / cfg.t_max, 0.99))

    t_end = float(quad.s.t)
    t_takeoff = next((tt for tt, e in mission.events if "-> TAKEOFF" in e), mp.preflight_time)
    path = planner.global_path
    return {
        "config": {k: v for k, v in asdict(cfg).items()},
        "gnss_zone": list(zone) if zone is not None else None,
        "gnss_lost_time": round(sum(DT * log_every for g in log["gnss"] if not g), 1),
        "max_nav_error": round(max_nav_err, 2),  # макс. |оценка - истина|, м
        "max_ref_deviation": round(max_ref_dev, 2),  # макс. |опорная точка - истина| в полёте по маршруту, м
        "outcome": outcome,
        "reason": reason,
        "flight_time": round(t_end - t_takeoff, 2),
        "sim_time": round(t_end, 2),
        "wall_time": round(time.time() - wall0, 1),
        "min_clearance": round(float(min_clear), 2) if np.isfinite(min_clear) else None,
        "max_speed": round(max_speed, 2),
        "path_length": round(float(np.sum(np.linalg.norm(np.diff(np.array(log["p"]), axis=0), axis=1))), 1),
        "final_nav_error": round(float(np.linalg.norm(np.array(log["p"][-1][:2]) - np.array(log["p_est"][-1][:2]))), 2),
        "thrust_impulse": round(energy, 0),
        "A": A.tolist(),
        "B": B.tolist(),
        "bounds_min": list(cfg.bounds_min),
        "bounds_max": list(cfg.bounds_max),
        "buildings": [[b.x0, b.y0, b.x1, b.y1, b.h] for b in world.boxes],
        "global_path": np.round(path, 1).tolist() if path is not None else [],
        "events": [[round(tt, 2), e] for tt, e in mission.events],
        "incidents": mission.incidents,
        "log": log,
    }

