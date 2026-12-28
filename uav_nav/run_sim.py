"""Прогон одной миссии из командной строки.

  python run_sim.py                         # зона без GNSS на маршруте (по умолчанию)
  python run_sim.py --no-zone               # эталон: GNSS весь полёт
  python run_sim.py --zone-radius 200 --zone-seed 3 --map-size 800 --goal 700 650 --out result.json
"""
import argparse
import json
import sys

from uavnav.simulation import SimConfig, run


def main():
    # значения по умолчанию не задаются здесь: их берёт SimConfig, чтобы CLI и приложение совпадали
    ap = argparse.ArgumentParser()
    opt = {  # ключ CLI -> поле SimConfig
        "--map-size": ("map_size", float), "--world-seed": ("world_seed", int), "--buildings": ("n_buildings", int),
        "--wind-seed": ("wind_seed", int), "--wind-speed": ("wind_speed", float), "--gust": ("gust_std", float),
        "--zone-radius": ("zone_radius", float), "--zone-seed": ("zone_seed", int),
        "--gnss-loss": ("gnss_loss_time", float), "--weather-time": ("weather_change_time", float),
        "--imu": ("imu_noise_factor", float), "--heading-std": ("launch_heading_std_deg", float),
        "--payload": ("payload_kg", float), "--drag": ("drag_factor", float), "--sensor-seed": ("sensor_seed", int),
        "--alt": ("cruise_alt", float), "--t-max": ("t_max", float),
    }
    for flag, (field, typ) in opt.items():
        ap.add_argument(flag, dest=field, type=typ)
    ap.add_argument("--new-wind", type=float, nargs=2, metavar=("SPEED", "DIR"))
    ap.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"))
    ap.add_argument("--no-zone", action="store_true", help="GNSS доступен весь полёт")
    ap.add_argument("--zone-anywhere", action="store_true", help="зона в любом месте карты, не обязательно на маршруте")
    ap.add_argument("--no-flow", action="store_true", help="оптический поток не работает")
    ap.add_argument("--recovery", action="store_true", help="манёвры восстановления в HOLD перед аварийной посадкой")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    kw = {field: getattr(a, field) for field, _ in opt.values() if getattr(a, field) is not None}
    if a.goal is not None:
        kw["goal_x"], kw["goal_y"] = a.goal
    if a.new_wind is not None:
        kw["new_wind_speed"], kw["new_wind_dir_deg"] = a.new_wind
    kw.update(gnss_zone=not a.no_zone, zone_on_route=not a.zone_anywhere, flow_enabled=not a.no_flow, recovery=a.recovery)
    cfg = SimConfig(**kw)
    r = run(cfg, progress=lambda f: print(f"\r{f * 100:5.1f} %", end="", file=sys.stderr))
    print(file=sys.stderr)
    for k in ("outcome", "reason", "flight_time", "wall_time", "min_clearance", "max_speed", "path_length",
              "final_nav_error", "max_nav_error", "max_ref_deviation", "gnss_zone", "gnss_lost_time"):
        print(f"{k:16s} {r[k]}")
    for t, e in r["events"]:
        print(f"  {t:7.2f} {e}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
