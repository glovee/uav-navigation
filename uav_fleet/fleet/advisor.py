"""Разбор неудачных полётов: причины по метрикам прогона и варианты «как лететь иначе».

diagnose(cfg, result) -> {"causes": [...], "missing": [...], "variants": [{"label", "why", "overrides"}]}
Варианты потом проверяются контрфактическими прогонами с теми же сидами (мир, ветер, датчики), поэтому
сравнение честное: меняется только названный параметр. Дроны система при этом не угадывает: ответ «поможет»
даётся только если прогон с этим изменением реально закончился успехом.
"""
from __future__ import annotations

import re

from uavnav.simulation import BODY_KG, MOTOR_THRUST_TOTAL, G

OUTCOME_RU = {"success": "долетел", "crash": "разбился", "landed_off_target": "сел мимо точки B",
              "timeout": "не успел"}


def thrust_to_weight(payload: float) -> float:
    return MOTOR_THRUST_TOTAL / ((BODY_KG + payload) * G)


def diagnose(cfg: dict, res: dict) -> dict:
    outcome, reason = res["outcome"], res.get("reason", "")
    causes, missing, variants = [], [], []
    alt = cfg["cruise_alt"]
    max_h = max((b[4] for b in res.get("buildings", [])), default=0.0)
    nav, dev, lost = res.get("max_nav_error", 0.0), res.get("max_ref_deviation", 0.0), res.get("gnss_lost_time", 0.0)
    tw = thrust_to_weight(cfg["payload_kg"])
    wind = max(cfg["wind_speed"], cfg["new_wind_speed"] if cfg["weather_change_time"] >= 0 else 0.0)

    def add(label, why, **ov):
        if any(cfg.get(k) != v for k, v in ov.items()) and not any(v["overrides"] == ov for v in variants):
            variants.append({"label": label, "why": why, "overrides": ov})

    if outcome == "success":
        return {"causes": [], "missing": [], "variants": []}

    # --- симптомы
    nav_bad = nav > 4.0
    if nav_bad:
        causes.append(f"оценка положения расходилась с истиной до {nav:.1f} м"
                      + (f"; без GNSS дрон шёл {lost:.0f} с, только по IMU"
                         + ("" if cfg["flow_enabled"] else " и без оптического потока") if lost > 0 else ""))
    if dev > 3.0:
        causes.append(f"дрон отклонялся от опорной траектории до {dev:.1f} м (ветер до {wind:.1f} м/с, порывы σ = "
                      f"{cfg['gust_std']:.1f} м/с)")
    if tw < 1.8:
        causes.append(f"малый запас тяги: тяговооружённость {tw:.2f} при грузе {cfg['payload_kg']:.1f} кг "
                      f"(нормальным считается ≥ 1.8)")
    if cfg["drag_factor"] > 2.5 and wind > 5:
        causes.append(f"большая парусность груза (×{cfg['drag_factor']:.1f}) при ветре до {wind:.1f} м/с сносит дрон")
    if cfg["weather_change_time"] >= 0 and cfg["new_wind_speed"] - cfg["wind_speed"] > 2:
        causes.append(f"смена погоды в полёте: ветер {cfg['wind_speed']:.1f} → {cfg['new_wind_speed']:.1f} м/с "
                      f"за {cfg['weather_ramp']:.0f} с")

    if outcome == "crash":
        if "здани" in reason:
            clearance = f"{res['min_clearance']:.2f}" if res.get("min_clearance") is not None else "?"
            causes.insert(0, f"столкновение со зданием (минимальный зазор {clearance} м при допустимых ≥ 0.6 м); "
                             f"высота полёта {alt:.0f} м, самое высокое здание {max_h:.0f} м")
            if alt < max_h + 8:
                add(f"лететь выше крыш: {min(150.0, max(alt + 20, max_h + 15)):.0f} м",
                    "над зданиями нечему мешать, облёт не нужен; цена - больше времени на набор и снижение",
                    cruise_alt=round(min(150.0, max(alt + 20, max_h + 15)), 0))
        elif "удар о землю" in reason:
            causes.insert(0, reason)
        elif "ориентац" in reason:
            causes.insert(0, f"потеря ориентации: {reason}")
        elif "границ" in reason:
            causes.insert(0, "вылет за границы карты (скорее всего ошибка навигации)")
        else:
            causes.insert(0, reason)
    elif outcome == "landed_off_target":
        m = re.search(r"в ([\d.]+) м от точки B", reason)
        miss = float(m[1]) if m else 0.0
        if miss > 3 * max(nav, 1.0):  # ошибка оценки мала, а промах большой: дрон осознанно сел раньше (аварийная посадка)
            causes.insert(0, f"{reason}: промах намного больше ошибки навигации ({nav:.1f} м), значит миссия была "
                             "прервана и дрон выполнил аварийную посадку, не дойдя до B")
        else:
            causes.insert(0, f"{reason}: дрон сел там, где считал точку B, - ошибка навигации в конце маршрута")
    elif outcome == "timeout":
        causes.insert(0, f"{reason}; путь {res.get('path_length', 0):.0f} м")
        if cfg["t_max"] < 1700:
            add(f"увеличить лимит времени до {min(1800, cfg['t_max'] * 2):.0f} с", "миссия просто не уложилась в лимит",
                t_max=float(min(1800, cfg["t_max"] * 2)))

    # --- варианты по симптомам
    if cfg["payload_kg"] > 0.5 and (tw < 2.0 or dev > 3.0 or "земл" in reason or "ориентац" in reason):
        new = round(max(0.0, cfg["payload_kg"] / 2), 1)
        add(f"облегчить груз до {new:g} кг", f"тяговооружённость вырастет с {tw:.2f} до {thrust_to_weight(new):.2f}: "
            "дрон лучше держит траекторию и посадку", payload_kg=new)
    if cfg["drag_factor"] > 1.6 and (dev > 3.0 or wind > 5):
        add("уменьшить парусность (компактнее уложить груз) до ×1.5", "меньше снос ветром и порывами", drag_factor=1.5)
    if not cfg["flow_enabled"] and nav_bad:
        add("включить оптический поток", "поток даёт скорость над землёй и сильно ограничивает дрейф в зоне без GNSS",
            flow_enabled=True)
    if nav_bad and cfg["imu_noise_factor"] > 3:
        add("поставить IMU лучшего класса (шум ×3 вместо ×%g)" % cfg["imu_noise_factor"],
            "меньше накопление ошибки там, где нет GNSS", imu_noise_factor=3.0)
    if nav_bad and cfg["launch_heading_std_deg"] > 1.5:
        add("точнее выставить курс на старте (±1° вместо ±%g°)" % cfg["launch_heading_std_deg"],
            "ошибка курса напрямую превращается в боковой дрейф без GNSS", launch_heading_std_deg=1.0)
    if outcome in ("crash", "landed_off_target") and alt < 100 and nav_bad and "здани" not in reason:
        add(f"набрать {min(150, alt + 40):.0f} м", "выше - дальше от препятствий, больше запас на ошибку навигации",
            cruise_alt=float(min(150, alt + 40)))

    # --- чего системе не хватает
    if nav_bad and lost > 0:
        missing.append("абсолютная привязка внутри зоны без GNSS: магнитометр (в системе его нет), визуальные "
                       "ориентиры/карта, одометрия лучше нынешней")
    if dev > 3.0:
        missing.append("измерение/оценка ветра в полёте и запас по тяге: планировщик закладывает фиксированный "
                       "запас на ошибку слежения")
    if lost > 0:
        missing.append("карта зон помех: система не умеет прокладывать маршрут в обход зоны без GNSS")
    if outcome == "crash" and "земл" in reason:
        missing.append("посадочный профиль, зависящий от груза и ветра (сейчас один для всех)")

    return {"causes": causes, "missing": missing, "variants": variants[:5]}


def describe(diag: dict, label: str, res: dict) -> str:
    t = [f"{label}: {OUTCOME_RU.get(res['outcome'], res['outcome'])}. {res.get('reason', '')}."]
    if diag["causes"]:
        t.append("Что наблюдаю: " + "; ".join(diag["causes"]) + ".")
    if diag["missing"]:
        t.append("Чего не хватает системе: " + "; ".join(diag["missing"]) + ".")
    return " ".join(t)
