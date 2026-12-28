"""uav_fleet - отдельный проект: управление флотом дронов поверх системы uav_nav.

uav_nav подключается как внешняя зависимость и не изменяется. Путь к нему: переменная окружения UAV_NAV_PATH
или соседняя папка ../uav_nav.
"""
import os
import sys
from pathlib import Path

NAV = Path(os.environ.get("UAV_NAV_PATH") or Path(__file__).resolve().parents[2] / "uav_nav")
if not (NAV / "uavnav").is_dir():
    raise ImportError(f"Не найдена система uav_nav: {NAV}. Задайте переменную окружения UAV_NAV_PATH.")
if str(NAV) not in sys.path:
    sys.path.insert(0, str(NAV))
