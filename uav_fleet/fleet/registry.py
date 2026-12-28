"""Реестр флота: 100 дронов с уникальными идентификаторами, именами, группами и профилями.

Профиль дрона - переопределения полей SimConfig (груз, парусность, качество IMU, ...), которые
действуют на все его полёты. Реестр хранится в fleet/data/fleet.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

FLEET_SIZE = 100
DATA = Path(os.environ.get("FLEET_DATA") or Path(__file__).resolve().parent / "data")

# Среда флота: один город, одна зона помех GNSS и общая погода для всех бортов (меняется правкой fleet.json)
ENVIRONMENT = {"map_size": 600.0, "n_buildings": 70, "world_seed": 3, "wind_seed": 1, "wind_speed": 4.5,
               "wind_dir_deg": 26.6, "gust_std": 2.0, "gnss_zone": True, "zone_on_route": False,
               "zone_radius": 110.0, "zone_seed": 5}


def default_home(slot: int) -> list:
    """Площадка дрона: сетка 10x10 с шагом 15 м в юго-западном углу карты (ангар)."""
    i = slot - 1
    return [40.0 + 15.0 * (i % 10), 40.0 + 15.0 * (i // 10)]


def make_uid(slot: int) -> str:
    """Уникальный неизменяемый идентификатор борта (в реальном флоте - серийный номер/ID полётного контроллера)."""
    return "UAV-" + hashlib.sha1(f"uav-fleet-{slot}".encode()).hexdigest()[:8].upper()


def default_name(slot: int) -> str:
    return f"Дрон {slot}"


def stem_eq(a: str, b: str) -> bool:
    """Совпадение слов с учётом падежных окончаний: «Орёл» ~ «Орла», «Альфа» ~ «Альфе»."""
    a, b = a.lower().replace("ё", "е"), b.lower().replace("ё", "е")
    if a == b:
        return True
    n = min(len(a), len(b))
    if n < 4 or abs(len(a) - len(b)) > 3:
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if long_.startswith(short):  # «Сокол» ~ «Соколом»
        return True
    k = 0
    while k < n and a[k] == b[k]:
        k += 1
    return abs(len(a) - len(b)) <= 1 and k >= max(3, n - 2)  # «Альфа» ~ «Альфе», но не «Альфонс»


class Fleet:
    def __init__(self, path: Path | None = None, size: int = FLEET_SIZE):
        self.path = path or DATA / "fleet.json"
        self.lock = threading.RLock()
        self.drones: dict[str, dict] = {}
        self.groups: dict[str, list[str]] = {}
        self.environment: dict = dict(ENVIRONMENT)
        for slot in range(1, size + 1):
            uid = make_uid(slot)
            self.drones[uid] = {"uid": uid, "slot": slot, "name": default_name(slot), "profile": {},
                                "home": default_home(slot), "status": "idle", "last": None, "flight": None}
        self._load()

    # ---------- хранение
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for uid, d in saved.get("drones", {}).items():
            if uid in self.drones:
                self.drones[uid].update({k: d[k] for k in ("name", "profile", "last", "home", "flight") if k in d})
        self.environment.update(saved.get("environment", {}))
        self.groups = {g: [u for u in m if u in self.drones] for g, m in saved.get("groups", {}).items()}

    def save(self) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = {"drones": {u: {k: d[k] for k in ("name", "profile", "last", "home", "flight")} for u, d in self.drones.items()},
                    "groups": self.groups, "environment": self.environment}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)

    # ---------- поиск
    def by_slot(self, slot: int) -> dict | None:
        return next((d for d in self.drones.values() if d["slot"] == slot), None)

    def by_name(self, name: str) -> dict | None:
        n = name.strip().lower()
        return next((d for d in self.drones.values() if d["name"].lower() == n), None)

    def find_group(self, token: str) -> str | None:
        t = token.strip().lower().replace("ё", "е")
        exact = next((g for g in self.groups if g.lower().replace("ё", "е") == t), None)
        return exact or next((g for g in self.groups if stem_eq(g, token)), None)

    def label(self, uid: str) -> str:
        d = self.drones[uid]
        return d["name"] if d["name"] == default_name(d["slot"]) else f"{d['name']} (№{d['slot']})"

    def groups_of(self, uid: str) -> list[str]:
        return [g for g, m in self.groups.items() if uid in m]

    # ---------- изменения
    def rename(self, uid: str, name: str) -> str | None:
        """Возвращает текст ошибки или None."""
        name = " ".join(name.split())[:40]
        if not name:
            return "пустое имя"
        other = self.by_name(name)
        if other and other["uid"] != uid:
            return f"имя «{name}» уже занято ({other['uid']})"
        with self.lock:
            self.drones[uid]["name"] = name
            self.save()
        return None

    def set_group(self, name: str, uids: list[str]) -> None:
        with self.lock:
            cur = self.groups.setdefault(name, [])
            for u in uids:
                if u not in cur:
                    cur.append(u)
            self.save()

    def remove_from_group(self, name: str, uids: list[str]) -> None:
        with self.lock:
            self.groups[name] = [u for u in self.groups.get(name, []) if u not in uids]
            self.save()

    def rename_group(self, old: str, new: str) -> str | None:
        """Возвращает текст ошибки или None."""
        new = " ".join(new.split())[:40]
        if old not in self.groups:
            return f"группы «{old}» нет"
        if not new:
            return "пустое название"
        if new.lower() != old.lower() and new.lower() in {g.lower() for g in self.groups}:
            return f"группа «{new}» уже есть"
        with self.lock:
            self.groups = {(new if g == old else g): m for g, m in self.groups.items()}  # порядок групп сохраняется
            self.save()
        return None

    def delete_group(self, name: str) -> None:
        with self.lock:
            self.groups.pop(name, None)
            self.save()

    def set_home(self, uid: str, xy) -> None:
        with self.lock:
            self.drones[uid]["home"] = [float(xy[0]), float(xy[1])]
            self.save()

    def set_flight(self, uid: str, flight_id: str | None) -> None:
        with self.lock:
            self.drones[uid]["flight"] = flight_id
            self.save()

    def update_profile(self, uid: str, overrides: dict) -> None:
        with self.lock:
            self.drones[uid]["profile"].update(overrides)
            self.save()

    def set_status(self, uid: str, status: str, last: dict | None = None) -> None:
        with self.lock:
            self.drones[uid]["status"] = status
            if last is not None:
                self.drones[uid]["last"] = last
            self.save()

    def snapshot(self) -> dict:
        with self.lock:
            return {"drones": [dict(d, groups=self.groups_of(d["uid"])) for d in self.drones.values()],
                    "groups": {g: list(m) for g, m in self.groups.items()}}
