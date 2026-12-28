"""Разбор команд флота (без симуляции)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fleet.nlu import parse, words_to_numbers  # noqa: E402
from fleet.registry import Fleet, make_uid  # noqa: E402


def fleet():
    f = Fleet(Path(tempfile.mkdtemp()) / "f.json")
    f.rename(make_uid(5), "Орёл")
    f.set_group("Альфа", [make_uid(1), make_uid(2), make_uid(3)])
    return f


def slots(f, p):
    return sorted(f.drones[u]["slot"] for u in p.uids)


def test_unique_ids():
    f = fleet()
    assert len(f.drones) == 100 and len({d["uid"] for d in f.drones.values()}) == 100


def test_number_words():
    assert words_to_numbers("дрон сто двадцать три лети в триста двести") == "дрон 123 лети в 300 200"


def test_rename():
    f = fleet()
    p = parse("назови дрон 7 Сокол", f)
    assert p.intent == "rename" and p.name == "Сокол" and slots(f, p) == [7]


def test_group_create_ranges():
    f = fleet()
    p = parse("создай группу Браво из дронов 10-12 и 20", f)
    assert p.intent == "group_create" and p.group == "Браво" and not p.group_exists
    assert slots(f, p) == [10, 11, 12, 20]


def test_group_add_and_remove():
    f = fleet()
    p = parse("добавь дрон 7 в группу Альфа", f)
    assert p.intent == "group_add" and p.group_exists and slots(f, p) == [7]
    p = parse("убери дрон 2 из группы Альфе", f)
    assert p.intent == "group_remove" and slots(f, p) == [2]


def test_fly_group():
    f = fleet()
    p = parse("группа Альфа лети в точку 300 200 на высоте 60, груз 1.5 кг", f)
    assert p.intent == "fly" and slots(f, p) == [1, 2, 3] and p.goal == (300.0, 200.0)
    assert p.overrides == {"cruise_alt": 60.0, "payload_kg": 1.5}


def test_fly_by_name_and_direction():
    f = fleet()
    p = parse("Орёл отправь на северо-восток 300 метров", f)
    assert p.intent == "fly" and slots(f, p) == [5]
    assert abs(p.goal[0] - 212.1) < 0.2 and abs(p.goal[1] - 212.1) < 0.2


def test_all_and_flags():
    f = fleet()
    p = parse("все дроны лети в 400 400 без оптического потока, ветер 8", f)
    assert p.all_fleet and len(p.uids) == 100 and p.goal == (400.0, 400.0)
    assert p.overrides == {"wind_speed": 8.0, "flow_enabled": False}


def test_dialog_intents():
    f = fleet()
    assert parse("почему разбился дрон 5", f).intent == "why"
    assert parse("а если груз 1 кг", f).intent == "whatif"
    assert parse("применить вариант 2", f).choice == 2
    assert parse("да", f).intent == "apply"
    assert parse("нет", f).intent == "deny"


def test_unknown_drone():
    f = fleet()
    assert parse("дрон 150 лети в 100 100", f).unknown_refs == [150]


def test_new_intents():
    f = fleet()
    assert parse("подтверждаю", f).intent == "apply"
    assert parse("разрешаю вылет", f).intent == "apply"
    assert parse("отмени миссию M2", f).intent == "cancel"
    assert parse("где дрон 5", f).intent == "status"
    assert parse("следи за дроном 5", f).intent == "follow"
    assert parse("включи 3D вид", f).intent == "view"
    assert parse("общий вид", f).intent == "view"
    assert parse("список миссий", f).intent == "missions"
    p = parse("установи ветер 9 м/с", f)
    assert p.intent == "weather" and p.overrides == {"wind_speed": 9.0}
    assert parse("покажи группы", f).intent == "group_list"
    assert parse("следующий дрон лети в 100 100", f).intent == "fly"
