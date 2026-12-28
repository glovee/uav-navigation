"""Диалог оператора с флотом: чаты, группы, несколько миссий в одном плане (без LLM и без полной симуляции)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from fleet import llm  # noqa: E402
from fleet.airspace import Airspace  # noqa: E402
from fleet.assistant import Assistant  # noqa: E402
from fleet.chats import ChatStore  # noqa: E402
from fleet import nlu  # noqa: E402
from fleet.nlu import parse  # noqa: E402
from fleet.registry import Fleet, make_uid  # noqa: E402


@pytest.fixture()
def bot(monkeypatch):
    monkeypatch.setattr(llm, "OLLAMA_URL", "")  # только правила
    d = Path(tempfile.mkdtemp())
    b = Assistant(Fleet(d / "f.json"), Airspace(d / "a.json"), workers=1, store=ChatStore(d / "c.json"))
    b.navigator()
    return b


def say(b, text, chat=None):
    r = b.handle(text, chat_id=chat or b.cur.id)
    return r, " ".join(m["text"] for m in r["messages"] if m["role"] == "assistant")


def test_group_without_name_is_not_called_iz(bot):
    """Регрессия: «Создай группу из дронов 1, 13, 26, 47» раньше создавала группу «из»."""
    r, txt = say(bot, "Создай группу из дронов 1, 13, 26, 47.")
    assert "из" not in bot.fleet.groups and not bot.fleet.groups
    assert "Как назвать" in txt
    r, txt = say(bot, "Альфонс")
    assert list(bot.fleet.groups) == ["Альфонс"] and len(bot.fleet.groups["Альфонс"]) == 4
    assert "создана" in txt


def test_name_the_group_after_creation(bot):
    say(bot, "Создай группу Альфа из дронов 1, 13, 26, 47.")
    r, txt = say(bot, "Назови эту группу Альфонс.")
    assert list(bot.fleet.groups) == ["Альфонс"] and "Альфонс" in txt
    r, txt = say(bot, "переименуй группу Альфонс в Браво")
    assert list(bot.fleet.groups) == ["Браво"]


def test_similar_group_names_are_distinct(bot):
    say(bot, "создай группу Альфа из дронов 1-3")
    say(bot, "создай группу Альфонс из дронов 4-6")
    assert set(bot.fleet.groups) == {"Альфа", "Альфонс"}
    assert len(bot.fleet.groups["Альфа"]) == 3 and len(bot.fleet.groups["Альфонс"]) == 3


def test_chats_have_separate_context(bot):
    a = bot.cur.id
    say(bot, "создай группу Альфа из дронов 1-3")
    r, _ = say(bot, "новый чат")
    b = r["chat"]
    assert b != a and len(bot.store.chats) == 2
    r, txt = say(bot, "назови эту группу Браво", chat=b)  # в новом чате «эта группа» не определена
    assert "Какую группу" in txt and "Альфа" in bot.fleet.groups
    assert bot.chat(a).ctx_group == "Альфа" and bot.chat(b).ctx_group is None
    r, _ = say(bot, "перейди в чат 1", chat=b)
    assert r["chat"] == a
    r, _ = say(bot, "удали этот чат", chat=b)
    assert b not in bot.store.chats and r["chat"] == a


def test_two_groups_two_missions_one_confirmation(bot):
    say(bot, "создай группу Альфа из дронов 1-3")
    say(bot, "создай группу Браво из дронов 11-13")
    r, txt = say(bot, "Альфа лети в 300 200")
    r, txt = say(bot, "Браво лети в 100 400")
    parts = bot.pending_plan["parts"]
    assert len(parts) == 2 and {p["label"] for p in parts} == {"Альфа", "Браво"}
    assert parts[0]["layer"] != parts[1]["layer"]
    assert bot.preview(bot.cur.id)["routes"]
    r, txt = say(bot, "отмена")
    assert bot.pending_plan is None and "2 миссии" in txt


def test_several_groups_one_goal_do_not_land_together(bot):
    say(bot, "создай группу Альфа из дронов 1-3")
    say(bot, "создай группу Браво из дронов 11-13")
    say(bot, "Альфа и Браво лети в 300 200")
    a, b = bot.pending_plan["parts"]
    import math
    assert math.dist(a["goal"], b["goal"]) >= 40


def test_rules_new_intents():
    f = Fleet(Path(tempfile.mkdtemp()) / "f.json")
    f.set_group("Альфа", [make_uid(1), make_uid(2)])
    f.set_group("Браво", [make_uid(3)])
    assert parse("создай новый чат", f).intent == "chat_new"
    assert parse("удали этот чат", f).intent == "chat_delete"
    assert parse("перейди в чат 2", f).intent == "chat_switch"
    p = parse("статус групп Альфа и Браво", f)
    assert p.groups == ["Альфа", "Браво"] and len(p.uids) == 3
    assert parse("создай группу из дронов 1, 2", f).group is None

def test_llm_output_is_grounded(bot):
    """Модель не может подсунуть числа из примеров и выдуманные названия: всё должно прозвучать в фразе."""
    text = "сделай группу Браво из дронов пять шесть семь"
    p = bot._parsed_from_llm({"intent": "group_create", "group": "Браво", "goal": [300, 200]}, text, nlu.parse(text, bot.fleet), True)
    assert sorted(bot.fleet.drones[u]["slot"] for u in p.uids) == [5, 6, 7] and p.goal is None and p.group == "Браво"
    text = "создай группу из дронов 1 2"
    p = bot._parsed_from_llm({"intent": "group_create", "group": "Орлы", "drones": [1, 2]}, text, nlu.parse(text, bot.fleet), True)
    assert p.group is None and len(p.uids) == 2  # название не звучало: система спросит


def test_home_when_already_home(bot):
    say(bot, "создай группу Альфа из дронов 1-3")
    r, txt = say(bot, "Альфа вернитесь домой")
    assert "уже на своей площадке" in txt and not bot.pending_plan


def test_status_of_big_group_is_summary(bot):
    say(bot, "создай группу Альфа из дронов 1-8")
    r, txt = say(bot, "статус группы Альфа")
    assert "«Альфа», 8 дрон." in txt