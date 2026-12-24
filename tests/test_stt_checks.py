import json
from pathlib import Path

import pytest

from workers.asr_sense.checks import ASK, candidates, decide, needs_review

ENTRIES = json.loads((Path(__file__).parents[1] / "config/stt_dictionary.json").read_text(encoding="utf8"))


def test_dictionary_requires_context_and_second_opinion():
    assert not candidates("公園を散歩した", ENTRIES)
    assert not needs_review("今日の晩御飯は何", set())
    text = "寝もトロンのモデル"
    choices = candidates(text, ENTRIES)
    assert choices == {"Nemotronのモデル"}
    assert needs_review(text, choices)
    assert decide(text, "Nemotronのモデル", choices) == ("Nemotronのモデル", "")
    assert decide(text, "別のモデル", choices) == (text, "")
    assert candidates("ネモトロンのモデル", ENTRIES) == choices
    assert candidates("ネモドロンのモデル", ENTRIES) == choices
    assert not candidates("ネコドロンのモデル", ENTRIES)


@pytest.mark.parametrize("first, other, key", [
    ("明日の15時に教えて", "明日の17時に教えて", "number"),
    ("明日会議がある", "今日会議がある", "number"),
    ("消して", "消さないで", "neg"),
    ("田中さんに送って", "中田さんに送って", "name"),
    ("再生して", "停止して", "action"),
])
def test_conflicting_details_are_never_guessed(first, other, key):
    assert needs_review(first, set())
    assert decide(first, other, set()) == (first, ASK[key])
    assert decide(first, "", set())[1]
    assert decide(first, first, set()) == (first, "")
