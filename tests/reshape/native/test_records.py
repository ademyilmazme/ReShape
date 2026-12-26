"""The record of a feature history: reading, writing, and what stands on what."""

from __future__ import annotations

import json

import pytest
from toycad import KEYS, Flange

from reshape.core.errors import InputError
from reshape.native.records import NativeHistory


@pytest.fixture
def history():
    return NativeHistory.from_dict(Flange().history())


def test_a_history_comes_back_as_it_was_written(history):
    again = NativeHistory.from_dict(json.loads(history.to_json()))
    assert again == history


def test_another_format_is_refused():
    with pytest.raises(InputError) as caught:
        NativeHistory.from_dict({"schema": "reshape.native_history", "version": 2})
    assert caught.value.code == "INPUT.NATIVE_HISTORY_FORMAT"


def test_what_a_number_reaches(history):
    def reach(name):
        return history.followers(history.users_of(KEYS[name]))

    assert reach("Dh") == {3}
    assert reach("e") == {2, 3}  # through the formula of Rb
    assert reach("Ro") == {0, 1, 2, 3}


def test_an_internal_feature_leads_on_to_what_stands_on_its_owner():
    row = Flange().history()
    row["features"].append({"key": "I1", "id": "INSTANCE(9)", "kind": "Instance Feature", "at": 3,
                            "internal": True, "parents": ["F2"], "children": []})  # fmt: skip
    row["features"].append({"key": "F4", "id": "BLEND(4)", "kind": "BLEND", "at": 4,
                            "parents": ["I1"], "children": []})  # fmt: skip
    history = NativeHistory.from_dict(row)
    assert history.followers(["F2"]) == {2, 3, 4}
    assert [f.key for f in history.steps] == ["F0", "F1", "F2", "F3", "F4"]


def test_every_dependency_is_listed_with_its_direction(history):
    kinds = history.relations()
    assert ("feature", "F1", "F3") in kinds
    assert ("formula", KEYS["Ro"], KEYS["Rb"]) in kinds
    assert ("formula", KEYS["Rb"], KEYS["Ro"]) not in kinds
    assert ("number", KEYS["Dh"], "F3") in kinds
