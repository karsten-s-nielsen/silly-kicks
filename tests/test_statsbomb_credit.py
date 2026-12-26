"""Each shipped model that is fit on StatsBomb open data names StatsBomb as the source and shows the logo.

The README of the open data asks this of each publication that is based on the data.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from scripts._sb_open_data import STATSBOMB_CREDIT
from scripts.hf_jobs import manifest

ARTIFACTS = manifest.load().artifacts
#: Of the corpus of the corner zones a part is open data; the data set ``sb_open`` holds nothing else.
FIT = sorted(a.id for a in ARTIFACTS.values() if a.dataset == "sb_open" or a.id == "corners_run_zone")
TRAINERS = {
    "expected_passing": "scripts.train_pass_completion",
    "win_probability": "scripts.train_win_probability",
    "xsuccess": "scripts.train_xsuccess",
}


def test_the_models_that_are_fit_on_the_open_data():
    assert FIT == [
        "corners_run_zone",
        "expected_passing",
        "hub_xsuccess",
        "match_outcome",
        "win_probability",
        "xsuccess",
    ]


@pytest.mark.parametrize("name", FIT)
def test_the_notice_and_the_card_of_the_model_have_the_credit(name):
    a, notice = ARTIFACTS[name], Path("NOTICE").read_text(encoding="utf-8")
    assert a.kind == "hub" or a.path in notice
    card = Path(a.card or f"{a.path}/MODEL_CARD.md")
    assert card.is_file() == (name != "match_outcome")  # it has no card, so the notice alone credits its data
    assert name == "match_outcome" or STATSBOMB_CREDIT in card.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", TRAINERS)
def test_a_new_fit_keeps_the_credit(name):
    metrics = json.loads(Path(ARTIFACTS[name].path, "metrics.json").read_text(encoding="utf-8"))
    assert STATSBOMB_CREDIT in importlib.import_module(TRAINERS[name]).render_model_card(metrics)
