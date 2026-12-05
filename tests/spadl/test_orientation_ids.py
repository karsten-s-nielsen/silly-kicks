"""The input-convention check groups a game or team spelled two ways as one (ADR-019)."""

from __future__ import annotations

import pytest

import silly_kicks.spadl.config as spadlconfig
from tests.spadl._id_spellings import _actions, _two_spelled


# the input-convention check: one game or team, two spellings, is one group
@pytest.mark.parametrize("col", ["game_id", "team_id"])
def test_detect_input_convention_groups_an_id_spelled_two_ways_as_one(col):
    from silly_kicks.spadl.orientation import detect_input_convention

    a = _actions()
    a["is_shot"] = a["type_id"].isin([spadlconfig.actiontype_id["shot"]])

    def detect(df):
        return detect_input_convention(
            df,
            match_col="game_id",
            team_col="team_id",
            period_col="period_id",
            x_col="start_x",
            x_max=105.0,
            is_shot_col="is_shot",
        )

    assert detect(_two_spelled(a, col)) == detect(a)  # the whole result, diagnostics included (as the id gate does)
