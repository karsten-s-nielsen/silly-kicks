"""TF-46 add_corner_windows: TF-79 timing + winner + diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.corners import CORNER_WINDOW_COLUMNS, add_corner_windows


def _corner(source="spadl_corner", t_kick=100.0, period=1):
    return pd.DataFrame(
        {
            "game_id": ["g1"],
            "corner_id": [0],
            "period_id": [period],
            "t_kick": [t_kick],
            "attacking_team_id": ["tA"],
            "corner_side": pd.Series(["left"], dtype="category"),
            "kick_x": [104.5],
            "kick_y": [1.0],
            "corner_kind": pd.Series(["direct"], dtype="category"),
            "corner_source": pd.Series([source], dtype="category"),
        }
    )


def _frames():
    return pd.DataFrame(
        {
            "frame_id": [5, 5],
            "period_id": [1, 1],
            "time_seconds": [100.5, 100.5],
            "player_id": ["pW", "pX"],
            "team_id": ["tW", "tX"],
        }
    )


def _contacts(frame_id=5, t=100.5, player="pW", period=1):
    return pd.DataFrame(
        {
            "period_id": [period],
            "frame_id": [frame_id],
            "time_seconds": [t],
            "player_id": [player],
            "contact_source": pd.Series(["velocity_break"], dtype="object"),
        }
    )


def _no_contacts():
    return pd.DataFrame(
        {
            "period_id": pd.Series([], dtype="int64"),
            "frame_id": pd.Series([], dtype="int64"),
            "time_seconds": pd.Series([], dtype="float64"),
            "player_id": pd.Series([], dtype="object"),
            "contact_source": pd.Series([], dtype="object"),
        }
    )


def test_target_uses_first_contact_plus_lead_when_resolved():
    out = add_corner_windows(_corner(), _frames(), _contacts())
    r = out.iloc[0]
    assert r["target_snapshot_source"] == "first_contact"
    assert r["first_contact_time"] == 100.5
    assert r["t_target"] == min(100.5 + 1.0, 100.0 + 2.0)  # 101.5
    assert r["t_init"] == 98.0
    assert r["t_outcome"] == 106.0


def test_winner_team_resolved_from_frames():
    out = add_corner_windows(_corner(), _frames(), _contacts(player="pW"))
    r = out.iloc[0]
    assert r["winner_player_id"] == "pW"
    assert r["winner_team_id"] == "tW"


def test_winner_team_comes_from_the_corner_s_own_game():
    """Fails when the winner's team comes from another game: two games share frame 5 and player pW, who plays for
    tO in game g2 (listed first) and for tW in game g1, the corner's game."""
    frames = pd.concat(
        [_frames().assign(game_id="g2", team_id=["tO", "tX"]), _frames().assign(game_id="g1")], ignore_index=True
    )
    r = add_corner_windows(_corner(), frames, _contacts()).iloc[0]
    assert r["winner_player_id"] == "pW"
    assert r["winner_team_id"] == "tW"


def test_fallback_to_kick_plus_2s_when_no_contact():
    out = add_corner_windows(_corner(), _frames(), _no_contacts())
    r = out.iloc[0]
    assert r["target_snapshot_source"] == "kick_plus_2s"
    assert r["t_target"] == 102.0
    assert pd.isna(r["winner_team_id"])  # no GI fallback
    assert pd.isna(r["winner_player_id"])
    assert pd.isna(r["first_contact_time"])


def test_sb360_no_contacts_winner_is_na_source_sb360_event():
    out = add_corner_windows(_corner(source="sb360_event"), _frames(), _no_contacts())
    r = out.iloc[0]
    assert r["target_snapshot_source"] == "sb360_event"
    assert pd.isna(r["winner_team_id"])
    assert pd.isna(r["first_contact_time"])


def test_first_possession_diagnostic_column_emitted():
    out = add_corner_windows(_corner(), _frames(), _contacts())
    assert "first_possession_time" in out.columns


def test_gi_populates_first_possession_time():
    gi = pd.DataFrame({"game_id": ["g1"], "period_id": [1], "time_seconds": [100.0]})
    out = add_corner_windows(_corner(), _frames(), _contacts(), gi=gi)
    assert out.iloc[0]["first_possession_time"] == 100.0


@pytest.mark.parametrize("spelling", [1, "1", 1.0, "1.0"])
def test_a_token_period_in_any_numeric_spelling_matches_its_corner(spelling):
    """Fails when a SkillCorner token whose period is numeric text raises (4.154.0: ``int("1.0")`` raised a
    ``ValueError``) or misses its corner (ADR-141: numeric text is its number)."""
    gi = pd.DataFrame({"game_id": ["g1"], "period_id": pd.Series([spelling], dtype=object), "time_seconds": [100.0]})
    out = add_corner_windows(_corner(), _frames(), _contacts(), gi=gi)
    assert out.iloc[0]["first_possession_time"] == 100.0


def test_all_window_columns_present_and_typed():
    out = add_corner_windows(_corner(), _frames(), _contacts())
    for col in CORNER_WINDOW_COLUMNS:
        assert col in out.columns


def test_pure_does_not_mutate_inputs():
    corners, frames, contacts = _corner(), _frames(), _contacts()
    cb, fb, kb = corners.copy(deep=True), frames.copy(deep=True), contacts.copy(deep=True)
    out = add_corner_windows(corners, frames, contacts)
    pd.testing.assert_frame_equal(corners, cb)
    pd.testing.assert_frame_equal(frames, fb)
    pd.testing.assert_frame_equal(contacts, kb)
    assert out is not corners


_SPELLINGS = ("float_nan", "obj_none", "obj_nan", "ext_na", "obj_pdna")


@pytest.mark.parametrize("how", _SPELLINGS)
@pytest.mark.parametrize("col", ["period_id", "time_seconds"])
def test_a_token_with_no_period_or_time_matches_no_corner(col, how):
    """Fails when a SkillCorner token with no period or time raises (4.154.0: a ValueError or a TypeError, by the
    spelling) or changes the corner's answer (ADR-141: such a token matches no corner)."""
    gi = pd.DataFrame({"game_id": ["g1", "g1"], "period_id": [1, 1], "time_seconds": [100.0, 100.0]})
    s = gi[col].astype("float64" if how == "float_nan" else object)
    if how == "ext_na":
        s = gi[col].astype("Int64" if col == "period_id" else "Float64")
    s.iloc[1] = {"float_nan": np.nan, "obj_none": None, "obj_nan": np.nan, "ext_na": pd.NA, "obj_pdna": pd.NA}[how]
    tokens = gi.assign(**{col: s})
    expected = add_corner_windows(_corner(), _frames(), _contacts(), gi=tokens.drop(index=[1]))
    assert expected.iloc[0]["first_possession_time"] == 100.0, "the complete token must refine the corner"
    pd.testing.assert_frame_equal(add_corner_windows(_corner(), _frames(), _contacts(), gi=tokens), expected)
