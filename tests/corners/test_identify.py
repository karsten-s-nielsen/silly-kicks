"""TF-46 identify_corners: provider-aware corner anchoring."""

from __future__ import annotations

import pandas as pd

from silly_kicks.corners import CORNER_IDENTIFY_COLUMNS, identify_corners

_CORNER_CROSSED = 5
_CORNER_SHORT = 6
_PASS = 0


def _actions(rows: list[dict]) -> pd.DataFrame:
    base = {
        "game_id": "g1",
        "original_event_id": "e",
        "action_id": 0,
        "period_id": 1,
        "time_seconds": 0.0,
        "team_id": "t1",
        "player_id": "p1",
        "start_x": 1.0,
        "start_y": 0.5,
        "end_x": 20.0,
        "end_y": 34.0,
        "type_id": _PASS,
        "result_id": 1,
        "bodypart_id": 0,
    }
    out = []
    for i, r in enumerate(rows):
        d = dict(base)
        d.update(r)
        d["action_id"] = i
        out.append(d)
    return pd.DataFrame(out)


def test_spadl_corner_crossed_is_direct():
    acts = _actions([{"type_id": _CORNER_CROSSED, "start_x": 104.5, "start_y": 0.2, "time_seconds": 100.0}])
    out = identify_corners(acts, provider="sportec")
    assert len(out) == 1
    row = out.iloc[0]
    assert row["corner_kind"] == "direct"
    assert row["corner_source"] == "spadl_corner"
    assert row["t_kick"] == 100.0
    assert row["attacking_team_id"] == "t1"
    assert list(out.columns) == list(CORNER_IDENTIFY_COLUMNS)


def test_spadl_corner_short_is_short():
    acts = _actions([{"type_id": _CORNER_SHORT, "start_x": 104.5, "start_y": 67.8}])
    out = identify_corners(acts, provider="sportec")
    assert out.iloc[0]["corner_kind"] == "short"


def test_corner_side_from_kick_y():
    acts = _actions(
        [
            {"type_id": _CORNER_CROSSED, "start_y": 1.0, "time_seconds": 10.0},
            {"type_id": _CORNER_CROSSED, "start_y": 67.0, "time_seconds": 20.0},
        ]
    )
    out = identify_corners(acts, provider="sportec").sort_values("t_kick")
    assert set(out["corner_side"]) == {"left", "right"}


def test_corner_id_is_per_game_chronological():
    acts = _actions(
        [
            {"type_id": _CORNER_CROSSED, "time_seconds": 50.0},
            {"type_id": _PASS, "time_seconds": 55.0},
            {"type_id": _CORNER_CROSSED, "time_seconds": 60.0},
        ]
    )
    out = identify_corners(acts, provider="sportec").sort_values("t_kick")
    assert list(out["corner_id"]) == [0, 1]


def test_skillcorner_source_token():
    acts = _actions([{"type_id": _CORNER_CROSSED}])
    out = identify_corners(acts, provider="skillcorner")
    assert out.iloc[0]["corner_source"] == "skillcorner_gi"


def test_gi_refinement_marks_unclear():
    acts = _actions([{"type_id": _CORNER_CROSSED, "period_id": 1, "time_seconds": 100.0}])
    gi = pd.DataFrame(
        {
            "game_id": ["g1"],
            "event_id": ["e"],  # the possession after the gap: the corner row's original_event_id (spec 4.18)
            "game_interruption_before": ["corner_for"],
            "start_type": ["pass_reception"],  # not corner_reception/interception -> unclear
        }
    )
    out = identify_corners(acts, provider="skillcorner", gi=gi)
    assert out.iloc[0]["corner_kind"] == "unclear"


def test_gi_reception_stays_direct():
    acts = _actions([{"type_id": _CORNER_CROSSED, "period_id": 1, "time_seconds": 100.0}])
    gi = pd.DataFrame(
        {
            "game_id": ["g1"],
            "event_id": ["e"],
            "game_interruption_before": ["corner_for"],
            "start_type": ["corner_reception"],
        }
    )
    out = identify_corners(acts, provider="skillcorner", gi=gi)
    assert out.iloc[0]["corner_kind"] == "direct"


def test_no_corners_returns_empty_schema():
    out = identify_corners(_actions([{"type_id": _PASS}]), provider="sportec")
    assert out.empty
    assert list(out.columns) == list(CORNER_IDENTIFY_COLUMNS)


def test_missing_required_column_raises():
    acts = _actions([{"type_id": _CORNER_CROSSED}]).drop(columns=["start_y"])
    try:
        identify_corners(acts, provider="sportec")
    except KeyError as e:
        assert "start_y" in str(e)
    else:
        raise AssertionError("expected KeyError for missing start_y")


def test_pure_does_not_mutate_input():
    acts = _actions([{"type_id": _CORNER_CROSSED}])
    before = acts.copy(deep=True)
    identify_corners(acts, provider="sportec")
    pd.testing.assert_frame_equal(acts, before)


# ---- ADR-135: a derived SkillCorner corner (action-time repair spec r15 sections 4.18 and 5.2) ---------------------

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def _derived(rows: list[dict]) -> pd.DataFrame:
    base = {"action_provenance": "derived", "time_source": "kick"}
    return _actions([{**base, **r} for r in rows])


@pytest.mark.parametrize("source", ["placeholder", "order_only"])
def test_an_unmeasured_corner_has_no_kick_time_place_or_side_and_stays(source):
    acts = _derived(
        [{"type_id": _CORNER_CROSSED, "time_seconds": 99.98, "start_x": 105.0, "start_y": 68.0, "time_source": source}]
    )
    out = identify_corners(acts, provider="skillcorner")
    assert len(out) == 1
    row = out.iloc[0]
    assert np.isnan(row["t_kick"]) and np.isnan(row["kick_x"]) and np.isnan(row["kick_y"])
    assert pd.isna(row["corner_side"])
    assert row["corner_kind"] == "direct"


def test_a_kick_corner_takes_its_time_side_and_kind_from_the_stepped_row():
    acts = _derived([{"type_id": _CORNER_SHORT, "time_seconds": 123.4, "start_x": 104.6, "start_y": 67.5}])
    row = identify_corners(acts, provider="skillcorner").iloc[0]
    assert row["t_kick"] == 123.4
    assert (row["kick_x"], row["kick_y"]) == (104.6, 67.5)
    assert row["corner_side"] == "left"
    assert row["corner_kind"] == "short"


def test_a_corner_with_no_start_has_no_side():
    acts = _actions([{"type_id": _CORNER_CROSSED, "time_seconds": 50.0, "start_y": np.nan}])
    assert pd.isna(identify_corners(acts, provider="sportec").iloc[0]["corner_side"])


def test_gi_joins_each_corner_on_its_own_gap_when_two_gaps_share_a_possession():
    # P1 is b of the first corner gap and a of the second ("after"-only) gap, whose b is P2. Both corner rows are
    # unmeasured (t_kick <NA>), so a time join would pair each with both GI rows.
    acts = _derived(
        [
            {
                "type_id": _CORNER_CROSSED,
                "time_seconds": 100.0,
                "original_event_id": "P1",
                "time_source": "placeholder",
            },
            {"type_id": _CORNER_CROSSED, "time_seconds": 140.0, "original_event_id": "P2", "time_source": "order_only"},
        ]
    )
    gi = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g1"],
            "event_id": ["P0", "P1", "P2"],
            "game_interruption_before": ["corner_for", "corner_for", "corner_for"],
            "start_type": ["pass_reception", "corner_reception", "pass_reception"],
        }
    )
    out = identify_corners(acts, provider="skillcorner", gi=gi)
    assert len(out) == 2
    assert out["corner_kind"].astype(str).tolist() == ["direct", "unclear"]


def test_gi_join_matches_an_integer_event_id_to_a_string_one():
    acts = _derived([{"type_id": _CORNER_CROSSED, "original_event_id": "17"}])
    gi = pd.DataFrame(
        {
            "game_id": ["g1"],
            "event_id": [17],
            "game_interruption_before": ["corner_for"],
            "start_type": ["pass_reception"],
        }
    )
    assert identify_corners(acts, provider="skillcorner", gi=gi).iloc[0]["corner_kind"] == "unclear"


def test_a_gi_row_of_another_restart_leaves_the_corner_kind():
    # only a corner_for GI row refines the kind: the row of another restart on the same key changes nothing
    acts = _derived([{"type_id": _CORNER_CROSSED, "original_event_id": "17"}])
    gi = pd.DataFrame(
        {
            "game_id": ["g1"],
            "event_id": ["17"],
            "game_interruption_before": ["throw_in_for"],
            "start_type": ["throw_in_reception"],
        }
    )
    assert identify_corners(acts, provider="skillcorner", gi=gi).iloc[0]["corner_kind"] == "direct"


def test_gi_without_the_possession_id_fails_loudly():
    acts = _derived([{"type_id": _CORNER_CROSSED}])
    gi = pd.DataFrame(
        {
            "game_id": ["g1"],
            "period_id": [1],
            "time_seconds": [0.0],
            "game_interruption_before": ["corner_for"],
            "start_type": ["pass_reception"],
        }
    )
    with pytest.raises(KeyError, match="event_id"):
        identify_corners(acts, provider="skillcorner", gi=gi)


def test_gi_without_the_actions_event_id_fails_loudly():
    acts = _derived([{"type_id": _CORNER_CROSSED}]).drop(columns=["original_event_id"])
    gi = pd.DataFrame(
        {
            "game_id": ["g1"],
            "event_id": ["e"],
            "game_interruption_before": ["corner_for"],
            "start_type": ["pass_reception"],
        }
    )
    with pytest.raises(KeyError, match="original_event_id"):
        identify_corners(acts, provider="skillcorner", gi=gi)


def test_gi_with_a_repeated_possession_fails_loudly():
    acts = _derived([{"type_id": _CORNER_CROSSED}])
    gi = pd.DataFrame(
        {
            "game_id": ["g1", "g1"],
            "event_id": ["e", "e"],
            "game_interruption_before": ["corner_for", "corner_for"],
            "start_type": ["pass_reception", "corner_reception"],
        }
    )
    with pytest.raises(ValueError, match="one row per"):
        identify_corners(acts, provider="skillcorner", gi=gi)
