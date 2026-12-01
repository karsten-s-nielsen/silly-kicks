import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl.utils import add_restart_coordinates

_GK = 22
_CORNER_C = 5


def _actions():
    return pd.DataFrame(
        dict(
            game_id=[9, 9],
            period_id=[1, 1],
            action_id=[1, 0],
            team_id=[1, 1],
            player_id=[10, 10],
            type_id=[_GK, 0],
            time_seconds=[6.0, 5.0],
            start_x=[np.nan, 50.0],
            start_y=[np.nan, 30.0],
            end_x=[60.0, 55.0],
            end_y=[30.0, 30.0],
        )
    )


def test_emits_enriched_columns_and_does_not_mutate_canonical():
    a = _actions()
    before = a["start_x"].copy()
    out = add_restart_coordinates(a, frames=None)
    assert {
        "enriched_start_x",
        "start_coord_source",
        "start_coord_confidence",
        "enriched_end_x",
        "end_coord_source",
        "end_coord_confidence",
    } <= set(out.columns)
    # canonical start_x untouched on the original frame
    pd.testing.assert_series_equal(a["start_x"], before)


def test_sorts_by_game_period_action():
    out = add_restart_coordinates(_actions(), frames=None)
    assert list(out["action_id"]) == [0, 1]  # sorted


def test_goalkick_origin_imputed_events_only():
    out = add_restart_coordinates(_actions(), frames=None)
    gk = out[out["type_id"] == _GK].iloc[0]
    assert gk["start_coord_source"] == "restart_prior"
    assert gk["enriched_start_x"] == pytest.approx(5.5)


def test_nan_identifier_safe():
    a = _actions()
    a.loc[0, "player_id"] = np.nan
    out = add_restart_coordinates(a, frames=None)  # must not raise
    assert len(out) == 2


def test_tripwire_reverts_bad_imputed_corner_at_edge():
    # corner with NaN origin; force an out-of-region imputed coord via frames ball at midfield;
    # tripwire (edge) reverts + tags.
    a = pd.DataFrame(
        dict(
            game_id=[9],
            period_id=[1],
            action_id=[0],
            team_id=[1],
            player_id=[10],
            type_id=[_CORNER_C],
            time_seconds=[5.0],
            start_x=[np.nan],
            start_y=[np.nan],
            end_x=[np.nan],
            end_y=[np.nan],
        )
    )
    frames = pd.DataFrame(
        dict(
            game_id=[9, 9],
            period_id=[1, 1],
            frame_id=[1250, 1250],
            time_seconds=[5.0, 5.0],
            team_id=[0, 1],
            player_id=[-1, 10],
            is_goalkeeper=[False, False],
            is_ball=[True, False],
            # ADR-051 D3 (4.80.0): an unresolvable direction is <NA> and the tracking tier
            # refuses, so `start_coord_source` would be "unresolved" and the tripwire under test
            # would never run. The label has to sit on a NON-BALL row -- the resolver drops ball
            # rows before building its lookup, so a ball-only frame set can never resolve.
            team_attacking_direction=["ltr", "ltr"],
            x=[50.0, 40.0],
            y=[20.0, 30.0],
            source_provider=["gradientsports", "gradientsports"],
        )
    )
    with pytest.warns(UserWarning):
        out = add_restart_coordinates(a, frames=frames)
    assert out.loc[0, "start_coord_source"] == "tripwire_reverted"
    assert np.isnan(out.loc[0, "enriched_start_x"])  # type: ignore[arg-type]


# ---- ADR-135: a derived restart row (action-time repair spec r15 section 4.7) ------------------------------------

from silly_kicks.spadl import config as _spc  # noqa: E402
from silly_kicks.tracking._gk_geometry import (  # noqa: E402
    _CONF_TRACKING_BALL,
    _PENALTY_SPOT,
    _PRIOR_CONF,
    resolve_restart_geometry,
)

_T = _spc.actiontype_id


def _derived(type_name: str, source: str, start=(104.0, 1.0)) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [9],
            "period_id": [1],
            "action_id": [0],
            "team_id": [1],
            "player_id": [pd.NA],
            "type_id": [_T[type_name]],
            "time_seconds": [40.0],
            "start_x": [start[0]],
            "start_y": [start[1]],
            "end_x": [95.0],
            "end_y": [30.0],
            "action_provenance": ["derived"],
            "time_source": [source],
        }
    )


@pytest.mark.parametrize("source", ["placeholder", "order_only"])
@pytest.mark.parametrize(
    ("type_name", "start"), [("corner_crossed", (105.0, 0.0)), ("goalkick", (5.5, 34.0)), ("throw_in", (40.0, 68.0))]
)
def test_a_derived_restart_keeps_its_own_start_as_a_prior(source, type_name, start):
    out = resolve_restart_geometry(_derived(type_name, source, start))
    row = out.iloc[0]
    assert (row["enriched_start_x"], row["enriched_start_y"]) == start
    assert row["start_coord_source"] == "restart_prior"
    assert row["start_coord_confidence"] == _PRIOR_CONF[_T[type_name]]


@pytest.mark.parametrize("source", ["placeholder", "order_only"])
def test_a_derived_free_kick_is_unresolved(source):
    row = resolve_restart_geometry(_derived("freekick_crossed", source, (60.0, 30.0))).iloc[0]
    assert row["start_coord_source"] == "unresolved"
    assert np.isnan(row["enriched_start_x"]) and np.isnan(row["enriched_start_y"])


def test_a_derived_restart_with_a_nan_start_is_unresolved():
    row = resolve_restart_geometry(_derived("corner_crossed", "order_only", (105.0, np.nan))).iloc[0]
    assert row["start_coord_source"] == "unresolved"
    assert np.isnan(row["enriched_start_x"]) and np.isnan(row["enriched_start_y"])


def test_a_derived_penalty_keeps_the_mark_as_a_prior():
    row = resolve_restart_geometry(_derived("shot_penalty", "placeholder", _PENALTY_SPOT)).iloc[0]
    assert (row["enriched_start_x"], row["enriched_start_y"]) == _PENALTY_SPOT
    assert row["start_coord_source"] == "restart_prior"
    assert row["start_coord_confidence"] == _PRIOR_CONF[_T["shot_penalty"]]


def test_a_kick_row_keeps_its_measured_rest_point():
    row = resolve_restart_geometry(_derived("corner_short", "kick", (104.6, 0.4))).iloc[0]
    assert (row["enriched_start_x"], row["enriched_start_y"]) == (104.6, 0.4)
    assert row["start_coord_source"] == "tracking_ball"
    assert row["start_coord_confidence"] == _CONF_TRACKING_BALL


def test_a_derived_goal_kick_skips_the_keeper_distrust_tier():
    row = resolve_restart_geometry(_derived("goalkick", "placeholder", (5.5, 34.0)), distrust_native_origin=True).iloc[
        0
    ]
    assert row["start_coord_source"] == "restart_prior"


def test_a_native_row_is_unchanged_by_the_derived_rule():
    native = _derived("corner_crossed", "tracking", (105.0, 0.0)).assign(action_provenance="native")
    assert resolve_restart_geometry(native).iloc[0]["start_coord_source"] == "native"
