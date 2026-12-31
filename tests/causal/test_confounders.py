"""TF-19 sign-off package: Layer 2's confounder join + its registered provenance (spec §5.1)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from silly_kicks.causal._confounders import CONFOUNDER_SOURCE, _time_remaining, join_layer2_confounders


def test_provenance_is_declared_as_frames_computed():
    assert CONFOUNDER_SOURCE == "frames_computed"


def test_mart_sourced_join_is_refused_by_name():
    """A mart-sourced join would hand Layer 2 pre-ADR-045 away-team pressure, and nothing else in
    this package would notice."""
    spells = pd.DataFrame({"game_id": ["1"], "period_id": [1], "entry_frame_id": [10], "possessing_team": ["5"]})
    with pytest.raises(ValueError, match="fct_action_context"):
        join_layer2_confounders(spells, frames=None, actions=None, home_team_id="5", source="fct_action_context")


def test_absent_score_differential_raises_rather_than_nan_filling():
    """MEASURED consequence of the alternative: `fit_propensity` on an X with one all-NaN column
    raises `ValueError: Input X contains NaN. LogisticRegression does not accept missing value` --
    naming no column, deep inside the run. Fail earlier and say which."""
    from silly_kicks.causal._confounders import join_layer2_confounders as fn

    with pytest.raises(ValueError, match="score_differential"):
        # source is valid, so the guard under test is the score_differential one
        fn(
            pd.DataFrame({"game_id": [], "period_id": [], "entry_frame_id": [], "possessing_team": []}),
            frames=None,
            actions=None,
            home_team_id="5",
            source=CONFOUNDER_SOURCE,
        )


def _frames(*rows) -> pd.DataFrame:
    """One row for each (period, time, ball row, position)."""
    table = pd.DataFrame(rows, columns=["period_id", "time_seconds", "is_ball", "x"])
    return table.assign(game_id="1", y=table["x"])


def test_time_remaining_is_measured_from_the_periods_own_maximum():
    spells = pd.DataFrame(
        {
            "game_id": ["1", "1", "1"],
            "period_id": [1, 1, 2],
            "entry_time": [10.0, 40.0, 5.0],
            "end_time": [20.0, 50.0, 30.0],
        }
    )
    got = _time_remaining(spells, _frames((1, 0.0, True, 50.0), (1, 50.0, True, 50.0), (2, 30.0, True, 50.0)))
    assert got == pytest.approx([40.0, 10.0, 25.0])


def test_time_remaining_ends_at_the_last_frame_that_holds_something():
    """The last spell can end long before the period does, and the file can go on with frames that show nobody."""
    nan = float("nan")
    spells = pd.DataFrame(
        {"game_id": "1", "period_id": [1, 1, 2], "entry_time": [10.0, 40.0, 5.0], "end_time": [20.0, 50.0, 30.0]}
    )
    frames = _frames(
        (1, 0.0, True, 50.0),
        (1, 90.0, False, nan),  # a player with no position was on the pitch
        (1, 90.0, True, nan),
        (1, 95.0, True, nan),  # nobody, and no ball
        (2, 60.0, True, 50.0),
        (2, 61.0, True, nan),
    )
    assert _time_remaining(spells, frames) == pytest.approx([80.0, 50.0, 55.0])


def test_defending_team_is_the_team_without_the_ball():
    from silly_kicks.causal._confounders import _defending_team_id

    frames = pd.DataFrame(
        {
            "game_id": ["1", "1", "1"],
            "team_id": pd.array(["5", "6", pd.NA], dtype=object),
            "is_ball": [False, False, True],
        }
    )
    spells = pd.DataFrame({"game_id": ["1"], "possessing_team": ["5"]})
    assert _defending_team_id(spells, frames).tolist() == ["6"]


@pytest.fixture
def layer2_fixture():
    """Real Layer 2 spells + their frames/actions -- the join's actual input."""
    from causal._fixtures import layer2_frames, layer2_shot_actions

    from silly_kicks.causal import build_opportunities, layer2_config

    frames = layer2_frames(gk_x=4.0)
    actions = layer2_shot_actions((10.0,))
    spells = build_opportunities(frames, actions, home_team_id="5", model_metadata={}, config=layer2_config({}))
    assert len(spells) > 0, "fixture produced no spells -- downstream tests would be vacuous"
    return {"spells": spells, "frames": frames, "actions": actions, "home_team_id": "5"}


def test_every_layer2_confounder_column_is_present_after_the_join(layer2_fixture):
    from silly_kicks.causal import LAYER2_CONFOUNDERS

    out = join_layer2_confounders(**layer2_fixture)
    for col in LAYER2_CONFOUNDERS:
        assert col in out.columns, f"missing confounder {col}"


def test_the_pressure_confounder_is_not_structurally_all_nan(layer2_fixture):
    """`add_pressure_on_actor` answers a per-ACTION question while a spell row is FRAME-anchored,
    so an `entry_action_id` join would leave this column dead for every row -- and
    `build_design_matrix` aborts the run on an entirely non-finite confounder. The synthesized
    entry-action path is what makes it real; this is the assertion that proves it."""
    import numpy as np

    out = join_layer2_confounders(**layer2_fixture)
    assert np.isfinite(out["pressure_on_actor__bekkers_pi"].to_numpy(dtype=float)).any()


def test_the_join_measures_the_time_left_to_the_last_frame(layer2_fixture):
    frames = layer2_fixture["frames"]
    last = frames["time_seconds"].max()
    ten_s_later = frames[frames["time_seconds"].eq(last)].assign(time_seconds=last + 10.0, frame_id=10**6)
    frames = pd.concat([frames, ten_s_later], ignore_index=True)  # no spell reaches this frame
    out = join_layer2_confounders(**{**layer2_fixture, "frames": frames})
    assert (out["entry_time"] + out["time_remaining_s"]).to_numpy() == pytest.approx(last + 10.0)


@pytest.mark.parametrize(
    ("name", "column"), [("spells", "possessing_team"), ("frames", "team_id"), ("actions", "game_id")]
)
def test_the_join_refuses_a_table_with_number_ids(layer2_fixture, name, column):
    """With numbers in the frames alone, a plain compare finds no team, and the confounders are another team's."""
    numbers = layer2_fixture[name].assign(**{column: 1})
    with pytest.raises(TypeError, match="to_typed_ids"):
        join_layer2_confounders(**{**layer2_fixture, name: numbers})


def test_the_join_does_not_mutate_the_input_spells(layer2_fixture):
    before = layer2_fixture["spells"].copy(deep=True)
    join_layer2_confounders(**layer2_fixture)
    pd.testing.assert_frame_equal(layer2_fixture["spells"], before)


def test_the_line_confounders_take_the_nan_of_an_incomplete_line(layer2_fixture):
    """Fails when the line confounders give a value for a spell whose entry frame has an outfield row of the
    defending team with no position (ADR-143 point 7). On the same spells with every row placed they are finite, so
    the NaN is not the fixture's."""
    import numpy as np

    line = ["defensive_line_height", "defensive_line_compactness"]
    placed = join_layer2_confounders(**layer2_fixture)
    assert np.isfinite(placed[line].to_numpy(dtype=float)).all()

    frames = layer2_fixture["frames"].copy()
    frames.loc[frames["player_id"] == "22", ["x", "y"]] = np.nan  # a team-6 (defending) outfielder, on every frame
    blank = join_layer2_confounders(**{**layer2_fixture, "frames": frames})
    assert blank[line].isna().all(axis=None)


def _entry_carrier(frames: pd.DataFrame) -> Any:
    """The player of the action that `_pressure_at_entry` makes for one spell (team 5 enters at frame 10)."""
    from silly_kicks.causal._confounders import _pressure_at_entry

    seen: list[pd.DataFrame] = []

    def _record(synth, frames, methods):
        seen.append(synth)
        return synth.assign(pressure_on_actor__bekkers_pi=float("nan"))

    spells = pd.DataFrame({"game_id": ["1"], "period_id": [1], "entry_frame_id": [10], "possessing_team": ["5"],
                           "entry_time": [0.0]})  # fmt: skip
    _pressure_at_entry(spells, frames, _record)
    return seen[0]["player_id"].iloc[0]


def _entry_frame(b_xy: tuple[float, float]) -> pd.DataFrame:
    # player 2 of team 5 comes first, so the released `np.argmin` met its distance first
    return pd.DataFrame(
        {
            "game_id": ["1", "1", "1", "1"],
            "period_id": [1, 1, 1, 1],
            "frame_id": [10, 10, 10, 10],
            "player_id": pd.array(["2", "1", "3", pd.NA], dtype=object),
            "team_id": pd.array(["5", "5", "6", pd.NA], dtype=object),
            "x": [b_xy[0], 51.0, 60.0, 50.0],
            "y": [b_xy[1], 30.0, 30.0, 30.0],
            "is_ball": [False, False, False, True],
        }
    )


@pytest.mark.parametrize("b_xy", [(float("nan"), float("nan")), (float("nan"), 30.0), (70.0, float("nan"))])
def test_a_team_row_with_no_position_makes_the_carrier_missing(b_xy):
    # Released: `np.argmin` returned the first NaN distance, so player 2 (no position) was the carrier.
    assert pd.isna(_entry_carrier(_entry_frame(b_xy)))


def test_a_complete_team_frame_keeps_the_nearest_player_as_the_carrier():
    assert _entry_carrier(_entry_frame((70.0, 30.0))) == "1"
