"""ADR-143 point 6: the xShot and xCross model edge.

A frame whose features need a row that is missing (a row with no position, no ball row, no defending keeper row)
gets NaN probability through the frame-skip path and raises the skip counter (one warning line); the booster's
missing-value branch would otherwise make a number. A complete frame keeps its released value, and a complete
frame whose feature is NaN for another reason (a ball row with a position and no ``z``) still gets the booster's
probability and does not raise the counter. A frame with no ball position has no possession, so the earlier
possession skip already gives it NaN and the counter does not count it: at that skip only a frame with a player
row that has no position is counted (ADR-143 point 7). The predicate's ball clause is tested directly.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import _xcross_attempt as xc
from silly_kicks.tracking import _xshot_occurrence as xs
from silly_kicks.tracking._ball_carrier import derive_team_in_possession, infer_ball_carrier
from tests.tracking.test_xshot_occurrence import _synthetic_match_frames

_PLANTED = 2  # the frame that gets the planted defect
_N = 5

Compute = Callable[[pd.DataFrame], pd.DataFrame]


def _xshot(frames: pd.DataFrame, model: str | None = None) -> pd.Series:
    return xs.compute_xshot_occurrence(frames, model=model, home_team_id=1)["xshot_occurrence"]


def _xcross(frames: pd.DataFrame, model: str | None = None) -> pd.Series:
    return xc.compute_xcross_attempt(frames, model=model, home_team_id=1)["xcross_attempt"]


MODELS = {"xshot": (_xshot, "xshot_occurrence"), "xcross": (_xcross, "xcross_attempt")}


def _per_frame(frames: pd.DataFrame, values: pd.Series) -> pd.Series:
    # one value per frame: the in-possession team's rows carry it (team 2 here)
    v = pd.Series(values.to_numpy(dtype=float), index=frames.index)
    return v[(frames["team_id"] == 2).to_numpy()].groupby(frames.loc[frames["team_id"] == 2, "frame_id"]).first()


def _run(model: str, frames: pd.DataFrame, named: str | None = None) -> tuple[pd.Series, list[str]]:
    fn, name = MODELS[model]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        values = fn(frames, named)
    ours = [str(w.message) for w in rec if str(w.message).startswith(f"{name}: ") and "ADR-143" in str(w.message)]
    return _per_frame(frames, values), ours


def _row(frames: pd.DataFrame, *, frame: int, player: int) -> np.ndarray:
    return ((frames["frame_id"] == frame) & (frames["player_id"] == player)).to_numpy()


def _blank(player: int) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def plant(frames: pd.DataFrame) -> pd.DataFrame:
        out = frames.copy()
        out.loc[_row(out, frame=_PLANTED, player=player), ["x", "y"]] = np.nan
        return out

    return plant


def _no_velocity(player: int) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def plant(frames: pd.DataFrame) -> pd.DataFrame:
        out = frames.copy()
        out.loc[_row(out, frame=_PLANTED, player=player), ["vx", "vy", "speed"]] = np.nan
        return out

    return plant


def _drop(player: int) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def plant(frames: pd.DataFrame) -> pd.DataFrame:
        return frames.loc[~_row(frames, frame=_PLANTED, player=player)].reset_index(drop=True)

    return plant


# player ids of the fixture: -1 ball, 10 the defending (team 1) keeper, team-1 outfield from 11, team 2 from 20
PLANTS = {
    "keeper_without_position": _blank(10),
    "no_keeper_row": _drop(10),
    "defender_without_position": _blank(11),
    "attacker_without_position": _blank(23),  # 21 carries the ball; 23 is another attacker
    "ball_without_velocity": _no_velocity(-1),  # the velocity model reads the ball's velocity
}
BALL_PLANTS = {"ball_without_position": _blank(-1), "no_ball_row": _drop(-1)}


@pytest.fixture(scope="module")
def base_frames() -> pd.DataFrame:
    return _synthetic_match_frames(n_frames=_N)


def test_fixture_precondition(base_frames):
    ids = set(base_frames["player_id"].unique())
    assert {-1, 10, 11, 20} <= ids
    keeper = base_frames[base_frames["player_id"] == 10]
    assert keeper["is_goalkeeper"].all() and (keeper["team_id"] == 1).all()
    assert (base_frames.loc[base_frames["is_ball"], "z"] == 0.0).all()  # z planted NaN below


@pytest.mark.parametrize("model", list(MODELS))
def test_a_complete_frame_keeps_its_value_and_raises_no_counter(model, base_frames):
    values, ours = _run(model, base_frames)
    assert len(values) == _N and np.isfinite(values.to_numpy()).all()  # non-vacuity: every frame is scored
    assert ours == []


def test_a_complete_frame_with_a_feature_nan_for_another_reason_is_scored_xshot(base_frames):
    frames = base_frames.copy()
    frames.loc[_row(frames, frame=_PLANTED, player=-1), "z"] = np.nan  # the ball has a position, no height
    feats = xs.extract_xshot_features(
        frames[frames["frame_id"] == _PLANTED], gk_team_id=1, goal_x=0.0, feature_set="faithful"
    )
    assert np.isnan(float(feats["z"].iloc[0]))  # the feature is NaN ...
    values, ours = _run("xshot", frames)
    assert np.isfinite(values.loc[_PLANTED])  # ... and the booster still scores the complete frame
    assert ours == []


def test_a_complete_frame_with_a_feature_nan_for_another_reason_is_scored_xcross(base_frames):
    # xCross reads no ball height. Its defined-state NaN here is score_differential: NaN when the caller supplies no
    # score lookup, as compute_xcross_attempt does without actions. The frame is complete and still scored.
    frame = base_frames[base_frames["frame_id"] == _PLANTED]
    feats = xc.extract_xcross_features(frame, gk_team_id=1, goal_x=0.0, carrier_player_id=21)
    assert np.isnan(float(feats["score_differential"].iloc[0]))  # the feature is NaN ...
    values, ours = _run("xcross", base_frames)
    assert np.isfinite(values.loc[_PLANTED])  # ... and the booster still scores the complete frame
    assert ours == []


@pytest.mark.parametrize("model", list(MODELS))
def test_a_player_row_without_velocity_keeps_the_value(model, base_frames):
    # Only the BALL's velocity is needed; a player row with a position and no velocity is not a
    # missing row. The velocity model keeps its value at that frame, with no counter.
    values, ours = _run(model, _no_velocity(23)(base_frames))
    assert np.isfinite(values.loc[_PLANTED])
    assert ours == []


@pytest.mark.parametrize("model", list(MODELS))
def test_the_attacking_keeper_absent_keeps_the_value(model, base_frames):
    # Only the DEFENDING team's keeper is needed (team 1 here). Team 2's keeper row is dropped at the planted frame;
    # the frame keeps its value, with no counter.
    frames = base_frames
    team2_keeper = ((frames["team_id"] == 2) & frames["is_goalkeeper"]).to_numpy()
    assert team2_keeper.any()  # non-vacuity: team 2 has a keeper row to drop
    planted = frames.loc[~(team2_keeper & (frames["frame_id"] == _PLANTED).to_numpy())].reset_index(drop=True)
    values, ours = _run(model, planted)
    assert np.isfinite(values.loc[_PLANTED])
    assert ours == []


@pytest.mark.parametrize("model", list(MODELS))
def test_a_named_velocity_model_on_frames_without_velocity_columns_is_nan_and_counted(model, base_frames, monkeypatch):
    # H1B-C-01: a caller who names the velocity model ("default") on frames with no vx/vy column gets NaN for every
    # frame, with one counter warning. Auto-select would serve position_only on these frames (the test below).
    from silly_kicks.tracking.schema import SPEED_SOURCE_UNAVAILABLE

    frames = base_frames.drop(columns=["vx", "vy"]).assign(speed=np.nan, speed_source=SPEED_SOURCE_UNAVAILABLE)
    values, ours = _run(model, frames, "default")
    assert len(values) == _N and np.isnan(values.to_numpy()).all()
    assert len(ours) == 1 and ours[0].split(": ", 1)[1].startswith(f"{_N}/{_N} ")
    # The other side: with the predicate disabled, the named velocity model made a value on the same frames.
    monkeypatch.setattr(xs, "_needed_row_missing", lambda *a, **k: False)
    monkeypatch.setattr(xc, "_needed_row_missing", lambda *a, **k: False)
    released, ours = _run(model, frames, "default")
    assert np.isfinite(released.to_numpy()).all()
    assert ours == []


@pytest.mark.parametrize("plant", list(BALL_PLANTS))
@pytest.mark.parametrize("model", list(MODELS))
def test_a_frame_with_no_ball_position_is_nan(model, plant, base_frames):
    # A frame with no ball position has no carrier for the ordinary reason, so no possession. It is not a frame
    # with a player row that has no position (ADR-143 point 7), so the counter does not count it.
    frames = BALL_PLANTS[plant](base_frames)
    poss = derive_team_in_possession(frames, infer_ball_carrier(frames))
    assert poss.loc[poss["frame_id"] == _PLANTED, "team_in_possession"].isna().all()  # precondition: no possession
    values, ours = _run(model, frames)
    assert np.isnan(values.get(_PLANTED, np.nan))
    assert ours == []


def _attacker_at_infinity(frames: pd.DataFrame) -> pd.DataFrame:
    out = frames.copy()
    out.loc[_row(out, frame=_PLANTED, player=23), "x"] = np.inf  # a value, not a missing one, as the carrier reads it
    return out


NO_POSSESSION_PLANTS = {
    "ball_without_velocity": PLANTS["ball_without_velocity"],
    "attacker_at_inf": _attacker_at_infinity,
}


@pytest.mark.parametrize("plant", list(NO_POSSESSION_PLANTS))
@pytest.mark.parametrize("model", list(MODELS))
def test_a_frame_with_no_possession_for_another_reason_is_not_counted(model, plant, base_frames, monkeypatch):
    # A frame with no possession is counted only for a player row with no position, read as the carrier reads it
    # (a missing value; an infinite x is a value). The plant changes one row and removes the frame's possession.
    frames = NO_POSSESSION_PLANTS[plant](base_frames)
    one = frames[frames["frame_id"] == _PLANTED].reset_index(drop=True)
    assert xs._needed_row_missing(one, gk_team_id=1, needs_ball_velocity=True)  # non-vacuity: a needed row is missing
    for module in (xs, xc):

        def no_possession_at_planted(f, c, _real=module.derive_team_in_possession):
            out = _real(f, c)
            out.loc[out["frame_id"] == _PLANTED, "team_in_possession"] = np.nan
            return out

        monkeypatch.setattr(module, "derive_team_in_possession", no_possession_at_planted)
    values, ours = _run(model, frames)
    assert np.isnan(values.get(_PLANTED, np.nan))
    assert ours == []


def test_the_predicate_names_each_missing_row(base_frames):
    frame = base_frames[base_frames["frame_id"] == 0].reset_index(drop=True)
    assert not xs._needed_row_missing(frame, gk_team_id=1, needs_ball_velocity=True)
    for plant in (*PLANTS.values(), *BALL_PLANTS.values()):
        one = plant(base_frames)
        one = one[one["frame_id"] == _PLANTED].reset_index(drop=True)
        assert xs._needed_row_missing(one, gk_team_id=1, needs_ball_velocity=True)
    assert xs._needed_row_missing(frame, gk_team_id=2, needs_ball_velocity=True) is False  # team 2's keeper is there
    no_team2_keeper = frame[~((frame["team_id"] == 2) & frame["is_goalkeeper"])]
    assert xs._needed_row_missing(no_team2_keeper, gk_team_id=2, needs_ball_velocity=True)
    # A model that reads no velocity (position_only) does not need the ball's velocity, nor a vx/vy column.
    one = PLANTS["ball_without_velocity"](base_frames)
    one = one[one["frame_id"] == _PLANTED].reset_index(drop=True)
    assert not xs._needed_row_missing(one, gk_team_id=1, needs_ball_velocity=False)
    assert not xs._needed_row_missing(frame.drop(columns=["vx", "vy"]), gk_team_id=1, needs_ball_velocity=False)
    assert xs._needed_row_missing(frame.drop(columns=["vx", "vy"]), gk_team_id=1, needs_ball_velocity=True)


@pytest.mark.parametrize("model", list(MODELS))
def test_declared_velocity_unavailable_is_scored_by_the_position_only_variant(model, base_frames):
    # The SB360 freeze-frame shape (ADR-054/063): no vx/vy, every row speed_source="unavailable". The position_only
    # variant reads no velocity, so the frames are complete and scored; the counter is not raised.
    from silly_kicks.tracking.schema import SPEED_SOURCE_UNAVAILABLE

    frames = base_frames.drop(columns=["vx", "vy"]).assign(speed=np.nan, speed_source=SPEED_SOURCE_UNAVAILABLE)
    values, ours = _run(model, frames)
    assert len(values) == _N and np.isfinite(values.to_numpy()).all()
    assert ours == []


@pytest.mark.parametrize("plant", list(PLANTS))
@pytest.mark.parametrize("model", list(MODELS))
def test_a_frame_with_a_needed_row_missing_is_nan_and_counted(model, plant, base_frames):
    base, _ = _run(model, base_frames)
    values, ours = _run(model, PLANTS[plant](base_frames))
    assert np.isnan(values.get(_PLANTED, np.nan))
    others = [f for f in range(_N) if f != _PLANTED]
    np.testing.assert_array_equal(values.loc[others].to_numpy(), base.loc[others].to_numpy())
    assert len(ours) == 1 and ours[0].split(": ", 1)[1].startswith(f"1/{_N} ")


@pytest.mark.parametrize("model", list(MODELS))
def test_the_released_booster_made_a_value_for_a_blank_keeper(model, base_frames, monkeypatch):
    # The other side: with the predicate disabled, the booster's missing branch gives a number (the made value).
    # A blank keeper also gives the frame no carrier, so no possession (ADR-143 point 7); the carrier of the complete
    # frames is served, so the booster is reached. The plant blanks a position and keeps every row in place.
    monkeypatch.setattr(xs, "_needed_row_missing", lambda *a, **k: False)
    monkeypatch.setattr(xc, "_needed_row_missing", lambda *a, **k: False)
    for module in (xs, xc):
        monkeypatch.setattr(
            module, "infer_ball_carrier", lambda _f, _real=module.infer_ball_carrier, **k: _real(base_frames, **k)
        )
    values, ours = _run(model, PLANTS["keeper_without_position"](base_frames))
    assert np.isfinite(values.get(_PLANTED, np.nan))
    assert ours == []


@pytest.mark.parametrize("model", list(MODELS))
def test_the_counter_warning_names_the_callers_line(model):
    # B H1B-4: the one counter warning names the caller's line on the compute_* path and on the add_* path alike
    # (add_* calls compute_* through the nan_safe_enrichment wrapper, so a fixed stacklevel names a library line).
    from tests.tracking.test_xshot_occurrence import _actions_and_frames_for_add

    actions, frames = _actions_and_frames_for_add()
    no_keeper = frames.loc[(frames["player_id"] != 10).to_numpy()].reset_index(drop=True)  # no defending keeper
    add = xs.add_xshot_occurrence if model == "xshot" else xc.add_xcross_attempt
    fn, name = MODELS[model]
    for call in (lambda: add(actions, no_keeper, home_team_id=1), lambda: fn(no_keeper)):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            call()
        ours = [w for w in rec if str(w.message).startswith(f"{name}: ") and "ADR-143" in str(w.message)]
        assert len(ours) == 1
        assert ours[0].filename == __file__
