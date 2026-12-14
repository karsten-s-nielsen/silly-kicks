"""ADR-143: a frame-level DAS needs the position and the velocity of each player that the kernel places.

The pack reasons ``PLAYER_POSITION_MISSING`` / ``PLAYER_VELOCITY_MISSING`` name such a frame non-scoreable
before either engine runs; the backstop ``NORMALISATION_UNDEFINED`` names a frame whose per-angle
normalisation maximum is not a positive finite number. Each test runs on both engines. "Placed" is the
kernel's own set: the excluded passer (``exclude_passer``) and an offside attacker (``respect_offside``)
are not placed, so a missing velocity on them does not make the frame non-scoreable.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import _das_engine
from silly_kicks.tracking._das_engine import _simulate_chunk, compute_das, placed_player_reasons
from silly_kicks.tracking._das_pack import Reason, pack_frames
from silly_kicks.tracking._das_params import DAS_PARAMS, PassSimParams, simulation_grids
from silly_kicks.tracking.schema import SPEED_SOURCE_UNAVAILABLE
from tests.tracking._das_helpers import single_frame
from tests.tracking.test_das import _das_actions, _keeper_frames, _links

Engine = Literal["numpy", "numba"]
ENGINES: list[Engine] = ["numpy", "numba"]
_REPO = Path(__file__).resolve().parents[2]


def _score(frames: pd.DataFrame, engine: Engine, params: PassSimParams = DAS_PARAMS):
    return compute_das(pack_frames(frames, attacking_direction_col="dir"), params, engine=engine)


def _player(frames: pd.DataFrame, pid: int) -> np.ndarray:
    return (frames["player_id"] == pid).fillna(False).to_numpy(dtype=bool)


def _set(frames: pd.DataFrame, pid: int, **cols: float) -> pd.DataFrame:
    out = frames.copy()
    m = _player(out, pid)
    assert m.sum() == 1, f"player {pid} must have exactly one row"
    for col, val in cols.items():
        out.loc[m, col] = val
    return out


def _assert_unscoreable(res, reason: Reason) -> None:
    assert (res.reason == reason).all(), res.reason
    assert np.isnan(res.team_as).all() and np.isnan(res.team_das).all()
    assert np.isnan(res.player_as).all() and np.isnan(res.player_das).all()


def _assert_scored(res) -> None:
    assert (res.reason == Reason.OK).all(), res.reason
    assert np.isfinite(res.team_as).all() and np.isfinite(res.team_das).all()


def _defenders_deep(frames: pd.DataFrame) -> pd.DataFrame:
    """Every team-2 (defending) player at x <= 90, so an attacker at x = 100 is offside on both engines."""
    out = frames.copy()
    m = (out["team_id"] == 2).fillna(False).to_numpy(dtype=bool)
    out.loc[m, "x"] = np.minimum(out.loc[m, "x"].to_numpy(dtype=float), 90.0)
    return out


def _passer_only() -> pd.DataFrame:
    """One player, the carrier, and no defender: with ``exclude_passer`` nobody is placed, so ``num_max`` is 0."""
    return single_frame(n1=1, n2=0, carrier=100)


_EXCLUDE_PASSER = dataclasses.replace(DAS_PARAMS, exclude_passer=True)
_NO_OFFSIDE = dataclasses.replace(DAS_PARAMS, respect_offside=False)
# Two angles (0 and pi), a ball faster than any player and a step-like sigmoid (|b1| huge): the angle that
# points at the one player has a positive maximum, the opposite angle has a maximum of exactly 0.
_TWO_ANGLES = dataclasses.replace(
    DAS_PARAMS, n_angles=2, b1=-1e20, v0_min=20.0, v0_max=30.0, n_v0=3, respect_offside=False
)


def _one_live_one_dead() -> pd.DataFrame:
    f = single_frame(n1=1, n2=0, carrier=999)
    return _set(f, 100, x=56.0, y=34.0, vx=0.0, vy=0.0)  # 3.5 m in front of the ball (52.5, 34)


# --- the velocity reason ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
def test_each_player_without_velocity_is_unscoreable(engine):
    f = single_frame()
    players = ~f["is_ball"].to_numpy(dtype=bool)
    f.loc[players, ["vx", "vy"]] = np.nan
    _assert_unscoreable(_score(f, engine), Reason.PLAYER_VELOCITY_MISSING)  # the numba engine no longer raises


@pytest.mark.parametrize("engine", ENGINES)
def test_one_defender_without_velocity_is_unscoreable(engine):
    """The Gradient Sports shape: one player row with a position and no velocity."""
    _assert_scored(_score(single_frame(), engine))  # the same frame, complete, is scored
    _assert_unscoreable(_score(_set(single_frame(), 205, vx=np.nan), engine), Reason.PLAYER_VELOCITY_MISSING)


@pytest.mark.parametrize("engine", ENGINES)
def test_one_non_excluded_player_row_without_velocity_is_unscoreable(engine):
    """B's condition: a frame with one non-excluded player row that has no velocity, on both engines."""
    f = _set(single_frame(), 103, x=30.0, y=34.0)  # an attacker behind the ball: not offside, not the passer
    _assert_scored(_score(f, engine))
    _assert_unscoreable(_score(_set(f, 103, vy=np.nan), engine), Reason.PLAYER_VELOCITY_MISSING)


@pytest.mark.parametrize("engine", ENGINES)
def test_excluded_passer_without_velocity_is_still_scored(engine):
    f = _set(single_frame(carrier=100), 100, vx=np.nan, vy=np.nan)
    _assert_scored(_score(f, engine, _EXCLUDE_PASSER))  # not placed: the frame is scored
    _assert_unscoreable(_score(f, engine), Reason.PLAYER_VELOCITY_MISSING)  # placed when not excluded


@pytest.mark.parametrize("engine", ENGINES)
def test_offside_attacker_without_velocity_is_still_scored(engine):
    f = _set(_defenders_deep(single_frame()), 104, x=100.0, y=34.0, vx=np.nan, vy=np.nan)
    _assert_scored(_score(f, engine))  # offside: not placed
    _assert_unscoreable(_score(f, engine, _NO_OFFSIDE), Reason.PLAYER_VELOCITY_MISSING)  # placed without offside


@pytest.mark.parametrize("engine", ENGINES)
def test_velocity_unavailable_by_design_keeps_its_released_path(engine):
    f = _set(single_frame(), 205, vx=np.nan, vy=np.nan).assign(speed_source=SPEED_SOURCE_UNAVAILABLE)
    packed = pack_frames(f, attacking_direction_col="dir")
    assert packed.velocity_unavailable_by_design
    assert (placed_player_reasons(packed, DAS_PARAMS).reason == Reason.OK).all()
    _assert_scored(_score(f, engine))


# --- the position reason ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
def test_one_player_without_position_is_unscoreable(engine):
    f = _set(single_frame(), 205, x=np.nan, y=np.nan)
    _assert_unscoreable(_score(f, engine), Reason.PLAYER_POSITION_MISSING)
    # The position reason comes first when both are present in one frame.
    _assert_unscoreable(_score(_set(f, 206, vx=np.nan), engine), Reason.PLAYER_POSITION_MISSING)


# --- the backstop ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
def test_finite_num_max_equal_to_zero_is_unscoreable(engine):
    packed = pack_frames(_passer_only(), attacking_direction_col="dir")
    assert (placed_player_reasons(packed, _EXCLUDE_PASSER).reason == Reason.OK).all()  # the reasons pass it
    _assert_unscoreable(compute_das(packed, _EXCLUDE_PASSER, engine=engine), Reason.NORMALISATION_UNDEFINED)


def test_two_angle_frame_has_one_live_and_one_dead_angle():
    """Precondition of the next test: the frame really has one angle with a positive maximum and one with 0."""
    params = dataclasses.replace(_TWO_ANGLES, normalize=False)
    packed = pack_frames(_one_live_one_dead(), attacking_direction_col="dir")
    _apd, ppd, *_ = _simulate_chunk(packed, params, simulation_grids(params), np.array([0]))
    num_max = np.max(ppd * params.radial_gridsize, axis=(1, 3))[0]
    assert sorted(num_max > 0.0) == [False, True], num_max


@pytest.mark.parametrize("engine", ENGINES)
def test_one_live_and_one_dead_angle_is_unscoreable(engine):
    """A's frame: the live angle's value is not kept."""
    _assert_unscoreable(_score(_one_live_one_dead(), engine, _TWO_ANGLES), Reason.NORMALISATION_UNDEFINED)


# --- the engines agree ---------------------------------------------------------------------------------------------


def _mixed() -> tuple[pd.DataFrame, PassSimParams]:
    parts = [
        single_frame(frame=0),
        _set(single_frame(frame=1), 205, vx=np.nan),
        _set(single_frame(frame=2), 205, x=np.nan, y=np.nan),
        _set(_defenders_deep(single_frame(frame=3)), 104, x=100.0, y=34.0, vx=np.nan, vy=np.nan),
        _set(single_frame(frame=4, seed=4), 103, x=30.0, y=34.0, vy=np.nan),
    ]
    return pd.concat(parts, ignore_index=True), DAS_PARAMS


def test_engines_agree_on_every_reason():
    frames, params = _mixed()
    a, b = _score(frames, "numpy", params), _score(frames, "numba", params)
    assert a.reason.tolist() == [0, 8, 7, 0, 8]
    assert np.array_equal(a.reason, b.reason)
    for col in ("team_as", "team_das", "player_as", "player_das"):
        x, y = getattr(a, col), getattr(b, col)
        assert np.array_equal(np.isnan(x), np.isnan(y)), col
        np.testing.assert_allclose(x[~np.isnan(x)], y[~np.isnan(y)], rtol=1e-10, atol=1e-10)
    for engine in ENGINES:  # the backstop frames agree too
        r = _score(_one_live_one_dead(), engine, _TWO_ANGLES)
        assert r.reason.tolist() == [Reason.NORMALISATION_UNDEFINED]


# --- one-site mutants: each reason and each guard is the only thing that names its frame -------------------------


@pytest.mark.parametrize("engine", ENGINES)
def test_mutant_without_the_velocity_reason_scores_the_frame(engine, monkeypatch):
    f = _set(single_frame(), 205, vx=np.nan)
    monkeypatch.setattr(_das_engine, "_velocity_missing", lambda packed: np.zeros(len(packed.px), dtype=bool))
    _assert_scored(_score(f, engine))  # a number made with a player whose velocity is missing


@pytest.mark.parametrize("engine", ENGINES)
def test_mutant_without_the_position_reason_scores_the_frame(engine, monkeypatch):
    f = _set(single_frame(), 205, x=np.nan, y=np.nan)
    monkeypatch.setattr(_das_engine, "_position_missing", lambda packed: np.zeros(len(packed.px), dtype=bool))
    _assert_scored(_score(f, engine))


def test_mutant_without_the_numpy_backstop_leaves_the_frame_ok(monkeypatch):
    monkeypatch.setattr(_das_engine, "_normaliser_undefined", lambda num_max: np.zeros(len(num_max), dtype=bool))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = _score(_passer_only(), "numpy", _EXCLUDE_PASSER)
    assert (res.reason == Reason.OK).all()  # the frame is no longer named


_NUMBA_MUTANT = """
import sys, warnings
import numpy as np
sys.path.insert(0, {repo!r})
import dataclasses
from silly_kicks.tracking import _das_numba
from silly_kicks.tracking._das_engine import compute_das
from silly_kicks.tracking._das_pack import pack_frames
from silly_kicks.tracking._das_params import DAS_PARAMS
from tests.tracking._das_helpers import single_frame
if {mutate}:
    _das_numba._normaliser_defined = lambda v: True
p = dataclasses.replace(DAS_PARAMS, exclude_passer=True)
packed = pack_frames(single_frame(n1=1, n2=0, carrier=100), attacking_direction_col="dir")
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    print(int(compute_das(packed, p, engine="numba").reason[0]))
"""


@pytest.mark.parametrize(("mutate", "expected"), [(False, Reason.NORMALISATION_UNDEFINED), (True, Reason.OK)])
def test_mutant_without_the_numba_backstop_leaves_the_frame_ok(mutate, expected):
    """The kernel runs as Python (NUMBA_DISABLE_JIT=1) so its one guard site can be patched."""
    env = {**os.environ, "NUMBA_DISABLE_JIT": "1"}
    env.pop("SILLY_KICKS_DAS_FORCE_NUMPY", None)
    code = _NUMBA_MUTANT.format(repo=str(_REPO), mutate=mutate)
    out = subprocess.run(  # noqa: S603 -- fixed argv, sys.executable
        [sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env, cwd=_REPO
    )
    assert int(out.stdout.strip().splitlines()[-1]) == expected


# --- the public functions ----------------------------------------------------------------------------------------


def _keeper_frames_with_gap() -> pd.DataFrame:
    """Two frames; in frame 2 one away player has a position and no velocity."""
    f = _keeper_frames((1, 2))
    m = (f["player_id"] == "A3").to_numpy() & (f["frame_id"] == 2).to_numpy()
    f.loc[m, "vx"] = np.nan
    return f


def test_public_functions_give_nan_on_the_frame_and_keep_the_other():
    from silly_kicks.tracking import add_das
    from silly_kicks.tracking._das import get_das, get_individual_das
    from silly_kicks.tracking.features import das_at_action

    frames = _keeper_frames_with_gap()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        team = get_das(frames)
        ind = get_individual_das(frames)
        actions = _das_actions([(1, "Home"), (2, "Home")])
        links = _links([(1, 1), (2, 2)])
        added = add_das(actions, frames, links=links)
        at = das_at_action(actions, frames, links=links)

    f1, f2 = (team["frame_id"] == 1).to_numpy(), (team["frame_id"] == 2).to_numpy()
    assert np.isfinite(team.loc[f1, "DAS"]).all() and team.loc[f2, ["AS", "DAS"]].isna().all().all()
    players = ~ind["is_ball"].to_numpy(dtype=bool)
    assert np.isfinite(ind.loc[f1 & players, "DAS"]).all()
    assert ind.loc[f2, ["AS", "DAS"]].isna().all().all()
    assert added["das_source"].tolist() == ["computed", "unscoreable_frame"]
    assert np.isfinite(added["das_team"].iloc[0]) and np.isnan(added["das_team"].iloc[1])
    at_values = np.asarray(at, dtype=float).ravel()
    assert np.isfinite(at_values[0]) and np.isnan(at_values[1])
