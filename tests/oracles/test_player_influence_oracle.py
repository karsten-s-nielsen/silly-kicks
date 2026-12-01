"""Oracle of the player-influence family (refit spec 5.8b and 9): ``compute_player_influence`` without its two
``iterrows`` passes equals the reference on the SkillCorner, Gradient Sports and Sportec fixture frames, bit for bit:
the same player keys in the same order and of the same Python type, the same values (NaN-equal), for both teams,
both directions and every player-id dtype; and the family's ``run_tracking_features`` output equals the reference run.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import _player_influence
from silly_kicks.tracking._player_influence import compute_player_influence
from tests.oracles._family_run import (
    PROVIDERS,
    assert_family_equals_reference_run,
    fitted_xt,
    has_value,
    provider_inputs,
)
from tests.oracles._reference.player_influence import compute_player_influence_reference


def _id_variants(frames: pd.DataFrame):
    yield "native", frames
    yield "str", frames.assign(player_id=frames["player_id"].map(lambda v: None if pd.isna(v) else f"p{v}"))
    if pd.api.types.is_numeric_dtype(frames["player_id"]):  # Sportec's ids are strings
        yield "float64", frames.assign(player_id=frames["player_id"].astype("float64"))


def _same(a: dict, b: dict) -> bool:
    if [(type(k), k) for k in a] != [(type(k), k) for k in b]:
        return False
    for k in a:
        for field in ("off_ball_xt", "reachable_area_m2"):
            x, y = getattr(a[k], field), getattr(b[k], field)
            if not (x == y or (math.isnan(x) and math.isnan(y))) or type(x) is not type(y):
                return False
    return True


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_influence_equals_the_reference_on_fixture_frames(provider):
    _actions, frames = provider_inputs(provider)
    xt = fitted_xt()
    checked = 0
    for name, variant in _id_variants(frames):
        groups = list(variant.groupby(["period_id", "frame_id"], sort=True))
        for _key, frame in groups[:: max(1, len(groups) // 12)]:
            teams = frame.loc[~frame["is_ball"].astype(bool), "team_id"].dropna().unique()
            for team in teams:
                for rtl in (False, True):
                    kw = dict(attacking_team_id=team, attacks_rtl=rtl)
                    old = compute_player_influence_reference(frame, xt, **kw)
                    new = compute_player_influence(frame, xt, **kw)
                    assert _same(old, new), (provider, name, team, rtl)
                    checked += len(new)
    assert checked > 0  # non-vacuous


def test_a_frame_without_outfield_players_gives_an_empty_map():
    _actions, frames = provider_inputs("skillcorner")
    frame = next(iter(frames.groupby(["period_id", "frame_id"])))[1]
    only_ball = frame[frame["is_ball"].astype(bool)]
    team = frame["team_id"].dropna().iloc[0]
    kw = dict(attacking_team_id=team, attacks_rtl=False)
    assert compute_player_influence_reference(only_ball, fitted_xt(), **kw) == {}
    assert compute_player_influence(only_ball, fitted_xt(), **kw) == {}


def test_the_influence_reads_no_row_series(monkeypatch):
    _actions, frames = provider_inputs("skillcorner")
    frame = next(iter(frames.groupby(["period_id", "frame_id"])))[1]
    team = frame.loc[~frame["is_ball"].astype(bool), "team_id"].dropna().iloc[0]

    def refuse(self):
        raise AssertionError("compute_player_influence built a Series per row")

    monkeypatch.setattr(pd.DataFrame, "iterrows", refuse)
    assert compute_player_influence(frame, fitted_xt(), attacking_team_id=team, attacks_rtl=False)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_player_influence_family_equals_the_reference_run(provider, monkeypatch):
    out = assert_family_equals_reference_run(
        monkeypatch,
        provider_inputs(provider),
        "add_player_influence",
        [(_player_influence, "compute_player_influence", compute_player_influence_reference)],
        value_column="off_ball_xt_diff",
    )
    assert has_value(out, "off_ball_xt_diff")


def test_the_oracle_has_teeth():
    _actions, frames = provider_inputs("skillcorner")
    frame = next(iter(frames.groupby(["period_id", "frame_id"])))[1]
    team = frame.loc[~frame["is_ball"].astype(bool), "team_id"].dropna().iloc[0]
    kw = dict(attacking_team_id=team, attacks_rtl=False)
    new = compute_player_influence(frame, fitted_xt(), **kw)
    key = next(iter(new))
    new[key] = _player_influence.PlayerInfluence(
        off_ball_xt=float(np.nextafter(new[key].off_ball_xt, np.inf)), reachable_area_m2=new[key].reachable_area_m2
    )
    assert not _same(compute_player_influence_reference(frame, fitted_xt(), **kw), new)
