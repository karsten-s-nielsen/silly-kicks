"""Both readers of a frame convention refuse a table whose labels contradict it, and name what fits (ADR-146)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from silly_kicks.gk_decision import GkDecisionParams, ReconstructedOptionSet
from silly_kicks.territorial_defense._compute import compute_territorial_defense
from tests.territorial_defense._fixtures import make_e2e_fixture, make_fitted_xt


def _option_set(actions: pd.DataFrame, frames: pd.DataFrame, **kwargs) -> object:
    return ReconstructedOptionSet(actions, frames, xpass=None, params=GkDecisionParams(), keeper_ids=["99"], **kwargs)


def _territorial(actions: pd.DataFrame, frames: pd.DataFrame, **kwargs) -> object:
    return compute_territorial_defense(actions, frames, xt=make_fitted_xt(), **kwargs)


def _labelled(frames: pd.DataFrame, *, one_direction: bool) -> pd.DataFrame:
    team = frames["team_id"].where(~frames["is_ball"].astype(bool))
    first = team.eq(team.dropna().iloc[0]).fillna(False).to_numpy(dtype=bool)
    label = pd.Series(np.where(first | one_direction, "ltr", "rtl"), index=frames.index, dtype=object)
    return frames.assign(team_attacking_direction=label.where(team.notna()))


@pytest.mark.parametrize("read", [_option_set, _territorial])
@pytest.mark.parametrize(
    ("one_direction", "named", "fits"),
    [(True, "match_ltr", "per_action_ltr"), (False, "per_action_ltr", "match_ltr"), (True, None, "per_action_ltr")],
)
def test_frames_of_the_other_convention_are_refused_by_name(
    read: Callable[..., object], one_direction: bool, named: str | None, fits: str
) -> None:
    actions, frames = make_e2e_fixture()
    frames = _labelled(frames, one_direction=one_direction)
    asked = {} if named is None else {"frame_convention": named}  # no name: the default, `match_ltr`
    with pytest.raises(ValueError, match=rf"in period\(s\) \[1\.0\].*Pass frame_convention='{fits}'"):
        read(actions, frames, **asked)
    read(actions, frames, frame_convention=fits)


@pytest.mark.parametrize("read", [_option_set, _territorial])
def test_frames_with_no_label_pass_and_an_unknown_name_is_refused(read: Callable[..., object]) -> None:
    actions, frames = make_e2e_fixture()
    read(actions, frames.drop(columns="team_attacking_direction", errors="ignore"), frame_convention="per_action_ltr")
    with pytest.raises(ValueError, match="not in"):
        read(actions, frames, frame_convention="home_ltr")
