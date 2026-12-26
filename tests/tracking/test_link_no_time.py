"""The count of candidate frames of an action whose time is not known (ADR-141): it is missing, because no frame was
searched for it. A 0 says that the search found none."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from silly_kicks.tracking.utils import link_actions_to_frames, link_actions_to_frames_elastic
from tests._prod_fixtures import make_single_game_inputs
from tests.tracking.test_elastic_linker_contract import _alignable


def _counts(link, actions: pd.DataFrame, frames: pd.DataFrame) -> pd.Series:
    """The count of each action, by its row."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the low-coverage warning is not the subject here
        pointers, _ = link(actions, frames)
    return pointers.set_index("action_row")["n_candidate_frames"].sort_index()


@pytest.mark.parametrize("why", ["no time", "a limit"])
def test_the_time_linker_gives_no_count_to_an_action_with_no_measured_time(why):
    actions, frames = make_single_game_inputs()
    complete = _counts(link_actions_to_frames, actions, frames)
    assert complete.dtype == "int64" and complete.iloc[1] > 0  # non-vacuous
    r = pd.Series(range(len(actions)), index=actions.index) == 1
    if why == "no time":
        changed = actions.assign(time_seconds=actions["time_seconds"].mask(r))
    else:
        changed = actions.assign(time_source=pd.Series("event", index=actions.index).mask(r, "reception"))
    got = _counts(link_actions_to_frames, changed, frames)
    assert got.dtype == "Int64" and pd.isna(got.iloc[1])
    assert got.drop(index=1).tolist() == complete.drop(index=1).tolist()


def test_an_action_with_a_time_and_no_frame_near_it_counts_none():
    actions, frames = make_single_game_inputs()
    far = actions["time_seconds"].where(actions.index != actions.index[1], frames["time_seconds"].max() + 60.0)
    got = _counts(link_actions_to_frames, actions.assign(time_seconds=far), frames)
    assert got.dtype == "int64" and got.iloc[1] == 0


@pytest.mark.parametrize("player", ["p1_1", None])
def test_the_elastic_linker_gives_no_count_to_an_action_with_no_time(player):
    frames, actions = _alignable()
    r = actions.index == 1
    named = actions.assign(player_id=actions["player_id"].mask(r, player))
    complete = _counts(link_actions_to_frames_elastic, named, frames)
    assert complete.dtype == "int64"
    untimed = named.assign(time_seconds=actions["time_seconds"].mask(r))
    got = _counts(link_actions_to_frames_elastic, untimed, frames)
    assert got.dtype == "Int64" and pd.isna(got.iloc[1])
    assert got.drop(index=1).tolist() == complete.drop(index=1).tolist()


def test_the_elastic_linker_searches_at_a_time_that_is_a_limit():
    """Its count is about the frames that hold the player, so an action with no player has 0 (the owner's ruling)."""
    frames, actions = _alignable()
    r = actions.index == 1
    limit = actions.assign(time_source=pd.Series("event", index=actions.index).mask(r, "reception"))
    counts = _counts(link_actions_to_frames_elastic, limit, frames)
    assert counts.dtype == "int64" and counts.iloc[1] > 0
    no_player = limit.assign(player_id=limit["player_id"].mask(r))
    counts = _counts(link_actions_to_frames_elastic, no_player, frames)
    assert counts.dtype == "int64" and counts.iloc[1] == 0
