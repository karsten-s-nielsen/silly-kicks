"""The SPADL enrichers read ids by their key: a game spelled two ways is one game, a missing game matches nothing
and raises nothing, and ids above 2**53 stay apart (ADR-019, ADR-003)."""

from __future__ import annotations

import pandas as pd
import pytest

import silly_kicks.spadl.config as spadlconfig
from tests.spadl._id_spellings import _actions, _same, _two_spelled


# GK roles and distribution metrics: a game spelled two ways is one game
@pytest.mark.parametrize("name", ["add_gk_role", "add_gk_distribution_metrics"])
def test_gk_roles_treat_a_game_spelled_two_ways_as_one(name):
    from silly_kicks.spadl import utils

    fn = getattr(utils, name)
    a = _actions()
    _same(fn(_two_spelled(a, "game_id")), fn(a))


# possessions: a missing game is one group, not a raise
def test_add_possessions_gives_a_missing_game_its_own_possessions():
    from silly_kicks.spadl.utils import add_possessions

    a = _actions()
    a["game_id"] = a["game_id"].astype("Int64")
    miss = a.index[:5]
    a.loc[miss, "game_id"] = pd.NA
    out = add_possessions(a)
    na = out["game_id"].isna().to_numpy()
    # a missing game matches no game, not even another missing one: each of its rows starts its own possession
    assert out.loc[na, "possession_id"].tolist() == [0, 1, 2, 3, 4]
    # the present games are as they are without those rows
    ref = add_possessions(a.drop(index=miss))
    assert out.loc[~na, "possession_id"].tolist() == ref["possession_id"].tolist()


# next-touch receiver: a game spelled two ways is one game
def test_next_touch_receiver_treats_a_game_spelled_two_ways_as_one():
    from silly_kicks.spadl.utils import resolve_next_touch_receiver

    a = _actions()
    pd.testing.assert_series_equal(
        resolve_next_touch_receiver(_two_spelled(a, "game_id")).reset_index(drop=True),
        resolve_next_touch_receiver(a).reset_index(drop=True),
    )


# at add_gk_role: a keeper 2**53 and the next player 2**53 + 1 are two players, in every integer dtype
@pytest.mark.parametrize("name", ["add_gk_role", "add_gk_distribution_metrics"])
@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64"])
def test_gk_distribution_keeps_a_keeper_and_a_player_above_2_53_apart(dtype, name):
    from silly_kicks.spadl import utils

    a = _actions().reset_index(drop=True)
    keeper_types = {spadlconfig.actiontype_id[t] for t in ("keeper_save", "keeper_claim", "keeper_pick_up")}
    pid = a["player_id"].to_numpy()
    i = next(
        i
        for i in range(len(a) - 1)
        if a.at[i, "type_id"] in keeper_types and a.at[i + 1, "team_id"] == a.at[i, "team_id"] and pid[i + 1] != pid[i]
    )
    keeper, other = pid[i], pid[i + 1]
    ids = {keeper: 2**53, other: 2**53 + 1}
    small = {keeper: 1, other: 2}
    rest = {p: 1000 + n for n, p in enumerate(pd.unique(a["player_id"])) if p not in ids}
    big = a.assign(player_id=pd.array([ids.get(p, rest.get(p)) for p in pid], dtype=dtype))
    ref = a.assign(player_id=pd.array([small.get(p, rest.get(p)) for p in pid], dtype=dtype))
    fn = getattr(utils, name)
    back = {2**53: 1, 2**53 + 1: 2}
    got = fn(big).reset_index(drop=True)
    got["player_id"] = [None if pd.isna(v) else back.get(int(v), int(v)) for v in got["player_id"]]
    want = fn(ref).reset_index(drop=True)
    want["player_id"] = [None if pd.isna(v) else int(v) for v in want["player_id"]]
    pd.testing.assert_frame_equal(got, want, check_dtype=False)


# the missing-game rule at the atomic card fill: when the input holds a card, the rows of a missing game keep their
# possession ids, and a card row there takes the possession of the action before it
def test_atomic_possessions_fill_a_card_row_inside_a_missing_game():
    import silly_kicks.atomic.spadl.config as atomicconfig
    from silly_kicks.atomic.spadl.base import convert_to_atomic
    from silly_kicks.atomic.spadl.utils import add_possessions

    aa = convert_to_atomic(_actions()).reset_index(drop=True)
    aa["game_id"] = aa["game_id"].astype("Int64")
    cards = {atomicconfig.actiontype_id[t] for t in ("yellow_card", "red_card")}
    i = next(i for i in range(50, len(aa)) if aa.at[i, "type_id"] in cards and aa.at[i - 1, "type_id"] not in cards)
    aa.loc[:i, "game_id"] = pd.NA  # the opening rows up to the first card form one missing game
    out = add_possessions(aa)
    na = out[out["game_id"].isna()].reset_index(drop=True)
    card = na.index[na["type_id"].isin(cards)][-1]
    before = na.loc[: card - 1].loc[~na.loc[: card - 1, "type_id"].isin(cards), "possession_id"].iloc[-1]
    assert before > 0  # non-vacuity: a fill to 0 cannot pass by chance
    assert na.at[card, "possession_id"] == before


# team ids above 2**53 with one missing team stay apart
@pytest.mark.parametrize("dtype", ["Int64", "UInt64"])
@pytest.mark.parametrize(
    "name",
    ["add_possessions", "add_pre_shot_gk_context", "atomic.add_possessions", "atomic.add_pre_shot_gk_context"],
)
def test_team_ids_above_2_53_with_a_missing_team_stay_apart(name, dtype):
    import importlib

    from silly_kicks.atomic.spadl.base import convert_to_atomic

    atomic = name.startswith("atomic.")
    fn = getattr(
        importlib.import_module("silly_kicks.atomic.spadl.utils" if atomic else "silly_kicks.spadl.utils"),
        name.removeprefix("atomic."),
    )
    a = convert_to_atomic(_actions()) if atomic else _actions()
    a = a.reset_index(drop=True)
    teams = {t: i for i, t in enumerate(pd.unique(a["team_id"]))}

    def spelled(base):
        vals = [base + teams[t] for t in a["team_id"]]
        vals[7] = None
        return a.assign(team_id=pd.array(vals, dtype=dtype))

    def offsets(out, base):
        return [None if pd.isna(v) else int(v) - base for v in out["team_id"]]

    got, want = fn(spelled(2**53)).reset_index(drop=True), fn(spelled(1000)).reset_index(drop=True)
    assert offsets(got, 2**53) == offsets(want, 1000)
    pd.testing.assert_frame_equal(got.drop(columns="team_id"), want.drop(columns="team_id"))
