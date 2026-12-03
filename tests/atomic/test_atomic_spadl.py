import pandas as pd
import pytest

import silly_kicks.atomic.spadl.config as atomicconfig
import silly_kicks.spadl.config as spadlcfg
from silly_kicks.atomic.spadl.base import convert_to_atomic


def test_blocked_shot_produces_out() -> None:
    """Bug #831: Blocked/saved shots must produce an atomic 'out' action."""
    actions = pd.DataFrame(
        {
            "game_id": [1, 1],
            "original_event_id": [100, 101],
            "period_id": [1, 1],
            "action_id": [0, 1],
            "time_seconds": [10.0, 11.0],
            "team_id": [1, 2],
            "player_id": [101, 201],
            "start_x": [90.0, 10.0],
            "start_y": [34.0, 34.0],
            "end_x": [100.0, 15.0],
            "end_y": [34.0, 34.0],
            "type_id": [spadlcfg.actiontype_id["shot"], spadlcfg.actiontype_id["keeper_save"]],
            "result_id": [spadlcfg.result_id["fail"], spadlcfg.result_id["success"]],
            "bodypart_id": [spadlcfg.bodypart_id["foot"], spadlcfg.bodypart_id["foot"]],
        }
    )
    atomic = convert_to_atomic(actions)
    out_id = atomicconfig.actiontype_id["out"]
    assert out_id in atomic["type_id"].values, "Blocked shots must produce an 'out' atomic action"


def test_interception_is_not_duplicated() -> None:
    """TF-51 Item 4 prereq: 'interception' is inherited from std (idx 10), never re-appended.

    The duplicate append made the reverse dict resolve interception->24, silently shadowing the
    std interception events (idx 10) that convert_to_atomic keeps unremapped.
    """
    assert atomicconfig.actiontypes.count("interception") == 1
    assert atomicconfig.actiontype_id["interception"] == 10
    assert len(atomicconfig.actiontypes) == 32


def test_tail_ids_after_dedup() -> None:
    """The atomic-only tail renumbers down by one once the duplicate interception is removed."""
    expected = {
        "receival": 23,
        "out": 24,
        "offside": 25,
        "goal": 26,
        "owngoal": 27,
        "yellow_card": 28,
        "red_card": 29,
        "corner": 30,
        "freekick": 31,
    }
    for name, idx in expected.items():
        assert atomicconfig.actiontype_id[name] == idx


@pytest.mark.parametrize("next_time", [30.0, 20.0, float("nan")], ids=["later", "equal", "nan"])
@pytest.mark.parametrize(
    "own_goal_type",
    "pass cross throw_in freekick_short freekick_crossed corner_crossed corner_short clearance goalkick".split(),
)
def test_a_pass_like_own_goal_is_followed_by_its_owngoal_atom(own_goal_type, next_time) -> None:
    """The ball ends in the net, so no receival or interception sits between the action and its own goal."""
    t, r = spadlcfg.actiontype_id, spadlcfg.result_id
    cols = {"game_id": 1, "period_id": 1, "start_y": 34.0, "end_y": 34.0, "bodypart_id": 0}
    actions = pd.DataFrame(
        {**cols, "original_event_id": ["0", "1"], "action_id": [0, 1], "time_seconds": [20.0, next_time]}
        | {"team_id": [6, 5], "player_id": [20, 11], "start_x": [10.0, 52.5], "end_x": [0.0, 60.0]}
        | {"type_id": [t[own_goal_type], t["pass"]], "result_id": [r["owngoal"], r["success"]]}
    )
    assert atomicconfig.actiontypes[convert_to_atomic(actions)["type_id"].iloc[1]] == "owngoal"


@pytest.mark.parametrize("col", ["game_id", "team_id", "player_id"])
@pytest.mark.parametrize(
    ("kind", "dtype"), [(str, None), (str, "string"), (str, "category"), (int, "Int64"), (int, "category")]
)
def test_an_atomic_id_keeps_its_input_dtype(spadl_actions: pd.DataFrame, col, kind, dtype) -> None:
    """An id keeps its dtype, a category that no row holds too; a missing id stays missing (A6; None infers `str`)."""
    ids = [kind(v) if i % 7 and i != 88 else None for i, v in enumerate(spadl_actions[col])]  # 88: pass, then goalkick
    actions = spadl_actions.assign(**{col: pd.Series(ids, index=spadl_actions.index, dtype=dtype)})
    actions[col] = actions[col].cat.add_categories([kind(0)]) if dtype == "category" else actions[col]
    out = convert_to_atomic(actions)[col]
    assert out.dtype == actions[col].dtype and out.isna().any() and not out.astype(object).eq("nan").any()
    ref = spadl_actions.assign(**{col: pd.Series(ids, index=spadl_actions.index, dtype=object)})  # the object run
    assert convert_to_atomic(actions)["type_id"].tolist() == convert_to_atomic(ref)["type_id"].tolist()  # ADR-019


@pytest.mark.parametrize("labels", [range(5000, 5400), [str(i) for i in range(400)], range(399, -1, -1)])
def test_an_atomic_row_is_read_by_position_not_label(spadl_actions: pd.DataFrame, labels) -> None:
    pd.testing.assert_frame_equal(convert_to_atomic(spadl_actions.set_axis(labels)), convert_to_atomic(spadl_actions))
