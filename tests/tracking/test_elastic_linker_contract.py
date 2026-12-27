"""Contract tests for link_actions_to_frames_elastic (the ELASTIC-NW alternative linker).

Pins the ADR-004 pointer schema + the deliberately-divergent semantics documented in the design
(spec section 6 / TF57-SPEC-01, TF57-SPEC-08): per-action ``n_candidate_frames`` (never a
per-episode constant), ``link_quality_score`` = NW confidence, ``tolerance_seconds`` = NaN, and the
confidence-gated low-coverage warning WITHOUT the time-base-mismatch hint.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import align_events_to_frames, link_actions_to_frames_elastic
from silly_kicks.tracking._elastic_sync import _covered


def _alignable(extra_unlinkable: bool = False, last_frame: int = 70):
    """A controlled continuous-tracking scene the NW aligns: four team-1 players at fixed x, ball
    resting at each in turn and hopping between them. Actions = passes at the kick frames (one
    possession -> receptions between). ``extra_unlinkable`` appends a pass by a player absent from
    the frames (never links) to force low coverage. The frames end at ``last_frame``; the ball rests at
    the feet of ``p1_3`` from frame 60."""
    xs = {"p1_0": 20.0, "p1_1": 45.0, "p1_2": 70.0, "p1_3": 90.0}

    def ball_x(f: int) -> float:
        if f <= 10:
            return 20.0
        if f <= 20:
            return 20.0 + 2.5 * (f - 10)
        if f <= 30:
            return 45.0
        if f <= 40:
            return 45.0 + 2.5 * (f - 30)
        if f <= 50:
            return 70.0
        if f <= 60:
            return 70.0 + 2.0 * (f - 50)
        return 90.0

    rows = []
    for f in range(last_frame + 1):
        t = f / 25.0
        rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "time_seconds": t,
                "player_id": None,
                "team_id": None,
                "x": ball_x(f),
                "y": 34.0,
                "z": float("nan"),
                "is_ball": True,
            }
        )
        for p, x in xs.items():
            rows.append(
                {
                    "game_id": 1,
                    "period_id": 1,
                    "frame_id": f,
                    "time_seconds": t,
                    "player_id": p,
                    "team_id": 1,
                    "x": x,
                    "y": 34.0,
                    "z": float("nan"),
                    "is_ball": False,
                }
            )
    frames = pd.DataFrame(rows)
    adf = {
        "action_id": [0, 1, 2],
        "game_id": [1, 1, 1],
        "period_id": [1, 1, 1],
        "time_seconds": [0.4, 1.2, 2.0],
        "player_id": ["p1_0", "p1_1", "p1_2"],
        "team_id": [1, 1, 1],
        "type_id": [0, 0, 0],
        "type_name": ["pass"] * 3,
        "result_name": ["success"] * 3,
    }
    if extra_unlinkable:
        adf["action_id"].append(3)
        adf["game_id"].append(1)
        adf["period_id"].append(1)
        adf["time_seconds"].append(2.4)
        adf["player_id"].append("p1_absent")  # never appears in frames -> cannot link
        adf["team_id"].append(1)
        adf["type_id"].append(0)
        adf["type_name"].append("pass")
        adf["result_name"].append("success")
    return frames, pd.DataFrame(adf)


def test_pointer_schema_and_dtypes():
    frames, actions = _alignable()
    ptr, report = link_actions_to_frames_elastic(actions, frames)
    assert list(ptr.columns) == [
        "action_id",
        "frame_id",
        "time_offset_seconds",
        "n_candidate_frames",
        "link_quality_score",
        "action_row",  # W9.2: the action's row in `actions`
        "action_fingerprint",  # W9.2 (R9): binds the pointer to that action
    ]
    assert str(ptr["action_row"].dtype) == "int64"
    assert str(ptr["action_fingerprint"].dtype) == "uint64"
    assert str(ptr["action_id"].dtype) == "int64"
    assert str(ptr["frame_id"].dtype) == "Int64"
    assert str(ptr["time_offset_seconds"].dtype) == "float64"
    assert str(ptr["n_candidate_frames"].dtype) == "int64"
    assert str(ptr["link_quality_score"].dtype) == "float64"
    assert np.isnan(report.tolerance_seconds)
    assert len(ptr) == len(actions)


def test_frame_ids_are_real_frames():
    frames, actions = _alignable()
    ptr, _ = link_actions_to_frames_elastic(actions, frames)
    real = set(frames["frame_id"].tolist())
    assert set(ptr["frame_id"].dropna().astype(int)).issubset(real)


def test_n_candidate_frames_is_per_action_not_constant():
    # Both-sided guard for TF57-SPEC-01: a per-EPISODE-constant implementation (all actions in one
    # possession share a value) would make this uniform; the per-action membership count varies.
    frames, actions = _alignable()
    ptr, _ = link_actions_to_frames_elastic(actions, frames)
    assert ptr["n_candidate_frames"].nunique() > 1


def test_link_quality_score_is_confidence():
    frames, actions = _alignable()
    ptr, _ = link_actions_to_frames_elastic(actions, frames)
    linked = ptr[ptr["frame_id"].notna()]
    assert len(linked) > 0
    assert (linked["link_quality_score"] >= 0.0).all()
    assert (linked["link_quality_score"] <= 1.0).all()


def test_links_are_usable_as_add_star_pointers():
    # the whole point: the pointer frame is a drop-in for the links= kwarg (schema compatible)
    frames, actions = _alignable()
    ptr, report = link_actions_to_frames_elastic(actions, frames)
    assert report.link_rate > 0.0
    assert report.n_actions_in == len(actions)
    # the pointer frame is schema-compatible with the links= kwarg (drop-in for add_* aggregators)
    assert set(ptr.columns) == {
        "action_id",
        "frame_id",
        "time_offset_seconds",
        "n_candidate_frames",
        "link_quality_score",
        "action_row",  # W9.2
        "action_fingerprint",  # W9.2 (R9)
    }


def test_low_coverage_fires_floor_without_time_base_hint():
    frames, actions = _alignable(extra_unlinkable=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        link_actions_to_frames_elastic(actions, frames, min_link_rate=0.99, on_low_coverage="warn")
    msgs = " ".join(str(x.message) for x in w)
    assert "below min_link_rate" in msgs
    assert "time-base mismatch" not in msgs


def test_empty_actions_returns_typed_empty():
    frames, _ = _alignable()
    empty = pd.DataFrame(
        columns=["action_id", "game_id", "period_id", "time_seconds", "player_id", "team_id", "type_id"]
    )
    ptr, report = link_actions_to_frames_elastic(empty, frames)
    assert len(ptr) == 0
    assert report.n_actions_in == 0
    assert np.isnan(report.tolerance_seconds)


def test_an_action_with_no_player_gets_no_candidate_frame():
    """Owner ruling 140 (refit 4.144.0): an action with no player (a ``<NA>`` ``player_id``: Gradient Sports rows,
    the SkillCorner restart rows) counts no candidate frame, and the call returns a pointer for every action."""
    frames, actions = _alignable()
    no_player = actions.iloc[[2]].assign(action_id=3, time_seconds=2.4)
    no_player["player_id"] = pd.Series([pd.NA], index=no_player.index, dtype="object")
    actions = pd.concat([actions, no_player], ignore_index=True)
    assert actions["player_id"].isna().sum() == 1  # the planted row
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the low-coverage warning is not the subject here
        ptr, _ = link_actions_to_frames_elastic(actions, frames)
    assert list(ptr["action_id"]) == [0, 1, 2, 3]
    counts = ptr["n_candidate_frames"].tolist()
    assert counts[3] == 0
    assert any(n > 0 for n in counts[:3])  # non-vacuous: the actions with a player count candidates


def test_an_action_with_no_time_links_to_the_frame_that_three_places_give():
    """ADR-141: the pass with no time is between its neighbours, and the alignment gives the same frames at each place.
    So it links as with its time, but its offset is not known. The links of the other actions are the complete ones."""
    frames, actions = _alignable()
    r = 1
    untimed = actions.assign(time_seconds=actions["time_seconds"].astype("float64").where(actions.index != r))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the low-coverage warning is not the subject here
        complete, _ = link_actions_to_frames_elastic(actions, frames)
        got, _ = link_actions_to_frames_elastic(untimed, frames)
    assert complete["frame_id"].notna().all()  # non-vacuous: each action links
    keep = ["action_id", "frame_id", "link_quality_score"]
    pd.testing.assert_frame_equal(got[keep], complete[keep])
    assert np.isnan(got["time_offset_seconds"].iloc[r])
    assert pd.isna(got["n_candidate_frames"].iloc[r])
    keep += ["time_offset_seconds", "n_candidate_frames"]
    others = complete.drop(index=r).astype({"n_candidate_frames": "Int64"})
    pd.testing.assert_frame_equal(got.drop(index=r)[keep], others[keep])


@pytest.mark.parametrize("rows", ["some", "all"])
@pytest.mark.parametrize(
    ("table", "key"),
    [
        ("actions", "time_seconds"),
        ("actions", "action_id"),
        ("actions", "game_id"),
        ("actions", "period_id"),
        ("frames", "game_id"),
        ("frames", "period_id"),
        ("frames", "player_id"),
    ],
)
def test_a_row_with_a_missing_key_gives_no_link_and_moves_no_other_link(table, key, rows):
    """The first third of a table, or each row of it, has no value in one key column. The first action is the one that
    such a row takes out of the alignment; the two others keep their frames. A first action with no time stays in it
    (ADR-141): it is before the next one, and each place there gives it its frame."""
    frames, actions = _alignable()
    tables = {"actions": actions, "frames": frames}
    df = tables[table]
    missing = np.arange(len(df)) < (len(df) // 3 if rows == "some" else len(df))
    tables[table] = df.assign(**{key: df[key].convert_dtypes().mask(missing)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the low-coverage warning is not the subject here
        links, _ = link_actions_to_frames_elastic(tables["actions"], tables["frames"])
        aligned = align_events_to_frames(tables["actions"], tables["frames"])
    assert align_events_to_frames(actions, frames)["elastic_frame_id"].tolist() == [10, 30, 50]  # non-vacuous
    expected = [] if rows == "all" else [10, 30, 50] if key == "time_seconds" else [30, 50]
    assert len(links) == len(actions)
    assert links["frame_id"].dropna().tolist() == expected
    assert aligned["elastic_frame_id"].dropna().tolist() == expected


@pytest.mark.parametrize("empty", ["actions", "frames"])
def test_the_cover_reads_a_side_with_no_game_id(empty):
    """A side in which no row has a game id leaves nothing to compare: no action is covered, and no error."""
    frames, actions = _alignable()
    assert _covered(actions, frames, clocks={}).all()  # non-vacuous
    tables = {"actions": actions, "frames": frames}
    tables[empty] = tables[empty].assign(game_id=None)
    assert not _covered(tables["actions"], tables["frames"], clocks={}).any()


@pytest.mark.parametrize("key", ["time_seconds", "action_id"])
def test_a_game_with_no_event_of_the_alignment_moves_no_link_of_another_game(key):
    """A game in which no action has a time, or an ``action_id``, gives no link. The other game keeps its links."""
    frames, actions = _alignable()
    other = actions.assign(game_id=2, **{key: pd.array([pd.NA] * len(actions), dtype="Float64")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the low-coverage warning is not the subject here
        links, _ = link_actions_to_frames_elastic(
            pd.concat([actions, other], ignore_index=True),
            pd.concat([frames, frames.assign(game_id=2)], ignore_index=True),
        )
    assert links["frame_id"].iloc[:3].tolist() == [10, 30, 50]
    assert links["frame_id"].iloc[3:].isna().all()


def test_a_repeated_index_label_moves_no_link():
    """Two games put together by a plain ``pd.concat`` repeat their labels. The rows are read by position."""
    frames, actions = _alignable()
    both = pd.concat([actions, actions.assign(game_id=2, action_id=actions["action_id"] + 100)])
    both_frames = pd.concat([frames, frames.assign(game_id=2)])
    assert not both.index.is_unique and not both_frames.index.is_unique  # non-vacuous
    links, _ = link_actions_to_frames_elastic(both, both_frames)
    assert links["frame_id"].tolist() == [10, 30, 50] * 2
    assert align_events_to_frames(both, both_frames)["elastic_frame_id"].tolist() == [10, 30, 50] * 2


_LAST = 70
"""The last frame of the scene of ``_alignable``: its frames end at ``_LAST / 25`` seconds."""


def _with_a_late_pass(actions: pd.DataFrame, seconds: float) -> pd.DataFrame:
    """The actions and a pass by ``p1_3``, at whose feet the ball stops (frame 60), ``seconds`` after the last frame."""
    late = actions.iloc[[-1]].assign(action_id=3, time_seconds=_LAST / 25.0 + seconds, player_id="p1_3")
    return pd.concat([actions, late], ignore_index=True)


def test_an_action_that_no_frame_covers_gets_no_link_and_moves_no_other_link():
    """ADR-147: an action with no frame of its period within 1.0 s is no event of the alignment. It gets no frame,
    and it is no neighbour: the other actions get the links of the table without it. (As an event, the late pass
    takes the touch at frame 60 and gives the pass before it a reception there.)"""
    frames, actions = _alignable()
    got = align_events_to_frames(_with_a_late_pass(actions, 1.1), frames)
    alone = align_events_to_frames(actions, frames)
    pd.testing.assert_frame_equal(got.reset_index(drop=True), alone.reset_index(drop=True))


def test_an_action_that_a_frame_covers_is_an_event_of_the_alignment():
    """The other side of the band: 0.9 s after the last frame, or 1.1 s after it with frames that go on, the frames
    cover the late pass, and it takes the touch at frame 60."""
    for seconds, last in ((0.9, _LAST), (1.1, _LAST + 50)):
        frames, actions = _alignable(last_frame=last)
        got = align_events_to_frames(_with_a_late_pass(actions, seconds), frames).set_index("action_id")
        assert got.at[3, "elastic_frame_id"] == 60, (seconds, last)


def test_the_linker_gives_no_frame_to_an_action_that_no_frame_covers():
    """``link_actions_to_frames_elastic`` reads the alignment: the late pass links to no frame, and the other actions
    link as in the table without it. Its ``n_candidate_frames`` keeps its meaning: one candidate of ``p1_3`` (the
    touch at frame 60) lies within 5 s of its time."""
    frames, actions = _alignable()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the low-coverage warning is not the subject here
        got, _ = link_actions_to_frames_elastic(_with_a_late_pass(actions, 1.1), frames)
        absent, _ = link_actions_to_frames_elastic(actions, frames)
    assert pd.isna(got["frame_id"].iloc[3]) and np.isnan(got["link_quality_score"].iloc[3])
    assert got["n_candidate_frames"].iloc[3] == 1
    keep = ["action_id", "frame_id", "time_offset_seconds", "n_candidate_frames", "link_quality_score"]
    pd.testing.assert_frame_equal(got.iloc[:3][keep].reset_index(drop=True), absent[keep].reset_index(drop=True))
