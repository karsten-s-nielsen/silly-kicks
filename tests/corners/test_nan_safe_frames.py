"""Regression: corner enrichers tolerate the tracking-frame ball row, whose player_id / team_id are
``<NA>`` by construction (ADR-058); a plain ``==`` of text ids is False there, in an object or a category column.

Two distinct cases:
- ``add_corner_windows`` (``_windows._team_of``) is the REAL crash: the raw ``==`` fed a numpy
  boolean-index, so the ball row's ``<NA>`` player_id raised ``boolean value of NA is ambiguous`` on
  every SkillCorner match (the TF-46 smoke crash). ``test_add_corner_windows_*`` red-greens it.
- ``compute_corner_run_encoding`` (``FrameSnapshots.nearest``) is DEFENSIVE hardening of the same
  anti-pattern: its raw ``==`` resolved to a plain-``bool`` mask (NA→False) and never actually crashed
  (measured on object / category / Int64 team_id), so ``test_run_encoding_*`` is a correctness guard
  (the ball row is excluded, the attacking players still encode), NOT a red-green crash-pin.

The corner lookup's answers for a missing period or time (ADR-141), each in every spelling (float NaN, object None,
object NaN, a nullable extension NA, object ``pd.NA``), through ``compute_corner_run_encoding``:
- a frame row with a missing period is in no snapshot;
- a frame row with a missing time stays in its frame's snapshot but takes no part in the search, so a frame whose rows
  all miss their time is never the nearest frame;
- a corner with a missing time (``t_init``, ``t_target``, or ``t_kick`` on an SB360 corner) gives an encoding row of
  NaN, and ``FrameSnapshots.nearest`` gives None for a missing query time;
- a corner with a missing period stays (Part 3, the owner's ruling of 2026-12-08): ``identify_corners`` keeps it
  with its period missing, and the encoding gives it a row of NaN, as for a missing time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.corners import (
    RunZoneModel,
    add_corner_windows,
    compute_corner_chance_quality,
    compute_corner_run_encoding,
    identify_corners,
)
from silly_kicks.spadl import config as spadlconfig

_CORNER_CROSSED = 5


def _toy_zone_model() -> RunZoneModel:
    rng = np.random.default_rng(0)
    init = np.vstack([rng.normal([90.0, 25.0], 1.0, size=(60, 2)), rng.normal([90.0, 43.0], 1.0, size=(60, 2))])
    target = np.vstack(
        [
            rng.normal([100.0, 28.0], 1.0, size=(40, 2)),
            rng.normal([100.0, 40.0], 1.0, size=(40, 2)),
            rng.normal([86.0, 34.0], 1.0, size=(40, 2)),  # top-of-box / second-ball edge (in-region)
        ]
    )
    return RunZoneModel().fit(init, target, init_k=2, target_k=3)


def _frames_with_ball_row() -> pd.DataFrame:
    """Two attacking players + a BALL row (player_id/team_id <NA>, as real tracking frames carry it)."""
    rows = []
    for fid, t in ((1, 98.0), (2, 101.5)):
        rows += [
            {
                "frame_id": fid,
                "period_id": 1,
                "time_seconds": t,
                "team_id": "tA",
                "player_id": "pa",
                "x": 90.0,
                "y": 25.0,
                "is_ball": False,
            },
            {
                "frame_id": fid,
                "period_id": 1,
                "time_seconds": t,
                "team_id": "tA",
                "player_id": "pb",
                "x": 90.0,
                "y": 43.0,
                "is_ball": False,
            },
            # ball row: NA ids by construction -- the trigger for the boolean-NA crash
            {
                "frame_id": fid,
                "period_id": 1,
                "time_seconds": t,
                "team_id": pd.NA,
                "player_id": pd.NA,
                "x": 95.0,
                "y": 34.0,
                "is_ball": True,
            },
        ]
    df = pd.DataFrame(rows)
    df["player_id"] = df["player_id"].astype("object")
    df["team_id"] = df["team_id"].astype("object")
    df["team_attacking_direction"] = np.where(df["is_ball"], None, "ltr")  # the ball row has no direction
    return df


def test_add_corner_windows_tolerates_ball_row_na_player_id():
    corners = pd.DataFrame(
        {
            "game_id": ["g1"],
            "corner_id": [0],
            "period_id": [1],
            "t_kick": [100.0],
            "attacking_team_id": ["tA"],
            "corner_side": pd.Series(["left"], dtype="category"),
            "corner_kind": pd.Series(["direct"], dtype="category"),
            "corner_source": pd.Series(["spadl_corner"], dtype="category"),
        }
    )
    frames = _frames_with_ball_row()
    # A first contact whose frame carries the <NA>-id ball row -> _team_of must not crash.
    contacts = pd.DataFrame(
        {
            "period_id": [1],
            "frame_id": [2],
            "time_seconds": [101.5],
            "player_id": pd.Series(["pa"], dtype="object"),
            "contact_source": pd.Series(["velocity_break"], dtype="object"),
        }
    )
    out = add_corner_windows(corners, frames, contacts)  # must NOT raise
    assert len(out) == 1
    assert out["winner_team_id"].iloc[0] == "tA"  # resolved past the ball row


def test_run_encoding_tolerates_ball_row_na_team_id():
    # DEFENSIVE guard (not a red-green crash-pin): the old raw-== resolved to a plain-bool mask and did
    # not crash; this asserts the ids_match path still excludes the ball row and encodes the players.
    corners = pd.DataFrame(
        {
            "game_id": ["g1"],
            "corner_id": [0],
            "period_id": [1],
            "attacking_team_id": ["tA"],
            "corner_side": pd.Series(["left"], dtype="category"),
            "corner_kind": pd.Series(["direct"], dtype="category"),
            "t_init": [98.0],
            "t_target": [101.5],
        }
    )
    frames = _frames_with_ball_row()
    enc = compute_corner_run_encoding(corners, frames, model=_toy_zone_model())  # must NOT raise
    run_cols = [c for c in enc.columns if c.startswith("run_")]
    vals = enc[run_cols].to_numpy(dtype=float)
    assert not np.isnan(vals).all()  # the two attacking players encoded past the ball row


# --- the corner lookup's answers for a missing period or time (ADR-141) -----------------------------------------------

SPELLINGS = ("float_nan", "obj_none", "obj_nan", "ext_na", "obj_pdna")
_MODEL = _toy_zone_model()


_FRAME_COLUMNS = ["frame_id", "period_id", "time_seconds", "team_id", "player_id", "x", "y", "is_ball"]
_FRAMES = pd.DataFrame(  # frame 0 far in time and place, frame 1 the initial frame, frame 2 the target frame
    [
        (0, 1, 50.0, "tA", "pa", 60.0, 10.0, False),
        (0, 1, 50.0, "tA", "pb", 60.0, 60.0, False),
        (1, 1, 98.0, "tA", "pa", 90.0, 25.0, False),
        (1, 1, 98.0, "tA", "pb", 90.0, 43.0, False),
        (2, 1, 101.5, "tA", "pa", 100.0, 28.0, False),
        (2, 1, 101.5, "tA", "pb", 100.0, 40.0, False),
    ],
    columns=_FRAME_COLUMNS,
).assign(team_attacking_direction="ltr")  # the frames show tA attacking toward x = 105
_CORNER_COLUMNS = ["game_id", "corner_id", "period_id", "attacking_team_id", "corner_side", "corner_kind"]
_CORNERS = pd.DataFrame([("g1", 0, 1, "tA", "left", "direct")], columns=_CORNER_COLUMNS).assign(
    t_init=98.0, t_target=101.5
)


def _spell(df: pd.DataFrame, col: str, rows: list[int], how: str) -> pd.DataFrame:
    s = df[col].astype("float64" if how == "float_nan" else object)
    if how == "ext_na":
        s = df[col].astype("Int64" if col in ("period_id", "frame_id") else "Float64")
    s.iloc[rows] = {"float_nan": np.nan, "obj_none": None, "obj_nan": np.nan, "ext_na": pd.NA, "obj_pdna": pd.NA}[how]
    return df.assign(**{col: s})


def _enc(corners: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    return compute_corner_run_encoding(corners, frames, model=_MODEL)


@pytest.mark.parametrize("how", SPELLINGS)
def test_a_frame_whose_rows_all_miss_their_time_is_never_the_nearest(how):
    """Fails when a frame with no time can be picked (4.153.0: numpy's argmin lets a NaN win, or pd.NA raises)."""
    f = _FRAMES
    rows = np.flatnonzero(f["frame_id"] == 1).tolist()
    pd.testing.assert_frame_equal(
        _enc(_CORNERS, _spell(f, "time_seconds", rows, how)), _enc(_CORNERS, f.drop(index=rows))
    )


@pytest.mark.parametrize("how", SPELLINGS)
@pytest.mark.parametrize("fid", [0, 1])
def test_a_row_that_misses_its_time_stays_in_its_frame_and_out_of_the_search(how, fid):
    """Fails when a timeless row decides the nearest frame or leaves its frame's snapshot."""
    f = _FRAMES
    row = [int(np.flatnonzero(f["frame_id"] == fid)[0])]
    pd.testing.assert_frame_equal(_enc(_CORNERS, _spell(f, "time_seconds", row, how)), _enc(_CORNERS, f))


@pytest.mark.parametrize("how", SPELLINGS)
def test_a_frame_whose_rows_miss_their_frame_id_gives_no_snapshot(how):
    """Fails when frame rows with no frame id form a frame (the tree before L1A-IMPL-03 (a): object None did)."""
    rows = np.flatnonzero(_FRAMES["frame_id"] == 1).tolist()  # the initial frame
    assert _enc(_CORNERS, _spell(_FRAMES, "frame_id", rows, how)).filter(like="run_").isna().all(axis=None)


@pytest.mark.parametrize("how", SPELLINGS)
def test_a_row_that_misses_its_period_is_left_out(how):
    """Fails when a frame row with no period stays in a snapshot (4.153.0 raises for Int64 NA)."""
    f = _FRAMES
    row = [int(np.flatnonzero(f["frame_id"] == 1)[0])]
    pd.testing.assert_frame_equal(_enc(_CORNERS, _spell(f, "period_id", row, how)), _enc(_CORNERS, f.drop(index=row)))


@pytest.mark.parametrize("how", SPELLINGS)
@pytest.mark.parametrize("col", ["t_init", "t_target", "t_kick"])
def test_a_corner_that_misses_a_time_gives_no_encoding(col, how):
    """Fails when a missing corner time picks a frame (4.153.0: the team's first frame, or a raise at float())."""
    source = "sb360_event" if col == "t_kick" else "skillcorner"  # t_kick: the SB360 path's initial snapshot
    c = _CORNERS.assign(t_kick=[98.0], corner_source=pd.Series([source]))
    assert _enc(_spell(c, col, [0], how), _FRAMES).filter(like="run_").isna().all(axis=None)


@pytest.mark.parametrize("sources", [["skillcorner"], ["sb360_event", "skillcorner"], ["sb360_event"]])
def test_a_table_without_a_t_init_column(sources):
    """Fails when an absent ``t_init`` column reads as a missing value: 4.153.0 raises ``KeyError('t_init')`` for a
    corner that is not from SB360 (alone or beside an SB360 corner), and an SB360 corner encodes from ``t_kick``."""
    c = pd.concat([_CORNERS] * len(sources), ignore_index=True).assign(t_kick=98.0, corner_source=sources)
    if "skillcorner" not in sources:
        return pd.testing.assert_frame_equal(_enc(c.drop(columns="t_init"), _FRAMES), _enc(c, _FRAMES))
    with pytest.raises(KeyError, match="t_init"):
        _enc(c.drop(columns="t_init"), _FRAMES)


@pytest.mark.parametrize("t", [np.nan, None, pd.NA])
def test_nearest_gives_no_frame_for_a_missing_query_time(t):
    """Fails when nearest answers a missing query time with a frame (r4's form: NaN picked the first frame)."""
    from silly_kicks.corners import FrameSnapshots

    assert FrameSnapshots(_FRAMES).nearest(1, t, "tA") is None


_ACTION_COLUMNS = ["game_id", "period_id", "time_seconds", "team_id", "start_x", "start_y", "type_id"]


@pytest.mark.parametrize("how", SPELLINGS)
def test_identify_keeps_a_corner_action_without_period(how):
    """Fails when identify_corners refuses or drops a period-less corner, or changes another value of it."""
    actions = pd.DataFrame([("g1", 1, 100.0, "tA", 104.5, 1.0, _CORNER_CROSSED)], columns=_ACTION_COLUMNS)
    want = identify_corners(actions, provider="skillcorner")
    got = identify_corners(_spell(actions, "period_id", [0], how), provider="skillcorner")
    assert len(want) == 1 and got["period_id"].isna().all()  # non-vacuity: the complete input gives the corner
    pd.testing.assert_frame_equal(got.drop(columns="period_id"), want.drop(columns="period_id"))


@pytest.mark.parametrize("how", SPELLINGS)
def test_the_encoding_gives_a_corner_row_without_period_no_encoding(how):
    """Fails when the encoding refuses or encodes a period-less corner: no frame of a period is its frame."""
    assert _enc(_CORNERS, _FRAMES).filter(like="run_").notna().any(axis=None)  # non-vacuity: the corner encodes
    got = _enc(_spell(_CORNERS, "period_id", [0], how), _FRAMES)
    assert len(got) == 1 and got.filter(like="run_").isna().all(axis=None)


def _text(frames: pd.DataFrame, col: str, row: int, text: str) -> pd.DataFrame:
    s = frames[col].astype(object)
    s.iloc[row] = text
    return frames.assign(**{col: s})


_WITH_OTHER = pd.concat(  # row 6: the other team, in the initial frame
    [_FRAMES, pd.DataFrame([(1, 1, 98.0, "tB", "pz", 95.0, 34.0, False)], columns=_FRAME_COLUMNS)], ignore_index=True
)


@pytest.mark.parametrize(
    ("col", "row"), [("time_seconds", 6), ("time_seconds", 0), ("time_seconds", 2), ("period_id", 0), ("period_id", 6)]
)
def test_a_text_frame_value_is_refused_when_a_corner_reads_the_frames(col, row):
    """Named (ADR-141: the frames' period and time are read once, every player row): a text with no number is refused,
    also in a row that the encoding does not use (the other team; a far frame). Fails when it passes."""
    with pytest.raises(ValueError, match="Unable to parse"):
        _enc(_CORNERS, _text(_WITH_OTHER, col, row, "x"))


@pytest.mark.parametrize(
    "frames",
    [
        None,
        pd.DataFrame(),
        *(_FRAMES.drop(columns=c) for c in ("frame_id", "time_seconds", "period_id", "team_id")),
        _text(_FRAMES, "time_seconds", 2, "x"),
        _text(_FRAMES, "period_id", 0, "p"),
        _FRAMES.assign(is_ball="maybe"),
    ],
)
@pytest.mark.parametrize("kind", ["short", "unclear"])
def test_short_or_unclear_corners_alone_read_no_frames(frames, kind):
    """Fails when the index is built although no corner needs it: short or unclear corners alone read no frames and give
    the NaN rows, as on 4.153.0 (the owner's ruling, 2026-12-08: the index is built on need)."""
    got = _enc(_CORNERS.assign(corner_kind=kind), frames)
    assert got.drop(columns=["game_id", "corner_id"]).isna().all().all()


@pytest.mark.parametrize("how", SPELLINGS)
@pytest.mark.parametrize("col", ["period_id", "time_seconds"])
def test_a_token_with_no_period_or_time_refines_no_corner(col, how):
    """Fails when the SkillCorner refinement pairs the missing key of a kept corner with the missing key of a token,
    so that the corner takes the token's kind (ADR-141: such a token matches no corner)."""
    actions = pd.DataFrame(
        [("g1", 1, t, "tA", 104.5, 1.0, _CORNER_CROSSED) for t in (100.0, 200.0, 300.0)], columns=_ACTION_COLUMNS
    )
    gi = actions[["game_id", "period_id", "time_seconds"]].assign(
        game_interruption_before="corner_for", start_type="pass"
    )
    acts, tokens = _spell(actions, col, [1], how), _spell(gi, col, [1], how)
    expected = identify_corners(acts, provider="skillcorner", gi=tokens.drop(index=[1]))
    assert (expected["corner_kind"] == "unclear").sum() == 2, "the two complete tokens must refine their corners"
    pd.testing.assert_frame_equal(identify_corners(acts, provider="skillcorner", gi=tokens), expected)


@pytest.mark.parametrize("how", SPELLINGS)
def test_corners_with_no_period_keep_the_callers_order(how):
    """Fails when identify_corners orders corners that have no period by their time: the time restarts in each period,
    so the corners of two periods mix. With no period, the caller's order stands; every other value is kept."""
    rows = ((1, 100.0), (1, 2000.0), (2, 50.0), (2, 900.0))
    actions = pd.DataFrame([("g1", p, t, "tA", 104.5, 1.0, _CORNER_CROSSED) for p, t in rows], columns=_ACTION_COLUMNS)
    want = identify_corners(actions, provider="skillcorner")
    got = identify_corners(_spell(actions, "period_id", [0, 1, 2, 3], how), provider="skillcorner")
    assert list(want["period_id"]) == [1, 1, 2, 2]  # non-vacuity: the order by period is not the order by time
    assert got["period_id"].isna().all()
    pd.testing.assert_frame_equal(got.drop(columns="period_id"), want.drop(columns="period_id"))


#: Three corners of one game and period; each has one contact and one shot in its window (6.5, Part 3).
_THREE = pd.DataFrame(
    {
        "game_id": ["g1"] * 3,
        "corner_id": [0, 1, 2],
        "period_id": [1, 1, 1],
        "t_kick": [100.0, 200.0, 300.0],
        "t_outcome": [106.0, 206.0, 306.0],
        "corner_source": ["skillcorner"] * 3,
    }
)
_CONTACTS = pd.DataFrame(
    {
        "period_id": [1, 1, 1],
        "time_seconds": [101.0, 201.0, 301.0],
        "player_id": ["pa", "pb", "pa"],
        "frame_id": [10, 110, 210],
        "contact_source": ["tracking"] * 3,
    }
)
_CONTACT_FRAMES = pd.DataFrame(
    [(f, 1, f + 91.0, "tA", pid, 100.0, 30.0, False) for f in (10, 110, 210) for pid in ("pa", "pb")],
    columns=_FRAME_COLUMNS,
)
_FAIL, _GOAL = spadlconfig.result_id["fail"], spadlconfig.result_id["success"]
_SHOTS = pd.DataFrame(
    {
        "game_id": ["g1"] * 3,
        "period_id": [1, 1, 1],
        "time_seconds": [101.0, 201.0, 301.0],
        "type_id": [spadlconfig.actiontype_id["shot"]] * 3,
        "result_id": [_FAIL, _GOAL, _FAIL],
        "xg": [0.1, 0.4, 0.2],
    }
)
_CORNER_CALLS = {
    "add_corner_windows": lambda corners: add_corner_windows(corners, _CONTACT_FRAMES, _CONTACTS),
    "compute_corner_chance_quality": lambda corners: compute_corner_chance_quality(corners, _SHOTS, xg_column="xg"),
}


def _plain(df: pd.DataFrame) -> pd.DataFrame:
    """The table with each categorical column as ``object``: a corner fewer may hold fewer categories."""
    return df.astype({c: object for c in df.columns if isinstance(df[c].dtype, pd.CategoricalDtype)})


@pytest.mark.parametrize("function", list(_CORNER_CALLS))
def test_a_corner_with_no_period_keeps_its_row(function):
    """Fails when a corner with no period is not kept, or when another corner's values differ from the result with
    that corner absent (6.5, Part 3; ADR-141), in any of the five spellings."""
    call = _CORNER_CALLS[function]
    complete = call(_THREE)
    absent = call(_THREE.drop(index=1)).reset_index(drop=True)
    assert len(complete) == 3 and len(absent) == 2  # non-vacuity: each corner gives a row
    for how in SPELLINGS:
        got = call(_spell(_THREE, "period_id", [1], how)).reset_index(drop=True)
        assert len(got) == 3 and got.loc[1, "corner_id"] == 1, how  # the corner keeps its row, in its place
        others = got.drop(index=1).reset_index(drop=True)
        want = absent
        if "period_id" in others.columns:
            assert others["period_id"].astype("float64").tolist() == [1.0, 1.0], how
            others, want = others.drop(columns="period_id"), absent.drop(columns="period_id")
        pd.testing.assert_frame_equal(_plain(others), _plain(want), check_exact=True, obj=how)
