"""Tests for the TF-79 ball-contact detection primitive."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import SPEED_SOURCE_UNAVAILABLE
from silly_kicks.tracking import _ball_contact as bc


# --------------------------------------------------------------------------- #
# Task 1: RDP kernel + params
# --------------------------------------------------------------------------- #
def test_rdp_keeps_true_vertices_drops_collinear():
    # An L-shaped path: straight run, one corner, straight run.
    xy = np.array([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]], dtype=float)
    keep = bc._rdp(xy, epsilon_m=0.3)
    assert keep[0] and keep[-1]
    assert keep[2]  # the corner
    assert not keep[1] and not keep[3]  # collinear mids


def test_rdp_epsilon_monotone():
    xy = np.array([[0, 0], [1, 0.2], [2, 0], [3, 0.2], [4, 0]], dtype=float)
    coarse = bc._rdp(xy, epsilon_m=1.0).sum()
    fine = bc._rdp(xy, epsilon_m=0.05).sum()
    assert fine >= coarse


def test_ball_contact_params_rejects_bad_radius():
    with pytest.raises(ValueError):
        bc.BallContactParams(contact_radius_m=6.0, contact_exist_radius_m=5.0)


# --------------------------------------------------------------------------- #
# Task 2: velocity-break kernel
# --------------------------------------------------------------------------- #
def _line(n, dt, vx, vy, x0=0.0, y0=0.0):
    t = np.arange(n) * dt
    x = x0 + vx * t
    y = y0 + vy * t
    return np.column_stack([x, y]), t


def _join(xy1, t1, xy2, dt):
    t2 = t1[-1] + dt + np.arange(len(xy2)) * dt
    return np.vstack([xy1, xy2]), np.concatenate([t1, t2])


def test_velocity_break_fires_on_speed_drop():
    xy1, t1 = _line(6, 0.1, 10.0, 0.0)
    xy2, _ = _line(6, 0.1, 1.0, 0.0, x0=xy1[-1, 0])
    xy, t = _join(xy1, t1, xy2, 0.1)
    mask, _mag = bc._velocity_breaks(xy, t, bc.BallContactParams())
    assert mask.any()


def test_velocity_break_fires_on_heading_turn():
    xy1, t1 = _line(6, 0.1, 5.0, 0.0)
    xy2, _ = _line(6, 0.1, 0.0, 5.0, x0=xy1[-1, 0], y0=xy1[-1, 1])
    xy, t = _join(xy1, t1, xy2, 0.1)
    mask, _mag = bc._velocity_breaks(xy, t, bc.BallContactParams())
    assert mask.any()


def test_velocity_break_silent_on_smooth_line():
    xy, t = _line(20, 0.1, 6.0, 0.0)
    mask, _mag = bc._velocity_breaks(xy, t, bc.BallContactParams())
    assert not mask.any()


def test_velocity_break_frame_rate_invariant():
    for dt in (0.1, 0.04):
        xy1, t1 = _line(8, dt, 8.0, 0.0)
        xy2, _ = _line(8, dt, 0.5, 0.0, x0=xy1[-1, 0])
        xy, t = _join(xy1, t1, xy2, dt)
        mask, _m = bc._velocity_breaks(xy, t, bc.BallContactParams())
        assert mask.any()


# --------------------------------------------------------------------------- #
# Task 3: attribution + merge/representative
# --------------------------------------------------------------------------- #
def _attribute(bz: float, players: pd.DataFrame):
    """``_attribute_xy`` for a ball at (10, 10) of height ``bz``: the nearest player's id (NA for none) and distance."""
    ball, px, py = np.array([10.0]), players["x"].to_numpy(float), players["y"].to_numpy(float)
    best, dist = bc._attribute_xy(0, ball, ball, np.array([bz]), px, py, bc.BallContactParams())
    return (pd.NA if best is None else players["player_id"].iloc[best]), dist


def test_attribution_rejects_overhead_ball():
    players = pd.DataFrame({"player_id": [7], "x": [10.0], "y": [10.0]})
    pid, _dist = _attribute(4.0, players)
    assert pd.isna(pid)


def test_attribution_nearest_playable():
    players = pd.DataFrame({"player_id": [7, 9], "x": [10.5, 20.0], "y": [10.0, 10.0]})
    pid, dist = _attribute(0.1, players)
    assert pid == 7 and dist < 1.0


def test_attribution_no_player_in_range_is_unresolved():
    players = pd.DataFrame({"player_id": [7], "x": [50.0], "y": [50.0]})
    pid, _dist = _attribute(0.1, players)
    assert pd.isna(pid)


def test_merge_representative_is_max_magnitude_frame():
    cands = [1, 2]
    mag = {1: 0.5, 2: 1.3}
    src = {1: "velocity_break", 2: "velocity_break"}
    t = {1: 1.00, 2: 1.04}
    out = bc._merge_clusters(cands, mag, src, t, bc.BallContactParams())
    assert len(out) == 1 and out[0].frame_pos == 2


def test_merge_keeps_two_touches_beyond_window():
    cands = [1, 50]
    mag = {1: 1.0, 50: 1.0}
    src = {1: "velocity_break", 50: "velocity_break"}
    t = {1: 1.00, 50: 3.00}
    out = bc._merge_clusters(cands, mag, src, t, bc.BallContactParams())
    assert len(out) == 2


def test_merge_rdp_only_cluster_keeps_earliest_vertex():
    cands = [3, 4]
    mag = {3: 0.0, 4: 0.0}
    src = {3: "rdp", 4: "rdp"}
    t = {3: 2.00, 4: 2.02}
    out = bc._merge_clusters(cands, mag, src, t, bc.BallContactParams())
    assert len(out) == 1 and out[0].frame_pos == 3 and out[0].source == "rdp"


# --------------------------------------------------------------------------- #
# Task 4: detect_ball_contacts (synthetic fixture)
# --------------------------------------------------------------------------- #
_P_A, _P_B = 7, 9
_AX, _AY = 60.0, 34.0
_BX, _BY = 62.0, 48.0


def _synthetic_match_frames(*, gap_period2: bool = True) -> pd.DataFrame:
    """Two periods, 25 fps, ball + two players. Planted contacts:
    - contact A at frame 10: a sharp heading turn at player A (ground, z=0.1) -> source "both";
    - contact B at frame 20: ball dead-stops at player B (aerial, z=2.4)   -> source "velocity_break".
    Period 2 inserts a 3-frame NaN-ball detection gap (frames 12-14).
    """
    fps = 25.0
    dt = 1.0 / fps
    rows = []

    def add(period, fid, player_id, team_id, is_ball, x, y, z):
        rows.append(
            dict(
                game_id=1,
                period_id=period,
                frame_id=fid,
                time_seconds=fid * dt,
                frame_rate=fps,
                player_id=player_id,
                team_id=team_id,
                is_ball=is_ball,
                x=x,
                y=y,
                z=z,
                z_source="measured",  # ADR-125: optical-measured fixture -> boolean is_aerial
            )
        )

    for period in (1, 2):
        n = 30
        for fid in range(n):
            if fid <= 10:
                x = 50.0 + (_AX - 50.0) * (fid / 10.0)
                y = 34.0
                z = 0.1
            elif fid <= 20:
                f = (fid - 10) / 10.0
                x = _AX + (_BX - _AX) * f
                y = _AY + (_BY - _AY) * f
                z = 0.1 + (2.4 - 0.1) * f
            else:
                # ball decelerates to a slow CRAWL along its approach direction (realistic -- NOT
                # frozen to the segment end; a permanent terminal static run would be collapsed by
                # the duplicate-frame dedup). Same direction as the A->B leg -> a pure speed drop at
                # B (contact_source "velocity_break", no RDP corner), so source diversity is kept.
                _nrm = ((_BX - _AX) ** 2 + (_BY - _AY) ** 2) ** 0.5
                _ux, _uy = (_BX - _AX) / _nrm, (_BY - _AY) / _nrm
                x = _BX + 1.0 * (fid - 20) * dt * _ux
                y = _BY + 1.0 * (fid - 20) * dt * _uy
                z = 2.4
            if gap_period2 and period == 2 and 12 <= fid <= 14:
                x = np.nan
                y = np.nan
            add(period, fid, pd.NA, "T1", True, x, y, z)
            add(period, fid, _P_A, "T1", False, _AX, _AY, 0.0)
            add(period, fid, _P_B, "T2", False, _BX, _BY, 0.0)

    df = pd.DataFrame(rows)
    df["player_id"] = df["player_id"].astype("Int64")
    df["team_id"] = df["team_id"].astype("category")
    for c in ("x", "y", "z"):
        df[c] = df[c].astype("float32")
    return df


def test_detect_contacts_recovers_planted_touches():
    out = bc.detect_ball_contacts(_synthetic_match_frames())
    assert set(out.columns) == {
        "game_id",
        "period_id",
        "frame_id",
        "time_seconds",
        "player_id",
        "contact_x",
        "contact_y",
        "velocity_change_ms",
        "confidence",
        "is_aerial",
        "aerial_source",
        "contact_source",
    }
    resolved = out[out["contact_source"] != "unresolved"]
    assert resolved["player_id"].notna().all()
    assert out["contact_source"].nunique() >= 2  # non-vacuity: >1 source
    assert resolved["player_id"].nunique() >= 2  # non-vacuity: >1 player


def test_two_games_give_each_game_its_own_ball_track():
    """Fails when the ball rows of two games pool into one track for each period: a table of two games must give
    each game's own result, marked with its game (here two copies of one game, which share their frame ids)."""
    one = _synthetic_match_frames()
    each = bc.detect_ball_contacts(one)
    out = bc.detect_ball_contacts(pd.concat([one, one.assign(game_id=2)], ignore_index=True))
    assert len(each) > 0  # non-vacuity: the one-game result holds contacts
    assert len(out) == 2 * len(each)
    for game in (1, 2):
        got = out[out["game_id"] == game].reset_index(drop=True)
        pd.testing.assert_frame_equal(got.drop(columns="game_id"), each.drop(columns="game_id"))


def test_detect_contacts_is_aerial_boolean_and_marks_high_ball():
    out = bc.detect_ball_contacts(_synthetic_match_frames())
    assert out["is_aerial"].dtype.name == "boolean"
    assert bool(out["is_aerial"].fillna(False).any())  # contact B is aerial


def test_detect_contacts_no_contact_across_gap():
    out = bc.detect_ball_contacts(_synthetic_match_frames())
    p2 = out[out["period_id"] == 2]
    assert not ((p2["frame_id"] >= 12) & (p2["frame_id"] <= 14)).any()


def test_detect_contacts_confidence_bounded():
    out = bc.detect_ball_contacts(_synthetic_match_frames())
    c = out["confidence"].dropna()
    assert ((c >= 0) & (c <= 1)).all()


def test_detect_contacts_emits_velocity_change():
    out = bc.detect_ball_contacts(_synthetic_match_frames())
    resolved = out[out["contact_source"] != "unresolved"]
    assert "velocity_change_ms" in out.columns
    # the planted kick/stop impart a real velocity change (>> flight drag)
    assert (resolved["velocity_change_ms"].dropna() > 2.0).any()


def test_confidence_monotone_in_velocity_change():
    lo = bc._confidence(1.0, 1.0, 1.0, 1.0, dv_scale_ms=5.0)
    hi = bc._confidence(20.0, 1.0, 1.0, 1.0, dv_scale_ms=5.0)
    assert hi > lo and 0.0 <= lo <= hi <= 1.0


def test_min_velocity_change_floor_is_opt_in():
    frames = _synthetic_match_frames()
    keep_all = bc.detect_ball_contacts(frames)  # default floor 0.0 -> no loss
    floored = bc.detect_ball_contacts(frames, params=bc.BallContactParams(min_velocity_change_ms=100.0))
    # a 100 m/s floor is physically unreachable -> drops candidates; default keeps strictly more
    assert len(keep_all) >= len(floored)
    assert (floored["contact_source"] != "unresolved").sum() <= (keep_all["contact_source"] != "unresolved").sum()


def test_detect_contacts_pure():
    frames = _synthetic_match_frames()
    before = frames.copy(deep=True)
    _ = bc.detect_ball_contacts(frames)
    pd.testing.assert_frame_equal(frames, before)


def test_detect_contacts_reflection_mirror_equal():
    frames = _synthetic_match_frames()
    base = bc.detect_ball_contacts(frames)
    mirrored = frames.copy()
    mirrored["x"] = (105.0 - mirrored["x"].astype("float64")).astype("float32")
    mout = bc.detect_ball_contacts(mirrored)
    np.testing.assert_allclose(
        sorted(mout["contact_x"].dropna().to_numpy()),
        sorted((105.0 - base["contact_x"].dropna()).to_numpy()),
        atol=1e-3,
    )


# --------------------------------------------------------------------------- #
# Task 5: add_ball_contacts + first_contact_in_window
# --------------------------------------------------------------------------- #
def _actions_and_frames():
    actions = pd.DataFrame({"game_id": [1], "action_id": [0], "period_id": [1], "time_seconds": [0.0]})
    return actions, _synthetic_match_frames(), _P_A  # expected first-contact player = A (frame 10)


def _actions_and_frames_no_contact():
    actions = pd.DataFrame({"game_id": [1], "action_id": [0], "period_id": [1], "time_seconds": [100.0]})
    return actions, _synthetic_match_frames()


def test_first_contact_in_window_picks_earliest():
    contacts = pd.DataFrame(
        {
            "period_id": [1, 1],
            "frame_id": [10, 20],
            "time_seconds": [1.0, 2.0],
            "player_id": pd.array([7, 9], dtype="Int64"),
            "contact_x": [30.0, 40.0],
            "contact_y": [20.0, 25.0],
            "confidence": [0.8, 0.9],
            "is_aerial": pd.array([False, True], dtype="boolean"),
            "contact_source": pd.Categorical(["both", "rdp"], categories=bc.CONTACT_SOURCE_VALUES),
        }
    )
    s = bc.first_contact_in_window(contacts, 1, 0.5, 1.5, ball_gaps=bc.BALL_HAS_EACH_POSITION)
    assert s.state == "contact" and s.contact is not None and s.contact["player_id"] == 7


def test_first_contact_in_window_reads_one_game():
    """Fails when the earliest contact of another game answers for this game, or when a table of two games with no
    game named gives an answer: game 2's contact comes first, and game 1's is the answer for game 1."""
    contacts = pd.DataFrame(
        {
            "game_id": [1, 2],
            "period_id": [1, 1],
            "frame_id": [10, 5],
            "time_seconds": [1.0, 0.6],
            "player_id": pd.array([7, 9], dtype="Int64"),
            "contact_source": pd.Categorical(["both", "both"], categories=bc.CONTACT_SOURCE_VALUES),
        }
    )
    each = bc.BALL_HAS_EACH_POSITION
    with pytest.raises(ValueError, match="more than one game"):  # 4.154.0 answers with game 2's contact
        bc.first_contact_in_window(contacts, 1, 0.5, 1.5, ball_gaps=each)
    s = bc.first_contact_in_window(contacts, 1, 0.5, 1.5, ball_gaps=each, game_id=1)
    assert s.state == "contact" and s.contact is not None and s.contact["player_id"] == 7


# --------------------------------------------------------------------------- #
# first_contact_in_window and the ball samples with no position: the three answers
# --------------------------------------------------------------------------- #
def _two_contacts() -> pd.DataFrame:
    """Two resolved contacts of period 1 of game 1, at 1.0 s (player 7) and 2.0 s (player 9)."""
    return pd.DataFrame(
        {
            "game_id": [1, 1],
            "period_id": [1, 1],
            "frame_id": [10, 20],
            "time_seconds": [1.0, 2.0],
            "player_id": pd.array([7, 9], dtype="Int64"),
            "contact_source": pd.Categorical(["both", "rdp"], categories=bc.CONTACT_SOURCE_VALUES),
        }
    )


def _gaps(*times: float, game_id: object = 1, period_id: int = 1) -> pd.DataFrame:
    """Ball samples with no position at ``times``, in the form that ``ball_gap_samples`` gives."""
    return pd.DataFrame(
        {
            "game_id": [game_id] * len(times),
            "period_id": [period_id] * len(times),
            "frame_id": [round(t * 10) for t in times],
            "time_seconds": list(times),
        }
    )


def test_the_three_answers_are_named():
    assert bc.FIRST_CONTACT_STATES == ("contact", "no_contact", "not_known")
    assert bc.FirstContact._fields == ("state", "contact")


def test_a_contact_before_the_first_gap_is_kept():
    """Case (i): a contact found before the first ball sample with no position is certain."""
    found = bc.first_contact_in_window(_two_contacts(), 1, 0.5, 2.5, ball_gaps=_gaps(1.5), game_id=1)
    assert found.state == "contact"
    assert found.contact is not None and found.contact["player_id"] == 7 and found.contact["time_seconds"] == 1.0


@pytest.mark.parametrize("gap_at", [0.5, 0.8, 1.0])  # at the start of the window, before, at the contact
def test_a_contact_only_after_a_gap_is_not_known(gap_at):
    """Case (ii): another contact can lie in the sample with no position, so the contact found is not the first."""
    found = bc.first_contact_in_window(_two_contacts(), 1, 0.5, 2.5, ball_gaps=_gaps(gap_at), game_id=1)
    assert found == bc.FirstContact("not_known", None)


@pytest.mark.parametrize(
    "gaps",
    [
        _gaps(3.0),  # one sample of the window has no position
        _gaps(*np.round(np.arange(2.5, 3.5, 0.1), 1)),  # no sample of the window has a position
    ],
    ids=["one_gap", "no_position_at_all"],
)
@pytest.mark.parametrize("contacts", [_two_contacts(), _two_contacts().iloc[:0]], ids=["contacts", "no_contacts"])
def test_no_contact_and_a_gap_is_not_known(gaps, contacts):
    """Case (iii): no contact is found and the ball has no position in the window: missing, not "no contact"."""
    found = bc.first_contact_in_window(contacts, 1, 2.5, 3.5, ball_gaps=gaps, game_id=1)
    assert found == bc.FirstContact("not_known", None)


def test_no_contact_and_no_gap_is_no_contact():
    """Case (iv): gaps outside the window (before it, and at its open end) leave "no contact"."""
    found = bc.first_contact_in_window(_two_contacts(), 1, 2.5, 3.5, ball_gaps=_gaps(2.4, 3.5), game_id=1)
    assert found == bc.FirstContact("no_contact", None)


def test_the_gaps_are_required():
    with pytest.raises(TypeError, match="ball_gaps"):
        bc.first_contact_in_window(_two_contacts(), 1, 0.5, 1.5, game_id=1)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="ball_gaps"):  # neither the gap table nor the statement
        bc.first_contact_in_window(_two_contacts(), 1, 0.5, 1.5, ball_gaps=[1.5], game_id=1)  # type: ignore[arg-type]


def test_a_reader_of_the_released_row_form_fails_loud():
    found = bc.first_contact_in_window(_two_contacts(), 1, 0.5, 1.5, ball_gaps=bc.BALL_HAS_EACH_POSITION, game_id=1)
    with pytest.raises(TypeError):
        found["player_id"]  # type: ignore[index]  # the released result was the contact row


def test_the_explicit_statement_keeps_the_released_answers():
    """With the caller's statement that the ball has a position in each frame, the answers of the two released tests:
    the earliest contact, and "no contact" where the window holds none."""
    each = bc.BALL_HAS_EACH_POSITION
    found = bc.first_contact_in_window(_two_contacts(), 1, 0.5, 1.5, ball_gaps=each, game_id=1)
    assert found.state == "contact" and found.contact is not None and found.contact["player_id"] == 7
    assert bc.first_contact_in_window(_two_contacts(), 1, 2.5, 3.5, ball_gaps=each, game_id=1) == bc.FirstContact(
        "no_contact", None
    )


@pytest.mark.parametrize(
    ("gaps", "state"),
    [
        (_gaps(0.8, game_id=2), "contact"),  # another game
        (_gaps(0.8, period_id=2), "contact"),  # another period
        (_gaps(0.8), "not_known"),  # the other side: the same gap in the corner's game and period
        (_gaps(0.8, game_id="1"), "not_known"),  # one game spelled two ways is one game (ADR-019)
    ],
    ids=["other_game", "other_period", "same_game", "same_game_as_text"],
)
def test_a_gap_of_another_period_or_game_is_not_read(gaps, state):
    found = bc.first_contact_in_window(_two_contacts(), 1, 0.5, 2.5, ball_gaps=gaps, game_id=1)
    assert found.state == state


def _ball_frames() -> pd.DataFrame:
    """Two frames of game 1, period 1: frame 1 with the ball's position, frame 2 with a ball row with no position and
    a player row with no position. Frame 3 holds no ball row; frame 4's ball row has no time, and its player row has
    one."""
    return pd.DataFrame(
        {
            "game_id": [1] * 7,
            "period_id": [1] * 7,
            "frame_id": [1, 1, 2, 2, 3, 4, 4],
            "time_seconds": [0.04, 0.04, 0.08, 0.08, 0.12, np.nan, 0.16],
            "is_ball": [True, False, True, False, False, True, False],
            "player_id": pd.array([pd.NA, 7, pd.NA, 7, 7, pd.NA, 7], dtype="Int64"),
            "x": [50.0, 40.0, np.nan, np.nan, 41.0, np.nan, 42.0],
            "y": [30.0, 20.0, np.nan, np.nan, 21.0, np.nan, 22.0],
        }
    )


def test_the_gap_samples_are_the_ball_rows_with_no_position():
    """A ball row with no position is a gap at the time of its frame; a player row with no position and a frame with
    no ball row are not; a ball row with no time takes the time of its frame (ADR-141)."""
    gaps = bc.ball_gap_samples(_ball_frames())
    assert list(gaps.columns) == ["game_id", "period_id", "frame_id", "time_seconds"]
    assert gaps["frame_id"].tolist() == [2, 4] and gaps["time_seconds"].tolist() == [0.08, 0.16]
    assert bc.ball_gap_samples(_ball_frames().drop(columns="game_id")).columns.tolist() == [
        "period_id",
        "frame_id",
        "time_seconds",
    ]


@pytest.mark.parametrize("column", ["is_ball", "period_id", "frame_id", "time_seconds", "x", "y"])
def test_the_gap_samples_need_their_columns(column):
    with pytest.raises(ValueError, match=column):
        bc.ball_gap_samples(_ball_frames().drop(columns=column))


def test_add_ball_contacts_attaches_first_contact_and_is_pure():
    actions, frames, expected_pid = _actions_and_frames()
    before = actions.copy(deep=True)
    out = bc.add_ball_contacts(actions, frames)
    assert {
        "first_contact_time",
        "first_contact_player_id",
        "first_contact_x",
        "first_contact_y",
        "first_contact_velocity_change_ms",
        "first_contact_confidence",
        "first_contact_is_aerial",
        "first_contact_source",
    } <= set(out.columns)
    assert out.loc[0, "first_contact_player_id"] == expected_pid
    pd.testing.assert_frame_equal(actions, before)  # purity


def test_add_ball_contacts_keeps_player_ids_on_a_non_default_index():
    # the player id column was a fresh RangeIndex Series: on an actions frame indexed otherwise every id became NA
    actions, frames, expected_pid = _actions_and_frames()
    base = bc.add_ball_contacts(actions, frames)
    assert base["first_contact_player_id"].tolist() == [expected_pid]  # non-vacuity: a resolved contact exists
    shifted = actions.set_axis(actions.index + 100, axis=0)
    out = bc.add_ball_contacts(shifted, frames)
    assert out.index.equals(shifted.index)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), base.reset_index(drop=True))


def test_add_ball_contacts_nan_when_no_contact():
    actions, frames = _actions_and_frames_no_contact()
    out = bc.add_ball_contacts(actions, frames)
    assert out["first_contact_player_id"].isna().all()


def test_add_ball_contacts_raises_without_time_base():
    actions = pd.DataFrame({"action_id": [0], "period_id": [1]})
    frames = _synthetic_match_frames()
    with pytest.raises(ValueError):
        bc.add_ball_contacts(actions, frames)


# The state of the first contact in each action's window reads the rule of first_contact_in_window (ADR-124). The
# fixture's contacts are at 0.4 s and 0.8 s in each period; period 2 holds the ball gap at 0.48 to 0.56 s.
_FIRST_CONTACT_VALUES = tuple(c for c in bc._FIRST_CONTACT_COLUMNS if c != "first_contact_state")


def _contacts_at(*times: float, gap: bool = True, period: int = 2) -> pd.DataFrame:
    actions = pd.DataFrame(
        {"game_id": 1, "action_id": range(len(times)), "period_id": period, "time_seconds": list(times)}
    )
    return bc.add_ball_contacts(actions, _synthetic_match_frames(gap_period2=gap))


def test_add_ball_contacts_keeps_a_contact_before_the_first_gap():
    """Case (i): the contact at 0.4 s lies before the gap, so it is the first contact of the window."""
    out = _contacts_at(0.0)
    assert out["first_contact_state"].tolist() == ["contact"]
    assert list(out["first_contact_state"].cat.categories) == list(bc.FIRST_CONTACT_STATES)
    assert out.loc[0, "first_contact_player_id"] == _P_A
    assert out.loc[0, "first_contact_time"] == pytest.approx(0.4)
    frames = _synthetic_match_frames()
    ball = _flag_rows(frames, period=2, frame_id=5)  # the other side: a gap at 0.2 s, before the contact
    actions = pd.DataFrame({"game_id": 1, "action_id": [0], "period_id": 2, "time_seconds": [0.0]})
    early = bc.add_ball_contacts(actions, frames.assign(x=frames["x"].mask(ball), y=frames["y"].mask(ball)))
    assert early["first_contact_state"].tolist() == ["not_known"]


def _flag_rows(frames: pd.DataFrame, *, period: int, frame_id: int) -> pd.Series:
    """The ball row of one frame."""
    return frames["is_ball"] & (frames["period_id"] == period) & (frames["frame_id"] == frame_id)


def test_add_ball_contacts_does_not_report_a_contact_found_only_after_a_gap():
    """Case (ii): from 0.44 s the next contact found is at 0.8 s, after the gap: a touch can lie in the gap."""
    out = _contacts_at(0.44)
    assert out["first_contact_state"].tolist() == ["not_known"]
    assert out[list(_FIRST_CONTACT_VALUES)].isna().to_numpy().all()
    whole = _contacts_at(0.44, gap=False)  # the other side: the same window with no gap
    assert whole["first_contact_state"].tolist() == ["contact"]
    assert whole.loc[0, "first_contact_player_id"] == _P_B


def test_add_ball_contacts_reads_no_contact_and_a_gap_as_not_known():
    """Case (iii): the window from 0.44 s to 0.6 s holds the gap and no contact found: not "no contact"."""
    out = _contacts_at(0.44, 0.6)
    assert out["first_contact_state"].tolist() == ["not_known", "contact"]
    assert out.loc[[0], list(_FIRST_CONTACT_VALUES)].isna().to_numpy().all()
    whole = _contacts_at(0.44, 0.6, gap=False)  # the other side: the same windows with no gap
    assert whole["first_contact_state"].tolist() == ["no_contact", "contact"]


@pytest.mark.parametrize(
    ("times", "states"),
    [
        ((0.42, 0.48), ["no_contact", "not_known"]),  # the gap starts at the open end of the first window
        ((0.6, 0.72), ["no_contact", "contact"]),  # the gap lies before the first window
        ((0.42, 0.49), ["not_known", "not_known"]),  # the other side: the first window holds the gap at 0.48 s
    ],
    ids=["gap_at_the_open_end", "gap_before", "gap_inside"],
)
def test_add_ball_contacts_keeps_no_contact_where_no_gap_is_in_the_window(times, states):
    """Case (iv): no contact and no gap in the window keeps "no contact"; a gap outside the window is not read."""
    assert _contacts_at(*times)["first_contact_state"].tolist() == states


def test_an_action_that_opens_no_window_has_no_state():
    """An action with no period opens no window. One with no time does, at a second that is not known: the contact at
    0.4 s can be in its window or in the one of the action before it (ADR-141)."""
    actions = pd.DataFrame({"game_id": 1, "action_id": [0, 1], "period_id": 2, "time_seconds": [0.0, 0.6]})
    frames = _synthetic_match_frames()
    out = bc.add_ball_contacts(actions.assign(period_id=[2, np.nan]), frames)["first_contact_state"]
    assert out.iloc[0] == "contact"  # the other side: an action with a period
    assert out.isna().tolist() == [False, True]
    out = bc.add_ball_contacts(actions.assign(time_seconds=[0.0, np.nan]), frames)["first_contact_state"]
    assert out.tolist() == ["not_known", "not_known"]
    # and one whose time is a limit opens none
    complete = _synthetic_match_frames(gap_period2=False)
    assert bc.add_ball_contacts(actions, complete)["first_contact_state"].tolist() == ["contact", "contact"]
    out = bc.add_ball_contacts(actions.assign(time_source=["native", "reception"]), complete)["first_contact_state"]
    assert out.isna().tolist() == [False, True]


def test_an_action_that_can_stand_after_the_last_frame_has_no_known_state():
    """The frames end at 0.7 s, and the contact at 0.8 s is not in them."""
    actions = pd.DataFrame({"game_id": 1, "action_id": range(3), "period_id": 1, "time_seconds": [0.44, np.nan, 50.0]})
    frames = _synthetic_match_frames(gap_period2=False)
    out = bc.add_ball_contacts(actions, frames[frames["time_seconds"] < 0.7])["first_contact_state"]
    assert out.tolist() == ["no_contact", "not_known", "not_known"]


def test_frames_with_no_temporal_history_give_not_known_for_each_window():
    """Frames that declare no temporal history (freeze frames) hold no ball track: no first contact is known."""
    frames = _synthetic_match_frames(gap_period2=False)
    actions = pd.DataFrame({"game_id": 1, "action_id": [0, 1, 2], "period_id": 1, "time_seconds": [0.0, 0.44, 0.6]})
    tracked = bc.add_ball_contacts(actions, frames)  # the other side: the same frames with a track
    assert tracked["first_contact_state"].tolist() == ["contact", "no_contact", "contact"]
    out = bc.add_ball_contacts(actions, frames.assign(speed_source=SPEED_SOURCE_UNAVAILABLE))
    assert out["first_contact_state"].tolist() == ["not_known", "not_known", "not_known"]
    assert out[list(_FIRST_CONTACT_VALUES)].isna().to_numpy().all()


def _states(times: list[float], frames: pd.DataFrame, *, period: int = 1) -> pd.DataFrame:
    actions = pd.DataFrame({"game_id": 1, "action_id": range(len(times)), "period_id": period, "time_seconds": times})
    return bc.add_ball_contacts(actions, frames)


@pytest.mark.parametrize("gone", ["period", "game"])
def test_a_window_of_a_period_with_no_frame_is_not_known(gone):
    """A period that the tracking does not hold (a shoot-out): nothing shows that no player touched the ball."""
    frames = _synthetic_match_frames(gap_period2=False)
    cut = frames[frames["period_id"] == 1] if gone == "period" else frames.assign(game_id=2)
    out = _states([0.0, 0.44, 0.6], cut, period=2)
    assert out["first_contact_state"].tolist() == ["not_known"] * 3
    assert out[list(_FIRST_CONTACT_VALUES)].isna().to_numpy().all()
    whole = _states([0.0, 0.44, 0.6], frames, period=2)  # the other side: the frames hold the period
    assert whole["first_contact_state"].tolist() == ["contact", "no_contact", "contact"]


@pytest.mark.parametrize(
    ("times", "states"),
    [
        ([0.0, 0.1, 0.2, 0.24], ["not_known", "not_known", "no_contact", "contact"]),  # two windows end before 0.2 s
        ([0.1, 0.1, 0.24], ["not_known", "no_contact", "contact"]),  # a window of no length before the frames
        ([0.1, 0.3, 0.5], ["no_contact", "contact", "contact"]),  # the frames show the first window in part
        ([0.2, 0.2, 0.24], ["no_contact", "no_contact", "contact"]),  # no length, at the time of the first frame
        ([0.6, 1.0, 1.2, 1.3], ["contact", "no_contact", "not_known", "not_known"]),  # two windows start after 1.16 s
        ([0.6, 1.16], ["contact", "no_contact"]),  # the open window of the last action starts at the last frame
    ],
    ids=["before", "no_length_before", "part", "no_length_at_the_first_frame", "after", "at_the_last_frame"],
)
def test_a_window_outside_the_frames_of_its_period_is_not_known(times, states):
    """The frames of period 1 go from 0.2 s to 1.16 s, with contacts at 0.4 s and 0.8 s. A window that starts
    before the first frame and ends at or before it, or that starts after the last one, is not known. Each other window
    keeps its answer."""
    frames = _synthetic_match_frames()
    out = _states(times, frames[frames["frame_id"] >= 5])
    assert out["first_contact_state"].tolist() == states
    unseen = out["first_contact_state"] != "contact"
    assert out.loc[unseen, list(_FIRST_CONTACT_VALUES)].isna().to_numpy().all()


def test_a_frame_with_no_time_does_not_change_which_windows_the_frames_show():
    """The frames end at 1.16 s. One frame with no time says nothing about the first and the last time."""
    frames = _synthetic_match_frames()
    frames["time_seconds"] = frames["time_seconds"].mask(frames["frame_id"] == 25)
    with pytest.warns(UserWarning, match="no time_seconds"):
        out = _states([0.6, 1.0, 1.2, 1.3], frames)
    assert out["first_contact_state"].tolist() == ["contact", "no_contact", "not_known", "not_known"]


def test_the_state_column_reads_the_rule_of_the_query():
    """One rule: on every window that the frames show, the column gives the answer of first_contact_in_window."""
    frames = _synthetic_match_frames()
    contacts, gaps = bc.detect_ball_contacts(frames), bc.ball_gap_samples(frames)
    times = [0.0, 0.3, 0.42, 0.44, 0.5, 0.6, 0.72, 0.9]
    ends = [*times[1:], 1e6]
    seen: set[str] = set()
    for period in (1, 2):
        got = _contacts_at(*times, period=period)["first_contact_state"].tolist()
        want = [
            bc.first_contact_in_window(contacts, period, t0, t1, ball_gaps=gaps, game_id=1).state
            for t0, t1 in zip(times, ends, strict=True)
        ]
        assert got == want
        seen |= set(got)
    assert seen == set(bc.FIRST_CONTACT_STATES)  # non-vacuity: each of the three answers occurs


# --------------------------------------------------------------------------- #
# Task 6: reflection registration + contact_source categorical home
# --------------------------------------------------------------------------- #
def test_contact_source_vocab_closed():
    out = bc.detect_ball_contacts(_synthetic_match_frames())
    assert set(out["contact_source"].cat.categories) == set(bc.CONTACT_SOURCE_VALUES)


def test_contact_columns_registered_for_reflection():
    from silly_kicks.reflection import SPADL_REFLECTION_KINDS, TRACKING_REFLECTION_KINDS

    assert TRACKING_REFLECTION_KINDS["contact_x"] == "point_x"
    assert TRACKING_REFLECTION_KINDS["contact_y"] == "point_y"
    assert SPADL_REFLECTION_KINDS["first_contact_x"] == "point_x"
    assert SPADL_REFLECTION_KINDS["first_contact_y"] == "point_y"


# --------------------------------------------------------------------------- #
# Task 2 (TF-79 follow-up): time-based |dv| and detection-quality windows
# (dedup makes the per-period arrays sparse + non-uniform-dt, so fixed frame-count
#  windows span the wrong seconds; these must be derived from tt.)
# --------------------------------------------------------------------------- #
# dense cluster around the touch then a sparse tail (the post-dedup shape); 25 fps nominal
_TT_SPARSE = np.array([0.00, 0.04, 0.08, 0.12, 0.72, 1.32, 1.92])


def test_time_window_bounds_each_side_within_span():
    span = 0.12
    for gp in range(1, len(_TT_SPARSE) - 1):
        lo, hi = bc._time_window(_TT_SPARSE, gp, span)
        assert _TT_SPARSE[gp] - _TT_SPARSE[lo] <= span + 1e-9
        assert _TT_SPARSE[hi - 1] - _TT_SPARSE[gp] <= span + 1e-9


def test_old_frame_count_window_violates_the_seconds_bound():
    # RED-GREEN teeth (ADR-056): the RETIRED semantics were +/- round(span/frame_period) SAMPLES.
    # At 25 fps, span 0.12 s -> +/-3 samples. At gp=3 (t=0.12) that reaches sample 6 (t=1.92) ->
    # 1.80 s on the after side, >> 0.12 s. The new time window must NOT.
    span, frame_period = 0.12, 1.0 / 25.0
    k = max(1, round(span / frame_period))  # 3
    gp = 3
    i1_old = min(len(_TT_SPARSE) - 1, gp + k)
    assert _TT_SPARSE[i1_old] - _TT_SPARSE[gp] > span  # OLD span is wrong (1.80 s > 0.12 s)
    _lo, hi = bc._time_window(_TT_SPARSE, gp, span)
    assert _TT_SPARSE[hi - 1] - _TT_SPARSE[gp] <= span + 1e-9  # NEW is correct


def test_velocity_change_detects_turn_over_the_time_window():
    # +x 10 m/s before the touch, +y 10 m/s after: |dv| = hypot(10, 10) ~= 14.14 over +/-0.12 s
    tt = np.array([0.00, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24])
    bx = np.where(tt <= 0.12, 10.0 * tt, 10.0 * 0.12)
    by = np.where(tt <= 0.12, 0.0, 10.0 * (tt - 0.12))
    dv = bc._velocity_change_at(bx, by, tt, 3, 0.12)
    assert 13.0 < dv < 15.0


def test_time_based_window_matches_old_on_dense_uniform_sampling():
    # regression: on uniform 25 fps the time window == the old +/-3-sample frame-count window
    tt = np.round(np.arange(0.0, 1.0, 0.04), 2)
    lo, hi = bc._time_window(tt, 10, 0.12)
    assert (tt[10] - tt[lo]) <= 0.12 + 1e-9 and (tt[hi - 1] - tt[10]) <= 0.12 + 1e-9
    assert hi - lo == 2 * 3 + 1


# --------------------------------------------------------------------------- #
# Task 3 (TF-79 follow-up): duplicate-frame dedup recovers GS-like under-detection
# --------------------------------------------------------------------------- #
_TRAP_PLAYER = 7  # the receiver of the trap touch at t ~= 0.6 s
_TRAP_T = 0.6


def _trap_frames(dup: bool) -> pd.DataFrame:
    """Ball 12 m/s +x then a sharp SPEED-DROP (trap) to a 1 m/s crawl at player 7 at t=0.6 s.

    The real path is sampled at 0.04 s. ``dup=False`` is the clean 25 fps sampling. ``dup=True``
    samples at 50 fps with every SECOND frame a held duplicate (the GS velocity sawtooth),
    TIME-ALIGNED so the trap still lands at t=0.6 s (dedup collapses the held dups back to the
    clean path).
    """
    dt_real = 0.04
    pts = []
    x, y = 20.0, 34.0
    for _ in range(15):  # approach 0.6 s at 12 m/s +x
        pts.append((x, y))
        x += 12.0 * dt_real
    tx, ty = x, y
    for _ in range(15):  # 1 m/s crawl after the trap
        pts.append((x, y))
        x += 1.0 * dt_real
    fps = 50.0 if dup else 25.0
    dt = 1.0 / fps
    rows = []

    def emit(fid, bx, by):
        rows.append(
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                time_seconds=fid * dt,
                frame_rate=fps,
                player_id=pd.NA,
                team_id="T1",
                is_ball=True,
                x=bx,
                y=by,
                z=0.1,
                z_source="measured",
            )
        )
        rows.append(
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                time_seconds=fid * dt,
                frame_rate=fps,
                player_id=_TRAP_PLAYER,
                team_id="T1",
                is_ball=False,
                x=tx,
                y=ty,
                z=0.0,
                z_source="measured",
            )
        )
        rows.append(
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                time_seconds=fid * dt,
                frame_rate=fps,
                player_id=9,
                team_id="T2",
                is_ball=False,
                x=5.0,
                y=5.0,
                z=0.0,
                z_source="measured",
            )
        )

    fid = 0
    for bx, by in pts:
        emit(fid, bx, by)
        fid += 1
        if dup:
            emit(fid, bx, by)  # held duplicate at +dt -> 50% consecutive-duplicate ball frames
            fid += 1
    df = pd.DataFrame(rows)
    df["player_id"] = df["player_id"].astype("Int64")
    df["team_id"] = df["team_id"].astype("category")
    for c in ("x", "y", "z"):
        df[c] = df[c].astype("float32")
    return df


def _strip_consecutive_dups(frames: pd.DataFrame) -> pd.DataFrame:
    ball = frames[frames["is_ball"]]
    players = frames[~frames["is_ball"]]
    parts = [players]
    for _pid, g in ball.groupby("period_id"):
        g = g.sort_values("frame_id")
        x = g["x"].to_numpy(dtype=float)
        y = g["y"].to_numpy(dtype=float)
        m = np.ones(len(g), dtype=bool)
        m[1:] = np.hypot(np.diff(x), np.diff(y)) > 1e-6
        parts.append(g[m])
    return pd.concat(parts, ignore_index=True)


def _resolved_near(frames: pd.DataFrame, player: int, t: float, tol: float = 0.12) -> bool:
    c = bc.detect_ball_contacts(frames)
    r = c[(c["contact_source"].astype(object) != "unresolved") & (c["player_id"] == player)]
    return bool(((r["time_seconds"] - t).abs() <= tol).any())


def _resolved_keys(frames: pd.DataFrame) -> set:
    c = bc.detect_ball_contacts(frames)
    r = c[(c["contact_source"].astype(object) != "unresolved") & c["player_id"].notna()]
    return {
        (int(p), int(pl), round(float(tt), 2))
        for p, pl, tt in zip(r["period_id"], r["player_id"], r["time_seconds"], strict=True)
    }


def test_trap_touch_detected_without_dups():
    # floor (two-sided): the planted trap touch IS detectable on the clean sampling
    assert _resolved_near(_trap_frames(dup=False), _TRAP_PLAYER, _TRAP_T)


def test_trap_touch_recovered_through_duplicate_frame_sawtooth():
    # recovery: the same touch, buried under 50% consecutive-duplicate ball frames, is recovered
    assert _resolved_near(_trap_frames(dup=True), _TRAP_PLAYER, _TRAP_T)


def test_dedup_does_not_over_collapse_dense_control():
    # GSBC-PLAN-01: deduping must change ONLY the zero-displacement duplicates -> the resolved
    # contact set is IDENTICAL to its explicitly-stripped twin (an over-collapsing dedup fails).
    dense = _trap_frames(dup=True)
    assert _resolved_keys(dense) == _resolved_keys(_strip_consecutive_dups(dense))
    assert _resolved_near(dense, _TRAP_PLAYER, _TRAP_T)


# --------------------------------------------------------------------------- #
# Z2/Z3 (ADR-125): is_aerial reads each height that has a source; aerial_source is its mark
# --------------------------------------------------------------------------- #
def test_is_aerial_reads_a_measured_and_an_estimated_height():
    # contact A is on the ground (z=0.1) and contact B is in the air (z=2.4): both answers must come
    meas = bc.detect_ball_contacts(_synthetic_match_frames())  # tagged z_source="measured"
    assert set(meas["is_aerial"].dropna()) == {True, False}
    for src in ("measured", "estimated"):
        out = bc.detect_ball_contacts(_synthetic_match_frames().assign(z_source=src))
        pd.testing.assert_series_equal(out["is_aerial"], meas["is_aerial"])
        assert set(out["aerial_source"].unique()) == {src}  # the mark


@pytest.mark.parametrize("src", ["absent", None])
def test_is_aerial_has_no_value_from_a_height_with_no_source(src):
    out = bc.detect_ball_contacts(_synthetic_match_frames().assign(z_source=src))
    assert len(out) and out["is_aerial"].isna().all()


def test_is_aerial_has_no_value_where_an_estimated_height_is_missing():
    out = bc.detect_ball_contacts(_synthetic_match_frames().assign(z_source="estimated", z=np.nan))
    assert len(out) and out["is_aerial"].isna().all()
    assert set(out["aerial_source"].unique()) == {"estimated"}


def test_the_first_contact_carries_the_estimated_height_with_its_mark():
    frames = _synthetic_match_frames().assign(z_source="estimated")
    actions = pd.DataFrame(
        {"game_id": 1, "action_id": [1, 2], "period_id": 1, "time_seconds": [0.2, 0.6], "team_id": 100}
    )
    out = bc.add_ball_contacts(actions, frames)
    assert out["first_contact_is_aerial"].tolist() == [False, True]
    assert out["first_contact_aerial_source"].tolist() == ["estimated", "estimated"]


def test_is_aerial_fail_safe_absent_when_z_source_column_missing():
    # GSBC-PLAN-02: a legacy/synthetic caller with no z_source column -> fail-safe "absent" -> NaN,
    # never a false boolean.
    out = bc.detect_ball_contacts(_synthetic_match_frames().drop(columns=["z_source"]))
    assert out["is_aerial"].isna().all()
    assert set(out["aerial_source"].unique()) == {"absent"}


# --------------------------------------------------------------------------- #
# The time step of one frame: one reading for the contact detector and ELASTIC
# --------------------------------------------------------------------------- #
def test_the_frame_step_reads_a_first_finite_rate_that_is_positive():
    assert bc._frame_step(np.array([np.nan, 25.0, 10.0]), np.array([0.0, 0.5, 1.0])) == 1.0 / 25.0


def test_the_frame_step_reads_the_times_where_the_first_finite_rate_is_not_positive():
    times = np.array([0.0, 0.1, 0.2, 0.4])
    assert bc._frame_step(np.array([np.nan, 0.0, 25.0]), times) == float(np.median(np.diff(times)))


def test_the_frame_step_reads_the_median_positive_step_where_there_is_no_rate():
    times = np.array([0.0, 0.1, 0.1, 0.2, np.nan, 0.5, 0.8])
    steps = np.diff(times)
    positive = steps[np.isfinite(steps) & (steps > 0)]
    assert np.median(positive) != np.mean(positive)  # non-vacuity: the steps tell the median from the mean
    assert bc._frame_step(np.array([]), times) == float(np.median(positive))


def test_the_frame_step_is_nan_where_neither_array_gives_a_step():
    assert np.isnan(bc._frame_step(np.array([np.nan]), np.array([1.0])))
    assert np.isnan(bc._frame_step(np.array([]), np.array([])))
    assert np.isnan(bc._frame_step(np.array([-1.0]), np.array([2.0, 2.0])))


def _released_frame_period(fr: np.ndarray, tt: np.ndarray) -> float:
    """The time step that ``detect_ball_contacts`` read in its own body before the shared helper (0.0 where none)."""
    finite_fr = fr[np.isfinite(fr)] if len(fr) else np.array([])
    if len(finite_fr) and finite_fr[0] > 0:
        return 1.0 / float(finite_fr[0])
    dt = np.diff(tt)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    return float(np.median(dt)) if len(dt) else 0.0


def _no_rate_column() -> pd.DataFrame:
    return _synthetic_match_frames().drop(columns="frame_rate")


def _rate_not_positive() -> pd.DataFrame:
    return _synthetic_match_frames().assign(frame_rate=0.0)


@pytest.mark.parametrize(
    "make",
    [_synthetic_match_frames, _no_rate_column, _rate_not_positive, lambda: _trap_frames(dup=True)],
    ids=["rate", "no_rate_column", "rate_not_positive", "held_samples"],
)
def test_the_contact_detector_keeps_its_values(make, monkeypatch):
    frames = make()
    shared = bc.detect_ball_contacts(frames)
    monkeypatch.setattr(bc, "_frame_step", _released_frame_period)
    released = bc.detect_ball_contacts(frames)
    assert len(shared)  # non-vacuity: the input gives contacts
    pd.testing.assert_frame_equal(shared, released, check_exact=True)
