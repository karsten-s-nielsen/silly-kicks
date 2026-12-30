"""add_corner_gk: the defending keeper at the kick and at the first touch, from the frames that show them, else from the
estimate of the provider with a mark."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.corners import CORNER_GK_COLUMNS, CornerKeeperParams, add_corner_gk
from silly_kicks.spadl.config import actiontype_id

_PLACES = {  # at the kick and at the first touch; team A attacks toward x = 105, the corner is on the left (y = 68)
    ("B", "gk", True): ((103.5, 35.0), (101.0, 37.0)),
    ("B", "d1", False): ((100.0, 34.0), (100.0, 34.0)),
    ("A", "a1", False): ((103.0, 36.0), (100.0, 38.0)),
    ("A", "a2", False): ((94.0, 34.0), (100.5, 36.0)),
    ("A", "hidden", False): ((103.5, 35.5), (101.0, 37.5)),
    ("A", "gkA", True): ((5.0, 34.0), (5.0, 34.0)),
}


def corner_table(t_kick=10.0, touch=12.0, side: str | None = "left"):
    return pd.DataFrame(
        {
            "game_id": ["7"],
            "corner_id": [0],
            "period_id": [1],
            "t_kick": [t_kick],
            "t_kick_latest": [touch],
            "touch_x": [99.0],
            "touch_y": [28.0 if side == "right" else 40.0],
            "attacking_team_id": ["A"],
            "corner_side": pd.Series([side], dtype="category"),
        }
    )


def keeper_frames(*, turned=False, right=False, hide=None, drop=(), extra=None):
    """10 frames a second from 8 s to 15 s: each player moves from the first place to the second from 10 s to 12 s.
    ``hide``: {player: the frames without a detection}. ``turned``: the team of the corner attacks toward x = 0."""
    hide = {"hidden": range(0, 200)} | (hide or {})
    rows = []
    for k in range(80, 151):
        w = min(max((k - 100) / 20, 0.0), 1.0)
        for (team, player, keeper), (a, b) in (_PLACES | (extra or {})).items():
            if player in drop:
                continue
            x, y = a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w
            y = 68 - y if right else y
            rows.append(
                {
                    "game_id": "7",
                    "period_id": 1,
                    "frame_id": k,
                    "time_seconds": k / 10,
                    "frame_rate": 10.0,
                    "team_id": team,
                    "player_id": player,
                    "is_goalkeeper": keeper,
                    "is_ball": False,
                    "x": 105 - x if turned else x,
                    "y": 68 - y if turned else y,
                    "visibility": k not in hide.get(player, ()),
                    "source_provider": "skillcorner",
                    "team_attacking_direction": "ltr" if (team == "A") != turned else "rtl",
                }
            )
    return pd.DataFrame(rows)


def _values(out):
    return out[list(CORNER_GK_COLUMNS)].iloc[0]


def _setup(corners, frames, **kw):
    """The source and the mark of the reading at the kick; a missing mark is None."""
    row = _values(add_corner_gk(corners, frames, **kw))
    mark = row["gk_setup_reads_estimate"]
    return row["gk_setup_source"], None if pd.isna(mark) else bool(mark)


def _with_estimates(hidden):
    """No camera sees the keeper in the frames ``hidden``, and the provider puts them 2 m further out there."""
    frames = keeper_frames(hide={"gk": hidden})
    unseen = frames["player_id"].eq("gk") & ~frames["visibility"]
    return frames.assign(x=frames["x"].mask(unseen, frames["x"] - 2.0)), unseen


def test_a_seen_place_goes_first():
    """Three of the six frames nearest to the kick show the keeper: the reading is the one with no estimate at all."""
    frames, unseen = _with_estimates([98, 102, 103])
    out = add_corner_gk(corner_table(), frames)
    pd.testing.assert_frame_equal(out, add_corner_gk(corner_table(), frames[~unseen]), check_exact=True)
    assert _values(out)[["gk_setup_reads_estimate", "gk_touch_reads_estimate"]].tolist() == [False, False]
    all_frames = add_corner_gk(corner_table(), frames.assign(visibility=True))  # the estimates would change the depth
    assert _values(all_frames)["gk_setup_depth_m"] != _values(out)["gk_setup_depth_m"]


def test_a_keeper_in_too_few_frames_has_the_median_over_all_of_them_and_a_mark():
    """The other columns are those of a keeper whom each frame shows; the share says how often the camera did."""
    frames, unseen = _with_estimates([k for k in range(80, 111) if k not in (99, 100)])
    out = _values(add_corner_gk(corner_table(), frames))
    each = _values(add_corner_gk(corner_table(), frames.assign(visibility=frames["visibility"] | unseen)))
    apart = ["gk_setup_reads_estimate", "gk_detected_fraction"]
    pd.testing.assert_series_equal(out.drop(apart), each.drop(apart), check_exact=True)
    assert out["gk_setup_depth_m"] == pytest.approx(3.5) and out["gk_setup_source"] == "computed"
    assert out[["gk_setup_reads_estimate", "gk_touch_reads_estimate"]].tolist() == [True, False]
    assert pd.notna(out["gk_displacement_m"])
    none = _values(add_corner_gk(corner_table(), frames[~unseen]))
    assert out["gk_detected_fraction"] == none["gk_detected_fraction"] < 1.0


def test_the_place_the_near_attackers_and_the_change():
    row = _values(add_corner_gk(corner_table(), keeper_frames()))
    assert (row["gk_setup_source"], row["gk_touch_source"]) == ("computed", "computed")
    assert row["gk_setup_depth_m"] == pytest.approx(1.5, abs=0.2)
    assert row["gk_setup_lateral_m"] == pytest.approx(1.0, abs=0.2)
    assert row["gk_touch_depth_m"] == pytest.approx(4.0, abs=0.2)
    assert row["gk_change_depth_m"] == pytest.approx(2.5, abs=0.3)
    assert row["gk_change_lateral_m"] == pytest.approx(2.0, abs=0.3)
    assert row["gk_displacement_m"] == pytest.approx(np.hypot(2.5, 2.0), abs=0.3)
    # a1 is near at the kick; a1 and a2 are near at the touch; the hidden attacker counts in the upper bound alone
    assert row[["gk_setup_n_attackers_within_2m", "gk_setup_n_attackers_within_2m_max"]].tolist() == [1, 2]
    assert row[["gk_touch_n_attackers_within_2m", "gk_touch_n_attackers_within_2m_max"]].tolist() == [2, 3]


@pytest.mark.parametrize(
    ("player", "x", "y", "expected"),
    [
        (("A", "a2", False), 101.5, 35.0, ["computed", 2, 3]),  # near: 2.0 m from the keeper
        (("A", "a2", False), 101.4, 35.0, ["computed", 1, 2]),
        (("A", "hidden", False), 99.5, 35.0, ["computed", 1, 2]),  # hidden: 2.0 m and the margin of 2.0 m
        (("A", "hidden", False), 99.4, 35.0, ["computed", 1, 1]),
        (("B", "gk", True), 101.0, 40.0, ["computed", 0, 0]),  # 4.0 m from the goal line
        (("B", "gk", True), 100.9, 40.0, ["computed_off_line", 0, 0]),
        (("B", "d1", False), 103.5, 34.0, ["computed", 1, 2]),  # a defender is no attacker
        (("A", "gkA", True), 103.5, 34.0, ["computed", 1, 2]),  # and the keeper of the corner's team is none
    ],
)
def test_the_limits_in_metres(player, x, y, expected):
    """One player stands at another place. The keeper is at (103.5, 35.0) in the other rows, and a1 is near there."""
    row = _values(add_corner_gk(corner_table(), keeper_frames(extra={player: ((x, y), (x, y))})))
    columns = ["gk_setup_source", "gk_setup_n_attackers_within_2m", "gk_setup_n_attackers_within_2m_max"]
    assert row[columns].tolist() == expected
    from_a1 = np.hypot(103.0 - 105.0 + row["gk_setup_depth_m"], 36.0 - 34.0 - row["gk_setup_lateral_m"])
    assert row["gk_setup_nearest_attacker_m"] == pytest.approx(from_a1)  # a1 is the nearest in each row


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("right", [False, True])
def test_the_reading_does_not_depend_on_the_direction_or_on_the_side(turned, right):
    base = _values(add_corner_gk(corner_table(), keeper_frames()))
    out = _values(
        add_corner_gk(corner_table(side="right" if right else "left"), keeper_frames(turned=turned, right=right))
    )
    assert base["gk_setup_lateral_m"] > 0.5  # the probe is off the middle, so a missed turn shows
    for column in CORNER_GK_COLUMNS:
        if pd.isna(base[column]):  # no actions, so no intervention
            assert pd.isna(out[column]), column
            continue
        expected = base[column] if isinstance(base[column], str) else pytest.approx(base[column])
        assert out[column] == expected, column


def test_a_place_needs_three_frames_with_a_detection():
    """The six frames nearest to 10.0 s hold 9.8 s to 10.2 s in each order of a tie."""
    two = keeper_frames(hide={"gk": [k for k in range(80, 151) if k not in (99, 100)]})
    three = keeper_frames(hide={"gk": [k for k in range(80, 151) if k not in (99, 100, 101)]})
    assert _setup(corner_table(), two) == ("computed", True)  # it rests on the estimates too
    assert _setup(corner_table(), three) == ("computed", False)
    # the kick at 10.04 s: 10.3 s is the sixth nearest frame, and 9.7 s is the seventh
    sixth, seventh = (
        keeper_frames(hide={"gk": [k for k in range(80, 151) if k not in (99, 100, last)]}) for last in (103, 97)
    )
    assert _setup(corner_table(t_kick=10.04), sixth) == ("computed", False)
    assert _setup(corner_table(t_kick=10.04), seventh) == ("computed", True)
    one_frame = CornerKeeperParams(window_frames=1, min_frames=1)
    assert _setup(corner_table(), two, params=one_frame) == ("computed", False)


@pytest.mark.parametrize(("last", "source"), [(97, "computed"), (96, "keeper_undetected"), (94, "no_tracking")])
def test_a_frame_more_than_0_5_s_from_the_moment_gives_no_place(last, source):
    """The kick is at 10.0 s and a place needs three frames: 9.5 s is the first one that counts."""
    for frames, mark in ((keeper_frames(), False), (keeper_frames(hide={"gk": range(80, 151)}), True)):
        got = _setup(corner_table(), frames[frames["frame_id"] <= last])
        assert got == (source, mark if source == "computed" else None)


@pytest.mark.parametrize("provider", ["skillcorner", "gradientsports"])
def test_frames_that_do_not_say_whom_the_camera_saw_are_refused(provider):
    frames = keeper_frames().assign(source_provider=provider)
    with pytest.raises(KeyError, match="visibility"):
        add_corner_gk(corner_table(), frames.drop(columns="visibility"))
    with pytest.raises(ValueError, match="visibility"):
        add_corner_gk(corner_table(), frames.assign(visibility=None))


@pytest.mark.parametrize(
    ("change", "source"),
    [
        ({"drop": ("gk",)}, "keeper_absent"),
        ({"extra": {("B", "gk2", True): ((60.0, 30.0), (60.0, 30.0))}}, "keeper_ambiguous"),
        ({"extra": {("B", "gk", True): ((93.0, 40.0), (93.0, 40.0))}}, "computed_off_line"),
    ],
)
def test_the_source_says_why(change, source):
    row = _values(add_corner_gk(corner_table(), keeper_frames(**change)))
    assert row["gk_setup_source"] == source
    assert pd.isna(row["gk_setup_depth_m"]) == (source != "computed_off_line")
    assert pd.isna(row["gk_setup_reads_estimate"]) == (source != "computed_off_line")


def test_the_share_of_the_frames_that_show_the_keeper():
    """The first touch is at 12.0 s, so the window holds the 41 frames from 9.0 s to 13.0 s, both ends included."""
    hidden = keeper_frames(hide={"gk": [89, 90, 100, 130, 131]})
    assert _values(add_corner_gk(corner_table(), keeper_frames()))["gk_detected_fraction"] == 1.0
    assert _values(add_corner_gk(corner_table(), hidden))["gk_detected_fraction"] == pytest.approx(38 / 41)
    none = _values(add_corner_gk(corner_table(), keeper_frames(drop=("gk",))))
    assert pd.isna(none["gk_detected_fraction"])


def test_the_corners_of_two_periods_read_the_frames_of_their_own():
    """The first touch comes from ``touch_x``, ``touch_y``: the same place in each period gives the same distance."""
    later = keeper_frames(hide={"gk": range(80, 151)}).assign(period_id=2)
    frames = pd.concat([keeper_frames(), later, keeper_frames().assign(period_id=3)], ignore_index=True)
    corners = pd.concat([corner_table().assign(period_id=p, corner_id=p) for p in (1, 2, 3)], ignore_index=True)
    out = add_corner_gk(corners, frames)
    alone = _values(add_corner_gk(corner_table(), keeper_frames()))
    for column in ("gk_touch_to_contact_m", "gk_touch_depth_m", "gk_detected_fraction"):
        assert out[column].drop(index=1).tolist() == pytest.approx([alone[column]] * 2), column
    assert out["gk_touch_reads_estimate"].tolist() == [False, True, False]


def test_a_corner_with_no_first_touch_reads_the_window_2_s_after_its_kick():
    """The kick is at 10.0 s, so the window holds the 41 frames from 9.0 s to 13.0 s. A corner with no kick has none."""
    corners = corner_table(touch=np.nan)
    hidden = keeper_frames(hide={"gk": [89, 100, 131]})  # one frame inside, and the next one on each side
    assert _values(add_corner_gk(corners, hidden))["gk_detected_fraction"] == pytest.approx(40 / 41)
    assert _values(add_corner_gk(corners, hidden))["gk_touch_source"] == "moment_not_known"
    event_first = corners.assign(t_kick=8.5, t_kick_ball=10.0)  # DFL: the window starts from the kick of the ball
    assert _values(add_corner_gk(event_first, hidden))["gk_detected_fraction"] == pytest.approx(40 / 41)
    assert pd.isna(_values(add_corner_gk(corners.assign(t_kick=np.nan), hidden))["gk_detected_fraction"])


def test_a_frame_with_no_player_row_shows_no_keeper():
    """The window of 4 s has 40 steps. Ten of its frames have no row: 31 frames of 40, and not 31 of 31."""
    frames = keeper_frames()
    gap = frames[~frames["frame_id"].between(95, 104)]
    assert _values(add_corner_gk(corner_table(), gap))["gk_detected_fraction"] == pytest.approx(31 / 40)
    # a window with no gap reads 1.0, also when its length is no whole number of frames
    odd = CornerKeeperParams(detected_before_s=2.99, detected_after_s=0.99)
    assert _values(add_corner_gk(corner_table(), frames, params=odd))["gk_detected_fraction"] == 1.0
    # the period ends 0.5 s after the touch: the window ends there too
    cut = frames[frames["frame_id"] <= 125]
    assert _values(add_corner_gk(corner_table(), cut))["gk_detected_fraction"] == 1.0
    assert pd.isna(_values(add_corner_gk(corner_table(), frames.drop(columns="frame_rate")))["gk_detected_fraction"])


@pytest.mark.parametrize("column", ["t_outcome", "source_provider", "original_event_id"])
def test_a_corner_table_without_a_column_gives_missing_values_and_no_error(column):
    """A table with no windows, or stored by an earlier release. A claim that is found needs no provider name."""
    claim = {"game_id": "7", "action_id": 3, "period_id": 1, "team_id": "B", "time_seconds": 12.5}
    actions = pd.DataFrame([claim | {"type_id": actiontype_id["keeper_claim"]}])
    corners = corner_table().assign(source_provider="statsbomb", t_outcome=16.0, original_event_id="e1")
    frames = keeper_frames()
    picture = frames[frames["frame_id"] == 100].assign(source_provider="snapshot", original_event_id="e1")
    for table, first in (
        (frames, "computed"),
        (picture, "no_tracking" if column == "original_event_id" else "computed"),
    ):
        found = _values(add_corner_gk(corners.drop(columns=column), table, actions=actions))
        none = _values(add_corner_gk(corners.drop(columns=column), table, actions=actions.iloc[:0]))
        assert found["gk_setup_source"] == none["gk_setup_source"] == first
        assert pd.isna(found["gk_intervention"]) if column == "t_outcome" else found["gk_intervention"]
        assert not none["gk_intervention"] if column == "original_event_id" else pd.isna(none["gk_intervention"])


def test_each_game_of_a_table_has_its_own_frame_rate():
    """The same gap at 10 and at 5 frames a second: 31 frames of 40 and 16 of 20, in one table as alone."""
    fast = keeper_frames()
    fast = fast[~fast["frame_id"].between(95, 104)]
    slow = fast[fast["frame_id"] % 2 == 0].assign(frame_rate=5.0, game_id="8")
    corners = pd.concat([corner_table(), corner_table().assign(game_id="8")], ignore_index=True)
    for frames, ids in [(order, ids) for order in ([fast, slow], [slow, fast]) for ids in (str, "category")]:
        out = add_corner_gk(corners.astype({"game_id": ids}), pd.concat(frames, ignore_index=True))
        assert out["gk_detected_fraction"].tolist() == pytest.approx([31 / 40, 16 / 20])


@pytest.mark.parametrize(
    ("moment", "shown", "other"),
    [("setup", "t_kick_ball", "t_kick"), ("touch", "first_contact_time", "t_kick_latest")],
)
def test_the_time_that_the_ball_shows_comes_before_the_other_one(moment, shown, other):
    """A DFL event comes before its kick, and the attackers run in that time. The first contact comes before the start
    of the first possession."""

    def read(**times):
        return _values(add_corner_gk(corner_table().assign(**times), keeper_frames())).filter(like=f"gk_{moment}_")

    early, late = read(**{other: 8.5}), read(**{other: 11.0})
    assert not early.equals(late)
    pd.testing.assert_series_equal(read(**{other: 8.5, shown: 11.0}), late)
    pd.testing.assert_series_equal(read(**{other: 8.5, shown: np.nan}), early)


@pytest.mark.parametrize("turned", [False, True])
def test_the_distance_to_the_first_touch(turned):
    """The start of the possession gives the place, and the ball gives it where a provider shows the contact."""
    frames = keeper_frames(turned=turned)
    row = _values(add_corner_gk(corner_table(), frames))
    assert row["gk_setup_to_contact_m"] == pytest.approx(np.hypot(4.5, 5.0), abs=0.2)
    assert row["gk_touch_to_contact_m"] == pytest.approx(np.hypot(2.0, 3.0), abs=0.2)
    x, y = (4.0, 28.0) if turned else (101.0, 40.0)
    ball = frames[frames["frame_id"].eq(120)].head(1).assign(is_ball=True, player_id=None, team_id=None, x=x, y=y)
    row = _values(add_corner_gk(corner_table().assign(first_contact_time=12.0), pd.concat([frames, ball])))
    assert row["gk_touch_to_contact_m"] == pytest.approx(3.0, abs=0.2)


@pytest.mark.parametrize(
    ("provider", "rows", "expected"),
    [
        ("statsbomb", [("B", "keeper_punch", 12.0), ("B", "keeper_claim", 14.0)], "punch"),
        ("statsbomb", [("A", "keeper_claim", 12.0), ("B", "keeper_save", 12.0), ("B", "keeper_claim", 16.1)], "none"),
        ("sportec", [("B", "keeper_pick_up", 10.0)], "pick_up"),
        ("sportec", [], None),
        ("statsbomb", [("B", "keeper_claim", np.nan), ("B", "keeper_punch", 12.0)], "punch"),
        ("statsbomb", [("B", "keeper_punch", 12.0), ("B", "keeper_claim", 12.0)], "punch"),
        ("statsbomb", [("B", "keeper_claim", 9.9), ("B", "keeper_punch", 16.0)], "punch"),  # from the kick to 16.0 s
        ("statsbomb", [("B", "keeper_claim", 12.0, 2)], "none"),  # in the other period
    ],
)
def test_the_first_intervention_of_the_keeper(provider, rows, expected):
    """A save, an action of the other keeper and an action after the window are none. No row means no intervention only
    where the provider names each one."""
    actions = pd.DataFrame(
        [("7", i, (*p, 1)[0], t, actiontype_id[k], s) for i, (t, k, s, *p) in enumerate(rows)],  # p: another period
        columns=["game_id", "action_id", "period_id", "team_id", "type_id", "time_seconds"],
    ).iloc[::-1]  # the order of the caller's rows says nothing: at one time, the lower action_id is first
    corners = corner_table().assign(source_provider=provider, t_outcome=16.0)
    row = _values(add_corner_gk(corners, keeper_frames(), actions=actions))
    found = None if pd.isna(row["gk_intervention_type"]) else row["gk_intervention_type"]
    assert found == expected
    assert pd.isna(row["gk_intervention"]) if expected is None else row["gk_intervention"] == (expected != "none")


def test_the_picture_of_the_kick_gives_the_reading_at_the_kick_alone():
    """A StatsBomb corner has the picture of its own event. A second event of the same time has another picture."""
    kick = keeper_frames().query("frame_id == 100").assign(source_provider="snapshot", original_event_id="corner")
    other = kick.assign(original_event_id="other", player_id=kick["player_id"] + "x", x=kick["x"] - 3.0, frame_id=101)
    corners = corner_table().assign(original_event_id="corner")
    row = _values(add_corner_gk(corners, pd.concat([kick, other], ignore_index=True)))
    assert (row["gk_setup_source"], row["gk_touch_source"]) == ("computed", "no_tracking")
    assert row["gk_setup_depth_m"] == pytest.approx(1.5)
    assert not row["gk_setup_reads_estimate"] and pd.isna(row["gk_touch_reads_estimate"])
    # the picture shows a1 and the attacker with no detection flag
    assert row["gk_setup_n_attackers_within_2m"] == 2 and pd.isna(row["gk_setup_n_attackers_within_2m_max"])


def test_a_corner_with_no_kick_and_no_side_has_the_reading_of_the_touch_and_no_lateral_place():
    row = _values(add_corner_gk(corner_table(t_kick=np.nan, side=None), keeper_frames()))
    assert (row["gk_setup_source"], row["gk_touch_source"]) == ("moment_not_known", "computed")
    assert row["gk_touch_depth_m"] == pytest.approx(4.0, abs=0.2) and pd.isna(row["gk_touch_lateral_m"])


@pytest.mark.parametrize(("x", "source"), [(77.5, "keeper_clamped"), (77.6, "computed_off_line")])
def test_a_gradient_sports_keeper_at_the_clamp_has_no_reading(x, source):
    frames = keeper_frames(extra={("B", "gk", True): ((x, 34.0), (104.5, 34.0))})
    row = _values(add_corner_gk(corner_table(), frames.assign(source_provider="gradientsports")))
    assert (row["gk_setup_source"], row["gk_touch_source"]) == (source, "computed")
    assert _values(add_corner_gk(corner_table(), frames))["gk_setup_source"] == "computed_off_line"  # SkillCorner
    unseen = frames.assign(source_provider="gradientsports", visibility=frames["player_id"].ne("gk"))
    assert _setup(corner_table(), unseen) == (source, None if source == "keeper_clamped" else True)


def test_a_corner_reads_the_frames_of_its_own_game():
    """Two games share the period, the times and the teams; the keeper of the second stands at another place."""
    one, two = corner_table(), corner_table().assign(game_id="8")
    near, far = keeper_frames(), keeper_frames(extra={("B", "gk", True): ((102.0, 34.0), (102.0, 34.0))})
    far = far.assign(game_id="8")
    alone = pd.concat([add_corner_gk(two, far), add_corner_gk(one, near)], ignore_index=True)
    assert alone["gk_setup_depth_m"].nunique() == 2
    both = pd.concat([two, one], ignore_index=True)
    pd.testing.assert_frame_equal(add_corner_gk(both, pd.concat([near, far], ignore_index=True)), alone)
    row = _values(add_corner_gk(two, near))
    assert (row["gk_setup_source"], row["gk_touch_source"]) == ("no_tracking", "no_tracking")
    # the games can give different source values: the types of the columns stay those of the contract
    mixed = add_corner_gk(both, near)
    assert mixed["gk_setup_source"].tolist() == ["no_tracking", "computed"]
    assert {c: str(mixed[c].dtype) for c in CORNER_GK_COLUMNS} == dict(CORNER_GK_COLUMNS)


def test_the_corner_table_keeps_its_rows_their_order_and_the_index():
    """Also a table that a caller sorted, filtered or labelled twice, one with no row, and one with the columns."""
    two = pd.concat([corner_table(), corner_table(t_kick=11.0, touch=12.5).assign(corner_id=1)], ignore_index=True)
    one_game, frames = add_corner_gk(two, keeper_frames()), keeper_frames()
    assert one_game["gk_setup_depth_m"].nunique() == 2
    pd.testing.assert_frame_equal(add_corner_gk(two[::-1], frames), one_game[::-1])
    corners = pd.concat([two, two.assign(game_id="8")], ignore_index=True)
    frames = pd.concat([frames, frames.assign(game_id="8")], ignore_index=True)
    out, labels = add_corner_gk(corners, frames), [5, 5, 1]
    mixed = add_corner_gk(corners.iloc[[3, 0, 2]].set_axis(labels), frames)
    pd.testing.assert_frame_equal(mixed, out.iloc[[3, 0, 2]].set_axis(labels))
    pd.testing.assert_frame_equal(add_corner_gk(out, frames), out)
    pd.testing.assert_frame_equal(add_corner_gk(corners[:0], frames), out[:0], check_categorical=False)


def test_a_row_with_no_time_stays_in_its_frame():
    """The keeper's row at the kick has no time: each reading is as with it. A keeper with no row there has another."""
    frames, corner = keeper_frames(), corner_table()
    at_kick = frames["player_id"].eq("gk") & frames["frame_id"].between(98, 103)
    whole = add_corner_gk(corner, frames)
    lost = frames.assign(time_seconds=frames["time_seconds"].mask(at_kick))
    pd.testing.assert_frame_equal(add_corner_gk(corner, lost), whole)
    assert add_corner_gk(corner, frames[~at_kick])["gk_setup_source"].tolist() != whole["gk_setup_source"].tolist()


def test_a_team_with_no_direction_has_no_reading_and_says_so():
    row = _values(add_corner_gk(corner_table(), keeper_frames().assign(team_attacking_direction=None)))
    assert (row["gk_setup_source"], row["gk_touch_source"]) == ("direction_unresolved", "direction_unresolved")
