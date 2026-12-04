"""The time step `sync_action_times` and `restart_gaps` (ADR-135; action-time repair spec r15 sections 4.3, 4.4, 4.17).

Rule 1 ELASTIC for `"event"` rows; rule 2 the corner and penalty kick inside the row's gap; rule 3 the dribble
midpoint; rule 4 the chronological order. `restart_gaps` reads the gaps from the table before any rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking import _action_time
from silly_kicks.tracking._action_time import restart_gaps, sync_action_times

_T = spadlconfig.actiontype_id
_R = spadlconfig.result_id
_FPS = 10.0


def _act(**kw) -> dict:
    row = {
        "game_id": 1,
        "period_id": 1,
        "team_id": "A",
        "player_id": "p",
        "start_x": 50.0,
        "start_y": 34.0,
        "end_x": 55.0,
        "end_y": 34.0,
        "type_id": _T["pass"],
        "result_id": _R["success"],
        "bodypart_id": 0,
        "action_provenance": "native",
        "time_source": "tracking",
    }
    row.update(kw)
    return row


def _actions(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["action_id"] = np.arange(len(df))
    if "original_event_id" not in df.columns:
        df["original_event_id"] = [f"e{i}" for i in range(len(df))]
    return df


def _ball(points: list[tuple[float, float, float]], *, visible: object = True, period: int = 1) -> pd.DataFrame:
    """Ball frames (t, x, y) at 10 fps."""
    t, x, y = (np.asarray(v, dtype=float) for v in zip(*points, strict=True))
    n = len(t)
    return pd.DataFrame(
        {
            "game_id": 1,
            "period_id": period,
            "frame_id": np.arange(n) + int(t[0] * _FPS),
            "time_seconds": t,
            "frame_rate": _FPS,
            "player_id": pd.array([pd.NA] * n, dtype="Int64"),
            "team_id": None,
            "is_ball": True,
            "is_goalkeeper": False,
            "x": x,
            "y": y,
            "visibility": [visible] * n,
            "source_provider": "skillcorner",
        }
    )


def _path(t0: float, t1: float, x: float, y: float) -> list[tuple[float, float, float]]:
    return [(round(t, 2), x, y) for t in np.arange(t0, t1 + 1e-9, 1 / _FPS)]


def _rest_and_kick(t_rest: float, t_kick: float, x: float, y: float, *, then_to: tuple[float, float]) -> list[tuple]:
    pts = _path(t_rest, t_kick, x, y)
    pts += [
        (round(t_kick + k / _FPS, 2), x + (then_to[0] - x) * k / 10, y + (then_to[1] - y) * k / 10)
        for k in range(1, 11)
    ]
    return pts


def _of_type(df: pd.DataFrame, name: str) -> pd.DataFrame:
    return df[df["type_id"] == _T[name]]


def _corner_match(*, source: str = "placeholder", visible: object = True, rest_inside_b: bool = False) -> tuple:
    """a (native, ends 10 s), the derived corner (b receives at 40 s), b (native)."""
    actions = _actions(
        [
            _act(time_seconds=10.0, original_event_id="a"),
            _act(
                time_seconds=40.0 - (0.02 if source == "placeholder" else 0.03),
                original_event_id="b",
                type_id=_T["corner_crossed"],
                action_provenance="derived",
                time_source=source,
                player_id=pd.NA,
                start_x=105.0,
                start_y=0.0,
                end_x=95.0,
                end_y=30.0,
            ),
            _act(time_seconds=45.0, original_event_id="b", start_x=95.0, start_y=30.0),
        ]
    )
    pts = _path(10.0, 20.0, 60.0, 30.0)  # play before
    if rest_inside_b:
        pts += _rest_and_kick(40.5, 43.0, 104.5, 0.5, then_to=(95.0, 30.0))  # a rest and release after b's reception
    else:
        pts += _rest_and_kick(30.0, 33.0, 104.5, 0.5, then_to=(95.0, 30.0))
    return actions, _ball(pts, visible=visible)


# --- refusal and ELASTIC ----------------------------------------------------------------------------------------


def test_a_game_id_spelled_two_ways_is_one_game() -> None:
    """One id spelled two ways is one id (ADR-019; the id gate's ``2-game`` case): 1 and "1" are one game."""
    actions, frames = _corner_match()
    mixed = actions.copy()
    mixed["game_id"] = mixed["game_id"].astype(object)
    mixed.loc[1, "game_id"] = "1"
    base, got = sync_action_times(actions, frames), sync_action_times(mixed, frames)
    assert got["action_id"].tolist() == base["action_id"].tolist() == [0, 1, 2]
    assert got["time_seconds"].tolist() == base["time_seconds"].tolist()
    assert got["original_event_id"].tolist() == base["original_event_id"].tolist()


def test_a_missing_game_id_does_not_raise() -> None:
    """A missing game id matches no other game (ADR-003; the id gate's ``pdna-game`` case): no raise, no row lost."""
    actions, frames = _corner_match()
    a = actions.copy()
    a["game_id"] = a["game_id"].astype("Int64")
    a.loc[2, "game_id"] = pd.NA
    out = sync_action_times(a, frames)
    assert len(out) == len(a)
    assert out["action_id"].notna().all()


def test_a_restart_with_no_period_has_no_gap_and_does_not_raise() -> None:
    """A row with no period is out of the match (owner ruling 135; the id gate's ``nan-period`` case): a derived
    restart without a period has no gap, and the time step keeps it as it is."""
    actions, frames = _corner_match()
    a = actions.copy()
    a["period_id"] = a["period_id"].astype("float64")
    a.loc[1, "period_id"] = np.nan  # the derived corner
    assert restart_gaps(a, frames).empty
    # with a second game whose corner has its period, the step still runs over the period-less one
    a2, f2 = a.assign(game_id=2, period_id=1.0), frames.assign(game_id=2)
    both, both_frames = pd.concat([a, a2], ignore_index=True), pd.concat([frames, f2], ignore_index=True)
    assert len(restart_gaps(both, both_frames)) == 1
    for table, tracking in ((a, frames), (both, both_frames)):
        out = sync_action_times(table, tracking)
        assert len(out) == len(table)
        no_period = out["original_event_id"].eq("b") & out["period_id"].isna()
        assert out.loc[no_period, "time_source"].tolist() == ["placeholder"]


def test_frames_with_a_game_id_spelled_two_ways_are_one_game() -> None:
    """One frame game id spelled two ways is one game (ADR-019; Reviewer B, B-PD-MERGE-C1): the period bounds and the
    ball path read every frame of the game, not the last spelling's frames only."""
    from silly_kicks.tracking._action_time import _ball_by_period, _period_bounds

    _, frames = _corner_match()
    mixed = frames.copy()
    mixed["game_id"] = mixed["game_id"].astype(object)
    mixed.loc[: len(mixed) // 2, "game_id"] = "1"
    assert _period_bounds(mixed) == _period_bounds(frames)
    base, got = _ball_by_period(frames), _ball_by_period(mixed)
    assert got.keys() == base.keys()
    for key, (t, x, y, fps) in base.items():
        gt, gx, gy, gfps = got[key]
        np.testing.assert_array_equal(gt, t)
        np.testing.assert_array_equal(gx, x)
        np.testing.assert_array_equal(gy, y)
        assert gfps == fps


def test_refuses_a_table_without_time_source() -> None:
    actions, frames = _corner_match()
    with pytest.raises(ValueError, match="time_source"):
        sync_action_times(actions.drop(columns=["time_source"]), frames)


def test_elastic_is_skipped_without_an_event_row(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*_a, **_k):
        raise AssertionError("ELASTIC ran")

    monkeypatch.setattr(_action_time, "align_events_to_frames", _fail)
    actions, frames = _corner_match()
    sync_action_times(actions, frames)


def test_an_aligned_event_row_becomes_elastic_and_an_unaligned_one_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    actions = _actions([_act(time_seconds=10.0, time_source="event"), _act(time_seconds=20.0, time_source="event")])
    frames = _ball(_path(0.0, 30.0, 50.0, 34.0))

    def _align(acts, _frames, **_k):
        return pd.DataFrame({"action_id": acts["action_id"], "elastic_frame_id": [120, np.nan]})

    monkeypatch.setattr(_action_time, "align_events_to_frames", _align)
    out = sync_action_times(actions, frames)
    assert out["time_source"].tolist() == ["elastic", "event"]
    assert out["time_seconds"].tolist() == [pytest.approx(12.0), 20.0]


# --- the corner kick --------------------------------------------------------------------------------------------


def test_corner_kick_from_a_seen_rest_and_release() -> None:
    actions, frames = _corner_match()
    out = sync_action_times(actions, frames)
    corner = out[out["action_provenance"] == "derived"].iloc[0]
    assert corner["time_source"] == "kick"
    assert corner["time_seconds"] == pytest.approx(33.0)
    assert (corner["start_x"], corner["start_y"]) == (104.5, 0.5)


def test_undetected_ball_frames_give_no_kick() -> None:
    actions, frames = _corner_match(visible=False)
    corner = sync_action_times(actions, frames).query("action_provenance == 'derived'").iloc[0]
    assert corner["time_source"] == "placeholder"


def test_all_null_visibility_gives_no_kick() -> None:
    actions, frames = _corner_match(visible=None)
    corner = sync_action_times(actions, frames).query("action_provenance == 'derived'").iloc[0]
    assert corner["time_source"] == "placeholder"


def test_a_corner_kick_keeps_its_reception_end_and_takes_the_15_m_subtype() -> None:
    actions, frames = _corner_match()
    corner = sync_action_times(actions, frames).query("action_provenance == 'derived'").iloc[0]
    assert (corner["end_x"], corner["end_y"]) == (95.0, 30.0)  # the reception, kept
    assert corner["type_id"] == _T["corner_crossed"]  # 31 m from the rest point
    near = actions.copy()
    near.loc[1, ["end_x", "end_y"]] = [100.0, 4.0]
    near.loc[2, ["start_x", "start_y"]] = [100.0, 4.0]
    pts = _path(10.0, 20.0, 60.0, 30.0) + _rest_and_kick(30.0, 33.0, 104.5, 0.5, then_to=(100.0, 4.0))
    corner = sync_action_times(near, _ball(pts)).query("action_provenance == 'derived'").iloc[0]
    assert (corner["end_x"], corner["end_y"]) == (100.0, 4.0)
    assert corner["type_id"] == _T["corner_short"]  # within 15 m of the rest point, by the restart team


def test_a_rest_inside_b_is_never_a_kick() -> None:
    actions, frames = _corner_match(rest_inside_b=True)
    corner = sync_action_times(actions, frames).query("action_provenance == 'derived'").iloc[0]
    assert corner["time_source"] == "placeholder"


def test_a_first_possession_corner_keeps_its_end_and_is_retyped() -> None:
    actions, frames = _corner_match()
    corner = sync_action_times(actions, frames).query("action_provenance == 'derived'").iloc[0]
    assert (corner["end_x"], corner["end_y"]) == (95.0, 30.0)
    assert corner["type_id"] == _T["corner_crossed"]  # 30 m from the rest point: crossed


def _with_follower(actions: pd.DataFrame, type_name: str) -> pd.DataFrame:
    """Insert the restart that follows an "after"-only corner in the same gap (keyed to b, as the corner is)."""
    follower = _act(
        time_seconds=39.98,
        original_event_id="b",
        type_id=_T[type_name],
        action_provenance="derived",
        time_source="placeholder",
        player_id=pd.NA,
    )
    out = pd.concat([actions.iloc[:2], pd.DataFrame([follower]), actions.iloc[2:]], ignore_index=True)
    out["action_id"] = np.arange(len(out))
    return out


def test_an_order_only_corner_with_a_kick_takes_its_rest_point_as_its_end() -> None:
    actions, frames = _corner_match(source="order_only")
    actions = _with_follower(actions, "goalkick")  # the follower cannot rest at a flag
    corner = _of_type(sync_action_times(actions, frames), "corner_crossed").iloc[0]
    assert corner["time_source"] == "kick"
    assert (corner["end_x"], corner["end_y"]) == (corner["start_x"], corner["start_y"])


def test_an_order_only_corner_followed_by_a_throw_in_needs_a_later_run() -> None:
    actions, frames = _corner_match(source="order_only")
    actions = _with_follower(actions, "throw_in")
    corner = _of_type(sync_action_times(actions, frames), "corner_crossed").iloc[0]
    assert corner["time_source"] == "order_only"  # the flag run is the last run: it may be the throw-in's


# --- the penalty kick and the gaps ------------------------------------------------------------------------------


def _penalty_actions() -> pd.DataFrame:
    """a (native, 10 s), the derived penalty (b receives at 85 s), b (native)."""
    return _actions(
        [
            _act(time_seconds=10.0, original_event_id="a"),
            _act(
                time_seconds=79.98,
                original_event_id="b",
                type_id=_T["shot_penalty"],
                action_provenance="derived",
                time_source="placeholder",
                start_x=94.0,
                start_y=34.0,
                end_x=94.0,
                end_y=34.0,
            ),
            _act(time_seconds=85.0, original_event_id="b"),
        ]
    )


def test_penalty_kick_at_the_mark_takes_the_last_run() -> None:
    pts = _rest_and_kick(40.0, 42.0, 93.8, 34.1, then_to=(105.0, 34.0))  # a kick that is retaken
    pts += _rest_and_kick(60.0, 62.0, 94.2, 33.9, then_to=(105.0, 36.0))
    pen = _of_type(sync_action_times(_penalty_actions(), _ball(pts)), "shot_penalty").iloc[0]
    assert pen["time_source"] == "kick"
    assert pen["time_seconds"] == pytest.approx(62.0)
    assert (pen["start_x"], pen["start_y"]) == pytest.approx((94.2, 33.9))  # the last rest, not the first
    assert (pen["end_x"], pen["end_y"]) == (pen["start_x"], pen["start_y"])


def test_restart_gaps_period_start_and_period_end() -> None:
    actions = _actions(
        [
            _act(
                time_seconds=4.98,
                original_event_id="b",
                type_id=_T["corner_crossed"],
                action_provenance="derived",
                time_source="placeholder",
            ),
            _act(time_seconds=5.0, original_event_id="b"),
            _act(time_seconds=2700.0, original_event_id="z"),
            _act(
                time_seconds=2700.01,
                original_event_id="z",
                type_id=_T["shot_penalty"],
                action_provenance="derived",
                time_source="order_only",
            ),
        ]
    )
    frames = _ball(_path(0.0, 2.0, 50.0, 34.0) + _path(2710.0, 2712.0, 50.0, 34.0))
    gaps = restart_gaps(actions, frames).set_index("kind")
    assert gaps.loc["corner", "gap_start"] == 0.0  # the period's first frame
    assert gaps.loc["corner", "gap_end"] == pytest.approx(5.0)
    assert gaps.loc["penalty", "gap_start"] == 2700.0
    assert gaps.loc["penalty", "gap_end"] == pytest.approx(2712.0)  # the period's last frame
    assert bool(gaps.loc["penalty", "period_end"])


# --- the other rules --------------------------------------------------------------------------------------------


def test_a_dribble_takes_the_midpoint_and_the_order_is_rebuilt() -> None:
    actions = _actions(
        [
            _act(time_seconds=10.0),
            _act(time_seconds=11.0, type_id=_T["dribble"], action_provenance="derived", time_source="derived"),
            _act(time_seconds=20.0),
            _act(time_seconds=15.0),
        ]
    )
    out = sync_action_times(actions, _ball(_path(0.0, 30.0, 50.0, 34.0)))
    assert out["time_seconds"].is_monotonic_increasing
    assert out["action_id"].tolist() == [0, 1, 2, 3]
    assert out.loc[out["type_id"] == _T["dribble"], "time_seconds"].tolist() == [pytest.approx(15.0)]


def test_a_match_without_tracking_keeps_every_unmeasured_source() -> None:
    actions, _ = _corner_match()
    out = sync_action_times(actions, _ball([(0.0, 0.0, 0.0)]).iloc[0:0])
    assert out.query("action_provenance == 'derived'")["time_source"].tolist() == ["placeholder"]


def test_the_step_keeps_the_key_of_every_row() -> None:
    actions, frames = _corner_match()
    out = sync_action_times(actions, frames)

    def keys(df: pd.DataFrame) -> list:
        return sorted(
            zip(
                df["original_event_id"],
                df["action_provenance"],
                df["type_id"].map(spadlconfig.actiontypes.__getitem__).str.split("_").str[0],
                strict=True,
            )
        )

    assert keys(out) == keys(actions)


def test_a_restart_after_a_period_change_starts_its_gap_at_the_period_first_frame() -> None:
    # a, the row before the corner, ends in the previous period: the gap starts at this period's first frame
    actions = _actions(
        [
            _act(time_seconds=2000.0, original_event_id="a", period_id=1, team_id="B"),
            _act(
                time_seconds=9.98,
                original_event_id="b",
                period_id=2,
                type_id=_T["corner_crossed"],
                action_provenance="derived",
                time_source="placeholder",
                start_x=105.0,
                start_y=68.0,
                end_x=100.0,
                end_y=4.0,
            ),
            _act(time_seconds=12.0, original_event_id="b", period_id=2),
        ]
    )
    frames = pd.concat(
        [_ball(_path(1990.0, 2000.0, 50.0, 34.0), period=1), _ball(_path(0.0, 15.0, 50.0, 34.0), period=2)]
    )
    gaps = restart_gaps(actions, frames)
    assert gaps["gap_start"].tolist() == [pytest.approx(0.0)]
    assert gaps["gap_end"].tolist() == [pytest.approx(10.0)]


def test_the_step_is_pure() -> None:
    actions, frames = _corner_match()
    before = actions.copy(deep=True)
    sync_action_times(actions, frames)
    pd.testing.assert_frame_equal(actions, before)


_DTYPE_MIXES = pytest.mark.parametrize(
    ("actions_id", "frames_id"),
    [(7.0, np.int64(7)), (np.int64(7), 7.0)],
    ids=["float-actions-int-frames", "int-actions-float-frames"],
)


@_DTYPE_MIXES
def test_elastic_runs_with_a_game_id_of_another_dtype_on_the_frames(monkeypatch, actions_id, frames_id) -> None:
    # ADR-019: 7.0 on one table and 7 on the other are one match, so the match's frames reach ELASTIC
    actions = _actions([_act(time_seconds=10.0, time_source="event"), _act(time_seconds=20.0, time_source="event")])
    frames = _ball(_path(0.0, 30.0, 50.0, 34.0))
    actions["game_id"], frames["game_id"] = actions_id, frames_id
    seen: list[int] = []

    def _align(acts, frs, **_k):
        seen.append(len(frs))
        return pd.DataFrame({"action_id": acts["action_id"], "elastic_frame_id": [120, np.nan]})

    monkeypatch.setattr(_action_time, "align_events_to_frames", _align)
    out = sync_action_times(actions, frames)
    assert seen and seen[0] > 0
    assert out["time_source"].tolist() == ["elastic", "event"]


@_DTYPE_MIXES
def test_a_kick_is_found_with_a_game_id_of_another_dtype_on_the_frames(actions_id, frames_id) -> None:
    # a str() join renders "7.0" against "7" and silently loses the kick
    actions, frames = _corner_match()
    actions["game_id"], frames["game_id"] = actions_id, frames_id
    corner = sync_action_times(actions, frames).query("action_provenance == 'derived'").iloc[0]
    assert corner["time_source"] == "kick"
    assert corner["time_seconds"] == pytest.approx(33.0)


def test_object_visibility_with_missing_values_raises_no_future_warning() -> None:
    # fillna(False) on an object column with missing values warns ("Downcasting object dtype arrays on .fillna")
    import warnings

    actions, frames = _corner_match()
    frames["visibility"] = pd.Series([True if i % 7 else None for i in range(len(frames))], dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        out = sync_action_times(actions, frames)
    assert len(out) == len(actions)


def test_order_only_corner_goal_kick_follower_ignores_an_inferred_defensive_row_of_b() -> None:
    # an inferred defensive row of b carries b's event id too; it is no restart, so the goal-kick follower decides
    actions, frames = _corner_match(source="order_only")
    actions = _with_follower(actions, "goalkick")
    inferred = _act(
        time_seconds=40.0, original_event_id="b", type_id=_T["interception"], team_id="B", action_provenance="derived"
    )
    actions = pd.concat([actions, pd.DataFrame([inferred])], ignore_index=True)
    actions["action_id"] = np.arange(len(actions))
    corner = _of_type(sync_action_times(actions, frames), "corner_crossed").iloc[0]
    assert corner["time_source"] == "kick"


def test_paired_penalty_rest_inside_b_is_not_a_kick() -> None:
    # the bracket ends at b's reception: a rest at the mark inside b is no kick
    pts = _path(10.0, 20.0, 60.0, 30.0) + _rest_and_kick(86.0, 88.0, 94.2, 34.0, then_to=(105.0, 34.0))
    pen = _of_type(sync_action_times(_penalty_actions(), _ball(pts)), "shot_penalty").iloc[0]
    assert pen["time_source"] == "placeholder"
