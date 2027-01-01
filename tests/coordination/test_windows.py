"""TF-58 Task 15: windows, stoppage evidence, phase assignment, and the fixture preconditions."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import silly_kicks.spadl.config as spadlconfig
from silly_kicks.coordination._columns import COORD_WINDOW_COLUMNS
from silly_kicks.coordination._report import CoordinationCoverageWarning
from silly_kicks.coordination._signals import build_coordination_signals
from silly_kicks.coordination._windows import (
    RESTART_TYPES,
    period_windows,
    phase_assignment,
    possession_windows_from_actions,
    possession_windows_from_frames,
    resolve_stoppages,
    validate_windows,
)
from tests.coordination._fixtures import make_coordination_actions, make_coordination_match
from tests.spadl.test_goals import _probe_ignoring_bad_touch


def _action(game, period, aid, t, team, name, result="success"):
    return {
        "game_id": str(game),
        "period_id": period,
        "action_id": aid,
        "time_seconds": float(t),
        "team_id": str(team),
        "player_id": str(team * 100 + 1),
        "type_id": spadlconfig.actiontypes.index(name),
        "result_id": spadlconfig.results.index(result),
        "start_x": 52.5,
        "start_y": 34.0,
        "end_x": 60.0,
        "end_y": 34.0,
        "bodypart_id": spadlconfig.bodyparts.index("foot"),
    }


# --------------------------------------------------------------------------- fixture preconditions (ADR-032)
def test_fixture_preconditions():
    frames = make_coordination_match(seconds=600.0, hz=10.0, oscillation_cpm=0.5)
    # planted oscillation: team A centroid_x spectral peak within one bin of oscillation_cpm.
    team_a = frames[(frames["team_id"] == "1") & (~frames["is_ball"])]
    cx = team_a.groupby("time_seconds")["x"].mean().to_numpy()
    cx = cx - cx.mean()
    freqs = np.fft.rfftfreq(cx.size, d=1.0 / 10.0)
    peak_hz = freqs[1 + int(np.argmax(np.abs(np.fft.rfft(cx))[1:]))]
    bin_cpm = 60.0 * (freqs[1] - freqs[0])
    assert abs(peak_hz * 60.0 - 0.5) <= bin_cpm
    # both directions present
    assert set(frames.loc[~frames["is_ball"], "team_attacking_direction"]) == {"ltr", "rtl"}
    # dead intervals surface in ball_state
    dead_frames = make_coordination_match(seconds=60.0, hz=10.0, dead_intervals=[(10.0, 40.0)])
    ball = dead_frames[dead_frames["is_ball"]]
    assert (ball["ball_state"].astype(object) == "dead").any()


# --------------------------------------------------------------------------- period / sliding
def test_period_windows_one_per_period_and_sliding_full_length_only():
    frames = make_coordination_match(seconds=30.0, hz=10.0)
    periods = period_windows(frames)
    assert len(periods) == 1
    assert periods["window_kind"].iloc[0] == "period"
    assert int(periods["window_id"].iloc[0]) == 0

    sliding = period_windows(frames, length_s=10.0, step_s=10.0)
    assert (sliding["window_kind"] == "sliding").all()
    # 30 s of frames -> [0,10),[10,20),[20,30); a partial [30,40) is dropped (C21)
    assert len(sliding) == 3
    assert list(sliding["window_id"]) == [0, 1, 2]
    assert (sliding["end_time_s"] - sliding["start_time_s"]).round(6).eq(10.0).all()


def test_period_windows_ignore_an_unused_categorical_id():
    # repo convention (groupby observed=True): a categorical game id carrying an unused category yields no phantom
    # window with NaN bounds -- one window per (game, period) that is actually there.
    frames = make_coordination_match(seconds=60.0, hz=10.0)
    cat = frames.assign(game_id=pd.Categorical(frames["game_id"], categories=["1", "2"]))
    windows = period_windows(cat)
    assert len(windows) == 1
    assert windows["start_time_s"].notna().all() and windows["end_time_s"].notna().all()


def test_window_contract_columns_and_dtypes():
    frames = make_coordination_match(seconds=30.0, hz=10.0)
    actions = make_coordination_actions(frames)
    for windows in (
        period_windows(frames),
        possession_windows_from_actions(actions, frames),
        possession_windows_from_frames(frames),
    ):
        assert list(windows.columns) == list(COORD_WINDOW_COLUMNS)
        assert {c: str(d) for c, d in windows.dtypes.items()} == dict(COORD_WINDOW_COLUMNS)
        validate_windows(windows)


# --------------------------------------------------------------------------- possession from events
def test_possession_windows_end_at_terminal_event():
    frames = make_coordination_match(seconds=60.0, hz=10.0)
    actions = pd.DataFrame(
        [
            _action(1, 1, 0, 0.0, 1, "pass"),
            _action(1, 1, 1, 3.0, 1, "shot"),  # possession 0 (team 1) ends in a shot
            _action(1, 1, 2, 20.0, 1, "pass"),  # possession 1 (team 1)
            _action(1, 1, 3, 25.0, 2, "tackle"),  # possession 2 (team 2) -- ends possession 1
        ]
    )
    windows = possession_windows_from_actions(actions, frames).sort_values("start_time_s").reset_index(drop=True)
    shot_win = windows.iloc[0]
    assert shot_win["terminal_action"] == "shot"
    assert shot_win["attacking_team_id"] == "1"
    assert shot_win["end_time_s"] == 3.0

    tackle_win = windows[windows["start_time_s"] == 20.0].iloc[0]
    assert tackle_win["terminal_action"] == "tackle"
    assert tackle_win["terminal_team_id"] == "2"
    assert tackle_win["end_time_s"] == 25.0

    last_win = windows.iloc[-1]
    assert pd.isna(last_win["terminal_action"])
    assert pd.isna(last_win["terminal_team_id"])


def test_possession_windows_follow_time_not_a_non_chronological_action_id():
    # ADR-065 §3d: a persisted mart may carry a non-chronological action_id, so possession windows order the actions by
    # the robust (game, period, time_seconds, action_id) key -- relabelling the ids cannot move a window.
    frames = make_coordination_match(seconds=60.0, hz=10.0)
    chrono = pd.DataFrame(
        [
            _action(1, 1, 0, 0.0, 1, "pass"),
            _action(1, 1, 1, 3.0, 1, "shot"),
            _action(1, 1, 2, 20.0, 1, "pass"),
            _action(1, 1, 3, 25.0, 2, "tackle"),
        ]
    )
    scrambled = chrono.assign(action_id=[3, 1, 0, 2])  # the same actions; ids no longer in time order
    want = possession_windows_from_actions(chrono, frames).sort_values("start_time_s").reset_index(drop=True)
    got = possession_windows_from_actions(scrambled, frames).sort_values("start_time_s").reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want)


def _empty_frames(frames, period, times):
    """Frames that hold nothing: one ball row each, with no position (what a file with nobody in a frame gives)."""
    rows = frames[frames["is_ball"]].head(len(times)).copy()
    rows["period_id"], rows["time_seconds"], rows["frame_id"] = period, times, range(900_000, 900_000 + len(times))
    rows[["x", "y"]] = np.nan
    return rows


def test_a_frame_that_holds_nothing_is_no_edge_of_a_period():
    """Both sides: empty frames before and after the period move no window, and a player row with no position does."""
    frames = make_coordination_match(seconds=30.0, hz=10.0)
    actions = pd.DataFrame([_action(1, 1, i, t, 1, "pass") for i, t in enumerate([5.0, 12.0])])
    more = pd.concat([_empty_frames(frames, 1, [-3.0, 41.0, 55.0]), frames], ignore_index=True)
    for build in (
        period_windows,
        lambda f: period_windows(f, length_s=10.0, step_s=5.0),
        lambda f: possession_windows_from_actions(actions, f),
    ):
        assert len(build(frames)) > 0  # precondition
        pd.testing.assert_frame_equal(build(more), build(frames))
    absent = frames[~frames["is_ball"]].head(1).assign(time_seconds=41.0, frame_id=900_010, x=np.nan, y=np.nan)
    end = period_windows(pd.concat([frames, absent], ignore_index=True))["end_time_s"].iloc[0]
    assert end == pytest.approx(41.1)


def test_a_period_with_only_empty_frames_is_a_period_without_tracking():
    """Its actions get no possession window and the coverage warning, as when the frames do not have the period."""
    frames = make_coordination_match(seconds=30.0, hz=10.0)
    actions = pd.DataFrame(
        [_action(1, 1, 0, 5.0, 1, "pass"), _action(1, 1, 1, 12.0, 1, "pass"), _action(1, 2, 2, 5.0, 1, "pass")]
    )
    more = pd.concat([frames, _empty_frames(frames, 2, [0.0, 0.1, 9.0])], ignore_index=True)
    got = []
    for f in (frames, more):
        with pytest.warns(CoordinationCoverageWarning, match=r"1 action\(s\).*game 1 period 2"):
            got.append(possession_windows_from_actions(actions, f))
        assert period_windows(f)["period_id"].tolist() == [1]
    assert len(got[0]) > 0  # precondition
    pd.testing.assert_frame_equal(got[1], got[0])


def test_possession_windows_skip_a_period_without_tracking_and_say_so():
    # A per-match tracking hole (GS 10510/10511: events run through extra time, tracking stops after period 2; other
    # GS extra-time matches ship all four periods). A possession in a period the frames do not cover has no samples to
    # score, so it gets no window -- and the coverage warning names what was skipped (never a silent drop, never the
    # KeyError the period-end lookup used to raise).
    frames = make_coordination_match(seconds=60.0, hz=10.0)  # period 1 only
    tracked = [_action(1, 1, 0, 0.0, 1, "pass"), _action(1, 1, 1, 20.0, 2, "tackle")]
    extra_time = [_action(1, 3, 2, 5.0, 1, "pass"), _action(1, 3, 3, 9.0, 2, "tackle")]
    want = possession_windows_from_actions(pd.DataFrame(tracked), frames)
    with pytest.warns(CoordinationCoverageWarning, match=r"2 action\(s\).*game 1 period 3"):
        got = possession_windows_from_actions(pd.DataFrame(tracked + extra_time), frames)
    assert set(got["period_id"]) == {1}
    pd.testing.assert_frame_equal(got, want)


def test_a_possession_that_starts_after_its_last_frame_gets_no_window_and_is_counted():
    # The events of a period can run on after its tracking stops (a complete input). A possession that
    # starts after the period's last frame has no samples to score it on, so it gets no window -- never a window that
    # ends before it starts -- and the coverage warning counts it, as for a period with no tracking.
    frames = make_coordination_match(seconds=60.0, hz=10.0)
    last = float(frames["time_seconds"].max())
    plays = [_action(1, 1, 0, 20.0, 1, "pass"), _action(1, 1, 1, 25.0, 2, "tackle")]
    with pytest.warns(
        CoordinationCoverageWarning, match=r": 1 possession\(s\) that start after .* \(game 1 period 1\)"
    ):
        got = possession_windows_from_actions(pd.DataFrame([*plays, _action(1, 1, 2, last + 0.1, 1, "pass")]), frames)
    assert (got["start_time_s"] <= got["end_time_s"]).all()
    assert sorted(got["start_time_s"]) == [20.0, 25.0]  # the late possession only; the others keep their windows
    # the band's other side: a possession that starts AT the last frame keeps its window, and nothing is counted
    with warnings.catch_warnings():
        warnings.simplefilter("error", CoordinationCoverageWarning)
        kept = possession_windows_from_actions(pd.DataFrame([*plays, _action(1, 1, 2, last, 1, "pass")]), frames)
    assert sorted(kept["start_time_s"]) == [20.0, 25.0, last]
    assert (kept["start_time_s"] <= kept["end_time_s"]).all()


def test_possession_windows_keep_games_apart():
    # add_possessions restarts its counter per game, so possession k of game 1 and of game 2 share a possession_id: a
    # multi-game call must give each game exactly the windows a one-game call gives it (never a cross-game merge).
    one = make_coordination_match(seconds=60.0, hz=10.0)
    two = one.assign(game_id="2")
    frames = pd.concat([one, two], ignore_index=True)
    plays = [(0.0, 1, "pass"), (3.0, 1, "shot"), (20.0, 1, "pass"), (25.0, 2, "tackle")]
    game1 = pd.DataFrame([_action(1, 1, i, t, team, name) for i, (t, team, name) in enumerate(plays)])
    game2 = pd.DataFrame([_action(2, 1, 10 + i, t + 5.0, team, name) for i, (t, team, name) in enumerate(plays)])
    both = possession_windows_from_actions(pd.concat([game1, game2], ignore_index=True), frames)
    for game, actions, game_frames in (("1", game1, one), ("2", game2, two)):
        alone = possession_windows_from_actions(actions, game_frames).reset_index(drop=True)
        got = both[both["game_id"] == game].reset_index(drop=True)
        assert len(alone) == 3  # non-vacuity: every game has several possessions to merge wrongly
        pd.testing.assert_frame_equal(got, alone)


def test_possession_windows_warn_nothing_when_every_period_is_tracked():
    frames = make_coordination_match(seconds=60.0, hz=10.0)
    actions = pd.DataFrame([_action(1, 1, 0, 0.0, 1, "pass"), _action(1, 1, 1, 20.0, 2, "tackle")])
    with warnings.catch_warnings():
        warnings.simplefilter("error", CoordinationCoverageWarning)
        windows = possession_windows_from_actions(actions, frames)
    assert len(windows) == 2


def test_links_override_action_times():
    frames = make_coordination_match(seconds=60.0, hz=10.0)
    actions = pd.DataFrame([_action(1, 1, 0, 0.0, 1, "pass"), _action(1, 1, 1, 30.0, 2, "pass")])
    # link action 0 to the frame at t=5.0 -> its windowing time becomes 5.0 (C23)
    fid = int(frames.loc[frames["time_seconds"] == 5.0, "frame_id"].iloc[0])
    links = pd.DataFrame([{"action_id": 0, "frame_id": fid}])
    plain = possession_windows_from_actions(actions, frames)
    no_number = frames.head(1).assign(frame_id=np.nan)  # a row with no frame number is the frame of no link
    linked = possession_windows_from_actions(actions, pd.concat([frames, no_number]), links=links)
    assert plain["start_time_s"].min() == 0.0
    assert linked.sort_values("start_time_s")["start_time_s"].iloc[0] == 5.0


def test_links_with_action_and_frame_ids_as_text_override_action_times():
    # ADR-019: link ids stored as strings are the same numbers -- the frame time still overrides, never a silent
    # fallback to the event time.
    frames = make_coordination_match(seconds=60.0, hz=10.0)
    actions = pd.DataFrame([_action(1, 1, 0, 0.0, 1, "pass"), _action(1, 1, 1, 30.0, 2, "pass")])
    fid = int(frames.loc[frames["time_seconds"] == 5.0, "frame_id"].iloc[0])
    links = pd.DataFrame({"action_id": ["0"], "frame_id": [str(fid)]})
    linked = possession_windows_from_actions(actions, frames, links=links)
    assert linked.sort_values("start_time_s")["start_time_s"].iloc[0] == 5.0


# --------------------------------------------------------------------------- possession from frames
def test_frames_possession_bridges_same_team_gaps_both_sides():
    from silly_kicks.coordination import _windows

    hz = 10.0
    t = np.arange(200) / hz
    # last team-1 frame at t=5.0, next at t=10.0 -> the same-team NA gap is exactly 5.0 s.
    team_bridge = np.where(t <= 5.0, 1.0, np.where(t < 10.0, np.nan, 1.0))
    assert len(_windows._spells(1, 1, t, team_bridge.astype(object), 5.0, hz, 3)) == 1  # 5.0 s bridges
    # last team-1 frame at t=4.9 -> the gap is 5.1 s and splits at gap = 5.0.
    team_split = np.where(t < 5.0, 1.0, np.where(t < 10.0, np.nan, 1.0))
    assert len(_windows._spells(1, 1, t, team_split.astype(object), 5.0, hz, 3)) == 2  # gap_s + 1/hz splits
    # a different-team gap always splits, however short.
    team_diff = np.where(t <= 5.0, 1.0, np.where(t < 5.5, np.nan, 2.0))
    assert len(_windows._spells(1, 1, t, team_diff.astype(object), 5.0, hz, 3)) == 2


# --------------------------------------------------------------------------- validation / C25
def test_mixed_possession_sources_refused():
    frames = make_coordination_match(seconds=20.0, hz=10.0)
    actions = make_coordination_actions(frames)
    ev = possession_windows_from_actions(actions, frames)
    tr = possession_windows_from_frames(frames)
    with pytest.raises(ValueError, match="never mixed"):
        validate_windows(pd.concat([ev, tr], ignore_index=True))


def test_caller_mixed_with_builder_refused():
    frames = make_coordination_match(seconds=20.0, hz=10.0)
    per = period_windows(frames)
    caller = per.copy()
    caller["window_source"] = "caller"
    with pytest.raises(ValueError, match="caller windows cannot mix"):
        validate_windows(pd.concat([per, caller], ignore_index=True))


def test_windows_index_must_be_unique():
    # A-50: the compute addresses each window by its index label; a duplicate label would return several rows. A
    # concatenation without reset_index is refused, a reset one accepted.
    frames = make_coordination_match(seconds=20.0, hz=10.0)
    dup = pd.concat([period_windows(frames), period_windows(frames, length_s=10.0, step_s=10.0)])  # no ignore_index
    assert not dup.index.is_unique  # fixture precondition (ADR-032)
    with pytest.raises(ValueError, match="index must be unique"):
        validate_windows(dup)
    validate_windows(dup.reset_index(drop=True))  # must not raise


def test_caller_windows_validated():
    frames = make_coordination_match(seconds=20.0, hz=10.0)
    per = period_windows(frames)
    bad_token = per.copy()
    bad_token["window_source"] = "bogus"
    with pytest.raises(ValueError, match="unknown window_source"):
        validate_windows(bad_token)
    with pytest.raises(ValueError, match="missing columns"):
        validate_windows(per.drop(columns=["start_time_s"]))


# --------------------------------------------------------------------------- n_phases (A-22, owner ruling 2026-10-04)
# A window's OWN n_phases decides its subdivision (spec 7.6, D3: "default 3 on possession windows"); NA means none.
# It must be NA or an integer >= 2: n = 1 would only duplicate the window's own row.
def _caller(frames, n_phases):
    w = period_windows(frames).copy()
    w["window_source"] = "caller"
    w["n_phases"] = n_phases
    return w


@pytest.mark.parametrize("bad", [0, -1, 1, 2.5, "3", True])
def test_window_n_phases_must_be_na_or_an_integer_of_at_least_two(bad):
    frames = make_coordination_match(seconds=20.0, hz=10.0)
    with pytest.raises(ValueError, match="n_phases"):
        validate_windows(_caller(frames, bad))


@pytest.mark.parametrize("good", [pd.NA, 2, 3, 7])
@pytest.mark.parametrize("dtype", ["Int64", "int64", "object"])
def test_window_n_phases_accepts_na_and_integers_of_at_least_two(good, dtype):
    if good is pd.NA and dtype == "int64":
        pytest.skip("a numpy int64 column cannot hold NA")
    frames = make_coordination_match(seconds=20.0, hz=10.0)
    w = _caller(frames, pd.NA)
    w["n_phases"] = pd.Series([good] * len(w), dtype=dtype, index=w.index)
    validate_windows(w)


@pytest.mark.parametrize("n_phases", [0, 1, -3])
def test_possession_builders_refuse_a_subdivision_below_two(n_phases):
    frames = make_coordination_match(seconds=60.0, hz=10.0)
    actions = make_coordination_actions(frames)
    with pytest.raises(ValueError, match="n_phases"):
        possession_windows_from_actions(actions, frames, n_phases=n_phases)
    with pytest.raises(ValueError, match="n_phases"):
        possession_windows_from_frames(frames, n_phases=n_phases)


def test_period_and_sliding_windows_carry_no_subdivision():
    frames = make_coordination_match(seconds=60.0, hz=10.0)
    for w in (period_windows(frames), period_windows(frames, length_s=20.0, step_s=10.0)):
        assert w["n_phases"].isna().all()
        assert str(w["n_phases"].dtype) == "Int64"


# --------------------------------------------------------------------------- stoppages
def test_stoppage_ball_state_intervals():
    frames = make_coordination_match(seconds=120.0, hz=10.0, provider="sportec", dead_intervals=[(20.0, 60.0)])
    ev = resolve_stoppages(frames, actions=None, provider="sportec", max_stoppage_s=25.0)
    assert ev.source == "ball_state"
    assert ev.n_splits == 1
    assert ev.dead_seconds == pytest.approx(40.0, abs=0.2)


def test_ball_state_dead_run_to_period_end_includes_the_last_frame():
    # A-49: a dead run reaching the last frame used to end at the last sample's time (one frame short). A 40 s
    # stoppage running to the period end (100..140 s on a 140 s match) must measure its full ~40 s, not 39.9 s.
    frames = make_coordination_match(seconds=140.0, hz=10.0, provider="sportec", dead_intervals=[(100.0, 140.0)])
    ev = resolve_stoppages(frames, actions=None, provider="sportec", max_stoppage_s=25.0)
    hi = float(ev.intervals[("1", 1)][0][1])
    assert hi > frames.loc[~frames["is_ball"].to_numpy(bool)].time_seconds.max() - 1e-9  # past the last frame time
    assert ev.dead_seconds == pytest.approx(40.0, abs=0.15)


def test_event_intervals_use_chronological_order_under_tied_times(monkeypatch):
    # A-49: _event_intervals sorts chronologically (ADR-065 time-then-action_id), not an unstable sort on time alone.
    sk = make_coordination_match(seconds=120.0, hz=10.0, provider="skillcorner")
    actions = make_coordination_actions(sk, restarts=[(60.0, "throw_in")])
    ev = resolve_stoppages(sk, actions=actions, provider="skillcorner", max_stoppage_s=1.0, mode="events")
    assert ev.n_splits >= 1  # the restart interval is detected under the robust order


def test_stoppage_precedence_each_source_reachable():
    sportec = make_coordination_match(seconds=120.0, hz=10.0, provider="sportec", dead_intervals=[(20.0, 60.0)])
    assert resolve_stoppages(sportec, actions=None, provider="sportec", max_stoppage_s=25.0).source == "ball_state"

    sk = make_coordination_match(seconds=120.0, hz=10.0, provider="skillcorner")
    actions = make_coordination_actions(sk, restarts=[(60.0, "throw_in")])
    assert resolve_stoppages(sk, actions=actions, provider="skillcorner", max_stoppage_s=1.0).source == "events"
    assert resolve_stoppages(sk, actions=None, provider="skillcorner", max_stoppage_s=1.0).source == "unavailable"
    # constant-alive skillcorner never reports ball_state (auto)
    assert resolve_stoppages(sk, actions=actions, provider="skillcorner", max_stoppage_s=1.0).source != "ball_state"


@pytest.mark.parametrize("restart", RESTART_TYPES)
def test_event_intervals_for_every_restart_type(restart):
    frames = make_coordination_match(seconds=60.0, hz=10.0, provider="idsse")
    actions = pd.DataFrame([_action(1, 1, 0, 0.0, 1, "pass"), _action(1, 1, 1, 30.0, 1, restart)])
    ev = resolve_stoppages(frames, actions=actions, provider="idsse", max_stoppage_s=25.0, mode="events")
    assert ev.n_splits == 1  # [0, 30] is a 30 s stoppage


def test_event_intervals_for_goals():
    frames = make_coordination_match(seconds=90.0, hz=10.0, provider="idsse")
    for result, name in (("success", "shot"), ("owngoal", "pass")):
        actions = pd.DataFrame([_action(1, 1, 0, 0.0, 1, name, result=result), _action(1, 1, 1, 40.0, 2, "pass")])
        ev = resolve_stoppages(frames, actions=actions, provider="idsse", max_stoppage_s=25.0, mode="events")
        assert ev.n_splits == 1  # goal -> next action is a 40 s stoppage


def test_only_longer_than_max_stoppage_splits():
    frames = make_coordination_match(seconds=60.0, hz=10.0, provider="idsse")
    exact = pd.DataFrame([_action(1, 1, 0, 0.0, 1, "pass"), _action(1, 1, 1, 25.0, 1, "throw_in")])
    assert resolve_stoppages(frames, actions=exact, provider="idsse", max_stoppage_s=25.0, mode="events").n_splits == 0
    over = pd.DataFrame([_action(1, 1, 0, 0.0, 1, "pass"), _action(1, 1, 1, 25.0 + 1e-3, 1, "throw_in")])
    assert resolve_stoppages(frames, actions=over, provider="idsse", max_stoppage_s=25.0, mode="events").n_splits == 1


def test_gradient_sports_takes_the_event_intervals_and_refuses_ball_state_mode():
    # ADR-130: Gradient Sports frames carry a constant "alive", so its stoppages come from the events.
    gs = make_coordination_match(seconds=120.0, hz=10.0, provider="gradientsports")
    actions = make_coordination_actions(gs, restarts=[(60.0, "throw_in")])
    assert resolve_stoppages(gs, actions=actions, provider="gradientsports", max_stoppage_s=1.0).source == "events"
    with pytest.raises(ValueError, match="cannot be honoured"):
        resolve_stoppages(gs, actions=actions, provider="gradientsports", max_stoppage_s=1.0, mode="ball_state")


def test_dead_ball_observed_unclassified_provider_raises():
    frames = make_coordination_match(seconds=20.0, hz=10.0, provider="idsse")
    with pytest.raises(ValueError, match="add it to DETECTION_AWARE_PROVIDERS or"):
        resolve_stoppages(frames, actions=None, provider="wyscout", max_stoppage_s=25.0)


def test_explicit_mode_that_cannot_be_honoured_raises():
    sk = make_coordination_match(seconds=20.0, hz=10.0, provider="skillcorner")
    with pytest.raises(ValueError, match="cannot be honoured"):
        resolve_stoppages(sk, actions=None, provider="skillcorner", max_stoppage_s=25.0, mode="ball_state")


def _stoppages_of(*rows, max_stoppage_s=5.0):
    frames = make_coordination_match(seconds=20.0, hz=10.0, provider="skillcorner")
    actions = pd.DataFrame([_action(1, 1, i, *row) for i, row in enumerate(rows)])
    return resolve_stoppages(
        frames, actions=actions, provider="skillcorner", max_stoppage_s=max_stoppage_s, mode="events"
    )


def test_a_dead_ball_interval_at_an_action_with_no_time_is_open():
    """It is open from the earliest second of its start to the latest second of its end, and it is no sure interval."""
    play, sure = [(2.0, 1, "pass"), (4.0, 1, "pass")], [(20.0, 1, "foul"), (30.0, 2, "freekick_short")]
    whole = _stoppages_of(*play, *sure)
    assert (whole.open_intervals, whole.intervals["1", 1].tolist(), whole.dead_seconds) == ({}, [[20.0, 30.0]], 10.0)

    for name, rows, want in (
        ("the restart", [(40.0, 1, "foul"), (np.nan, 2, "freekick_short"), (52.0, 2, "pass")], [[40.0, 52.0]]),
        ("the stop", [(38.0, 1, "pass"), (np.nan, 1, "foul"), (50.0, 2, "freekick_short")], [[38.0, 50.0]]),
        ("both", [(38.0, 1, "pass"), (np.nan, 1, "foul"), (np.nan, 2, "throw_in"), (50.0, 2, "pass")], [[38.0, 50.0]]),
        ("a goal", [(38.0, 1, "pass"), (np.nan, 1, "shot"), (50.0, 2, "pass")], [[38.0, 50.0]]),
        ("the last action", [(40.0, 1, "foul"), (np.nan, 2, "freekick_short")], [[40.0, np.inf]]),
        ("not longer than the limit", [(40.0, 1, "foul"), (np.nan, 2, "freekick_short"), (45.0, 2, "pass")], None),
        ("one known second", [(40.0, 1, "foul"), (46.0, 1, "foul"), (np.nan, 2, "throw_in"), (46.0, 2, "pass")], None),
    ):
        got = _stoppages_of(*play, *sure, *rows)
        assert {key: spans.tolist() for key, spans in got.open_intervals.items()} == (
            {("1", 1): want} if want else {}
        ), name
        np.testing.assert_array_equal(got.intervals["1", 1], whole.intervals["1", 1], err_msg=name)
        assert (got.source, got.dead_seconds, got.n_splits) == ("events", whole.dead_seconds, whole.n_splits), name


# --------------------------------------------------------------------------- phase assignment (C5)
def test_phase_assignment_rank_rule():
    assert list(phase_assignment(9, 3)) == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert list(phase_assignment(10, 3)) == [1, 1, 1, 2, 2, 2, 3, 3, 3, 3]
    assert list(phase_assignment(2, 3)) == [2, 3]
    assert phase_assignment(5, 3)[0] == 1  # the first sample is always assigned


def test_coordination_event_windows_use_goal_mask(monkeypatch):
    # the event windows read the library goal rule (spadl/_goals.py); an own goal on a bad touch opens a goal
    # interval, and a local copy that differs on it would not (the probe proves the module reads the shared rule)
    from silly_kicks.coordination import _windows

    acts = pd.DataFrame(
        {
            "game_id": "1", "period_id": 1, "action_id": [0, 1], "time_seconds": [10.0, 70.0], "team_id": ["1", "2"],
            "type_id": [spadlconfig.actiontype_id["bad_touch"], spadlconfig.actiontype_id["pass"]],
            "result_id": [spadlconfig.result_id["owngoal"], spadlconfig.result_id["success"]],
        }
    )  # fmt: skip
    assert _windows._event_intervals(acts, 0.0)[0][("1", 1)].tolist() == [[10.0, 70.0]]
    monkeypatch.setattr(_windows, "owngoal_mask", _probe_ignoring_bad_touch(_windows.owngoal_mask))
    assert ("1", 1) not in _windows._event_intervals(acts, 0.0)[0]


@pytest.mark.parametrize("column", ["period_id", "time_seconds"])
@pytest.mark.parametrize("build", [period_windows, possession_windows_from_frames])
def test_a_frame_row_with_no_period_or_time_bounds_no_window_and_is_counted(build, column):
    # ADR-141: a frame row with no period or no time is in no window, and the coverage warning counts it. One
    # such row: the windows of the input without it. Every row: no window, and the warning counts every row.
    frames = make_coordination_match(seconds=30.0, hz=10.0)
    r = len(frames) // 3
    one = frames[column].to_numpy(dtype=np.float64, copy=True)
    one[r] = np.nan
    with pytest.warns(CoordinationCoverageWarning, match=r": 1 row\(s\) have no period_id or no time_seconds"):
        got = build(frames.assign(**{column: one}))
    pd.testing.assert_frame_equal(got, build(frames.drop(index=frames.index[r])))
    with pytest.warns(CoordinationCoverageWarning, match=rf": {len(frames)} row\(s\) have no"):
        none = build(frames.assign(**{column: np.nan}))
    assert none.empty
    assert {c: str(d) for c, d in none.dtypes.items()} == dict(COORD_WINDOW_COLUMNS)


def test_the_windows_stand_in_the_order_of_their_possessions():
    """The tackle with no time is a possession of its own. It stands between its neighbours, so the pass before it ends
    at no known second, and the pass of team 1 after it ends at the tackle of team 2 at 12 s."""
    frames = make_coordination_match(seconds=30.0, hz=10.0)
    rows = [(0.0, 1, "pass"), (np.nan, 2, "tackle"), (8.0, 1, "pass"), (12.0, 2, "tackle"), (15.0, 1, "pass")]
    actions = pd.DataFrame([_action(1, 1, i, *row) for i, row in enumerate(rows)])
    with pytest.warns(
        CoordinationCoverageWarning, match=r": 1 action\(s\) have no time_seconds; a possession that can"
    ):
        got = possession_windows_from_actions(actions, frames)
    columns = ["window_id", "start_time_s", "end_time_s", "attacking_team_id", "terminal_team_id"]
    assert got[columns].iloc[:2].to_numpy().tolist() == [[0, 8.0, 12.0, "1", "2"], [1, 12.0, 15.0, "2", "1"]]
    assert got["start_time_s"].tolist()[2:] == [15.0]


@pytest.mark.parametrize(
    ("rows", "starts"),
    [
        # the tackle at 12 s starts a possession wherever the pass with no time stands: the first one alone has no end
        ([(0.0, 1, "pass"), (np.nan, 1, "pass"), (12.0, 2, "tackle"), (15.0, 1, "pass")], [12.0, 15.0]),
        # the tackle with no time is in the possession of the pass at 9 s or before it, so that one has no start
        ([(0.0, 1, "pass"), (np.nan, 2, "tackle"), (9.0, 2, "pass"), (15.0, 1, "pass")], [15.0]),
        # the last action of the first possession is the shot or the pass with no time; the goal kick ends it for sure
        (
            [(0.0, 1, "pass"), (2.0, 1, "shot"), (np.nan, 1, "pass"), (12.0, 2, "tackle"), (15.0, 1, "pass")],
            [12.0, 15.0],
        ),
        (
            [(0.0, 1, "pass"), (2.0, 1, "shot"), (np.nan, 2, "goalkick"), (12.0, 2, "pass"), (15.0, 1, "pass")],
            [0.0, 15.0],
        ),
        # 20 s hold a start, and it is at the pass with no time or after it
        ([(0.0, 1, "pass"), (np.nan, 1, "pass"), (20.0, 1, "pass"), (22.0, 2, "tackle")], [22.0]),
    ],
)
def test_a_window_with_an_open_edge_is_left_out_and_no_other_one(rows, starts):
    frames = make_coordination_match(seconds=30.0, hz=10.0)
    actions = pd.DataFrame([_action(1, 1, i, *row) for i, row in enumerate(rows)])
    with pytest.warns(CoordinationCoverageWarning, match="can start or end at one gets no window"):
        assert possession_windows_from_actions(actions, frames)["start_time_s"].tolist() == starts


def test_possession_windows_count_an_action_with_no_time():
    """A possession that starts or ends at an action with no time has no window, and one warning counts it. The pass
    with no time can be in the possession that the shot ends, so that one has no end. The other side of the band: the
    complete actions warn nothing of the kind."""
    frames = make_coordination_match(seconds=60.0, hz=10.0)
    actions = pd.DataFrame(
        [
            _action(1, 1, 0, 0.0, 1, "pass"),
            _action(1, 1, 1, 3.0, 1, "shot"),
            _action(1, 1, 2, 20.0, 1, "pass"),
            _action(1, 1, 3, 25.0, 2, "tackle"),
        ]
    )
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        complete = possession_windows_from_actions(actions, frames)
    assert not [w for w in got if "no time" in str(w.message)]
    actions["time_seconds"] = actions["time_seconds"].astype("float64")
    actions.loc[2, "time_seconds"] = np.nan
    count = r"^possession_windows_from_actions: 1 action\(s\) have no time_seconds; a possession that can start or end"
    with pytest.warns(CoordinationCoverageWarning, match=count):
        windows = possession_windows_from_actions(actions, frames)
    assert (len(complete), windows["start_time_s"].tolist()) == (3, [25.0])


def test_the_count_warning_of_the_signals_names_the_callers_line():
    # 4.3: build_coordination_signals reaches the count through a private function; the warning names the caller's
    # own line, not a line of the library
    frames = make_coordination_match(seconds=30.0, hz=10.0)
    windows = period_windows(frames)
    one = frames["period_id"].to_numpy(dtype=np.float64, copy=True)
    one[len(frames) // 3] = np.nan
    with pytest.warns(CoordinationCoverageWarning, match=r"build_coordination_signals: 1 row\(s\)") as record:
        build_coordination_signals(frames.assign(period_id=one), windows=windows)
    assert {w.filename for w in record if "row(s) have no" in str(w.message)} == {__file__}
