"""Scale-guard adopters (ADR-073): each highest-risk group_rows primitive carries a growth (or
constant) guard proving it stays sub-quadratic at scale. The exact population is the SCALE_GUARDED
registry (pinned to the AST-derived caller set); see tests/_perf_structural.py and tests/_scale_guarded.py."""

import numpy as np
import pandas as pd
import pytest

from silly_kicks.typed_ids import to_typed_ids
from tests._perf_structural import assert_subquadratic_growth, call_counter, rows_scanned_counter


def _ball_zigzag_frames(n):
    # A zigzag ball path (heading flips every 3 frames) so the velocity-break candidate count scales
    # with n; two static players so per-candidate attribution .get fires. detect_ball_contacts must
    # group ONCE and .get per candidate -- a per-candidate frame rescan would be O(candidates*frames).
    fps = 25.0
    dt = 1.0 / fps
    rows = []
    for fid in range(n):
        x = 20.0 + 0.5 * fid
        y = 34.0 + (6.0 if (fid // 3) % 2 else -6.0)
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
                x=x,
                y=y,
                z=0.1,
            )
        )
        rows.append(
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                time_seconds=fid * dt,
                frame_rate=fps,
                player_id=1,
                team_id="T1",
                is_ball=False,
                x=x,
                y=34.0,
                z=0.0,
            )
        )
        rows.append(
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                time_seconds=fid * dt,
                frame_rate=fps,
                player_id=2,
                team_id="T2",
                is_ball=False,
                x=x + 1.0,
                y=35.0,
                z=0.0,
            )
        )
    df = pd.DataFrame(rows)
    df["player_id"] = df["player_id"].astype("Int64")
    df["team_id"] = df["team_id"].astype("category")
    for c in ("x", "y", "z"):
        df[c] = df[c].astype("float32")
    return df


def test_detect_ball_contacts_is_subquadratic():
    from silly_kicks.tracking import _ball_contact as bc

    def measure(n):
        frames = _ball_zigzag_frames(n)
        with rows_scanned_counter() as c:
            bc.detect_ball_contacts(frames)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(256, 1024, 4096), label="detect_ball_contacts")


# ============================ rows_scanned growth adopters ============================
def test__pressure_at_entry_is_subquadratic():
    import silly_kicks.causal._confounders as C
    from tests.causal.test_confounders_perf import _frames_and_spells, _stub_add_pressure

    def measure(n):
        frames, spells = _frames_and_spells(n)
        with rows_scanned_counter() as c:
            C._pressure_at_entry(spells, frames, _stub_add_pressure)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(128, 256, 512), label="_pressure_at_entry")


def _games_scaling_gk_frames(n_games, n_frames=12):
    # n scales the number of GAMES (2 teams each), so the (game_id, team_id) group count = 2*n_games
    # scales and derive_goalkeepers' per-group rescan would be O(n^2). The earlier `_multi_team_frames(n)`
    # scaled frames within a FIXED 2x2 group set (loop count == 4 forever), so the guard could NOT
    # discriminate the regression (ADR-073 proof: exp 1.0 on the fix vs ~2.0 on the rescan; detection
    # stays intact -- one GK per (game, team)).
    rows = []
    for gi in range(n_games):
        game_id = f"g{gi}"
        for team_id in ("tA", "tB"):
            players = [
                {"player_id": f"{team_id}_gk", "x": 5.0, "y": 34.0},
                {"player_id": f"{team_id}_o1", "x": 50.0, "y": 34.0},
                {"player_id": f"{team_id}_o2", "x": 55.0, "y": 30.0},
            ]
            for _fid in range(n_frames):
                for p in players:
                    rows.append(
                        {
                            "game_id": game_id,
                            "team_id": team_id,
                            "player_id": p["player_id"],
                            "x": p["x"],
                            "y": p["y"],
                            "is_ball": False,
                            "is_goalkeeper": False,
                        }
                    )
    return pd.DataFrame(rows)


def test_derive_goalkeepers_is_subquadratic():
    from silly_kicks.tracking._gk_identification import derive_goalkeepers

    def measure(n):  # n = number of games
        frames = _games_scaling_gk_frames(n)
        with rows_scanned_counter() as c:
            derive_goalkeepers(frames)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(32, 64, 128), label="derive_goalkeepers")


def test_add_possessions_is_subquadratic():
    import silly_kicks.spadl.utils as spu
    from tests.test_benchmark import _make_spadl_actions

    def measure(n):
        actions = _make_spadl_actions(n)
        with rows_scanned_counter() as c:
            spu.add_possessions(actions)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(1500, 3000, 6000), label="add_possessions")


# ============================ TF-52 team KPIs (game-scaling growth) ============================
def _team_kpi_games(n_games):
    """n GAMES, 2 teams each (fixed 6 actions/game): scales the (game_id, team_id) loop dimension."""
    from silly_kicks.spadl import config as spadlconfig

    p = spadlconfig.actiontype_id["pass"]
    i = spadlconfig.actiontype_id["interception"]
    succ = spadlconfig.result_id["success"]
    base = [
        (10, p, 0.0, 30.0),
        (10, p, 4.0, 75.0),
        (20, p, 8.0, 50.0),
        (20, p, 10.0, 50.0),
        (10, i, 12.0, 40.0),
        (10, p, 14.0, 45.0),
    ]
    rows = []
    for gi in range(n_games):
        for team, typ, t, x in base:
            rows.append(
                {
                    "game_id": f"g{gi}",
                    "period_id": 1,
                    "team_id": team,
                    "player_id": 0,
                    "type_id": typ,
                    "result_id": succ,
                    "time_seconds": t,
                    "start_x": x,
                    "start_y": 34.0,
                    "end_x": x,
                    "end_y": 34.0,
                }
            )
    df = pd.DataFrame(rows)
    df["action_id"] = range(len(df))
    return df


def _team_kpi_prepared(n_games):
    from silly_kicks.team_metrics import TeamKpiParams
    from silly_kicks.team_metrics._possession import add_possession_context, build_spells, possession_minutes

    ctx = add_possession_context(_team_kpi_games(n_games), params=TeamKpiParams())
    spells = build_spells(ctx)
    minutes = possession_minutes(spells)
    return ctx, spells, minutes


def test_compute_pressing_kpis_is_subquadratic():
    from silly_kicks.team_metrics import TeamKpiParams
    from silly_kicks.team_metrics._pressing import compute_pressing_kpis

    def measure(n):
        ctx, spells, minutes = _team_kpi_prepared(n)
        with rows_scanned_counter() as c:
            compute_pressing_kpis(ctx, spells, minutes, params=TeamKpiParams())
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(32, 64, 128), label="compute_pressing_kpis")


def test_compute_progression_kpis_is_subquadratic():
    from silly_kicks.team_metrics import TeamKpiParams
    from silly_kicks.team_metrics._progression import compute_progression_kpis

    def measure(n):
        ctx, spells, minutes = _team_kpi_prepared(n)
        with rows_scanned_counter() as c:
            compute_progression_kpis(ctx, spells, minutes, xg_column=None, params=TeamKpiParams())
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(32, 64, 128), label="compute_progression_kpis")


def test_compute_buildup_kpis_is_subquadratic():
    from silly_kicks.team_metrics import TeamKpiParams
    from silly_kicks.team_metrics._buildup import compute_buildup_kpis

    def measure(n):
        ctx, spells, _minutes = _team_kpi_prepared(n)
        with rows_scanned_counter() as c:
            compute_buildup_kpis(ctx, spells, params=TeamKpiParams())
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(32, 64, 128), label="compute_buildup_kpis")


def _match_outcome_games(n_games):
    """n GAMES, 2 teams each (2 shots/team): scales the game_id loop dimension for compute_match_outcome."""
    from silly_kicks.spadl import config as spadlconfig

    shot = spadlconfig.actiontype_id["shot"]
    succ = spadlconfig.result_id["success"]
    base = [("10", 0.5), ("10", 0.2), ("20", 0.3), ("20", 0.1)]
    rows = []
    for gi in range(n_games):
        for k, (team, xg) in enumerate(base):
            rows.append(
                {
                    "game_id": f"g{gi}",
                    "period_id": 1,
                    "team_id": team,
                    "player_id": 0,
                    "type_id": shot,
                    "result_id": succ,
                    "time_seconds": float(k),
                    "start_x": 90.0,
                    "start_y": 34.0,
                    "end_x": 90.0,
                    "end_y": 34.0,
                    "xg": xg,
                }
            )
    df = pd.DataFrame(rows)
    df["action_id"] = range(len(df))
    return to_typed_ids(df)


def test_compute_match_outcome_is_subquadratic():
    from silly_kicks.match_outcome import compute_match_outcome

    def measure(n):
        fx = _match_outcome_games(n)
        with rows_scanned_counter() as c:
            compute_match_outcome(fx, xg_column="xg")
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(32, 64, 128), label="compute_match_outcome")


# ============================ ADR-103 F2: batched pitch control ============================
def _batch_pc_frames(n_frames):
    # n DISTINCT frames (one game/period, frame_id 1..n) -> n distinct requests, one per frame, so the
    # batch loop-iteration count == n. group_rows is built ONCE and `.get` per request is linear; a
    # per-request `frames[frames.frame_id==fid]` rescan would be O(requests * frames) == quadratic.
    rows = []
    for fid in range(1, n_frames + 1):
        rows += [
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                is_ball=False,
                is_goalkeeper=False,
                team_id=1,
                player_id=10,
                x=30.0,
                y=34.0,
                vx=0.0,
                vy=0.0,
            ),
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                is_ball=False,
                is_goalkeeper=False,
                team_id=2,
                player_id=20,
                x=70.0,
                y=34.0,
                vx=0.0,
                vy=0.0,
            ),
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                is_ball=True,
                is_goalkeeper=False,
                team_id=np.nan,
                player_id=np.nan,
                x=50.0,
                y=34.0,
                vx=0.0,
                vy=0.0,
            ),
        ]
    return pd.DataFrame(rows)


def test_compute_pitch_control_batch_is_subquadratic(monkeypatch):
    from silly_kicks.tracking.pitch_control import _dispatch

    # Isolate the group_rows request-loop lookup (the super-linear-suspect op): stub the per-frame
    # surface compute to a no-op so the counter measures ONLY the frame lookup, not the grid math
    # (ADR-073: a SCOPED counter isolating the suspect op).
    monkeypatch.setattr(_dispatch, "compute_pitch_control", lambda *a, **k: object())

    def measure(n):
        frames = _batch_pc_frames(n)
        reqs = [((1, 1, fid), 1, False) for fid in range(1, n + 1)]
        with rows_scanned_counter() as c:
            _dispatch.compute_pitch_control_batch(frames, reqs, method="spearman")
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(256, 1024, 4096), label="compute_pitch_control_batch")


class _HashCountingKey:
    """A frame key that counts every hash: the split's set and dict probes, the suspect op of TBC-IMPL-10."""

    def __init__(self, value, counts):
        self._v = value
        self._c = counts

    def __hash__(self):
        self._c["n"] += 1
        return hash(self._v)

    def __eq__(self, other):
        return isinstance(other, _HashCountingKey) and self._v == other._v


def test_requests_per_chunk_is_subquadratic():
    from silly_kicks.tracking.pitch_control import _dispatch

    def measure(n):
        counts = {"n": 0}
        frames = [_HashCountingKey(i, counts) for i in range(n)]
        request_frames = [frames[i // 2] for i in range(2 * n)]  # two requests (two teams) per frame
        chunks = list(_dispatch._chunks(frames, 16))  # many chunks: n / 16
        counts["n"] = 0
        rows = _dispatch._requests_per_chunk(request_frames, chunks)
        assert [r for chunk_rows in rows for r in chunk_rows] == list(range(2 * n))  # a partition in request order
        return counts["n"]

    assert_subquadratic_growth(measure, sizes=(256, 1024, 4096), label="_requests_per_chunk")


def test_cache_warm_is_subquadratic(monkeypatch):
    from silly_kicks.tracking.pitch_control import _cache, _dispatch

    # warm() calls compute_pitch_control_batch (group_rows once) AND does its own group_rows(frames)
    # + .get per request. Stub the surface compute so the counter measures ONLY the frame lookups; a
    # per-request rescan on either group_rows call would be O(requests*frames) == quadratic.
    monkeypatch.setattr(_dispatch, "compute_pitch_control", lambda *a, **k: object())

    def measure(n):
        frames = _batch_pc_frames(n)
        reqs = [((1, 1, fid), 1, False) for fid in range(1, n + 1)]
        with rows_scanned_counter() as c:
            _cache.PitchControlCache().warm(frames, reqs, method="spearman")
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(256, 1024, 4096), label="cache_warm")


# ============================ #9 turnover (counting-array, inner-j) ============================
class _CountingArray:
    """1-D array wrapper counting element reads -- proxy for inner-scan work (spec Section 4.2)."""

    def __init__(self, arr, counts):
        self._a = np.asarray(arr)
        self._c = counts

    def __getitem__(self, i):
        self._c["n"] += 1
        return self._a[i]

    def __len__(self):
        return len(self._a)


def _turnover_fixture(n, *, window):
    from silly_kicks.xtgk._turnover import _equality_codes

    game = np.repeat(np.arange(n // 50 + 1), 50)[:n]
    t = (np.arange(n) % 50).astype(float)  # resets each match -> window binds
    poss = np.arange(n) // 3
    team = np.where((np.arange(n) // 5) % 2 == 0, 0, 1)
    typ = np.zeros(n, dtype=np.int64)
    typ[np.arange(n) % 17 == 0] = 1
    xg = np.zeros(n)
    turn = (np.arange(n) % 10 == 0).astype(bool)
    win = np.inf if window is None else float(window)
    return dict(
        turn=turn,
        game=_equality_codes(pd.Series(game)),
        poss=_equality_codes(pd.Series(poss)),
        team=_equality_codes(pd.Series(team)),
        typ=typ,
        xg=xg,
        t=t,
        shot=1,
        window=win,
    )


def measure_turnover_scan(n):
    from silly_kicks.xtgk._turnover import _opp_first_shot_scan

    f = _turnover_fixture(n, window=5.0)  # FINITE window -> breaks bind -> O(n)
    counts = {"n": 0}
    # Wrap the array read on every inner iteration (place_c[j] != place_c[i] is the first inner check).
    args = (
        f["turn"],
        _CountingArray(f["game"], counts),
        f["poss"],
        np.arange(n) + 1,
        np.arange(n) + 1,
        f["team"],
        f["typ"],
        f["xg"],
        f["t"],
        f["t"],
        f["shot"],
        f["window"],
    )
    _opp_first_shot_scan(*args)  # type: ignore[arg-type]  # _CountingArray is duck-typed
    return counts["n"]


def test__opp_first_shot_scan_is_subquadratic():
    assert_subquadratic_growth(measure_turnover_scan, sizes=(256, 1024, 4096), label="turnover_scan")


def test_turnover_fixture_breaks_actually_bind():
    # S2b: prove the fixture's finite window makes the REAL kernel sub-quadratic (breaks bind), not
    # just that a triangular loop is quadratic -- work at 4096 must be far below the triangular bound.
    n = 4096
    work = measure_turnover_scan(n)
    assert work < 0.1 * n * n, f"breaks not binding: {work} vs triangular {n * n // 2}"


# ============================ #10 possession labels (_LocIndexer) ============================
def measure_possession_labels(n):
    import pandas.core.indexing as _idx

    from silly_kicks.vaep.labels import _scores_possession
    from tests.vaep.test_labels_possession_perf import _single_possession

    mp = pytest.MonkeyPatch()
    calls = call_counter(mp, _idx._LocIndexer, "__getitem__")
    try:
        _scores_possession(_single_possession(n), "xg")
    finally:
        mp.undo()
    return calls["n"]


def test__possession_labels_loc_is_subquadratic():
    # Vectorized path issues ZERO .loc in the hot path -> degenerate-BY-DESIGN. degenerate_ok=True;
    # the mandatory companion below proves the counter distinguishes.
    assert_subquadratic_growth(
        measure_possession_labels,
        sizes=(64, 256, 1024),
        degenerate_ok=True,
        label="possession_labels_loc",
    )


def test_possession_labels_ref_loop_is_superlinear():
    # MANDATORY companion (T1): the verbatim pre-ADR-068 _ref O(k^2) .loc loop must measure
    # super-linear -> proves the _LocIndexer counter distinguishes the vectorized path from the old.
    import pandas.core.indexing as _idx

    from silly_kicks.vaep.labels import _scores_possession  # noqa: F401
    from tests.vaep.test_labels_possession_perf import _ref, _single_possession

    def measure_ref(n):
        mp = pytest.MonkeyPatch()
        calls = call_counter(mp, _idx._LocIndexer, "__getitem__")
        try:
            _ref(_single_possession(n), "xg", col="scores", same_is_goal=True)
        finally:
            mp.undo()
        return calls["n"]

    with pytest.raises(AssertionError):
        assert_subquadratic_growth(measure_ref, sizes=(32, 64, 128), label="possession_ref_loc")


# ============================ off-ball adopters (#5, #7) ============================
# n scales the number of GAMES, NOT frames-within-one-game. Both kernels `group_rows(frames,
# "game_id")` then loop `for game_id in actions.groupby("game_id")`, so a rescan-in-loop is
# O(games x frames): it only bites -- and the guard can only DISCRIMINATE it -- when the group
# (game) count scales. A single-game fixture (the earlier shape) left the loop count at 1, so the
# regressed raw-`==` code stayed linear and the guard passed on the bug (ADR-073 discrimination
# proof; verified exp 1.0 on the fix vs ~1.9 on the rescan). Multi-game is also the realistic
# batched-corpus axis the lakehouse consumer that first hit ADR-068 actually grows along.
def _multi_game_off_ball(n_games, frames_per_game=6) -> tuple[pd.DataFrame, pd.DataFrame]:
    from tests.tracking.test_off_ball_runs import _make_action_at, _make_multi_frame_fixture

    players = [
        {"player_id": 10, "team_id": 1, "positions": [(50.0, 34.0)] * frames_per_game},
        {"player_id": 11, "team_id": 1, "positions": [(50.0 + (i % 5), 34.0) for i in range(frames_per_game)]},
        {"player_id": 20, "team_id": 2, "positions": [(80.0, 34.0)] * frames_per_game},
        {"player_id": 21, "team_id": 2, "is_goalkeeper": True, "positions": [(102.0, 34.0)] * frames_per_game},
        {"player_id": 1, "team_id": 1, "is_goalkeeper": True, "positions": [(3.0, 34.0)] * frames_per_game},
    ]
    frames_list, acts = [], []
    for g in range(1, n_games + 1):
        frames_list.append(
            _make_multi_frame_fixture(players=players, n_frames=frames_per_game, frame_rate=25.0, game_id=g)
        )
        acts.append(_make_action_at(time_seconds=2.0 / 25.0, player_id=10, team_id=1, game_id=g, action_id=g))
    return pd.concat(acts, ignore_index=True), pd.concat(frames_list, ignore_index=True)


def test__off_ball_runs_kernel_is_subquadratic():
    from silly_kicks.tracking._off_ball_runs import _off_ball_runs_kernel

    def measure(n):  # n = number of games
        actions, frames = _multi_game_off_ball(n)
        with rows_scanned_counter() as c:
            _off_ball_runs_kernel(actions, frames, home_team_id=1)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(32, 64, 128), label="_off_ball_runs_kernel")


def test_detect_off_ball_runs_is_subquadratic():
    from silly_kicks.tracking._run_values import detect_off_ball_runs

    def measure(n):  # n = number of games
        actions, frames = _multi_game_off_ball(n)
        with rows_scanned_counter() as c:
            detect_off_ball_runs(actions, frames)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(32, 64, 128), label="detect_off_ball_runs")


# ============================ opportunities (#2) ============================
def test_build_opportunities_is_subquadratic():
    import silly_kicks.causal.opportunities as O
    from tests.causal._fixtures import META, WIDE, actions

    def measure(n):
        from tests.causal._fixtures import frames as _frames

        times = [round(10.0 + i * 0.04, 2) for i in range(n)]
        f = _frames({t: 5 for t in times}, {t: WIDE for t in times})
        with rows_scanned_counter() as c:
            O.build_opportunities(f, actions([]), home_team_id="5", model_metadata=META)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(128, 256, 512), label="build_opportunities")


# ============================ skillcorner inference (#4) ============================
def test_infer_defensive_actions_is_subquadratic():
    from silly_kicks.spadl._skillcorner_inference import infer_defensive_actions

    def measure(n):
        # Spread across n distinct (period, team_id) groups -> each .get() retrieves a BOUNDED
        # group (realistic: a match has few regains per period/team). One giant group would be a
        # fixture artifact making even the O(n) fix look O(n^2). A regression to whole-table rescan
        # per row stays O(n^2) even here, so this fixture is the discriminating one.
        team = [f"t{i}" for i in range(n)]
        pp = pd.DataFrame(
            {
                "event_id": [f"pp_{i}" for i in range(n)],
                "period": [1] * n,
                "time_seconds": [10.0 + i for i in range(n)],
                "team_id": team,
                "player_id": [f"p{i}" for i in range(n)],
                "start_type": ["pass_interception"] * n,
                "x_start": [5.0] * n,
                "y_start": [3.0] * n,
            }
        )
        obe = pd.DataFrame(
            {
                "period": [1] * n,
                "time_seconds": [9.9 + i for i in range(n)],
                "team_id": team,
                "player_id": [f"q{i}" for i in range(n)],
                "end_type": ["direct_regain"] * n,
                "x_start": [4.0] * n,
                "y_start": [2.0] * n,
            }
        )
        with rows_scanned_counter() as c:
            infer_defensive_actions(pp, obe)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(128, 256, 512), label="infer_defensive_actions")


# ============================ the converters' order seam (ADR-141) ============================
def _untimed_actions(n):
    # n timed and n untimed actions of one game: _run_ordered's loop runs once for each untimed action.
    t = np.arange(2 * n, dtype="float64") * 0.5
    t[1::2] = np.nan
    return pd.DataFrame(
        {
            "game_id": 1,
            "original_event_id": [f"e{i}" for i in range(2 * n)],
            "action_id": np.arange(2 * n),
            "period_id": 1,
            "time_seconds": t,
            "type_id": 0,
        }
    )


def _order_steps(part):
    # A converter's order steps in little: one read of its own part.
    return part[part["type_id"] >= 0]


def test__run_ordered_is_subquadratic():
    from silly_kicks.spadl.base import _run_ordered

    def measure(n):
        actions = _untimed_actions(n)
        with rows_scanned_counter() as c:
            _run_ordered(actions, _order_steps)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 256, 1024), label="_run_ordered")


def test__run_ordered_guard_discriminates():
    # The companion: steps that read the whole table once for each untimed action go quadratic, and the guard fails.
    from silly_kicks.spadl.base import _run_ordered

    def measure(n):
        actions = _untimed_actions(n)
        with rows_scanned_counter() as c:
            _run_ordered(actions, lambda part: (actions[actions["type_id"] >= 0], part)[1])
        return c["n"]

    with pytest.raises(AssertionError, match="super-linear"):
        assert_subquadratic_growth(measure, sizes=(64, 256, 1024), label="_run_ordered_rescan")


# ============================ #12 atomic add_possessions (n10) ============================
def test_atomic_add_possessions_is_subquadratic():
    import silly_kicks.atomic.spadl.utils as atomic_spu
    from silly_kicks.atomic.spadl.base import convert_to_atomic
    from tests.test_benchmark import _make_spadl_actions

    def measure(n):
        atomic_actions = convert_to_atomic(_make_spadl_actions(n))
        with rows_scanned_counter() as c:
            atomic_spu.add_possessions(atomic_actions)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(1500, 3000, 6000), label="atomic_add_possessions")


# ============================ restdefense count_goalside (TF-60) ============================
def test_count_goalside_by_sample_is_subquadratic():
    from silly_kicks.restdefense._counting import count_goalside_by_sample

    def measure(n):  # n = number of frames == number of samples (the loop dimension)
        from tests.restdefense._fixtures import make_scaling_fixture

        frames, samples = make_scaling_fixture(n)
        with rows_scanned_counter() as c:
            count_goalside_by_sample(samples, frames, team_col="team_id", ball_x_col="ball_x", goal_x_col="own_goal_x")
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(256, 1024, 4096), label="count_goalside_by_sample")


def test_score_samples_is_subquadratic():
    from silly_kicks.restdefense._compute import _score_samples
    from silly_kicks.restdefense._config import RestDefenseParams

    def measure(n):  # n = number of samples == number of frames (the loop dimension)
        from tests.restdefense._fixtures import make_score_scaling_fixture

        keep, frames, opp_map = make_score_scaling_fixture(n)
        with rows_scanned_counter() as c:
            _score_samples(keep, frames, opp_map, RestDefenseParams())
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(256, 1024, 4096), label="_score_samples")


# ============================ #3 compute_defensive_credits ============================
def _scaled_defensive_credit_input(n) -> tuple[pd.DataFrame, pd.DataFrame]:
    from tests.tracking._defensive_credit_fixtures import frame_with_defender, one_action

    acts, frames_list = [], []
    for i in range(n):
        t = 50.0 + i * 2.0
        a = one_action(action_id=i, type_name="shot", result_name="fail", start_x=95.0, start_y=34.0, time_seconds=t)
        a["shot_blocked"] = pd.array([False], dtype="boolean")
        a["cross_blocked"] = pd.array([pd.NA], dtype="boolean")
        a["shot_on_target_derived"] = pd.array([False], dtype="boolean")
        a["xg"] = [0.2]
        acts.append(a)
        frames_list.append(frame_with_defender(action_time=t, frame_id=500 + i, defender_x=96.0, defender_y=34.0))
    return pd.concat(acts, ignore_index=True), pd.concat(frames_list, ignore_index=True)


def test_compute_defensive_credits_is_subquadratic(fitted_xt):
    from silly_kicks.tracking.defensive_credit import compute_defensive_credits
    from silly_kicks.tracking.utils import link_actions_to_frames

    def measure(n):
        actions, frames = _scaled_defensive_credit_input(n)
        # Pre-link OUTSIDE the counter (via the public `links=` kwarg) to ISOLATE the group_rows
        # site -- the linking is a pre-existing cost ADR-068 never touched (spec decision 4:
        # count only the suspect op). What remains is the group_rows(frames, "frame_id") lookup.
        links = link_actions_to_frames(actions, frames)[0]
        with rows_scanned_counter() as c:
            compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt, links=links)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 128, 256), label="compute_defensive_credits")


# ==================== gkdv paired-vector controls (ADR-073, TF-19 A+2) ====================
def _paired_vector_controls_input(n_frames: int):
    """``n_frames`` scales the LOOP dimension (one target per frame), so the group COUNT scales while
    each group's SIZE stays fixed. That is the ADR-073 discrimination proof: ``group_rows`` builds the
    grouping ONCE and does one O(1) ``.get`` per target -> O(T); a full-table filter over ``outfield``
    per target (the regression this guards) rescans T*players rows T times -> O(T^2). Scaling frames
    (not players-per-frame) is what keeps a regressed version quadratic and the fix linear."""
    frame_rows = []
    target_rows = []
    for f in range(n_frames):
        for i in range(3):  # team-1 (defending) outfielders
            frame_rows.append(
                {
                    "game_id": 1,
                    "period_id": 1,
                    "frame_id": f,
                    "team_id": 1,
                    "player_id": 100 + i,
                    "is_ball": False,
                    "is_goalkeeper": False,
                    "x": 20.0 + i,
                    "y": 30.0 + i,
                }
            )
        frame_rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "team_id": 1,
                "player_id": 199,
                "is_ball": False,
                "is_goalkeeper": True,
                "x": 4.0,
                "y": 34.0,
            }
        )
        frame_rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "team_id": 2,
                "player_id": 200,
                "is_ball": False,
                "is_goalkeeper": False,
                "x": 50.0,
                "y": 34.0,
            }
        )
        frame_rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "team_id": None,
                "player_id": None,
                "is_ball": True,
                "is_goalkeeper": False,
                "x": 40.0,
                "y": 34.0,
            }
        )
        target_rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "defending_team_id": 1,
                "actual_x": 4.0,
                "actual_y": 34.0,
                "imp_x": 0.0,
                "imp_y": 34.0,
            }
        )
    return pd.DataFrame(frame_rows), pd.DataFrame(target_rows)


def test_paired_vector_controls_is_subquadratic():
    from silly_kicks.gkdv._probe import paired_vector_controls

    def measure(n):
        frames, targets = map(to_typed_ids, _paired_vector_controls_input(n))
        with rows_scanned_counter() as c:
            paired_vector_controls(frames, targets, r=1, rng=np.random.default_rng(0))
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(128, 256, 512), label="paired_vector_controls")


# ============== restdefense paired-vector controls (ADR-073, TF-60 Layer-3) ==============
def _paired_vector_controls_rd_input(n_frames: int):
    """``n_frames`` scales the LOOP (group) dimension: one dose target per frame, so the group COUNT
    scales while each group's SIZE is fixed. group_rows builds the pool grouping ONCE + one O(1) .get
    per frame -> O(T); a per-target rescan of the A-outfield pool would be O(T*players) -> O(T^2)."""
    frame_rows = []
    target_rows = []
    for f in range(n_frames):
        # A (team 1): keeper + 1 rearguard TARGET + 3 non-target outfielders (the control pool).
        frame_rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "team_id": 1,
                "player_id": 190,
                "is_ball": False,
                "is_goalkeeper": True,
                "x": 4.0,
                "y": 34.0,
            }
        )
        frame_rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "team_id": 1,
                "player_id": 100,
                "is_ball": False,
                "is_goalkeeper": False,
                "x": 18.0,
                "y": 30.0,
            }  # rearguard target
        )
        for i in range(3):
            frame_rows.append(
                {
                    "game_id": 1,
                    "period_id": 1,
                    "frame_id": f,
                    "team_id": 1,
                    "player_id": 110 + i,
                    "is_ball": False,
                    "is_goalkeeper": False,
                    "x": 40.0 + i,
                    "y": 30.0 + i,
                }  # pool
            )
        frame_rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "team_id": 2,
                "player_id": 200,
                "is_ball": False,
                "is_goalkeeper": False,
                "x": 80.0,
                "y": 34.0,
            }
        )
        frame_rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "team_id": None,
                "player_id": None,
                "is_ball": True,
                "is_goalkeeper": False,
                "x": 50.0,
                "y": 34.0,
            }
        )
        target_rows.append(
            {
                "game_id": 1,
                "period_id": 1,
                "frame_id": f,
                "team_id": 1,
                "player_id": 100,
                "actual_x": 18.0,
                "actual_y": 30.0,
                "imp_x": 15.0,
                "imp_y": 30.0,
                "frame_vec_x": -3.0,
                "frame_vec_y": 0.0,
            }
        )
    return pd.DataFrame(frame_rows), pd.DataFrame(target_rows)


def test_paired_vector_controls_rd_is_subquadratic():
    from silly_kicks.restdefense._probe import paired_vector_controls

    def measure(n):
        frames, targets = _paired_vector_controls_rd_input(n)
        with rows_scanned_counter() as c:
            paired_vector_controls(frames, targets, r=1, rng=np.random.default_rng(0))
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(128, 256, 512), label="paired_vector_controls_rd")


# ==================== territorial_defense (ADR-090 / TF-54b) ====================
def _td_scaling_upstream(n):
    """Scaled ``(actions, frames, domain, goal_map, xt)`` -- the upstream steps (select domain +
    resolve goals) run OUTSIDE the counter so each guard isolates ONE function's group_rows site."""
    from silly_kicks.territorial_defense._engine import select_arm_a_domain
    from silly_kicks.tracking import resolve_defended_goals
    from tests.territorial_defense._fixtures import make_fitted_xt, make_td_scaling_fixture

    actions, frames = make_td_scaling_fixture(n)
    return actions, frames, select_arm_a_domain(actions), resolve_defended_goals(frames), make_fitted_xt()


def test_classify_arm_a_domain_is_subquadratic():
    from silly_kicks.territorial_defense._engine import classify_arm_a_domain

    def measure(n):
        _actions, frames, domain, gm, _xt = _td_scaling_upstream(n)
        with rows_scanned_counter() as c:
            classify_arm_a_domain(domain, frames, goal_map_for=lambda *a: gm)  # O(1) group_rows.get per domain row
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 128, 256), label="classify_arm_a_domain")


def test_score_arm_a_is_subquadratic(monkeypatch):
    import silly_kicks.territorial_defense._compute as C
    from silly_kicks.territorial_defense._engine import classify_arm_a_domain

    # Stub the pitch-control arm to a constant so the guard isolates the group_rows frame-lookup +
    # remove_player_row growth (spec decision 4: count only the suspect op), not the O(1)-per-frame
    # pitch-control cost.
    monkeypatch.setattr(C, "arm_a_threat_suppressed", lambda *a, **k: 0.0)

    def measure(n):
        _actions, frames, domain, gm, xt = _td_scaling_upstream(n)
        classified = classify_arm_a_domain(domain, frames, goal_map_for=lambda *a: gm)
        with rows_scanned_counter() as c:
            C._score_arm_a(classified, frames, xt=xt, goal_map_for=lambda *a: gm, params=C._DEFAULT_PARAMS)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 128, 256), label="_score_arm_a")


def test_td_measure_match_is_subquadratic(monkeypatch):
    # The validation DRIVER (scripts/validate_territorial_defense._measure_match) builds group_rows over
    # the match frames ONCE and does one .get per scored Arm-A frame (ADR-068). Stub pitch control (both
    # the driver's bound `compute_threat_pc` and the arms' `tracking.compute_threat_pc`) so the guard
    # isolates that build + per-frame get growth, not the O(1)-per-frame pitch-control cost.
    import silly_kicks.tracking as T
    from scripts import validate_territorial_defense as V
    from tests.territorial_defense._fixtures import make_fitted_xt, single_match_scored

    monkeypatch.setattr(V, "compute_threat_pc", lambda *a, **k: 0.5)
    monkeypatch.setattr(T, "compute_threat_pc", lambda *a, **k: 0.5)
    xt = make_fitted_xt()

    def measure(n):
        actions, frames = single_match_scored(n)
        with rows_scanned_counter() as c:
            V._measure_match(("statsbomb", 1, actions, frames, 1, None), xt=xt)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 128, 256), label="td_measure_match")


def test_arm_a_batch_is_subquadratic(monkeypatch):
    # arm_a_threat_suppressed_batch groups BOTH legs via group_rows ONCE (ADR-019/ADR-068) and does one
    # .get per frame-group. Stub the per-frame pitch-control arm so the counter isolates the group_rows
    # build + per-group .get growth (scaling the frame-GROUP dimension), not the O(1)-per-frame cost.
    import silly_kicks.territorial_defense._arms as A

    monkeypatch.setattr(A, "arm_a_threat_suppressed", lambda *a, **k: 0.0)

    def measure(n):
        actual = pd.DataFrame(
            {
                "game_id": [1] * n,
                "period_id": [1] * n,
                "frame_id": list(range(n)),
                "player_id": [10] * n,
                "x": [1.0] * n,
                "y": [1.0] * n,
                "is_ball": [False] * n,
            }
        )
        cf = actual.copy()
        with rows_scanned_counter() as c:
            A.arm_a_threat_suppressed_batch(actual, cf, attacking_team_id_by_frame=1, xt=None, goal_map=None)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 128, 256), label="arm_a_threat_suppressed_batch")


def test_score_arm_b_is_subquadratic(monkeypatch):
    import silly_kicks.territorial_defense._compute as C

    # Stub the pitch-control arm; the guard isolates the ADR-068 seam -- opponent passes grouped by
    # game ONCE vs a per-defender full-passes rescan. Scaling GAMES makes the rescan quadratic and the
    # grouped-once lookup linear (see make_td_scaling_fixture).
    monkeypatch.setattr(C, "arm_b_threat_suppressed", lambda *a, **k: (0.0, (52.5, 34.0)))

    def measure(n):
        actions, frames, domain, gm, xt = _td_scaling_upstream(n)
        with rows_scanned_counter() as c:
            C._score_arm_b(actions, frames, domain, xt=xt, goal_map_for=lambda *a: gm, params=C._DEFAULT_PARAMS)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 128, 256), label="_score_arm_b")


def test_compute_territorial_defense_is_subquadratic(monkeypatch):
    # The public entry point builds group_rows over the frames ONCE (L7) and threads it into classify +
    # both arms (they do NOT rebuild). Stub the pitch-control arms so the counter isolates the
    # orchestrator's group_rows build + threaded per-frame/-defender .get growth (scaling GAMES, so the
    # ADR-068 grouped-once lookups stay linear while a rescan would go quadratic).
    import silly_kicks.territorial_defense._compute as C

    monkeypatch.setattr(C, "arm_a_threat_suppressed", lambda *a, **k: 0.0)
    monkeypatch.setattr(C, "arm_b_threat_suppressed", lambda *a, **k: (0.0, (52.5, 34.0)))

    def measure(n):
        actions, frames, _domain, _gm, xt = _td_scaling_upstream(n)
        with rows_scanned_counter() as c:
            C.compute_territorial_defense(actions, frames, xt=xt, frame_convention="match_ltr")
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 128, 256), label="compute_territorial_defense")


# ============================ ELASTIC-NW align (TF-57) ============================
def test_elastic_align_is_subquadratic():
    """align_events_to_frames calls group_rows in BOTH _detect_candidate_frames (feasible
    (frame,player) groups) and _build_frame_lookups (merged player-ball distances). This scales the
    episode + frame dimensions TOGETHER so a rescan-in-loop (O(episodes*frames)) would go quadratic;
    the real code windows candidates via np.searchsorted -> linear."""
    import pandas as pd

    from silly_kicks.tracking import align_events_to_frames

    def _fixture(n):
        n_frames = n * 10
        rows = []
        for f in range(n_frames):
            t = f / 25.0
            bx = 20.0 + float(f % 50)  # sawtooth -> ball moves, candidates exist
            rows.append(
                {
                    "game_id": 1,
                    "period_id": 1,
                    "frame_id": f,
                    "time_seconds": t,
                    "player_id": None,
                    "team_id": None,
                    "x": bx,
                    "y": 34.0,
                    "z": float("nan"),
                    "is_ball": True,
                }
            )
            for pid in range(4):
                rows.append(
                    {
                        "game_id": 1,
                        "period_id": 1,
                        "frame_id": f,
                        "time_seconds": t,
                        "player_id": f"p{pid}",
                        "team_id": 1 + pid % 2,
                        "x": 20.0 + pid * 20.0,
                        "y": 34.0,
                        "z": float("nan"),
                        "is_ball": False,
                    }
                )
        frames = pd.DataFrame(rows)
        actions = pd.DataFrame(
            {
                "action_id": range(n),
                "game_id": [1] * n,
                "period_id": [1] * n,
                "time_seconds": [i * 0.4 for i in range(n)],
                "player_id": [f"p{i % 4}" for i in range(n)],
                "team_id": [1 + i % 2 for i in range(n)],  # alternating team -> ~n possessions (episodes)
                "type_id": [0] * n,
                "type_name": ["pass"] * n,
                "result_name": ["success"] * n,
            }
        )
        return actions, frames

    def measure(n):
        actions, frames = _fixture(n)
        with rows_scanned_counter() as c:
            align_events_to_frames(actions, frames)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(32, 64, 128), label="elastic_align")


# ============================ TF-58 coordination (ADR-073) ============================
def _coord_multi_game_frames(n_games: int):
    from tests.coordination._fixtures import make_coordination_match

    parts = []
    for gi in range(n_games):
        g = make_coordination_match(seconds=2.0, hz=10.0, n_outfield=4, seed=58 + gi).copy()
        g["game_id"] = str(gi + 1)
        g["frame_id"] = g["frame_id"] + gi * 100_000
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def _coord_params():
    import dataclasses

    from silly_kicks.coordination._config import CoordinationParams

    return dataclasses.replace(CoordinationParams(), n_surrogates=0, welch_segment_s=20.0)


def _measure_coord_signals(n_games: int) -> int:
    from silly_kicks.coordination._signals import build_coordination_signals
    from silly_kicks.coordination._windows import period_windows

    frames = _coord_multi_game_frames(n_games)
    windows = period_windows(frames)
    params = _coord_params()
    with rows_scanned_counter() as c:
        build_coordination_signals(frames, windows=windows, params=params)
    return c["n"]


#: The guard and its mandatory rescan companion share ONE ladder and ONE threshold, or the pair proves nothing.
#: Measured 2026-09-28 (games -> rows scanned): real 3,963 rows/game, exponent 1.000 on every ladder; rescan shim
#: 1.486 on (8, 16, 32) but 1.566 on (8, 64) and 1.649 on (16, 32, 64). The per-game linear work grew after the
#: guard was written (detected_mask wiring), diluting the shim's quadratic term at small sizes until 1.486 slipped
#: under 1.5; larger sizes let the quadratic term dominate (-> 2), so the separation is structural, not tuned.
_COORD_SIGNALS_LADDER = (16, 32, 64)
_COORD_SIGNALS_MAX_EXPONENT = 1.2


def test_build_coordination_signals_is_subquadratic():
    assert_subquadratic_growth(
        _measure_coord_signals,
        sizes=_COORD_SIGNALS_LADDER,
        max_exponent=_COORD_SIGNALS_MAX_EXPONENT,
        label="build_coordination_signals",
    )


def test_build_coordination_signals_rescan_goes_superlinear(monkeypatch):
    # MANDATORY companion (ADR-073): a rescan shim in place of group_rows (full-frame boolean mask per .get)
    # makes the per-(game,period) lookup O(games^2) -> the same counter that passes above must FAIL here,
    # proving it discriminates the fix from the regression.
    import silly_kicks.coordination._signals as S

    real = S.group_rows

    def _rescan_group_rows(df, keys):
        real(df, keys)  # keep the real call's cost/behaviour available

        class _Shim:
            def get(self, *vals):
                mask = pd.Series(True, index=df.index)
                for k, v in zip(keys, vals, strict=False):
                    mask &= df[k] == v
                return df[mask]

        return _Shim()

    monkeypatch.setattr(S, "group_rows", _rescan_group_rows)
    with pytest.raises(AssertionError):
        assert_subquadratic_growth(
            _measure_coord_signals,
            sizes=_COORD_SIGNALS_LADDER,
            max_exponent=_COORD_SIGNALS_MAX_EXPONENT,
            label="coord_signals_rescan",
        )


def test_relative_phase_is_linear_in_pairs():
    from itertools import product

    import silly_kicks.coordination._compute as CC
    from silly_kicks.coordination._catalog import PairSpec
    from silly_kicks.coordination._columns import COORD_SIGNALS
    from silly_kicks.coordination._signals import build_coordination_signals
    from silly_kicks.coordination._windows import period_windows
    from tests.coordination._fixtures import make_coordination_match

    team_sigs = [s for s in COORD_SIGNALS if COORD_SIGNALS[s].scope == "team" and s != "possession"]
    all_pairs = [PairSpec("team_team", a, b, "canonical") for a, b in product(team_sigs, team_sigs)]
    assert len(all_pairs) >= 128, f"need >= 128 team_team pairs, have {len(all_pairs)}"

    frames = make_coordination_match(seconds=180.0, hz=10.0, provider="sportec")
    signals = build_coordination_signals(frames, windows=period_windows(frames), params=_coord_params())

    def measure(n):
        mp = pytest.MonkeyPatch()
        calls = call_counter(mp, CC, "circular_summary")
        try:
            CC.compute_relative_phase(signals, levels=["team_team"], pairs=all_pairs[:n])
        finally:
            mp.undo()
        return calls["n"]

    assert_subquadratic_growth(measure, sizes=(8, 32, 128), max_exponent=1.2, label="relative_phase_pairs")


def test_cluster_surrogate_never_rescores_the_period_per_draw():
    # R8 structural guard: the cluster-phase surrogate null re-scores ONLY the window rows, all draws at once
    # (shifted_rho_group_means), so cluster_phase runs once per (period, team, axis) whatever the draw and window
    # counts. The first build re-ran cluster_phase over the whole period per window x draw (9,162 calls, 108 s of a
    # 128 s SkillCorner match).
    import dataclasses

    import silly_kicks.coordination._compute as CC
    from silly_kicks.coordination._config import CoordinationParams
    from silly_kicks.coordination._signals import build_coordination_signals
    from silly_kicks.coordination._windows import period_windows
    from tests.coordination._fixtures import make_coordination_match

    frames = make_coordination_match(seconds=120.0, hz=10.0, provider="sportec")
    windows = pd.concat([period_windows(frames), period_windows(frames, length_s=20.0, step_s=10.0)], ignore_index=True)
    base = CoordinationParams()

    def measure(n_surrogates: int) -> tuple[int, int]:
        params = dataclasses.replace(
            base, n_surrogates=n_surrogates, welch_segment_s=20.0, min_shift_s=dict.fromkeys(base.min_shift_s, 5.0)
        )
        signals = build_coordination_signals(frames, windows=windows, params=params)
        mp = pytest.MonkeyPatch()
        phase_calls = call_counter(mp, CC, "cluster_phase")
        kernel_calls = call_counter(mp, CC, "shifted_rho_group_means")
        try:
            CC.compute_cluster_phase(signals)
        finally:
            mp.undo()
        return phase_calls["n"], kernel_calls["n"]

    few, many = measure(3), measure(19)
    assert few[0] == many[0] == 4  # 1 period x 2 teams x 2 axes -- not windows x draws
    assert many[1] > 0  # non-vacuity: the batched null actually ran
    assert few[1] == many[1]  # one kernel call per scored (window, team, axis), independent of the draw count


# ============================ ball-carrier pre-index (HFU fit-units spec 4.5) ============================
def test__pre_index_frames_is_subquadratic():
    """The one pass over the placed player rows: rows scanned by masks, groupbys and takes grow with the frames."""
    from silly_kicks.tracking._ball_carrier import _pre_index_frames
    from tests.tracking.test_pre_index_oracle_equality import _match

    def measure(n):
        frames = _match(n_frames=n, n_players=6)
        with rows_scanned_counter() as c:
            _pre_index_frames(frames)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 256, 1024), label="_pre_index_frames")


# ============================ W9.1 game-aware linker (Task 4) ============================
def _link_inputs(n: int, per_group: int = 32) -> tuple[pd.DataFrame, pd.DataFrame]:
    """n actions and n frames over n // per_group games, one period each: the work must scale with n, not with
    n times the number of (game, period) groups or n squared."""
    n_games = max(n // per_group, 1)
    game = np.repeat(np.arange(n_games), per_group)[:n]
    k = np.tile(np.arange(per_group), n_games)[:n]
    actions = pd.DataFrame({"game_id": game, "period_id": 1, "action_id": k, "time_seconds": k * 0.4 + 0.01})
    frames = pd.DataFrame(
        {"game_id": game, "period_id": 1, "frame_id": k, "time_seconds": k * 0.4, "source_provider": "synthetic"}
    )
    return actions, frames


def test_link_actions_to_frames_is_subquadratic():
    from silly_kicks.tracking.utils import link_actions_to_frames

    def measure(n):
        actions, frames = _link_inputs(n)
        with rows_scanned_counter() as c:
            link_actions_to_frames(actions, frames, on_low_coverage="ignore")
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(256, 1024, 4096), label="link_actions_to_frames")


def _candidate_inputs(n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    actions, frames = _link_inputs(n)
    actions = actions.assign(_gk=actions["game_id"].astype(str))
    frame_index = frames.assign(_gk=frames["game_id"].astype(str)).sort_values(["_gk", "period_id", "time_seconds"])
    return actions, frame_index.reset_index(drop=True)


def test__count_candidates_within_tolerance_is_subquadratic():
    from silly_kicks.tracking.utils import _count_candidates_within_tolerance

    def measure(n):
        actions, frame_index = _candidate_inputs(n)
        with rows_scanned_counter() as c:
            _count_candidates_within_tolerance(actions, frame_index, 0.2)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(256, 1024, 4096), label="_count_candidates_within_tolerance")


def _per_action_rescan(actions: pd.DataFrame, frame_index: pd.DataFrame, tolerance: float) -> list[int]:
    """The 4.139 shape of the candidate count: one boolean mask over every frame per action."""
    counts = []
    for gk, period, t in actions[["_gk", "period_id", "time_seconds"]].itertuples(index=False, name=None):
        near = (
            (frame_index["_gk"] == gk)
            & (frame_index["period_id"] == period)
            & ((frame_index["time_seconds"] - t).abs() <= tolerance)
        )
        counts.append(len(frame_index[near]))
    return counts


def test_candidate_counter_guard_discriminates():
    # companion: the same counter on a per-action rescan (the BASE_SHA shape) grows quadratically, so the guard above
    # would catch a regression to it
    def measure(n):
        actions, frame_index = _candidate_inputs(n)
        with rows_scanned_counter() as c:
            _per_action_rescan(actions, frame_index, 0.2)
        return c["n"]

    with pytest.raises(AssertionError, match="super-linear"):
        assert_subquadratic_growth(measure, sizes=(64, 256, 1024), label="old counter")


def test_linked_frame_rows_is_subquadratic():
    # W9.4 (Task 5): LinkedFrameRows groups the frame keys ONCE (group_rows) and takes each action's frame by an
    # O(1) position lookup. The fixture scales the frame count in TWO games (one action per frame, every frame id
    # in both games), so a per-action `frames[(game, period, frame) == key]` rescan would be O(actions * frames).
    from silly_kicks.tracking._link_identity import LinkedFrameRows

    def measure(n):
        one = _batch_pc_frames(n)
        frames = pd.concat([one, one.assign(game_id=2)], ignore_index=True)
        actions = pd.DataFrame(
            {
                "game_id": np.repeat([1, 2], n),
                "period_id": 1,
                "action_id": np.arange(2 * n),
                "frame_id": np.tile(np.arange(1, n + 1), 2),
            }
        )
        with rows_scanned_counter() as c:
            rows = LinkedFrameRows(actions, frames)
            for i, fid in enumerate(actions["frame_id"].to_numpy()):
                rows.get(i, fid)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(256, 1024, 4096), label="LinkedFrameRows")


def test_compute_shape_graphs_is_subquadratic(monkeypatch):
    # W5.2 (Task 11): compute_shape_graphs groups the outfield selection ONCE by (game, period, frame, team) and reads
    # each team-frame's rows by position. The graph itself is stubbed (a per-team-frame constant), so the counter
    # isolates the grouping and the row reads; the fixture scales the frame count, so a per-team-frame rescan of the
    # selection would be O(team-frames * rows).
    from silly_kicks.tracking import _shape_graph as sgm
    from tests._prod_fixtures import make_production_frames

    monkeypatch.setattr(sgm, "compute_shape_graph", lambda positions, *_a, **_k: sgm._empty_shape_graph(positions))

    def measure(n):
        frames = make_production_frames(n_frames=n, n_periods=1)
        with rows_scanned_counter() as c:
            sgm.compute_shape_graphs(frames, with_positions=False)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 256, 1024), label="compute_shape_graphs")


def _line_breaking_inputs(n: int):
    """``n`` passes, one per frame of a two-team frame set (10 outfield + a keeper each), so the action count and
    the frame count scale together; pre-linked outside the counter."""
    from silly_kicks.spadl import config as spadlconfig

    rng = np.random.default_rng(n)
    rows = []
    for fid in range(n):
        for team, x0 in ((5, 30.0), (6, 70.0)):
            for k in range(11):
                rows.append(
                    {
                        "game_id": 7,
                        "period_id": 1,
                        "frame_id": fid,
                        "time_seconds": fid / 25.0,
                        "team_id": team,
                        "player_id": team * 100 + k,
                        "is_ball": False,
                        "is_goalkeeper": k == 0,
                        "x": x0 + rng.normal(0.0, 8.0),
                        "y": rng.uniform(5.0, 63.0),
                        "team_attacking_direction": "ltr" if team == 5 else "rtl",
                        "source_provider": "synthetic",
                    }
                )
        rows.append(
            {"game_id": 7, "period_id": 1, "frame_id": fid, "time_seconds": fid / 25.0, "team_id": pd.NA,
             "player_id": pd.NA, "is_ball": True, "is_goalkeeper": False, "x": 52.5, "y": 34.0,
             "team_attacking_direction": None, "source_provider": "synthetic"}
        )  # fmt: skip
    frames = pd.DataFrame(rows)
    actions = pd.DataFrame(
        {
            "game_id": 7,
            "action_id": np.arange(n),
            "period_id": 1,
            "time_seconds": np.arange(n) / 25.0,
            "team_id": 5,
            "player_id": 501,
            "type_id": spadlconfig.actiontype_id["pass"],
            "start_x": 20.0,
            "start_y": rng.uniform(10.0, 58.0, n),
            "end_x": 80.0,
            "end_y": rng.uniform(10.0, 58.0, n),
        }
    )
    return actions, frames


def test_detect_line_breaking_is_subquadratic():
    # W6 (Task 12): one keyed opponent lookup through group_rows and a loop only over the rows that reach the
    # straddle; the fixture scales actions and frames together, so a per-action rescan of the frames would be
    # O(actions * frames).
    from silly_kicks.tracking import detect_line_breaking
    from silly_kicks.tracking.utils import link_actions_to_frames

    def measure(n):
        actions, frames = _line_breaking_inputs(n)
        links = link_actions_to_frames(actions, frames)[0]
        with rows_scanned_counter() as c:
            detect_line_breaking(actions, frames, links=links)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 256, 1024), label="detect_line_breaking")


def test_line_breaking_guard_discriminates(monkeypatch):
    # companion: a planted per-action rescan of the outfield frames (the regression the keyed lookup prevents)
    # grows super-linearly under the same counter and fixture, so the guard above would catch it. The plan's RED
    # premise (iterrows / drop_duplicates) does not hold: both are linear and neither is a row scan.
    from silly_kicks._frame_index import RowGroups
    from silly_kicks.tracking import detect_line_breaking
    from silly_kicks.tracking.utils import link_actions_to_frames

    real = RowGroups.positions

    def rescan(groups, *key):
        frame = groups.frame
        frame[frame["frame_id"] == int(key[2])]  # the full-table filter per action (every key here has frame_id third)
        return real(groups, *key)

    monkeypatch.setattr(RowGroups, "positions", rescan)

    def measure(n):
        actions, frames = _line_breaking_inputs(n)
        links = link_actions_to_frames(actions, frames)[0]
        with rows_scanned_counter() as c:
            detect_line_breaking(actions, frames, links=links)
        return c["n"]

    with pytest.raises(AssertionError, match="super-linear"):
        assert_subquadratic_growth(measure, sizes=(64, 256, 1024), label="planted rescan")


# ============================ ELASTIC end frames (cycle 6, A5) ============================
def test__end_terminations_is_subquadratic():
    """``_end_terminations`` reads the ball frames linearly (ADR-093); a rescan per termination would go quadratic."""
    from silly_kicks.spadl import config as spc
    from silly_kicks.tracking import _elastic_sync as es

    class _Counted(dict):
        def get(self, key, default=None):
            self.reads = getattr(self, "reads", 0) + 1
            return super().get(key, default)

    def measure(n):
        types = ["pass", "throw_in"] * n  # n ball outs; the ball leaves the pitch 10 frames after each pass
        actions = pd.DataFrame(
            {"action_id": range(2 * n), "time_seconds": [float(i) for i in range(2 * n)], "type_name": types,
             "type_id": [spc.actiontype_id[t] for t in types], "result_id": spc.result_id["success"]}
        )  # fmt: skip
        boundary = _Counted({f: 1.0 if f % 50 < 10 else -1.0 for f in range(50 * n)})
        ends: dict = {}
        start = {i: (25 * i,) for i in range(2 * n)}
        es._end_terminations(actions, start, ends, boundary, 25.0, 0.0, 125.0)
        assert len(ends) == n  # every termination got its end frame: the guard measures real work
        return boundary.reads

    assert_subquadratic_growth(measure, sizes=(64, 256, 1024), label="_end_terminations")


# ============================ ghost-GK feature build (L1a, H7) ============================
def test__extract_all_ghost_gk_features_is_subquadratic(monkeypatch):
    """Fails when the batch goes back to a per-frame frame build (4.153.0: a groupby frame and an ``ids_match`` per
    frame and keeper). One array build: the rows scanned by masks, groupbys and takes grow with the frames, and the
    team split is ONE ``ids_match`` per keeper team, not one per frame and keeper."""
    from silly_kicks.tracking import _ghost_gk
    from tests.tracking.test_ghost_gk import _make_multi_frame_fixture

    def measure(n):
        frames = _make_multi_frame_fixture(n_frames=n)
        with rows_scanned_counter() as c:
            _ghost_gk._extract_all_ghost_gk_features(frames, home_team_id=1)
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 256, 1024), label="_extract_all_ghost_gk_features")
    compares = call_counter(monkeypatch, _ghost_gk, "ids_match")
    _ghost_gk._extract_all_ghost_gk_features(_make_multi_frame_fixture(n_frames=64), home_team_id=1)
    assert compares["n"] == 2  # two keeper teams, whatever the frame count


# ============================ corner frame snapshots (L1a, H14) ============================
def _corner_frames(n):
    """``n`` frames 0.1 s apart in period 1, eleven players of team ``h`` and eleven of ``a`` per frame."""
    pids = np.arange(22)
    frame_id = np.repeat(np.arange(n), 22)
    return pd.DataFrame(
        {
            "period_id": 1,
            "frame_id": frame_id,
            "time_seconds": frame_id * 0.1,
            "team_id": np.tile(np.where(pids < 11, "h", "a"), n),
            "player_id": np.tile(pids.astype(str).astype(object), n),
            "x": np.tile(pids * 4.0, n),
            "y": np.tile(pids * 2.0, n),
            "is_ball": False,
        }
    )


@pytest.mark.parametrize("frames_per_game", [10**6, 4], ids=["one_game", "many_games"])
def test_frame_snapshots_is_subquadratic(frames_per_game):
    """Fails when a lookup or a game rescans the frame table (4.153.0's ``_nearest_frame_xy`` masked it per call).

    ``FrameSnapshots`` indexes a match's player rows ONCE (``group_rows`` by period and team) and every lookup takes
    only its frame's rows of its group; frames and lookups scale together, so a per-lookup rescan of the frame table
    would be O(lookups * frames). Not counted: each lookup's nearest-time argmin reads its group's time array, numpy
    work of O(group) per corner, immaterial at the ~10 corners of a match.
    """
    from silly_kicks.corners._encode import _snapshots_by_game

    def measure(n):
        frames = _corner_frames(n).assign(game_id=lambda f: (f["frame_id"] // frames_per_game).astype(str))
        with rows_scanned_counter() as c:
            snapshots_of = _snapshots_by_game(frames)
            for i in range(n):
                got = snapshots_of(str(i // frames_per_game)).nearest(1, i * 0.1 + 0.03, "h")
                assert got is not None and len(got) == 11  # one frame of team h: the guard measures real lookups
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(64, 256, 1024), label="FrameSnapshots")


def test_add_corner_gk_is_subquadratic():
    """Fails when a corner rescans the frame table: the games, the periods and the corners grow with the frames, so
    a mask over the table for each of them would be O(corners * frames)."""
    from silly_kicks.corners import add_corner_gk

    def measure(n):
        frames = _corner_frames(n).assign(source_provider="sportec")
        frames["game_id"], frames["period_id"] = (frames["frame_id"] // 6).astype(str), frames["frame_id"] // 3 % 2 + 1
        frames["is_goalkeeper"] = frames["player_id"].isin(["0", "11"])
        frames["team_attacking_direction"] = np.where(frames["team_id"].eq("h"), "ltr", "rtl")
        at = frames.drop_duplicates("frame_id").iloc[1::3]  # one corner in each period of each game
        corners = at[["game_id", "period_id"]].assign(corner_id=range(len(at)), t_kick=at["time_seconds"])
        corners = corners.assign(attacking_team_id="h", corner_side="left")
        with rows_scanned_counter() as c:
            out = add_corner_gk(corners, frames)
        assert out["gk_setup_source"].astype(str).str.startswith("computed").all()  # the guard measures real readings
        return c["n"]

    assert_subquadratic_growth(measure, sizes=(60, 240, 960), label="add_corner_gk")


def test_frame_snapshots_copies_no_frame_table():
    """Fails when the build copies the frame table (L1A-IMPL-08: the form before kept two copies of the player rows,
    about twice the table). The build keeps a reference to the frames and its own arrays: a key frame of period and
    team, the group positions, the times and the frame codes."""
    import tracemalloc

    from silly_kicks.corners import FrameSnapshots

    frames = _corner_frames(20_000)  # 440,000 player rows, then a ball row per frame and 7 more columns (15)
    ball = frames.drop_duplicates("frame_id").assign(is_ball=True, team_id=None, player_id=None)
    frames = pd.concat([frames, ball], ignore_index=True).assign(
        game_id="1", frame_rate=10.0, z=0.0, vx=0.0, vy=0.0, speed=0.0, source_provider="t"
    )
    tracemalloc.start()
    FrameSnapshots(frames)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # Measured over the table: 0.38 (pandas 2) and 0.60 (pandas 3); the form with the copies 1.64 and 1.15.
    assert peak < 0.9 * frames.memory_usage(deep=True).sum()


# ============================ the missing-value reader: each column once per call (ADR-141) =========================
def _column_reads(monkeypatch) -> dict[str, int]:
    """A pass-through counter on the reader's column form (``float_values``) in every library module that binds it.
    The scalar form (``float_value``) is not counted."""
    import sys

    from silly_kicks import _missing

    calls, real = {"n": 0}, _missing.float_values

    def _spy(values):
        calls["n"] += 1
        return real(values)

    for module in [m for name, m in sys.modules.items() if name.startswith("silly_kicks")]:
        if getattr(module, "float_values", None) is real:
            monkeypatch.setattr(module, "float_values", _spy)
    return calls


def _reader_loops():
    """Per loop function: a call on an input of ``n`` loop units, which returns the size of the loop that it ran."""
    import silly_kicks.tracking as T
    from silly_kicks.causal.opportunities import build_opportunities
    from silly_kicks.coordination._windows import _event_intervals, period_windows, possession_windows_from_frames
    from silly_kicks.duels import extract_duels
    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.team_metrics._pressing import _time_to_def_action
    from silly_kicks.tracking._ball_contact import detect_ball_contacts
    from silly_kicks.tracking._elastic_sync import (
        ElasticSyncParams,
        _inplay_episode_ids,
        _inplay_segments,
        _period_clocks,
    )
    from silly_kicks.tracking._ghost_gk import _build_score_lookup, _extract_all_ghost_gk_features
    from silly_kicks.tracking._occurrence_labels import _build_occurrence_labels
    from silly_kicks.tracking._off_ball_runs import _off_ball_runs_kernel
    from silly_kicks.tracking._press_commitment import compute_press_commitment
    from silly_kicks.tracking.features import add_obso
    from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames
    from silly_kicks.tracking.utils import slice_around_event
    from silly_kicks.win_probability._config import WinProbabilityParams
    from silly_kicks.win_probability._model import _build_interval_training
    from silly_kicks.win_probability._state import derive_match_states
    from tests.causal import _fixtures as CF
    from tests.duels.test_extract import _FAIL, _SUCCESS, _TACKLE, _TAKE_ON, _actions
    from tests.invariants.conftest_id_scalar import HOME, frames_attacking_wide, tracking_actions, tracking_frames
    from tests.tracking._defensive_credit_fixtures import one_action
    from tests.tracking.test_ghost_gk import _make_multi_frame_fixture
    from tests.tracking.test_obso import _make_pass_actions_and_frames
    from tests.tracking.test_press_commitment import _pc_frames
    from tests.tracking.test_stoppages import _acts, _frames

    def first(frames, n):  # the fixture's first n pre-windows (five frames each)
        return frames[frames["time_seconds"] <= 10.0 * n].reset_index(drop=True)

    duel = [
        {"type_id": _TACKLE, "team_id": 10, "result_id": _SUCCESS},
        {"type_id": _TAKE_ON, "team_id": 20, "player_id": 200, "result_id": _FAIL},
    ]

    def stoppage_periods(n):
        frames = pd.concat([_frames(range(100 * p, 100 * p + 10), period=p) for p in range(1, n + 1)])
        spans = T.event_stoppage_spans(_acts([(p, t, "pass", "success") for p in range(1, n + 1) for t in (0.2, 0.6)]))
        out = T.with_stoppage_state(frames.reset_index(drop=True), spans=spans)
        return out.loc[out["stoppage_state"] == "live", "period_id"].nunique()

    def pressed_actions(n):  # n pressed actions, 20 s apart, each with its own run-up frames
        times = [10.0 + 20.0 * k for k in range(n)]
        frames = _pc_frames([(t + dt, vx) for t in times for dt, vx in ((-0.4, 1.0), (-0.2, 2.0), (0.0, 3.0))])
        actions = pd.concat(
            [
                one_action(
                    type_name="pass",
                    result_name="success",
                    team_id=10,
                    player_id=5,
                    start_x=95.0,
                    start_y=34.0,
                    time_seconds=t,
                    action_id=k + 1,
                )
                for k, t in enumerate(times)
            ],
            ignore_index=True,
        )
        return int((compute_press_commitment(actions, frames)["press_commitment_source"] == "computed").sum())

    def obso_passes(n):  # the fixture's first n passes on its one set of frames (no xT: the placeholder EPV)
        actions, frames = _make_pass_actions_and_frames()
        with pytest.warns(T.SyntheticEPVWarning):
            out = add_obso(actions.iloc[:n].reset_index(drop=True), frames)
        return int(out["obso_actual"].notna().sum())

    def unlinked_periods(n, games=(1,)):  # n periods in each game, all actions 50,000 s after the frames
        import warnings

        frames0, actions0 = tracking_frames(), tracking_actions()
        units = [(g, p) for g in games for p in range(1, n + 1)]
        frames = pd.concat(
            [
                frames0.assign(game_id=g, period_id=p, frame_id=frames0["frame_id"] + 1_000_000 * (10 * g + p))
                for g, p in units
            ],
            ignore_index=True,
        )
        actions = pd.concat(
            [
                actions0.assign(game_id=g, period_id=p, time_seconds=actions0["time_seconds"] + 50_000.0)
                for g, p in units
            ],
            ignore_index=True,
        )
        actions["action_id"] = range(len(actions))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            T.link_actions_to_frames(actions, frames, on_low_coverage="warn")
        return sum("period" in str(w.message) for w in caught)  # one message for each unlinked (game, period)

    def causal_spells(n):  # n wide-area spells of team 5, each ended by a central ball (out of the domain)
        poss, xy = {}, {}
        for k in range(n):
            for dt, ball in ((0.0, CF.WIDE), (0.2, CF.WIDE), (0.4, CF.CENTRAL)):
                t = round(10.0 + 5.0 * k + dt, 3)
                poss[t], xy[t] = 5, ball
        return len(build_opportunities(CF.frames(poss, xy), CF.actions([]), home_team_id="5", model_metadata=CF.META))

    def restart_periods(n):  # n periods of one game, each with a 30 s dead span before a throw-in
        rows = [(p, t, ty, "success") for p in range(1, n + 1) for t, ty in ((10.0, "pass"), (40.0, "throw_in"))]
        acts = _acts(rows)
        return len(_event_intervals(acts.assign(game_id=1, action_id=range(len(acts))), 5.0)[0])

    def loss_periods(n):  # n periods, each with a loss at 10 s and the team's defensive action at 15 s
        acts = pd.DataFrame({"type_id": 1, "period_id": range(1, n + 1), "time_seconds": 15.0})
        spells = pd.DataFrame({"period_id": range(1, n + 1), "end_time": 10.0})
        assert _time_to_def_action(acts, spells, [1]) == 5.0
        return spells["period_id"].nunique()

    def contact_periods(n):  # the zigzag ball path once in each of n periods
        frames = pd.concat([_ball_zigzag_frames(30).assign(period_id=p) for p in range(1, n + 1)], ignore_index=True)
        return detect_ball_contacts(frames)["period_id"].nunique()

    def alive_runs(n):  # n periods of five frames, each split into two alive runs by a dead frame
        frames = pd.concat([_frames(range(10 * p, 10 * p + 5), period=p) for p in range(1, n + 1)], ignore_index=True)
        return frames.assign(ball_state=np.where(frames["frame_id"] % 10 == 2, "dead", "alive"))

    def second_runs(n):  # one action in the second alive run of each of n periods: episode 1 each
        acts = pd.DataFrame({"game_id": 7, "period_id": range(1, n + 1), "time_seconds": 0.35})
        return int(_inplay_episode_ids(acts, alive_runs(n), params=ElasticSyncParams()).sum())

    def goal_games(n):  # n games, one home goal each
        shot, success = spadlconfig.actiontype_id["shot"], spadlconfig.result_id["success"]
        acts = pd.DataFrame(
            {"game_id": range(n), "period_id": 1, "time_seconds": 30.0, "team_id": 10, "type_id": shot,
             "result_id": success}
        )  # fmt: skip
        score = _build_score_lookup(acts, home_team_id=10)
        return sum(score(g, 1, 60.0) == 1.0 for g in range(n))

    def event_groups(n):  # n periods, each with a frame at 0 s and the team's event at 1 s
        frames_index = pd.DataFrame({"game_id": 1, "period_id": range(1, n + 1), "team": 10, "time_seconds": 0.0})
        events = pd.DataFrame({"game_id": 1, "period_id": range(1, n + 1), "team_id": 10, "time_seconds": 1.0})
        return int(_build_occurrence_labels(frames_index, events, horizon=2.0, frame_team_col="team").sum())

    def sliced_periods(n):  # n periods of five frames, one action in each
        frames = pd.concat([_frames(range(10 * p, 10 * p + 5), period=p) for p in range(1, n + 1)], ignore_index=True)
        acts = pd.DataFrame({"action_id": range(n), "period_id": range(1, n + 1), "time_seconds": 0.2})
        return len(slice_around_event(acts, frames, 0.1, 0.1))  # its loop over periods (_slice_periods)

    def possession_games(n):  # n copies of one 20 s game: each has its possession spells
        from tests.coordination._fixtures import make_coordination_match

        one = make_coordination_match(seconds=20.0, hz=10.0)
        frames = pd.concat(
            [one.assign(game_id=str(g), frame_id=one["frame_id"] + g * 100_000) for g in range(n)], ignore_index=True
        )
        return len(possession_windows_from_frames(frames))

    def match_games(n):  # n games of two teams, with a goal of team 10 (the home team) in each
        pass_id, shot = spadlconfig.actiontype_id["pass"], spadlconfig.actiontype_id["shot"]
        success = spadlconfig.result_id["success"]
        plays = ((10, pass_id, 10.0), (20, pass_id, 600.0), (10, shot, 1200.0), (20, pass_id, 2700.0))
        rows = [
            {"game_id": g, "period_id": 1, "time_seconds": t, "team_id": team, "player_id": 1, "type_id": ty,
             "result_id": success, "action_id": k, "home_team_id": 10}
            for g in range(n)
            for k, (team, ty, t) in enumerate(plays)
        ]  # fmt: skip
        return to_typed_ids(pd.DataFrame(rows))

    # The bundled xCross model is memoized: its load checks call the extractor once per process. Load it before the
    # count, so that the count of compute_xcross_attempt does not depend on the order of the tests.
    T.XCrossAttemptModel.from_variant()
    return {
        "_extract_all_ghost_gk_features": lambda n: len(
            _extract_all_ghost_gk_features(_make_multi_frame_fixture(n_frames=4 * n), home_team_id=1)[0]
        ),
        "period_windows": lambda n: len(period_windows(_coord_multi_game_frames(n))),
        "smooth_frames": lambda n: smooth_frames(_coord_multi_game_frames(n))["game_id"].nunique(),
        "derive_velocities": lambda n: derive_velocities(smooth_frames(_coord_multi_game_frames(n)))[
            "game_id"
        ].nunique(),
        "_period_clocks": lambda n: len(_period_clocks(_coord_multi_game_frames(n), ElasticSyncParams())),
        "prepare_ghost_outfield_training_data": lambda n: len(
            T.prepare_ghost_outfield_training_data(
                first(tracking_frames(), n).assign(team_in_possession=HOME),
                tracking_actions(),
                home_team_id=HOME,
                both_teams=True,
            )
        ),
        "prepare_xcross_training_data": lambda n: len(
            T.prepare_xcross_training_data(first(frames_attacking_wide(), n), tracking_actions(), home_team_id=HOME)[0]
        ),
        "extract_duels": lambda n: len(
            extract_duels(_actions([{**row, "time_seconds": 60.0 * k} for k in range(n) for row in duel]))[0]
        ),
        "with_stoppage_state": stoppage_periods,
        "compute_xcross_attempt": lambda n: len(
            T.compute_xcross_attempt(first(frames_attacking_wide(), n), home_team_id=HOME, actions=tracking_actions())
        ),
        "prepare_xshot_training_data": lambda n: len(
            T.prepare_xshot_training_data(first(frames_attacking_wide(), n), tracking_actions(), home_team_id=HOME)[0]
        ),
        "compute_press_commitment": pressed_actions,
        "add_obso": obso_passes,
        "build_opportunities": causal_spells,
        "_enforce_link_coverage": unlinked_periods,
        "_enforce_multigame_coverage": lambda n: unlinked_periods(n, games=(1, 2)),
        "possession_windows_from_frames": possession_games,
        "_event_intervals": restart_periods,
        "_time_to_def_action": loss_periods,
        "detect_ball_contacts": contact_periods,
        "_inplay_segments": lambda n: len(_inplay_segments(alive_runs(n))),
        "_inplay_episode_ids": second_runs,
        "_build_score_lookup": goal_games,
        "_build_occurrence_labels": event_groups,
        "_off_ball_runs_kernel": lambda n: len(_off_ball_runs_kernel(*_multi_game_off_ball(n), home_team_id=1)),
        "_slice_periods": sliced_periods,
        "_build_interval_training": lambda n: len(
            set(_build_interval_training(match_games(n), None, None, WinProbabilityParams.default())[2])
        ),
        "derive_match_states": lambda n: derive_match_states(match_games(n), params=WinProbabilityParams.default())[
            "game_id"
        ].nunique(),
    }


@pytest.mark.parametrize(
    "name",
    [
        "_extract_all_ghost_gk_features",
        "period_windows",
        "smooth_frames",
        "derive_velocities",
        "_period_clocks",
        "prepare_ghost_outfield_training_data",
        "prepare_xcross_training_data",
        "extract_duels",
        "with_stoppage_state",
        "compute_xcross_attempt",
        "prepare_xshot_training_data",
        "compute_press_commitment",
        "add_obso",
        "build_opportunities",
        "_enforce_link_coverage",
        "_enforce_multigame_coverage",
        "possession_windows_from_frames",
        "_event_intervals",
        "_time_to_def_action",
        "detect_ball_contacts",
        "_inplay_segments",
        "_inplay_episode_ids",
        "_build_score_lookup",
        "_build_occurrence_labels",
        "_off_ball_runs_kernel",
        "_slice_periods",
        "_build_interval_training",
        "derive_match_states",
    ],
)
def test_the_reader_reads_each_column_once_whatever_the_loop_size(name, monkeypatch):
    """Fails when a loop place reads a column through the missing-value reader once per frame, window, action pair or
    period (ADR-141): two inputs that differ in the size of the function's own loop give one count of column reads."""
    run = _reader_loops()[name]
    reads = _column_reads(monkeypatch)
    small = run(1)
    reads_small = reads["n"]
    assert reads_small > 0  # non-vacuity: the function reads its columns through the reader
    big = run(2)
    assert small < big  # the second input ran the loop more often
    assert reads["n"] - reads_small == reads_small
