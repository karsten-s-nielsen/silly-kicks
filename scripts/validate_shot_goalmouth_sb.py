"""TF-48 owner-run validation harness: GS WC2022 tracking-derived goalmouth crossings
vs StatsBomb open-data hand-coded ``end_location`` (spec section 10; ADR-030).

Protocol (spec 2026-06-10-shot-goalmouth-psxg-design.md section 10):
  1.  Load GS matches (the staged tracking corpus) -> add_shot_goalmouth per match.
  2.  Read SB open data (the staged snapshot; competition 43 / season 106 = men's WC2022);
      map GS<->SB matches by team names (each staged unit's ``_home`` record: the pining
      manifest's ``home`` / ``away`` / ``date`` fields, recorded at staging).
  3.  OUTCOME-LITERAL RUNTIME ASSERT: the on-target literal set must be a subset of
      the actual statsbombpy vocabulary -- fail loud, never zero-match (spec L-4).
  4.  Shot matching GS<->SB per (match, period): tie-breaker ORDERING is
      (1) same period + same team + game-clock distance (nearest within +-10 s),
      (2) ambiguous (two candidates within 2 s of each other) -> UNMATCHED
      (reported, never best-effort matched).
  5.  HANDEDNESS SETTLEMENT BEFORE FLOORS (spec section 7 / H5; instrument REBUILT at
      round 2, ADR-030): the y-sign of the meters->SB mapping is settled on GK
      GEOMETRY -- per matched shot, the SB freeze-frame DEFENDING GK's y vs the
      GS-tracked GK's y (canonicalized via the engine's goal_x reflection). One
      well-identified object, fit-independent, no goal-mouth ball chaos; ASSERT
      agreement >= 0.8 (see _HANDEDNESS_FLOOR), else abort AFTER writing the report.
      The round-1 ball-tag vote (goal crossings vs SB end_location) is demoted to the
      informational ``handedness_ball_diag`` incl. an in-mouth plausibility split (a
      goal crossing outside the mouth is a self-evident measurement failure).
  6.  STRATIFY GOALS vs SAVES (H4): floors are calibrated/evaluated on GOALS only
      (true plane crossings); saves reported separately -- Delta(saves)-Delta(goals)
      quantifies the lakehouse PSxG train/serve shift for free.
  7.  Sensitivity (--sweep, pilot only): break_residual_m x {0.5, 0.75, 1.0, 1.5} on a
      10 fps-downsampled copy (every 3rd ball frame) of each match, plus the module
      constants invisible to the params surface (_REFINE_SPEED_JUMP_MS x {2, 3, 5} --
      patched on the module, documented).
  8.  Raw-z vs smoothed-z (--z-compare, pilot only): rebuilds ball z from the staged raw
      GS tracking artifact's ``ballsSmoothed`` records, re-runs the enrichment, and
      reports crossing deltas. Conclusion is relayed cross-session (the lakehouse
      adapter z-source switch is conditional on it -- spec section 2). Requires
      --pool-dataset (the staged raw provider files).
  9.  Per-shot diagnostics (--debug-shots; pilot AND the one-shot holdout -- the
      holdout may not be re-run, so its failure analysis must be capturable in the
      single pass; the tracer is verified byte-identical to the untraced run):
      records, for every MATCHED
      shot, the FULL-resolution ball window series + the kernel's fit internals
      (flight-run anchor, refined t0, segment growth + end reason, flight-core trim,
      z taxonomy) + the SB reference + the post-handedness dy/dz, all in the main
      --out artifact under ``debug_shots`` (sorted worst-|dy| first). Captured by
      WRAPPING the real kernel functions during the enrichment call itself -- zero
      replay drift (a separate replay-diag script went stale mid-loop on the first
      pilot and masked the plateau; consolidated here 2026-06-11).

Pilot subset: STRATIFIED 12 group-stage + 4 knockout GS matches (knockout = manifest
``date`` >= 2022-12-03, the first R16 day; GS match ids do NOT ascend with the
schedule -- probed 2026-06-10, ids span 3812..10517). Within each stratum: ascending
(date, id) order, first N. Deterministic.

An ADR-128 pipeline (refit 4.144.0, the HF move). The report is ``shot_goalmouth_sb_report.json``; a strict
handedness abort (holdout) is the flag ``handedness_diag.strict_abort_pending`` in it, printed as
``HANDEDNESS ABORT``::

    python -m scripts.validate_shot_goalmouth_sb --run-all --out <dir> --matches pilot --sweep \
        --z-compare --pool-dataset raw_provider
    python -m scripts.validate_shot_goalmouth_sb --run-all --out <dir> --matches holdout
"""

from __future__ import annotations

import bz2
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from silly_kicks.id_compat import ids_match, same_id

_SB_COMPETITION_ID = 43  # FIFA World Cup
_SB_SEASON_ID = 106  # 2022
_M_PER_YD = 0.9144
# On-target vocabulary -- ASSERTED against the live statsbombpy vocabulary at runtime
# (step 3); never trusted from spec text. 'Saved to Post' casing is LIVE-VERIFIED
# (2026-06-11 pilot: the spec-text guess 'Saved To Post' tripped the L-4 guard).
_SB_ON_TARGET = {"Goal", "Saved", "Saved to Post"}
_CLOCK_TOL_S = 10.0
_AMBIGUITY_GAP_S = 2.0
# Relaxed 0.9 -> 0.8 at floor registration (ADR-030, 2026-06-11): the gate's two hypotheses are
# separable -- a wrong sign reads ~0.1, frontier hand-tag noise reads 0.8-0.95 (the pilot's one
# dissenter is a measured GS-vs-SB sides-flip on a near-centre crossing, GS-corroborated). 0.8
# still discriminates; 0.9 would abort the one-shot holdout on a predictable false positive.
_HANDEDNESS_FLOOR = 0.8
_KNOCKOUT_FROM_DATE = "2022-12-03"  # first R16 day
_N_PILOT_GROUP, _N_PILOT_KNOCKOUT = 12, 4


def _pilot_holdout_split(manifest: list[dict]) -> tuple[list[str], list[str]]:
    """Stratified deterministic split per the module docstring."""
    rows = sorted(manifest, key=lambda m: (m["date"], int(m["id"])))
    group = [m["id"] for m in rows if m["date"] < _KNOCKOUT_FROM_DATE]
    knockout = [m["id"] for m in rows if m["date"] >= _KNOCKOUT_FROM_DATE]
    pilot = group[:_N_PILOT_GROUP] + knockout[:_N_PILOT_KNOCKOUT]
    holdout = [m["id"] for m in rows if m["id"] not in set(pilot)]
    return pilot, holdout


def _check_outcome_vocabulary(sb_shots: pd.DataFrame, seen_vocab: set) -> None:
    """Per-match: accumulate observed outcomes + HARD-FAIL on a case-insensitive
    near-miss of our literals (wrong casing would silently zero-match -- spec L-4).
    A rare literal (e.g. 'Saved To Post') legitimately won't appear in every match;
    the corpus-level subset check runs once at the end (`_assert_vocab_corpus`)."""
    vocab = set(sb_shots["shot_outcome"].dropna().unique())
    seen_vocab |= vocab
    ours_lower = {s.lower(): s for s in _SB_ON_TARGET}
    for v in vocab:
        ours = ours_lower.get(str(v).lower())
        if ours is not None and ours != v:
            raise AssertionError(
                f"SB outcome literal casing mismatch: live {v!r} vs ours {ours!r} -- "
                "fix _SB_ON_TARGET (spec L-4: a casing drift would silently zero-match)"
            )


def _assert_vocab_corpus(seen_vocab: set) -> None:
    """End-of-run: the workhorse literals MUST have been observed (a 16+-match corpus
    without any Goal/Saved means the join/literals are broken, not the data)."""
    required = {"Goal", "Saved"}
    missing = required - seen_vocab
    if missing:
        raise AssertionError(
            f"corpus-level on-target literals never observed: {sorted(missing)} "
            f"(observed vocabulary: {sorted(seen_vocab)}) -- spec L-4"
        )


def _retry(fn, attempts: int = 4, base_sleep: float = 5.0) -> Any:
    """Ride out transient network blips (DNS, resets) on the ~17 SB open-data calls a
    full run makes -- a 90-minute pilot should not die to one failed resolution."""
    import time

    for k in range(attempts):
        try:
            return fn()
        except Exception:
            if k == attempts - 1:
                raise
            time.sleep(base_sleep * (2**k))
    raise AssertionError("unreachable: the final attempt either returned or raised")


def _sb_shots_for(events: list[dict], seen_vocab: set) -> pd.DataFrame:
    shots = sb_shots_frame(events)
    _check_outcome_vocabulary(shots, seen_vocab)
    # SB minutes are cumulative-regulation per period (45*(p-1) base; ET 15-min blocks
    # continue at 90/105) -- EXACTLY the GS SPADL cumulative time base (loader-probed
    # 2026-06-11: GS P2 shots/frames sit at 2700+rel and matched SB cumulative TO THE
    # SECOND, e.g. 5647<->2947+2700). Use the cumulative clock UNCONVERTED on both
    # sides. The original period-relative conversion silently no_candidate'd ~ALL
    # period-2 shots (681/704 on the first holdout -- every pilot metric was P1-only)
    # and let late-P2 SB stoppage shots spuriously match early-GS-P2 ones.
    shots["_clock_s"] = shots["minute"] * 60 + shots["second"]
    end = shots["shot_end_location"]
    shots["_end_y_sb"] = end.map(lambda v: v[1] if isinstance(v, list) and len(v) >= 2 else np.nan)
    shots["_end_z_sb"] = end.map(lambda v: v[2] if isinstance(v, list) and len(v) >= 3 else np.nan)
    return shots


def _match_shots(gs_shots: pd.DataFrame, sb_shots: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Tie-breaker ordering per module docstring. Returns (matched, unmatched). Unmatched
    rows carry characterization fields (gs_type/gs_result/gs_period + nearest-SB clock
    distance / candidate spread) so the failure mix is auditable without a re-run."""
    matched, unmatched = [], []
    for _, g in gs_shots.iterrows():
        same = sb_shots[(sb_shots["period"] == g["period_id"]) & (sb_shots["_team_gs_id"] == g["team_id"])]
        info = {
            "gs_action_id": int(g["action_id"]),
            "gs_type": str(g.get("type_name", "")),
            "gs_result": str(g.get("result_name", "")),
            "gs_period": int(g["period_id"]),
        }
        cand = same[(same["_clock_s"] - g["time_seconds"]).abs() <= _CLOCK_TOL_S].copy()
        if cand.empty:
            dt_all = (same["_clock_s"] - g["time_seconds"]).abs()
            info["reason"] = "no_candidate"
            info["n_sb_same_team_period"] = len(same)
            info["nearest_sb_dt_s"] = round(float(dt_all.min()), 2) if len(dt_all) else None
            unmatched.append(info)
            continue
        cand["_d"] = (cand["_clock_s"] - g["time_seconds"]).abs()
        cand = cand.sort_values("_d")
        if len(cand) > 1 and float(cand["_d"].iloc[1] - cand["_d"].iloc[0]) < _AMBIGUITY_GAP_S:
            info["reason"] = "ambiguous"
            info["n_candidates"] = len(cand)
            info["cand_dts_s"] = [round(float(v), 2) for v in cand["_d"].to_numpy()[:3]]
            unmatched.append(info)
            continue
        matched.append({"gs": g, "sb": cand.iloc[0]})
    return matched, unmatched


_SIDE_MIN_M = 1.0  # only CLEARLY-sided voters count (near-centre side-signs are noise)
_SIDE_MIN_YD = 1.0
_GK_SIDE_MIN_M = 0.5  # GKs hug the centre; their positions are far less noisy than
_GK_SIDE_MIN_YD = 0.5  # goal-mouth ball tags, so a tighter clearly-sided bar is sound
_GK_TIME_TOL_S = 1.0  # GS GK sample must sit within this of the shot stamp
_MIN_SIDE_VOTES = 3
_GOAL_MOUTH_PLAUSIBLE_M = 3.66 + 0.11  # half-mouth + ball radius


def _settle_votes(votes: list[int], *, strict: bool) -> tuple[int, dict]:
    """Majority sign over flip(+1)/keep(-1) votes; assert >= _HANDEDNESS_FLOOR agreement.
    Returns (+1 for the FLIP mapping -- the expected answer per
    silly_kicks/spadl/statsbomb.py's inversion -- or -1, diagnostics dict). With fewer
    than _MIN_SIDE_VOTES voters, falls back to the in-repo converter-derived sign (+1)
    and RECORDS the fallback (never silent)."""
    diag: dict[str, object] = {
        "n_side_votes": len(votes),
        "votes_flip": votes.count(1),
        "votes_keep": votes.count(-1),
    }
    if len(votes) < _MIN_SIDE_VOTES:
        diag["fallback"] = "in-repo converter sign (+1 flip); too few clearly-sided voters"
        return 1, diag
    sign = 1 if sum(votes) > 0 else -1
    agreement = votes.count(sign) / len(votes)
    diag["agreement"] = round(agreement, 3)
    if agreement < _HANDEDNESS_FLOOR:
        # the FLOOR run (holdout) hard-aborts (spec H5) -- but the abort is RAISED BY
        # THE CALLER **after** the full report (incl. --debug-shots) is written: the
        # first one-shot holdout (2026-06-11) raised here pre-write and destroyed its
        # own failure-analysis data ("abort with a report" was always the contract).
        diag["below_floor"] = True
        diag["strict_abort_pending"] = bool(strict)
    return sign, diag


def _extract_sb_gk_y(sb_row) -> float:
    """SB shot freeze-frame -> the DEFENDING GK's y (SB attacking-frame yards), or NaN."""
    ff = sb_row.get("shot_freeze_frame")
    if not isinstance(ff, list):
        return float("nan")
    for p in ff:
        if not p.get("teammate") and (p.get("position") or {}).get("name") == "Goalkeeper":
            loc = p.get("location")
            if isinstance(loc, list) and len(loc) >= 2:
                return float(loc[1])
    return float("nan")


def _gs_gk_y_canonical(g, gk_frames: pd.DataFrame, goal_map) -> float:
    """GS-tracked DEFENDING-GK y at the shot stamp, canonicalized to the shooter's
    attacked-at-105 frame (the engine's own goal_x reflection), or NaN.

    ADR-055: ``goal_map`` is a ``GoalMap``, not a plain dict. The previous body scanned
    ``goal_map.items()`` and compared ``(k[0], k[1]) == key`` -- a RAW tuple against keys that
    are canonical STRINGS, so it matched nothing and every row silently returned NaN. The
    accessors canonicalize on the way in, which is exactly why the seam has them.
    """
    ends = goal_map.ends_in_period(g["game_id"], g["period_id"], allow_guess=True)
    # `same_id`, not `str(tid) != str(...)`: map keys are canonical strings while the action's
    # team id is whatever the caller's frame carries, and str() of an integral float renders
    # "2.0" against the key's "2".
    opp = [(tid, v) for tid, v in ends.items() if not same_id(tid, g["team_id"])]
    if len(opp) != 1:
        return float("nan")
    tid, goal_x = opp[0]
    sub = gk_frames[(gk_frames["period_id"] == g["period_id"]) & ids_match(gk_frames["team_id"], tid)]
    if sub.empty:
        return float("nan")
    dt = (sub["time_seconds"] - float(g["time_seconds"])).abs()
    i = dt.idxmin()
    if float(dt.loc[i]) > _GK_TIME_TOL_S:
        return float("nan")
    yv = float(sub.loc[i, "y"])
    return yv if float(goal_x) > 50.0 else 68.0 - yv


def _vote(gs_off: float, sb_off: float, min_m: float, min_yd: float) -> int | None:
    """flip(+1)/keep(-1) when clearly-sided on BOTH sources, else None."""
    if not (np.isfinite(gs_off) and np.isfinite(sb_off)):
        return None
    if abs(gs_off) < min_m or abs(sb_off) < min_yd:
        return None
    return 1 if np.sign(gs_off) != np.sign(sb_off) else -1


def _ball_handedness_diag(goal_rows: pd.DataFrame) -> dict:
    """INFORMATIONAL ball-tag diag (the round-1 gate input, demoted at round 2 --
    ADR-030): near-centre goal-mouth ball tags proved too noisy to settle a transform
    (in-mouth-filtered agreement 0.75-0.79 on BOTH pilot and holdout-r1, with several
    dissenters agreeing with SB exactly under keep). Also splits by PLAUSIBILITY: a
    GOAL whose derived crossing is outside the mouth is a self-evident measurement
    failure (flaggable without SB) and cannot be transform evidence."""
    votes_all: list[int] = []
    votes_plausible: list[int] = []
    for r in goal_rows.to_dict("records"):
        cy = float(r["crossing_y_m"]) if r["crossing_y_m"] is not None else float("nan")
        sy = float(r["sb_end_y"]) if r["sb_end_y"] is not None else float("nan")
        v = _vote(cy - 34.0, sy - 40.0, _SIDE_MIN_M, _SIDE_MIN_YD)
        if v is None:
            continue
        votes_all.append(v)
        if abs(cy - 34.0) <= _GOAL_MOUTH_PLAUSIBLE_M:
            votes_plausible.append(v)
    return {
        "n_votes": len(votes_all),
        "votes_flip": votes_all.count(1),
        "votes_keep": votes_all.count(-1),
        "in_mouth_n": len(votes_plausible),
        "in_mouth_flip": votes_plausible.count(1),
        "in_mouth_keep": votes_plausible.count(-1),
    }


def _delta_stats(sub: pd.DataFrame) -> dict:
    return {
        "n": len(sub),
        "dy_median_m": float(sub["dy"].median()) if len(sub) else None,
        "dy_p90_m": float(sub["dy"].quantile(0.9)) if len(sub) else None,
        "dz_median_m": float(sub["dz"].dropna().median()) if sub["dz"].notna().any() else None,
        "dz_p90_m": float(sub["dz"].dropna().quantile(0.9)) if sub["dz"].notna().any() else None,
    }


# Hand-set kernel module-constant sensitivity grid (spec 10.4 / plan M2; SK-S93). Swept on
# the 10 fps-downsampled copy where frame-rate stress is worst -- a 30 m/s ball moves ~3 m per
# 10 fps frame, so the contact-existence radius is the prime spurious-failure risk. Each is
# monkeypatched + restored; source_counts record the effect (a robust constant moves counts
# little across its row). Includes the v7 contact/flight constants + the SK-S93 additions
# (_FLIGHT_REACH_M earliest-reaching tie-break; the quad chip-curl signal floor).
_SWEEP_CONSTANTS: dict[str, tuple[float, ...]] = {
    "_CONTACT_EXIST_RADIUS_M": (3.0, 5.0, 8.0),
    "_CONTACT_RADIUS_M": (1.5, 2.0, 3.0),
    "_CONTACT_MAX_Z_M": (2.0, 2.6, 3.5),
    "_LOCAL_FIT_WINDOW_S": (0.3, 0.4, 0.6),
    "_FLIGHT_MIN_APPROACH_MS": (5.0, 7.0, 9.0),
    "_FLIGHT_REACH_M": (1.0, 2.0, 3.0),
    "_QUAD_MIN_LIN_RMSE_M": (0.35, 0.5, 0.8),
}


def _downsample_ball_to_10fps(frames: pd.DataFrame) -> pd.DataFrame:
    """SkillCorner-rate simulation: keep every 3rd BALL frame (29.97 -> ~10 fps);
    player rows untouched (only ball samples feed the fit)."""
    is_ball = frames["is_ball"].astype(bool)
    ball = frames[is_ball].sort_values(["period_id", "frame_id"])
    kept = ball.iloc[::3]
    return pd.concat([frames[~is_ball], kept], ignore_index=True)


def _smoothed_ball_z(raw_path: Path | None, frames: pd.DataFrame) -> pd.DataFrame | None:
    """Substitute ball z with the raw artifact's ``ballsSmoothed.z`` (probe 2026-06-10:
    a dict {visibility, x, y, z} per frame record). ``raw_path`` is the local copy of the staged raw tracking file
    (``raw_provider``); None when it is absent."""
    if raw_path is None:
        return None
    raw = raw_path.read_bytes()
    text = bz2.decompress(raw).decode("utf-8") if raw[:2] == b"BZ" else raw.decode("utf-8")
    zmap: dict[tuple[int, int], float] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        fr = json.loads(line)
        bs = fr.get("ballsSmoothed")
        if isinstance(bs, dict) and bs.get("z") is not None:
            zmap[(int(fr["period"]), int(fr["frameNum"]))] = float(bs["z"])
    out = frames.copy()
    is_ball = out["is_ball"].astype(bool)
    keys = list(zip(out.loc[is_ball, "period_id"], out.loc[is_ball, "frame_id"], strict=True))
    out.loc[is_ball, "z"] = [zmap.get((int(p), int(f)), np.nan) for p, f in keys]
    return out


def _jsonable(v):
    """Kernel result values -> JSON-safe (NaN/inf -> None; numpy scalars -> python)."""
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _summarize_internal(name: str, args: tuple, result) -> dict:
    """One JSON-safe record per traced kernel-helper call (see _KernelTracer)."""
    if name == "_find_flight_run":
        t = np.asarray(args[0], float)
        out: dict = {"run_start": None if result is None else int(result)}
        if result is not None:
            out["t_at_run_start"] = round(float(t[int(result)]), 3)
        return out
    if name == "_refine_contact":
        return {"t0": round(float(result), 3)}
    if name == "_grow_segment":
        end, reason, straddle = result
        return {
            "end": int(end),
            "reason": reason,
            "straddle": None if straddle is None else [int(straddle[0]), int(straddle[1])],
        }
    if name == "_trim_to_flight_core":
        ts_in, ts_out = np.asarray(args[0], float), np.asarray(result[0], float)
        return {
            "n_in": len(ts_in),
            "n_out": len(ts_out),
            "t_span_in": [round(float(ts_in[0]), 3), round(float(ts_in[-1]), 3)] if len(ts_in) else None,
            # NOTE: the trim re-zeroes its output times to the kept head sample
            "t_span_out": [round(float(ts_out[0]), 3), round(float(ts_out[-1]), 3)] if len(ts_out) else None,
        }
    if name == "_classify_z":
        profile, zstart = result
        return {"profile": profile, "zstart": int(zstart)}
    if name == "_collapse_held_samples":
        return {"n_in": len(args[0]), "n_out": len(result[0])}
    if name == "_z_onset":
        return {"onset": int(result)}
    return {"result": repr(result)}


class _KernelTracer:
    """--debug-shots capture: wraps the REAL ``_shot_goalmouth`` kernel functions for
    the duration of the main ``add_shot_goalmouth`` call, so the recorded internals are
    byte-identical to what produced the reported numbers (zero replay drift -- module
    docstring step 9). ``_fit_one_shot`` resolves its helpers via module globals at
    call time, so patching the module attributes intercepts the unmodified kernel.

    One record per ``_fit_one_shot`` call, in engine iteration order (= action order
    of the shot rows whose source is NOT unresolved/no_ball_frames -- the only two
    sources assigned without calling the kernel); the caller asserts that count.
    """

    _INNER = (
        "_collapse_held_samples",
        "_find_flight_run",
        "_refine_contact",
        "_grow_segment",
        "_trim_to_flight_core",
        "_classify_z",
        "_z_onset",
    )

    def __init__(self, sgm_module) -> None:
        self._sgm = sgm_module
        self.records: list[dict] = []
        self._current: dict = {}

    def __enter__(self) -> _KernelTracer:
        m = self._sgm
        self._orig = {n: getattr(m, n) for n in self._INNER}
        self._orig_fit = m._fit_one_shot
        for n in self._INNER:
            setattr(m, n, self._wrap_inner(n))
        m._fit_one_shot = self._wrap_fit()
        return self

    def __exit__(self, *exc) -> bool:
        for n, fn in self._orig.items():
            setattr(self._sgm, n, fn)
        self._sgm._fit_one_shot = self._orig_fit
        return False

    def _wrap_inner(self, name: str):
        fn = self._orig[name]
        cur = self._current

        def wrapped(*a, **k):
            r = fn(*a, **k)
            cur.setdefault(name, []).append(_summarize_internal(name, a, r))
            return r

        return wrapped

    def _wrap_fit(self):
        orig, cur, records, sgm = self._orig_fit, self._current, self.records, self._sgm

        def wrapped(t, x, y, z, *, goal_x, params, window_truncated=False, **kw):
            cur.clear()
            r = orig(t, x, y, z, goal_x=goal_x, params=params, window_truncated=window_truncated, **kw)
            # convenience t0 (derived the same way the kernel derives it; the raw
            # anchor records are alongside in ``internals`` if this ever disagrees)
            ffr = cur.get("_find_flight_run", [])
            rc = cur.get("_refine_contact", [])
            if ffr and ffr[0]["run_start"] is not None:
                t0 = ffr[0]["t_at_run_start"] + (sgm._MIN_VEL_BASELINE_S if ffr[0]["run_start"] > 0 else 0.0)
            elif rc:
                t0 = rc[0]["t0"]
            else:
                t0 = 0.0
            tv, xv, yv, zv = (np.asarray(v, float) for v in (t, x, y, z))
            records.append(
                {
                    "goal_x": float(goal_x),
                    "window_truncated": bool(window_truncated),
                    "contact_xy": [round(float(v), 2) for v in kw["contact_xy"]] if kw.get("contact_xy") else None,
                    "t0": round(float(t0), 3),
                    "series": {
                        "t": [round(float(v), 3) for v in tv],
                        "x": [round(float(v), 2) for v in xv],
                        "y": [round(float(v), 2) for v in yv],
                        "z": [round(float(v), 2) if np.isfinite(v) else None for v in zv],
                    },
                    "internals": dict(cur),
                    "result": {k: _jsonable(v) for k, v in r.items()},
                }
            )
            return r

        return wrapped


def _json_default(v):
    """The ONE conversion a match bundle is allowed to make on its way to a shard.

    Deliberately not ``default=str``, which the final report uses and which is wrong HERE: it
    renders ``pd.NA`` as the string ``"<NA>"``, and the debug block asks
    ``pd.isna(r["on_target_derived"])`` -- True for NA, False for the string -- so a shot with an
    unknown on-target verdict would come back from a shard reported as a MISS. Missing has to
    round-trip as ``None``. Anything else unknown RAISES here rather than being stringified into a
    plausible-looking value, which is the same reason `_settle_votes` records its fallback.
    """
    if isinstance(v, np.generic):
        return v.item()
    if v is pd.NA or v is pd.NaT:
        return None
    raise TypeError(f"{type(v).__name__} is not JSON-native and has no declared shard encoding: {v!r}")


def sb_shots_frame(events: list[dict]) -> pd.DataFrame:
    """The shots of one match's raw open-data events, flattened as ``statsbombpy`` flattened them for this harness
    (``sb.events`` then ``type == "Shot"``): in event order, ``type`` / ``team`` / ``shot_outcome`` as their names,
    ``shot_end_location`` and ``shot_freeze_frame`` as given (the freeze frame keeps its nested dicts)."""
    rows = []
    for ev in events:
        if (ev.get("type") or {}).get("name") != "Shot":
            continue
        shot = ev.get("shot") or {}
        rows.append(
            {
                "type": "Shot",
                "period": ev.get("period"),
                "minute": ev.get("minute"),
                "second": ev.get("second"),
                "team": (ev.get("team") or {}).get("name"),
                "shot_outcome": (shot.get("outcome") or {}).get("name"),
                "shot_end_location": shot.get("end_location"),
                "shot_freeze_frame": shot.get("freeze_frame"),
            }
        )
    cols = ["type", "period", "minute", "second", "team", "shot_outcome", "shot_end_location", "shot_freeze_frame"]
    return pd.DataFrame(rows, columns=cols)


def gs_manifest(data_root, dataset) -> list[dict]:
    """The Gradient Sports manifest of the staged tracking corpus: per unit (stem order) its ``id``, match ``date``
    and team names (``home`` / ``away``), from its ``_home`` record (`stage_tracking_corpus`). A unit without them is
    refused: the StatsBomb mapping and the pilot/holdout split read them."""
    from scripts._driver_sources import staged_match_meta, staged_source

    out = []
    for ref in staged_source(data_root, dataset, providers=["gradientsports"])[0]:
        meta = staged_match_meta(data_root, dataset, ref.stem) or {}
        if len(meta) < 3:
            raise ValueError(
                f"{ref.stem}: the staged unit records no match date and team names (its _home record); the StatsBomb "
                "mapping and the pilot/holdout split read them"
            )
        out.append(
            {"id": ref.game, "date": meta["match_date"], "home": meta["home_team_name"], "away": meta["away_team_name"]}
        )
    return out


def match_bundle(item, *, man, sb_matches, sb_events, raw_tracking, sweep, z_compare, debug_shots) -> pd.DataFrame:
    """One match -> its whole contribution, as a ONE-ROW ``(match_id, payload)`` frame (the match stage's unit).

    ``man`` is the match's manifest record (date, team names), ``sb_matches`` the WC2022 matches (``match_id``,
    ``_key`` = ``home|away``), ``sb_events(sb_match_id)`` a match's raw open-data events, ``raw_tracking(match_id)``
    the local copy of its raw Gradient Sports tracking file (``--z-compare``; None without it).


    WHY A JSON PAYLOAD RATHER THAN A TIDY TABLE. This match loop produces SIX heterogeneous
    outputs -- matched-shot rows, unmatched rows, a per-match report, sweep rows, a z-compare
    row, and the deeply-nested ``--debug-shots`` kernel capture -- and `for_each`'s contract is
    one tidy frame per item plus SUMMABLE counters. None of the five side outputs is summable
    (they are per-match records, not totals), and the debug capture is not tabular at all.
    Carrying only the shot rows and rebuilding the rest in memory was the alternative, and it
    is the shape that fails silently: a resumed pass would write a report whose
    ``per_match_reports`` / ``unmatched`` / ``sweep`` / ``debug_shots`` covered only the
    matches this pass happened to redo, while looking exactly like a full run. (It would also
    hard-fail on a spurious vocabulary-guard violation, since ``seen_vocab`` is filled here.)

    So the shard's tidy unit is the MATCH, and its payload is the bundle. Nothing here is lost
    on resume; the encoding is the one place that has to be exact, which is `_json_default`.
    """
    import silly_kicks.tracking._shot_goalmouth as sgm
    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.tracking import resolve_defended_goals
    from silly_kicks.tracking._gk_geometry import _truthy_bool
    from silly_kicks.tracking._shot_goalmouth import ShotGoalmouthParams, ShotGoalmouthReport
    from silly_kicks.tracking.features import add_shot_goalmouth

    shot_ids = [spadlconfig.actiontype_id[n] for n in ("shot", "shot_freekick", "shot_penalty")]
    _provider, match_id, actions, frames, home_id, *_ = item
    rows: list[dict] = []
    unmatched_all: list[dict] = []
    sweep_rows: list[dict] = []
    zcmp_rows: list[dict] = []
    debug_store: dict[str, dict] = {}
    seen_vocab: set = set()
    if debug_shots:
        with _KernelTracer(sgm) as tracer:
            enriched = add_shot_goalmouth(actions, frames)
    else:
        enriched = add_shot_goalmouth(actions, frames)
    gs_shots = enriched[enriched["type_id"].isin(shot_ids)]
    report = dict(ShotGoalmouthReport.from_frame(gs_shots).__dict__)

    def _bundle() -> pd.DataFrame:
        """This match's whole contribution, ready to shard. Called at every exit."""
        return pd.DataFrame(
            [
                {
                    "match_id": match_id,
                    "payload": json.dumps(
                        {
                            "rows": rows,
                            "report": report,
                            "unmatched": unmatched_all,
                            "sweep": sweep_rows,
                            "zcmp": zcmp_rows,
                            "debug": debug_store,
                            # Rides the bundle because `_assert_vocab_corpus` reads it AFTER the
                            # walk: a fully resumed run would otherwise observe an empty
                            # vocabulary and abort on a spurious vocabulary-guard violation.
                            "vocab": sorted(seen_vocab),
                        },
                        default=_json_default,
                    ),
                }
            ]
        )

    if debug_shots:
        called = gs_shots[~gs_shots["shot_crossing_source"].isin(["unresolved", "no_ball_frames"])]
        if len(called) != len(tracer.records):
            raise AssertionError(
                f"debug tracer mapping mismatch on match {match_id}: {len(called)} kernel-called "
                f"shots vs {len(tracer.records)} traced calls -- the source-based mapping "
                "contract in _KernelTracer's docstring no longer holds"
            )
        # Keyed by action id ALONE (as a string): the match is already the shard's identity, and
        # a JSON object cannot take the old `(match_id, action_id)` tuple as a key.
        for aid, rec in zip(called["action_id"], tracer.records, strict=True):
            debug_store[str(int(aid))] = rec

    ht, at = man["home"].lower().strip(), man["away"].lower().strip()
    cand = sb_matches[sb_matches["_key"] == f"{ht}|{at}"]
    if cand.empty:
        unmatched_all.append({"match_id": match_id, "reason": "no_sb_match_mapping", "key": f"{ht}|{at}"})
        return _bundle()
    sb_shots = _sb_shots_for(sb_events(int(cand.iloc[0]["match_id"])), seen_vocab)
    # team name -> GS team id: home from the loader; away = the other id among the
    # SHOT rows (shooters are always real teams -- the full actions frame can carry a
    # fillna-sentinel team_id=0 on a few rows, measured 10/1400 on match 10502, which
    # broke the old all-actions derivation). Fail loud if still ambiguous.
    shot_team_ids = {v for v in gs_shots["team_id"].dropna().unique()}
    away_ids = [t for t in shot_team_ids if str(t) != str(home_id)]
    if len(away_ids) != 1:
        unmatched_all.append(
            {
                "match_id": match_id,
                "reason": "away_id_unresolved",
                "shot_team_ids": [str(t) for t in sorted(shot_team_ids)],
            }
        )
        return _bundle()
    name_to_gs = {ht: type(gs_shots["team_id"].iloc[0])(home_id), at: away_ids[0]}
    sb_shots["_team_gs_id"] = sb_shots["team"].str.lower().str.strip().map(name_to_gs)

    matched, unmatched = _match_shots(gs_shots, sb_shots)
    unmatched_all.extend({**u, "match_id": match_id} for u in unmatched)
    # GK-geometry handedness inputs (round-2 instrument, ADR-030): the defending
    # GK's tracked y vs the SB freeze-frame GK -- per matched shot, fit-independent
    goal_map = resolve_defended_goals(frames)
    gk_frames = frames[_truthy_bool(frames["is_goalkeeper"])]
    for m in matched:
        rows.append(
            {
                "match_id": match_id,
                "gk_y_m": _gs_gk_y_canonical(m["gs"], gk_frames, goal_map),
                "sb_gk_y": _extract_sb_gk_y(m["sb"]),
                "gs_action_id": int(m["gs"]["action_id"]),
                "sb_outcome": m["sb"]["shot_outcome"],
                "on_target_sb": m["sb"]["shot_outcome"] in _SB_ON_TARGET,
                "source": m["gs"]["shot_crossing_source"],
                "z_profile": m["gs"]["shot_z_profile"],
                "crossing_y_m": m["gs"]["shot_crossing_y"],
                "crossing_z_m": m["gs"]["shot_crossing_z"],
                "on_target_derived": m["gs"]["shot_on_target_derived"],
                "sb_end_y": m["sb"]["_end_y_sb"],
                "sb_end_z": m["sb"]["_end_z_sb"],
                "is_goal": m["sb"]["shot_outcome"] == "Goal",
                # shooter context for --debug-shots inspection (harmless df extras)
                "gs_time_seconds": float(m["gs"]["time_seconds"]),
                "gs_start_x": float(m["gs"]["start_x"]),
                "gs_start_y": float(m["gs"]["start_y"]),
                "gs_period": int(m["gs"]["period_id"]),
                "sb_clock_s": float(m["sb"]["_clock_s"]),
            }
        )

    if sweep:  # pilot-only: per-frame-rate sensitivity (spec section 10.4)
        ds = _downsample_ball_to_10fps(frames)
        for br in (0.5, 0.75, 1.0, 1.5):
            p = ShotGoalmouthParams(break_residual_m=br)
            e_ds = add_shot_goalmouth(actions, ds, params=p)
            rep = ShotGoalmouthReport.from_frame(e_ds[e_ds["type_id"].isin(shot_ids)])
            sweep_rows.append(
                {"match_id": match_id, "axis": "break_residual_m@10fps", "value": br, **rep.source_counts}
            )
        for jump in (2.0, 3.0, 5.0):  # module constant, patched (documented in spec/plan)
            orig = sgm._REFINE_SPEED_JUMP_MS
            try:
                sgm._REFINE_SPEED_JUMP_MS = jump
                e_j = add_shot_goalmouth(actions, frames)
                rep = ShotGoalmouthReport.from_frame(e_j[e_j["type_id"].isin(shot_ids)])
            finally:
                sgm._REFINE_SPEED_JUMP_MS = orig
            sweep_rows.append(
                {"match_id": match_id, "axis": "_REFINE_SPEED_JUMP_MS", "value": jump, **rep.source_counts}
            )
        # v7 + SK-S93 module-constant sensitivity, swept on the 10 fps copy (frame-rate stress)
        for name, values in _SWEEP_CONSTANTS.items():
            orig = getattr(sgm, name)
            for v in values:
                try:
                    setattr(sgm, name, v)
                    e_c = add_shot_goalmouth(actions, ds, params=ShotGoalmouthParams())
                    rep = ShotGoalmouthReport.from_frame(e_c[e_c["type_id"].isin(shot_ids)])
                finally:
                    setattr(sgm, name, orig)
                sweep_rows.append({"match_id": match_id, "axis": f"{name}@10fps", "value": v, **rep.source_counts})

    if z_compare and raw_tracking is not None:  # pilot-only: raw-z vs smoothed-z (spec sections 1/10.4)
        sm = _smoothed_ball_z(raw_tracking(match_id), frames)
        if sm is not None:
            e2 = add_shot_goalmouth(actions, sm)
            a = gs_shots.set_index("action_id")["shot_crossing_z"]
            b = e2[e2["type_id"].isin(shot_ids)].set_index("action_id")["shot_crossing_z"]
            dz = (a - b).abs().dropna()
            zcmp_rows.append(
                {
                    "match_id": match_id,
                    "n": len(dz),
                    "dz_median_m": float(dz.median()) if len(dz) else None,
                    "dz_max_m": float(dz.max()) if len(dz) else None,
                }
            )
    return _bundle()


def build_report(bundles: pd.DataFrame, *, matches: str, debug_shots: bool, provenance: dict | None) -> dict:
    """The report of every match bundle (the legacy combine and verdicts, verbatim)."""
    rows, reports, unmatched_all = [], {}, []
    sweep_rows, zcmp_rows = [], []
    debug_store: dict[tuple[str, int], dict] = {}
    seen_vocab: set = set()
    for rec in bundles.to_dict("records"):  # the legacy shard walk, in its sorted-key order
        bundle = json.loads(rec["payload"])
        mid = rec["match_id"]
        rows.extend(bundle["rows"])
        reports[mid] = bundle["report"]
        unmatched_all.extend(bundle["unmatched"])
        sweep_rows.extend(bundle["sweep"])
        zcmp_rows.extend(bundle["zcmp"])
        seen_vocab |= set(bundle["vocab"])
        for aid, dbg in bundle["debug"].items():
            debug_store[(mid, int(aid))] = dbg

    _assert_vocab_corpus(seen_vocab)
    df = pd.DataFrame(rows)
    result: dict = {
        "matches_arg": matches,
        "sb_vocab_observed": sorted(seen_vocab),
        "n_matched": len(df),
        "n_unmatched": len(unmatched_all),
        "unmatched": unmatched_all,
        "per_match_reports": reports,
        "sweep": sweep_rows,
        "z_compare": zcmp_rows,
    }
    if len(df):
        usable = df[df["source"].isin(["observed", "extrapolated"]) & df["on_target_sb"]].copy()
        result["coverage_on_target"] = float(len(usable) / max((df["on_target_sb"]).sum(), 1))
        # GK-GEOMETRY handedness settlement (round-2 instrument, ADR-030): one vote per
        # matched shot from the SB freeze-frame GK vs the GS-tracked GK -- a single
        # well-identified object, independent of fit success and of goal-mouth ball
        # chaos (the round-1 ball-tag gate could not separate transform sign from
        # near-centre measurement noise: in-mouth-filtered agreement 0.75-0.79 on both
        # pilot and holdout-r1 with sign 16-5/17-5 -- a wrong sign reads ~0.2).
        gk_votes = []
        for r in df.to_dict("records"):
            gy = float(r["gk_y_m"]) if r["gk_y_m"] is not None else float("nan")
            sgy = float(r["sb_gk_y"]) if r["sb_gk_y"] is not None else float("nan")
            v = _vote(gy - 34.0, sgy - 40.0, _GK_SIDE_MIN_M, _GK_SIDE_MIN_YD)
            if v is not None:
                gk_votes.append(v)
        sign, hand_diag = _settle_votes(gk_votes, strict=(matches == "holdout"))
        hand_diag["instrument"] = "gk_freeze_frame"
        result["handedness_sign"] = sign
        result["handedness_diag"] = hand_diag
        goals = usable[usable["is_goal"]]
        if len(goals):
            result["handedness_ball_diag"] = _ball_handedness_diag(goals)

            # per-shot pairs for diagnosis (goals AND saves; action_id enables joining the
            # per-shot trajectory diagnostics for error categorization -- Option B)
            def _pairs(sub: pd.DataFrame):
                return [
                    {
                        "match_id": r["match_id"],
                        "action_id": int(r["gs_action_id"]),
                        "gs_y_m": round(float(r["crossing_y_m"]), 2),
                        "gs_z_m": round(float(r["crossing_z_m"]), 2) if np.isfinite(float(r["crossing_z_m"])) else None,
                        "sb_y": r["sb_end_y"],
                        "sb_z": r["sb_end_z"],
                        "source": r["source"],
                        "z_profile": r["z_profile"],
                    }
                    for r in sub.to_dict("records")
                ]

            result["goal_pairs"] = _pairs(goals)
            result["save_pairs"] = _pairs(usable[~usable["is_goal"]])
        usable["_y_sb"] = 40.0 - sign * (usable["crossing_y_m"] - 34.0) / _M_PER_YD
        usable["_z_sb"] = usable["crossing_z_m"] / _M_PER_YD
        usable["dy"] = (usable["_y_sb"] - usable["sb_end_y"]).abs() * _M_PER_YD
        usable["dz"] = (usable["_z_sb"] - usable["sb_end_z"]).abs() * _M_PER_YD
        result["goals"] = _delta_stats(usable[usable["is_goal"]])
        result["saves"] = _delta_stats(usable[~usable["is_goal"]])
        agree = usable["on_target_derived"].astype("boolean")
        result["on_target_agreement"] = float((agree == True).mean())  # noqa: E712
    if debug_shots and len(df):
        sign = result.get("handedness_sign", 1)
        dbg = []
        for r in df.to_dict("records"):  # dict access: itertuples types every field Scalar

            def _f(v) -> float:  # None-tolerant float (object columns can carry None)
                return float(v) if v is not None else float("nan")

            dy = dz = None
            cy, sy = _f(r["crossing_y_m"]), _f(r["sb_end_y"])
            if r["source"] in ("observed", "extrapolated") and np.isfinite(cy) and np.isfinite(sy):
                y_sb = 40.0 - sign * (cy - 34.0) / _M_PER_YD
                dy = round(abs(y_sb - sy) * _M_PER_YD, 2)
                cz, sz = _f(r["crossing_z_m"]), _f(r["sb_end_z"])
                if np.isfinite(cz) and np.isfinite(sz):
                    dz = round(abs(cz / _M_PER_YD - sz) * _M_PER_YD, 2)
            dbg.append(
                {
                    "match_id": r["match_id"],
                    "action_id": int(r["gs_action_id"]),
                    "sb_outcome": r["sb_outcome"],
                    "is_goal": bool(r["is_goal"]),
                    "on_target_sb": bool(r["on_target_sb"]),
                    "gs_period": int(r["gs_period"]),
                    "gs_time_seconds": round(float(r["gs_time_seconds"]), 2),
                    "sb_clock_s": round(float(r["sb_clock_s"]), 2),
                    "gs_start_xy": [round(float(r["gs_start_x"]), 2), round(float(r["gs_start_y"]), 2)],
                    "crossing_y_m": _jsonable(r["crossing_y_m"]),
                    "crossing_z_m": _jsonable(r["crossing_z_m"]),
                    "sb_end_y": _jsonable(r["sb_end_y"]),
                    "sb_end_z": _jsonable(r["sb_end_z"]),
                    "source": r["source"],
                    "z_profile": r["z_profile"],
                    "on_target_derived": None if pd.isna(r["on_target_derived"]) else bool(r["on_target_derived"]),
                    "dy_m": dy,
                    "dz_m": dz,
                    # full kernel capture; None when the kernel never ran for this shot
                    "kernel": debug_store.get((r["match_id"], int(r["gs_action_id"]))),
                }
            )
        dbg.sort(key=lambda e: (e["dy_m"] is None, -(e["dy_m"] or 0.0)))
        result["debug_shots"] = dbg
    if provenance is not None:
        result["run_commit"] = provenance["commit"]
        result["run_tree_dirty"] = provenance["dirty"]
    return result


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _sb_matches_work(key, ctx) -> dict:
    """The WC2022 matches of the open-data snapshot: ``match_id`` and the ``home|away`` key of the mapping."""
    import scripts._sb_open_data as sbod
    from scripts._driver_sources import resolve_cache_dir

    sbod.assert_statsbomb_open_data_mode()  # fail-closed public-only; pins the snapshot revision in this worker
    cache = resolve_cache_dir(ctx.params["cache_dir"])
    raw = _retry(lambda: sbod._open_matches(_SB_COMPETITION_ID, _SB_SEASON_ID, cache))
    if len(raw) == 0:
        raise AssertionError("the open-data snapshot holds 0 WC2022 matches -- open data unavailable?")
    return {
        "matches": [
            {
                "match_id": int(m["match_id"]),
                "_key": m["home_team"]["home_team_name"].lower().strip()
                + "|"
                + m["away_team"]["away_team_name"].lower().strip(),
            }
            for m in raw.values()
        ]
    }


def _gs_work(key, ctx) -> dict:
    manifest = gs_manifest(ctx.data_root, ctx.params["dataset"])
    pilot, holdout = _pilot_holdout_split(manifest)
    wanted = {"pilot": pilot, "holdout": holdout, "all": sorted((m["id"] for m in manifest), key=int)}
    return {"manifest": manifest, "wanted": list(wanted[ctx.params["matches"]])}


def _match_refs(ctx) -> list:
    from scripts._driver_sources import staged_source

    wanted = ctx.upstream("gs")["wanted"]
    return staged_source(
        ctx.data_root, ctx.params["dataset"], providers=["gradientsports"], match_ids={"gradientsports": wanted}
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, tracking_limit=ctx.params["tracking_limit"])


def _raw_tracking(ctx):
    """``match_id -> local copy of its raw Gradient Sports tracking file`` (None when not staged), over the
    ``--pool-dataset`` raw files; None without ``--z-compare`` or without that dataset."""
    p = ctx.params
    if not (p["z_compare"] and p["pool_dataset"]):
        return None
    from scripts._driver_sources import raw_build_paths, staged_raw_refs

    refs = {r.game: r for r in staged_raw_refs(ctx.data_root, p["pool_dataset"], provider="gradientsports")}

    def path(match_id):
        ref = refs.get(str(match_id))
        if ref is None:
            return None
        return raw_build_paths(ctx.data_root, p["pool_dataset"], ref, roles=("tracking",))["tracking"]

    return path


def _match_work(item, ctx) -> pd.DataFrame:
    import scripts._sb_open_data as sbod
    from scripts._driver_sources import resolve_cache_dir

    sbod.assert_statsbomb_open_data_mode()
    p = ctx.params
    cache = resolve_cache_dir(p["cache_dir"])
    by_id = {m["id"]: m for m in ctx.upstream("gs")["manifest"]}
    return match_bundle(
        item,
        man=by_id[str(item.match_id)],
        sb_matches=pd.DataFrame(ctx.upstream("sb_matches")["matches"]),
        sb_events=lambda mid: _retry(lambda: sbod._open_events(str(mid), cache)),
        raw_tracking=_raw_tracking(ctx),
        sweep=p["sweep"],
        z_compare=p["z_compare"],
        debug_shots=p["debug_shots"],
    )


def _bundles(results, ctx) -> pd.DataFrame:
    """Every match bundle in sorted-key order (the legacy shard walk)."""
    parts = [results[k] for k in sorted(results)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["match_id", "payload"])


def _report(key, ctx) -> FileSet:
    p = ctx.params
    result = build_report(
        ctx.upstream("matches"), matches=p["matches"], debug_shots=p["debug_shots"], provenance=ctx.prov
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("unmatched", "per_match_reports", "sweep", "debug_shots")},
            indent=2,
            default=str,
        )
    )
    diag = result.get("handedness_diag", {})
    if diag.get("strict_abort_pending"):
        # The handedness strict abort: the report is stored with the flag, and no floor may be read from it
        print(
            f"HANDEDNESS ABORT: agreement {diag.get('agreement')} < {_HANDEDNESS_FLOOR} on "
            f"{diag.get('n_side_votes')} clearly-sided goals -- transform ambiguous (the handedness strict abort)"
        )
    return FileSet({"shot_goalmouth_sb_report.json": json.dumps(result, indent=2, default=str).encode("utf-8")})


PIPELINE = Pipeline(
    name="validate_shot_goalmouth_sb",
    module="scripts.validate_shot_goalmouth_sb",
    params=(
        Param("dataset", str, "tracking_corpus", help="the staged tracking corpus (the Gradient Sports matches)"),
        # the campaign passes a driver's second and third datasets as --probe-dataset and --pool-dataset
        Param("probe_dataset", str, "sb_open", help="the StatsBomb open-data snapshot (the WC2022 shots)"),
        Param("pool_dataset", str, None, help="the raw provider files (the --z-compare tracking artifacts)"),
        Param("matches", str, "pilot", choices=("pilot", "holdout", "all")),
        Param("cache_dir", str, None, help="the open-data cache root (else $SILLY_KICKS_CORPUS_CACHE_DIR)"),
        Param("sweep", flag=True, help="pilot-only sensitivity sweep"),
        Param("z_compare", flag=True, help="pilot-only raw-vs-smoothed z (needs --pool-dataset)"),
        Param("debug_shots", flag=True, help="per matched shot: full-resolution ball window + kernel fit internals"),
        Param("tracking_limit", int, None, help="dev-smoke only; NEVER for the real run"),
    ),
    stages=(
        Stage(
            name="sb_matches",
            units=lambda ctx: ["only"],
            work=_sb_matches_work,
            reduce=lambda r, ctx: r["only"],
            uses_dataset=True,
            dataset_param="probe_dataset",
            dataset_files=lambda ctx: (),  # open data from the snapshot: no dataset file
        ),
        Stage(
            name="gs",
            units=lambda ctx: ["only"],
            work=_gs_work,
            reduce=lambda r, ctx: r["only"],
            params=("matches",),
            uses_dataset=True,
            dataset_files=lambda ctx: ["_home/*.json"],  # each unit's match date and team names
        ),
        ItemStage(
            name="matches",
            refs=_match_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_match_work,
            needs=("gs", "sb_matches"),
            reduce=_bundles,
            # What determines a bundle's CONTENT: each optional pass ADDS records to it, and --tracking-limit truncates
            # the frames the fit sees. --matches selects WHICH matches are walked and the key already separates them.
            params=("tracking_limit", "sweep", "z_compare", "debug_shots", "pool_dataset"),
            declare=lambda p: {
                "enrichment": "add_shot_goalmouth",
                "sb_competition": _SB_COMPETITION_ID,
                "sb_season": _SB_SEASON_ID,
                "clock_tol_s": _CLOCK_TOL_S,
                "ambiguity_gap_s": _AMBIGUITY_GAP_S,
            },
            uses_dataset=True,
            extra_datasets=("pool_dataset",),
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            reduce=lambda r, ctx: r["only"],
            params=("matches", "debug_shots"),
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
