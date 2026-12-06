"""validate_xg: the validation of the library xG (the library xG spec,
docs/superpowers/specs/2026-11-23-library-xg-model-design.md, section 7). An ADR-128 pipeline over the held-out
StatsBomb open data (``--dataset sb_open``) and the staged tracking corpus (``--probe-dataset``), reading two declared
``train_xg`` runs: the fit (``--fit-run``) and an independent reproduction (``--reproduction-run``):

``models`` (both runs, each file by its checksum) -> ``refs`` (the open-data matches the fit held out or only scored)
-> ``heldout`` (one unit per such match: its shots scored by both variants, with StatsBomb's xG as a reference) and
``tracking`` (one unit per tracking match of a served provider: its shots scored by both variants) -> ``report``
(``metrics.json``).

The report holds: the ADR-131 gates of both variants (from the fit's out-of-fold skill block); the repeatability
evidence that replaces the ADR-126 ship gate (no weights ship): the per-shot label band and the reproduction check; the
shot-context bar against the geometric variant; skill and calibration on the held-out open data per competition group;
per tracking provider skill and calibration against the goals (split by masked positions for a detection-aware
provider), IDSSE also against the DFL xG; the World Cup comparison of Gradient Sports tracking against the StatsBomb
freeze frames of the same shots; the responsiveness checks of construct validity; and the fit's same-date list, in
full. It sets no bar the owner has not set: each check is reported.

Usage (owner, on HF through a committed campaign that declares both train_xg runs):
    python -m scripts.validate_xg --run-all --store <store> --probe-dataset tracking_corpus --fit-run <run> \\
        --reproduction-run <run> --out <dir>
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

#: The World Cup shot match window: a Gradient Sports shot and a StatsBomb shot of the same team and period match when
#: their period clocks are this close (seconds); each shot matches at most once, the nearest pair first.
MATCH_WINDOW_S = 2.0

#: The tracking providers an xT-GK run serves (the spec's section 7, item 2).
SERVED_PROVIDERS = ("gradientsports", "idsse", "skillcorner")

_VARIANTS = ("geometric", "shot_context")
_WORLD_CUP_2022 = (43, 106)


# ---------------------------------------------------------------------------------------------- repeatability
def per_shot_band(variant: Mapping[str, Any], *, band: tuple[float, float] | None = None) -> dict:
    """The per-shot label band (the spec's section 7): ``n_positive`` equals the independent goal count of the raw
    events (exact), and the positive rate lies in ``band`` (`XGConfig.positive_rate_band`), both edges included."""
    from silly_kicks.xg import XGConfig

    lo, hi = band if band is not None else XGConfig().positive_rate_band
    count = int(variant["n_positive"]) == int(variant["independent_goal_count"])
    rate = float(variant["positive_rate"])
    in_band = bool(lo <= rate <= hi)
    return {"count_matches": count, "rate_in_band": in_band, "band": [lo, hi], "passes": count and in_band}


def reproduction_check(first: Mapping[str, Mapping], second: Mapping[str, Mapping]) -> dict:
    """The ADR-126 reproduction tripwire per variant, by its one implementation (`reproduces`): ``n_rows`` and
    ``n_positive`` exact, ``pr_auc`` and ``positive_rate`` within its relative delta (0.05)."""
    from scripts.validate_trained_artifact_integrity import reproduces

    def shaped(variant: str, m: Mapping[str, Any]) -> dict:
        metrics = {"pr_auc": m.get("pr_auc"), "positive_rate": m.get("positive_rate")}
        return {"n_rows": m.get("n_rows"), "n_positive": m.get("n_positive"), "shipped_variant": variant,
                "candidates": {variant: {"metrics": metrics}}}  # fmt: skip

    out: dict[str, bool] = {
        v: bool(reproduces(shaped(v, first[v]), shaped(v, second.get(v, {})))) for v in sorted(first)
    }
    out["passes"] = all(out[v] for v in sorted(first))
    return out


def variant_gates(variants: Mapping[str, Mapping]) -> dict:
    """The ADR-131 gates of each variant (`skill_gates`, the one implementation) on its skill block."""
    from silly_kicks.tracking._artifact_integrity import skill_gates

    out = {}
    for v in sorted(variants):
        gates = skill_gates(variants[v])
        out[v] = {"gates": gates, "passes": all(gates.values())}
    return out


def context_bar(comparison: Mapping[str, Any]) -> dict:
    """The shot-context bar: the chosen shot-context form against the geometric variant on the same rows and folds
    (the trainer's comparison); it passes by the fold rule (`train_xg.boosted_wins`): the mean per-fold log-loss gain
    above its fold-to-fold spread. A failed bar is reported, never hidden: the owner decides on its use."""
    from scripts.train_xg import boosted_wins

    chosen = comparison["form"]
    d = [float(f["geometric"]) - float(f[chosen]) for f in comparison["folds"]]
    arr = np.asarray(d)
    sd = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
    return {"chosen_form": chosen, "d": d, "mean": float(arr.mean()), "sd": sd, "passes": boosted_wins(d)}


# ---------------------------------------------------------------------------------------------- the declared fits
def resolve_runs(fit_run: str, reproduction_run: str) -> dict:
    """The two declared ``train_xg`` runs: the fit's ``metrics.json`` and both variants' model files, the
    reproduction's ``metrics.json``; each file read by `read_campaign_artifact` (its sha256 checked). Refuses the same
    run key twice, a run the job did not declare, a third run, and a fit without a variant's model."""
    from scripts._driver_sources import declared_campaign_inputs, read_campaign_artifact

    if fit_run == reproduction_run:
        raise ValueError("the reproduction must be another run key than the fit's: a run cannot reproduce itself")
    declared = declared_campaign_inputs()
    if not declared:
        raise ValueError("the fit and the reproduction must be declared campaign inputs of the job (two train_xg runs)")
    by_run: dict[str, list[dict]] = {}
    for d in declared:
        by_run.setdefault(d["run_key"], []).append(d)
    for run in (fit_run, reproduction_run):
        if run not in by_run:
            raise ValueError(f"run {run!r} is not a declared campaign input of the job; it declares {sorted(by_run)}")
    if set(by_run) != {fit_run, reproduction_run}:
        raise ValueError(f"the job declares runs beyond the fit and the reproduction: {sorted(by_run)}")
    out: dict[str, dict] = {}
    for role, run in (("fit", fit_run), ("reproduction", reproduction_run)):
        local = {d["path"]: read_campaign_artifact(run, d["path"], sha256=d["sha256"]) for d in by_run[run]}
        metrics_path = next((p for rel, p in local.items() if PurePosixPath(rel).name == "metrics.json"), None)
        if metrics_path is None:
            raise ValueError(f"run {run!r} declares no metrics.json")
        rec: dict[str, Any] = {
            "run_key": run,
            "sha256": {d["path"]: d["sha256"] for d in sorted(by_run[run], key=lambda d: d["path"])},
            "metrics": json.loads(Path(metrics_path).read_text(encoding="utf-8")),
        }
        if role == "fit":
            dirs = {}
            for v in _VARIANTS:
                model = next((p for rel, p in local.items() if PurePosixPath(rel).match(f"{v}/model.json")), None)
                sums = any(PurePosixPath(rel).match(f"{v}/SHA256SUMS") for rel in local)
                if model is None or not sums:
                    raise ValueError(f"the fit run {run!r} declares no {v} model (model.json and SHA256SUMS)")
                dirs[v] = str(Path(model).parent)
            rec["model_dirs"] = dirs
        out[role] = rec
    return out


# ------------------------------------------------------------------------------------------ the World Cup match rule
def match_world_cup_shots(gs: pd.DataFrame, sb: pd.DataFrame, *, window_s: float = MATCH_WINDOW_S):
    """Pairs of a Gradient Sports shot and a StatsBomb shot of one match: the same ``team`` (a label both sides map to)
    and ``period_id``, period clocks (``time_seconds``) at most ``window_s`` apart; each shot pairs at most once, the
    nearest pair first (ties by row order). Returns ``(pairs, counts)``: the pairs (``gs_row``, ``sb_row``, ``dt``,
    positional rows of the inputs) and the shot counts on each side, matched and unmatched."""
    cands = []
    sb_by = {k: g for k, g in sb.reset_index(drop=True).groupby(["team", "period_id"], sort=True)}
    for i, (team, period, t) in enumerate(gs[["team", "period_id", "time_seconds"]].itertuples(index=False)):
        group = sb_by.get((team, period))
        if group is None:
            continue
        dt = np.abs(group["time_seconds"].to_numpy(dtype=np.float64) - float(t))
        cands += [(float(d), i, int(j)) for d, j in zip(dt, group.index, strict=True) if d <= window_s]
    used_gs, used_sb, pairs = set(), set(), []
    for d, i, j in sorted(cands):
        if i not in used_gs and j not in used_sb:
            used_gs.add(i)
            used_sb.add(j)
            pairs.append((i, j, d))
    frame = pd.DataFrame(sorted(pairs), columns=["gs_row", "sb_row", "dt"])
    counts = {
        "n_gs": len(gs),
        "n_sb": len(sb),
        "n_matched": len(pairs),
        "n_gs_unmatched": len(gs) - len(pairs),
        "n_sb_unmatched": len(sb) - len(pairs),
        "window_s": float(window_s),
    }
    return frame, counts


# ---------------------------------------------------------------------------------------------- skill summaries
def _spearman(a: npt.ArrayLike, b: npt.ArrayLike) -> float | None:
    """The rank correlation of two equal-length arrays (pandas ranks); ``None`` under three rows."""
    x, y = pd.Series(np.asarray(a, dtype=np.float64)), pd.Series(np.asarray(b, dtype=np.float64))
    return float(x.corr(y, method="spearman")) if len(x) > 2 else None


def _summary(y: npt.ArrayLike, p: npt.ArrayLike, base_rate: float | None = None) -> dict:
    """Skill and calibration of ``p`` against the goals ``y`` on the rows with a finite ``p``: the trainer's
    measures (`train_xg._skill`), the calibration in the large (mean xG minus goal rate) and the unscored count."""
    from scripts.train_xg import _skill

    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    ok = np.isfinite(p)
    ys, ps = y[ok], p[ok]
    rate = float(ys.mean()) if base_rate is None and ys.size else (base_rate if base_rate is not None else float("nan"))
    out = _skill(ys, ps, rate)
    out["calibration_in_the_large"] = float(ps.mean() - ys.mean()) if ys.size else None
    out["n_unscored"] = int((~ok).sum())
    return out


def provider_report(rows: pd.DataFrame, column: str) -> dict:
    """Per provider, skill and calibration of ``column`` against the goals; for a detection-aware provider (its keeper
    or a defender may be undetected) also split by ``xg_n_masked_positions``: ``"0"``, ``"1+"`` and ``"no_frame"`` (no
    frame read, so no count; never read as unmasked)."""
    from silly_kicks.tracking._provider_visibility import _DETECTION_AWARE_PROVIDERS

    out: dict[str, dict] = {}
    for provider, g in rows.groupby("provider", sort=True):
        rec: dict[str, Any] = {"all": _summary(g["goal"], g[column])}
        if provider in _DETECTION_AWARE_PROVIDERS:
            masked = pd.to_numeric(g["xg_n_masked_positions"], errors="coerce").to_numpy(  # Int64: <NA> -> NaN
                dtype=np.float64, na_value=np.nan
            )
            buckets = {"0": masked == 0, "1+": masked >= 1, "no_frame": np.isnan(masked)}
            rec["by_masked"] = {b: _summary(g["goal"][m], g[column][m]) for b, m in buckets.items()}
        out[str(provider)] = rec
    return out


def responsiveness(rows: pd.DataFrame, context_model) -> dict:
    """The responsiveness checks of construct validity on real shots (the spec's section 7, item 3): the geometric xG
    falls with distance and rises with the goal-mouth angle (Spearman), and one more defender in the cone lowers the
    shot-context xG (the counterfactual of each scored shot)."""
    from silly_kicks.xg import XG_CONTEXT_FEATURES

    geo = rows[np.isfinite(rows["p_geometric"].to_numpy(dtype=np.float64))]
    out: dict[str, Any] = {
        "spearman_xg_distance": _spearman(geo["p_geometric"], geo["distance"]),
        "spearman_xg_angle": _spearman(geo["p_geometric"], geo["goal_angle"]),
    }
    feats = rows[list(XG_CONTEXT_FEATURES)]
    ctx = feats[np.isfinite(feats.to_numpy(dtype=np.float64)).all(axis=1)]
    if len(ctx):
        base = context_model.predict_proba(ctx)
        more = context_model.predict_proba(ctx.assign(defenders_in_cone=ctx["defenders_in_cone"] + 1))
        delta = more - base
        out |= {
            "defender_in_cone_mean_delta": float(delta.mean()),
            "defender_in_cone_share_lower": float((delta < 0).mean()),
        }
    out["n_shots"] = len(geo)
    out["falls_with_distance"] = out["spearman_xg_distance"] is not None and out["spearman_xg_distance"] < 0
    out["rises_with_angle"] = out["spearman_xg_angle"] is not None and out["spearman_xg_angle"] > 0
    out["defender_lowers"] = out.get("defender_in_cone_mean_delta", 0.0) < 0
    return out


# ---------------------------------------------------------------------------------------------- per match
def _models(ctx) -> dict:
    from silly_kicks.xg import XGModel

    dirs = resolve_runs(ctx.params["fit_run"], ctx.params["reproduction_run"])["fit"]["model_dirs"]
    return {v: XGModel.load(dirs[v]) for v in _VARIANTS}


def _scored(scored: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return scored.set_index("action_id")[["xg", "xg_source", "xg_n_masked_positions"]].add_prefix(prefix)


def heldout_rows(actions: pd.DataFrame, events: list[dict], ref, models: Mapping) -> pd.DataFrame:
    """One held-out open-data match: the trainer's shot rows (`train_xg.shot_rows`) with each variant's xG (the
    shot-context one from the freeze frames), StatsBomb's own xG and the clock and team of each shot."""
    from scripts import train_xg as txg
    from silly_kicks.providers.statsbomb import parse_shot_freeze_frames
    from silly_kicks.xg import compute_xg, shot_scenes_from_freeze_frames

    group = txg.competition_group(ref.competition_id, ref.season_id)
    rows = txg.shot_rows(actions, events, match_id=str(ref.match_id), group=str(group))
    scenes = shot_scenes_from_freeze_frames(actions, parse_shot_freeze_frames(events))
    geo = compute_xg(actions, model=models["geometric"])
    ctx = compute_xg(actions, scenes=scenes, model=models["shot_context"])
    shot = actions.set_index("action_id")
    aid = rows["action_id"].to_numpy()
    rows["p_geometric"] = geo.set_index("action_id")["xg"].reindex(aid).to_numpy(dtype=np.float64)
    rows["p_shot_context"] = ctx.set_index("action_id")["xg"].reindex(aid).to_numpy(dtype=np.float64)
    rows["statsbomb_xg"] = shot["xg"].reindex(aid).to_numpy(dtype=np.float64)
    rows["team"] = shot["team_id"].reindex(aid).astype(str).to_numpy()
    rows["period_id"] = shot["period_id"].reindex(aid).to_numpy()
    rows["time_seconds"] = shot["time_seconds"].reindex(aid).to_numpy(dtype=np.float64)
    rows["competition"] = f"{ref.competition_id}/{ref.season_id}"
    rows["home_team"] = str(ref.home_team_id)
    return rows


def tracking_rows(item, models: Mapping, meta: Mapping[str, str]) -> pd.DataFrame:
    """One tracking match: its shots (penalties included, by ``kind``: ``open``, ``free_kick``, ``penalty``; the
    report reads the penalties for the flag coverage only) scored by both variants (the shot-context one from the
    tracking frames), whether each is a header, the
    goals, the masked count, the DFL xG where the actions carry it (``xg``), the shot's ``time_source`` with the gap
    from the shot time back to the frame its scene reads (``frame_gap_s``, NaN where none), and the unit's match
    record."""
    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.spadl._goals import goal_mask, in_match_mask
    from silly_kicks.xg import compute_xg
    from silly_kicks.xg._scene import shot_frames

    actions = item.actions
    geo = compute_xg(actions, model=models["geometric"])
    ctx = compute_xg(actions, item.frames, model=models["shot_context"], home_team_id=item.home_team_id)
    shot_ids = [spadlconfig.actiontype_id[n] for n in ("shot", "shot_freekick", "shot_penalty")]
    shots = actions[actions["type_id"].isin(shot_ids).to_numpy() & in_match_mask(actions)]
    type_id = shots["type_id"].to_numpy()
    kind = np.select(
        [type_id == spadlconfig.actiontype_id["shot_penalty"], type_id == spadlconfig.actiontype_id["shot_freekick"]],
        ["penalty", "free_kick"],
        "open",
    )
    aid = shots["action_id"].to_numpy()
    g = geo.set_index("action_id").reindex(aid)
    c = ctx.set_index("action_id").reindex(aid)
    chosen = shot_frames(actions, item.frames).set_index("action_id").reindex(aid)
    return pd.DataFrame(
        {
            "provider": item.provider,
            "game": str(item.match_id),
            "action_id": aid,
            "team": shots["team_id"].astype(str).to_numpy(),
            "kind": kind,
            "is_header": (shots["bodypart_id"] == spadlconfig.bodypart_id["head"]).to_numpy().astype(np.float64),
            "period_id": shots["period_id"].to_numpy(),
            "time_seconds": shots["time_seconds"].to_numpy(dtype=np.float64),
            "goal": goal_mask(shots).to_numpy().astype(np.int8),  # the library goal rule (ADR-138)
            "p_geometric": g["xg"].to_numpy(dtype=np.float64),
            "p_shot_context": c["xg"].to_numpy(dtype=np.float64),
            "xg_n_masked_positions": pd.array(c["xg_n_masked_positions"].to_numpy(), dtype="Int64"),
            "time_source": shots["time_source"].astype(str).to_numpy() if "time_source" in shots.columns else "absent",
            "frame_gap_s": shots["time_seconds"].to_numpy(dtype=np.float64)
            - chosen["frame_time_seconds"].to_numpy(dtype=np.float64),
            "dfl_xg": pd.to_numeric(shots["xg"], errors="coerce").to_numpy(dtype=np.float64)
            if "xg" in shots.columns
            else np.nan,
            "unit_home_team": str(item.home_team_id),
            "unit_date": str(meta.get("match_date", ""))[:10],
            "unit_home_name": str(meta.get("home_team_name", "")),
            "unit_away_name": str(meta.get("away_team_name", "")),
        }
    )


# ---------------------------------------------------------------------------------------------- the report parts
def frame_gap_report(rows: pd.DataFrame) -> dict:
    """Per provider and ``time_source``: the shots, the shots with no frame in the window, and the median, 95th
    percentile and maximum of the gap from the shot time back to the frame the tracking scene reads (seconds)."""
    out: dict[str, dict[str, dict]] = {}
    for (provider, source), part in rows.groupby(["provider", "time_source"], sort=True):
        gap = part["frame_gap_s"].to_numpy(dtype=np.float64)
        seen = gap[np.isfinite(gap)]
        stats = {
            "n": len(part),
            "n_no_frame": len(part) - len(seen),
            "gap_median_s": float(np.median(seen)) if len(seen) else None,
            "gap_p95_s": float(np.quantile(seen, 0.95)) if len(seen) else None,
            "gap_max_s": float(seen.max()) if len(seen) else None,
        }
        out.setdefault(str(provider), {})[str(source)] = stats
    return out


def _coverage(is_penalty: np.ndarray, is_free_kick: np.ndarray, is_header: np.ndarray) -> dict:
    n, n_pen = len(is_penalty), int(is_penalty.sum())
    rest = ~is_penalty
    n_fk, n_head, n_rest = int((is_free_kick & rest).sum()), int((is_header & rest).sum()), int(rest.sum())
    return {
        "n_shots": n,
        "n_penalty": n_pen,
        "n_free_kick": n_fk,
        "n_header": n_head,
        "penalty_share": n_pen / n if n else None,
        "free_kick_share": n_fk / n_rest if n_rest else None,
        "header_share": n_head / n_rest if n_rest else None,
    }


def flag_coverage(tracking: pd.DataFrame, heldout: pd.DataFrame) -> dict:
    """Per tracking provider, how often its converted shots carry the three flags the xG reads (owner ruling 98): the
    header and free-kick shares among the non-penalty shots and the penalty share among all shots, beside StatsBomb's
    held-out shots (shoot-out shots out) as the reference. A share near 0 where StatsBomb's is not means the
    provider's converter does not see that flag, and its xG treats every shot as the default."""
    out: dict[str, dict] = {}
    for provider, g in tracking.groupby("provider", sort=True):
        kind = g["kind"].to_numpy()
        out[str(provider)] = _coverage(kind == "penalty", kind == "free_kick", g["is_header"].to_numpy() == 1)
    sb = heldout[(heldout["kind"] != "shootout").to_numpy()]
    out["statsbomb_heldout"] = _coverage(
        (sb["kind"] == "penalty").to_numpy(), sb["is_free_kick"].to_numpy() == 1, sb["is_header"].to_numpy() == 1
    )
    return out


def open_data_report(rows: pd.DataFrame, base_rate: float) -> dict:
    """Skill and calibration on the held-out open data per competition group, each variant against the base rate of
    the fit population and StatsBomb's own xG as a reference (never a target); open-play shots only."""
    open_play = rows[(rows["kind"] == "open").to_numpy()]
    out: dict[str, dict] = {}
    for col in ("p_geometric", "p_shot_context", "statsbomb_xg"):
        out[col] = {
            str(g): _summary(sub["goal"], sub[col], base_rate) for g, sub in open_play.groupby("group", sort=True)
        }
    return out


def world_cup_report(heldout: pd.DataFrame, tracking: pd.DataFrame, refs: list[dict], *, window_s: float) -> dict:
    """The World Cup 2022: each StatsBomb match paired with the Gradient Sports unit of the same date and a team name in
    common (`train_xg.normalise_team_name`); the teams mapped home/away by name; each pair's shots matched by
    `match_world_cup_shots`; the library xG from the tracking frames against the library xG from the freeze frames of
    the same shots, and against StatsBomb's xG. A match with no unit or with two or more is named in ``unpaired`` with
    its shot count (the spec's section 9: never dropped silently)."""
    from scripts.train_xg import normalise_team_name

    gs_rows = tracking[(tracking["provider"] == "gradientsports").to_numpy()]
    units = gs_rows.drop_duplicates("game")[["game", "unit_date", "unit_home_name", "unit_away_name", "unit_home_team"]]
    totals = {"n_match_pairs": 0, "n_gs": 0, "n_sb": 0, "n_matched": 0, "n_gs_unmatched": 0, "n_sb_unmatched": 0}
    n_matches, unpaired = 0, []
    matched = []
    for ref in sorted(refs, key=lambda r: str(r["match_id"])):
        if (int(ref["competition_id"]), int(ref["season_id"])) != _WORLD_CUP_2022:
            continue
        n_matches += 1
        sb_home, sb_away = (
            normalise_team_name(ref.get("home_team_name", "")),
            normalise_team_name(ref.get("away_team_name", "")),
        )
        on_date = units[(units["unit_date"] == str(ref.get("match_date", ""))[:10]).to_numpy()]
        hits = [
            u for u in on_date.itertuples(index=False)
            if {normalise_team_name(str(u.unit_home_name)), normalise_team_name(str(u.unit_away_name))}
            & ({sb_home, sb_away} - {""})
        ]  # fmt: skip
        if len(hits) != 1:  # no unique unit: the match and its shots are named, never dropped silently
            n_sb = int(((heldout["match_id"] == str(ref["match_id"])) & (heldout["kind"] == "open")).sum())
            unpaired.append({"match_id": str(ref["match_id"]), "n_candidate_units": len(hits), "n_sb_shots": n_sb})
            continue
        u = hits[0]
        flip = normalise_team_name(str(u.unit_home_name)) == sb_away
        sb = heldout[(heldout["match_id"] == str(ref["match_id"])).to_numpy() & (heldout["kind"] == "open").to_numpy()]
        sb = sb.assign(team=np.where(sb["team"] == str(ref["home_team_id"]), "home", "away")).reset_index(drop=True)
        gs = gs_rows[(gs_rows["game"] == u.game).to_numpy()]
        side = np.where(gs["team"] == u.unit_home_team, "home", "away")
        gs = gs.assign(team=np.where(side == "home", "away", "home") if flip else side).reset_index(drop=True)
        pairs, counts = match_world_cup_shots(gs, sb, window_s=window_s)
        totals["n_match_pairs"] += 1
        for k in ("n_gs", "n_sb", "n_matched", "n_gs_unmatched", "n_sb_unmatched"):
            totals[k] += counts[k]
        for i, j in zip(pairs["gs_row"], pairs["sb_row"], strict=True):
            matched.append((gs["p_shot_context"].iloc[i], sb["p_shot_context"].iloc[j], sb["statsbomb_xg"].iloc[j]))
    out: dict[str, Any] = {
        "rule": f"same team (home/away by name) and period, period clocks within {window_s} s, nearest pair first",
        **totals,
        "n_world_cup_matches": n_matches,
        "unpaired": unpaired,
        "n_sb_shots_unpaired": sum(u["n_sb_shots"] for u in unpaired),
    }
    pairs_arr = np.asarray(matched, dtype=np.float64).reshape(-1, 3)
    ok = np.isfinite(pairs_arr).all(axis=1)
    if ok.sum() > 2:
        a, b, c = pairs_arr[ok].T
        out |= {
            "n_scored_pairs": int(ok.sum()),
            "mean_abs_diff_tracking_vs_freeze_frame": float(np.abs(a - b).mean()),
            "spearman_tracking_vs_freeze_frame": _spearman(a, b),
            "spearman_tracking_vs_statsbomb_xg": _spearman(a, c),
        }
    return out


def idsse_report(tracking: pd.DataFrame) -> dict:
    """IDSSE against the DFL xG on the shots that carry it: each variant and the DFL xG against the goals, and the rank
    agreement of each variant with the DFL xG."""
    rows = tracking[(tracking["provider"] == "idsse").to_numpy()]
    rows = rows[np.isfinite(rows["dfl_xg"].to_numpy(dtype=np.float64))]
    out: dict[str, Any] = {"n_shots": len(rows), "dfl_xg": _summary(rows["goal"], rows["dfl_xg"])}
    for col in ("p_geometric", "p_shot_context"):
        sub = rows[np.isfinite(rows[col].to_numpy(dtype=np.float64))]
        out[col] = _summary(rows["goal"], rows[col])
        out[f"spearman_{col}_vs_dfl"] = _spearman(sub[col], sub["dfl_xg"])
    return out


# ---------------------------------------------------------------------------------------------- pipeline
_PARAMS = (
    Param("dataset", str, "sb_open", help="the staged StatsBomb open-data dataset (scripts/hf_jobs/datasets.toml)"),
    Param("probe_dataset", str, required=True, help="the staged tracking corpus (the served providers' shots)"),
    Param("fit_run", str, required=True, help="the run key of the declared train_xg fit"),
    Param("reproduction_run", str, required=True, help="the run key of the declared independent train_xg re-fit"),
    Param("window_s", float, MATCH_WINDOW_S, help="the World Cup shot match window (seconds)"),
    Param("cache_dir", str, None, help="raw open-data events cache root (else $SILLY_KICKS_CORPUS_CACHE_DIR)"),
)


def _models_work(key, ctx) -> dict:
    runs = resolve_runs(ctx.params["fit_run"], ctx.params["reproduction_run"])
    return {role: {k: v for k, v in rec.items() if k != "model_dirs"} for role, rec in runs.items()}


def _refs_work(key, ctx) -> dict:
    import scripts._sb_open_data as sbod
    from scripts import train_xg as txg

    sbod.assert_statsbomb_open_data_mode()  # fail-closed: public open data only
    fit = ctx.upstream("models")["fit"]["metrics"]
    keep = {str(h["match_id"]) for h in fit["held_out"]} | {str(m) for m in fit["evaluation_match_ids"]}
    wanted = set(txg.XG_FIT_COMPETITIONS) | set(txg.XG_WOMENS_COMPETITIONS)
    comps = sorted(c for c in sbod.all_open_competitions() if c in wanted)
    refs = [r for r in sbod.list_open_data_refs(comps) if str(r.match_id) in keep]
    return {"refs": [dataclasses.asdict(r) for r in sorted(refs, key=lambda r: str(r.match_id))]}


def _heldout_refs(ctx):
    from scripts._sb_open_data import OpenDataRef

    return [OpenDataRef(**d) for d in ctx.upstream("refs")["refs"]]


def _heldout_load(ref, ctx):
    import scripts._sb_open_data as sbod
    from scripts._driver_sources import resolve_cache_dir

    events = sbod.load_open_data_events(ref, cache_dir=resolve_cache_dir(ctx.params["cache_dir"]))
    return ref, events, sbod.open_data_actions(events, ref.match_id, ref.home_team_id)


def _heldout_work(item, ctx) -> pd.DataFrame:
    ref, events, actions = item
    return heldout_rows(actions, events, ref, _models(ctx))


def _tracking_refs(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(ctx.data_root, ctx.params["probe_dataset"], providers=list(SERVED_PROVIDERS))[0]


def _tracking_load(ref, ctx):
    from scripts._driver_sources import staged_load, staged_match_meta

    item = staged_load(ctx.data_root, ctx.params["probe_dataset"], ref)
    return item, staged_match_meta(ctx.data_root, ctx.params["probe_dataset"], ref.stem) or {}


def _tracking_work(item, ctx) -> pd.DataFrame:
    loaded, meta = item
    return tracking_rows(loaded, _models(ctx), meta)


def _concat(results, ctx) -> pd.DataFrame:
    from scripts._stages import combine_frames

    return combine_frames([results[k] for k in sorted(results)], ids=("match_id", "game", "team", "home_team"))


def _report_work(key, ctx) -> FileSet:
    models = ctx.upstream("models")
    fit, repro = models["fit"]["metrics"], models["reproduction"]["metrics"]
    variants = fit["variants"]
    heldout, with_penalties = ctx.upstream("heldout"), ctx.upstream("tracking")
    tracking = with_penalties[(with_penalties["kind"] != "penalty").to_numpy()]  # the penalties feed the coverage only
    comparison = variants.get("shot_context", {}).get("form_comparison")
    report = {
        "fit_run": models["fit"]["run_key"],
        "reproduction_run": models["reproduction"]["run_key"],
        "fit_sha256": models["fit"]["sha256"],
        "families": {"geometric": "xg_geometric", "shot_context": "xg_shot_context"},
        "gates": variant_gates(variants),
        "per_shot_band": {v: per_shot_band(variants[v]) for v in sorted(variants)},
        "reproduction": reproduction_check(variants, repro["variants"]),
        "context_bar": context_bar(comparison) if comparison else None,
        "open_data": open_data_report(heldout, float(variants["geometric"]["positive_rate"])),
        "providers": {v: provider_report(tracking, f"p_{v}") for v in _VARIANTS},
        "idsse_dfl": idsse_report(tracking),
        "frame_gap": frame_gap_report(tracking),
        "flag_coverage": flag_coverage(with_penalties, heldout),
        "world_cup": world_cup_report(
            heldout, tracking, ctx.upstream("refs")["refs"], window_s=float(ctx.params["window_s"])
        ),
        "responsiveness": responsiveness(heldout[(heldout["kind"] == "open").to_numpy()], _models(ctx)["shot_context"]),
        "same_date": list(fit.get("same_date", [])),
        "units_without_meta": list(fit.get("units_without_meta", [])),  # held nothing out; the cohort refuses them
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
    }
    from scripts.train_xg import _jsonable

    body = (json.dumps(_jsonable(report), indent=2, sort_keys=True) + "\n").encode("utf-8")
    return FileSet({"metrics.json": body})


def _one(results, ctx):
    return results["only"]


PIPELINE = Pipeline(
    name="validate_xg",
    module="scripts.validate_xg",
    params=_PARAMS,
    stages=(
        Stage(
            name="models",
            units=lambda ctx: ["only"],
            work=_models_work,
            reduce=_one,
            params=("fit_run", "reproduction_run"),
        ),
        Stage(
            name="refs",
            units=lambda ctx: ["only"],
            work=_refs_work,
            needs=("models",),
            reduce=_one,
            uses_dataset=True,
            dataset_files=lambda ctx: (),  # open data over HTTP / the mounted snapshot: no dataset file
        ),
        ItemStage(
            name="heldout",
            refs=_heldout_refs,
            key=lambda ref: ref.key,
            load=_heldout_load,
            work=_heldout_work,
            needs=("models", "refs"),
            reduce=_concat,
            uses_dataset=True,
        ),
        ItemStage(
            name="tracking",
            refs=_tracking_refs,
            key=lambda ref: ref.key,
            load=_tracking_load,
            work=_tracking_work,
            needs=("models",),
            reduce=_concat,
            uses_dataset=True,
            dataset_param="probe_dataset",
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report_work,
            needs=("models", "refs", "heldout", "tracking"),
            reduce=_one,
            params=("window_s",),
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
