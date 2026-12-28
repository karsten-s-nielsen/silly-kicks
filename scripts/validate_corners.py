"""Construct-validity battery for the TF-46 Arm 1 corner-offence metrics (reported, not gated).

Over the owner corpus: per-corner routine features (fitted CornerRoutineModel) + per-routine chance
quality, then the three-gate reading (responsiveness / discrimination-vs-permutation-null net of team /
transfer) plus the SB360 initial-snapshot divergence (section 12.7). Descriptive, no accuracy gate (the encoder/NMF
are unsupervised; name-by-mechanism).

Legs (each pre-registered, aggregate-only; reversibility policy -- no reversible ids committed):
- Responsiveness: per-metric corpus mean of the per-routine chance quality (moves off baseline).
- Discrimination: the team inside its provider against orders of its matches (``_reliability.icc_test``).
- Net of team: the team inside one season of the defending team that it faced, and the team with the mean of each
  routine out (does the team signal survive netting out the defence faced and the routine mix).
- Transfer: season-to-season sign agreement + residual correlation (does a team's corner chance quality
  in one season predict the next, net of that season's league baseline).
- Section 12.5 cross-provider stability: per-provider means of each metric.
- Section 12.7 SB360 init divergence: the -2s-vs-kick-frame positional delta + initial-zone reassignment
  on IDSSE (a provider carrying continuous tracking at BOTH the -2s and kick-frame snapshots).

A power check takes an InjectionSpec recipe, never an observed-outcome vector, so the observed outcome is
unrepresentable. Clean-tree guard first (ADR-037); input contract declares the seams (ADR-056). Real
corpus run is opt-in / e2e (DGX or media-PC); tests/scripts cover the pure kernels. Memo lands at
docs/research/corner_routines/ (README.md + metrics.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._reliability import icc_test
from silly_kicks.corners import compute_corner_chance_quality
from silly_kicks.spadl import goal_mask, in_match_mask
from silly_kicks.xg import XG_FEATURES, out_of_fold_xg, xg_features

_MIN_PER_TEAM = 5
_RNG_SEED = 20261016
_N_ORDERS = 1000


def team_season_transfer(
    df: pd.DataFrame, value_col: str, team_col: str, season_col: str, *, min_per: int = _MIN_PER_TEAM
) -> dict:
    """Season-to-season transfer: a team's season residual (team-season mean minus the leave-the-team-out
    SEASON-league baseline) in its two most-sampled seasons, correlated across teams (>50% / positive =>
    the corner chance-quality signal travels with the team across seasons, net of the league baseline)."""
    rows = []
    s = df.dropna(subset=[value_col, season_col])
    for season, sg in s.groupby(season_col, observed=True):
        ssum, scnt = float(sg[value_col].sum()), len(sg)
        for team, tg in sg.groupby(team_col, observed=True):
            if len(tg) < min_per or (scnt - len(tg)) <= 0:
                continue
            loo = (ssum - float(tg[value_col].sum())) / (scnt - len(tg))
            rows.append({"team": team, "season": season, "n": len(tg), "resid": float(tg[value_col].mean()) - loo})
    kt = pd.DataFrame(rows)
    if kt.empty:
        return {"n_transfer_teams": 0, "sign_agreement": float("nan"), "resid_corr": float("nan")}
    multi = kt.groupby("team").filter(lambda g: g["season"].nunique() >= 2)
    pairs = []
    for _team, g in multi.groupby("team"):
        g2 = g.sort_values("n", ascending=False).head(2)
        if len(g2) == 2:
            pairs.append((float(g2["resid"].iloc[0]), float(g2["resid"].iloc[1])))
    if len(pairs) < 3:
        return {"n_transfer_teams": len(pairs), "sign_agreement": float("nan"), "resid_corr": float("nan")}
    ra = np.array([p[0] for p in pairs])
    rb = np.array([p[1] for p in pairs])
    from scipy.stats import spearmanr

    res = spearmanr(ra, rb)
    return {
        "n_transfer_teams": len(pairs),
        "sign_agreement": float(np.mean(np.sign(ra) == np.sign(rb))),
        "resid_corr": float(res.statistic),  # type: ignore[reportAttributeAccessIssue]
    }


def sb360_init_divergence(init_xy: np.ndarray, kick_xy: np.ndarray, model) -> dict:
    """Section 12.7: bound the SB360 train/serve mismatch. ``init_xy`` is the tracking -2s snapshot and
    ``kick_xy`` the kick-frame snapshot for the SAME players; report the positional-delta distribution
    and the initial-zone reassignment rate (argmax initial zone differs between the two snapshots)."""
    from silly_kicks.corners._zones import _gaussian_responsibilities

    init_xy = np.asarray(init_xy, dtype=float).reshape(-1, 2)
    kick_xy = np.asarray(kick_xy, dtype=float).reshape(-1, 2)
    delta = np.hypot(kick_xy[:, 0] - init_xy[:, 0], kick_xy[:, 1] - init_xy[:, 1])
    r_init = _gaussian_responsibilities(init_xy, model.init_means, model.init_covs, model.init_weights)
    r_kick = _gaussian_responsibilities(kick_xy, model.init_means, model.init_covs, model.init_weights)
    reassigned = (r_init.argmax(axis=1) != r_kick.argmax(axis=1)).mean() if len(init_xy) else float("nan")
    return {
        "n_players": len(init_xy),
        "delta_mean_m": float(delta.mean()) if len(delta) else float("nan"),
        "delta_p95_m": float(np.percentile(delta, 95)) if len(delta) else float("nan"),
        "zone_reassignment_rate": float(reassigned),
    }


def dominant_routine(coeffs: np.ndarray) -> np.ndarray:
    """Per-corner argmax NMF routine (the routine-fixed-effect bucket). An all-NaN (short/unclear) row
    keeps its own -1 bucket (ADR-042); ``np.nanargmax`` raises on an all-NaN slice, so it runs only on the
    rows that carry a signal."""
    coeffs = np.asarray(coeffs, dtype=float)
    dom = np.full(coeffs.shape[0], -1, dtype=np.int64)
    has_signal = ~np.isnan(coeffs).all(axis=1)
    if has_signal.any():
        dom[has_signal] = np.nanargmax(coeffs[has_signal], axis=1)
    return dom


def derive_season(date: object) -> str | None:
    """European season label ("YYYY/YYYY") from a match date, split at July (month >= 7 -> that year/+1)."""
    if date is None or (isinstance(date, float) and np.isnan(date)):
        return None
    ds = str(date)
    if len(ds) < 7 or not ds[:4].isdigit() or not ds[5:7].isdigit():
        return None
    y, m = int(ds[:4]), int(ds[5:7])
    return f"{y}/{y + 1}" if m >= 7 else f"{y - 1}/{y}"


#: Chance-quality currencies, most-robust first: the MODEL-FREE counts, which all providers share. ``sum_xg`` comes
#: from another model for each provider, so :func:`reduce_xg` reads it PER PROVIDER, never pooled.
_CHANCE_METRICS = ("n_goals", "n_shots")
#: The largest error of the level of the own xG, as a share of the goals (:func:`xg_level`).
_LEVEL_SHARE = 0.25
#: What a shot row holds of its action; the features of the xG model stand beside them.
_SHOT_COLUMNS = ["game_id", "period_id", "time_seconds", "type_id", "result_id"]


def xg_coverage(shots: pd.DataFrame) -> dict:
    """The number of the shots of each provider with each mark that the xG reads (a mark that a converter does not give
    is 0 here), of those whose players are known, and of those whose xG reads the place of an estimated player."""
    known = shots[list(XG_FEATURES["players"])].notna().all(axis=1)
    estimate = known & shots["is_penalty"].eq(False) & shots["xg_reads_estimate"].fillna(False).astype(bool)
    return {
        str(provider): {
            "n_shots": len(g),
            "n_goals": int(goal_mask(g).sum()),
            "n_headers": int(g["is_header"].sum()),
            "n_free_kicks": int(g["is_free_kick"].sum()),
            "n_penalties": int(g["is_penalty"].sum()),
            "n_with_the_players": int(known[g.index].sum()),
            "n_with_an_estimate": int(estimate[g.index].sum()),
        }
        for provider, g in shots.groupby("provider", observed=True)
    }


def xg_level(corners: pd.DataFrame, shots: pd.DataFrame, *, n_boot: int = 1000, seed: int = _RNG_SEED) -> dict:
    """The xG minus the goals of the shots after the corners, with a 95% interval from draws of whole matches: for all
    shots, for the headers and for the others.

    ``may_be_read``: the sums of the corners mean something if both the headers and the others have an interval that
    holds 0 and that goes no farther from it than :data:`_LEVEL_SHARE` of their goals. The line of all shots is right by
    the construction of the model, and a wide interval holds 0 for each model, so neither says that the level is right.
    """
    shots = shots[shots["xg"].notna()]
    out, header = {}, shots["is_header"].eq(1)
    for name, part in {"all": shots, "headers": shots[header], "foot": shots[~header]}.items():
        q = compute_corner_chance_quality(corners, part, xg_column="xg").dropna(subset=["sum_xg"])
        diff = (q["sum_xg"] - q["n_goals"].astype(float)).groupby(q["game_id"]).sum().to_numpy()
        draws = np.random.default_rng(seed).choice(diff, (n_boot, len(diff))).sum(axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        counts = {"n_shots": int(q["n_shots"].sum()), "n_goals": int(q["n_goals"].sum())}
        out[name] = {**counts, "xg_minus_goals": float(diff.sum()), "low": float(low), "high": float(high)}
    two = [out["headers"], out["foot"]]
    holds = [p["low"] <= 0 <= p["high"] and max(-p["low"], p["high"]) <= _LEVEL_SHARE * p["n_goals"] for p in two]
    return out | {"may_be_read": all(holds)}


def own_xg(samples: pd.DataFrame, shots: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fill ``sum_xg`` for each provider that gives no xG, from a model of its own shots, and return the level of that
    model (:func:`xg_level`) for both variants.

    No shot gets its value from a model that saw its match. The sums are of the variant ``place``, which has a value
    for each shot; ``players`` has none for a shot whose players are not known. A provider with too few shots for the
    fit gets no xG, and ``no_fit`` holds the reason.
    """
    samples, level = samples.copy(), {}
    for provider, corners in samples.groupby("provider", observed=True):
        if corners["sum_xg"].notna().any():
            continue
        own, level[str(provider)] = shots[shots["provider"].eq(provider)], {}
        for variant in XG_FEATURES:
            try:
                xg = out_of_fold_xg(own, goal_mask(own), own["game_id"], variant=variant)
            except ValueError as error:
                level[str(provider)][variant] = {"no_fit": str(error)}
                continue
            own = own.assign(xg=xg)
            level[str(provider)][variant] = xg_level(corners, own)
            if variant == "place":
                sums = compute_corner_chance_quality(corners, own, xg_column="xg")["sum_xg"]
                samples.loc[corners.index, "sum_xg"] = sums.to_numpy()
    return samples, level


def reduce_xg(samples: pd.DataFrame) -> dict:
    """The verdicts on ``sum_xg``, one block for each provider that has it."""
    return {
        str(provider): reduce_samples(g.drop(columns="provider"), ("sum_xg",))
        for provider, g in samples.groupby("provider", observed=True)
        if g["sum_xg"].notna().any()
    }


def reduce_samples(samples: pd.DataFrame, chance_metrics: tuple[str, ...] = _CHANCE_METRICS) -> dict:
    """Pooled verdicts over all corpus corner-feature/chance-quality rows (the REDUCE).

    net_of_team / transfer legs are computed only when their confound columns are present
    (``defending_team_id`` / ``dom_routine`` / ``season``), so a minimal sample frame still reduces.
    """
    from silly_kicks.id_compat import canonical_id_series

    samples = samples.copy()
    # Team ids are PER-PROVIDER namespaces, and a caller's rows can mix dtypes (the loader gives str, an
    # older file can hold int). A bare pooled team_id both mis-merges different-provider teams that share a
    # spelling and crashes np.unique's sort (int vs str). Group discrimination on a provider-qualified
    # CANONICAL key (ADR-019): canonical_id normalizes the dtype, the provider prefix keeps the namespace.
    have_team = "team_id" in samples.columns
    prov_prefix = samples["provider"].astype("string") + ":" if "provider" in samples.columns else ""
    samples["_provider"] = prov_prefix
    if have_team:
        samples["_team_key"] = prov_prefix + canonical_id_series(samples["team_id"]).astype("string")
    if "defending_team_id" in samples.columns:
        samples["_def_key"] = prov_prefix + canonical_id_series(samples["defending_team_id"]).astype("string")
        if "season" in samples.columns:  # a defence that changes between two seasons is no attacking team
            samples["_def_season"] = samples["_def_key"] + " " + samples["season"].astype("string")
    out: dict = {"n_corners": len(samples), "n_teams": int(samples["_team_key"].nunique()) if have_team else 0}
    metrics = [m for m in chance_metrics if m in samples.columns]

    def _mean(frame: pd.DataFrame, col: str) -> float:
        vals = frame[col].to_numpy(dtype=float)
        # all-NaN is legitimate (a provider whose corners have no window) -> honest NaN, no warning
        return float(np.nanmean(vals)) if len(vals) and not bool(np.isnan(vals).all()) else float("nan")

    # A corner with no t_kick has no counts (ADR-145), so the report gives the number of corners behind each mean.
    def _counted(frame: pd.DataFrame) -> dict[str, int]:
        return {m: int(frame[m].notna().sum()) for m in metrics}

    out["n_behind_the_means"] = _counted(samples)
    # Responsiveness: per-metric corpus mean (the per-routine quality moves off baseline in the memo).
    out["responsiveness"] = {f"{m}_mean": _mean(samples, m) for m in metrics}
    # Discrimination: the team against orders of its matches. The corners of a team in one match stay together.
    if have_team:
        samples["_unit"] = samples["_team_key"] + " " + canonical_id_series(samples["game_id"]).astype("string")

        def _separates(frame: pd.DataFrame, col: str, stratum: str) -> dict:
            held = frame.dropna(subset=[col, "_team_key", stratum])
            columns = (held[col].astype(float), held["_team_key"], held["_unit"])
            return icc_test(*columns, strata=held[stratum], n_orders=_N_ORDERS, seed=_RNG_SEED)

        out["discrimination_one_way"] = {m: _separates(samples, m, "_provider") for m in metrics}
    # Net of team: the team inside one season of the defending team, and the team with the mean of each routine out.
    if have_team and "_def_key" in samples.columns:
        out["net_of_team"] = {}
        for m in metrics:
            legs = {"team_one_way": out["discrimination_one_way"][m]}
            if "_def_season" in samples.columns:
                legs["net_of_opponent_season"] = _separates(samples, m, "_def_season")
            if "dom_routine" in samples.columns:
                rfe = samples.dropna(subset=[m]).copy()
                rfe["_resid"] = rfe[m].astype(float) - rfe.groupby("dom_routine", observed=True)[m].transform("mean")
                legs["routine_fixed_effect"] = _separates(rfe, "_resid", "_provider")
            out["net_of_team"][m] = legs
    # Transfer: season-to-season sign agreement + residual correlation (net of the season-league baseline).
    if have_team and "season" in samples.columns:
        out["transfer"] = {m: team_season_transfer(samples, m, "_team_key", "season") for m in metrics}
    # Section 12.5 cross-provider stability: per-provider means of each metric (SkillCorner broadcast vs
    # optical full-obs vs SB360 freeze). Reported, not gated.
    if "provider" in samples.columns:
        out["cross_provider"] = {
            str(p): {
                "n": len(g),
                "n_behind_the_means": _counted(g),
                **{f"{m}_mean": _mean(g, m) for m in metrics},
            }
            for p, g in samples.groupby("provider", observed=True)
        }
    return out


def _work(item) -> pd.DataFrame:
    """Per-match per-corner routine-feature + chance-quality rows (requires fitted models in --models)."""
    # Corpus orchestration is exercised at Task 14 (DGX); kept thin so the pure kernels above stay the
    # CI-tested surface. The fitted models are loaded in main() and threaded via a closure there.
    raise NotImplementedError("validate_corners._work is wired by main(); run the e2e corpus pass on the DGX.")


def _shot_rows(item) -> pd.DataFrame:
    """The shots of one match, without the shoot-out, with the features of the xG model."""
    actions = item.actions[in_match_mask(item.actions)]
    features = xg_features(actions, item.frames)
    return pd.concat([actions.loc[features.index, _SHOT_COLUMNS], features], axis=1).assign(provider=item.provider)


def _divergence_rows(item, zone_model) -> pd.DataFrame:
    """Section 12.7: per-(corner, attacking player) -2s + kick-frame positions for one IDSSE match, in the
    canonical corner frame.

    Mirrors ``train_corner_routines._snapshot_rows`` (the library's one snapshot path) but the SECOND snapshot is
    the kick frame, not the target, so the pooled reduce can bound the -2s-vs-kick-frame mismatch of the StatsBomb
    places. The kick is the start of the window plus its lead: a DFL event comes before its kick (ADR-146).
    """
    from silly_kicks.corners import CornerWindowParams, FrameSnapshots, add_corner_windows, identify_corners
    from silly_kicks.tracking._ball_contact import detect_ball_contacts

    cols = ["init_x", "init_y", "kick_x", "kick_y"]
    if zone_model is None or item.frames is None or item.frames.empty:
        return pd.DataFrame(columns=cols)
    corners = identify_corners(item.actions, provider=item.provider)
    corners = corners[corners["corner_kind"] == "direct"]
    if corners.empty:
        return pd.DataFrame(columns=cols)
    windowed = add_corner_windows(corners, item.frames, detect_ball_contacts(item.frames))
    rows: list[dict] = []
    snapshots = FrameSnapshots(item.frames)  # one index per match (ADR-068)
    for _, c in windowed.iterrows():
        period, team, side = int(c["period_id"]), c["attacking_team_id"], str(c["corner_side"])
        start = float(c["t_init"])
        merged = snapshots.canonical_pair(period, team, side, start, start + CornerWindowParams().init_lead_s)
        if merged is None:
            continue
        for _, p in merged.iterrows():
            rows.append(
                {
                    "init_x": float(p["x_i"]),
                    "init_y": float(p["y_i"]),
                    "kick_x": float(p["x_t"]),  # ``_t`` is the pair's second time: here the kick frame
                    "kick_y": float(p["y_t"]),
                }
            )
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=None, help="dir holding the fitted run_zone/ + routine/ bundles")
    ap.add_argument("--token", default=None)
    ap.add_argument("--cache-dir", default=None)
    # "sportec" is the same data as "idsse" (served under that pining key) and 404s the listing.
    ap.add_argument("--providers", nargs="*", default=["skillcorner", "idsse", "statsbomb"])
    ap.add_argument("--match-ids-json", default=None, help='per-provider pins: JSON {"<provider>": ["<id>", ...]}')
    ap.add_argument("--max-matches", type=int, default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    from scripts._driver import for_each, read_shards
    from scripts._input_contract import declare_inputs
    from scripts._loader_pining import _base_url, _list_matches, _resolve_token, pining_source, read_match_list
    from scripts._provenance import git_provenance, require_clean_tree
    from silly_kicks.corners import (
        CornerRoutineModel,
        RunZoneModel,
        add_corner_windows,
        compute_corner_routine_features,
        compute_corner_run_encoding,
        identify_corners,
    )
    from silly_kicks.id_compat import ids_differ
    from silly_kicks.tracking._ball_contact import detect_ball_contacts

    prov = require_clean_tree(git_provenance(), allow_dirty=args.allow_dirty)
    match_ids, match_list_sha256 = read_match_list(args.match_ids_json)
    models_dir = Path(args.models) if args.models else None
    zone_model = RunZoneModel.load(models_dir / "run_zone") if models_dir else None
    routine_model = CornerRoutineModel.load(models_dir / "routine") if models_dir else None
    dest = Path(args.out)

    # Manifest-derived season (date -> European season, for the transfer leg). Listed ONCE here; no LoadedMatch change.
    tok = _resolve_token(args.token)
    base = _base_url()
    season_map: dict[str, str | None] = {}
    n_manifest_listing_failed = 0  # TF46-IMPL-06: a swallowed listing failure is COUNTED, not silent
    for provider in args.providers:
        try:
            manifest = list(_list_matches(provider, tok, base))
        except Exception:
            n_manifest_listing_failed += 1
            continue
        for m in manifest:
            season_map[str(m["id"])] = derive_season(m.get("date"))

    def _match_rows(item) -> pd.DataFrame:
        if zone_model is None or routine_model is None or item.frames is None or item.frames.empty:
            return pd.DataFrame()
        corners = identify_corners(item.actions, provider=item.provider)
        windowed = add_corner_windows(corners, item.frames, detect_ball_contacts(item.frames))
        encoding = compute_corner_run_encoding(windowed, item.frames, model=zone_model)
        feats = compute_corner_routine_features(encoding, model=routine_model)
        # Dominant routine (argmax of the NMF coefficients) -> the routine-fixed-effect bucket; a NaN
        # (short/unclear) corner keeps its own -1 bucket (ADR-042: never dropped).
        feat_cols = [c for c in feats.columns if c.startswith("routine_feat_")]
        feats["dom_routine"] = dominant_routine(feats[feat_cols].to_numpy(dtype=float))
        # n_shots/n_goals are model-free (always computed); sum_xg here only where the provider gives an xG.
        xg_col = "xg" if "xg" in item.actions.columns else None
        quality = compute_corner_chance_quality(windowed, item.actions, xg_column=xg_col)
        keep = ["game_id", "corner_id", "attacking_team_id", "period_id", "t_kick", "t_outcome"]
        rows = feats.merge(windowed[keep], on=["game_id", "corner_id"])
        rows = rows.rename(columns={"attacking_team_id": "team_id"})
        rows["provider"] = item.provider  # for the section 12.5 cross-provider stability leg
        # Defending team = the match's OTHER team (two team ids in the frames); net-of-opponent leg.
        match_teams = list(pd.unique(item.frames["team_id"].dropna()))
        if len(match_teams) == 2:
            a, b = match_teams
            # Defending team = the match's OTHER team. ids_differ is NA-safe + dtype-safe (ADR-019) and
            # Series-valued: attacking == a -> defending b, else a.
            is_a = ~ids_differ(rows["team_id"], pd.Series([a] * len(rows), index=rows.index)).to_numpy()
            rows["defending_team_id"] = np.where(is_a, b, a)
        else:
            rows["defending_team_id"] = pd.NA
        rows = rows.merge(quality, on=["game_id", "corner_id"], how="left")
        return pd.concat([rows, _shot_rows(item)], ignore_index=True)  # one table: the corners, then the shots

    refs, load = pining_source(
        providers=args.providers,
        match_ids=match_ids,
        max_per_provider=args.max_matches,
        cache_dir=args.cache_dir,
        token=args.token,
        with_velocity=False,  # corners read x/y only; skip the ~32s/match velocity derivation
    )
    res = for_each(
        refs,
        key=lambda r: r.key,
        load=load,
        work=_match_rows,
        shard_root=dest / "shards",
        token_inputs={"metric": "corner_validity", "schema": "corner-validity-9", "frames_form": load.frames_form},
        label="match",
    )
    parts = [f for f in read_shards(res) if not f.empty]
    verdicts: dict = {"n_corners": 0}
    if parts:
        rows = pd.concat(parts, ignore_index=True)
        is_shot = rows["type_id"].notna()
        samples, level = own_xg(rows[~is_shot], rows[is_shot])
        samples["season"] = samples["game_id"].map(lambda g: season_map.get(str(g)))
        verdicts = {
            **reduce_samples(samples),
            "sum_xg_of_each_provider": reduce_xg(samples),
            "level_of_the_own_xg": level,
            "xg_coverage": xg_coverage(rows[is_shot]),
        }
    verdicts["n_manifest_listing_failed"] = n_manifest_listing_failed  # TF46-IMPL-06: provider listings that errored

    # Section 12.7 SB360 init divergence -- a SEPARATE pass over the IDSSE refs only (continuous tracking
    # carries both the -2s and kick-frame snapshots). Pool the per-player deltas, score against the fitted
    # init zones. Skipped when IDSSE is not in --providers or no models are given.
    if zone_model is not None and "idsse" in args.providers:
        d_refs, d_load = pining_source(
            providers=["idsse"],
            match_ids=match_ids,
            max_per_provider=args.max_matches,
            cache_dir=args.cache_dir,
            token=args.token,
            with_velocity=False,
        )
        d_res = for_each(
            d_refs,
            key=lambda r: r.key,
            load=d_load,
            work=lambda m: _divergence_rows(m, zone_model),
            shard_root=dest / "divergence_shards",
            token_inputs={
                "metric": "corner_init_divergence",
                "schema": "corner-divergence-3",
                "frames_form": d_load.frames_form,
            },
            label="match",
        )
        d_cols = ["init_x", "init_y", "kick_x", "kick_y"]
        d_parts = [f for f in read_shards(d_res) if not f.empty]
        div = pd.concat(d_parts, ignore_index=True) if d_parts else pd.DataFrame(columns=d_cols)
        if not div.empty:
            verdicts["sb360_init_divergence"] = sb360_init_divergence(
                div[["init_x", "init_y"]].to_numpy(dtype=float),
                div[["kick_x", "kick_y"]].to_numpy(dtype=float),
                zone_model,
            )

    contract = declare_inputs(
        driver="validate_corners",
        min_per_team=_MIN_PER_TEAM,
        seams=["RunZoneModel", "CornerRoutineModel", "compute_corner_chance_quality", "out_of_fold_xg"],
    )
    report = {
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "match_list_sha256": match_list_sha256,
        "input_contract": contract,
        "verdicts": verdicts,
    }
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
