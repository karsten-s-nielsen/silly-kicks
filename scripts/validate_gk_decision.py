"""TF-62 GK build-up decision-quality construct-validity battery (owner-run, reported-not-gated).

Runs the native-tier legs of the spike over a corpus and writes an AGGREGATE report -- it does NOT
change any library default (ADR-009). Per the reversibility-not-provenance rule, aggregate statistics
(ICC / rho / effect sizes) over owner-tier SkillCorner Game-Intelligence data are allowed; the raw data
is never committed. The corpus map is ``for_each`` (ADR-052: per-match shards, resumable, conserving);
the pooled verdicts are CORPUS statistics computed in the REDUCE over ALL shards, NEVER per shard.
Clean-tree guard runs FIRST (ADR-037); the input contract declares which symbols the numbers depend on
(ADR-056).

Legs (native tier; each pre-registered, aggregate-only):
- Responsiveness: ``decision_pct`` vs the random-choice baseline 0.5, and ``decision_value`` vs 0.
- Discrimination: one-way keeper ICC(1) vs a keeper-label permutation null.
- Net of team: leave-one-keeper-out (club-adjusted) + team-fixed-effect residual keeper ICC.
- Transfer: crossing-keeper residual sign-agreement + correlation.

An ADR-128 pipeline (refit 4.144.0, the HF move): the native leg reads the SkillCorner GI files of the staged
``raw_provider`` (events + roster; a match without both is COUNTED in ``n_gi_unavailable``), the reconstruction legs
(``--reconstruction``) the staged ``tracking_corpus`` (the same SkillCorner matches) and ``sb360_corpus``. The kernels
and all three legs are tested on toys (``tests/scripts/test_gk_decision_battery_kernels.py``).

Usage:
    python -m scripts.validate_gk_decision --run-all --out docs/research/gk_decision_construct_validity \
        [--reconstruction]
"""

from __future__ import annotations

import dataclasses
import functools
import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts._parquet_bytes import read_parquet_file
from scripts._reliability import icc1  # repo root joined sys.path just above
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

_SEED = 20260912
#: The kernel's default generator (a caller's own draws); `reduce_samples` seeds its own (`_SEED`).
_RNG = np.random.default_rng(_SEED)
_MIN_PER_KEEPER = 5
_DECISION_METRICS = ("decision_value", "sel_efficiency", "decision_pct")


# --------------------------------------------------------------------------- pure stat kernels
def icc_vs_permutation(df: pd.DataFrame, col: str, *, n_perm: int = 1000, rng=None) -> dict:
    """Observed keeper ICC(1) + a keeper-label permutation null (p95, p-value); ``rng`` draws the permutations
    (default: the module generator)."""
    rng = _RNG if rng is None else rng
    s = df.dropna(subset=[col]).groupby("keeper").filter(lambda g: len(g) >= _MIN_PER_KEEPER)
    if s["keeper"].nunique() < 2:
        return {
            "icc": float("nan"),
            "null_p95": float("nan"),
            "p": float("nan"),
            "n_keepers": int(s["keeper"].nunique()),
            "n": len(s),
        }
    g_arr = s["keeper"].to_numpy()
    v_arr = s[col].to_numpy(dtype="float64")
    obs = icc1(v_arr, g_arr)
    perm = np.array([icc1(v_arr, rng.permutation(g_arr)) for _ in range(n_perm)])
    perm = perm[~np.isnan(perm)]
    return {
        "icc": obs,
        "null_p95": float(np.nanpercentile(perm, 95)) if perm.size else float("nan"),
        "p": float(np.mean(perm >= obs)) if perm.size else float("nan"),
        "n_keepers": int(s["keeper"].nunique()),
        "n": len(s),
    }


def club_adjusted_residuals(df: pd.DataFrame, col: str) -> pd.Series:
    """Net-of-team residual: value minus the LEAVE-ONE-KEEPER-OUT team mean (Eyestone's method).

    Defined only within multi-keeper teams (a single-keeper team has no leave-one-out baseline -> NaN).
    """
    s = df.dropna(subset=[col]).copy()
    team_sum = s.groupby("team")[col].transform("sum")
    team_cnt = s.groupby("team")[col].transform("count")
    ks = s.groupby(["team", "keeper"])[col].transform("sum")
    kc = s.groupby(["team", "keeper"])[col].transform("count")
    denom = team_cnt - kc
    loo = (team_sum - ks) / denom.where(denom > 0)
    return s[col] - loo


def transfer_signs(df: pd.DataFrame, col: str, *, min_per_team: int = _MIN_PER_KEEPER) -> dict:
    """Crossing-keeper transfer test: club-adjusted residual sign-agreement + correlation across a
    keeper's two most-played clubs (>50% / positive => the signal travels with the keeper)."""
    rows = []
    for team, tg in df.dropna(subset=[col]).groupby("team"):
        tsum, tcnt = tg[col].sum(), len(tg)
        for keeper, kg in tg.groupby("keeper"):
            if len(kg) < min_per_team or (tcnt - len(kg)) <= 0:
                continue
            loo = (tsum - kg[col].sum()) / (tcnt - len(kg))
            rows.append({"keeper": keeper, "team": team, "n": len(kg), "resid": kg[col].mean() - loo})
    kt = pd.DataFrame(rows)
    if kt.empty:
        return {"n_transfer_keepers": 0, "sign_agreement": float("nan"), "resid_corr": float("nan")}
    multi = kt.groupby("keeper").filter(lambda g: g["team"].nunique() >= 2)
    pairs = []
    for _keeper, g in multi.groupby("keeper"):
        g2 = g.sort_values("n", ascending=False).head(2)
        if len(g2) == 2:
            pairs.append((float(g2["resid"].iloc[0]), float(g2["resid"].iloc[1])))
    if len(pairs) < 3:
        return {"n_transfer_keepers": len(pairs), "sign_agreement": float("nan"), "resid_corr": float("nan")}
    ra = np.array([p[0] for p in pairs])
    rb = np.array([p[1] for p in pairs])
    from scipy.stats import spearmanr

    res = spearmanr(ra, rb)
    return {
        "n_transfer_keepers": len(pairs),
        "sign_agreement": float(np.mean(np.sign(ra) == np.sign(rb))),
        "resid_corr": float(res.statistic),  # type: ignore[reportAttributeAccessIssue]
    }


def _one_sample_t(values: np.ndarray, mu: float) -> float:
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v)]
    sd = v.std(ddof=1)
    return float((v.mean() - mu) / (sd / sqrt(len(v)))) if sd > 0 and len(v) > 1 else float("nan")


def reduce_samples(samples: pd.DataFrame) -> dict:
    """Pool per-decision native samples into the aggregate verdicts (the REDUCE over all shards). The permutation
    nulls draw from a generator seeded HERE, so the verdicts do not depend on earlier draws in the process (the
    legacy main's single call drew first from the fresh module generator: the same stream)."""
    rng = np.random.default_rng(_SEED)
    df = samples.rename(columns={"team_id": "team"})
    out: dict = {
        "n_decisions": len(df),
        "n_keepers": int(df["keeper"].nunique()),
        "n_teams": int(df["team"].nunique()),
        "n_crossing_keepers": int((df.groupby("keeper")["team"].nunique() >= 2).sum()),
        "responsiveness": {
            "decision_pct_mean": float(df["decision_pct"].mean()),
            "decision_pct_t_vs_0.5": _one_sample_t(df["decision_pct"].to_numpy(), 0.5),
            "decision_value_mean": float(df["decision_value"].mean()),
            "decision_value_t_vs_0": _one_sample_t(df["decision_value"].to_numpy(), 0.0),
        },
        "discrimination_one_way": {c: icc_vs_permutation(df, c, rng=rng) for c in _DECISION_METRICS},
        "net_of_team": {},
        "transfer": {c: transfer_signs(df, c) for c in _DECISION_METRICS},
    }
    for c in _DECISION_METRICS:
        club = df.assign(resid=club_adjusted_residuals(df, c))
        team_fe = df.assign(resid=df[c] - df.groupby("team")[c].transform("mean"))
        out["net_of_team"][c] = {
            "club_adjusted": icc_vs_permutation(club.dropna(subset=["resid"]), "resid", rng=rng),
            "team_fixed_effect": icc_vs_permutation(team_fe.dropna(subset=["resid"]), "resid", rng=rng),
            "team_one_way": icc_vs_permutation(df.rename(columns={"keeper": "_k", "team": "keeper"}), c, rng=rng),
        }
    return out


# --------------------------------------------------------------------------- reconstruction kernels
def fidelity_spearman(recon: pd.DataFrame, native: pd.DataFrame, *, value_col: str, keys: list[str]) -> dict:
    """Rosetta-Stone rank fidelity: reconstructed-from-tracking vs native-GI on the SHARED ``keys``.

    Inner-joins on ``keys`` (a key present on only one side is dropped -- counted in ``n_recon``/
    ``n_native`` vs ``n``), then Spearman rho of ``value_col``. Perfect-agreeing ranking -> rho 1;
    reversed -> -1. This is a RANKING check (what chosen-vs-available needs); it complements, never
    replaces, the option_value magnitude gate (a monotone-biased count preserves rho).
    """
    from scipy.stats import spearmanr

    a = recon[[*keys, value_col]].dropna()
    b = native[[*keys, value_col]].dropna()
    merged = a.merge(b, on=keys, suffixes=("_recon", "_native"))
    n = len(merged)
    if n < 3:
        return {"rho": float("nan"), "p": float("nan"), "n": n, "n_recon": len(a), "n_native": len(b)}
    res = spearmanr(merged[f"{value_col}_recon"], merged[f"{value_col}_native"])
    return {
        "rho": float(res.statistic),  # type: ignore[reportAttributeAccessIssue]
        "p": float(res.pvalue),  # type: ignore[reportAttributeAccessIssue]
        "n": n,
        "n_recon": len(a),
        "n_native": len(b),
    }


def reachability_sweep(
    option_rows: pd.DataFrame, *, thresholds=(0.0, 0.5, 0.7, 0.85, 0.9, 0.95), min_options: int = 3
) -> dict:
    """The spec-3C reachability leg, generalized to a THRESHOLD GRID over the reconstructed SB360 option
    rows (built at reachability 0 -- i.e. ALL options). At each threshold, keep the chosen option plus the
    alternatives with ``completion >= threshold`` and recompute ``decision_pct`` / ``sel_efficiency``.

    'All visible teammates' over-counts unrealistic upfield options (``opponents_bypassed``-heavy, so
    EV-heavy via the progression term) that the keeper correctly declines, inverting ``decision_pct`` below
    0.5; a threshold matched to the provider's xPass distribution prunes them and restores responsiveness.
    Returns the responsiveness curve + the RECOMMENDED per-provider threshold (the lowest at which
    ``decision_pct`` crosses 0.5), alongside the shipped default (``reachability_min_xpass``, 0.85 -- the
    responsive value, since 0.5 inverts on SB360). A provider whose recommended threshold differs from the
    shipped default is a future ADR-009 apply; this driver only REPORTS.
    """
    from silly_kicks.gk_decision import GkDecisionParams, option_value

    params = GkDecisionParams()
    curve = []
    for thr in thresholds:
        beats, sels = [], []
        for _, g in option_rows.groupby(["game_id", "decision_id"], sort=False):
            is_chosen = g["is_chosen"].astype(bool).to_numpy()
            comp = pd.to_numeric(g["completion"], errors="coerce").to_numpy(dtype="float64")
            keep = g[is_chosen | (comp >= thr)]
            if int(keep["is_chosen"].astype(bool).sum()) != 1 or len(keep) < min_options:
                continue
            ev = option_value(keep, params=params).to_numpy(dtype="float64")
            ck = keep["is_chosen"].astype(bool).to_numpy()
            chosen = float(ev[ck][0])
            alt = ev[~ck]
            if not np.isfinite(chosen) or len(alt) == 0:
                continue
            beats.append((np.sum(alt < chosen) + 0.5 * np.sum(alt == chosen)) / len(alt))
            best = float(ev.max())
            sels.append(chosen / best if best > 0 else np.nan)
        curve.append(
            {
                "threshold": float(thr),
                "decision_pct_mean": float(np.mean(beats)) if beats else float("nan"),
                "decision_pct_t_vs_0.5": _one_sample_t(np.asarray(beats), 0.5) if len(beats) > 1 else float("nan"),
                "sel_efficiency_mean": float(np.nanmean(sels)) if sels else float("nan"),
                "n_decisions": len(beats),
            }
        )
    responsive = [c for c in curve if np.isfinite(c["decision_pct_mean"]) and c["decision_pct_mean"] > 0.5]
    return {
        "curve": curve,
        "recommended_threshold": (min(c["threshold"] for c in responsive) if responsive else None),
        "shipped_default": params.reachability_min_xpass,
    }


# --------------------------------------------------------------------------- owner-run orchestration
def _gk_ids_from_meta(meta: dict) -> list:
    return [p["id"] for p in meta.get("players", []) if (p.get("player_role") or {}).get("acronym") == "GK"]


#: The GI build roles: a match is GI-available only with BOTH (`scripts._raw_build.raw_role_files`).
_GI_ROLES = ("events", "metadata")


def gi_refs(data_root, dataset, *, match_ids, max_matches):
    """The SkillCorner GI matches a pass will ATTEMPT (each ref's ``files`` = its events and roster), plus the ids
    with NO GI events or roster -- from the staged raw files' NAMES, nothing read (resume-before-load, ADR-052 D14).
    The candidates: every staged SkillCorner match (stem order), or ``match_ids`` in their order; capped by
    ``max_matches``. An unavailable match is COUNTED (``n_gi_unavailable``), never silently dropped."""
    from scripts._driver_sources import staged_raw_refs
    from scripts._raw_build import raw_role_files

    by_game = {r.game: r for r in staged_raw_refs(data_root, dataset, provider="skillcorner")}
    games = list(by_game) if match_ids is None else [str(m) for m in match_ids if str(m) in by_game]
    if max_matches is not None:
        games = games[:max_matches]
    refs, unavailable = [], []
    for g in games:
        ref = by_game[g]
        chosen = raw_role_files("skillcorner", [f.rsplit("/", 1)[1] for f in ref.files], _GI_ROLES)
        if len(chosen) == len(_GI_ROLES):
            refs.append(dataclasses.replace(ref, files=tuple(f"skillcorner/{g}/{chosen[r]}" for r in _GI_ROLES)))
        else:
            unavailable.append(g)
    return refs, unavailable


def load_gi_match(data_root, dataset, ref):
    """ONE GI match's events and roster -> ``(match_id, gi events, keeper ids)``, each file read whole under the read
    gate (`raw_build_paths`)."""
    from scripts._driver_sources import raw_build_paths

    paths = raw_build_paths(data_root, dataset, ref, roles=_GI_ROLES)
    ev = paths["events"]
    gi = read_parquet_file(ev) if ev.suffix == ".parquet" else pd.read_csv(ev, low_memory=False)
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    return ref.game, gi, _gk_ids_from_meta(meta)


def _measure_match(item) -> pd.DataFrame:
    """work(item): one match's native GK-decision samples (the for_each shard)."""
    from silly_kicks.gk_decision import SkillCornerGIOptionSet, compute_gk_decision_value
    from silly_kicks.providers.skillcorner import parse_passing_options

    mid, gi, gk_ids = item
    parsed = parse_passing_options(gi, game_id=mid)
    samples, _report = compute_gk_decision_value(SkillCornerGIOptionSet(parsed, keeper_ids=gk_ids))
    return samples


def _recon_samples(actions, frames, *, xpass, convention, reachability, visible_area=None, apply_bridge=False):
    """Reconstructed GK-decision samples for ONE match (owner-run; not CI-exercised).

    Derives the GK-distribution domain (``gk_distribution_mask``) and the keeper ids from the acting
    players of those actions, then scores via ``ReconstructedOptionSet``. ``apply_bridge`` stamps the
    real keeper id onto the anonymous SB360 actor row (ADR-078) BEFORE scoring.
    """
    from silly_kicks.gk_decision import GkDecisionParams, ReconstructedOptionSet, compute_gk_decision_value
    from silly_kicks.tracking import gk_distribution_mask

    if apply_bridge:
        from silly_kicks.keeper_identity import apply_actor_identities_to_frames

        frames = apply_actor_identities_to_frames(frames, actions)
    gk = actions[gk_distribution_mask(actions, frames, resolve_gk="robust").to_numpy()]
    keeper_ids = list(pd.unique(gk["player_id"].dropna()))  # the acting keepers (goalkick taker / acting GK)
    if not keeper_ids:
        return pd.DataFrame()
    os_ = ReconstructedOptionSet(
        gk,
        frames,
        xpass=xpass,
        params=GkDecisionParams(reachability_min_xpass=reachability),
        keeper_ids=keeper_ids,
        frame_convention=convention,
        visible_area=visible_area,
    )
    samples, _report = compute_gk_decision_value(os_)
    return samples


def _recon_option_rows(actions, frames, *, xpass, convention, visible_area=None, apply_bridge=False):
    """Raw reconstructed OPTION ROWS (reachability 0 -- ALL options) for ONE match, for the threshold
    sweep (which re-filters + recomputes decision_pct at each grid point). Same domain/keeper derivation
    + actor bridge as ``_recon_samples``.
    """
    from silly_kicks.gk_decision import GkDecisionParams, ReconstructedOptionSet
    from silly_kicks.tracking import gk_distribution_mask

    if apply_bridge:
        from silly_kicks.keeper_identity import apply_actor_identities_to_frames

        frames = apply_actor_identities_to_frames(frames, actions)
    gk = actions[gk_distribution_mask(actions, frames, resolve_gk="robust").to_numpy()]
    keeper_ids = list(pd.unique(gk["player_id"].dropna()))
    if not keeper_ids:
        return pd.DataFrame()
    os_ = ReconstructedOptionSet(
        gk,
        frames,
        xpass=xpass,
        params=GkDecisionParams(reachability_min_xpass=0.0),
        keeper_ids=keeper_ids,
        frame_convention=convention,
        visible_area=visible_area,
    )
    return os_.option_rows()


def _per_keeper_match(samples: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Per-(keeper, game_id) mean of ``value_col`` -- the join grain for the Rosetta-Stone fidelity."""
    if samples.empty:
        return pd.DataFrame(columns=["keeper", "game_id", value_col])
    return samples.groupby(["keeper", "game_id"], dropna=False)[value_col].mean().reset_index()


def reconstruction_verdicts(*, native_samples, recon, sb_rows, gi_ids) -> dict:
    """The reconstruction legs' verdicts. Fidelity: the reconstructed-from-tracking samples of each SkillCorner GI
    match joined per (keeper, game_id) against the NATIVE samples of this run (never re-run through
    ``_measure_match``), Spearman (the RANKING chosen-vs-available needs; native GI and reconstructed keep different
    per-decision ids, so the join is per keeper). SB360: naive (reachability 0) vs reachability-filtered
    reconstructed option sets -> the spec-3C sweep."""
    out: dict = {"fidelity": {}, "sb360_reachability_sweep": {}}
    if gi_ids and not native_samples.empty and not recon.empty:
        for c in ("decision_value", "sel_efficiency"):
            out["fidelity"][c] = fidelity_spearman(
                _per_keeper_match(recon, c),
                _per_keeper_match(native_samples, c),
                value_col=c,
                keys=["keeper", "game_id"],
            )
    if not sb_rows.empty:
        out["sb360_reachability_sweep"] = reachability_sweep(sb_rows)
    return out


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------

_REPO = Path(__file__).resolve().parent.parent


def _checkout_json(path: str | None):
    if not path:
        return None
    p = Path(path)
    return json.loads((p if p.is_absolute() else _REPO / p).read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def _xpass():
    from silly_kicks.expected_passing import PassCompletionModel

    return PassCompletionModel.bundled()


def _gi_work(key, ctx) -> dict:
    p = ctx.params
    refs, unavailable = gi_refs(
        ctx.data_root, p["dataset"], match_ids=_checkout_json(p["match_ids_json"]), max_matches=p["max_matches"]
    )
    return {"refs": [dataclasses.asdict(r) for r in refs], "unavailable": unavailable}


def _native_refs(ctx) -> list:
    from scripts._driver_sources import StagedRef

    return [StagedRef(**{**d, "files": tuple(d["files"])}) for d in ctx.upstream("gi")["refs"]]


def _recon_refs(ctx) -> list:
    """The reconstruction's fidelity units: the staged tracking of the GI matches (none without --reconstruction)."""
    p = ctx.params
    gi_ids = [d["game"] for d in ctx.upstream("gi")["refs"]]
    if not p["reconstruction"] or not gi_ids:
        return []
    from scripts._driver_sources import staged_source

    return staged_source(
        ctx.data_root, p["probe_dataset"], providers=["skillcorner"], match_ids={"skillcorner": gi_ids}
    )[0]


def _sb360_refs(ctx) -> list:
    """The SB360 sweep's units (none without --reconstruction): pinned by --sb-match-ids-json, capped by
    --max-matches per provider."""
    p = ctx.params
    if not p["reconstruction"]:
        return []
    from scripts._driver_sources import staged_source

    sb_ids = _checkout_json(p["sb_match_ids_json"])
    return staged_source(
        ctx.data_root,
        p["pool_dataset"],
        providers=["statsbomb"],
        match_ids={"statsbomb": sb_ids} if sb_ids else None,
        max_per_provider=p["max_matches"],
    )[0]


def _staged(param: str):
    def load(ref, ctx):
        from scripts._driver_sources import staged_load

        return staged_load(ctx.data_root, ctx.params[param], ref)

    return load


def _recon_work(m, ctx) -> pd.DataFrame:
    from silly_kicks.gk_decision import GkDecisionParams

    reach = GkDecisionParams().reachability_min_xpass  # fidelity measured at the SHIPPED default (0.85)
    return _recon_samples(m.actions, m.frames, xpass=_xpass(), convention="match_ltr", reachability=reach)


def _sb360_work(m, ctx) -> pd.DataFrame:
    return _recon_option_rows(
        m.actions, m.frames, xpass=_xpass(), convention="per_action_ltr", visible_area=m.visible_area,
        apply_bridge=True,
    )  # fmt: skip


def _concat(results, ctx) -> pd.DataFrame:
    """A pass's per-match tables in sorted-key order, empties dropped (the legacy `_combine_shards`)."""
    parts = [results[k] for k in sorted(results) if len(results[k])]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _report(key, ctx) -> FileSet:
    from scripts._input_contract import declare_inputs

    p = ctx.params
    samples, gi = ctx.upstream("native"), ctx.upstream("gi")
    verdicts: dict = reduce_samples(samples) if not samples.empty else {"n_decisions": 0}
    verdicts["n_gi_unavailable"] = len(gi["unavailable"])
    if p["reconstruction"]:
        verdicts["reconstruction"] = reconstruction_verdicts(
            native_samples=samples,
            recon=ctx.upstream("recon"),
            sb_rows=ctx.upstream("sb360"),
            gi_ids=[d["game"] for d in gi["refs"]],
        )
    contract = declare_inputs(
        driver="validate_gk_decision",
        metric_columns=list(_DECISION_METRICS),
        option_value="completion_progression",
        min_per_keeper=_MIN_PER_KEEPER,
        reconstruction_seams=[
            "PassCompletionModel",
            "compute_packing_metrics",
            "action_ltr_goal_map",
            "reachability_min_xpass",
        ],
    )
    report = {
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "input_contract": contract,
        "verdicts": verdicts,
    }
    print(json.dumps(verdicts, indent=2))
    return FileSet({"metrics.json": json.dumps(report, indent=2).encode("utf-8")})


_SELECTION = ("match_ids_json", "max_matches")

PIPELINE = Pipeline(
    name="validate_gk_decision",
    module="scripts.validate_gk_decision",
    params=(
        Param("dataset", str, "raw_provider", help="the staged raw provider files (the SkillCorner GI events)"),
        # the campaign passes a driver's second and third datasets as --probe-dataset and --pool-dataset
        Param("probe_dataset", str, "tracking_corpus", help="the staged tracking corpus (the fidelity leg)"),
        Param("pool_dataset", str, "sb360_corpus", help="the staged SB360 corpus (the reachability sweep)"),
        Param("match_ids_json", str, None, help='a checkout file ["<id>", ...] pinning WHICH GI matches'),
        Param("sb_match_ids_json", str, None, help='a checkout file ["<id>", ...] pinning the SB360 matches'),
        Param("max_matches", int, None),
        Param("reconstruction", flag=True, help="ALSO run the reconstruction legs (SkillCorner fidelity + SB360)"),
    ),
    stages=(
        Stage(
            name="gi",
            units=lambda ctx: ["only"],
            work=_gi_work,
            reduce=lambda r, ctx: r["only"],
            params=_SELECTION,
            uses_dataset=True,
            dataset_files=lambda ctx: (),  # the listing reads the staging lock (file names only)
        ),
        ItemStage(
            name="native",
            refs=_native_refs,
            key=lambda ref: ref.key,
            load=lambda ref, ctx: load_gi_match(ctx.data_root, ctx.params["dataset"], ref),
            work=lambda item, ctx: _measure_match(item),
            needs=("gi",),
            reduce=_concat,
            params=_SELECTION,
            declare=lambda p: {"metric": "gk_decision_native", "schema": "gk-decision-native-1"},
            uses_dataset=True,
            max_failures=None,  # the legacy for_each recorded a failed match and went on
        ),
        ItemStage(
            name="recon",
            refs=_recon_refs,
            key=lambda ref: ref.key,
            load=_staged("probe_dataset"),
            work=_recon_work,
            needs=("gi",),
            reduce=_concat,
            params=(*_SELECTION, "reconstruction"),
            declare=lambda p: {"leg": "sc_fidelity_recon", "schema": "gk-decision-recon-1"},
            uses_dataset=True,
            dataset_param="probe_dataset",
            max_failures=None,
        ),
        ItemStage(
            name="sb360",
            refs=_sb360_refs,
            key=lambda ref: ref.key,
            load=_staged("pool_dataset"),
            work=_sb360_work,
            reduce=_concat,
            params=(*_SELECTION, "sb_match_ids_json", "reconstruction"),
            declare=lambda p: {"leg": "sb360_reachability_sweep", "schema": "gk-decision-sb360-1"},
            uses_dataset=True,
            dataset_param="pool_dataset",
            max_failures=None,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("gi", "native", "recon", "sb360"),
            reduce=lambda r, ctx: r["only"],
            params=("reconstruction",),
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
