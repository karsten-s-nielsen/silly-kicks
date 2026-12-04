"""SK-xT-3 xT bandwidth/resolution calibration CLI -- held-out transition-NLL sweep.

Pure objective lives in silly_kicks.calibration._xt_bandwidth_objective; this script owns I/O
(corpus loaders), the Optuna run, the manifest, and the reported downstream xT-quality cross-check.
Recommends a KDEParams+GridSpec; does NOT change any library default (ADR-009).

An ADR-128 pipeline (refit 4.144.0, the HF move): ``corpus`` reads one staged EVENTS unit per match of the
``events_corpus`` dataset (events only: xT bandwidth consumes actions alone; its S1 admission was applied at
staging), resumable per unit; one failed unit stops the run before the study, since a calibration corpus that
silently omitted a match would move the recommendation. ``study`` runs the Optuna sweep (its store is a temporary
file of the unit) and the optional cross-check, and writes ``xt_bandwidth_report.json`` and ``.md``.

Usage:
    python -m scripts.calibrate_xt_bandwidth --run-all --out <dir> --providers skillcorner,idsse \
        --n-trials 100 --max-points-per-zone 5000 --cross-check
"""

from __future__ import annotations

import datetime as _dt
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from ruthless import InProcessBackend, render_json, render_summary_md
from ruthless.strategies.optuna_ import OptunaStrategy

import silly_kicks
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from silly_kicks.calibration._spaces import grid_from_str, xt_bandwidth_config
from silly_kicks.calibration._xt_bandwidth_objective import XtBandwidthObjective

_XT_COLS = ["game_id", "start_x", "start_y", "end_x", "end_y", "type_id", "result_id"]


def run_xt_bandwidth(*, actions, n_trials, seed, store_path, objective_id, max_points_per_zone=None):
    """Run the Optuna study on an already-loaded corpus (the testable seam -- no I/O).

    ``objective_id`` (D21) keys the ruthless 0.7.0 store; ``main`` derives it, tests pass a literal.
    """
    objective = XtBandwidthObjective(actions, seed=seed, max_points_per_zone=max_points_per_zone)
    config = xt_bandwidth_config(n_trials=n_trials, store_path=store_path, objective_id=objective_id)
    result = OptunaStrategy(config, seed=seed).run(objective, backend=InProcessBackend())
    return result, objective


def _finite_or_none(x):
    """Non-finite (nan/inf) -> None for strict-JSON consumers: xt_holdout_nll_se is nan on a 1-fold
    corpus, and bare NaN is invalid JSON for non-Python readers."""
    return float(x) if x is not None and np.isfinite(x) else None


def build_manifest(*, source, seed, n_trials, max_points_per_zone, match_ids, result, cross_check=None, prov=None):
    """Auditable manifest (recommends; never applies -- ADR-009).

    ``prov`` is `scripts._provenance.git_provenance()`'s dict, supplied by `main`. It defaults to
    ``None`` so the synthetic callers in `tests/calibration/test_calibrate_xt_bandwidth_cli.py` keep
    working, and an absent one records ``unknown``/``dirty`` rather than an unearned clean SHA --
    the same fail-closed reading `git_provenance` itself applies when git is unavailable.
    """
    rec = None
    best = result.best
    if best is not None:
        p = best.candidate.params
        grid = grid_from_str(str(p["grid"]))
        rec = {
            "method": "kde_smoothed",
            "bandwidth": float(p["bandwidth"]),
            "adaptive": bool(p["adaptive"]),
            "kernel": "gaussian",
            "grid": {"n_zones_x": grid.n_zones_x, "n_zones_y": grid.n_zones_y},
            "xt_holdout_nll": _finite_or_none(best.metrics.get("xt_holdout_nll")),
            "xt_holdout_nll_se": _finite_or_none(best.metrics.get("xt_holdout_nll_se")),
            "singh_holdout_nll": _finite_or_none(best.metrics.get("singh_holdout_nll")),
        }
    return {
        "stage": "xt_bandwidth",
        "source": source,
        "seed": seed,
        "n_trials": n_trials,
        "max_points_per_zone": max_points_per_zone,
        "match_ids": match_ids,
        "recommendation": rec,
        "recommendation_scope": "optimal for held-out destination likelihood; xT-quality impact unverified",
        "applies_to_library_default": False,
        "bandwidth_dual_meaning": "adaptive=True -> Silverman multiplier; adaptive=False -> raw SPADL metres",
        "downstream_xt_quality_cross_check": cross_check,
        "run_commit": (prov or {}).get("commit", "unknown"),
        "run_tree_dirty": (prov or {}).get("dirty", True),
        "run_tree_state": (prov or {}).get("tree_state", "unknown"),
        "silly_kicks_version": silly_kicks.__version__,
        "ruthless_version": version("ruthless-efficiency"),
        "generated_date": _dt.date.today().isoformat(),
    }


def _scores_per_game(actions, *, k):
    """vaep ``scores`` labels computed PER GAME, reassembled in row order.

    ``vaep.labels.scores`` uses a raw ``shift(-k)`` with NO ``game_id`` grouping, so on a multi-game
    frame it leaks goal-lookahead across game boundaries. Grouping by ``game_id`` first makes the
    label boundary-safe. ``rate()`` has no lookahead, so only the label needs this; the result stays
    row-aligned to ``actions``.
    """
    from silly_kicks.spadl import add_names
    from silly_kicks.vaep.labels import scores as scores_label

    actions = actions.reset_index(drop=True)
    out = np.empty(len(actions), dtype=float)
    for _gid, g in actions.groupby("game_id", sort=False):
        pos = g.index.to_numpy()  # positions in row order (index is 0..n-1 after reset)
        out[pos] = scores_label(add_names(g.reset_index(drop=True)), nr_actions=k)["scores"].to_numpy()
    return out


def xt_quality_cross_check(actions, recommendation, *, k=10, seed=42):
    """Reported (not gated) downstream xT-quality signal.

    Spearman rho between Delta-rate = rate(end) - rate(start) and "the in-possession team scored
    within K actions", on the held-out CV folds, for the recommended grid vs the Singh grid. A
    single number per grid; if NLL-best does NOT also win rho, that is a finding worth surfacing.
    """
    from scipy.stats import spearmanr

    from silly_kicks.calibration._cv import match_cv_splits
    from silly_kicks.xthreat import ExpectedThreat, KDEParams

    actions = actions.reset_index(drop=True)
    g = recommendation["grid"]
    nx, ny = int(g["n_zones_x"]), int(g["n_zones_y"])
    params = KDEParams(bandwidth=float(recommendation["bandwidth"]), adaptive=bool(recommendation["adaptive"]))
    game_ids = actions["game_id"].astype(str).to_numpy()  # robust to provider-asymmetric dtypes

    def _rho(method, kde_params):
        deltas, labels = [], []
        for tr, te in match_cv_splits(game_ids):
            train, test = actions.iloc[tr], actions.iloc[te]
            xt = (
                ExpectedThreat(l=nx, w=ny, method="kde_smoothed", params=kde_params).fit(train)
                if method == "kde"
                else ExpectedThreat(l=nx, w=ny, method="singh_counts").fit(train)
            )
            if not np.any(xt.xT):
                continue
            d = xt.rate(test)  # NaN on non-move rows; rate has no lookahead -> boundary-safe
            y = _scores_per_game(test, k=k)  # per-game label (no cross-game goal leak)
            mask = np.isfinite(d)
            deltas.append(d[mask])
            labels.append(y[mask])
        if not deltas:
            return float("nan")
        dd, yy = np.concatenate(deltas), np.concatenate(labels)
        if len(dd) < 3 or len(np.unique(yy)) < 2:
            return float("nan")
        # spearmanr returns a SignificanceResult whose `.statistic` is the correlation; the scipy
        # stub types the result as an opaque class that omits the attribute, so ignore the stub gap.
        return float(spearmanr(dd, yy).statistic)  # type: ignore[reportAttributeAccessIssue]

    return {"rho_recommended": _rho("kde", params), "rho_singh": _rho("singh", None), "k": k}


def _ids_from_game_id(df: pd.DataFrame) -> dict[str, list[str]]:
    """Reconstruct ``{provider: [match_id, ...]}`` from the provider-qualified ``game_id`` column."""
    ids: dict[str, list[str]] = {}
    for gid in df["game_id"].unique():
        provider, _, mid = str(gid).partition(":")
        ids.setdefault(provider, []).append(mid)
    return ids


# The canonical SPADL columns the sweep (type/result/coords) + cross-check (add_names + vaep.labels
# scores: game/period/team/type/result) actually use. Provider-specific extras (e.g. GS
# original_event_id / is_synthetic) are dropped -- they are heterogeneous across providers (mixed
# int/str object columns) and would break the parquet write (pyarrow ArrowTypeError).
_CORPUS_COLS = [
    "game_id",
    "period_id",
    "time_seconds",
    "team_id",
    "player_id",
    "bodypart_id",
    "type_id",
    "result_id",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
]


def _canonicalize_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Project to the standard SPADL columns and string-cast the provider-asymmetric id columns so
    the multi-provider corpus is parquet-serializable (heterogeneous object columns -- mixed-dtype
    team_id/player_id and provider-only ids -- otherwise break pyarrow)."""
    out = df[[c for c in _CORPUS_COLS if c in df.columns]].copy()
    for col in ("game_id", "team_id", "player_id"):
        if col in out.columns:
            out[col] = out[col].astype(str)
    return out


def _canon_loaded(item) -> pd.DataFrame:
    """Canonicalize one loaded match's actions with a provider-qualified unique string ``game_id``
    (mixed-dtype + cross-provider collision guard). The ``for_each`` ``work``: it takes the
    events-only ``LoadedMatch`` and never touches frames."""
    return _canonicalize_corpus(item.actions.assign(game_id=f"{item.provider}:{item.match_id}"))


def _subsample(df: pd.DataFrame, n: int | None, *, seed: int) -> pd.DataFrame:
    """A seeded random subset of ``n`` games (the corpus-size contrast), or ``df`` itself when ``n`` keeps them all."""
    games = df["game_id"].unique()
    if not n or n >= len(games):
        return df
    keep = set(np.random.default_rng(seed).choice(games, size=n, replace=False))
    return df[df["game_id"].isin(keep)].reset_index(drop=True)


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _providers(params) -> list[str]:
    return [p for p in params["providers"].split(",") if p]


def _refs(ctx):
    from scripts._driver_sources import staged_source

    p = ctx.params
    return staged_source(
        ctx.data_root, p["dataset"], providers=_providers(p), max_per_provider=p["max_matches_per_provider"],
        events_only=True,
    )[0]  # fmt: skip


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, events_only=True)


def _corpus_reduce(results, ctx) -> pd.DataFrame:
    """Every unit's canonical actions in sorted-key order; projected again so a column subset cannot reorder them."""
    frames = [results[k] for k in sorted(results) if len(results[k])]
    return _canonicalize_corpus(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())


def _study(key, ctx) -> FileSet:
    from scripts._input_contract import declare_inputs
    from scripts._provenance import objective_id

    p = ctx.params
    actions = _subsample(ctx.upstream("corpus"), p["subsample_games"], seed=p["seed"])
    match_ids = _ids_from_game_id(actions)
    # the store identity per (objective class, code commit, declared inputs); n_trials is a resume knob.
    oid = objective_id(
        XtBandwidthObjective,
        declare_inputs(
            driver="calibrate_xt_bandwidth", args={k: v for k, v in p.items() if k != "n_trials"}, match_ids=match_ids
        ),
        prov=ctx.prov,
    )
    # ignore_cleanup_errors: the optuna SQLite store is still open when the block ends (the study's engine is not
    # disposed), and Windows refuses to delete an open file; the leftover temporary folder is the OS's to clean.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp = str(Path(tmp_dir).resolve())
        result, _obj = run_xt_bandwidth(
            actions=actions,
            n_trials=p["n_trials"],
            seed=p["seed"],
            store_path=str(Path(tmp) / "xt.db"),  # a fresh temporary store per unit: no id-keyed name
            objective_id=oid,
            max_points_per_zone=p["max_points_per_zone"],
        )
    cross_check = None
    if p["cross_check"] and result.best is not None:
        best = result.best.candidate.params
        grid = grid_from_str(str(best["grid"]))
        cross_check = xt_quality_cross_check(
            actions,
            {
                "bandwidth": float(best["bandwidth"]),
                "adaptive": bool(best["adaptive"]),
                "grid": {"n_zones_x": grid.n_zones_x, "n_zones_y": grid.n_zones_y},
            },
            seed=p["seed"],
        )
    manifest = build_manifest(
        source="events_corpus",
        seed=p["seed"],
        n_trials=p["n_trials"],
        max_points_per_zone=p["max_points_per_zone"],
        match_ids=match_ids,
        result=result,
        cross_check=cross_check,
        prov=ctx.prov,
    )
    report = {"ruthless": json.loads(render_json(result)), "calibration_manifest": manifest}
    md = (
        render_summary_md(result)
        + "\n\n## Calibration manifest\n\n```json\n"
        + json.dumps(manifest, indent=2)
        + "\n```\n"
    )
    print(render_summary_md(result))
    print(f"Best: {result.best.metrics if result.best else None}")

    # the Optuna store is a temporary file of the unit: its path is written as <unit-temp>, so a re-run of the same
    # inputs writes the same bytes (ADR-128)
    def untemp(text: str) -> str:
        return text.replace(json.dumps(tmp)[1:-1], "<unit-temp>").replace(tmp, "<unit-temp>")

    return FileSet(
        {
            "xt_bandwidth_report.json": untemp(json.dumps(report, indent=2)).encode("utf-8"),
            "xt_bandwidth_report.md": untemp(md).encode("utf-8"),
        }
    )


_SELECTION = ("providers", "max_matches_per_provider")

PIPELINE = Pipeline(
    name="calibrate_xt_bandwidth",
    module="scripts.calibrate_xt_bandwidth",
    params=(
        Param("dataset", str, "events_corpus", help="declared dataset name (scripts/hf_jobs/datasets.toml)"),
        Param("providers", str, "skillcorner,idsse", help="comma-separated providers"),
        Param("max_matches_per_provider", int, None),
        Param("n_trials", int, 100),
        Param("seed", int, 42),
        Param("max_points_per_zone", int, None),
        Param("subsample_games", int, None, help="keep a seeded random subset of games (contrast)"),
        Param("cross_check", flag=True, help="run the reported downstream xT-quality cross-check"),
    ),
    stages=(
        ItemStage(
            name="corpus",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=lambda item, ctx: _canon_loaded(item),
            reduce=_corpus_reduce,
            params=_SELECTION,
            declare=lambda p: {"corpus_cols": list(_CORPUS_COLS), "game_id_scheme": "provider:match_id"},
            uses_dataset=True,
        ),
        Stage(
            name="study",
            units=lambda ctx: ["only"],
            work=_study,
            needs=("corpus",),
            reduce=lambda r, ctx: r["only"],
            params=("n_trials", "seed", "max_points_per_zone", "subsample_games", "cross_check"),
        ),
    ),
    output="study",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
