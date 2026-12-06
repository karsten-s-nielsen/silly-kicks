"""Head-to-head scoring: committed vs fresh model on the SAME held-out eval, emitted as a pair.

In the job, ``main`` builds the REAL eval from the corpus (``build_eval``: owner-tier from ``--corpus-dir``,
public via statsbombpy) and scores BOTH the committed model (shipped in the cloned Commit-1 ref under
``silly_kicks/<weights_path>/``) and the freshly-fit model (``/tmp/out/weights``) on it, emitting
``{f"committed_{m}": ..., f"fresh_{m}": ...}`` + the platform ``stamp()`` into the run's ``metrics.json``.
The floor (floor.py) then compares the pair. No committed ``metrics.json`` is read (3 public trainers ship
none).

**Eval data is injected, scoring is pure.** Each ``_score_*`` takes an eval BUNDLE and is unit-tested with
a ``synthetic_bundle`` (``tests/scripts/hf_jobs/test_headtohead.py``) so the load + predict + metric + fold
PATH is proven at build time with no corpus / statsbombpy. ``build_eval`` assembles the REAL bundle and is
**fail-loud**: if the data source is unavailable it raises ``EvalDataUnavailableError`` — it NEVER silently
falls back to synthetic data (a synthetic eval would make the no-regression floor vacuous). The real
``build_eval`` execution is first verified at P1 (statsbombpy / owner corpus exist on HF / DGX, not in the
local .venv); the feasibility + fail-loud tests guard everything that can run locally.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from scripts._parquet_bytes import read_parquet_file
from scripts.hf_jobs import registry


class EvalDataUnavailableError(RuntimeError):
    """The real head-to-head eval corpus is not reachable here (fail-loud; never synthetic in the job)."""


def stamp() -> dict:
    def _v(pkg: str) -> str | None:
        try:
            return version(pkg)
        except PackageNotFoundError:
            return None

    return {
        "training_platform": f"{platform.system()}-{platform.machine()}",
        "python_version": sys.version.split()[0],
        "sklearn_version": _v("scikit-learn"),
        "xgboost_version": _v("xgboost"),
        "numpy_version": _v("numpy"),
        "numba_version": _v("numba"),
    }


# --- metric helpers --------------------------------------------------------------------------------
def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(np.asarray(y, dtype=int), np.asarray(p, dtype=float)))


def log_loss_metric(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def top1(correct: np.ndarray) -> float:
    return float(np.mean(np.asarray(correct, dtype=float)))


def mae_euclidean(pred_xy: np.ndarray, true_xy: np.ndarray) -> float:
    pred_xy = np.asarray(pred_xy, dtype=float)
    true_xy = np.asarray(true_xy, dtype=float)
    return float(np.mean(np.hypot(pred_xy[:, 0] - true_xy[:, 0], pred_xy[:, 1] - true_xy[:, 1])))


# --- shared helpers --------------------------------------------------------------------------------
def _feature_cols(model) -> list[str]:
    """The model's fit-time feature order (public ``feature_names`` / private ``_feature_names()`` / booster)."""
    cols = getattr(model, "feature_names", None)
    if cols:
        return list(cols)
    fn = getattr(model, "_feature_names", None)
    if callable(fn):
        return list(cast("list[str]", fn()))
    booster = getattr(model, "_booster", None)  # xgboost trainers (xshot/xcross) carry names on the booster
    bcols = getattr(booster, "feature_names", None) if booster is not None else None
    if bcols:
        return list(bcols)
    raise AttributeError(f"{type(model).__name__}: no feature_names surface")


def _heldout_fold(game_ids: np.ndarray, fold: int = 0, n_splits: int = 5) -> np.ndarray:
    """Index of ONE GroupKFold-by-match fold (deterministic) — the shared eval split both models score on."""
    from sklearn.model_selection import GroupKFold

    game_ids = np.asarray(game_ids)
    idx = np.arange(len(game_ids))
    n = min(n_splits, len(np.unique(game_ids)))
    if n < 2:
        return idx
    return list(GroupKFold(n_splits=n).split(idx, groups=game_ids))[fold][1]


def _fold_frame(bundle: dict) -> np.ndarray:
    """Row index of the held-out slice for a feature-frame bundle (uses ``groups`` when present)."""
    groups = bundle.get("groups")
    n = len(bundle["features"])
    return _heldout_fold(np.asarray(groups)) if groups is not None else np.arange(n)


# --- per-trainer scorers (pure; score committed + fresh on the SAME injected eval bundle) ----------
def _final_winner(actions: pd.DataFrame) -> dict:
    """Per game: the team that won (more goals), or None on a draw: the library rule over the match rows, so
    a match decided on penalties is a draw."""
    from silly_kicks.spadl import match_goal_counts

    winner: dict = {}
    for gid, grp in actions.groupby(actions["game_id"].astype(str), sort=False):
        goals = match_goal_counts(grp)
        if goals:
            mx = max(goals.values())
            top = [t for t, v in goals.items() if v == mx]
            winner[gid] = top[0] if len(top) == 1 else None
    return winner


def scorer_for(name: str) -> Callable[[Path, Path, dict], dict[str, float]] | None:
    """A model's head-to-head scorer (its trainer's adapter; this imports that trainer only), or ``None``."""
    return registry.adapter_field(name, "scorer")


# --- synthetic eval bundles (feasibility test ONLY; never used by the job) -------------------------
def _synthetic_feature_frame(committed_dir: Path, n: int, loader) -> pd.DataFrame:
    model = loader(committed_dir)
    cols = _feature_cols(model)
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.random((n, len(cols))), columns=cols)


def synthetic_bundle(name: str, committed_dir: Path) -> dict:
    """A tiny in-shape eval bundle for the per-trainer feasibility test — NOT real data, test-only.

    A dispatcher to the model's adapter (spec 4.2)."""
    build = registry.adapter_field(name, "synthetic_bundle")
    if build is not None:
        return build(committed_dir)
    raise KeyError(name)


# --- real eval builders (job path; fail-loud; first verified at P1 on HF/DGX) ----------------------
def _require_statsbombpy() -> None:
    try:
        import statsbombpy  # noqa: F401  # type: ignore[import-not-found]  # absent on CI (importorskip-only)
    except ImportError as e:  # pragma: no cover - statsbombpy absent in the local .venv
        raise EvalDataUnavailableError(
            "public head-to-head eval needs statsbombpy (open data); unavailable in the local .venv. "
            "Runs at P1 on HF where [train] + statsbombpy are installed."
        ) from e


def _require_corpus(corpus_dir: Path | None) -> Path:
    if corpus_dir is None or not Path(corpus_dir).exists():
        raise EvalDataUnavailableError(
            f"owner-tier head-to-head eval needs the staged corpus (corpus_dir={corpus_dir!r}); "
            "absent locally. Runs at P1/P2 on HF after stage.py pushes it."
        )
    return Path(corpus_dir)


def build_eval(
    name: str,
    corpus_dir: Path | None,
    *,
    certification: str,
    eval_rows: Path | None = None,
    feature_set: str = "faithful",
) -> dict:
    """Assemble the REAL eval bundle (the one the floor's δ comparison is meaningful on).

    Fail-loud: raises ``EvalDataUnavailableError`` when the data source is not reachable — the job must
    never score the head-to-head on synthetic data (that would make the no-regression floor vacuous).
    Delegates to the trainers' own feature extractors / loaders. First executed + verified at P1 on HF
    (statsbombpy) and P2 on HF/DGX (owner corpus); the local suite proves the scoring path with
    ``synthetic_bundle`` and proves THIS stays fail-loud when the source is absent.

    ``feature_set`` selects the eval feature vintage for the xgboost occurrence classifiers
    (xshot/xcross), so a velocity-free ``position_only`` booster is scored on a matching frame
    (``predict_proba`` is strict on ``feature_names``; ADR-123 / spec §5). Ignored by the public evals
    and the ghost/receiver builders (ghost's ``predict_mean`` reindexes to the model's own names).
    ``certification`` is the TIER's policy, from the caller (HFU spec 14.4), never the job default. A public
    staged-corpus trainer (xshot/xcross ``public``) scores ``eval_rows``: the run's own extract output, the
    rows it trained on. No corpus read, no re-extraction.
    """
    if certification == "public":
        if registry.adapter_field(name, "public_eval") is not None:
            _require_statsbombpy()
            return _build_public_eval(name)
        if eval_rows is None:
            raise EvalDataUnavailableError(
                f"{name}: a public head-to-head of a staged-corpus trainer reads --eval-rows (its own extract rows)"
            )
        return _eval_from_rows(name, Path(eval_rows), feature_set)
    return _build_owner_eval(name, _require_corpus(corpus_dir), feature_set=feature_set)


def _eval_from_rows(name: str, path: Path, feature_set: str) -> dict:
    """The classifier eval bundle from a run's own extract rows (the `_owner_eval_classifier` shape)."""
    feature_names = registry.adapter_field(name, "rows_eval")
    if feature_names is None:
        raise EvalDataUnavailableError(f"{name}: no extract-row eval")
    names = feature_names(feature_set)
    rows = read_parquet_file(path)
    return {
        "features": rows[names].reset_index(drop=True),
        "y": rows["_y"].to_numpy(int),
        "groups": rows["_group"].astype(str).to_numpy(),
    }


def _public_actions(max_matches: int = 3) -> pd.DataFrame:
    """Pooled SPADL actions for a few StatsBomb open matches (via the trainer's loader)."""
    import scripts._sb_open_data as sbod

    refs, load = sbod.open_data_source([(43, 106)], max_matches=max_matches, cache_dir=None)
    rows = []
    for ref in refs:
        _provider, _mid, actions, _frames, _home, *_ = load(ref)
        rows.append(actions)
    return pd.concat(rows, ignore_index=True)


def _build_public_eval(name: str) -> dict:
    builder = registry.adapter_field(name, "public_eval")
    if builder is None:
        raise EvalDataUnavailableError(
            f"{name}: public eval follows the verified win_probability pattern (statsbombpy open data -> "
            "the trainer's action rows); implemented + verified at P1 on HF (gated)."
        )
    return builder()


def _owner_shards(corpus_dir: Path) -> tuple[list[Path], dict, Path]:
    """The staged corpus's per-game frame shards (``shards/<gen>/<provider>__<game>.parquet``, or flat
    ``*.parquet``), the ``{game_id: home_team_id}`` map, and the ``_actions`` dir."""
    import glob
    import json

    shards = [Path(p) for p in sorted(glob.glob(str(corpus_dir / "shards" / "*" / "*.parquet")))]
    if not shards:
        shards = [Path(p) for p in sorted(glob.glob(str(corpus_dir / "*.parquet")))]
    if not shards:
        raise EvalDataUnavailableError(f"no frame shards under {corpus_dir}")
    hp = corpus_dir / "home_teams.json"
    home = json.loads(hp.read_text()) if hp.exists() else {}
    return shards, home, corpus_dir / "_actions"


def _home_for(game_id: str, home: dict) -> str | None:
    return home.get(game_id) or home.get(game_id.split("__")[-1])


# A model's owner eval is its adapter's ``owner_eval``: it reads the staged shards with the trainer's library
# extractor. Each is verified against the staged corpus on the DGX before its re-fit is trusted, and it fails loud
# (``EvalDataUnavailableError``) when the data is absent.
def _build_owner_eval(name: str, corpus_dir: Path, *, feature_set: str = "faithful") -> dict:
    builder = registry.adapter_field(name, "owner_eval")
    if builder is None:
        raise EvalDataUnavailableError(
            f"{name}: owner-tier eval follows the verified ghost_gk pattern (read shards -> "
            "prepare_<model>_training_data -> features+labels+groups); implemented + verified at P2 (gated)."
        )
    shards, home, actions_dir = _owner_shards(corpus_dir)
    if registry.adapter_field(name, "feature_set_eval"):
        return builder(shards, home, actions_dir, feature_set)
    return builder(shards, home, actions_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trainer")
    ap.add_argument("--committed-dir", type=Path, required=True)
    ap.add_argument("--fresh-dir", type=Path, required=True)
    ap.add_argument("--corpus-dir", type=Path, default=None)
    ap.add_argument("--feature-set", default="faithful", help="Eval feature vintage (faithful|position_only).")
    ap.add_argument("--metrics-json", type=Path, required=True)
    ap.add_argument("--certification", required=True, choices=("public", "owner"), help="the tier policy")
    ap.add_argument("--eval-rows", type=Path, default=None, help="a public staged-corpus run's own extract rows")
    a = ap.parse_args()
    # fail-loud: real data or EvalDataUnavailableError, never synthetic; feature_set matches the variant vintage.
    bundle = build_eval(
        a.trainer, a.corpus_dir, certification=a.certification, eval_rows=a.eval_rows, feature_set=a.feature_set
    )
    scorer = scorer_for(a.trainer)  # this model's trainer only (spec 4.2)
    if scorer is None:
        raise SystemExit(f"{a.trainer}: no head-to-head scorer")
    paired = scorer(a.committed_dir, a.fresh_dir, bundle)
    existing = json.loads(a.metrics_json.read_text()) if a.metrics_json.exists() else {}
    existing.update(paired)
    existing.update(stamp())
    a.metrics_json.write_text(json.dumps(existing, indent=2))
    print("HF_JOBS_HEADTOHEAD_OK " + json.dumps(paired))


if __name__ == "__main__":
    main()
