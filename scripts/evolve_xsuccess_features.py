"""OpenEvolve feature-representation discovery for xSuccess (TF-61, ADR-093 discipline).

Stage A of the ruthless stack: search the ``xsuccess_features`` construction for a representation that
beats the END-BLIND seed on held-out CALIBRATED log-loss, WITHIN a leakage-safe, END-FREE input
allowlist. The winning function is human-reviewed and committed as deterministic code; this driver
records the run's provenance + fitness (the OUTPUT is committed, the process is documented, not
required to be bit-reproducible -- the TF-57 pattern).

An ADR-128 pipeline (refit 4.144.0, the HF move): one unit per open-data match builds its END-FREE eval rows;
the `fitness` stage scores the seed and, with ``--candidate`` (a path of the checkout), one candidate feature
module, with its verdict. The OpenEvolve LLM search was never in this script: it ran on the box (Task 12) with the
``openevolve`` package and proposer API keys, and its output is the committed decision in
``docs/research/xsuccess_vaep_adjusted/``. This pipeline is the evaluator that search called.

    python -m scripts.evolve_xsuccess_features --competition-id 43 --season-id 106 \
        --candidate docs/research/xsuccess_vaep_adjusted/evolved_logistic_winner.py --run-all --out <dir>
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

#: END-FREE, leakage-safe input columns a candidate feature-builder may read (spec sec 6.4). NEVER
#: end_x/end_y (target leakage) NOR result_id (the label).
_ALLOWED_INPUT_COLUMNS = ["game_id", "period_id", "type_id", "bodypart_id", "start_x", "start_y", "time_seconds"]
_SHARD_SCHEMA_VERSION = "xsuccess-evolve-shard-1"


def onball_inputs_for_match(actions: pd.DataFrame, match_id: object) -> pd.DataFrame:
    """One match's END-FREE feature inputs + the success label -- its eval shard (pure)."""
    non_action = spadlconfig.actiontype_id["non_action"]
    p = actions[actions["type_id"] != non_action]
    out = p[["period_id", "type_id", "bodypart_id", "start_x", "start_y", "time_seconds"]].copy()
    out.insert(0, "game_id", str(match_id))
    out["success"] = (p["result_id"].to_numpy() == spadlconfig.result_id["success"]).astype(int)
    return out.reset_index(drop=True)


def _load_candidate_features(candidate_path: Path):
    """Import a candidate ``xsuccess_features`` from a module file (the OpenEvolve program)."""
    spec = importlib.util.spec_from_file_location("_xsuccess_candidate", candidate_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import candidate {candidate_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.xsuccess_features


def _assert_end_blind(features_fn, pooled: pd.DataFrame) -> None:
    """Reject a candidate that reads the realized end (target leakage). The eval shards carry NO
    end columns, so we inject synthetic end_x/end_y and require the features to be byte-identical."""
    base = features_fn(pooled)
    probe = pooled.copy()
    probe["end_x"] = 1.0
    probe["end_y"] = 1.0
    perturbed = features_fn(probe)
    if not np.array_equal(np.asarray(base, float), np.asarray(perturbed, float), equal_nan=True):
        raise ValueError("candidate feature-builder is NOT end-blind: it reads end_x/end_y (target leakage)")


def evaluate_candidate(features_fn, pooled: pd.DataFrame) -> dict:
    """Held-out fitness of a candidate representation: GroupKFold calibrated log-loss + calibration-in-
    the-large + per-type reliability. Lower ``logloss`` is better. Raises if the candidate leaks the end."""
    import xgboost as xgb
    from sklearn.metrics import brier_score_loss, log_loss
    from sklearn.model_selection import StratifiedGroupKFold

    _assert_end_blind(features_fn, pooled)
    X = np.asarray(features_fn(pooled), dtype=float)
    y = pooled["success"].to_numpy().astype(int)
    groups = pooled["game_id"].to_numpy().astype(str)
    finite = np.isfinite(X).all(axis=1)
    X, y, groups = X[finite], y[finite], groups[finite]
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        n_splits = 2
    gkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    lls, brs = [], []
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=1,  # ADR-128: a unit is single-threaded
        )
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        lls.append(log_loss(y[te], p, labels=[0, 1]))
        brs.append(brier_score_loss(y[te], p))
    ll = float(np.mean(lls)) if lls else float("inf")
    return {"logloss": ll, "brier": float(np.mean(brs)) if brs else float("nan"), "n_features": int(X.shape[1])}


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------

_REPO = Path(__file__).resolve().parent.parent


def _pairs(p) -> list[tuple[int, int]]:
    """The open-data releases: ``--competitions`` (``comp:season`` pairs), else the one release named (default the
    World Cup 2022, 43:106)."""
    if p["competitions"]:
        if p["competition_id"] is not None or p["season_id"] is not None:
            raise ValueError("--competitions is mutually exclusive with --competition-id/--season-id")
        return [(int(a), int(b)) for a, b in (pair.split(":") for pair in p["competitions"].split(","))]
    return [(43 if p["competition_id"] is None else p["competition_id"],
             106 if p["season_id"] is None else p["season_id"])]  # fmt: skip


def _checkout_file(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _REPO / path


def _refs_work(key, ctx) -> dict:
    import scripts._sb_open_data as sbod

    sbod.assert_statsbomb_open_data_mode()  # fail-closed: never pull the private API for a public artifact
    pairs = _pairs(ctx.params)
    path = ctx.params["match_ids_json"]
    ids = (json.loads(_checkout_file(path).read_text(encoding="utf-8")) if path else {}).get("statsbomb")
    refs = sbod.list_open_data_refs(pairs, match_ids=ids, max_matches=ctx.params["max_per_provider"])
    return {"competitions": [list(c) for c in pairs], "refs": [dataclasses.asdict(r) for r in refs]}


def _match_refs(ctx):
    from scripts._sb_open_data import OpenDataRef

    return [OpenDataRef(**d) for d in ctx.upstream("refs")["refs"]]


def _load(ref, ctx):
    from scripts._open_data_stages import load_open_match

    return load_open_match(ref, ctx)  # pins the snapshot revision in this worker (decision P6)


def _work(item, ctx) -> pd.DataFrame:
    return onball_inputs_for_match(item.actions, item.match_id)


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if len(results[k])]  # sorted-key reduce, the sorted shard glob
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _declare_fitness(params) -> dict:
    """What the fitness depends on beyond the eval rows: the candidate module's bytes."""
    path = params.get("candidate")
    data = _checkout_file(path).read_bytes().replace(b"\r\n", b"\n") if path else None
    return {"candidate_sha256": hashlib.sha256(data).hexdigest() if data is not None else None}


def _fitness(key, ctx) -> FileSet:
    from silly_kicks.xsuccess._features import xsuccess_features as seed_features

    pooled = ctx.upstream("matches")
    if not len(pooled):
        raise SystemExit("no rows collected from the corpus; nothing to evolve")
    fitness: dict = {"seed": evaluate_candidate(seed_features, pooled)}
    path = ctx.params["candidate"]
    if path:  # score one candidate module (the evaluator OpenEvolve calls)
        fitness["candidate"] = evaluate_candidate(_load_candidate_features(_checkout_file(path)), pooled)
        fitness["verdict"] = (
            "beats_seed" if fitness["candidate"]["logloss"] < fitness["seed"]["logloss"] else "keep_seed"
        )
    summary = ctx.summary("matches")
    provenance = {
        "candidate": path,
        **_declare_fitness(ctx.params),
        "competitions": ctx.upstream("refs")["competitions"],
        "n_rows": len(pooled),
        "n_matches": int(pooled["game_id"].nunique()),
        "generation": ctx.tokens["matches"],
        "n_attempted": summary["n_units"],
        "n_failed": summary["n_failed"],
        "n_excluded": summary["n_excluded"],
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
    }
    print(json.dumps(fitness, indent=2))
    return FileSet(
        {
            "fitness.json": (json.dumps(fitness, indent=2) + "\n").encode("utf-8"),
            "provenance.json": (json.dumps(provenance, indent=2, default=str) + "\n").encode("utf-8"),
        }
    )


_SELECTION = ("competition_id", "season_id", "competitions", "max_per_provider", "match_ids_json")

PIPELINE = Pipeline(
    name="evolve_xsuccess_features",
    module="scripts.evolve_xsuccess_features",
    params=(
        Param("dataset", str, "sb_open", help="declared dataset name (scripts/hf_jobs/datasets.toml)"),
        Param("competition_id", int, None, help="open-data competition (default 43 = World Cup)"),
        Param("season_id", int, None, help="open-data season (default 106 = 2022)"),
        Param("competitions", str, None, help="comma-separated comp:season pairs (excludes the two above)"),
        Param("max_per_provider", int, None, help="cap the number of matches"),
        Param("match_ids_json", str, None, help='a checkout file {"statsbomb": [match ids]} pinning the matches'),
        Param("cache_dir", str, None, help="raw open-data events cache root (else $SILLY_KICKS_CORPUS_CACHE_DIR)"),
        Param("candidate", str, None, help="a checkout file defining xsuccess_features: scored against the seed"),
    ),
    stages=(
        Stage(
            name="refs",
            units=lambda ctx: ["only"],
            work=_refs_work,
            reduce=lambda r, ctx: r["only"],
            params=_SELECTION,
            uses_dataset=True,
            dataset_files=lambda ctx: (),  # open data from the snapshot: no dataset file
        ),
        ItemStage(
            name="matches",
            refs=_match_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            needs=("refs",),
            reduce=_reduce,
            max_failures=None,  # the legacy for_each recorded a failed match and scored the rest
            params=_SELECTION,
            declare=lambda p: {"schema": _SHARD_SCHEMA_VERSION, "allowed": _ALLOWED_INPUT_COLUMNS},
            uses_dataset=True,
        ),
        Stage(
            name="fitness",
            units=lambda ctx: ["only"],
            work=_fitness,
            needs=("refs", "matches"),
            params=("candidate",),
            declare=_declare_fitness,
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="fitness",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
