"""Fit the TF-53 Dixon-Coles dependence rho on the PUBLIC StatsBomb open-data corpus (owner-run).

1-D MLE (scipy ``minimize_scalar``, bounded) of the realized scoreline under the tau-corrected
Poisson-binomial joint (spec section 5). Writes a pickle-free ``{model.json, SHA256SUMS}`` stamping
``training_commit`` on a CLEAN tree (ADR-037). ``statsbombpy`` is a scripts-only network dep; no Optuna
(the likelihood is smooth and one-dimensional).

An ADR-128 stage pipeline (HFU spec section 5): ``refs`` (the competition set + every match ref) -> ``extract`` (one
unit per match: its scoreline slice) -> ``fit`` (the whole-corpus rho). The pure kernels live in the library
(``MATCH_OUTCOME_DEPENDENCE_TRAINING``); ``validate_match_outcome_calibration.py`` and the tests import them here.

Usage (owner):
    python -m scripts.train_match_outcome_dependence --run-all --store <store> --out silly_kicks/match_outcome/weights
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from scripts.hf_jobs.headtohead import EvalDataUnavailableError, log_loss_metric
from scripts.hf_jobs.registry import TrainerAdapter, TrainerSpec, VariantBuild
from silly_kicks.match_outcome import MATCH_OUTCOME_DEPENDENCE_TRAINING

#: The names that tests and ``scripts/validate_match_outcome_calibration.py`` read on this trainer are the
#: library fields.
fit_rho = MATCH_OUTCOME_DEPENDENCE_TRAINING.fit_rho
_match_tuples = MATCH_OUTCOME_DEPENDENCE_TRAINING.match_scorelines
acceptance_gates = MATCH_OUTCOME_DEPENDENCE_TRAINING.acceptance_gates
#: The rho resolution of the bounded fit (the fit check reads the same number).
FIT_XATOL = MATCH_OUTCOME_DEPENDENCE_TRAINING.fit_xatol


def _committed_rho() -> float:
    """The rho of the bundled artifact (the detail's comparison only; NaN when no bundle loads)."""
    from silly_kicks.match_outcome import DependenceModel

    try:
        return float(DependenceModel.bundled().rho)
    except Exception:  # a missing or failing bundle only blanks an information field of the detail
        return float("nan")


def extract_match_slice(actions: pd.DataFrame, xg_column: str = "xg") -> pd.DataFrame:
    """One match's per-game ``(home_xgs, away_xgs, home_goals, away_goals)`` rows as a shard (pure).

    The xg arrays are stored as lists so the shard round-trips through parquet; the reduce
    (``matches_from_shards``) rebuilds the ``fit_rho`` tuples. An empty frame (non-two-team match) is a
    valid shard: "ran, produced no scoreline" (ADR-052)."""
    rows = [
        {
            "home_xgs": [float(x) for x in hx],
            "away_xgs": [float(x) for x in ax],
            "home_goals": int(hg),
            "away_goals": int(ag),
        }
        for hx, ax, hg, ag in _match_tuples(actions, xg_column)
    ]
    return pd.DataFrame(rows, columns=["home_xgs", "away_xgs", "home_goals", "away_goals"])


def matches_from_shards(frames: Iterable[pd.DataFrame]) -> list[tuple]:
    """Reconstruct the ``fit_rho`` tuple list from per-match shards (the whole-corpus reduce). Order
    does not matter -- ``fit_rho`` sums the per-match NLL, so a resumed/partitioned run fits the same
    rho as the pre-migration in-memory pass."""
    out: list[tuple] = []
    for f in frames:
        for r in f.to_dict("records"):
            out.append(
                (
                    np.asarray(r["home_xgs"], dtype="float64"),
                    np.asarray(r["away_xgs"], dtype="float64"),
                    int(r["home_goals"]),
                    int(r["away_goals"]),
                )
            )
    return out


#: The columns of one match's scoreline slice (`extract_match_slice`).
_SLICE_COLUMNS = ["home_xgs", "away_xgs", "home_goals", "away_goals"]

_PARAMS = (
    Param("dataset", str, "sb_open", help="declared dataset name (scripts/hf_jobs/datasets.toml)"),
    Param("competitions_json", str, None, help="JSON file [[competition_id, season_id], ...] (default: every release)"),
    Param("max_matches", int, None, help="cap the number of matches"),
    Param("cache_dir", str, None, help="raw open-data events cache root (else $SILLY_KICKS_CORPUS_CACHE_DIR)"),
)


def _competitions_file(path: str | None) -> list[list[int]] | None:
    """The CONTENT of ``--competitions-json``, in file order (the legacy walk order); None without one."""
    if not path:
        return None
    return [[int(c), int(s)] for c, s in json.loads(Path(path).read_text(encoding="utf-8"))]


def _refs_work(key, ctx) -> dict:
    """The competition set + every match reference, as one JSON unit (the legacy `open_data_source` walk)."""
    import scripts._sb_open_data as sbod

    sbod.assert_statsbomb_open_data_mode()
    listed = _competitions_file(ctx.params["competitions_json"])
    comps = [tuple(c) for c in listed] if listed is not None else [tuple(c) for c in sbod.all_open_competitions()]
    refs = sbod.list_open_data_refs(comps, max_matches=ctx.params["max_matches"])
    return {"competitions": [list(c) for c in comps], "refs": [dataclasses.asdict(r) for r in refs]}


def _extract_refs(ctx):
    from scripts._sb_open_data import OpenDataRef

    return [OpenDataRef(**d) for d in ctx.upstream("refs")["refs"]]


def _load_match(ref, ctx):
    """Resume-before-download: the executor calls this only for a pending unit (ADR-052 D14)."""
    import scripts._sb_open_data as sbod
    from scripts._driver_sources import resolve_cache_dir

    sbod.assert_statsbomb_open_data_mode()  # pins the revision in THIS worker process (decision P6)
    return sbod.load_open_data_match(ref, cache_dir=resolve_cache_dir(ctx.params["cache_dir"]))


def _extract_reduce(results: Mapping[str, pd.DataFrame], ctx) -> pd.DataFrame:
    """The per-match slices in sorted key order (the legacy sorted shard glob); none -> an empty slice."""
    from scripts._stages import combine_frames

    frames = list(results.values())
    return combine_frames(frames, ids=()) if frames else pd.DataFrame(columns=_SLICE_COLUMNS)


def fit_artifact(pooled: pd.DataFrame, prov: Mapping[str, Any], *, match_ids: Sequence[str]) -> FileSet:
    """The ``{model.json, SHA256SUMS, metrics.json}`` artifact from the pooled scoreline slices: the legacy fit
    and its exact serialization (``json.dumps(indent=2)``, no trailing newline; ``SHA256SUMS`` names
    ``model.json``), plus ``metrics.json``: ``rho``, the refit's ``acceptance`` gates and their detail (
    ``adopt`` certifies a ``refit`` job by the gates), and the corpus identity of ``match_ids`` (the listed refs),
    which verify compares with the lock (HFU spec 14.3)."""
    from scripts._corpus_identity import open_data_identity

    matches = matches_from_shards([pooled])
    payload = {
        "rho": fit_rho(matches),
        "training_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "corpus": "statsbomb-open",
        "n_matches": len(matches),
    }
    model = json.dumps(payload, indent=2).encode("utf-8")
    sha = hashlib.sha256(model).hexdigest()
    print(json.dumps({**payload, "sha256": sha}, indent=2))
    gates, detail = acceptance_gates(matches, fresh_rho=payload["rho"], committed_rho=_committed_rho())
    metrics = json.dumps(
        {"rho": payload["rho"], "acceptance": gates, "acceptance_detail": detail, **open_data_identity(match_ids)},
        indent=2,
    ).encode("utf-8")
    return FileSet({"model.json": model, "SHA256SUMS": f"{sha}  model.json\n".encode("ascii"), "metrics.json": metrics})


PIPELINE = Pipeline(
    name="match_outcome_dependence",
    module="scripts.train_match_outcome_dependence",
    params=_PARAMS,
    stages=(
        Stage(
            name="refs",
            units=lambda ctx: ["only"],
            work=_refs_work,
            reduce=lambda r, ctx: r["only"],
            params=("competitions_json", "max_matches"),
            # The CONTENT of the competitions file keys the token (a path alone would not key a changed file).
            declare=lambda p: {"competitions": _competitions_file(p["competitions_json"])},
            uses_dataset=True,
            dataset_files=lambda ctx: (),  # open data over HTTP: no dataset file
        ),
        ItemStage(
            name="extract",
            refs=_extract_refs,
            key=lambda ref: ref.key,
            load=_load_match,
            work=lambda lm, ctx: extract_match_slice(lm.actions, "xg"),
            needs=("refs",),
            reduce=_extract_reduce,
            cross_commit_version="match-outcome-shard-2",
            uses_dataset=True,
        ),
        Stage(
            name="fit",
            units=lambda ctx: ["only"],
            work=lambda key, ctx: fit_artifact(
                ctx.upstream("extract"), ctx.prov, match_ids=[r["match_id"] for r in ctx.upstream("refs")["refs"]]
            ),
            needs=("refs", "extract"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="fit",
)


# --------------------------------------------------------------------------- the HF job adapter (cycle 3a)
# What the HF job modules read of this model (spec 4.2): its registry spec, its head-to-head scorer and evals,
# and the public class that loads its artifact. Moved from scripts/hf_jobs/registry.py, headtohead.py and adopt.py.
def _score_match_outcome(committed_dir: Path, fresh_dir: Path, bundle: dict) -> dict:
    from silly_kicks.match_outcome import DependenceModel

    matches = bundle["matches"]  # list of (home_pmf, away_pmf, home_win 0/1) -- one per match
    out = {}
    for tag, d in (("committed", committed_dir), ("fresh", fresh_dir)):
        model = DependenceModel.load(d)
        p, y = [], []
        for home_pmf, away_pmf, home_win in matches:
            joint = model.apply(np.asarray(home_pmf, dtype=float), np.asarray(away_pmf, dtype=float))
            p.append(float(np.tril(joint, -1).sum()))  # P(home goals > away goals) under the fitted rho
            y.append(float(home_win))
        out[f"{tag}_log_loss"] = log_loss_metric(np.array(y), np.array(p)) if p else float("nan")
    return out


def _match_outcome_eval_row(actions: pd.DataFrame, home) -> tuple | None:
    """One open match's ``(home goal pmf, away goal pmf, home_win)`` from its match rows: the summed xG of
    each team over the match rows (no shoot-out shot) and the realized result by the library rule (a match decided
    on penalties is no home win). ``None`` when the match has no second team or a shot with no xG."""
    from scipy.stats import poisson

    from silly_kicks.id_compat import ids_match, same_id
    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.spadl import in_match_mask, match_goal_counts

    teams = [t for t in pd.unique(actions["team_id"].dropna())]
    away = next((t for t in teams if not same_id(t, home)), None)
    if away is None or "xg" not in actions.columns:
        return None
    rows = actions.loc[in_match_mask(actions)]
    shots = [spadlconfig.actiontype_id[name] for name in ("shot", "shot_freekick", "shot_penalty")]
    if rows.loc[rows["type_id"].isin(shots), "xg"].isna().any():
        return None
    home_xg = float(rows.loc[ids_match(rows["team_id"], home).to_numpy(), "xg"].sum())
    away_xg = float(rows.loc[ids_match(rows["team_id"], away).to_numpy(), "xg"].sum())
    goals = match_goal_counts(actions)
    home_key = next((t for t in goals if same_id(t, home)), home)
    home_win = 1.0 if goals.get(home_key, 0) > goals.get(away, 0) else 0.0
    k = np.arange(16)
    return poisson.pmf(k, max(home_xg, 0.05)), poisson.pmf(k, max(away_xg, 0.05)), home_win


def _public_eval_match_outcome() -> dict:  # pragma: no cover - needs statsbombpy + scripts/ (DGX/P1)
    """Per open match: home/away expected goals (summed per-shot xg) -> Poisson goal pmfs + the realized
    home-win outcome. The scorer applies the fitted Dixon-Coles rho to the pmf pair."""

    import scripts._sb_open_data as sbod

    refs, load = sbod.open_data_source([(43, 106)], max_matches=8, cache_dir=None)
    matches = []
    for ref in refs:
        _provider, _mid, actions, _frames, home, *_ = load(ref)
        row = _match_outcome_eval_row(actions, home)
        if row is not None:
            matches.append(row)
    if not matches:
        raise EvalDataUnavailableError("match_outcome: no scoreable matches (need xg + two teams)")
    return {"matches": matches}


def _synthetic_bundle_match_outcome_dependence(committed_dir: Path) -> dict:
    """A tiny in-shape eval bundle for the head-to-head feasibility test: NOT real data, test only."""
    from scipy.stats import poisson

    k = np.arange(11)
    matches = [
        (poisson.pmf(k, 1.6), poisson.pmf(k, 1.0), 1),
        (poisson.pmf(k, 0.8), poisson.pmf(k, 1.4), 0),
        (poisson.pmf(k, 1.2), poisson.pmf(k, 1.2), 0),
    ]
    return {"matches": matches}


ADAPTER = TrainerAdapter(
    spec=TrainerSpec(
        name="match_outcome_dependence",
        module="scripts.train_match_outcome_dependence",
        extras=("statsbombpy",),
        base_args=(),
        # match_outcome writes the artifact DIRECTLY to --out (no weights/ subdir) -- verified.
        builds=(VariantBuild("default", (), "match_outcome/weights", ""),),
        certification="public",
        pipeline="scripts.train_match_outcome_dependence",  # ADR-128 pipeline (HFU spec 5)
        primary_metric="log_loss",
        metric_direction="lower_better",
        delta=0.01,
        # One MLE parameter, no out-of-fold metric: parity is the fitted rho (launch 3 measured 2e-11).
        cv_metric="rho",
        cv_tolerance=1e-6,
    ),
    scorer=_score_match_outcome,
    synthetic_bundle=_synthetic_bundle_match_outcome_dependence,
    public_eval=_public_eval_match_outcome,
    owner_eval=None,
    rows_eval=None,
    feature_set_eval=False,
    model_class="silly_kicks.match_outcome:DependenceModel",
    bundle_classes=None,
    integrity_family=False,
    campaign_params=None,
    card_rows=None,
    time_sources=None,
    estimated_positions=None,
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
