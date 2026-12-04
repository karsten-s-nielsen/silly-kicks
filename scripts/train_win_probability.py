"""Trainer: bundle the default WinProbabilityModel weights (TF-63, ADR-101).

Fits ``silly_kicks.win_probability.WinProbabilityModel`` on the PUBLIC StatsBomb open-data corpus and
writes the pickle-free JSON + SHA256SUMS artifact via ``model.save(...)``, plus ``metrics.json``
(``training_commit``, calibration ``ece`` / ``reliability_slope``, ``corpus_goals_per_match`` +
``model_goals_per_match`` + ``expected_goals_tol`` for the expected-goals gate, and the refit's ``acceptance``
gates) and a ``MODEL_CARD.md`` (ADR-088). Inference
imports no sklearn; sklearn is used only during the fit. v1 ships the base GLM+chain (the isotonic
layer is reserved in the model infra, spec sec. 5.1, and fit only if the base OOF ece exceeds the gate).

The expensive per-match corpus load is sharded with ``for_each`` (ADR-052): one shard per match holding
that match's win-prob action rows (the columns ``WinProbabilityModel.fit`` reads) + ``match_date`` +
``home_team_id`` + per-shot ``xg`` (for the leakage-free strength). The chronological strength rating,
the pooled fit, the GroupKFold-by-match out-of-fold calibration, and ``save`` happen in the reduce.

The strength rating is **leakage-free by DATE** (spec sec. 5.2): ``base_strength(match m, team t)`` = the
mean xG-supremacy (``xg_for - xg_against``) over team ``t``'s matches STRICTLY EARLIER than ``m``.

ADR-128 stage contract: ``refs`` (the competition set + match references, one unit) ->
``extract[match]`` (an ``ItemStage``, one shard per open-data match, fetched per unit: resume-before-
download) -> ``fit`` (one unit: strength, calibration, fit, gates, the bundle FileSet). The uniform CLI
comes from ``scripts._stages.main``; ``--run-all --out <DIR>`` is the serial parity reference and writes
the four bundle files into ``<DIR>`` (copy them into ``silly_kicks/win_probability/weights/``; ``adopt``
does this).

Usage (StatsBomb credentials UNSET so open-data mode is used):
  python -m scripts.train_win_probability --store <DIR> --run-all --out <DIR> [--all-competitions |
      --competition-id N --season-id N]
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from scripts import _open_data_stages as od
from scripts._stages import FileSet, ItemStage, Pipeline, Stage, main
from silly_kicks.win_probability import WIN_PROBABILITY_TRAINING

if TYPE_CHECKING:
    from silly_kicks.win_probability import WinProbabilityParams

#: Columns one match's shard carries -- exactly what WinProbabilityModel.fit reads (via games +
#: strength_column) plus match_date (chronology) + home_team_id + per-shot xg (strength).
_SHARD_COLUMNS = [
    "game_id",
    "action_id",
    "period_id",
    "team_id",
    "player_id",
    "time_seconds",
    "type_id",
    "result_id",
    "xg",
    "home_team_id",
    "match_date",
]


def match_shard(actions: pd.DataFrame, home_team_id: int | str, match_date: str) -> pd.DataFrame:
    """One match's win-prob action rows + constants (pure). ``action_id`` is REQUIRED by
    ``compute_win_probability`` (a WIN_PROBABILITY_KEYS column) -- omitting it is what the DGX
    validation run surfaced as a KeyError the synthetic fixtures never hit."""
    cols = [
        c
        for c in (
            "game_id",
            "action_id",
            "period_id",
            "team_id",
            "player_id",
            "time_seconds",
            "type_id",
            "result_id",
            "xg",
        )
        if c in actions.columns
    ]
    out = actions[cols].copy()
    if "player_id" not in out.columns:
        out["player_id"] = np.nan
    if "xg" not in out.columns:
        out["xg"] = np.nan
    out["home_team_id"] = home_team_id
    out["match_date"] = str(match_date)
    return out.reset_index(drop=True)[_SHARD_COLUMNS]


#: The names that tests and ``scripts/hf_jobs/headtohead.py`` read on this trainer are the library fields.
_team_final_goals = WIN_PROBABILITY_TRAINING.final_goals
chronological_strength = WIN_PROBABILITY_TRAINING.chronological_strength
_attach_strength = WIN_PROBABILITY_TRAINING.attach_strength
_games_frame = WIN_PROBABILITY_TRAINING.games_frame
metrics_from_folds = WIN_PROBABILITY_TRAINING.metrics_from_folds
#: GroupKFold's ``n_splits`` is ``min(5, n_matches)``: the ``folds`` stage has one unit per possible fold.
_N_FOLD_UNITS = WIN_PROBABILITY_TRAINING.n_fold_units


def fold_predictions(pooled: pd.DataFrame, games: pd.DataFrame, params, k: int) -> pd.DataFrame:
    """The library's fold ``k`` (1-based) out-of-fold predictions, with its progress line: each fold is a unit of the
    ``folds`` stage (refit spec 5.8b)."""
    from scripts._study_shared import print_fold

    t0 = time.monotonic()
    return WIN_PROBABILITY_TRAINING.fold_predictions(
        pooled, games, params, k, on_fold=lambda k, n: print_fold("win_probability", k, n, t0)
    )


def calibration_metrics(pooled: pd.DataFrame, games: pd.DataFrame, params) -> dict:
    """The library's out-of-fold calibration, with one progress line per fold."""
    from scripts._study_shared import print_fold

    t0 = time.monotonic()
    return WIN_PROBABILITY_TRAINING.calibration_metrics(
        pooled, games, params, on_fold=lambda k, n: print_fold("win_probability", k, n, t0)
    )


def render_model_card(metrics: dict) -> str:
    ece = float(metrics.get("ece", float("nan")))
    slope = float(metrics.get("reliability_slope", float("nan")))
    gpm = float(metrics.get("corpus_goals_per_match", float("nan")))
    eg = float(metrics.get("model_expected_goals", float("nan")))
    mgpm = float(metrics.get("model_goals_per_match", float("nan")))
    tol = metrics.get("expected_goals_tol", "?")
    n_matches = metrics.get("n_matches", "?")
    n_comp = metrics.get("n_competitions", "?")
    commit = metrics.get("training_commit", "?")
    from scripts.hf_jobs.credits import credit_region  # owner ruling 22: the StatsBomb data credit

    return f"""# In-game win-probability model -- `default` variant (TF-63, ADR-101)

**What it is.** A per-action in-game win-probability model: an interval-hazard logistic on
`(score_diff, minutes_remaining, base_strength, home, man_advantage)` feeds a forward Markov chain on
the score difference. `goal_leverage` reads the exact per-state dP(win | goal); `VAEP.rate_ximpact`
weights `VAEP_adjusted` by it. Logistic at fit, pure-numpy at serve (no runtime sklearn; the isotonic
recalibration layer is reserved and unused in this base-model v1).
Loaded via `silly_kicks.win_probability.WinProbabilityModel.bundled()`.

**Strength.** `base_strength(match, team)` = mean xG-supremacy over the team's STRICTLY-EARLIER matches
(leakage-free by date). At serve it is an injected pre-match prior (odds-derived supremacy); optional,
default even. The xG of the fit is StatsBomb's own pre-shot xG (`statsbomb_xg`); another xG passed as
`xg_column` gives the outputs under another xG distribution.

**Corpus + metrics.** {n_matches} public StatsBomb open-data matches ({n_comp} (competition, season)
releases). GroupKFold-by-match out-of-fold: ECE {ece:.3f}, reliability slope {slope:.3f}. Corpus
goals/match {gpm:.3f} (the library goal rule); model expected goals per match {mgpm:.3f}; model expected
goals of a 90-minute match of two strength-0 teams {eg:.3f}. See `metrics.json`.

**Gates.** `certify_coherence` (leverage>=0, monotone in score_diff) passes on these weights; the
expected-goals gate compares the model's expected goals per match, over each training match's own length
and its two teams' strengths, against the corpus goals per match by the goal rule (tolerance {tol});
calibration `ece<=0.10` and `|slope-1|<=0.25`. A refit passes on its own `acceptance` gates.

**Provenance.** `metrics.json` records `training_commit` ({commit}) + tree state (clean). Pickle-free
JSON + SHA256 + feature-contract probe; `load()` is fail-closed (chirality N/A -- no geometric
features). Every bundled model carries a card (ADR-088). Attribution: Paul, Klemp & Memmert (2025);
Dixon & Robinson (1998); Robberechts, Van Haaren & Davis (2019) -- see NOTICE.

{credit_region()}
"""


def _load_match(ref, ctx):
    """The shared loader, plus the match date the shard needs (resume-before-download, ADR-052 D14)."""
    return od.load_open_match(ref, ctx), ref.match_date


def _extract_work(item, ctx):
    lm, match_date = item
    # The legacy date_map came from the same sb.matches manifest the ref was built from.
    return match_shard(lm.actions, lm.home_team_id, match_date)


def _extract_reduce(results, ctx):
    from scripts._stages import combine_frames

    frames = list(results.values())  # sorted key order == the legacy sorted shard glob
    return combine_frames(frames, ids=("game_id",)) if frames else pd.DataFrame(columns=_SHARD_COLUMNS)


def _fit_inputs(ctx) -> tuple[pd.DataFrame, pd.DataFrame, WinProbabilityParams]:
    """The pooled corpus with its chronological strength, the games and the params: what every unit of the
    ``folds`` and ``fit`` stages rebuilds from the ``extract`` output, the same way."""
    from silly_kicks.win_probability import WinProbabilityParams

    pooled = ctx.upstream("extract")
    if not len(pooled):
        raise RuntimeError("no action rows collected from the corpus; nothing to fit")
    params = WinProbabilityParams.default()
    strength = chronological_strength(pooled)
    pooled = _attach_strength(pooled, strength)
    return pooled, _games_frame(pooled), params


def _fold_work(key, ctx) -> pd.DataFrame:
    pooled, games, params = _fit_inputs(ctx)
    return fold_predictions(pooled, games, params, int(key))


def _folds_reduce(results, ctx) -> pd.DataFrame:
    """The folds' predictions in fold order (the order the one-unit fit appended them)."""
    return pd.concat([results[k] for k in sorted(results, key=int)], ignore_index=True)


def _fit_work(key, ctx) -> FileSet:
    import tempfile

    from scripts._corpus_identity import open_data_identity
    from silly_kicks.win_probability import WinProbabilityModel

    pooled, games, params = _fit_inputs(ctx)
    comps = [tuple(c) for c in ctx.upstream("refs")["competitions"]]

    metrics = metrics_from_folds(pooled, ctx.upstream("folds"))
    # v1 ships the BASE GLM+chain (model._isotonic stays None -> identity serve). The metrics.json ece is
    # the HONEST base-model OOF calibration, consistent with what serves. The isotonic layer is reserved
    # in the model infra (spec sec. 5.1); if the full-corpus base OOF ece exceeds ece_max it is fit then,
    # with a proper nested-CV measurement rather than an in-sample-OOF one.
    model = WinProbabilityModel(params=params).fit(pooled, games=games, strength_column="base_strength")
    model.certify_coherence()  # fail-closed: a non-monotone fit must not be bundled

    # corpus expected-goals gate inputs
    n_matches = int(pooled["game_id"].nunique())
    corpus_goals_per_match = WIN_PROBABILITY_TRAINING.corpus_goals_per_match(pooled)
    model_expected_goals = WIN_PROBABILITY_TRAINING.model_expected_goals(model, params)
    model_goals_per_match = WIN_PROBABILITY_TRAINING.model_goals_per_match(model, pooled, games, params)
    gated = {**metrics, "corpus_goals_per_match": corpus_goals_per_match}
    gated["model_goals_per_match"] = model_goals_per_match

    prov = ctx.prov
    out = {
        **metrics,
        "corpus_goals_per_match": corpus_goals_per_match,
        "model_expected_goals": float(model_expected_goals),
        "model_goals_per_match": float(model_goals_per_match),
        "expected_goals_tol": WIN_PROBABILITY_TRAINING.expected_goals_tol,
        "acceptance": WIN_PROBABILITY_TRAINING.acceptance_gates(gated, params),  # adopt certifies a refit by these
        "n_matches": n_matches,
        "n_action_rows": len(pooled),
        "n_competitions": len(comps),
        "competitions": [list(c) for c in sorted(comps)],
        # The corpus identity verify compares with the lock (HFU spec 14.3): the listed refs.
        **open_data_identity([r["match_id"] for r in ctx.upstream("refs")["refs"]]),
        "training_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "run_tree_state": prov.get("tree_state"),
        **od.pass_fields(ctx),
    }
    # metrics.json ships INSIDE the bundle (test_bundled's calibration + expected-goals gates read it from
    # the shipped artifact).
    payload = json.dumps(out, indent=2, default=str)
    with tempfile.TemporaryDirectory() as tmp:
        wdir = Path(tmp) / "weights"
        model.save(wdir)
        files = {p.name: p.read_bytes() for p in sorted(wdir.iterdir()) if p.is_file()}
    files["metrics.json"] = payload.encode("utf-8")
    files["MODEL_CARD.md"] = render_model_card(out).encode("utf-8")
    print(payload)
    return FileSet(files)


PIPELINE = Pipeline(
    name="win_probability",
    module="scripts.train_win_probability",
    params=od.PARAMS,
    stages=(
        Stage(
            name="refs",
            units=lambda ctx: ["only"],
            work=od.refs_work,
            reduce=lambda r, ctx: r["only"],
            params=od.REFS_PARAMS,
            uses_dataset=True,
            dataset_files=lambda ctx: (),  # open data over HTTP: no dataset file
        ),
        ItemStage(
            name="extract",
            refs=od.extract_refs,
            key=lambda ref: ref.key,
            load=_load_match,
            work=_extract_work,
            needs=("refs",),
            reduce=_extract_reduce,
            declare=lambda p: {"model": "WinProbabilityModel", "cols": list(_SHARD_COLUMNS)},
            cross_commit_version="win-probability-shard-1",
            uses_dataset=True,
            max_failures=None,  # legacy for_each recorded failures and fit over the rest
        ),
        Stage(
            name="folds",
            units=lambda ctx: [str(k) for k in range(1, _N_FOLD_UNITS + 1)],
            work=_fold_work,
            needs=("extract",),
            reduce=_folds_reduce,
        ),
        Stage(
            name="fit",
            units=lambda ctx: ["only"],
            work=_fit_work,
            needs=("refs", "extract", "folds"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="fit",
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
