"""Oracle reference (refit spec 5.8b and 9): the win-probability fit as one unit, before the split into fold units
(``calibration_metrics`` ran the five GroupKFold folds in the fit unit). Source: scripts/train_win_probability.py on
this branch before the split (main 6eee84ce plus this cycle's goal-rule and shoot-out changes, which the fit reads through
the helpers imported below), copied verbatim; only the two names (and the one call between them) differ, and ``_actual_win`` is imported from
its 4.149.0 home in the library. The metrics block carries main 6771c1d1's change of ``_fit_work`` (4.150.0:
``model_goals_per_match``, the library's ``expected_goals_tol`` and the ``acceptance`` gates). Test-only:
tests/oracles/test_win_probability_fit_split_oracle.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import _open_data_stages as od
from scripts._stages import FileSet
from scripts.train_win_probability import (
    _attach_strength,
    _games_frame,
    _team_final_goals,
    chronological_strength,
    render_model_card,
)
from silly_kicks.win_probability._training import _actual_win  # 4.149.0 moved it from the trainer into the library


def calibration_metrics_reference(pooled: pd.DataFrame, games: pd.DataFrame, params) -> dict:
    """GroupKFold-by-match OOF calibration of the served per-action p_win vs the match win-indicator.

    Returns ece, reliability_slope (OLS of win-indicator on p_win), brier, n_oof. base_strength is a
    pre-match feature (leakage-free by DATE), so it is the SAME column in every fold -- only the GLM is
    refit per fold.
    """
    from sklearn.model_selection import GroupKFold

    from silly_kicks._calibration_metrics import ece
    from silly_kicks.win_probability import WinProbabilityModel, compute_win_probability

    win = _actual_win(pooled)
    game_ids = pd.unique(pooled["game_id"])
    groups = pooled["game_id"].to_numpy()
    n_splits = min(5, len(game_ids))
    if n_splits < 2:
        return {"ece": float("nan"), "reliability_slope": float("nan"), "brier": float("nan"), "n_oof": 0}

    from scripts._study_shared import print_fold

    preds: list[float] = []
    targets: list[float] = []
    gkf = GroupKFold(n_splits=n_splits)
    idx = np.arange(len(pooled))
    t0 = time.monotonic()
    for k, (tr, te) in enumerate(gkf.split(idx, groups=groups), start=1):
        train_games = set(pd.unique(pooled.iloc[tr]["game_id"]))
        tr_pool = pooled[pooled["game_id"].isin(train_games)]
        m = WinProbabilityModel(params=params).fit(tr_pool, games=games, strength_column="base_strength")
        te_games = set(pd.unique(pooled.iloc[te]["game_id"]))
        te_pool = pooled[pooled["game_id"].isin(te_games)]
        samples, _ = compute_win_probability(te_pool, model=m, games=games, strength_column="base_strength")
        s = samples.dropna(subset=["p_win"])
        for gid, t, pw in zip(s["game_id"], s["team_id"], s["p_win"], strict=False):
            preds.append(float(pw))
            targets.append(win.get((gid, t), 0.0))
        print_fold("win_probability", k, n_splits, t0)

    p = np.asarray(preds)
    y = np.asarray(targets)
    if not len(p):
        return {"ece": float("nan"), "reliability_slope": float("nan"), "brier": float("nan"), "n_oof": 0}
    slope = float(np.polyfit(p, y, 1)[0]) if np.std(p) > 1e-9 else float("nan")
    return {"ece": float(ece(y, p)), "reliability_slope": slope, "brier": float(np.mean((p - y) ** 2)), "n_oof": len(p)}


def fit_work_reference(key, ctx) -> FileSet:
    import tempfile

    from scripts._corpus_identity import open_data_identity
    from silly_kicks.win_probability import WinProbabilityModel, WinProbabilityParams

    pooled = ctx.upstream("extract")
    if not len(pooled):
        raise RuntimeError("no action rows collected from the corpus; nothing to fit")
    comps = [tuple(c) for c in ctx.upstream("refs")["competitions"]]
    params = WinProbabilityParams.default()

    strength = chronological_strength(pooled)
    pooled = _attach_strength(pooled, strength)
    games = _games_frame(pooled)

    metrics = calibration_metrics_reference(pooled, games, params)
    # v1 ships the BASE GLM+chain (model._isotonic stays None -> identity serve). The metrics.json ece is
    # the HONEST base-model OOF calibration, consistent with what serves. The isotonic layer is reserved
    # in the model infra (spec sec. 5.1); if the full-corpus base OOF ece exceeds ece_max it is fit then,
    # with a proper nested-CV measurement rather than an in-sample-OOF one.
    model = WinProbabilityModel(params=params).fit(pooled, games=games, strength_column="base_strength")
    model.certify_coherence()  # fail-closed: a non-monotone fit must not be bundled

    # corpus expected-goals gate inputs
    n_matches = int(pooled["game_id"].nunique())
    total_goals = sum(sum(_team_final_goals(g).values()) for _, g in pooled.groupby("game_id", sort=False))
    corpus_goals_per_match = total_goals / n_matches if n_matches else float("nan")
    from silly_kicks.win_probability._chain import expected_total_goals

    n_int = params.regulation_minutes // params.interval_minutes

    def hz_home(d, mm):
        return model._hazard(score_diff=d, minutes_remaining=mm, base_strength=0.0, home=True, man_advantage=0)

    def hz_away(d, mm):
        return model._hazard(score_diff=-d, minutes_remaining=mm, base_strength=0.0, home=False, man_advantage=0)

    model_expected_goals = expected_total_goals(hz_home, hz_away, n_intervals=n_int, K=params.lattice_pad)
    from silly_kicks.win_probability._training import WIN_PROBABILITY_TRAINING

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
