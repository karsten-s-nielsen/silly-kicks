"""The public training interface of the win-probability model (``WIN_PROBABILITY_TRAINING``).

The trainer script (``scripts/train_win_probability.py``) keeps the stages, the shard format, the bundle files and the
model card. It reads from one ``WinProbabilityTraining`` the leakage-free strength, the strength attach, the games
frame, the per-match goal count, the out-of-fold calibration, the model's expected goals and the corpus goal rate.

Team keys are canonical inside (ADR-019): a team spelled two ways (366 and ``"366"``) is one team. The returned dicts
keep raw keys: the goal count has one entry per team, under its first spelling; the per-row lookup dicts have one entry
per spelling that occurs, all with the team's value. sklearn loads only inside the calibration.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from silly_kicks.id_compat import canonical_id_series, ids_match, same_id
from silly_kicks.spadl._goals import in_match_mask, match_goal_counts

from . import _model as wmodel

_SHOT_IDS = [spadlconfig.actiontype_id[n] for n in ("shot", "shot_penalty", "shot_freekick")]
#: GroupKFold's ``n_splits`` is ``min(5, n_matches)``: the trainer's ``folds`` stage has one unit per possible fold.
_N_FOLD_UNITS = 5
_NAN_METRICS = {"ece": float("nan"), "reliability_slope": float("nan"), "brier": float("nan"), "n_oof": 0}


def _model_class() -> type:
    """``WinProbabilityModel`` as ``_model`` holds it at call time (a patch of the attribute reaches it)."""
    return wmodel.WinProbabilityModel


def _final_goals(g: pd.DataFrame) -> dict:
    """Final goal count per team of one match: the library goal rule over the match rows (ADR-018, ADR-138).

    One entry per team, under its first spelling (ADR-019); a shoot-out goal is no goal of the match, and a goal
    on a row with no team counts for no team (owner ruling 134: 4.149.0 kept it under a missing-team key, so a drawn
    match had two winners).
    """
    return match_goal_counts(g)


def _chronological_strength(pooled: pd.DataFrame) -> dict:
    """{(game_id, team_id): base_strength} = mean xG-supremacy over the team's STRICTLY-EARLIER matches.

    Leakage-free by match_date (spec sec. 5.2): a match's strength uses only prior matches. Ties on date keep
    insertion order. The running mean is keyed by the canonical team (ADR-019); each spelling of a team in a match
    gets the team's strength.
    """
    per = []
    for gid, g in pooled.groupby("game_id", sort=False):
        spellings: dict = {}
        for raw, key in zip(g["team_id"].to_numpy(), canonical_id_series(g["team_id"]).to_numpy(), strict=True):
            if isinstance(key, str) and raw not in spellings.setdefault(key, []):
                spellings[key].append(raw)
        teams = list(spellings)
        date = str(g["match_date"].iloc[0])
        shots = g[g["type_id"].isin(_SHOT_IDS).to_numpy() & in_match_mask(g)]  # no shoot-out shot
        xg_for = {t: float(shots[ids_match(shots["team_id"], t).to_numpy()]["xg"].fillna(0.0).sum()) for t in teams}
        for t in teams:
            opp = [x for x in teams if not same_id(x, t)]
            xa = xg_for.get(opp[0], 0.0) if len(opp) == 1 else 0.0
            per.append(
                {
                    "game_id": gid,
                    "team": t,
                    "spellings": spellings[t],
                    "date": date,
                    "supremacy": xg_for.get(t, 0.0) - xa,
                }
            )
    df = pd.DataFrame(per).sort_values(["date", "game_id"], kind="stable").reset_index(drop=True)
    out: dict = {}
    running: dict = {}  # canonical team -> [sum, n] over strictly-earlier matches
    gi, ti, spi, si = (df.columns.get_loc(c) for c in ("game_id", "team", "spellings", "supremacy"))
    for _date, block in df.groupby("date", sort=True):
        rows = block.to_numpy()  # the array block.iterrows() reads, so the same values; no Series per row
        for r in rows:
            s, n = running.get(r[ti], (0.0, 0))
            for raw in r[spi]:
                out[(r[gi], raw)] = s / n if n else 0.0
        for r in rows:
            s, n = running.get(r[ti], (0.0, 0))
            running[r[ti]] = (s + float(r[si]), n + 1)
    return out


def _actual_win(pooled: pd.DataFrame) -> dict:
    """{(game_id, team_id): 1.0 if the team won the match else 0.0}, one entry per spelling of a team."""
    out: dict = {}
    for gid, g in pooled.groupby("game_id", sort=False):
        goals = _final_goals(g)
        teams = list(goals)
        won = {}
        for t in teams:
            opp = [x for x in teams if not same_id(x, t)]
            og = goals.get(opp[0], 0) if len(opp) == 1 else 0
            won[t] = 1.0 if goals[t] > og else 0.0
            out[(gid, t)] = won[t]
        for raw in pd.unique(g["team_id"].dropna()):
            t = next((x for x in teams if same_id(x, raw)), None)
            if t is not None:
                out.setdefault((gid, raw), won[t])
    return out


def _attach_strength(pooled: pd.DataFrame, strength: dict) -> pd.DataFrame:
    out = pooled.copy()
    out["base_strength"] = [strength.get((gid, t), 0.0) for gid, t in zip(out["game_id"], out["team_id"], strict=False)]
    return out


def _games_frame(pooled: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"game_id": gid, "home_team_id": g["home_team_id"].iloc[0]} for gid, g in pooled.groupby("game_id", sort=False)
    ]
    return pd.DataFrame(rows)


def _n_splits(pooled: pd.DataFrame) -> int:
    return min(_N_FOLD_UNITS, len(pd.unique(pooled["game_id"])))


def _fold_predictions(pooled: pd.DataFrame, games: pd.DataFrame, params, k: int, *, on_fold=None) -> pd.DataFrame:
    """Fold ``k``'s (1-based) out-of-fold ``pred`` (the served p_win) and ``target`` (the match win-indicator), in
    sample order; empty when the corpus has fewer than ``k`` folds (or fewer than 2).

    base_strength is a pre-match feature (leakage-free by DATE), so it is the SAME column in every fold -- only the GLM
    is refit per fold. The folds are independent given ``pooled`` and ``games``, so the trainer runs each as its own
    unit of the ``folds`` stage (refit spec 5.8b). ``on_fold(k, n)`` is called once, after the fold is scored.
    """
    from sklearn.model_selection import GroupKFold

    from silly_kicks.win_probability import WinProbabilityModel, compute_win_probability

    preds: list[float] = []
    targets: list[float] = []
    n_splits = _n_splits(pooled)
    if n_splits >= 2 and k <= n_splits:
        win = _actual_win(pooled)
        groups = pooled["game_id"].to_numpy()
        gkf = GroupKFold(n_splits=n_splits)
        idx = np.arange(len(pooled))
        tr, te = list(gkf.split(idx, groups=groups))[k - 1]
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
        if on_fold is not None:
            on_fold(k, n_splits)
    return pd.DataFrame({"pred": np.asarray(preds, dtype=np.float64), "target": np.asarray(targets, dtype=np.float64)})


def _metrics_from_folds(pooled: pd.DataFrame, folds: pd.DataFrame) -> dict:
    """ece, reliability_slope (OLS of win-indicator on p_win), brier, n_oof from the folds' predictions in fold order
    (the trainer's ``folds`` stage output)."""
    from silly_kicks._calibration_metrics import ece

    if _n_splits(pooled) < 2:
        return dict(_NAN_METRICS)
    p = folds["pred"].to_numpy(dtype=np.float64)
    y = folds["target"].to_numpy(dtype=np.float64)
    if not len(p):
        return dict(_NAN_METRICS)
    slope = float(np.polyfit(p, y, 1)[0]) if np.std(p) > 1e-9 else float("nan")
    return {"ece": float(ece(y, p)), "reliability_slope": slope, "brier": float(np.mean((p - y) ** 2)), "n_oof": len(p)}


def _calibration_metrics(pooled: pd.DataFrame, games: pd.DataFrame, params, *, on_fold=None) -> dict:
    """GroupKFold-by-match OOF calibration of the served per-action p_win vs the match win-indicator, in one process:
    every fold of `_fold_predictions` in fold order, then `_metrics_from_folds` (the trainer runs the folds as its
    ``folds`` stage's units). ``on_fold(k, n)`` is called once per fold."""
    folds = [_fold_predictions(pooled, games, params, k, on_fold=on_fold) for k in range(1, _N_FOLD_UNITS + 1)]
    return _metrics_from_folds(pooled, pd.concat(folds, ignore_index=True))


def _model_expected_goals(model, params) -> float:
    """The model's expected total goals of a regulation match between two strength-0 teams (the sec. 9.1 gate)."""
    from ._chain import expected_total_goals

    n_int = params.regulation_minutes // params.interval_minutes

    def hz_home(d, mm):
        return model._hazard(score_diff=d, minutes_remaining=mm, base_strength=0.0, home=True, man_advantage=0)

    def hz_away(d, mm):
        return model._hazard(score_diff=-d, minutes_remaining=mm, base_strength=0.0, home=False, man_advantage=0)

    return float(expected_total_goals(hz_home, hz_away, n_intervals=n_int, K=params.lattice_pad))


def _model_goals_per_match(model, actions, games, params, *, strength_column: str = "base_strength") -> float:
    """The model's expected goals per match, like with like (ADR-101): the mean over the training matches of the chain
    from 0-0 over each match's own intervals (the minutes left as the fit's rows hold them), each team's own strength,
    man advantage 0. The acceptance gate compares it with the corpus goals per match."""
    from ._chain import _diffs_axis, expected_total_goals_grid
    from ._model import _HAZARD_FEATURES, _build_interval_training

    x, _, groups = _build_interval_training(actions, games, strength_column, params)
    left, strength, home = (_HAZARD_FEATURES.index(f) for f in ("minutes_remaining", "base_strength", "home"))
    diffs = _diffs_axis(params.lattice_pad)
    totals = []
    for pos in pd.DataFrame({"g": groups}).groupby("g", sort=False).indices.values():
        a, b = x[pos][0::2], x[pos][1::2]  # the builder's two rows per interval: the first team's, then the other's
        home_a, home_b = a[0, home] == 1.0, b[0, home] == 1.0
        pa = model._hazard_grid(diffs, a[:, left], base_strength=a[0, strength], home=home_a, man_advantage=0.0)
        pb = model._hazard_grid(-diffs, b[:, left], base_strength=b[0, strength], home=home_b, man_advantage=0.0)
        totals.append(expected_total_goals_grid(pa, pb, K=params.lattice_pad))
    return float(np.mean(totals)) if totals else float("nan")


#: The tolerance of the expected-goals gate: the model's expected goals per match against the corpus goals per match.
_EXPECTED_GOALS_TOL = 0.1


def _acceptance_gates(metrics: dict, params) -> dict[str, bool]:
    """The acceptance gates of a refit (ADR-130), the model card's three criteria: ``ece <= ece_max``,
    ``|reliability_slope - 1| <= slope_tol``, and the model's expected goals per match within ``expected_goals_tol`` of
    the corpus goals per match. A missing value fails its gate."""
    gap = abs(float(metrics["model_goals_per_match"]) - float(metrics["corpus_goals_per_match"]))
    return {
        "ece_within_max": bool(float(metrics["ece"]) <= params.ece_max),
        "slope_within_tol": bool(abs(float(metrics["reliability_slope"]) - 1.0) <= params.slope_tol),
        "goals_per_match_within_tol": bool(gap <= _EXPECTED_GOALS_TOL),
    }


def _corpus_goals_per_match(pooled: pd.DataFrame) -> float:
    """The corpus goal rate: the sum of each match's goal count over the matches, per match (each team once)."""
    n_matches = int(pooled["game_id"].nunique())
    total_goals = sum(sum(_final_goals(g).values()) for _, g in pooled.groupby("game_id", sort=False))
    return total_goals / n_matches if n_matches else float("nan")


@dataclass(frozen=True)
class WinProbabilityTraining:
    """What the win-probability trainer reads from the library (the cycle 4 form: one record, module-level fields).

    Every callable field is a module-level function, so an instance pickles. ``model_class`` resolves when called.
    ``calibration_metrics`` takes ``on_fold(k, n)``, called once per fold (the trainer prints a progress line). The
    same calibration split for a pipeline: ``fold_predictions`` scores one of the ``n_fold_units`` folds (it takes the
    same ``on_fold``), and ``metrics_from_folds`` reads the folds' predictions in fold order.
    ``calibration_metrics`` takes ``on_fold(k, n)``, called once per fold (the trainer prints a progress line).
    ``acceptance_gates(metrics, params)`` returns the gates of a refit; ``expected_goals_tol`` is its expected-goals
    tolerance, which the trainer writes to ``metrics.json``.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.win_probability import WIN_PROBABILITY_TRAINING
    >>> WIN_PROBABILITY_TRAINING.name
    'win_probability'
    >>> g = pd.DataFrame({"team_id": [366, "366", 512], "type_id": 11, "result_id": 1})
    >>> WIN_PROBABILITY_TRAINING.final_goals(g)
    {366: 2, 512: 1}
    """

    name: str
    model_class: Callable[[], type]
    chronological_strength: Callable[[pd.DataFrame], dict]
    attach_strength: Callable[[pd.DataFrame, dict], pd.DataFrame]
    games_frame: Callable[[pd.DataFrame], pd.DataFrame]
    final_goals: Callable[[pd.DataFrame], dict]
    calibration_metrics: Callable[..., dict]
    n_fold_units: int
    fold_predictions: Callable[..., pd.DataFrame]
    metrics_from_folds: Callable[[pd.DataFrame, pd.DataFrame], dict]
    model_expected_goals: Callable[..., float]
    corpus_goals_per_match: Callable[[pd.DataFrame], float]
    model_goals_per_match: Callable[..., float]
    acceptance_gates: Callable[[dict, object], dict[str, bool]]
    expected_goals_tol: float


WIN_PROBABILITY_TRAINING = WinProbabilityTraining(
    name="win_probability",
    model_class=_model_class,
    chronological_strength=_chronological_strength,
    attach_strength=_attach_strength,
    games_frame=_games_frame,
    final_goals=_final_goals,
    calibration_metrics=_calibration_metrics,
    n_fold_units=_N_FOLD_UNITS,
    fold_predictions=_fold_predictions,
    metrics_from_folds=_metrics_from_folds,
    model_expected_goals=_model_expected_goals,
    corpus_goals_per_match=_corpus_goals_per_match,
    model_goals_per_match=_model_goals_per_match,
    acceptance_gates=_acceptance_gates,
    expected_goals_tol=_EXPECTED_GOALS_TOL,
)
