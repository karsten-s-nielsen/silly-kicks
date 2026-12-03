"""The public training interface of the match-outcome dependence (``MATCH_OUTCOME_DEPENDENCE_TRAINING``).

The trainer script (``scripts/train_match_outcome_dependence.py``) keeps the stages, the shard format and the bundle
files. It reads from one ``MatchOutcomeDependenceTraining`` the per-match scorelines, the 1-D MLE of the
Dixon-Coles rho (the realized scoreline under the tau(rho)-corrected Poisson-binomial joint) and the acceptance gates
of a refit (ADR-130). The scorelines read the library goal rule over the match rows (a shoot-out is no part of it).

Team keys are canonical (ADR-019): a team spelled two ways (366 and ``"366"``) is one team, so its match is kept.
scipy loads only inside the fit.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from silly_kicks.id_compat import ids_match
from silly_kicks.spadl._goals import in_match_mask, match_goal_counts

_SHOT_NAMES = ("shot", "shot_penalty", "shot_freekick")


def _nll(rho: float, matches: Sequence[tuple]) -> float:
    """Negative log-likelihood of realized scorelines under the tau(rho)-corrected PB joint."""
    from silly_kicks.match_outcome import apply_dependence, goal_count_pmf

    total = 0.0
    for home_xgs, away_xgs, hg, ag in matches:
        joint = apply_dependence(goal_count_pmf(home_xgs), goal_count_pmf(away_xgs), rho=float(rho))
        p = joint[hg, ag] if hg < joint.shape[0] and ag < joint.shape[1] else 0.0
        total -= float(np.log(max(p, 1e-12)))
    return total


#: The rho resolution of the bounded fit, passed to the optimizer so that the fit check reads the same number.
_FIT_XATOL = 1e-5
#: The fit check probes the likelihood this far to each side of the fresh rho: a fit within its tolerance of the
#: optimum passes, a fit farther from it fails.
_OPTIMUM_PROBE = 2 * _FIT_XATOL
#: The relative rounding noise of the likelihood: a drop at a neighbour must exceed it to count.
_NLL_NOISE_RTOL = 1e-12
#: A fit within this distance of a bound is stuck at the bound.
_BOUND_MARGIN = 1e-3
#: The folds of the out-of-fold likelihood the acceptance detail reports (information only, not a gate).
_ACCEPTANCE_FOLDS = 5


def _fit_rho(matches: Sequence[tuple], *, bounds: tuple[float, float] = (-0.5, 0.5)) -> float:
    """MLE of the Dixon-Coles rho over ``(home_xgs, away_xgs, home_goals, away_goals)`` tuples."""
    from scipy.optimize import minimize_scalar  # scipy is fit-time only (never at serve)

    res = minimize_scalar(lambda r: _nll(r, matches), bounds=bounds, method="bounded", options={"xatol": _FIT_XATOL})
    return float(res.x)


def _acceptance_gates(
    matches: Sequence[tuple],
    *,
    fresh_rho: float,
    committed_rho: float,
    bounds: tuple[float, float] = (-0.5, 0.5),
    folds: int = _ACCEPTANCE_FOLDS,
) -> tuple[dict[str, bool], dict[str, float]]:
    """The acceptance gates of a refit (ADR-130: the fresh rho replaces the committed one on purpose).

    ``rho_inside_bounds``: the fresh rho is not stuck at a bound of the bounded fit.
    ``fit_reaches_the_likelihood_optimum`` ("Check optimum directly"): the negative log-likelihood does not drop,
    beyond its rounding noise, when rho moves ``_OPTIMUM_PROBE`` to either side inside the bounds. It tests the optimum
    directly, reads no committed rho and cannot fail on a change of the data.

    The detail reports, as information only: the likelihood at the fresh rho, at the committed rho and under
    independence (rho 0), the largest drop at a neighbour, and the out-of-fold likelihood (each round-robin fold scored
    with the rho fitted on the other folds).
    """
    lo, hi = bounds
    nll_fresh = _nll(fresh_rho, matches)
    neighbours = [r for r in (fresh_rho - _OPTIMUM_PROBE, fresh_rho + _OPTIMUM_PROBE) if lo <= r <= hi]
    drop = max((nll_fresh - _nll(r, matches) for r in neighbours), default=0.0)
    oof = 0.0
    for k in range(folds):
        train = [m for i, m in enumerate(matches) if i % folds != k]
        test = [m for i, m in enumerate(matches) if i % folds == k]
        if train and test:
            oof += _nll(_fit_rho(train, bounds=bounds), test)
    gates = {
        "rho_inside_bounds": bool(lo + _BOUND_MARGIN < fresh_rho < hi - _BOUND_MARGIN),
        "fit_reaches_the_likelihood_optimum": bool(drop <= _NLL_NOISE_RTOL * max(1.0, abs(nll_fresh))),
    }
    detail = {
        "nll_fresh": nll_fresh,
        "nll_drop_at_neighbours": drop,
        "nll_committed": _nll(committed_rho, matches) if np.isfinite(committed_rho) else float("nan"),
        "nll_rho_zero": _nll(0.0, matches),
        "oof_nll_fresh": oof,
        "committed_rho": float(committed_rho),
    }
    return gates, detail


def _match_scorelines(actions: pd.DataFrame, xg_column: str) -> list[tuple]:
    """Per-match ``(home_xgs, away_xgs, home_goals, away_goals)`` from SPADL actions with injected xg.

    A match with other than two teams is left out. The first team in row order is the home side. The goals are the
    library rule over the match rows, and the xgs are the match rows' shots (a shoot-out is no part of the match).
    """
    from silly_kicks.spadl import config as spadlconfig

    shot_ids = [spadlconfig.actiontype_id[n] for n in _SHOT_NAMES]
    out: list[tuple] = []
    for _gid, ga in actions.groupby("game_id", sort=False):
        goals = match_goal_counts(ga)  # one entry per team (ADR-019), in row order
        if len(goals) != 2:
            continue
        rows = ga.loc[in_match_mask(ga)]  # no shoot-out shot
        per = []
        for t, n in goals.items():
            ta = rows.loc[ids_match(rows["team_id"], t).to_numpy()]
            xgs = ta.loc[ta["type_id"].isin(shot_ids), xg_column].dropna().to_numpy(dtype="float64")
            per.append((xgs, n))
        out.append((per[0][0], per[1][0], per[0][1], per[1][1]))
    return out


@dataclass(frozen=True)
class MatchOutcomeDependenceTraining:
    """What the match-outcome dependence trainer reads from the library (the cycle 4 form: one record).

    Every callable field is a module-level function, so an instance pickles. ``fit_xatol`` is the rho resolution
    ``fit_rho`` passes to the optimizer; ``acceptance_gates(matches, *, fresh_rho, committed_rho)`` returns the gates of
    a refit and their detail.

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.match_outcome import MATCH_OUTCOME_DEPENDENCE_TRAINING
    >>> MATCH_OUTCOME_DEPENDENCE_TRAINING.name
    'match_outcome_dependence'
    >>> a = pd.DataFrame({"game_id": 1, "team_id": [10, "10", 20], "type_id": 11, "result_id": [1, 1, 0],
    ...                   "xg": [0.5, 0.25, 0.25]})
    >>> out = MATCH_OUTCOME_DEPENDENCE_TRAINING.match_scorelines(a, "xg")
    >>> [(h.tolist(), w.tolist(), hg, ag) for h, w, hg, ag in out]
    [([0.5, 0.25], [0.25], 2, 0)]
    """

    name: str
    match_scorelines: Callable[[pd.DataFrame, str], list[tuple]]
    fit_rho: Callable[..., float]
    fit_xatol: float
    acceptance_gates: Callable[..., tuple[dict[str, bool], dict[str, float]]]


MATCH_OUTCOME_DEPENDENCE_TRAINING = MatchOutcomeDependenceTraining(
    name="match_outcome_dependence",
    match_scorelines=_match_scorelines,
    fit_rho=_fit_rho,
    fit_xatol=_FIT_XATOL,
    acceptance_gates=_acceptance_gates,
)
