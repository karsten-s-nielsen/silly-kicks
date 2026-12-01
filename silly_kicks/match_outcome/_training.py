"""The public training interface of the match-outcome dependence (``MATCH_OUTCOME_DEPENDENCE_TRAINING``).

The trainer script (``scripts/train_match_outcome_dependence.py``) keeps the stages, the shard format and the bundle
files. It reads from one ``MatchOutcomeDependenceTraining`` the per-match scorelines and the 1-D MLE of the
Dixon-Coles rho (the realized scoreline under the tau(rho)-corrected Poisson-binomial joint).

Team keys are canonical (ADR-019): a team spelled two ways (366 and ``"366"``) is one team, so its match is kept.
scipy loads only inside the fit.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from silly_kicks.id_compat import canonical_id_series, ids_match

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


def _fit_rho(matches: Sequence[tuple], *, bounds: tuple[float, float] = (-0.5, 0.5)) -> float:
    """MLE of the Dixon-Coles rho over ``(home_xgs, away_xgs, home_goals, away_goals)`` tuples."""
    from scipy.optimize import minimize_scalar  # scipy is fit-time only (never at serve)

    res = minimize_scalar(lambda r: _nll(r, matches), bounds=bounds, method="bounded")
    return float(res.x)


def _match_scorelines(actions: pd.DataFrame, xg_column: str) -> list[tuple]:
    """Per-match ``(home_xgs, away_xgs, home_goals, away_goals)`` from SPADL actions with injected xg.

    A match with other than two teams is left out. The first team in row order is the home side.
    """
    from silly_kicks.spadl import config as spadlconfig

    shot_ids = [spadlconfig.actiontype_id[n] for n in _SHOT_NAMES]
    success = spadlconfig.result_id["success"]
    owngoal = spadlconfig.result_id["owngoal"]
    out: list[tuple] = []
    for _gid, ga in actions.groupby("game_id", sort=False):
        teams = list(pd.unique(canonical_id_series(ga["team_id"]).dropna()))
        if len(teams) != 2:
            continue
        per = []
        for t in teams:
            mine = ids_match(ga["team_id"], t).to_numpy()
            ta = ga[mine]
            oa = ga[~mine]  # every other row, a missing team included, as before
            xgs = ta.loc[ta["type_id"].isin(shot_ids), xg_column].dropna().to_numpy(dtype="float64")
            goals = int(((ta["type_id"].isin(shot_ids)) & (ta["result_id"] == success)).sum())
            goals += int((oa["result_id"] == owngoal).sum())  # opponent own goal credits this team
            per.append((xgs, goals))
        out.append((per[0][0], per[1][0], per[0][1], per[1][1]))
    return out


@dataclass(frozen=True)
class MatchOutcomeDependenceTraining:
    """What the match-outcome dependence trainer reads from the library (the cycle 4 form: one record).

    Every callable field is a module-level function, so an instance pickles.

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


MATCH_OUTCOME_DEPENDENCE_TRAINING = MatchOutcomeDependenceTraining(
    name="match_outcome_dependence",
    match_scorelines=_match_scorelines,
    fit_rho=_fit_rho,
)
