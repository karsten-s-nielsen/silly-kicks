"""Implements the formula of the VAEP framework."""

from collections.abc import Callable

import numpy as np
import pandas as pd

from silly_kicks._missing import agreed, time_range
from silly_kicks.spadl._goals import goal_mask, owngoal_mask
from silly_kicks.typed_ids import require_typed_ids


def _prev(x: pd.Series) -> pd.Series:
    prev_x = x.shift(1)
    prev_x[:1] = x.values[0]
    return prev_x  # type: ignore[reportReturnType]


_SAMEPHASE_NB: int = 10  # number of subsequent actions considered same phase
_PENALTY_SCORING_PROB: float = 0.792453  # empirical penalty conversion rate
_CORNER_SCORING_PROB: float = 0.046500  # empirical corner scoring rate


def _by_place(actions: pd.DataFrame, scores: pd.Series, concedes: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """The two probabilities of the action in the same place, and if the team is the one of the row before. That is
    missing where one of the two teams is missing (ADR-003)."""
    team = require_typed_ids("the VAEP formula", actions)["team_id"]
    scores, concedes = scores.set_axis(actions.index), concedes.set_axis(actions.index)
    before = _prev(team)
    return scores, concedes, (before == team).astype("boolean").mask(before.isna() | team.isna())


def _in_each_gap(values: Callable[..., pd.Series], actions: pd.DataFrame, *given: pd.Series) -> pd.Series:
    """``values(actions, *given, too_long)``, where ``too_long`` says which rows have their previous action more than
    ``_SAMEPHASE_NB`` seconds before them.

    A row with no time, and the row after it, have a shortest and a longest gap: their value stays where the two give
    the same one, and else it is missing. So is that of a row with no time and no period (ADR-141)."""
    first, last = time_range(actions)
    before, until = (_prev(pd.Series(ends)).to_numpy() for ends in (first, last))
    shortest = np.maximum(0, np.maximum(first - until, before - last))
    out = values(actions, *given, shortest > _SAMEPHASE_NB)
    if first is last:
        return out
    longest = np.maximum(last - before, until - first)
    longest[0] = 0  # the first row has no row before it
    return agreed(out, values(actions, *given, longest > _SAMEPHASE_NB)).mask(np.isnan(first))


def offensive_value(actions: pd.DataFrame, scores: pd.Series, concedes: pd.Series) -> pd.Series:
    r"""Compute the offensive value of each action.

    VAEP defines the *offensive value* of an action as the change in scoring
    probability before and after the action.

    .. math::

      \Delta P_{score}(a_{i}, t) = P^{k}_{score}(S_i, t) - P^{k}_{score}(S_{i-1}, t)

    where :math:`P_{score}(S_i, t)` is the probability that team :math:`t`
    which possesses the ball in state :math:`S_i` will score in the next 10
    actions.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL action.
    scores : pd.Series
        The probability of scoring from the state of each action, in the order of ``actions``. No row label is read.
    concedes : pd.Series
        The probability of conceding from the state of each action, in the order of ``actions``. No row label is read.

    Returns
    -------
    pd.Series
        The offensive value of each action. It is NaN where the action or the previous one has no time and the gap
        between them, more than 10 seconds or not, is open and changes the value (ADR-141), or where
        one of the two has no team and the value reads the previous one (ADR-003).

    Examples
    --------
    Compute the offensive component of VAEP from estimated probabilities::

        from silly_kicks.spadl import add_names
        from silly_kicks.vaep.formula import offensive_value

        actions_with_names = add_names(actions)
        # p_scores, p_concedes: pd.Series, one row per action, e.g. from
        # VAEP._estimate_probabilities or any binary classifier of choice.
        ov = offensive_value(actions_with_names, p_scores, p_concedes)
        # Returns a pd.Series of per-action offensive values.
    """
    return _in_each_gap(_offensive_value, actions, *_by_place(actions, scores, concedes))


def _offensive_value(
    actions: pd.DataFrame, scores: pd.Series, concedes: pd.Series, sameteam: pd.Series, too_long: np.ndarray
) -> pd.Series:
    prev_scores = (_prev(scores) * sameteam + _prev(concedes) * (~sameteam)).astype(float)

    # if the previous action was too long ago, the odds of scoring are now 0
    prev_scores[too_long] = 0.0

    # if the previous action was a goal (the library rule, own goals included), the odds of scoring are now 0
    prevgoal_idx = _prev(goal_mask(actions) | owngoal_mask(actions)).astype(bool)
    prev_scores[prevgoal_idx] = 0.0

    # fixed odds of scoring when penalty
    penalty_idx = actions.type_name == "shot_penalty"
    prev_scores[penalty_idx] = _PENALTY_SCORING_PROB

    # fixed odds of scoring when corner
    corner_idx = actions.type_name.isin(["corner_crossed", "corner_short"])
    prev_scores[corner_idx] = _CORNER_SCORING_PROB

    return scores - prev_scores


def defensive_value(actions: pd.DataFrame, scores: pd.Series, concedes: pd.Series) -> pd.Series:
    r"""Compute the defensive value of each action.

    VAEP defines the *defensive value* of an action as the change in conceding
    probability.

    .. math::

      \Delta P_{concede}(a_{i}, t) = P^{k}_{concede}(S_i, t) - P^{k}_{concede}(S_{i-1}, t)

    where :math:`P_{concede}(S_i, t)` is the probability that team :math:`t`
    which possesses the ball in state :math:`S_i` will concede in the next 10
    actions.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL action.
    scores : pd.Series
        The probability of scoring from the state of each action, in the order of ``actions``. No row label is read.
    concedes : pd.Series
        The probability of conceding from the state of each action, in the order of ``actions``. No row label is read.

    Returns
    -------
    pd.Series
        The defensive value of each action. It is NaN where the action or the previous one has no time and the gap
        between them, more than 10 seconds or not, is open and changes the value (ADR-141), or where
        one of the two has no team and the value reads the previous one (ADR-003).

    Examples
    --------
    Compute the defensive component of VAEP from estimated probabilities::

        from silly_kicks.spadl import add_names
        from silly_kicks.vaep.formula import defensive_value

        actions_with_names = add_names(actions)
        dv = defensive_value(actions_with_names, p_scores, p_concedes)
        # Returns a pd.Series of per-action defensive values (sign convention:
        # a successful defensive action that lowers conceding probability is
        # positive).
    """
    return _in_each_gap(_defensive_value, actions, *_by_place(actions, scores, concedes))


def _defensive_value(
    actions: pd.DataFrame, scores: pd.Series, concedes: pd.Series, sameteam: pd.Series, too_long: np.ndarray
) -> pd.Series:
    prev_concedes = (_prev(concedes) * sameteam + _prev(scores) * (~sameteam)).astype(float)

    prev_concedes[too_long] = 0.0

    # if the previous action was a goal (the library rule, own goals included), the odds of conceding are now 0
    prevgoal_idx = _prev(goal_mask(actions) | owngoal_mask(actions)).astype(bool)
    prev_concedes[prevgoal_idx] = 0.0

    return -(concedes - prev_concedes)


def value(actions: pd.DataFrame, Pscores: pd.Series, Pconcedes: pd.Series) -> pd.DataFrame:
    r"""Compute the offensive, defensive and VAEP value of each action.

    The total VAEP value of an action is the difference between that action's
    offensive value and defensive value.

    .. math::

      V_{VAEP}(a_i) = \Delta P_{score}(a_{i}, t) - \Delta P_{concede}(a_{i}, t)

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL action.
    Pscores : pd.Series
        The probability of scoring from the state of each action, in the order of ``actions``. No row label is read.
    Pconcedes : pd.Series
        The probability of conceding from the state of each action, in the order of ``actions``. No row label is read.

    Returns
    -------
    pd.DataFrame
        The 'offensive_value', 'defensive_value' and 'vaep_value' of each action. One is NaN where the
        action or the previous one has no time and the gap between them, more than 10 seconds or not, is open and
        changes it (ADR-141), or where one of the two has no team and the value reads the previous one (ADR-003).

    See Also
    --------
    :func:`~silly_kicks.vaep.formula.offensive_value`: The offensive value
    :func:`~silly_kicks.vaep.formula.defensive_value`: The defensive value

    Examples
    --------
    Compute per-action VAEP values directly from probabilities (without going
    through ``VAEP.rate()``)::

        from silly_kicks.spadl import add_names
        from silly_kicks.vaep.formula import value

        actions_with_names = add_names(actions)
        v = value(actions_with_names, p_scores, p_concedes)
        # v has columns 'offensive_value', 'defensive_value', 'vaep_value';
        # vaep_value = offensive_value + defensive_value per row.
    """
    given = _by_place(actions, Pscores, Pconcedes)
    v = pd.DataFrame()
    v["offensive_value"] = _in_each_gap(_offensive_value, actions, *given)
    v["defensive_value"] = _in_each_gap(_defensive_value, actions, *given)
    v["vaep_value"] = v["offensive_value"] + v["defensive_value"]
    return v
