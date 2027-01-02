"""Implements the formula of the Atomic-VAEP framework."""

import pandas as pd

from silly_kicks.vaep.formula import _by_place, _prev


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
        The offensive value of each action. It is NaN where the action or the previous one has no team and the value
        reads the previous one (ADR-003).

    Examples
    --------
    Compute the offensive component of Atomic-VAEP from probabilities::

        from silly_kicks.atomic.spadl import add_names, convert_to_atomic
        from silly_kicks.atomic.vaep.formula import offensive_value

        atomic = add_names(convert_to_atomic(actions))
        # p_scores, p_concedes: pd.Series, one row per atomic action.
        ov = offensive_value(atomic, p_scores, p_concedes)
    """
    return _offensive_value(actions, *_by_place(actions, scores, concedes))


def _offensive_value(actions: pd.DataFrame, scores: pd.Series, concedes: pd.Series, sameteam: pd.Series) -> pd.Series:
    prev_scores = (_prev(scores) * sameteam + _prev(concedes) * (~sameteam)).astype(float)

    # if the previous action was too long ago, the odds of scoring are now 0
    # toolong_idx = (
    #    abs(actions.time_seconds - _prev(actions.time_seconds)) > _samephase_nb
    # )
    # prev_scores[toolong_idx] = 0

    # if the previous action was a goal, the odds of scoring are now 0
    prevgoal_idx = _prev(actions.type_name).isin(["goal", "owngoal"])
    prev_scores[prevgoal_idx] = 0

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
        The defensive value of each action. It is NaN where the action or the previous one has no team and the value
        reads the previous one (ADR-003).

    Examples
    --------
    Compute the defensive component of Atomic-VAEP from probabilities::

        from silly_kicks.atomic.spadl import add_names, convert_to_atomic
        from silly_kicks.atomic.vaep.formula import defensive_value

        atomic = add_names(convert_to_atomic(actions))
        dv = defensive_value(atomic, p_scores, p_concedes)
    """
    return _defensive_value(actions, *_by_place(actions, scores, concedes))


def _defensive_value(actions: pd.DataFrame, scores: pd.Series, concedes: pd.Series, sameteam: pd.Series) -> pd.Series:
    prev_concedes = (_prev(concedes) * sameteam + _prev(scores) * (~sameteam)).astype(float)

    # if the previous action was too long ago, the odds of scoring are now 0
    # toolong_idx = (
    #    abs(actions.time_seconds - _prev(actions.time_seconds)) > _samephase_nb
    # )
    # prev_concedes[toolong_idx] = 0

    # if the previous action was a goal, the odds of conceding are now 0
    prevgoal_idx = _prev(actions.type_name).isin(["goal", "owngoal"])
    prev_concedes[prevgoal_idx] = 0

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
        The 'offensive_value', 'defensive_value' and 'vaep_value' of each action. One is NaN where the action or the
        previous one has no team and the value reads the previous one (ADR-003).

    See Also
    --------
    :func:`~silly_kicks.vaep.formula.offensive_value`: The offensive value
    :func:`~silly_kicks.vaep.formula.defensive_value`: The defensive value

    Examples
    --------
    Compute per-action Atomic-VAEP value DataFrame from probabilities::

        from silly_kicks.atomic.spadl import add_names, convert_to_atomic
        from silly_kicks.atomic.vaep.formula import value

        atomic = add_names(convert_to_atomic(actions))
        v = value(atomic, p_scores, p_concedes)
        # v has columns 'offensive_value', 'defensive_value', 'vaep_value'.
    """
    given = _by_place(actions, Pscores, Pconcedes)
    v = pd.DataFrame()
    v["offensive_value"] = _offensive_value(actions, *given)
    v["defensive_value"] = _defensive_value(actions, *given)
    v["vaep_value"] = v["offensive_value"] + v["defensive_value"]
    return v
