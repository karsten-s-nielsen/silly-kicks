"""``compute_match_outcome`` -- the TF-53 orchestrator.

Per ``(game_id, team_id)``: filter shots, build each team's exact Poisson-binomial goal PMF, and sum
the two-team outcome simplex into ``p_win`` / ``p_draw`` / ``p_loss`` / ``xpoints``. Pure: never mutates
``actions``. A game whose actions carry != 2 distinct team ids is excluded-and-counted (ADR-042); own
goals are counted (result-only, ADR-018) for scoreline reconciliation but carry no xG (spec §7).
"""

from __future__ import annotations

from functools import partial
from itertools import combinations

import numpy as np
import pandas as pd

from silly_kicks._frame_index import group_rows
from silly_kicks._missing import in_the_middle, scan_rows, time_range
from silly_kicks._open_figures import figures_over_range
from silly_kicks.id_compat import _id_keys, ids_match
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import in_match_mask, owngoal_mask

from ._columns import MATCH_OUTCOME_COLUMNS
from ._config import MatchOutcomeParams
from ._pmf import goal_count_pmf, match_outcome_probabilities
from ._report import MatchOutcomeReport

_SHOT_TYPE_IDS = [spadlconfig.actiontype_id[n] for n in ("shot", "shot_penalty", "shot_freekick")]
_DEFAULT_PARAMS = MatchOutcomeParams.default()


def compute_match_outcome(
    actions: pd.DataFrame,
    *,
    xg_column: str,
    params: MatchOutcomeParams = _DEFAULT_PARAMS,
    with_range: bool = False,
) -> tuple[pd.DataFrame, MatchOutcomeReport]:
    """Per-``(game_id, team_id)`` win/draw/loss probabilities + xPoints from an injected per-shot xG.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions (``type_id`` / ``result_id`` int-coded) for one or more matches.
    xg_column : str
        Name of the injected pre-shot xG column (silly-kicks ships no fitted xG model -- port pattern).
    params : MatchOutcomeParams
        Frozen thresholds; the two opt-in corrections (spec §4).
    with_range : bool
        Also search the lowest and the highest value of each figure that hangs on an action with no time.

    Returns
    -------
    (samples, report)
        ``samples``: one row per ``(game_id, team_id)`` over ``MATCH_OUTCOME_COLUMNS``. An action with no time stands
        in the middle of its possible times. ``n_open_shots`` is the number of shots with an xG, of both teams, that
        share their possession with other shots at another of these times.
        ``report``: a :class:`MatchOutcomeReport` conserving the match + shot-xG population. With ``with_range`` its
        ``open_figures`` hold the range of each open figure; :class:`OpenFigure` says what a range does not prove.

    Examples
    --------
    Injected per-shot xG (e.g. StatsBomb's ``statsbomb_xg``) yields per-team outcome probabilities::

        from silly_kicks.id_compat import ids_match

        samples, report = compute_match_outcome(actions, xg_column="xg")
        home_xp = samples.loc[ids_match(samples["team_id"], home_team_id), "xpoints"]
    """
    if len(actions) == 0:
        return _finalize([]), MatchOutcomeReport(params, 0, 0, 0, 0, 0, 0, 0, () if with_range else None)

    # Distinct-team count per game in ONE vectorized groupby (never a per-game rescan; ADR-068).
    canon = _id_keys(actions["game_id"])
    nteams = (
        pd.DataFrame({"_cg": canon.to_numpy(), "team_id": _id_keys(actions["team_id"]).to_numpy()})
        .groupby("_cg", sort=False)["team_id"]
        .nunique(dropna=True)
    )
    n_matches_in = int(nteams.shape[0])
    scored_canon = set(nteams.index[nteams == 2])
    n_excluded = int((nteams != 2).sum())

    # Shots and goals of the match rows only (no shoot-out row). A new array, never `&=`: under pandas Copy-on-Write
    # `.to_numpy()` returns a read-only view (ADR-057).
    scored_mask = canon.isin(scored_canon).to_numpy() & in_match_mask(actions)
    a_scored = actions.iloc[scored_mask]

    figures = partial(_figures, xg_column=xg_column, params=params)
    middle = in_the_middle(a_scored)
    open_figures, samples = () if with_range else None, figures(middle)
    samples["n_open_shots"] = samples["n_open_shots"].fillna(0)
    # A time is read only where shots of one possession collapse.
    if params.same_possession == "collapse" and xg_column in a_scored.columns and middle is not a_scored:
        samples["n_open_shots"] = samples["game_id"].map(_open_shots(a_scored, xg_column, params)).astype("Int64")
        if with_range:
            open_figures = figures_over_range(a_scored, figures, {0.0, params.possession_max_gap_seconds})

    n_shots, n_with_xg, n_null_xg, n_own = _census(a_scored, xg_column)
    report = MatchOutcomeReport(
        params=params,
        n_matches_in=n_matches_in,
        n_matches_scored=len(scored_canon),
        n_matches_excluded_not_two_teams=n_excluded,
        n_shots=n_shots,
        n_shots_with_xg=n_with_xg,
        n_shots_null_xg=n_null_xg,
        n_own_goals=n_own,
        open_figures=open_figures,
    )
    return samples, report


def _figures(actions: pd.DataFrame, *, xg_column: str, params: MatchOutcomeParams) -> pd.DataFrame:
    """The figures of each match of two teams, one row per team, with no mark."""
    # add_possessions only when collapsing (Rung 3b); the independent path never touches it.
    ctx = actions
    if params.same_possession == "collapse" and len(actions):
        from silly_kicks import spadl

        ctx = spadl.add_possessions(actions, max_gap_seconds=params.possession_max_gap_seconds)

    game_groups = group_rows(ctx, "game_id")
    rows: list[dict] = []
    for game_id in pd.unique(actions["game_id"]):
        ga = game_groups.get(game_id)
        ct = _id_keys(ga["team_id"])  # one row per team (ADR-019 keys), under its first spelling
        teams = list(pd.unique(ga.loc[ct.notna() & ~ct.duplicated(), "team_id"]))
        pmfs = [_team_pmf(ga.iloc[ids_match(ga["team_id"], t).to_numpy()], xg_column, params) for t in teams]
        for idx, t in enumerate(teams):  # exactly two scored teams -> opponent is the other row
            own, opp = pmfs[idx], pmfs[1 - idx]
            p_win, p_draw, p_loss = match_outcome_probabilities(own, opp, params=params)
            ta = ga.iloc[ids_match(ga["team_id"], t).to_numpy()]
            eg = float(ta.loc[ta["type_id"].isin(_SHOT_TYPE_IDS), xg_column].sum()) if xg_column in ta.columns else 0.0
            rows.append(
                {
                    "game_id": game_id,
                    "team_id": t,
                    "p_win": p_win,
                    "p_draw": p_draw,
                    "p_loss": p_loss,
                    "xpoints": 3.0 * p_win + p_draw,
                    "expected_goals": eg,
                }
            )
    return _finalize(rows)


def _open_shots(actions: pd.DataFrame, xg_column: str, params: MatchOutcomeParams) -> dict:
    """The number of open shots of a match, by each spelling of its id. Two shots of a team are open where they are in
    one possession at some of the possible times alone."""
    from silly_kicks.spadl.utils import _other_possession

    keyed = actions.assign(game_id=_id_keys(actions["game_id"]), _spelled=actions["game_id"])
    keyed = keyed.iloc[scan_rows(keyed, time_range(keyed)[0])].drop(columns="possession_id", errors="ignore")
    apart = _other_possession(keyed, max_gap_seconds=params.possession_max_gap_seconds)
    team = _id_keys(keyed["team_id"]).where(keyed["type_id"].isin(_SHOT_TYPE_IDS) & keyed[xg_column].notna())
    groups = keyed.groupby([keyed["game_id"], keyed["period_id"], team], sort=False).indices.values()
    pairs = [pair for shots in groups for pair in combinations(shots, 2) if apart(*pair) == (True, False)]
    is_open = pd.Series(np.isin(np.arange(len(keyed)), pairs)).groupby(keyed["game_id"].to_numpy()).transform("sum")
    return dict(zip(keyed["_spelled"], is_open, strict=True))


def _team_pmf(team_shots_and_actions: pd.DataFrame, xg_column: str, params: MatchOutcomeParams) -> np.ndarray:
    """One team's exact goal PMF over its shot xGs (NaN-xg shots dropped; Rung-3b collapse if set)."""
    shots = team_shots_and_actions[team_shots_and_actions["type_id"].isin(_SHOT_TYPE_IDS)]
    if xg_column not in shots.columns:  # honest: no xG at all -> every team scores 0 (P(0)=1)
        return goal_count_pmf([])
    if params.same_possession == "collapse":
        from ._collapse import collapse_team_xgs

        xgs = collapse_team_xgs(shots, xg_column=xg_column)
    else:
        xgs = shots[xg_column].dropna().to_numpy(dtype="float64")
    return goal_count_pmf(xgs)


def _census(a_scored: pd.DataFrame, xg_column: str) -> tuple[int, int, int, int]:
    if len(a_scored) == 0:
        return 0, 0, 0, 0
    is_shot = a_scored["type_id"].isin(_SHOT_TYPE_IDS).to_numpy()
    n_shots = int(is_shot.sum())
    with_xg = int((is_shot & a_scored[xg_column].notna().to_numpy()).sum()) if xg_column in a_scored.columns else 0
    n_own = int(owngoal_mask(a_scored).sum())  # the library rule (spadl/_goals.py)
    return n_shots, with_xg, n_shots - with_xg, n_own


def _finalize(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame({c: pd.Series([], dtype=d) for c, d in MATCH_OUTCOME_COLUMNS.items()})
    out = pd.DataFrame(rows).reindex(columns=list(MATCH_OUTCOME_COLUMNS))
    return out.astype(MATCH_OUTCOME_COLUMNS).reset_index(drop=True)
