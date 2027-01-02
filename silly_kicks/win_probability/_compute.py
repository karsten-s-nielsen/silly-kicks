"""``compute_win_probability`` + ``goal_leverage`` -- the per-action public surface.

Per action, the pre-action win/draw/loss and the goal leverage ``ΔP(win | goal)``. Uses ONE
backward-DP outcome table per ``(game, team, man_advantage)`` value (SPEC-12) with O(1) per-action
lookups. Pure -- never mutates ``actions``. Conservation + honest-NaN per ADR-042 / ADR-027.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from silly_kicks._missing import float_values
from silly_kicks.typed_ids import require_typed_ids

from ._columns import WIN_PROBABILITY_COLUMNS
from ._config import WinProbabilityParams
from ._model import WinProbabilityModel
from ._report import WinProbabilityReport
from ._state import derive_match_states

_DEFAULT_PARAMS = WinProbabilityParams.default()


def _strength_map(actions: pd.DataFrame, strength_column: str | None) -> dict:
    """{(game, team): base_strength} from a per-row strength column (constant per team)."""
    out: dict = {}
    if strength_column is None or strength_column not in actions.columns:
        return out
    for key, sub in actions.groupby(["game_id", "team_id"], sort=False):
        vals = sub[strength_column].dropna()
        if len(vals):
            out[key] = float(vals.iloc[0])
    return out


def _score_states(states: pd.DataFrame, model: WinProbabilityModel, strength: dict, params: WinProbabilityParams):
    """Return per-state (p_win, p_draw, p_loss, leverage) via one table per (game, team, man_advantage)."""
    K = params.lattice_pad
    step = params.interval_minutes
    n = len(states)
    pw = np.full(n, np.nan)
    pd_ = np.full(n, np.nan)
    pl = np.full(n, np.nan)
    lev = np.full(n, np.nan)
    clock = states[states["minutes_remaining"].notna()]  # a state with no time has no probability (ADR-141)
    for (g, t, _man_adv_key), sub in clock.groupby(["game_id", "team_id", "man_advantage"], sort=False):
        home = bool(sub["home"].iloc[0])
        bs = strength.get((g, t), 0.0)
        man_adv = int(sub["man_advantage"].to_numpy()[0])
        max_rem = float(sub["minutes_remaining"].max())
        n_tab = max(math.ceil(max_rem / step), 0)
        Pw, Pd, Pl = model.outcome_table(base_strength=bs, home=home, man_advantage=man_adv, n_intervals=n_tab)
        for pos, (_, r) in zip(sub["_pos"].to_numpy(), sub.iterrows(), strict=False):
            m = max(math.ceil(float(r["minutes_remaining"]) / step), 0)
            di = int(np.clip(int(r["score_diff"]) + K, 0, 2 * K))  # clamp extreme blowouts to the pad
            w_raw, d_raw, l_raw = float(Pw[di, m]), float(Pd[di, m]), float(Pl[di, m])
            w = model._apply_isotonic(w_raw)
            rem = max(1.0 - w, 0.0)
            dl = d_raw + l_raw
            d_cal = rem * (d_raw / dl) if dl > 0 else rem / 2.0
            di_up = min(di + 1, 2 * K)
            leverage = model._apply_isotonic(float(Pw[di_up, m])) - w
            pw[pos] = w
            pd_[pos] = d_cal
            pl[pos] = rem - d_cal
            lev[pos] = leverage
    return pw, pd_, pl, lev


def compute_win_probability(
    actions: pd.DataFrame,
    *,
    model: WinProbabilityModel,
    games: pd.DataFrame | None = None,
    strength_column: str | None = None,
    params: WinProbabilityParams = _DEFAULT_PARAMS,
) -> tuple[pd.DataFrame, WinProbabilityReport]:
    """Per-action win/draw/loss + goal leverage. Returns ``(samples, report)``.

    Where an action with no time comes after the last one with a time, the end of the match is not known. The
    probabilities then count to that last action, and ``win_prob_source`` is ``scored_end_unknown``.

    Examples
    --------
    A fitted :class:`~silly_kicks.win_probability.WinProbabilityModel` scores each action's pre-action
    game state (a real ``actions`` frame + a ``(game_id, home_team_id)`` frame are required, so this is
    an illustrative block)::

        from silly_kicks.win_probability import WinProbabilityModel, compute_win_probability

        samples, report = compute_win_probability(actions, model=WinProbabilityModel.bundled(), games=games)
        samples[["p_win", "win_prob_leverage"]].head()
    """
    actions, games = require_typed_ids("compute_win_probability", actions, games)
    if len(actions) == 0:
        empty = pd.DataFrame({c: pd.Series([], dtype=d) for c, d in WIN_PROBABILITY_COLUMNS.items()})
        return empty, WinProbabilityReport(params, 0, 0, 0, 0, 0)

    periods = float_values(actions["period_id"])
    nteams = actions.groupby("game_id", sort=False)["team_id"].nunique()
    n_matches_in = int(nteams.shape[0])
    scored = nteams.index[nteams == 2]
    n_excluded = int((nteams != 2).sum())

    scored_mask = actions["game_id"].isin(scored).to_numpy()
    strength = _strength_map(actions, strength_column)

    rows = pd.DataFrame(
        {
            "game_id": actions["game_id"].to_numpy(),
            "action_id": actions["action_id"].to_numpy().astype("int64"),
            "team_id": actions["team_id"].to_numpy(),
            "period_id": pd.array(periods, dtype="Int64"),
            "p_win": np.nan,
            "p_draw": np.nan,
            "p_loss": np.nan,
            "win_prob_leverage": np.nan,
            "win_prob_source": np.where(scored_mask, "scored", "excluded_not_two_teams"),
        }
    )

    n_actions_unresolved = 0
    if scored_mask.any():
        a_scored = actions.iloc[scored_mask].copy()
        states = derive_match_states(a_scored, games=games, params=params)
        states = states.reset_index(drop=True)
        states["_pos"] = np.arange(len(states))
        resolved, end_unknown = states["state_source"].to_numpy() == "resolved", states["end_unknown"].to_numpy()
        pw, pd_, pl, lev = _score_states(states, model, strength, params)
        # map state rows back to `rows` by (game_id, action_id)
        pos_of = {key: i for i, key in enumerate(zip(states["game_id"], states["action_id"], strict=True))}
        n_rows = len(rows)
        pw_col = np.full(n_rows, np.nan)
        pd_col = np.full(n_rows, np.nan)
        pl_col = np.full(n_rows, np.nan)
        lev_col = np.full(n_rows, np.nan)
        src_col = rows["win_prob_source"].to_numpy().copy()
        for ri, key in enumerate(zip(rows["game_id"], rows["action_id"], strict=True)):
            sp = pos_of.get(key)
            if sp is None:
                continue
            if not resolved[sp]:
                src_col[ri] = "unresolved_state"
                n_actions_unresolved += 1
                continue
            if end_unknown[sp]:
                src_col[ri] = "scored_end_unknown"
            pw_col[ri] = pw[sp]
            pd_col[ri] = pd_[sp]
            pl_col[ri] = pl[sp]
            lev_col[ri] = lev[sp]
        rows["p_win"] = pw_col
        rows["p_draw"] = pd_col
        rows["p_loss"] = pl_col
        rows["win_prob_leverage"] = lev_col
        rows["win_prob_source"] = src_col

    # `period_id` is int64 for an input that has all its periods, and nullable only for one with a missing period
    dtypes = WIN_PROBABILITY_COLUMNS | ({"period_id": "Int64"} if np.isnan(periods).any() else {})
    samples = rows.astype(dtypes).reset_index(drop=True)
    report = WinProbabilityReport(
        params=params,
        n_matches_in=n_matches_in,
        n_matches_scored=len(scored),
        n_matches_excluded_not_two_teams=n_excluded,
        n_actions=len(actions),
        n_actions_unresolved=n_actions_unresolved,
    )
    return samples, report


def goal_leverage(
    actions: pd.DataFrame,
    *,
    model: WinProbabilityModel,
    games: pd.DataFrame | None = None,
    strength_column: str | None = None,
    params: WinProbabilityParams = _DEFAULT_PARAMS,
) -> pd.Series:
    """``ΔP(win | goal)`` per action, aligned to ``actions.index`` (honest-NaN where unresolved).

    A Series holds no mark: ``win_prob_source`` of :func:`compute_win_probability` names the actions whose leverage
    counts to an end of the match that is not known (``scored_end_unknown``).

    Examples
    --------
    The per-action goal leverage, ready to weight ``VAEP_adjusted`` into xImpact (a real ``actions``
    frame + a fitted model are required, so this is an illustrative block)::

        from silly_kicks.win_probability import WinProbabilityModel, goal_leverage

        leverage = goal_leverage(actions, model=WinProbabilityModel.bundled(), games=games)
        leverage.describe()
    """
    samples, _ = compute_win_probability(
        actions, model=model, games=games, strength_column=strength_column, params=params
    )
    # samples row order matches actions row order (built from actions.to_numpy()); align by position.
    return pd.Series(samples["win_prob_leverage"].to_numpy(), index=actions.index, name="win_prob_leverage")
