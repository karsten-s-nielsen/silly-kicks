"""Per-routine chance quality -- descriptive corner effectiveness (TF-46 Arm 1 value-add).

Shaw explicitly DEFERRED "which routines are most effective". This is the offence analog of Arm 2's
zonal-config-effectiveness primitive: shots / goals / summed xG inside each corner's outcome window
``[t_kick, t_outcome]``, and a soft-weighted (by NMF coefficient) mean of those per routine feature.

DESCRIPTIVE only -- an outcome-association, NOT a causal routine valuation (that is Arm 3): it controls
for neither the defensive setup nor finishing skill. xG is an INJECTED port (silly-kicks ships no fitted xG
model, ADR-152). Each corner keeps its row (ADR-042): with zeros where its window holds no shot,
and with ``<NA>`` where it has no window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._missing import float_values, time_range
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import goal_mask
from silly_kicks.typed_ids import require_typed_ids

from ._columns import CC_N_GOALS, CC_N_SHOTS, CC_SOURCE, CC_SUM_XG, CORNER_CHANCE_COLUMNS, CORNER_KEYS
from ._config import ChanceQualityParams

_DEFAULT_CHANCE_PARAMS = ChanceQualityParams()
_SHOT_TYPE_IDS = frozenset(spadlconfig.actiontype_id[n] for n in ("shot", "shot_penalty", "shot_freekick"))


def compute_corner_chance_quality(
    corners: pd.DataFrame,
    actions: pd.DataFrame,
    *,
    xg_column: str | None = None,
    params: ChanceQualityParams = _DEFAULT_CHANCE_PARAMS,
) -> pd.DataFrame:
    """Per-corner shots / goals / summed xG inside ``[t_kick, t_outcome]``. Grain ``(game_id, corner_id)``.

    ``n_shots`` and ``n_goals`` are MODEL-FREE (fully observed) and need no injected column. A corner with no period or
    no ``t_kick`` has no window: its counts are ``<NA>``, never 0. So is each value that a shot with no time changes,
    where the window holds the shot at some seconds between its neighbours alone (ADR-141). ``sum_xg`` needs
    an injected xG column (the provider's own, or :func:`silly_kicks.xg.add_xg` with a fitted model): pass
    ``xg_column`` to populate it, else ``sum_xg`` is honest-NaN (never a fabricated 0.0). It is also NaN for a corner
    with a shot that has no xG. A NAMED-but-absent ``xg_column`` still raises -- that is a caller error, distinct from
    "this provider supplies no xG".

    Examples
    --------
    Measure the chance quality each corner produced from an injected xG column::

        from silly_kicks.corners import compute_corner_chance_quality
        quality = compute_corner_chance_quality(windowed_corners, actions, xg_column="xg")
    """
    corners, actions = require_typed_ids("compute_corner_chance_quality", corners, actions)
    if xg_column is not None and xg_column not in actions.columns:
        raise KeyError(
            f"xg_column {xg_column!r} is not in actions. Inject an xG column (the provider's own, or "
            "silly_kicks.xg.add_xg with a fitted model), or omit xg_column for n_shots/n_goals only."
        )
    xg = float_values(actions[xg_column]) if xg_column is not None else None
    is_shot = actions["type_id"].isin(_SHOT_TYPE_IDS).to_numpy()
    is_goal = goal_mask(actions).to_numpy(dtype=bool)
    # the actions' period and time, read once: a shot counts for a corner of its game and period (ADR-141)
    a_period, (first, last) = float_values(actions["period_id"]), time_range(actions)

    # the game ids, read once: each action and each corner gets the code of its game id; a missing id gets no code, so
    # it matches no game (ADR-003)
    a_code, games = pd.factorize(actions["game_id"])
    code_of = {g: i for i, g in enumerate(games)}
    c_code = [code_of.get(g, -2) for g in corners["game_id"].tolist()]

    sums: list[tuple] = [(CC_N_SHOTS, is_shot, is_shot, pd.NA), (CC_N_GOALS, is_goal, is_goal, pd.NA)]
    if xg is not None:  # with no xG injected the sum is honest-NaN, never a fabricated 0.0
        sums.append((CC_SUM_XG, xg, is_shot, np.nan))  # a shot with no xG makes the sum of its corner unknown
    rows: list[dict] = []
    # a corner with no period or no kick time: its counts are unknown (ADR-141)
    periods = np.where(corners["t_kick"].isna(), np.nan, float_values(corners["period_id"]))
    for (_, c), period, code in zip(corners.iterrows(), periods, c_code, strict=True):
        t0 = float(c["t_kick"])
        t1 = float(c["t_outcome"]) if "t_outcome" in corners.columns and pd.notna(c["t_outcome"]) else t0 + 6.0
        here = (a_code == code) & (a_period == period)
        # the actions that are in the window at each second of their range, and those that can be in it
        sets = here & (first >= t0) & (last <= t1), here & (last >= t0) & (first <= t1)
        row = {"game_id": c["game_id"], "corner_id": int(c["corner_id"]), CC_SOURCE: xg_column}
        for name, value, of, missing in sums:
            sure, possible = (value[inside & of].sum() for inside in sets)
            row[name] = sure if period == period and sure == possible else missing
        rows.append(row)
    cols = list(CORNER_CHANCE_COLUMNS)
    if not rows:
        return pd.DataFrame({cc: pd.Series(dtype=t) for cc, t in CORNER_CHANCE_COLUMNS.items()})
    return pd.DataFrame(rows, columns=cols).astype(CORNER_CHANCE_COLUMNS)


def aggregate_chance_quality_by_feature(features: pd.DataFrame, chance_quality: pd.DataFrame) -> pd.DataFrame:
    """Soft-weighted (by routine-feature coefficient) mean chance quality per routine feature.

    Descriptive aggregation -- NOT a ranking (which-routine-beats-which stays consumer-side, ADR-110).
    One row per ``routine_feat_<k>`` with the coefficient-weighted mean of each chance metric.

    Examples
    --------
    Average chance quality per routine feature, coefficient-weighted::

        by_feature = aggregate_chance_quality_by_feature(routine_features, chance_quality)
    """
    features, chance_quality = require_typed_ids("aggregate_chance_quality_by_feature", features, chance_quality)
    feat_cols = [c for c in features.columns if c.startswith("routine_feat_")]
    joined = features.merge(chance_quality, on=CORNER_KEYS, how="inner")
    metrics = [CC_N_SHOTS, CC_N_GOALS, CC_SUM_XG]
    out_rows: list[dict] = []
    for fc in feat_cols:
        w = joined[fc].to_numpy(dtype=float)
        valid = ~np.isnan(w)
        wsum = float(w[valid].sum())
        row: dict = {"routine_feature": fc, "weight_sum": wsum}
        for m in metrics:
            vals = float_values(joined[m])
            known = valid & ~np.isnan(vals)  # a corner with an unknown metric is not in the mean of that metric
            weight = float(w[known].sum())
            row[f"weighted_mean_{m}"] = float((w[known] * vals[known]).sum() / weight) if weight > 0 else np.nan
        out_rows.append(row)
    return pd.DataFrame(out_rows, columns=["routine_feature", "weight_sum", *[f"weighted_mean_{m}" for m in metrics]])
