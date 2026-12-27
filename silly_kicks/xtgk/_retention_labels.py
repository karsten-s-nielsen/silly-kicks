"""retains() label for the rho classifier (ADR-036 §Part 3, GENUINELY NEW -- not a copy).

Per action, within window_seconds either (a) the actor's team still holds the ball at window end
(no opponent possession boundary intervenes) OR (b) the actor's team takes a shot -> label 1.0;
if the opponent takes over before either -> label 0.0. A window TRUNCATED by end-of-period data
with no decisive event -> NaN (retention was NOT observed; excluded from training) rather than a
falsely-optimistic 1.0. Returns FLOAT (1.0/0.0/NaN).

PR-S117 hardening (the packing secured-seam rules, ADR-039 relay item 1): non_action / foul /
NaN-team rows never DECIDE another row's label (none is a possession-implying ball event --
winning a foul is not losing the ball, and a GS null-actor row must never read as "opponent",
ADR-027), a NaN-team ANCHOR row is itself UNDECIDABLE -> NaN (an unknown team has no knowable
"whose team retained" answer; delta-review-added so the ADR-027 contract holds anchor-side too,
not just decider-side), and the possession-boundary test requires BOTH ids attested (an NA
possession never decides). A
2026-07-17 read-only probe measured these rules as a label NO-OP on both live rho training
cohorts (0/3451 GS + 0/5483 SkillCorner flips -- the gold-mart possession ids stay continuous
through foul rows and carry no NAs), so the bundled rho weights required NO retrain; the rules
protect the add_possessions self-heal path, where the foul-row boundary bias is live. The scan
additionally runs in canonical (time_seconds, action_id) order per group -- the rho loader's
own sort, so a stable no-op on the live cohorts -- making labels input-row-order-insensitive
at time ties (9,649 tied pairs on the GS cohort alone).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from silly_kicks._missing import _places, missing_rows, scan_rows, time_range
from silly_kicks.spadl.utils import _other_possession

_SHOT = spadlconfig.actiontype_id["shot"]
_SKIP_TYPES = frozenset({spadlconfig.actiontype_id["non_action"], spadlconfig.actiontype_id["foul"]})


def _same(a, b) -> bool:
    """Both-present scalar equality (NA never equals anything)."""
    return (not pd.isna(a)) and (not pd.isna(b)) and a == b


def retains(actions: pd.DataFrame, *, window_seconds: float = 10.0) -> pd.Series:
    """The label of each action (module docstring): 1.0, 0.0 or NaN.

    An action with no time stands in the order of its neighbours, and the window can hold it or stop before it. The
    scan collects each answer that a second between them can give, so a label is NaN where there is more than one
    (ADR-141). It holds no wrong label; with two such actions it can leave a right one out."""
    first, last = time_range(actions)
    # Canonical (time_seconds, action_id) scan order (PR-S117): time ties break
    # deterministically, so labels are input-row-order-INSENSITIVE. This is exactly
    # the rho loader's sort -> a stable no-op on the live cohorts (gate-verified;
    # 9,649 GS time-tie pairs would otherwise expose positional-order sensitivity).
    # NOTE: sorting by bare action_id instead would RAISE on the live GS cohort --
    # the mart's action_id order genuinely disagrees with time_seconds there.
    rows = scan_rows(actions, first)
    a, first, last = actions.iloc[rows], first[rows], last[rows]
    team = np.asarray(a["team_id"].values)
    team_na = pd.isna(team)
    typ = a["type_id"].to_numpy()
    other_possession = _other_possession(a)
    place = _places(a)
    end = np.searchsorted(place, place, side="right")
    keys = [k for k in ("game_id", "period_id") if k in a.columns]
    # An unknown anchor team has no knowable "whose team retained" (ADR-027); a row with no place has no window.
    labeled = ~(missing_rows(a, *keys) | np.isnan(first) | team_na)
    out = np.full(len(a), np.nan)
    for i in np.flatnonzero(labeled).tolist():
        answers: set[float] = set()
        for j in range(i + 1, end[i]):
            if not last[j] < first[i] + window_seconds:
                answers.add(1.0)  # the window can stop before this row, and nothing up to there is a loss
                if not first[j] < last[i] + window_seconds:
                    break
            if typ[j] in _SKIP_TYPES or team_na[j]:
                continue  # fouls / non_action / null-actor rows never decide (PR-S117)
            if typ[j] == _SHOT and _same(team[j], team[i]):
                answers.add(1.0)  # (b) actor's team shoots -> decisive retain
                break
            if not _same(team[j], team[i]):
                can, sure = other_possession(i, j)
                if can:
                    answers.add(0.0)  # opponent possession boundary intervened -> decisive loss
                if sure:
                    break
        else:
            # No decisive event up to the end of the (game, period) data. Retention was observed only where
            # window_seconds of data follow for certain, else it is NaN.
            answers.add(1.0 if first[end[i] - 1] - last[i] >= window_seconds - 1e-9 else np.nan)
        if len(answers) == 1:
            (out[i],) = answers
    result = np.empty(len(a))
    result[rows] = out
    return pd.Series(result, index=actions.index, name="retains")
