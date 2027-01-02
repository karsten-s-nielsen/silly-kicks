"""compute_shot_stopping -- Goals Prevented / GSAA per (goalkeeper, match) (TF-59 PR2, spec §6).

Event-only. Consumes SPADL ``actions`` + an INJECTED ``psxg_column`` + the PR1-stamped
``defending_gk_column`` / ``defending_team_column`` (keeper_identity.add_defending_gk_player_id).
The output takes the keeper id from ``defending_gk_player_id`` and its authoritative team from
``defending_gk_team_id``. PURE -- never mutates ``actions``. See NOTICE for full bibliographic citations.
"""

from __future__ import annotations

import pandas as pd

from silly_kicks._missing import numeric_key
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import goal_mask
from silly_kicks.typed_ids import require_typed_ids

from ._columns import (
    SHOT_STOPPING_COLUMNS,
    SS_GOALS_CONCEDED,
    SS_GOALS_CONCEDED_EXCL_PEN,
    SS_GOALS_PREVENTED,
    SS_GOALS_PREVENTED_EXCL_PEN,
    SS_PSXG_FACED,
    SS_PSXG_FACED_EXCL_PEN,
    SS_SHOTS_FACED,
    SS_SHOTS_FACED_EXCL_PEN,
    SS_TEAM_ID,
)
from ._config import ShotStoppingParams
from ._report import ShotStoppingReport

_DEFAULT_PARAMS = ShotStoppingParams()  # module-level singleton (avoids a B008 call-in-default)

_SHOT_TYPE_IDS = frozenset(spadlconfig.actiontype_id[n] for n in ("shot", "shot_penalty", "shot_freekick"))
_PENALTY_TYPE_ID = spadlconfig.actiontype_id["shot_penalty"]


def compute_shot_stopping(
    actions: pd.DataFrame,
    *,
    psxg_column: str,
    defending_gk_column: str = "defending_gk_player_id",
    defending_team_column: str = "defending_gk_team_id",
    params: ShotStoppingParams = _DEFAULT_PARAMS,
) -> tuple[pd.DataFrame, ShotStoppingReport]:
    """Goals Prevented / GSAA per (game_id, defending keeper player_id). Returns (samples, report).

    Examples
    --------
    Stamp the defending keeper + team (PR1) then compute Goals Prevented / GSAA per keeper from an
    injected Post-Shot xG column (``tests/shot_stopping/test_compute.py`` has the worked numbers)::

        from silly_kicks.keeper_identity import add_defending_gk_player_id
        from silly_kicks.shot_stopping import compute_shot_stopping

        stamped = add_defending_gk_player_id(actions, keeper_map, appearances=appearances)
        samples, report = compute_shot_stopping(stamped, psxg_column="post_shot_xg")
    """
    if psxg_column not in actions.columns:
        raise KeyError(
            f"psxg_column {psxg_column!r} is not in actions -- silly-kicks ships no PSxG model. "
            "Inject a Post-Shot xG column (port pattern; cf. xg_column in vaep/labels.py, ADR-085)."
        )
    for col in (defending_gk_column, defending_team_column):
        if col not in actions.columns:
            raise KeyError(
                f"{col!r} is not in actions -- stamp it first with "
                "silly_kicks.keeper_identity.add_defending_gk_player_id (ADR-084/085)."
            )

    keeper, team = actions[defending_gk_column], actions[defending_team_column]
    actions = require_typed_ids("compute_shot_stopping", actions, keeper=keeper, team=team)
    psxg = pd.to_numeric(actions[psxg_column], errors="coerce")
    is_shot = actions["type_id"].isin(_SHOT_TYPE_IDS)
    on_target = psxg.notna()  # PSxG presence IS the on-target gate
    not_blocked = ~actions["shot_blocked"].eq(True).fillna(False)  # NA -> not blocked (ADR-046)
    not_shootout = numeric_key(actions["period_id"]).ne(params.shootout_period_id)
    # Own goals are bad_touch+owngoal (ADR-018), so is_shot ALREADY excludes them -- no separate mask.
    faced_mask = is_shot & on_target & not_blocked & not_shootout

    faced = pd.DataFrame(
        {
            "game_id": actions["game_id"],
            "player_id": keeper,
            "team_id": team,  # the authoritative defending team (ADR-085)
            "psxg": psxg,
            "is_goal": goal_mask(actions),
            "is_penalty": (actions["type_id"] == _PENALTY_TYPE_ID),
        }
    )[faced_mask.to_numpy()].reset_index(drop=True)

    n_faced = len(faced)
    attributed = faced[faced["player_id"].notna()]
    n_attr = len(attributed)
    report = ShotStoppingReport(
        params=params,
        n_shots_faced=n_faced,
        n_shots_attributed=n_attr,
        n_shots_unattributed=n_faced - n_attr,
    )

    empty = pd.DataFrame({c: pd.Series(dtype=t) for c, t in SHOT_STOPPING_COLUMNS.items()})
    if attributed.empty:
        return empty, report

    def _agg(frame: pd.DataFrame) -> pd.DataFrame:
        g = frame.groupby(["game_id", "player_id"], sort=False, observed=True)
        out = pd.DataFrame(
            {
                SS_TEAM_ID: g["team_id"].first(),
                "shots_faced": g.size(),
                "goals_conceded": g["is_goal"].sum(),
                "psxg_faced": g["psxg"].sum(min_count=1),
            }
        )
        out["goals_prevented"] = out["psxg_faced"] - out["goals_conceded"]
        return out.reset_index()

    full = _agg(attributed).rename(
        columns={
            "shots_faced": SS_SHOTS_FACED,
            "goals_conceded": SS_GOALS_CONCEDED,
            "psxg_faced": SS_PSXG_FACED,
            "goals_prevented": SS_GOALS_PREVENTED,
        }
    )
    excl = (
        _agg(attributed[~attributed["is_penalty"]])
        .rename(
            columns={
                "shots_faced": SS_SHOTS_FACED_EXCL_PEN,
                "goals_conceded": SS_GOALS_CONCEDED_EXCL_PEN,
                "psxg_faced": SS_PSXG_FACED_EXCL_PEN,
                "goals_prevented": SS_GOALS_PREVENTED_EXCL_PEN,
            }
        )
        .drop(columns=SS_TEAM_ID)
    )

    out = full.merge(excl, on=["game_id", "player_id"], how="left").reindex(columns=list(SHOT_STOPPING_COLUMNS))
    # A keeper who faced only penalties has no open-play rows -> the excl companions are NA from the left
    # merge; a keeper with 0 non-penalty shots has 0 excl-penalty shots, GP 0.0.
    for col, fill in (
        (SS_SHOTS_FACED_EXCL_PEN, 0),
        (SS_GOALS_CONCEDED_EXCL_PEN, 0),
        (SS_PSXG_FACED_EXCL_PEN, 0.0),
        (SS_GOALS_PREVENTED_EXCL_PEN, 0.0),
    ):
        out[col] = out[col].fillna(fill)
    return out.astype(SHOT_STOPPING_COLUMNS), report
