"""The retention (rho) cohort of one match, from its SPADL actions and tracking frames (refit 4.144.0,
spec docs/superpowers/specs/2026-11-23-gk-distribution-geometry-design.md section 3).

It replaces ``_loader_databricks.load_retention_cohort``, which read the lakehouse marts (``fct_action_values`` +
``fct_action_context``): the same columns, now from the library calls that filled those marts --
``add_possessions`` (``possession_id``), ``add_pressure_on_actor(methods=("bekkers_pi",))`` (``pressure``),
``resolve_gk_distribution_geometry`` (``is_gk_distribution`` and the six resolved-geometry columns, owner rulings 33
and 38) and ``apply_resolved_gk_geometry`` (the override and its ``gk_geometry_source`` stamp). Then, as the loader
did, the rows without a finite ``time_seconds`` (NaN or infinite) are dropped (``retains`` needs a finite clock)
and the rows are sorted stably by ``(game_id, period_id, time_seconds, action_id)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: The cohort's columns, in the loader's order (its select, the SPADL ids it mapped, the apply step's stamp).
RETENTION_COHORT_COLUMNS = (
    "game_id",
    "period_id",
    "action_id",
    "time_seconds",
    "team_id",
    "player_id",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
    "action_type",
    "action_result",
    "possession_id",
    "data_source",
    "pressure",
    "is_gk_distribution",
    "xt_gk_origin_x",
    "xt_gk_origin_y",
    "xt_gk_dest_x",
    "xt_gk_dest_y",
    "xt_gk_origin_source",
    "xt_gk_dest_source",
    "type_id",
    "result_id",
    "gk_geometry_source",
)


def build_retention_cohort(
    actions: pd.DataFrame, frames: pd.DataFrame, *, provider: str, with_frame_present: bool = False
) -> pd.DataFrame:
    """The rho cohort of one match: :data:`RETENTION_COHORT_COLUMNS`, plus ``time_source`` when the actions carry it
    (``retains`` reads it: an ``order_only`` anchor opens no window, ADR-135). ``provider`` fills ``data_source``.
    ``with_frame_present`` adds ``frame_present`` after them: the row is linked to a frame (the one link the pressure
    and the geometry use; the xT-GK cohort reads it).

    ``actions`` are the match's SPADL actions in chronological order (the resolver's precondition); neither input
    is mutated. A row without a finite time links to no frame: its pressure is NaN, it is out of the GK-distribution
    domain, and it is dropped at the end. The timed rows are the resolver's own (a finite ``time_seconds``), so the
    one link binds for both calls.
    """
    import silly_kicks.spadl.config as spadlconfig
    from silly_kicks.spadl import add_possessions
    from silly_kicks.tracking import add_pressure_on_actor, link_actions_to_frames
    from silly_kicks.xtgk import apply_resolved_gk_geometry, resolve_gk_distribution_geometry

    timed = np.isfinite(pd.to_numeric(actions["time_seconds"]).to_numpy(dtype=np.float64))
    links = link_actions_to_frames(actions[timed], frames)[0]  # once, for the pressure and the geometry
    cohort = add_possessions(actions)
    pressure = add_pressure_on_actor(actions[timed], frames, links=links, methods=("bekkers_pi",))
    cohort["pressure"] = pressure["pressure_on_actor__bekkers_pi"].reindex(cohort.index)
    linked = np.zeros(len(actions), dtype=bool)
    linked[np.flatnonzero(timed)] = links["frame_id"].notna().to_numpy()
    cohort["frame_present"] = pd.Series(linked, index=actions.index).reindex(cohort.index).to_numpy(dtype=bool)
    cohort = pd.concat([cohort, resolve_gk_distribution_geometry(actions, frames, links=links)], axis=1)
    cohort = apply_resolved_gk_geometry(cohort)
    cohort["action_type"] = cohort["type_id"].map(dict(enumerate(spadlconfig.actiontypes))).astype(object)
    cohort["action_result"] = cohort["result_id"].map(dict(enumerate(spadlconfig.results))).astype(object)
    cohort["data_source"] = provider
    cohort = cohort[np.isfinite(pd.to_numeric(cohort["time_seconds"]).to_numpy(dtype=np.float64))]
    cohort = cohort.sort_values(["game_id", "period_id", "time_seconds", "action_id"], kind="stable")
    keep = list(RETENTION_COHORT_COLUMNS) + (["time_source"] if "time_source" in cohort.columns else [])
    keep += ["frame_present"] if with_frame_present else []
    return cohort[keep].reset_index(drop=True)


def resolve_retention_model(provider: str, weights_dir: str | None = None):
    """Load the rho model for ``provider``, or from an explicit artifact dir.

    ``weights_dir`` exists for the ADR-036 two-leg SP5 re-run: leg 1 scores the CORRECTED cohort
    under the PRE-FIX rho, leg 2 under the retrained one, so the delta is attributable between
    "the origins moved" and "rho moved". It lives here, beside the cohort it scores (it has no Databricks code).
    """
    from pathlib import Path

    from silly_kicks.xtgk._retention import GkRetentionModel, variant_key_for_provider

    if weights_dir:
        return GkRetentionModel.load(Path(weights_dir))
    return GkRetentionModel.from_variant(variant_key_for_provider(provider))
