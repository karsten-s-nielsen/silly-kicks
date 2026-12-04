"""The xG output contract (the library xG spec, docs/superpowers/specs/2026-11-23-library-xg-model-design.md,
section 5.1); ``silly_kicks.metric_contracts`` mirrors it."""

from __future__ import annotations

#: The columns ``add_xg`` appends and ``compute_xg`` emits after its keys, with their dtypes.
XG_COLUMNS: dict[str, str] = {"xg": "float64", "xg_source": "category", "xg_n_masked_positions": "Int64"}

#: ``compute_xg``'s grain: one row per shot action.
XG_KEYS: tuple[str, ...] = ("game_id", "action_id")

#: The value column of the family (``xg_source`` and ``xg_n_masked_positions`` are its provenance).
XG_METRIC_COLUMNS: tuple[str, ...] = ("xg",)

#: The closed vocabulary of ``xg_source``: the variant that scored the shot, or the penalty constant.
XG_SOURCE_VALUES: tuple[str, ...] = ("geometric", "shot_context", "penalty_rate")

#: The two variants; one call scores every shot with one of them.
XG_VARIANTS: tuple[str, ...] = ("geometric", "shot_context")
