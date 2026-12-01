"""The library xG: the logic of a geometric and a shot-context expected-goals model, with no fitted weights (the
library xG spec, docs/superpowers/specs/2026-11-23-library-xg-model-design.md).

:func:`compute_xg` / :func:`add_xg` score shots with an :class:`XGModel` that your own run fitted (``model`` is
required: no default model ships). The shot scene (one row per shot and player, goal-relative) has two reductions:
from tracking frames (:func:`shot_scenes_from_frames`) and from a StatsBomb shot freeze frame
(:func:`shot_scenes_from_freeze_frames`, over :func:`silly_kicks.providers.statsbomb.parse_shot_freeze_frames`).
``silly_kicks.xg`` imports ``silly_kicks.tracking`` inside the functions of the shot-context path only;
``silly_kicks.tracking`` never imports it.
"""

from __future__ import annotations

from ._columns import XG_COLUMNS, XG_KEYS, XG_METRIC_COLUMNS, XG_SOURCE_VALUES, XG_VARIANTS
from ._compute import add_xg, compute_xg
from ._config import XGConfig
from ._features import XG_CONTEXT_FEATURES, XG_GEOMETRIC_FEATURES
from ._model import XGModel
from ._scene import shot_scenes_from_frames, shot_scenes_from_freeze_frames

__all__ = [
    "XG_COLUMNS",
    "XG_CONTEXT_FEATURES",
    "XG_GEOMETRIC_FEATURES",
    "XG_KEYS",
    "XG_METRIC_COLUMNS",
    "XG_SOURCE_VALUES",
    "XG_VARIANTS",
    "XGConfig",
    "XGModel",
    "add_xg",
    "compute_xg",
    "shot_scenes_from_frames",
    "shot_scenes_from_freeze_frames",
]
