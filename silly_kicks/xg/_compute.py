"""``compute_xg`` and ``add_xg`` (the library xG spec, docs/superpowers/specs/2026-11-23-library-xg-model-design.md,
section 5.1): one variant per call, the penalty constant for every penalty, NaN where the chosen variant cannot score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from silly_kicks._nan_safety import nan_safe_enrichment
from silly_kicks.id_compat import canonical_id_series
from silly_kicks.xg._columns import XG_COLUMNS, XG_KEYS, XG_SOURCE_VALUES, XG_VARIANTS
from silly_kicks.xg._features import context_features, geometric_features
from silly_kicks.xg._model import XGModel

_SHOT_TYPE_IDS = frozenset(spadlconfig.actiontype_id[t] for t in ("shot", "shot_penalty", "shot_freekick"))
_PENALTY = spadlconfig.actiontype_id["shot_penalty"]


def _resolve_variant(variant: str | None, frames: pd.DataFrame | None, scenes: pd.DataFrame | None) -> str:
    if frames is not None and scenes is not None:
        raise ValueError("give frames or scenes, not both: one call scores every shot with one scene source")
    has_scene_source = frames is not None or scenes is not None
    resolved = variant if variant is not None else ("shot_context" if has_scene_source else "geometric")
    if resolved not in XG_VARIANTS:
        raise ValueError(f"unknown xG variant {resolved!r}; expected one of {XG_VARIANTS}")
    if resolved == "shot_context" and not has_scene_source:
        raise ValueError("the shot_context variant needs frames or scenes")
    if resolved == "geometric" and has_scene_source:
        raise ValueError("the geometric variant reads the events only: give no frames and no scenes")
    return resolved


def _score(
    actions: pd.DataFrame,
    frames: pd.DataFrame | None,
    scenes: pd.DataFrame | None,
    variant: str | None,
    model: XGModel,
    home_team_id: object | None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """The shot rows' positions in ``actions`` and their xG columns (keys first), in the order of ``actions``."""
    resolved = _resolve_variant(variant, frames, scenes)
    if model.variant != resolved:
        raise ValueError(f"the model is the {model.variant!r} variant; this call's variant is {resolved!r}")
    is_shot = actions["type_id"].isin(_SHOT_TYPE_IDS).to_numpy()
    shots = actions[is_shot]
    penalty = (shots["type_id"] == _PENALTY).to_numpy()
    if penalty.any() and model.penalty_rate is None:
        raise ValueError("the xG model carries no penalty_rate, and the actions hold a penalty")
    masked = pd.array([pd.NA] * len(shots), dtype="Int64")
    if resolved == "geometric":
        features = geometric_features(shots)
    else:
        per_frame = None
        if scenes is None:  # one pass over the frames: the scenes and each shot's frame (its masked count)
            from silly_kicks.xg._scene import _frame_pass

            del home_team_id  # the goal is resolved from the keepers
            scenes, per_frame = _frame_pass(actions, frames, with_scenes=True)  # type: ignore[arg-type]
        features = context_features(shots, scenes)
        if per_frame is not None:  # the frame each shot reads: its count stands with or without a scene
            counts = dict(
                zip(
                    zip(canonical_id_series(per_frame["game_id"]), per_frame["action_id"], strict=True),
                    per_frame["n_masked_positions"],
                    strict=True,
                )
            )
            keys = zip(canonical_id_series(shots["game_id"]), shots["action_id"], strict=True)
            masked = pd.array([counts.get(k, pd.NA) for k in keys], dtype="Int64")
        elif len(scenes):
            per_shot = (
                scenes.assign(_g=canonical_id_series(scenes["game_id"]))
                .groupby(["_g", "action_id"], sort=False)["n_masked_positions"]
                .first()
            )
            keys = zip(canonical_id_series(shots["game_id"]), shots["action_id"], strict=True)
            masked = pd.array([per_shot.get(k, pd.NA) for k in keys], dtype="Int64")
    p = model.predict_proba(features)
    xg = np.where(penalty, model.penalty_rate if model.penalty_rate is not None else np.nan, p)
    source = np.where(penalty, "penalty_rate", np.where(np.isfinite(p), resolved, None)).astype(object)
    no_team = shots["team_id"].isna().to_numpy()
    xg[no_team] = np.nan
    source[no_team] = None
    out = pd.DataFrame(
        {
            "game_id": shots["game_id"].to_numpy(),
            "action_id": shots["action_id"].to_numpy(),
            "xg": xg.astype(np.float64),
            "xg_source": pd.Categorical(source, categories=list(XG_SOURCE_VALUES)),
            "xg_n_masked_positions": masked,
        }
    )
    return np.flatnonzero(is_shot), out[[*XG_KEYS, *XG_COLUMNS]]


@nan_safe_enrichment
def compute_xg(
    actions: pd.DataFrame,
    frames: pd.DataFrame | None = None,
    *,
    scenes: pd.DataFrame | None = None,
    variant: str | None = None,
    model: XGModel,
    home_team_id: object | None = None,
) -> pd.DataFrame:
    """The xG of each shot action: one row per shot (``shot``, ``shot_freekick``, ``shot_penalty``), in action order.

    Columns :data:`XG_KEYS` then :data:`XG_COLUMNS`. One variant per call: ``variant=None`` is ``geometric`` when
    neither ``frames`` nor ``scenes`` is given, else ``shot_context``; giving both is refused, and so is a ``model`` of
    the other variant. Under ``shot_context`` a shot with no usable scene gets NaN (never the geometric value). A
    penalty of any period gets the model's ``penalty_rate`` (``xg_source = "penalty_rate"``); a shot with a NaN
    ``team_id`` gets NaN (ADR-003). ``xg_n_masked_positions`` counts, under ``shot_context``, the positions the
    detection rule masked in the frame the shot reads, a shot left without a scene included (0 for a provider read as
    fully observed and for a freeze frame; ``<NA>`` where no frame was read, and under ``geometric``). With
    ``scenes`` passed in, the count comes from the scene rows, and a shot without a scene row is ``<NA>``: the scenes
    do not say whether its frame was read. ``model`` is required: no default model ships.

    Examples
    --------
    .. code-block:: python

        from silly_kicks.xg import XGModel, compute_xg
        model = XGModel.load("runs/xg/geometric")  # a model your own run fitted
        xg = compute_xg(actions, model=model)
    """
    _index, out = _score(actions, frames, scenes, variant, model, home_team_id)
    return out.reset_index(drop=True)


@nan_safe_enrichment
def add_xg(
    actions: pd.DataFrame,
    frames: pd.DataFrame | None = None,
    *,
    scenes: pd.DataFrame | None = None,
    variant: str | None = None,
    model: XGModel,
    home_team_id: object | None = None,
) -> pd.DataFrame:
    """``actions`` with the :data:`XG_COLUMNS` appended: the xG of each shot (as :func:`compute_xg`), NaN and ``<NA>``
    on every other row. Pure: ``actions`` is not mutated. An ``actions`` frame that already holds one of the three
    columns is refused (rename the provider's own ``xg`` first).

    Examples
    --------
    .. code-block:: python

        from silly_kicks.xg import add_xg
        enriched = add_xg(actions, frames, model=context_model)
    """
    clash = [c for c in XG_COLUMNS if c in actions.columns]
    if clash:
        raise ValueError(f"actions already hold {clash}: add_xg does not replace a column; rename it first")
    positions, scored = _score(actions, frames, scenes, variant, model, home_team_id)
    out = actions.copy()
    xg = np.full(len(out), np.nan)
    source = np.full(len(out), None, dtype=object)
    masked = np.full(len(out), pd.NA, dtype=object)
    xg[positions] = scored["xg"].to_numpy()
    source[positions] = scored["xg_source"].astype(object).to_numpy()
    masked[positions] = scored["xg_n_masked_positions"].astype(object).to_numpy()
    out["xg"] = xg
    out["xg_source"] = pd.Categorical(source, categories=list(XG_SOURCE_VALUES))
    out["xg_n_masked_positions"] = pd.array(masked, dtype="Int64")
    return out
