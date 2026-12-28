"""The xG of each shot of a table of actions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from silly_kicks._nan_safety import nan_safe_enrichment
from silly_kicks.xg._features import SHOTS, xg_features
from silly_kicks.xg._model import XGModel

#: The columns that :func:`add_xg` adds, with their types.
XG_COLUMNS: dict[str, Any] = {"xg": "float64", "xg_source": "object", "xg_reads_estimate": "boolean"}


@nan_safe_enrichment
def add_xg(actions: pd.DataFrame, frames: pd.DataFrame | None = None, *, model: XGModel) -> pd.DataFrame:
    """Return ``actions`` with the xG of each shot: the probability that the shot is a goal.

    Args:
        actions: The SPADL actions of a match or of more matches (:func:`~silly_kicks.xg.xg_features`).
        frames: The frames of the players. A model of the variant ``"players"`` needs them.
        model: A fitted model. The library ships none.

    Returns:
        A new DataFrame with three more columns. ``xg`` is NaN for an action that is no shot, for a shot of no known
        team and for a shot whose features are not known: a model of the players never gives the value of the place
        alone. ``xg_source`` is the variant of the model, or ``"penalty_rate"``. ``xg_reads_estimate`` is
        true where the xG of the shot reads the place of a defender or of the keeper whom the provider estimated and no
        camera saw. It is missing where the xG reads no player: a model of the place, a penalty and a shot with no xG.

    Raises:
        ValueError: if ``actions`` has one of the columns already (a provider's own xG is not replaced), or if a model
            of the players gets no frames.

    Examples
    --------
    Give each shot of a match an xG::

        from silly_kicks.xg import XGModel, add_xg

        actions = add_xg(actions, frames, model=XGModel.load("my_xg"))
    """
    held = [name for name in XG_COLUMNS if name in actions.columns]
    if held:
        raise ValueError(f"add_xg: the actions hold {held} already; rename the provider's own xG first")
    if (frames is None) == (model.variant == "players"):
        need = "needs the" if frames is None else "reads no"
        raise ValueError(f"add_xg: a model of the variant {model.variant!r} {need} frames")
    features, at = xg_features(actions, frames), np.flatnonzero(actions["type_id"].isin(SHOTS))
    xg = np.where(actions["team_id"].notna().to_numpy()[at], model.predict(features), np.nan)
    source = np.where(np.isnan(xg), None, np.where(features["is_penalty"], "penalty_rate", model.variant))
    estimate = features["xg_reads_estimate"].where(source == model.variant)
    out = actions.copy()
    for (name, dtype), values in zip(XG_COLUMNS.items(), (xg, source, estimate), strict=True):
        column = np.full(len(out), None, dtype=object)
        column[at] = values
        out[name] = pd.Series(column, index=out.index).astype(dtype)
    return out
