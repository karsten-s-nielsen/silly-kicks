"""The trainers' side of the ``detection_off`` control switch (refit 4.144.0, spec 5.10).

One CLI parameter, one counter shape and one report, shared by the five trainers that carry the switch (ghost-GK,
ghost-outfield, receiver, xShot, xCross). The library side -- which providers each model can switch, and the shared
non-raising seam -- is :mod:`silly_kicks.tracking._provider_visibility` (``MAIN_DETECTION_OFF``,
``validate_detection_off``, ``detection_aware_provider``).

The parameter's value is a canonical string (sorted, comma-separated, ``""`` for the empty set) so it can sit in a
stage token as it is; :func:`parse_detection_off` turns it into the frozenset the library takes.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from scripts._stages import Param


def detection_off_arg(value: str) -> str:
    """The CLI value as its canonical string: the providers sorted and comma-joined; refused when a name is not a
    detection-aware provider (the per-model check is :func:`parse_detection_off`)."""
    from silly_kicks.tracking._provider_visibility import _DETECTION_AWARE_PROVIDERS

    names = sorted({v.strip() for v in str(value).split(",") if v.strip()})
    bad = [n for n in names if n not in _DETECTION_AWARE_PROVIDERS]
    if bad:
        raise ValueError(f"detection_off: {bad} are not detection-aware providers {sorted(_DETECTION_AWARE_PROVIDERS)}")
    return ",".join(names)


#: The control switch of a retrain: the providers this fit reads as fully observed. ``""`` (the default)
#: is the G fit, every detection rule of this cycle on; a control sets ``MAIN_DETECTION_OFF`` of its model.
DETECTION_OFF_PARAM = Param(
    "detection_off",
    detection_off_arg,
    "",
    help="comma-separated providers read as fully observed (the control fit; spec 5.10). Default: none",
)


def parse_detection_off(value: str, *, model: str) -> frozenset[str]:
    """The parameter's providers as the frozenset the library takes, refused when ``model`` cannot switch one."""
    from silly_kicks.tracking._provider_visibility import validate_detection_off

    return validate_detection_off([v for v in detection_off_arg(value).split(",") if v], model=model)


def detection_counters(provider: str, keep: np.ndarray, *, unit: str) -> dict[str, dict[str, int]]:
    """One unit's ``for_each`` counters (dict counters merge by summing, ``scripts._driver._merge_counters``): the
    rows before and after the detected-row filter for ``provider``, and the unit itself when it keeps no row (a
    unit with 0 detected rows is reported with its count, never skipped silently)."""
    n_before = len(keep)
    n_after = int(np.count_nonzero(keep))
    return {
        "detection_rows_before": {provider: n_before},
        "detection_rows_after": {provider: n_after},
        "zero_detected_units": {unit: n_before} if n_before and not n_after else {},
    }


def detection_report(totals: Mapping, detection_off: frozenset[str]) -> dict:
    """The fit's detection record for its ``metrics.json`` and its model card: its ``detection_off`` set, the
    training rows before and after the detected-row filter and the detected share per provider, and the units with 0
    detected rows (with their row counts)."""
    before = dict(totals.get("detection_rows_before", {}))
    after = dict(totals.get("detection_rows_after", {}))
    per_provider = {
        p: {
            "rows_before": int(before[p]),
            "rows_after": int(after.get(p, 0)),
            "detected_share": (float(after.get(p, 0)) / float(before[p])) if before[p] else float("nan"),
        }
        for p in sorted(before)
    }
    return {
        "detection_off": sorted(detection_off),
        "per_provider": per_provider,
        "zero_detected_units": dict(sorted(dict(totals.get("zero_detected_units", {})).items())),
    }


def detected_rows_mask(
    rows: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    keys: list[str],
    provider: str,
    model: str,
    detection_off: frozenset[str],
) -> np.ndarray:
    """Per training row: was the player it targets detected in its frame? (spec 5.10.)

    For a model with no detection rule of ``main`` (ghost-outfield, receiver) the rule is new, and it applies only to
    a provider that the model can switch (``MAIN_DETECTION_OFF[model]``, Gradient Sports) and that ``detection_off``
    does not read as fully observed; every other provider keeps every row, as on ``main``. ``rows`` and ``frames``
    join on ``keys`` (dtype-safe, ``align_join_keys``; one frame row per key, else it raises); a row with no frame row,
    or whose flag is null, reads as undetected. The all-null rule of ``detected_mask`` (ADR-109) holds.
    """
    from silly_kicks.id_compat import align_join_keys
    from silly_kicks.tracking._provider_visibility import (
        MAIN_DETECTION_OFF,
        _detection_discarded_message,
        detected_mask,
    )

    if provider not in MAIN_DETECTION_OFF[model] - detection_off:
        return np.ones(len(rows), dtype=bool)
    if "visibility" not in frames.columns:
        raise ValueError(_detection_discarded_message(provider))
    players = frames.loc[~frames["is_ball"].astype(bool), [*keys, "visibility"]]
    left, right = align_join_keys(rows[keys].reset_index(drop=True), players, list(keys))
    joined = left.merge(right, on=list(keys), how="left", validate="many_to_one")
    detected_mask(players["visibility"], provider=provider)  # the all-null rule over the frames, not the join
    return joined["visibility"].fillna(False).astype(bool).to_numpy()
