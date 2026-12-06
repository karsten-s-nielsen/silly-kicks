"""The pandas-major-invariant hash of a probe frame (ADR-057).

A trained artifact stores the SHA-256 of the probe frame that its load-time check recomputes: the feature contract
(ADR-050, ``_feature_contract.feature_contract``), the chirality fingerprint (ADR-040,
``_chirality.chirality_fingerprint``) and the ghost-outfield blocks (``_ghost_outfield``). All three hash through
:func:`canonical_frame_sha`, so the digest is the same on pandas 2 and pandas 3.
"""

from __future__ import annotations

import hashlib
import json
import math

import pandas as pd


def canonical_frame_sha(frame: pd.DataFrame) -> str:
    """SHA-256 of the probe frame, pandas-major-INVARIANT (ADR-057).

    ``frame.to_dict("records")`` yields native Python scalars on pandas 2 but numpy scalars on
    pandas 3, and ``json.dumps(..., default=str)`` then serializes a native float as the JSON number
    ``10.0`` but a numpy float (routed through ``default=str``) as the JSON STRING ``"10.0"`` -- a
    different digest per pandas major. A bundled artifact whose probe hash was recorded under one
    major would then fail its load-time check under the other, and CI spans both majors (ADR-057).
    Coercing every value to a native scalar with ``.item()`` before serializing makes the digest
    identical across majors; on pandas 2 it reproduces the digest that the bundled artifacts store
    (``9f17a54c...`` feature contract, ``60ac605a...`` chirality, ``aa21057f...`` ghost outfield), so
    the form is backward-compatible with NO metadata regeneration.
    """

    def _native(v: object) -> object:
        # A missing value has THREE representations across pandas majors -- the probe's ball row
        # carries team_id/player_id = None, which stays None on pandas 2 (JSON ``null``) but coerces
        # to a float NaN on pandas 3 (JSON ``NaN``); nullable columns can also yield pd.NA. Collapse
        # all of them to a single canonical None FIRST, so the digest is identical across majors
        # (None-vs-NaN is the gap .item() alone does not bridge -- the r4 review finding). The values
        # come from ``to_dict("records")`` so each is a scalar; the guard is belt-and-braces against
        # pd.isna returning an array (which would make ``bool`` raise).
        if v is None or v is pd.NA:
            return None
        # float NaN covers both native ``float('nan')`` and ``np.float64('nan')`` (np.float64 subclasses
        # float), which is what a None id becomes on pandas 3. Guarded by isinstance so non-numeric
        # values (the string ids) never reach math.isnan.
        if isinstance(v, float) and math.isnan(v):
            return None
        # numpy scalars carry .item() -> native Python; native scalars pass through unchanged.
        item = getattr(v, "item", None)
        return item() if callable(item) else v

    records = [{k: _native(v) for k, v in rec.items()} for rec in frame.to_dict("records")]
    return hashlib.sha256(json.dumps(records, sort_keys=True, default=str).encode()).hexdigest()
