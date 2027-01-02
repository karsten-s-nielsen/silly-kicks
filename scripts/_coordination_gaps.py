"""How long a player may be out of the picture before the run of the player ends: the rule of ``max_detection_gap_s``.

The library fills a gap in a run with a straight line and then filters the run. A phase needs a position whose error is
small against the swing of the player. So each candidate is judged on its own band of gaps, those longer than the
candidate before it: the error of the position that the library reads, divided by the swing. The matches are fully
observed ones in which a broadcast camera hides players.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

import scripts._coordination_thresholds as thr


def _longest(bands: pd.DataFrame) -> tuple[float | None, str | None]:
    """The longest candidate whose band passes, with each shorter band, and why the search ended there."""
    longest = None
    for candidate, own in bands.groupby("candidate_s", sort=True, observed=True):
        for (camera, axis), rows in own.groupby(["camera", "axis"], sort=True, observed=True):
            where = f"at {candidate} s, camera of {camera}, axis {axis}"
            ratios = (rows["error"] / rows["swing"])[rows["n_gaps"] >= thr.DETECTION_GAP_MIN_GAPS].dropna()
            if len(ratios) < thr.OCCLUSION_MIN_MATCHES_PER_BIN:
                return longest, f"no estimate {where}: {len(ratios)} matches"
            ratio = float(ratios.median())
            if not ratio <= thr.DETECTION_GAP_ERROR_LIMIT:
                return longest, f"error of {ratio:.2f} of the swing {where}"
        longest = float(str(candidate))
    return longest, None


def detection_gap_rule(bands: pd.DataFrame, no_width: Mapping[str, str]) -> dict[str, Any]:
    """``max_detection_gap_s`` from the ``detection_gap_errors`` of each match and camera, with the rows that it rests
    on. The shortest result with one match left out counts. ``no_width`` names each camera that has no width and the
    reason: it has no estimate, so the shortest candidate stays for all."""
    if no_width or not len(bands):
        reasons = [f"no estimate, camera of {name}: {reason}" for name, reason in no_width.items()]
        why = "; ".join(reasons) or "no estimate: no camera"
        found: list[float | None] = [None, None]
    else:
        longest, why = _longest(bands)
        matches = sorted(bands["match_id"].unique())
        found = [longest, *(_longest(bands[bands["match_id"] != m])[0] for m in matches)]
    results = [thr.DETECTION_GAP_CANDIDATES[0] if v is None else v for v in found]
    return {
        "max_detection_gap_s": min(results),
        "why": why,
        "one_match_out": [min(results[1:]), max(results[1:])],
        "bands": bands.drop(columns="provider", errors="ignore").to_dict("records"),
    }
