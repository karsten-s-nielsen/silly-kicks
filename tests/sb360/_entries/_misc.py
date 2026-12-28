"""SB360 verdicts -- misc family.

Observations and applicability classes are TRANSCRIBED FROM EXECUTION; only a
human writes an adjudication or a rationale.
"""

from __future__ import annotations

import silly_kicks.tracking as T
from tests.sb360 import _calls as C
from tests.sb360._registry import ADAPTERS, AxisVerdict, _entry

_COVERAGE_COLS = (
    "detected_share_own_outfield",
    "detected_share_opponent_outfield",
    "own_keeper_detected",
    "opponent_keeper_detected",
    "actor_detected",
    "ball_detected",
    "detection_coverage_source",
)


def _coverage(column: str, *, keepers: bool = True) -> AxisVerdict:
    """The verdict of one column of ``add_detection_coverage``: it is the same on each axis but for the keepers."""
    if column.startswith("detected_share"):
        return AxisVerdict(
            "all_nan",
            "honest_nan",
            rationale=(
                "A picture of StatsBomb 360 holds the players in the view of the camera alone. How many of the others "
                "were seen has no answer there, so the share is missing."
            ),
        )
    if column == "detection_coverage_source":
        return AxisVerdict(
            "differs",
            "differs_by_design",
            rationale=(
                "A provenance column: it says which rule answered. It reads freeze_frame on a picture and all_seen on "
                "the stream. [measured cause=provider]"
            ),
        )
    if column.endswith("keeper_detected") and not keepers:
        return AxisVerdict(
            "no_signal",
            "not_exercised",
            rationale="By construction: this roster has no keeper in either leg. [measured cause=n/a]",
        )
    return AxisVerdict("identical", "works")


_entry(
    "add_detection_coverage",
    C.generic(T.add_detection_coverage),
    columns=_COVERAGE_COLS,
    velocity={c: _coverage(c) for c in _COVERAGE_COLS},
    visibility={
        "gk_absent": {c: _coverage(c, keepers=False) for c in _COVERAGE_COLS},
        "defender_absent": {c: _coverage(c) for c in _COVERAGE_COLS},
        "gk_one_end": {c: _coverage(c) for c in _COVERAGE_COLS},
    },
    applicability={c: "no_support" for c in _COVERAGE_COLS},
    applicability_deltas={c: {"extreme": 0.0, "near": 0.0} for c in _COVERAGE_COLS},
)

_entry(
    "add_visible_area_coverage",
    ADAPTERS["add_visible_area_coverage"](T.add_visible_area_coverage),
    columns=(
        "visible_area_fraction",
        "visible_area_source",
    ),
    velocity={
        "visible_area_fraction": AxisVerdict("identical", "works"),
        "visible_area_source": AxisVerdict("identical", "works"),
    },
    visibility={
        "gk_absent": {
            "visible_area_fraction": AxisVerdict("identical", "works"),
            "visible_area_source": AxisVerdict("identical", "works"),
        },
        "defender_absent": {
            "visible_area_fraction": AxisVerdict("identical", "works"),
            "visible_area_source": AxisVerdict("identical", "works"),
        },
        "gk_one_end": {
            "visible_area_fraction": AxisVerdict("identical", "works"),
            "visible_area_source": AxisVerdict("identical", "works"),
        },
    },
    applicability={
        "visible_area_fraction": "no_support",
        "visible_area_source": "no_support",
    },
    applicability_deltas={
        "visible_area_fraction": {"extreme": 0.0, "near": 0.0},
        "visible_area_source": {"extreme": 0.0, "near": 0.0},
    },
)
