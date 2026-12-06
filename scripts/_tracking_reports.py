"""The SkillCorner `TrackingConversionReport` as one JSON-safe row and back (refit 4.144.0).

The tracking-corpus stager writes one row per SkillCorner match (`report_row`); the staged match source reads it back
(`report_from_row`), field by field. Its own module so an HF job's closure reaches it without the stager's lazy pining
import.
"""

from __future__ import annotations

import dataclasses
import json

#: The report's map fields and their (key, value) types; `derived_gk_picks` has a pair key (written as a triple).
_MAP_FIELDS: dict[str, tuple[type, type]] = {
    "frame_coverage_per_period": (int, float),
    "ball_out_seconds_per_period": (int, float),
    "nan_rate_per_column": (str, float),
}


def report_row(report) -> dict:
    """A `TrackingConversionReport` as one JSON-safe row: scalars as they are, a map or a set as sorted JSON."""
    row: dict = {}
    for f in dataclasses.fields(report):
        v = getattr(report, f.name)
        if f.name in _MAP_FIELDS:
            row[f.name] = json.dumps(sorted([str(k), float(x)] for k, x in v.items()))
        elif f.name == "derived_gk_picks":
            row[f.name] = json.dumps(sorted([str(a), str(b), [str(i) for i in x]] for (a, b), x in v.items()))
        elif isinstance(v, (set, frozenset)):
            row[f.name] = json.dumps(sorted(str(x) for x in v))
        else:
            row[f.name] = v
    return row


def report_from_row(row) -> object:
    """The `TrackingConversionReport` of one ``reports`` row (the inverse of `report_row`, field by field)."""
    from silly_kicks.tracking.schema import TrackingConversionReport

    kw: dict = {}
    for f in dataclasses.fields(TrackingConversionReport):
        v = row[f.name]
        if f.name in _MAP_FIELDS:
            kt, vt = _MAP_FIELDS[f.name]
            kw[f.name] = {kt(k): vt(x) for k, x in json.loads(v)}
        elif f.name == "derived_gk_picks":
            kw[f.name] = {(a, b): list(x) for a, b, x in json.loads(v)}
        elif f.type is set:
            kw[f.name] = set(json.loads(v))
        elif f.type in (int, float, bool):
            kw[f.name] = f.type(v)
        else:
            kw[f.name] = v
    return TrackingConversionReport(**kw)
