"""ADR-111 corpus no-flip gate: the production coordination numerics against the as-built reference numerics.

The owner's HARD GATE for the pre-authorised numerics changes (2026-09-28) -- the D2(b) surrogate identities (spec 7.9:
relative phase by one circular cross-correlation per segment, cross-correlation by the circular FFT identity with its
exact edge correction) and the D4 cluster/team-sync arithmetic (explicit real arithmetic, sequential sums, two-pass
Pearson; numba == numpy). On the full TF-58 corpus, with the parameters that the pipeline derives, no source token may
flip, no surrogate percentile may cross a decision threshold and no value may change between NaN and finite, between the
reference numerics (``SILLY_KICKS_COORDINATION_REFERENCE_NUMERICS=1``: the direct per-draw nulls and the as-built
cluster arithmetic) and production. A violation STOPS the rollout: it is a real behaviour change for the owner to rule
on, never shipped under the pre-authorisation. Every other float column's max |delta| is reported beside the verdict
(the owner's rule: the measured number goes on record, not only the bound).

``scripts.validate_team_coordination`` runs :func:`numerics_match` for each match (the stage ``numerics``) and writes
:func:`reduce_numerics` as ``numerics_noflip.json``. A unit holds AGGREGATES ONLY (per table x column: rows compared,
source-token flips, NaN-pattern changes, percentiles changed, threshold crossings, max |delta|), never a row of a match
(ADR-038).
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator

import numpy as np
import pandas as pd

from scripts._coordination_bars import without_bars
from scripts._coordination_corpus import RESULT_TABLES, match_tables
from silly_kicks.coordination import CoordinationParams
from silly_kicks.coordination._compute import REFERENCE_NUMERICS_ENV

#: The surrogate-percentile decision thresholds a percentile may not cross: the two-sided 2.5 %/5 % tails and the
#: median. (A percentile moving WITHOUT crossing one is counted and reported, not gated.)
PERCENTILE_THRESHOLDS = (0.025, 0.05, 0.5, 0.95, 0.975)
#: The compared tables: every metric table ``match_tables`` melts (the window table carries no numerics).
COMPARED_TABLES = tuple(t for t in RESULT_TABLES if t != "windows")

_LEAD = ("provider", "match_id", "variant", "table")
_AGG_COLUMNS = [
    "table",
    "column",
    "n",
    "n_compared",  # rows actually compared: NaN-NaN cells excluded for float columns (review A-55)
    "source_flips",
    "nan_changes",
    "pct_changed",
    "crossings",
    "max_abs_dev",
]


@contextlib.contextmanager
def reference_numerics() -> Iterator[None]:
    """Score under the as-built reference numerics inside the block; the prior environment is restored after."""
    prior = os.environ.get(REFERENCE_NUMERICS_ENV)
    os.environ[REFERENCE_NUMERICS_ENV] = "1"
    try:
        yield
    finally:
        if prior is None:
            os.environ.pop(REFERENCE_NUMERICS_ENV, None)
        else:
            os.environ[REFERENCE_NUMERICS_ENV] = prior


def _tokens(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "<NA>")


def compare_numerics(reference: pd.DataFrame, production: pd.DataFrame) -> pd.DataFrame:
    """Aggregate comparison of one match's ``match_tables`` frames under the two numerics (same rows, same order).

    One row per (table, column) the table fills: rows compared ``n``; for ``*_source`` columns the token flips; for
    float columns the NaN-pattern changes and the max |delta| over rows finite in both; for ``*_percentile`` columns
    also the percentiles changed and the crossings of each of :data:`PERCENTILE_THRESHOLDS`. Any other column (the
    keys, the counts) must be identical -- a difference raises, since the two legs would describe different rows.
    """
    rows: list[dict[str, object]] = []
    for table in COMPARED_TABLES:
        ref = reference[reference["table"] == table].reset_index(drop=True)
        new = production[production["table"] == table].reset_index(drop=True)
        if len(ref) != len(new):
            raise ValueError(f"{table}: {len(ref)} reference rows vs {len(new)} production rows")
        if not len(ref):
            continue
        for col in ref.columns:
            if col in _LEAD or not (ref[col].notna().any() or new[col].notna().any()):
                continue  # a lead column, or another table's column (NaN throughout the melted union)
            a, b = ref[col], new[col]
            entry: dict[str, object] = dict.fromkeys(_AGG_COLUMNS, 0)
            # n = rows in the table; n_compared = rows that actually carry a value for this column (NaN-NaN cells of
            # the melted union are not a comparison). A source/token column compares every row (A-55).
            entry.update({"table": table, "column": col, "n": len(ref), "n_compared": len(ref), "max_abs_dev": 0.0})
            if col.endswith("_source"):
                entry["source_flips"] = int((_tokens(a) != _tokens(b)).sum())
            elif a.dtype == np.float64 and b.dtype == np.float64:
                x, y = a.to_numpy(dtype=np.float64), b.to_numpy(dtype=np.float64)
                entry["nan_changes"] = int((np.isnan(x) != np.isnan(y)).sum())
                entry["n_compared"] = int((~np.isnan(x) | ~np.isnan(y)).sum())  # finite in at least one leg
                both = ~np.isnan(x) & ~np.isnan(y)
                if both.any():
                    entry["max_abs_dev"] = float(np.max(np.abs(x[both] - y[both])))
                if col.endswith("_percentile"):
                    entry["pct_changed"] = int((x[both] != y[both]).sum())
                    entry["crossings"] = sum(
                        int(((x[both] >= thr) != (y[both] >= thr)).sum()) for thr in PERCENTILE_THRESHOLDS
                    )
            elif not _tokens(a).equals(_tokens(b)):
                raise ValueError(f"{table}.{col}: the reference and production legs describe different rows")
            else:
                continue  # an identical key/count column: nothing to aggregate
            rows.append(entry)
    return pd.DataFrame(rows, columns=_AGG_COLUMNS)


def numerics_match(loaded, params: CoordinationParams, n_surrogates: int) -> pd.DataFrame:
    """One match's aggregate comparison: ``match_tables`` under the reference numerics, then under production. Both run
    with no bar: a withheld row compares nothing."""
    params = without_bars(params)
    with reference_numerics():
        ref = match_tables(loaded, params, n_surrogates=n_surrogates)
    agg = compare_numerics(ref, match_tables(loaded, params, n_surrogates=n_surrogates))
    agg.insert(0, "match_id", str(loaded.match_id))
    agg.insert(0, "provider", loaded.provider)
    return agg


def reduce_numerics(agg: pd.DataFrame) -> dict:
    """Corpus totals per (table, column) and per provider, and the gate verdict (``no_flip``): True only when at least
    one match was compared and there is no source-token flip, no percentile threshold crossing and no NaN-pattern
    change anywhere."""
    n_matches = int(agg[["provider", "match_id"]].drop_duplicates().shape[0]) if len(agg) else 0

    def _totals(frame: pd.DataFrame, by: list[str]) -> list[dict]:
        if not len(frame):
            return []
        grouped = frame.groupby(by, sort=True, observed=True)
        out = grouped[["n", "n_compared", "source_flips", "nan_changes", "pct_changed", "crossings"]].sum()
        out["max_abs_dev"] = grouped["max_abs_dev"].max()
        return [
            {**dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True)), **row}
            for key, row in out.to_dict(orient="index").items()
        ]

    flips = int(agg["source_flips"].sum()) if len(agg) else 0
    crossings = int(agg["crossings"].sum()) if len(agg) else 0
    nan_changes = int(agg["nan_changes"].sum()) if len(agg) else 0
    return {
        "no_flip": bool(n_matches > 0 and flips == 0 and crossings == 0 and nan_changes == 0),
        "n_matches": n_matches,
        "n_values_compared": int(agg["n_compared"].sum()) if len(agg) else 0,  # NaN-NaN cells excluded (A-55)
        "n_cells_total": int(agg["n"].sum()) if len(agg) else 0,
        "source_flips": flips,
        "percentile_threshold_crossings": crossings,
        "nan_pattern_changes": nan_changes,
        "percentiles_changed": int(agg["pct_changed"].sum()) if len(agg) else 0,
        "percentile_thresholds": list(PERCENTILE_THRESHOLDS),
        "by_column": _totals(agg, ["table", "column"]),
        "by_provider": _totals(agg, ["provider"]),
    }


def contract_inputs() -> dict:
    """The symbols that the verdict depends on (ADR-056), a part of the input contract of the pipeline."""
    return {
        "percentile_thresholds": list(PERCENTILE_THRESHOLDS),
        "compared_tables": list(COMPARED_TABLES),
        "reference_env": REFERENCE_NUMERICS_ENV,
    }
