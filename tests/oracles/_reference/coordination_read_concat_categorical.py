# Group E oracle reference: `_read_concat_categorical` of scripts/_coordination_corpus.py at 6eee84ce, copied whole; body sha256=182946753c09b8760e372b5a4304485690128eb426b05e566d3b262ff67e3004
# ruff: noqa
# fmt: off
"""Oracle reference (group E projection spec, section 8 item 4): the legacy one-share read of the coordination
worker combine, as it stands at 6eee84ce (scripts/_coordination_corpus.py), copied whole. Main's reduces read
their combined tables through it (`combine_workers(..., categorical=True)`); the stage runner retired that
machinery, and `concat_categorical` is proven equal to it. Test-only.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _read_concat_categorical(paths: list[Path]) -> pd.DataFrame:
    """Read + concat per-worker shares with the string columns as a SHARED sorted ``CategoricalDtype``
    (reduce-memory, rev 3). Each share's string columns are read dictionary-encoded (pyarrow) -> ``category``
    (so the wide object melt is never materialised); the per-share categories are unioned and SORTED so
    ``sort_values``/``groupby`` order matches the object path exactly -- NOT append-order ``union_categoricals``.
    The concat stays categorical; a downstream reduce must be categorical-safe (``observed=True`` etc.)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    frames: list[pd.DataFrame] = []
    cats: dict[str, set] = {}
    for p in paths:
        schema = pq.read_schema(p)
        str_cols = [
            n
            for n, t in zip(schema.names, schema.types, strict=True)
            if pa.types.is_string(t) or pa.types.is_large_string(t)
        ]
        df = pq.read_table(p, read_dictionary=str_cols).to_pandas()
        if not len(df):
            continue
        for c in str_cols:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                cats.setdefault(c, set()).update(df[c].cat.categories.tolist())
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    dtypes = {c: pd.CategoricalDtype(categories=sorted(v), ordered=False) for c, v in cats.items()}
    for df in frames:
        for c, dt in dtypes.items():
            if c in df.columns:
                df[c] = df[c].astype(dt)
    return pd.concat(frames, ignore_index=True)
