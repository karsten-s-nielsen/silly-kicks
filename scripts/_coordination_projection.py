"""The Group E read-side projection (refit 4.144.0; spec
docs/superpowers/specs/2026-11-23-group-e-map-side-projection-design.md section 4.1; owner rulings 32 and 35).

A coordination pass's unit keeps EVERY cell of its long frame, compressed: `blob_unit` turns the frame into a one-row
frame whose one ``bytes`` cell is the whole frame as one parquet file, with -- in the file's key-value metadata -- each
string column's values in first-appearance order over the whole frame. A consumer then reads only what it needs:
`read_table` decodes a table's columns from each unit (parquet only through `scripts._parquet_bytes`, the read gate),
keeps the rows of that table that match a predicate, concatenates the units once, and casts each string column with
the units' value lists merged in key order.

The result equals what main's combine gave the consumer -- `concat_categorical` over the units, then `split_tables` --
values, dtypes and category ORDER: a string column's categories are its values in first appearance over ALL tables'
rows, units in order (the lists are taken over the whole unprojected frame, so a row predicate cannot move a value); a
categorical with one dtype in every unit keeps it; and, as in main, a non-string value in a column that another unit
holds as strings becomes NaN (owner ruling 40 fixes that after this projection lands).
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence

import pandas as pd

from scripts._coordination_corpus import LEAD_COLUMNS, TABLE_COLUMNS, is_string_column
from scripts._parquet_bytes import schema_from_parquet_bytes, table_from_parquet_bytes

#: The one column of a blob unit's result.
BLOB_COLUMN = "blob"
#: The parquet key-value metadata key of a blob's string-column lists.
_ORDER_KEY = b"silly_kicks.coordination.string_columns"
#: A construct bucket's key-value metadata key of its columns' pandas extension dtypes.
_EXT_KEY = b"silly_kicks.coordination.ext"
#: The per-unit stage seconds (`_coordination_corpus.UNIT_TIMING`), never part of a table read.
_TIMING = "_unit_stage_seconds"

#: The keys a hypothesis joins a family row to its window row on, and an H7 match-half (`_coordination_hypotheses`).
_JOIN = ("provider", "match_id", "variant", "game_id", "period_id", "window_id")
_HALF = ("provider", "match_id", "variant", "game_id", "period_id")
#: Tier B (spec 4.2): for each consumer input, for each table (or long-frame read) it reads, ``(rows, columns)``:
#: the row predicate (column -> allowed values; ``None``: every row) and the columns it reads, the predicate columns
#: among them. Nothing else names a projected column. The hypotheses (H1-H7: D3, and D2's confirm) read, per table,
#: the columns the hypotheses reading THAT table name, and a predicate only where each reader filters its own rows
#: after it (`windows`, `spectral` and `rsi` have none: H3/H5, H4 and H7 test the table's length BEFORE filtering,
#: so a filtered-empty table would give another record).
PROJECTIONS: dict[str, dict[str, tuple[dict[str, tuple] | None, tuple[str, ...]]]] = {
    "hypotheses": {
        "pair": (
            {"level": ("team_team", "dyad")},
            ("game_id", "period_id", "window_kind", "window_id", "level", "signal_a", "axis", "team_a_id", "team_b_id",
             "coord_rp_resultant_length", "coord_rp_mean_deg", "coord_xc_r_at_max", "coord_xc_lag_s",
             "coord_rp_pct_near_in_phase"),
        ),
        "pair_phase": (
            {"level": ("team_team",), "signal_a": ("spread",), "window_kind": ("possession",)},
            (*_JOIN, "window_kind", "level", "signal_a", "phase_index", "team_a_id", "coord_vc_pct_anti_phase",
             "coord_vc_pct_a_phase", "coord_vc_pct_b_phase"),
        ),
        "windows": (None, (*_JOIN, "window_kind", "attacking_team_id", "terminal_action")),
        "spectral": (None, ("provider", "match_id", "game_id", "period_id", "window_kind", "team_id", "signal",
                            "coord_median_freq_cpm")),
        "cluster_team": ({"window_kind": ("period", "possession")},
                         (*_JOIN, "window_kind", "team_id", "axis", "coord_rho_group_mean")),
        "rsi": (None, ("window_kind", "coord_rsi_bimodality_coefficient")),
        "rsi_switch_times": (None, (*_HALF, "axis", "time")),
        "possession_changes": (None, (*_HALF, "time")),
    },
    # D2's objective per (level, variant) (spec 4.2: `reliability_over_folds`): every row of its tables
    "d2_objective": {
        "pair": (None, ("provider", "match_id", "table", "team_a_id", "coord_rp_resultant_length",
                        "coord_rp_pct_near_in_phase", "coord_xc_max_abs_r", "coord_vc_pct_in_phase",
                        "coord_vc_pct_anti_phase", "coord_coh_band_mean")),
        "spectral": (None, ("provider", "match_id", "table", "team_id", "coord_median_freq_cpm")),
        "cluster_team": (None, ("provider", "match_id", "table", "team_id", "coord_rho_group_mean")),
    },
    # D3's occlusion curves, one construct range at a time (spec 4.3)
    "occlusion_curves": {
        "occlusion": ({"quantity": ("occ_err",)}, ("family", "construct", "quantity", "obs_bin", "value")),
    },
    # D3's stoppage leg: the agreement rows and each family's representative metric, every row (a provider with
    # no agreement row still counts in the leg's scope)
    "stoppage_leg": {
        "stoppage": (None, ("provider", "match_id", "table", "stoppage_mode", "precision", "recall", "mean_iou",
                            "coord_rp_resultant_length", "coord_xc_max_abs_r", "coord_vc_pct_in_phase",
                            "coord_coh_band_mean", "coord_median_freq_cpm", "coord_rho_group_mean",
                            "coord_team_sync_pearson_r", "coord_rsi_mean_m")),
    },
    # D1's occlusion source (spec 4.3): every column but ``column``, which no reducer reads
    "d1_occlusion": {
        "constructs": ({"quantity": ("occ_err", "occ_full")},
                       ("family", "construct", "provider", "match_id", "quantity", "kind", "obs_bin", "value")),
        "match_order": ({"quantity": ("occ_err", "occ_full")}, ("provider", "match_id", "family", "quantity")),
        "small": ({"quantity": ("bridge_rmse", "noise_rms", "gk_rate")},
                  ("provider", "match_id", "quantity", "gap_s", "value")),
        "summaries": ({"quantity": ("occ_err", "occ_full")}, ("provider", "match_id", "quantity", "family", "value")),
    },
}  # fmt: skip


def _json_value(v):
    return v.item() if hasattr(v, "item") else v


def _string_columns(frame: pd.DataFrame) -> dict[str, dict]:
    """``{column: {"values": first-appearance list, "native": [categories, ordered] | None}}`` of each string column of
    ``frame`` -- the columns `concat_categorical` encodes: a string column (`is_string_column`), a categorical."""
    out: dict[str, dict] = {}
    for c in frame.columns:
        s = frame[c]
        native = None
        if isinstance(s.dtype, pd.CategoricalDtype):
            native = [[_json_value(v) for v in s.cat.categories], bool(s.cat.ordered)]
            values = s.astype(object)
        elif is_string_column(s):
            values = s
        else:
            continue
        out[str(c)] = {"values": [_json_value(v) for v in pd.unique(values.dropna())], "native": native}
    return out


def blob_unit(frame: pd.DataFrame) -> pd.DataFrame:
    """A unit's long frame as a ONE-ROW frame: :data:`BLOB_COLUMN` holds the whole frame as one parquet file
    (dictionary-encoded), its string-column lists in the file metadata. An empty frame gives an empty result."""
    import pyarrow as pa

    if not len(frame):
        return pd.DataFrame({BLOB_COLUMN: pd.Series([], dtype=object)})
    table = pa.Table.from_pandas(frame, preserve_index=False, nthreads=1)  # the index is dropped: no reset_index copy
    meta = {**(table.schema.metadata or {}), _ORDER_KEY: json.dumps(_string_columns(frame)).encode("utf-8")}
    return pd.DataFrame({BLOB_COLUMN: [_zstd_parquet(table.replace_schema_metadata(meta))]})


def _zstd_parquet(table) -> bytes:
    """``table`` as one zstd-compressed parquet file in memory."""
    import pyarrow.parquet as pq

    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    return buf.getvalue()


def unit_blobs(results: Mapping[str, pd.DataFrame]) -> list[bytes]:
    """Each unit's blob, in sorted key order (ADR-128: the same for any W and N); an empty unit is left out."""
    return [bytes(results[k][BLOB_COLUMN].iloc[0]) for k in sorted(results) if len(results[k])]


def _footer(blob: bytes) -> tuple[dict[str, object], dict[str, dict], dict[str, str]]:
    """``({column: Arrow type}, its string-column lists, its pandas extension dtypes)``, from the parquet footer."""
    schema = schema_from_parquet_bytes(blob)
    pandas_meta = schema.pandas_metadata or {}
    ext = {
        str(c["name"]): str(c["numpy_type"])
        for c in pandas_meta.get("columns", [])
        if _extension(str(c.get("numpy_type", "")))
    }
    names = {n: schema.field(n).type for n in schema.names}
    return names, json.loads(schema.metadata[_ORDER_KEY]), ext


def _extension(name: str) -> bool:
    """``name`` (a ``numpy_type`` of the pandas metadata) is a pandas extension dtype other than a categorical
    (``Int64``, ``Float64``, ``boolean``, ``string``, ...): `_finish` restores it, metadata or not."""
    try:
        dtype = pd.api.types.pandas_dtype(name)
    except (TypeError, ValueError):
        return False
    return isinstance(dtype, pd.api.extensions.ExtensionDtype) and not isinstance(dtype, pd.CategoricalDtype)


def _merged_dtypes(metas: Iterable[Mapping[str, dict]]) -> dict[str, pd.CategoricalDtype]:
    """Each string column's dtype over the units in order: a native categorical with ONE dtype wherever it is
    categorical keeps it; any other string column becomes one categorical of its first-appearance values."""
    order: dict[str, dict] = {}
    natives: dict[str, set] = {}
    for meta in metas:
        for c, rec in meta.items():
            seen = order.setdefault(c, {})
            for v in rec["values"]:
                seen.setdefault(v, None)
            if rec["native"] is not None:
                natives.setdefault(c, set()).add((tuple(rec["native"][0]), rec["native"][1]))
    out: dict[str, pd.CategoricalDtype] = {}
    for c, seen in order.items():
        if len(natives.get(c, ())) == 1:
            cats, ordered = next(iter(natives[c]))
            out[c] = pd.CategoricalDtype(list(cats), ordered=ordered)
        elif seen:
            out[c] = pd.CategoricalDtype(list(seen), ordered=False)
    return out


def _row_mask(table, rows: Mapping[str, Sequence | None]):
    import pyarrow as pa
    import pyarrow.compute as pc

    mask = None
    for col, allowed in rows.items():
        if allowed is None:
            continue
        if col not in table.column_names:  # main: the unit's rows hold NaN there, which no predicate allows
            return pa.array([False] * len(table))
        arr = table[col]
        if pa.types.is_dictionary(arr.type):
            arr = arr.cast(arr.type.value_type)
        if pa.types.is_null(arr.type):  # an all-null column (Arrow type null): main's NaN is in no allowed set
            return pa.array([False] * len(table))
        m = pc.is_in(arr, value_set=pa.array(list(allowed), type=arr.type))  # pyright: ignore[reportAttributeAccessIssue]
        mask = m if mask is None else pc.and_(mask, m)  # pyright: ignore[reportAttributeAccessIssue]
    return mask


def _dictionaries(dtypes: Mapping[str, pd.CategoricalDtype]) -> dict:
    """Each string column's merged categories as ONE Arrow dictionary and its narrowest index type (a column with
    non-string categories is left to `_finish`'s object cast). One dictionary object for every unit of a read, so the
    concatenation needs no unification."""
    import pyarrow as pa

    out = {}
    for c, d in dtypes.items():
        if all(isinstance(v, str) for v in d.categories):
            n = len(d.categories)
            index = pa.int8() if n < 2**7 else pa.int16() if n < 2**15 else pa.int32()
            out[c] = (pa.array([str(v) for v in d.categories], pa.string()), index)
    return out


def _encode(table, dictionaries: Mapping):
    """A unit's string columns as narrow indices into the merged categories, so the concatenation holds small codes and
    never every unit's strings at once (main's combine read them dictionary-encoded). A value outside the categories --
    a non-string in a column another unit holds as strings -- is null (main's cast)."""
    import pyarrow as pa
    import pyarrow.compute as pc

    for i, name in enumerate(table.column_names):
        if name not in dictionaries:
            continue
        (dictionary, index), chunks = dictionaries[name], []
        for chunk in table[name].chunks:
            if pa.types.is_dictionary(chunk.type):  # remap the unit's small dictionary, then take: no per-row string
                values = chunk.dictionary
                if pa.types.is_large_string(values.type):
                    values = values.cast(pa.string())
                codes = (
                    pc.take(pc.index_in(values, value_set=dictionary), chunk.indices)  # pyright: ignore[reportAttributeAccessIssue]
                    if pa.types.is_string(values.type)
                    else pa.nulls(len(chunk), index)
                )
            elif pa.types.is_string(chunk.type) or pa.types.is_large_string(chunk.type):
                codes = pc.index_in(chunk.cast(pa.string()), value_set=dictionary)  # pyright: ignore[reportAttributeAccessIssue]
            else:  # null or non-string values: main's NaN
                codes = pa.nulls(len(chunk), index)
            chunks.append(pa.DictionaryArray.from_arrays(codes.cast(index), dictionary))
        table = table.set_column(i, name, pa.chunked_array(chunks, pa.dictionary(index, pa.string())))
    return table


def _ext_dtype(ext: Mapping[str, set], c: str) -> str:
    """The pandas extension dtype ``c`` keeps (pd.concat keeps one that every unit holding it shares), or ``""``."""
    kinds = ext.get(c, set())
    return next(iter(kinds)) if len(kinds) == 1 else ""


def _finish(out: pd.DataFrame, dtypes: Mapping[str, pd.CategoricalDtype], ext: Mapping[str, set]) -> pd.DataFrame:
    for c in out.columns:
        if c in dtypes and isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].astype(dtypes[c])  # codes recoded to the merged order: no object round trip
        elif c in dtypes:
            out[c] = pd.Categorical(out[c].astype(object), dtype=dtypes[c])
        elif _ext_dtype(ext, c):
            out[c] = out[c].astype(pd.api.types.pandas_dtype(_ext_dtype(ext, c)))
    return out


def _scan(blobs) -> tuple:
    """What every read of the units needs once: their footers, the merged string dtypes and their Arrow dictionaries,
    every column a unit holds (main's concat order) and the extension dtypes of the units holding each."""
    footers = [_footer(blob) for blob in blobs]
    dtypes = _merged_dtypes(meta for _names, meta, _ext in footers)
    union: dict[str, object] = {}
    ext: dict[str, set] = {}  # column -> the pandas extension dtypes of the units holding it
    for names, _meta, unit_ext in footers:
        for c, arrow_type in names.items():
            ext.setdefault(c, set()).add(unit_ext.get(c, ""))
            union.setdefault(c, arrow_type)
    return footers, dtypes, _dictionaries(dtypes), union, ext


def _part(t, names, want, pred, dictionaries):
    """One unit's rows that match ``pred`` (a predicate naming no value keeps every row), columns ``want``, encoded;
    ``None`` when no row matches."""
    cols = [c for c in (want if want is not None else names) if c in names and c != _TIMING]
    mask = _row_mask(t, pred) if pred else None
    if mask is not None:
        t = t.filter(mask)
    return _encode(t.select(cols), dictionaries) if len(t) else None


def _combine(parts: list, want, scan) -> pd.DataFrame:
    """The units' parts concatenated once and cast as main's combine cast them. As in main (the split of the
    concatenation of EVERY unit), a column any unit holds is there, null where no matching unit holds it."""
    import pyarrow as pa

    _footers, dtypes, dictionaries, union, ext = scan
    if not parts:
        return pd.DataFrame()
    combined = pa.concat_tables(parts, promote_options="permissive")
    parts.clear()  # the concatenation alone owns the buffers, so the conversion can free them as it goes
    order = [c for c in (want if want is not None else union) if c in union and c != _TIMING]
    for c in order:
        if c not in combined.column_names:  # held only by units with no matching row
            if c in dictionaries:
                dictionary, index = dictionaries[c]
                nulls = pa.DictionaryArray.from_arrays(pa.nulls(len(combined), index), dictionary)
            else:
                kind = union[c].value_type if pa.types.is_dictionary(union[c]) else union[c]  # pyright: ignore[reportAttributeAccessIssue]
                nulls = pa.nulls(len(combined), kind)
            combined = combined.append_column(c, nulls)
    combined = combined.select(order)
    out = combined.to_pandas(
        self_destruct=True, split_blocks=True, use_threads=False
    )  # on the calling thread: a unit worker is single-threaded (ADR-128, _parquet_bytes)
    del combined
    pa.default_memory_pool().release_unused()  # the freed Arrow buffers go back to the OS, not to the next numpy array
    return _finish(out, dtypes, ext)


def _read(blobs, want, rows, table):
    """The units' rows that match ``rows`` (and ``table``), columns ``want`` (``None``: every column, in main's concat
    order), concatenated once and cast as main's combine cast them."""
    scan = _scan(blobs)
    pred = {**({"table": (table,)} if table is not None else {}), **(rows or {})}
    parts = []
    for blob, (names, _meta, _ext) in zip(blobs, scan[0], strict=True):
        cols = [c for c in (want if want is not None else names) if c in names]
        read = [c for c in dict.fromkeys([*cols, *pred]) if c in names]
        t = table_from_parquet_bytes(blob, read, read_dictionary=[c for c in read if c in scan[2]])
        if (part := _part(t, names, want, pred, scan[2])) is not None:
            parts.append(part)
    return _combine(parts, want, scan)


def _declared(columns, rows) -> None:
    """A projected read reads what it declares: its predicate columns are among its columns (spec 4.2)."""
    if columns is not None and (missing := [c for c in rows or {} if c not in columns]):
        raise ValueError(f"the predicate columns {missing} are not among the read's declared columns")


def read_table(
    blobs: Sequence[bytes],
    table: str,
    columns: Sequence[str] | None = None,
    rows: Mapping[str, Sequence | None] | None = None,
    *,
    lead: Sequence[str] = LEAD_COLUMNS,
) -> pd.DataFrame:
    """The rows of ``table`` over the units, as `split_tables(concat_categorical(units))[table]` gives them: the
    columns of ``lead`` plus the table's own schema (`TABLE_COLUMNS`), intersected with ``columns`` when given, in
    that order; the rows that match ``rows`` (column -> allowed values; ``None`` = all) when given. Empty when no unit
    holds the table."""
    _declared(columns, rows)
    want = [*lead, *TABLE_COLUMNS[table]]
    if columns is not None:
        want = [c for c in want if c in set(columns)]
    return _read(blobs, want, rows, table)


def read_frame(
    blobs: Sequence[bytes], columns: Sequence[str] | None = None, rows: Mapping[str, Sequence | None] | None = None
) -> pd.DataFrame:
    """The units' long frames themselves, as `concat_categorical(units)` gives them (the stoppage leg and the
    occlusion table have no `split_tables` step): ``columns`` (default: every column but the stage seconds), the rows
    that match ``rows``."""
    _declared(columns, rows)
    return _read(blobs, list(columns) if columns is not None else None, rows, None)


def construct_buckets(
    blobs: Sequence[bytes],
    *,
    n: int = 16,
    columns: Sequence[str],
    rows: Mapping[str, Sequence | None] | None = None,
    keys: Sequence[str] = ("family", "construct"),
) -> dict[str, bytes]:
    """The rows (``columns``, matching ``rows``) cut into ``n`` parquet members of contiguous ranges of ``keys`` groups
    in main's ``groupby(keys)`` order (spec 4.3), each about 1/n of the rows; a range never splits a group. Inside a
    member the rows keep the unit order and each unit's row order, so a group's rows are the rows main's groupby gave
    it. Each member carries the merged string dtypes, so `read_bucket` casts it as main did. Read once per unit. The
    ``keys`` and the predicate columns are among the declared ``columns`` (a projection reads what it declares)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols = list(columns)
    if missing := [k for k in (*keys, *(rows or {})) if k not in cols]:
        raise ValueError(f"construct_buckets: {missing} are not among the declared columns")
    counts: dict[tuple, int] = {}
    footers = [_footer(b) for b in blobs]
    dtypes = _merged_dtypes(meta for _n, meta, _e in footers)
    ext: dict[str, set] = {}
    for names, _meta, unit_ext in footers:
        for c in names:
            ext.setdefault(c, set()).add(unit_ext.get(c, ""))
    for blob in blobs:  # pass 1: the group sizes (the key columns only)
        g = _read([blob], list(keys), rows, None)
        for k, v in g.value_counts(sort=False).items() if len(g) else ():
            key = tuple(k) if isinstance(k, tuple) else (k,)
            counts[key] = counts.get(key, 0) + int(v)
    if not counts:  # no row matches: nothing to bucket
        return {}
    code = {c: {v: i for i, v in enumerate(dtypes[c].categories)} for c in keys}
    ordered = sorted(counts, key=lambda k: tuple(code[c][v] for c, v in zip(keys, k, strict=True)))
    total, member, acc = sum(counts.values()), {}, 0
    for k in ordered:
        member[k] = min(n - 1, acc * n // max(total, 1))
        acc += counts[k]
    sinks = [io.BytesIO() for _ in range(n)]
    writers: list = [None] * n
    lists = {c: {"values": list(d.categories), "native": None} for c, d in dtypes.items() if c in cols}
    meta = {
        _ORDER_KEY: json.dumps(lists).encode("utf-8"),
        _EXT_KEY: json.dumps({c: _ext_dtype(ext, c) for c in cols}).encode(),
    }
    for blob in blobs:  # pass 2: each unit once, its rows to their members in order
        df = read_frame([blob], cols, rows)
        if not len(df):
            continue
        which = pd.Series([member[k] for k in zip(*(df[c].astype(object) for c in keys), strict=True)])
        for m in sorted(set(which)):
            part = pa.Table.from_pandas(df[(which == m).to_numpy()][cols].astype(
                {c: object for c in cols if c in dtypes}), preserve_index=False, nthreads=1)  # fmt: skip
            if writers[m] is None:
                writers[m] = pq.ParquetWriter(sinks[m], part.schema.with_metadata(meta), compression="zstd")
            writers[m].write_table(part.cast(writers[m].schema))
    out = {}
    for m, w in enumerate(writers):
        if w is not None:
            w.close()
            out[f"bucket_{m:02d}.parquet"] = sinks[m].getvalue()
    return out


def read_bucket(member: bytes) -> pd.DataFrame:
    """One construct-range bucket, cast as main's combine cast its columns."""
    table = table_from_parquet_bytes(member)
    lists = json.loads(table.schema.metadata[_ORDER_KEY])
    ext = json.loads(table.schema.metadata[_EXT_KEY])
    dtypes = {c: pd.CategoricalDtype(rec["values"], ordered=False) for c, rec in lists.items()}
    return _finish(table.to_pandas(use_threads=False), dtypes, {c: {v} for c, v in ext.items()})


def read_split(
    blobs: Sequence[bytes], reads: Mapping[str | None, tuple], by: str
) -> Iterator[tuple[str, dict[str | None, pd.DataFrame]]]:
    """For each value of the string column ``by`` (first appearance), ``(value, {table: frame})``: what
    `read_table(blobs, table, columns, {**rows, by: (value,)})` gives for each table's ``(rows, columns)`` of
    ``reads`` (the key ``None``: what `read_frame` gives). Each unit is decoded ONCE (spec 4.3) and its rows of each
    value are held compressed until that value's combine: one value's decoded rows at a time (spec 4.4)."""
    scan = _scan(blobs)
    footers, dtypes, dictionaries = scan[0], scan[1], scan[2]
    wants = {}
    for table, (rows, columns) in reads.items():
        _declared(columns, {**(rows or {}), by: None})
        own = (*LEAD_COLUMNS, *TABLE_COLUMNS[table]) if table is not None else columns
        wants[table] = [c for c in own if c in set(columns)]
    values = list(dtypes[by].categories) if by in dtypes else []
    keys = [k for rows, _columns in reads.values() for k in rows or {}]
    held: dict = {v: [] for v in values}  # each unit's rows of each value, as zstd parquet until the value's combine
    for blob, (names, _meta, _ext) in zip(blobs, footers, strict=True):
        need = [c for c in dict.fromkeys([by, "table", *(c for w in wants.values() for c in w), *keys]) if c in names]
        coded = [c for c in need if c in dictionaries]
        t = table_from_parquet_bytes(blob, need, read_dictionary=coded)
        for v in values:
            if len(tv := t.filter(_row_mask(t, {by: (v,)}))):
                held[v].append((names, coded, _zstd_parquet(tv.replace_schema_metadata())))  # the footer: no 23 KB each
    for v in values:
        parts: dict = {table: [] for table in reads}
        for names, coded, packed in held.pop(v):
            tv = table_from_parquet_bytes(packed, read_dictionary=coded)
            for table, (rows, _columns) in reads.items():
                pred = {**({"table": (table,)} if table is not None else {}), **(rows or {})}
                if (part := _part(tv, names, wants[table], pred, dictionaries)) is not None:
                    parts[table].append(part)
        yield v, {table: _combine(parts[table], wants[table], scan) for table in reads}


def read_pairs(blobs: Sequence[bytes]) -> set[tuple[str, str]]:
    """The distinct (provider, match_id) pairs of the units' rows."""
    pairs: set[tuple[str, str]] = set()
    for blob in blobs:
        t = table_from_parquet_bytes(blob, ["provider", "match_id"])
        pairs |= {(str(p), str(m)) for p, m in zip(t["provider"].to_pylist(), t["match_id"].to_pylist(), strict=True)}
    return pairs


def unit_timings(blobs: Sequence[bytes]) -> list[str]:
    """Each unit's stage-seconds JSON (one value per unit, on every row), in unit order."""
    return [str(table_from_parquet_bytes(b, [_TIMING])[_TIMING][0].as_py()) for b in blobs]


def unit_record(blobs: Sequence[bytes]) -> dict:
    """What a reduce keeps of its units besides their rows: the sorted (provider, match) pairs and the stage seconds
    summed over the units."""
    seconds: dict[str, float] = {}
    for record in unit_timings(blobs):
        for stage, s in json.loads(record).items():
            seconds[stage] = seconds.get(stage, 0.0) + float(s)
    return {"pairs": [list(p) for p in sorted(read_pairs(blobs))], "seconds": seconds}
