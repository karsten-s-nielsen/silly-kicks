"""The Group E read-side projection seam (refit 4.144.0; spec
docs/superpowers/specs/2026-11-23-group-e-map-side-projection-design.md section 4.1, owner rulings 32, 35).

Every read through the seam equals what main's combine gave the consumer: `concat_categorical` over the units' round-
tripped long frames, then `split_tables` -- values, dtypes and category ORDER."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from scripts import _coordination_projection as cp
from scripts._coordination_corpus import LEAD_COLUMNS, TABLE_COLUMNS, concat_categorical, split_tables


def _rows(provider, match, table, n, **cols):
    base = {"provider": provider, "match_id": match, "variant": "v", "table": table}
    return pd.DataFrame({**{k: [v] * n for k, v in base.items()}, **cols})


def _units() -> dict[str, pd.DataFrame]:
    """Three units, as `match_tables` writes them: GS with int `game_id`/`attacking_team_id` (main turns them into NaN
    next to the string providers, ruling 40), idsse with a third table, SkillCorner with ONE table (its Int64 column
    stays Int64 in that unit). `level` first appears on the second unit's spectral-free rows in a new order."""
    gs = pd.concat(
        [
            _rows("gradientsports", "701", "windows", 2, game_id=pd.Series([701, 701], dtype=object),
                  window_kind=["period", "possession"], window_id=pd.array([1, 2], dtype="Int64"),
                  attacking_team_id=pd.Series([None, 2], dtype=object)),
            _rows("gradientsports", "701", "pair", 2, game_id=pd.Series([701, 701], dtype=object),
                  window_kind=["period", "period"], level=["team", "dyad"], team_a_id=["1", "1"],
                  coord_rp_mean_deg=[10.0, 20.0]),
        ],
        ignore_index=True,
    )  # fmt: skip
    idsse = pd.concat(
        [
            _rows("idsse", "702", "pair", 1, game_id=["J"], window_kind=["possession"], level=["player"],
                  team_a_id=["A"], coord_rp_mean_deg=[5.0]),
            _rows("idsse", "702", "spectral", 2, game_id=["J", "J"], window_kind=["period", "period"],
                  team_id=["A", "B"], coord_n_segments=pd.array([3, None], dtype="Int64")),
            _rows("idsse", "702", "windows", 1, game_id=["J"], window_kind=["period"],
                  window_id=pd.array([1], dtype="Int64"), attacking_team_id=["A"]),
        ],
        ignore_index=True,
    )  # fmt: skip
    sc = _rows("skillcorner", "700", "spectral", 2, game_id=["S", "S"], window_kind=["possession", "period"],
               team_id=["X", "Y"], coord_n_segments=pd.array([1, 2], dtype="Int64"))  # fmt: skip
    return {"gradientsports__701": gs, "idsse__702": idsse, "skillcorner__700": sc}


def _round_trip(df: pd.DataFrame) -> pd.DataFrame:
    buf = io.BytesIO()
    df.to_parquet(buf)
    return pd.read_parquet(io.BytesIO(buf.getvalue()))


def _legacy(units) -> dict[str, pd.DataFrame]:
    """Main's path: each unit stored (a parquet round trip), combined by `concat_categorical`, split by table."""
    return split_tables(concat_categorical([_round_trip(units[k]) for k in sorted(units)]))


def _blobs(units) -> list[bytes]:
    return cp.unit_blobs({k: _round_trip(cp.blob_unit(v)) for k, v in units.items()})


def _assert_same(got: pd.DataFrame, want: pd.DataFrame):
    pd.testing.assert_frame_equal(got, want)
    for c in want.columns:
        if isinstance(want[c].dtype, pd.CategoricalDtype):  # assert_frame_equal ignores an unordered category order
            assert list(got[c].cat.categories) == list(want[c].cat.categories), c


@pytest.mark.parametrize("table", ["windows", "pair", "spectral"])
def test_a_whole_table_read_equals_mains_combine_then_split(table):
    units = _units()
    _assert_same(cp.read_table(_blobs(units), table), _legacy(units)[table])


def test_the_category_order_is_first_appearance_over_every_table_and_unit():
    got = cp.read_table(_blobs(_units()), "pair")
    # `window_kind` first appears as "period" (GS windows), then "possession" (GS windows): pair rows read it in that
    # order although idsse's pair row is the first "possession" a pair row holds
    assert list(got["window_kind"].cat.categories) == ["period", "possession"]
    assert list(got["level"].cat.categories) == ["team", "dyad", "player"]


def test_a_non_string_value_in_a_string_column_is_nan_as_in_main():
    windows = cp.read_table(_blobs(_units()), "windows")
    gs = windows[windows["provider"] == "gradientsports"]
    assert gs["game_id"].isna().all() and gs["attacking_team_id"].isna().all()  # main's behaviour (ruling 40)


def test_a_projection_reads_its_columns_and_rows_only_and_keeps_the_order():
    units = _units()
    got = cp.read_table(_blobs(units), "pair", columns=("provider", "level", "coord_rp_mean_deg"),
                        rows={"level": ("dyad", "player")})  # fmt: skip
    want = _legacy(units)["pair"]
    want = want.loc[want["level"].isin(["dyad", "player"]), ["provider", "level", "coord_rp_mean_deg"]]
    _assert_same(got, want.reset_index(drop=True))


def test_a_predicate_on_a_column_a_unit_holds_all_null_matches_none_of_its_rows():
    """A unit whose predicate column is all null (Arrow type ``null``: a windows-only unit's ``level``) has no row the
    predicate allows -- main's NaN is in no allowed set."""
    extra = _rows("idsse", "703", "pair", 2, level=[None, None], coord_rp_mean_deg=[1.0, 2.0])
    units = {**_units(), "idsse__703": extra}
    want = _legacy(units)["pair"]
    want = want[(want["level"] == "dyad").to_numpy()].reset_index(drop=True)
    got = cp.read_table(_blobs(units), "pair", list(want.columns), {"level": ("dyad",)})
    _assert_same(got, want)


def test_a_read_stays_within_the_tables_own_schema():
    got = cp.read_table(_blobs(_units()), "spectral", columns=("provider", "team_id", "attacking_team_id"))
    assert list(got.columns) == ["provider", "team_id"]  # a foreign column never comes back


def test_a_native_categorical_with_one_dtype_stays_as_it_is():
    dtype = pd.CategoricalDtype(["z", "a"], ordered=False)
    units = {
        k: _rows(p, m, "spectral", 2, team_id=pd.Series(["a", "z"], dtype=dtype), coord_n_segments=[1.0, 2.0])
        for k, p, m in (("idsse__1", "idsse", "1"), ("skillcorner__2", "skillcorner", "2"))
    }
    got = cp.read_table(_blobs(units), "spectral")
    assert list(got["team_id"].cat.categories) == ["z", "a"]
    _assert_same(got, _legacy(units)["spectral"])


def test_the_unit_timing_and_the_pairs_come_from_the_blobs():
    units = {k: v.assign(_unit_stage_seconds='{"a": 1.0}') for k, v in _units().items()}
    blobs = _blobs(units)
    assert cp.read_pairs(blobs) == {("gradientsports", "701"), ("idsse", "702"), ("skillcorner", "700")}
    assert cp.unit_timings(blobs) == ['{"a": 1.0}'] * 3
    pairs = [["gradientsports", "701"], ["idsse", "702"], ["skillcorner", "700"]]
    assert cp.unit_record(blobs) == {"pairs": pairs, "seconds": {"a": 3.0}}  # what a reduce keeps of its units
    assert "_unit_stage_seconds" not in cp.read_table(blobs, "pair").columns


def test_an_empty_or_missing_table_reads_empty():
    blobs = _blobs(_units())
    assert cp.read_table(blobs, "rsi").empty
    assert cp.read_table([], "pair").empty
    assert np.isnan(cp.read_table(blobs, "windows")["window_id"].astype(float)).sum() == 0


def test_a_whole_frame_read_equals_mains_combine():
    """The stoppage leg and the occlusion consumers read the long frame itself (no table split)."""
    units = _units()
    want = concat_categorical([_round_trip(units[k]) for k in sorted(units)])
    _assert_same(cp.read_frame(_blobs(units), columns=list(want.columns)), want)


def _occ_units() -> dict[str, pd.DataFrame]:
    """Occlusion long frames: (family, construct) groups spread over units; `c9` first appears in the LAST unit and
    sorts first in no order but the merged one."""
    rng = np.random.default_rng(0)

    def unit(provider, match, keys):
        rows = [(f, c, q) for f, c in keys for q in ("occ_err", "occ_full") for _ in range(3)]
        f, c, q = zip(*rows, strict=True)
        n = len(rows)
        return pd.DataFrame({"provider": provider, "match_id": match, "quantity": q, "family": f, "construct": c,
                             "obs_bin": rng.choice([0.1, 0.5, 0.9], n), "value": rng.random(n)})  # fmt: skip

    return {
        "idsse__1": unit("idsse", "1", [("rp", "c1"), ("xc", "c2")]),
        "skillcorner__2": unit("skillcorner", "2", [("xc", "c2"), ("rp", "c3"), ("rp", "c1")]),
        "skillcorner__3": unit("skillcorner", "3", [("rp", "c9"), ("xc", "c4")]),
    }


def test_the_construct_buckets_keep_each_group_whole_and_the_groupby_order():
    units = _occ_units()
    want = concat_categorical([_round_trip(units[k]) for k in sorted(units)])
    members = cp.construct_buckets(_blobs(units), n=3, columns=("family", "construct", "quantity", "obs_bin", "value"))
    frames = [cp.read_bucket(members[k]) for k in sorted(members)]
    assert sum(len(f) for f in frames) == len(want)
    order = [k for f in frames for k, _ in f.groupby(["family", "construct"], observed=True)]
    assert order == [k for k, _ in want.groupby(["family", "construct"], observed=True)]
    for f in frames:  # a group's rows are exactly the rows main's groupby gave it, in the same order
        for key, g in f.groupby(["family", "construct"], observed=True):
            ref = want[(want["family"] == key[0]) & (want["construct"] == key[1])]
            np.testing.assert_array_equal(g["value"].to_numpy(), ref["value"].to_numpy())
        assert list(f["construct"].cat.categories) == list(want["construct"].cat.categories)


def test_no_matching_rows_give_no_buckets():
    units = {k: v[v["quantity"] != "occ_err"] for k, v in _occ_units().items()}
    cols = ("family", "construct", "quantity", "value")
    assert cp.construct_buckets(_blobs(units), n=3, columns=cols, rows={"quantity": ("occ_err",)}) == {}


def test_a_projected_read_reads_its_declared_columns_only():
    """The declared columns are the whole read: the keys of a bucket and the predicate columns of a read among them."""
    blobs = _blobs(_occ_units())
    with pytest.raises(ValueError, match="family"):
        cp.construct_buckets(blobs, n=3, columns=("construct", "value"))
    with pytest.raises(ValueError, match="quantity"):
        cp.construct_buckets(blobs, n=3, columns=("family", "construct"), rows={"quantity": ("occ_err",)})
    with pytest.raises(ValueError, match="quantity"):
        cp.read_frame(blobs, ["value"], {"quantity": ("occ_err",)})


def test_the_projections_stay_within_each_tables_schema_and_keep_their_predicates():
    """Spec 4.1-4.2: a hypotheses read stays within its table's own schema; a read declares its predicate columns."""
    for table, (_rows, columns) in cp.PROJECTIONS["hypotheses"].items():
        assert set(columns) <= {*LEAD_COLUMNS, *TABLE_COLUMNS[table]}, table
    for consumer, reads in cp.PROJECTIONS.items():
        for name, (rows, columns) in reads.items():
            assert set(rows or ()) <= set(columns) and len(set(columns)) == len(columns), (consumer, name)


def test_one_pass_split_equals_each_read_in_first_appearance_order():
    """`read_split` gives, per value of ``by`` in the footers' first-appearance order, what `read_table` (and, for the
    key None, `read_frame`) gives with that value as a predicate."""
    units = {k: pd.concat([f, f.assign(variant="w")], ignore_index=True) for k, f in _units().items()}
    blobs = _blobs(units)
    reads = {"pair": (None, ("variant", "table", "level", "coord_rp_mean_deg")), None: (None, ("provider", "variant"))}
    split = list(cp.read_split(blobs, reads, "variant"))
    assert [value for value, _tables in split] == ["v", "w"]
    for value, tables in split:
        _assert_same(tables["pair"], cp.read_table(blobs, "pair", reads["pair"][1], {"variant": (value,)}))
        _assert_same(tables[None], cp.read_frame(blobs, ["provider", "variant"], {"variant": (value,)}))


def test_a_split_builds_a_values_parts_only_for_its_combine(monkeypatch):
    """Spec 4.4: `read_split` holds each unit's rows of each value compressed and builds a
    value's parts only when it combines that value, so a level reduce never holds every variant's decoded rows of every
    unit at one time."""
    units = {k: pd.concat([f, f.assign(variant="w")], ignore_index=True) for k, f in _units().items()}
    reads = {"pair": (None, ("variant", "table", "level", "coord_rp_mean_deg")), None: (None, ("provider", "variant"))}
    built, real = [], cp._part
    monkeypatch.setattr(cp, "_part", lambda *a, **kw: built.append(1) or real(*a, **kw))
    seen = [(value, len(built)) for value, _tables in cp.read_split(_blobs(units), reads, "variant")]
    assert seen == [("v", len(units) * len(reads)), ("w", 2 * len(units) * len(reads))]


def test_a_split_holds_each_values_rows_compressed_without_the_units_metadata(monkeypatch):
    """Spec 4.6 (the 4.3 rule): before its first combine, `read_split` has packed each unit's rows of each value as
    zstd parquet -- not held as decoded Arrow tables -- and without the unit's schema metadata (about 23 KB a held
    part)."""
    units = {k: pd.concat([f, f.assign(variant="w")], ignore_index=True) for k, f in _units().items()}
    reads = {"pair": (None, ("variant", "table", "level", "coord_rp_mean_deg")), None: (None, ("provider", "variant"))}
    blobs, held, real = _blobs(units), [], cp._zstd_parquet
    monkeypatch.setattr(cp, "_zstd_parquet", lambda t: held.append(t.schema.metadata) or real(t))
    next(cp.read_split(blobs, reads, "variant"))
    assert len(held) == 2 * len(units) and not any(held)


def test_a_read_returns_arrows_freed_buffers_to_the_os(monkeypatch):
    """Spec 4.6 (the 4.1 rule): after its conversion a read releases the Arrow pool's unused memory to the OS
    (measured on D1's summaries step: 41 -> 33.5 B a row)."""
    import pyarrow as pa

    released, pool = [], pa.default_memory_pool()

    class Spy:
        def release_unused(self):
            released.append(1)
            pool.release_unused()

    monkeypatch.setattr(pa, "default_memory_pool", Spy)
    cp.read_frame(_blobs(_units()), ["provider", "variant"])
    assert released


def test_a_blob_holds_no_copy_of_its_frame():
    """`blob_unit` converts the frame itself (``preserve_index=False`` drops any index), never a re-indexed copy
    (pandas 2's ``reset_index`` copies the data): its numpy allocations stay under half the frame's size."""
    import tracemalloc

    n = 200_000
    frame = pd.DataFrame({"a": np.arange(n, dtype=np.float64), "b": np.arange(n)}, index=np.arange(n) + 7)
    tracemalloc.start()
    try:
        cp.blob_unit(frame)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < frame.memory_usage(index=False).sum() / 2


def _units_with_pandas_strings() -> dict[str, pd.DataFrame]:
    """`_units` with the SkillCorner unit's string columns in pandas 3's default ``str`` dtype
    (``StringDtype(na_value=nan)``), as CI's Python >= 3.11 legs build them."""
    units = _units()
    for c in ("provider", "match_id", "variant", "table", "game_id", "window_kind", "team_id"):
        units["skillcorner__700"][c] = units["skillcorner__700"][c].astype(pd.StringDtype(na_value=np.nan))
    return units


@pytest.mark.skipif(
    np.lib.NumpyVersion(pd.__version__) < "2.3.0",
    reason="pandas < 2.3 has no `str` dtype (StringDtype(na_value=nan)), so no unit can hold one",
)
@pytest.mark.parametrize("table", ["windows", "spectral"])
def test_a_pandas_string_column_reads_as_mains_dictionary_read(table):
    """A ``str``-typed string column is encoded like an object string column: main's legacy share read took every
    parquet string column dictionary-encoded, whatever its pandas dtype."""
    units = _units_with_pandas_strings()
    _assert_same(cp.read_table(_blobs(units), table), _legacy(units)[table])


def test_a_split_keeps_each_extension_dtype_a_table_read_keeps():
    """The split's held parts carry no pandas metadata: each unit's extension dtypes come back from the
    units' own footers, so the split gives what `read_table` gives (here ``Float64`` beside ``Int64``)."""
    units = {k: pd.concat([f, f.assign(variant="w")], ignore_index=True) for k, f in _units().items()}
    for f in units.values():
        if "coord_rp_mean_deg" in f.columns:
            f["coord_rp_mean_deg"] = f["coord_rp_mean_deg"].astype("Float64")
    blobs, cols = _blobs(units), ("variant", "table", "level", "coord_rp_mean_deg")
    for value, tables in cp.read_split(blobs, {"pair": (None, cols)}, "variant"):
        _assert_same(tables["pair"], cp.read_table(blobs, "pair", cols, {"variant": (value,)}))


def test_a_predicate_that_names_no_values_keeps_every_row():
    """A predicate whose every value is None names no allowed set: the read keeps every row (the
    filter was handed no mask)."""
    blobs, cols = _blobs(_units()), ["provider", "variant"]
    _assert_same(cp.read_frame(blobs, cols, {"variant": None}), cp.read_frame(blobs, cols))
