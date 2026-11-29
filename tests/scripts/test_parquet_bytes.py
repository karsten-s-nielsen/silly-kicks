"""In-memory parquet reads decode from ARROW-OWNED memory: the reader gets an Arrow ``BufferReader`` over Arrow memory,
never a Python-owned source (the exit abort, rc -6, that `scripts/_parquet_bytes.py` explains)."""

from __future__ import annotations

import ast
import gc
import io
import pathlib
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": pd.array([1, 2, None], dtype="Int64"),
            "x": np.array([0.5, np.nan, 2.25]),
            "name": ["a", None, "c"],
            "flag": pd.array([True, None, False], dtype="boolean"),
            "state": pd.Categorical(["alive", "dead", "alive"]),
            "polygon": [[[0.0, 1.0], [2.0, 3.0]], [], [[4.0, 5.0]]],
        }
    )


def _bytes(frame: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    frame.to_parquet(buf, index=False)
    return buf.getvalue()


class _Decode(NamedTuple):
    """One `pyarrow.parquet.read_table` call as the spy saw it when the decode began."""

    use_threads: object  # None when not given
    pre_buffer: object  # None when not given
    source: str  # the type name of the file pyarrow decodes
    arrow_bytes: int  # the bytes Arrow's memory pool held


@pytest.fixture
def decode_calls(monkeypatch):
    """Every `pyarrow.parquet.read_table` call (`pandas.read_parquet` reads through it too)."""
    seen: list[_Decode] = []
    real = pq.read_table

    def spy(source, *args, **kwargs):
        held = pa.total_allocated_bytes()
        seen.append(_Decode(kwargs.get("use_threads"), kwargs.get("pre_buffer"), type(source).__name__, held))
        return real(source, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", spy)
    return seen


def _arrow_pool_bytes() -> int:
    """The bytes Arrow's memory pool holds, after a collection (no garbage frees Arrow memory in the next read)."""
    gc.collect()
    return pa.total_allocated_bytes()


def _arrow_decode(calls: list[_Decode], data: bytes, before: int) -> bool:
    """One decode, of an Arrow ``BufferReader`` while Arrow's pool holds the file's bytes on top of ``before``, with
    ``use_threads=False, pre_buffer=False``. An ``io.BytesIO`` or a ``BufferReader`` over Python ``bytes`` fails."""
    [call] = calls
    owned = call.source == "BufferReader" and call.arrow_bytes - before >= len(data)
    return owned and (call.use_threads, call.pre_buffer) == (False, False)


def test_a_frame_decodes_from_arrow_memory_with_the_same_values(decode_calls):
    from scripts._parquet_bytes import frame_from_parquet_bytes

    data = _bytes(_frame())
    before = _arrow_pool_bytes()
    got = frame_from_parquet_bytes(data)
    assert _arrow_decode(decode_calls, data, before)
    pd.testing.assert_frame_equal(got, pd.read_parquet(io.BytesIO(data)), check_exact=True)


def test_a_table_decodes_from_arrow_memory_and_keeps_its_columns(decode_calls):
    from scripts._parquet_bytes import table_from_parquet_bytes

    data = _bytes(_frame())
    before = _arrow_pool_bytes()
    table = table_from_parquet_bytes(data, columns=["x", "polygon"])
    assert _arrow_decode(decode_calls, data, before)
    assert table.column_names == ["x", "polygon"]
    assert table.equals(pq.read_table(pa.BufferReader(data), columns=["x", "polygon"]))


def test_a_table_read_of_an_unknown_column_still_raises():
    """The reader stays pyarrow's dataset reader: an unknown column raises (``ParquetFile.read`` would drop it)."""
    from scripts._parquet_bytes import table_from_parquet_bytes

    with pytest.raises(pa.ArrowInvalid, match="nope"):
        table_from_parquet_bytes(_bytes(_frame()), columns=["x", "nope"])


def test_the_dataset_read_gate_decodes_from_arrow_memory(tmp_path, decode_calls):
    from scripts._driver_sources import read_dataset_parquet

    path = tmp_path / "unit.parquet"
    data = _bytes(_frame())
    path.write_bytes(data)
    before = _arrow_pool_bytes()
    read_dataset_parquet(path)
    assert _arrow_decode(decode_calls, data, before)


def test_a_stage_result_decodes_from_arrow_memory(tmp_path, decode_calls):
    from scripts._stages import LocalStore, read_result, write_result

    store = LocalStore(tmp_path)
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [0.5, 1.5]})
    write_result(store, "gen/unit", frame)
    data = next(tmp_path.rglob("unit.parquet")).read_bytes()
    before = _arrow_pool_bytes()
    got = read_result(store, "gen/unit")
    assert _arrow_decode(decode_calls, data, before)
    assert got["a"].tolist() == [1, 2] and got["b"].tolist() == ["x", "y"]


def test_the_visibility_fallback_decodes_from_arrow_memory(tmp_path, decode_calls):
    from scripts._corpus_visibility import _check_shard_visibility

    path = tmp_path / "shard.parquet"  # no column statistics: the fallback reads the `visibility` column
    pq.write_table(pa.table({"visibility": ["visible", None]}), path, write_statistics=False)
    data = path.read_bytes()
    before = _arrow_pool_bytes()
    _check_shard_visibility(path, "skillcorner")  # a detection-aware provider with a live flag: no raise
    assert _arrow_decode(decode_calls, data, before)


def test_a_mixed_design_matrix_decodes_from_arrow_memory(tmp_path, decode_calls):
    from scripts._corpus_mmap import load_design_matrix, persist_design_matrix

    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": np.array([1, 2, 3], dtype="int32")})  # two dtypes: the parquet path
    persist_design_matrix(X, np.array([0, 1, 0]), np.array(["g1", "g1", "g2"]), tmp_path)
    data = (tmp_path / "X.parquet").read_bytes()
    before = _arrow_pool_bytes()
    got, _y, _groups = load_design_matrix(tmp_path)
    assert _arrow_decode(decode_calls, data, before)
    pd.testing.assert_frame_equal(got, X)


_IN_MEMORY = ("BytesIO", "BufferReader", "py_buffer", "_arrow_owned")


def _call_name(node) -> str | None:
    return (getattr(node.func, "attr", None) or getattr(node.func, "id", None)) if isinstance(node, ast.Call) else None


def _parquet_reads(tree: ast.AST) -> list[tuple[int, object]]:
    """(line, source) of each `read_parquet` / `read_table` call: its first argument or `path` / `source` keyword."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) in ("read_parquet", "read_table"):
            kw = {k.arg: k.value for k in node.keywords}
            out.append((node.lineno, node.args[0] if node.args else kw.get("path", kw.get("source"))))
    return out


def _in_memory_parquet_reads(path: pathlib.Path) -> list[int]:
    """Lines of a parquet read from bytes in memory: built in the call, or in a name the file assigns from one."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assigned = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and _call_name(n.value) in _IN_MEMORY]
    named = {t.id for n in assigned for t in n.targets if isinstance(t, ast.Name)}
    return [
        ln for ln, src in _parquet_reads(tree) if _call_name(src) in _IN_MEMORY or getattr(src, "id", None) in named
    ]


def test_the_trainers_read_parquet_only_through_the_helper():
    """A path read gives pyarrow a Python file object too (pandas calls ``open()``): these 4 files read none."""
    files = ("train_xshot_occurrence.py", "train_xcross_attempt.py", "_two_arm_trainer.py", "_corpus_mmap.py")
    direct = {f: [ln for ln, _ in _parquet_reads(ast.parse((ROOT / "scripts" / f).read_text("utf-8")))] for f in files}
    assert not any(direct.values()), f"direct parquet reads: {direct}"


def test_only_the_helper_reads_parquet_from_memory():
    """Every Python file under scripts/ and silly_kicks/: an in-memory parquet read outside the helper would bring the
    exit abort back."""
    files = sorted([*(ROOT / "scripts").rglob("*.py"), *(ROOT / "silly_kicks").rglob("*.py")])
    assert len(files) > 100, "the scan found too few files to mean anything"
    helper = ROOT / "scripts" / "_parquet_bytes.py"
    offenders = {
        str(p.relative_to(ROOT)): lines for p in files if p != helper and (lines := _in_memory_parquet_reads(p))
    }
    assert not offenders, f"in-memory parquet reads outside scripts/_parquet_bytes.py: {offenders}"
    assert _in_memory_parquet_reads(helper), "the scan must see the helper's own reads"
