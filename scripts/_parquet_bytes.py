"""Parquet bytes held in memory, decoded from an Arrow-owned copy.

Every in-memory parquet read of ``scripts/`` goes through here (`tests/scripts/test_parquet_bytes.py` scans for
another): a staged-dataset file (`_driver_sources.read_dataset_parquet`), a stage result (`_stages.read_listed`),
the visibility fallback (`_corpus_visibility`), the group E projection (`_coordination_projection`), and every
local parquet file a script reads (`read_parquet_file`;
`_driver.read_shards`), because pandas opens a local path as a Python file object.

Why an Arrow-owned copy. pyarrow's dataset reader (`pyarrow.parquet.read_table`, and `pandas.read_parquet` through
it) decodes the row groups on Arrow's CPU pool, also with ``use_threads=False``. A pool thread can drop the last
reference to the parquet file reader AFTER the read returned. When the reader's source is a Python object -- an
``io.BytesIO``, the ``bytes`` themselves, or the file object pandas opens for a path -- that release takes the GIL.
In a process that exits at once, the interpreter is then finalizing: Python 3.12 ends the thread that asks for the
GIL, the forced unwind meets a ``noexcept`` C++ destructor, and the process aborts (rc -6, "terminate called without
an active exception"). The native stack shows the chain: Arrow ``ThreadPool`` worker -> ``~FileReaderImpl`` ->
``~SerializedFile`` -> ``~PyReadableFile`` -> ``PyGILState_Ensure`` -> ``pthread_exit`` -> ``std::terminate``. Here
the bytes are copied once into Arrow memory and read through an Arrow ``BufferReader``, so every object a pool
thread can release is Arrow memory, and its release needs no GIL. The cost is one copy of the compressed file.
``pa.BufferReader(data)`` without the copy wraps the Python ``bytes`` and does not help.

Why not ``pq.ParquetFile(...).read``. With ``use_threads=False`` it starts no pool thread, but it drops an unknown
column name without a word where ``read_table`` raises ``ArrowInvalid``; and ``pandas.read_parquet`` reads only
through the dataset reader.

Why ``use_threads=False`` and ``pre_buffer=False``. A unit worker is pinned to one thread (ADR-128), and an
in-memory file needs no read coalescing on Arrow's IO pool; the values are the same.
"""

from __future__ import annotations

import io
import pathlib
from collections.abc import Sequence

import pandas as pd


def _arrow_owned(data: bytes):
    """``data`` copied into Arrow memory, as an Arrow file: nothing that reads it holds a Python object."""
    import pyarrow as pa

    buf = pa.allocate_buffer(len(data))
    pa.FixedSizeBufferWriter(buf).write(data)
    return pa.BufferReader(buf)


def frame_from_parquet_bytes(data: bytes, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """The parquet file ``data`` as a DataFrame (what `pandas.read_parquet` gives), decoded from Arrow memory."""
    cols = None if columns is None else list(columns)
    return pd.read_parquet(_arrow_owned(data), columns=cols, use_threads=False, pre_buffer=False)


def read_parquet_file(path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """The local parquet file ``path``, read whole into memory and decoded as `frame_from_parquet_bytes` decodes."""
    return frame_from_parquet_bytes(pathlib.Path(path).read_bytes(), columns)


def schema_from_parquet_bytes(data: bytes):
    """The arrow schema of the parquet file ``data`` (its footer: field names, types and key-value metadata), read
    on the calling thread (the group E projection reads a blob's footer before any column)."""
    import pyarrow.parquet as pq

    return pq.read_schema(io.BytesIO(data))


def table_from_parquet_bytes(
    data: bytes, columns: Sequence[str] | None = None, *, read_dictionary: Sequence[str] | None = None
):
    """The parquet file ``data`` as an arrow Table (nested columns kept), ``columns`` only when given, decoded from
    Arrow memory; the ``read_dictionary`` columns come back dictionary-encoded (no per-row string)."""
    import pyarrow.parquet as pq

    return pq.read_table(
        _arrow_owned(data),
        columns=list(columns) if columns is not None else None,
        use_threads=False,
        pre_buffer=False,
        read_dictionary=list(read_dictionary) if read_dictionary else None,
    )
