"""The typed tables of one match: converted once, then read from the cache folder of the match (ADR-145).

A raw tracking file takes 5 to 50 seconds to convert, and the stored tables a tenth of a second to read. The store is
one file beside the raw files, ``typed_tables.zip``: ``key.json``, ``tables.json`` (the names of the tables) and one
Parquet file for each table of the read. So a hit gives each caller the tables of a miss, for the actions as for the
frames. It holds the tables and not the frames, so a change of the bridge needs no new store.

A stored file is read only where its key is equal to the key of the load: the content of the raw files, the source of
the reader, the versions of the packages. Any other file is replaced. No result depends on whether there is
a store, so no driver's token names it.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import warnings
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from scripts._driver import _write_bytes_atomically
from scripts._parquet_bytes import table_from_parquet_bytes

if TYPE_CHECKING:
    import pyarrow as pa

STORE_FILE = "typed_tables.zip"
#: The form of the stored file. Another form gets another number. 2: every table of the read, with ``tables.json``.
_LAYOUT = 2
#: Each provider's folder in ``silly_kicks/ingest``, and the modules outside ``ingest`` that its reader imports.
_READER_SOURCE: dict[str, tuple[str, tuple[str, ...]]] = {
    "idsse": ("dfl", ("providers/sportec/_dfl_tables.py", "providers/sportec/_event_derivation.py")),
    "skillcorner": ("skillcorner", ("spadl/skillcorner.py",)),
    "gradientsports": ("gradientsports", ()),
}


def typed_tables(provider: str, paths: Mapping[str, str | Path], *, store: str | Path | None) -> Mapping[str, pa.Table]:
    """The typed tables of the match whose raw files are ``paths`` (by role), from ``store`` where it holds them.

    ``store`` is the cache folder of the match. With ``None`` the match is converted and nothing is written. A folder
    that takes no write gives the tables and a warning.
    """
    if store is None:
        return _read(provider, paths)
    path, key = Path(store) / STORE_FILE, _key(provider, paths)
    tables = _stored(path, key)
    if tables is None:
        tables = _read(provider, paths)
        try:
            _write_bytes_atomically(path, _packed(tables, key))
        except OSError as exc:
            warnings.warn(f"{path}: the typed tables are not stored ({type(exc).__name__}: {exc})", stacklevel=2)
    return tables


def _read(provider: str, paths: Mapping[str, str | Path]) -> Mapping[str, pa.Table]:
    """Convert the raw files of one match with the typed reader of its provider."""
    if provider == "idsse":
        from silly_kicks.ingest.dfl import read_dfl_match

        return read_dfl_match(paths["metadata"], paths["events"], paths.get("tracking")).tables
    if provider == "skillcorner":
        from silly_kicks.ingest.skillcorner import read_skillcorner_match

        return read_skillcorner_match(paths["metadata"], paths.get("tracking"), events_path=paths.get("events")).tables
    if provider == "gradientsports":
        from silly_kicks.ingest.gradientsports import read_gradientsports_match

        return read_gradientsports_match(
            paths["metadata"], paths["roster"], paths.get("tracking"), events_path=paths.get("events")
        ).tables
    if provider == "statsbomb":  # read with no store: its tables take a second, and the bridge reads others
        from silly_kicks.ingest.statsbomb import read_statsbomb_match

        return read_statsbomb_match(
            paths["metadata"],
            paths["events"],
            lineups_path=paths.get("roster"),
            three_sixty_path=paths.get("freeze_frames"),
        ).tables
    raise ValueError(f"no typed reader for the provider {provider!r}")


def _key(provider: str, paths: Mapping[str, str | Path]) -> dict[str, object]:
    """Each thing that can change the tables. Two loads with one key have the same tables."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa

    return {
        "provider": provider,
        "layout": _LAYOUT,
        "raw": {role: _sha256(Path(path)) for role, path in sorted(paths.items())},
        "reader": {str(name): _sha256(path) for name, path in _reader_files(provider).items()},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
        },
    }


def _reader_files(provider: str) -> dict[str, Path]:
    """The source files of the provider's reader, by their path in the package."""
    import silly_kicks

    root = Path(silly_kicks.__file__).parent
    folder, outside = _READER_SOURCE[provider]
    files = [*root.glob("ingest/*.py"), *root.glob(f"ingest/{folder}/*.py"), *(root / name for name in outside)]
    return {file.relative_to(root).as_posix(): file for file in sorted(files)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _packed(tables: Mapping[str, pa.Table], key: Mapping[str, object]) -> bytes:
    """The stored file: the ZIP adds a checksum for each part, and no compression (Parquet has its own)."""
    import pyarrow.parquet as pq

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as file:
        file.writestr("key.json", json.dumps(key))
        file.writestr("tables.json", json.dumps(sorted(tables)))
        for name in sorted(tables):
            part = io.BytesIO()
            pq.write_table(tables[name], part)
            file.writestr(f"{name}.parquet", part.getvalue())
    return out.getvalue()


def _stored(path: Path, key: Mapping[str, object]) -> dict[str, pa.Table] | None:
    """The tables of the stored file, or ``None``: no file, another key, or a damaged file (with a warning)."""
    from silly_kicks.ingest.schema import assert_schema, declared_schemas

    if not path.exists():
        return None
    declared = {table.name: table for table in declared_schemas()}
    try:
        with zipfile.ZipFile(path) as file:
            if json.loads(file.read("key.json")) != key:
                return None
            names = json.loads(file.read("tables.json"))
            if sorted(n for n in file.namelist() if n.endswith(".parquet")) != sorted(f"{n}.parquet" for n in names):
                raise ValueError("the parts are not the tables of tables.json")
            tables = {name: table_from_parquet_bytes(file.read(f"{name}.parquet")) for name in names}
        for name, table in tables.items():
            assert_schema(table, declared[name])
    except Exception as exc:  # whatever is wrong with the file, the raw files give the tables again
        warnings.warn(
            f"{path}: the stored tables are damaged ({type(exc).__name__}: {exc}); the match is converted again",
            stacklevel=3,
        )
        return None
    return tables
