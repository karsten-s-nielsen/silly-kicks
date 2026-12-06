"""The committed metrica fixture regenerates BYTE FOR BYTE where the versions that wrote it hold.

A parquet file's bytes name their writers: the footer's ``created_by`` (the pyarrow version) and the pandas metadata
(the pandas version, and the string width it wrote). ``tests/datasets/metrica/sample_match.parquet`` was written by
pyarrow 24.0.0 and pandas 2.3.3, the versions ``uv.lock`` pins, so the ``goldens`` job (the exact lock) is where the
byte bar holds; every CI leg checks the content and the column types
(``test_extract_provider_fixtures.py::test_committed_fixtures_regenerate_equal``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow
import pyarrow.parquet as pq
import pytest

from scripts import extract_provider_fixtures as E

pytestmark = pytest.mark.golden  # the exact lock only (tests/test_ci_golden_job_wired.py names this module)

_COMMITTED = Path("tests/datasets/metrica/sample_match.parquet")


def _writers(path: Path) -> tuple[str, str]:
    """(pyarrow, pandas): the versions recorded in the file."""
    f = pq.ParquetFile(path)
    pandas_meta = json.loads(f.schema_arrow.metadata[b"pandas"])
    return str(f.metadata.created_by).rsplit(" ", 1)[-1], str(pandas_meta["pandas_version"])


def test_the_lock_runs_the_fixtures_writers():
    # a moved lock fails here first, with the cause: regenerate the committed fixture under the new lock
    assert (pyarrow.__version__, pd.__version__) == _writers(_COMMITTED)


def test_committed_metrica_fixture_regenerates_byte_equal(tmp_path):
    E._extract_metrica(tmp_path / "sample_match.parquet")
    assert (tmp_path / "sample_match.parquet").read_bytes() == _COMMITTED.read_bytes()
