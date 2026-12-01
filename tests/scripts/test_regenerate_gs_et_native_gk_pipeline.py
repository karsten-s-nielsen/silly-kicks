"""The moved entry point `regenerate_gs_et_native_gk` (refit 4.144.0).

Its pipeline on its staged toy (the raw files of one match) gives the output its cache-reading main gave on the
same files (the golden of `tests/scripts/goldens/`)."""

from __future__ import annotations

import pytest

from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H
from tests.scripts._parity import run_serial

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = pytest.mark.golden

NAME = "regenerate_gs_et_native_gk"


def test_the_pipeline_gives_the_golden(tmp_path):
    e = G.ENTRIES[NAME]
    e.fixture(tmp_path / "data")
    out = tmp_path / "out"
    run_serial(e.module, tmp_path / "store", tmp_path / "data", list(e.new_argv), out)
    H.assert_matches_golden(NAME, out, ignore=e.ignore, ignore_lines=e.ignore_lines)
