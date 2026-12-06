"""The moved entry point `12_prod_probe3` (refit 4.144.0, owner ruling 25).

Its pipeline on the toy full ghost-GK artifact prints what its DGX script printed for the same artifact, the lines
that measure the machine left out (the golden of `tests/scripts/goldens/`). POSIX only (``resource``, fork)."""

from __future__ import annotations

import os
import sys

import pytest

from scripts._toy_corpora import toy_session
from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H
from tests.scripts._parity import run_serial

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = [
    pytest.mark.golden,
    pytest.mark.skipif(sys.platform == "win32", reason="the probe reads resource (POSIX only)"),
]

NAME = "12_prod_probe3"


def test_the_pipeline_gives_the_golden(tmp_path):
    e = G.ENTRIES[NAME]
    out = tmp_path / "out"
    with toy_session(e.module, tmp_path / "data") as (data, extra_env):
        run_serial(e.module, tmp_path / "store", data, list(e.new_argv), out, env={**os.environ, **extra_env})
    H.assert_matches_golden(NAME, out, rtol=e.rtol, ignore=e.ignore, ignore_lines=e.ignore_lines)
