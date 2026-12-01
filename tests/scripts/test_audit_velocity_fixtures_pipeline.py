"""The moved entry point `audit_velocity_fixtures` (refit 4.144.0).

Its pipeline on the toy test tree gives what its current main gave on the same tree (the golden of
`tests/scripts/goldens/`). The tree is named by `--tests-root`: with no argument the pipeline audits the
repository's own tests, which change with every test edit."""

from __future__ import annotations

import pytest

from scripts._toy_corpora import toy_session
from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H
from tests.scripts._parity import run_serial

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = pytest.mark.golden

NAME = "audit_velocity_fixtures"


def test_the_pipeline_gives_the_golden(tmp_path):
    e = G.ENTRIES[NAME]
    out = tmp_path / "out"
    with toy_session(e.module, tmp_path / "data") as (data, _env):
        args = ["--tests-root", str(data / "audit_tree" / "tests")]
        run_serial(e.module, tmp_path / "store", data, args, out)
    H.assert_matches_golden(NAME, out, rtol=e.rtol, ignore=e.ignore, ignore_lines=e.ignore_lines)
