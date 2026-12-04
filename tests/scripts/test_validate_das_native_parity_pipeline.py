"""The moved entry point `validate_das_native_parity` (refit 4.144.0, owner ruling 26).

Its pipeline on the toy (three staged velocity-bearing matches) gives the parity table its main wrote when pining
served the same matches, both with the same reference interpreter (the golden of `tests/scripts/goldens/`)."""

from __future__ import annotations

import os

import pytest

from scripts._toy_corpora import toy_session
from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H
from tests.scripts._parity import run_serial

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = pytest.mark.golden

# The reference leg runs accessible-space 2.0.15 under pandas 2 in its own interpreter ($SK_DAS_REFERENCE_PYTHON: the
# job image's /opt/das-ref, the DGX's py2ref); a run without it cannot score a match.
_NO_REFERENCE = pytest.mark.skipif(
    not os.environ.get("SK_DAS_REFERENCE_PYTHON"), reason="SK_DAS_REFERENCE_PYTHON is not set (the reference leg)"
)

NAME = "validate_das_native_parity"


@_NO_REFERENCE
def test_the_pipeline_gives_the_golden(tmp_path):
    e = G.ENTRIES[NAME]
    out = tmp_path / "out"
    with toy_session(e.module, tmp_path / "data") as (data, extra_env):
        run_serial(e.module, tmp_path / "store", data, list(e.new_argv), out, env={**os.environ, **extra_env})
    H.assert_matches_golden(NAME, out, rtol=e.rtol, ignore=e.ignore, ignore_lines=e.ignore_lines)
