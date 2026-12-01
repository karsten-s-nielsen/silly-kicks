"""The moved entry point `validate_xtgk_possession_value` (refit 4.144.0), on the library xG.

Its pipeline on its toy (the toy cohort run(s) of `build_xtgk_cohort`, declared as campaign inputs) gives what its
current main wrote from the same cohort as its --cohort-cache files (the golden of `tests/scripts/goldens/`), apart from
the keys and lines that the library xG spec's output changes (section 5.6, owner ruling 16) change or remove."""

from __future__ import annotations

import pytest

from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = pytest.mark.golden

NAME = "validate_xtgk_possession_value"


def test_the_pipeline_gives_the_golden(tmp_path):
    e = G.ENTRIES[NAME]
    _store, _data, out = G.toy_run(NAME, tmp_path)
    H.assert_matches_golden(NAME, out, rtol=e.rtol, ignore=e.ignore, ignore_lines=e.ignore_lines)
