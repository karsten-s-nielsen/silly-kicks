"""The moved entry point `measure_f1b_feature_delta` (refit 4.144.0; owner ruling 17).

Its pipeline on its staged raw toy gives the output its current main gave on the same match (the golden of
`tests/scripts/goldens/`). The current main read a float64-stored frame corpus; its golden input was the toy's raw idsse
match built by the loader with the frame storage dtype patched to float64, which is what the pipeline's units build.
Floats compare at the owner's rtol 1e-8 for this entry (ruling 70: differences of near-equal features)."""

from __future__ import annotations

import json

import pytest

from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H
from tests.scripts._parity import run_serial

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = pytest.mark.golden

NAME = "measure_f1b_feature_delta"


def test_the_pipeline_gives_the_golden(tmp_path):
    e = G.ENTRIES[NAME]
    e.fixture(tmp_path / "data")
    out = tmp_path / "out"
    run_serial(e.module, tmp_path / "store", tmp_path / "data", list(e.new_argv), out)
    H.assert_matches_golden(NAME, out, rtol=e.rtol, ignore=e.ignore, ignore_lines=e.ignore_lines)
    # the one key the current main lacks (ruling 17): the output says what it measured
    corpus = json.loads((out / "metrics.json").read_text(encoding="utf-8"))["corpus"]
    assert corpus.startswith("1 idsse match(es) of the staged raw dataset 'toyg1raw'") and "179 matches" in corpus
