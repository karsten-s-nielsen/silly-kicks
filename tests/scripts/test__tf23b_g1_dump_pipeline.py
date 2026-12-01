"""The moved entry point `_tf23b_g1_dump` (refit 4.144.0).

Its pipeline on its staged raw toy gives what its cache-reading main gave on the same files (the golden of
`tests/scripts/goldens/`): the printed lines, and the frames of each match that converts. The frames are the units'
results in the run's store, never copied into the output, so the test lays each one out under the name `dump.json`
gives it -- the folder the old main wrote -- and compares that folder with the golden."""

from __future__ import annotations

import hashlib
import importlib
import json

import pytest

from tests.scripts import _moved_goldens as G
from tests.scripts import _moved_harness as H
from tests.scripts._stage_harness import export, run_in_process

# A stored output is valid in the environment that made it: the `goldens` CI job runs this test on the exact
# uv.lock (owner ruling 2026-11-23); every other leg deselects it.
pytestmark = pytest.mark.golden

NAME = "_tf23b_g1_dump"


def test_the_pipeline_gives_the_golden(tmp_path):
    e = G.ENTRIES[NAME]
    e.fixture(tmp_path / "data")
    pipeline = importlib.import_module(e.module).PIPELINE
    ctx = run_in_process(pipeline, list(e.new_argv), store=tmp_path / "store", data_root=tmp_path / "data")
    out = export(ctx, tmp_path / "out")
    matches = json.loads((out / "dump.json").read_text(encoding="utf-8"))["matches"]
    assert matches, "the toy has one match that converts"
    for match in matches:
        data = ctx.store.read_bytes(match["store_path"])
        assert data is not None, match["store_path"]
        assert hashlib.sha256(data).hexdigest() == match["sha256"]  # the index names the bytes it measured
        (out / match["file"]).write_bytes(data)
    H.assert_matches_golden(NAME, out, ignore=e.ignore, ignore_lines=e.ignore_lines)
