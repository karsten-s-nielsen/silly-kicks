"""`scripts/_tf23b_g1_dump.py` as an ADR-128 pipeline over the staged raw provider files (refit 4.144.0, the HF
move): one line per match (OK, SKIP, ERROR) in the order of the old loop, the frames as unit results that the index
names, and nothing of them copied into the output."""

from __future__ import annotations

import hashlib
import io
import json

import pandas as pd
import pytest

import scripts._tf23b_g1_dump as D


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The dump on its toy, once: ``(run context, output folder)``."""
    from scripts._toy_corpora import _g1_dump_toy
    from tests.scripts._stage_harness import export, run_in_process

    tmp = tmp_path_factory.mktemp("g1")
    _g1_dump_toy(tmp / "data")
    ctx = run_in_process(D.PIPELINE, ["--dataset", "toyg1raw"], store=tmp / "store", data_root=tmp / "data")
    return ctx, export(ctx, tmp / "out")


def test_one_line_per_match_in_the_order_of_the_old_loop(run):
    """The providers as given (Gradient Sports, then idsse), the matches of each sorted: a conversion that raises is
    an ERROR line and the dump goes on; a match without all its raw files is a SKIP line."""
    _ctx, out = run
    lines = (out / "dump.out").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "ERROR gradientsports/10517: KeyError: 'challenger_player_id'"  # an empty events file
    assert lines[1].startswith("OK idsse/DFL-MAT-J03WMX: ") and lines[1].endswith("-> idsse_DFL-MAT-J03WMX.parquet")
    assert lines[2] == "SKIP idsse/DFL-MAT-NOTRACK: missing cached artifact(s)"
    assert len(lines) == 3


def test_the_index_names_each_frames_file_in_the_store(run):
    ctx, out = run
    (match,) = json.loads((out / "dump.json").read_text(encoding="utf-8"))["matches"]
    assert (match["unit"], match["file"]) == ("idsse__DFL-MAT-J03WMX", "idsse_DFL-MAT-J03WMX.parquet")
    data = ctx.store.read_bytes(match["store_path"])
    assert hashlib.sha256(data).hexdigest() == match["sha256"]
    frames = pd.read_parquet(io.BytesIO(data))
    assert len(frames) == match["rows"] > 0
    assert sorted(int(p) for p in frames["period_id"].dropna().unique()) == match["periods"]
    line = (out / "dump.out").read_text(encoding="utf-8").splitlines()[1]
    assert f"{match['rows']} rows, periods={match['periods']}" in line  # the line and the index agree


def test_the_frames_are_not_copied_into_the_output(run):
    """The frames of the real corpus are several GB: they stay the units' results; the output is two small files."""
    _ctx, out = run
    assert sorted(f.name for f in out.iterdir()) == ["dump.json", "dump.out"]


def test_the_lines_follow_the_order_of_providers(tmp_path):
    from scripts._toy_corpora import _g1_dump_toy
    from tests.scripts._stage_harness import export, run_in_process

    _g1_dump_toy(tmp_path / "data")
    args = ["--dataset", "toyg1raw", "--providers", "idsse,gradientsports", "--tracking-limit", "50"]
    ctx = run_in_process(D.PIPELINE, args, store=tmp_path / "store", data_root=tmp_path / "data")
    lines = (export(ctx, tmp_path / "out") / "dump.out").read_text(encoding="utf-8").splitlines()
    assert [ln.split(":")[0] for ln in lines] == [
        "OK idsse/DFL-MAT-J03WMX",
        "SKIP idsse/DFL-MAT-NOTRACK",
        "ERROR gradientsports/10517",
    ]


def test_an_unknown_provider_is_refused(tmp_path):
    from scripts._toy_corpora import _g1_dump_toy
    from tests.scripts._stage_harness import run_in_process

    _g1_dump_toy(tmp_path / "data")
    with pytest.raises(SystemExit, match="no G1 dump for"):
        run_in_process(
            D.PIPELINE,
            ["--dataset", "toyg1raw", "--providers", "skillcorner"],
            store=tmp_path / "store",
            data_root=tmp_path / "data",
        )
