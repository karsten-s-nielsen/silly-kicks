"""`penalty_wait_check` (spec r15 section 4.17): the wait from the previous possession's end to a SkillCorner penalty
kick, read from the table that `sc_penalty_check` writes (column ``wait_s``; rows with a kick found).

On HF the table is a declared campaign input (``[[jobs.campaign_inputs]]``): the sc_penalty_check run's output,
read by run key, path and sha256 (`_driver_sources.read_campaign_artifact`)."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from tests.research._atr_fixtures import atr, run

M = atr("penalty_wait_check")
_TABLE = pd.DataFrame({"found": [True, True, False, True], "wait_s": [12.0, 30.5, None, 20.0]})


def test_the_wait_of_the_penalties_with_a_kick():
    lines, values = M.summarize(_TABLE)
    assert values["n_found"] == 3
    assert values["wait_s_min_q10_median_max"] == [12.0, pytest.approx(13.6), 20.0, 30.5]
    assert lines[0] == "penalties with a kick found: 3" and lines[-1] == "DONE"


def test_the_table_is_read_from_the_declared_campaign_input(tmp_path):
    root = tmp_path / "bucket"
    rel = "store/out/sc_penalty_check.parquet"
    (root / "run-1" / rel).parent.mkdir(parents=True)
    _TABLE.to_parquet(root / "run-1" / rel, index=False)
    sha = hashlib.sha256((root / "run-1" / rel).read_bytes()).hexdigest()
    declared = [
        {"bucket": "karstenskyt/hf-refit-scratch", "run_key": "run-1", "path": rel, "sha256": sha, "root": str(root)}
    ]
    out = run(
        "penalty_wait_check", tmp_path, tmp_path / "data", [], env={"SILLY_KICKS_CAMPAIGN_INPUTS": json.dumps(declared)}
    )
    values = json.loads((out / "penalty_wait_check.json").read_text(encoding="utf-8"))
    assert values["n_found"] == 3


def test_no_declared_table_refuses():
    with pytest.raises(ValueError, match=r"sc_penalty_check\.parquet"):
        M.declared_table([])
