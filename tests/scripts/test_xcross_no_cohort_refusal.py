"""xCross refuses to ship when its probe stage captured no cohort (ADR-128; the TF-19 substitution probe).

A run whose ``--probe-providers`` names no provider of a probe game captures an empty probe cohort: the probe
stage's output is a FileSet with no files. The ``assemble`` unit materializes it and must refuse with its own message
("the probe stage captured no cohort"), so the operator sees the cause. Before the empty-FileSet fix
(``_stages._write_fileset_files`` made no directory), the executor's job-local FileSet cache raised
``FileNotFoundError`` at ``os.replace`` first, and the message never appeared.

The executor records a failed unit's error in the store (``<unit>.failed.json``, ``error`` = ``"<Type>: <message>"``),
not on stderr, so the test reads that record.
"""

from __future__ import annotations

import json

import pytest

from scripts._toy_corpora import build_xcross_corpus, build_xcross_probe_corpus, xshot_arms
from tests.scripts._parity import cli

pytest.importorskip("xgboost")
pytest.importorskip("ruthless")

MODULE = "scripts.train_xcross_attempt"


@pytest.mark.slow  # slow: a serial toy xCross run up to its fit stage (ADR-023)
def test_a_run_with_no_probe_cohort_refuses_with_the_xcross_message(tmp_path):
    data = tmp_path / "data"
    build_xcross_corpus(data / "toyxc")
    build_xcross_probe_corpus(data / "toyxcprobe")  # gradientsports probe games only
    args = [
        "--dataset",
        "toyxc",
        "--probe-dataset",
        "toyxcprobe",
        "--probe-providers",
        "sportec",  # no probe game has this provider, so the gated cohort is empty
        "--arms-json",
        xshot_arms(data / "toyxc", paired=False),
        "--n-trials",
        "4",
    ]
    p = cli(
        MODULE, tmp_path / "s", data, args, "--run-all", "--workers", "1", "--out", str(tmp_path / "o"), check=False
    )
    assert p.returncode != 0
    failed = sorted((tmp_path / "s").rglob("assemble/*/only.failed.json"))
    assert len(failed) == 1, [str(f) for f in failed]
    error = json.loads(failed[0].read_text(encoding="utf-8"))["error"]
    assert error.startswith("RuntimeError: the probe stage captured no cohort"), error
