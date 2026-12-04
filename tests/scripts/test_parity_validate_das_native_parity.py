"""ADR-128 W1N1-vs-W2N2 parity for `validate_das_native_parity`
(refit 4.144.0, owner ruling 26; toy = its TOY_BUILDERS tree).

Each unit records its legs' milliseconds per frame, which measure the machine: no two runs store the same bytes. So
the two runs are compared on everything else -- the same parity units completed, and the same ``metrics.json`` by value
once each provider's ``timings_ms_per_frame`` is left out (the golden leaves out the same block)."""

from __future__ import annotations

import json
import os
import pathlib

import pytest

from scripts._toy_corpora import TOY_BUILDERS, TOY_PARAMS
from tests.scripts._parity import run_fanned, run_serial

MODULE = "scripts.validate_das_native_parity"
ARGS = list(TOY_PARAMS[MODULE])


def _metrics(out: pathlib.Path) -> str:
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    for block in m["providers"].values():
        block.pop("timings_ms_per_frame", None)
    return json.dumps(m, sort_keys=True)  # by value, NaN included


def _units(store: pathlib.Path) -> list[str]:
    return sorted(p.name for p in store.rglob("parity/*/*.parquet"))


@pytest.mark.slow  # two pipeline runs in subprocesses
@pytest.mark.skipif(not os.environ.get("SK_DAS_REFERENCE_PYTHON"), reason="SK_DAS_REFERENCE_PYTHON is not set")
def test_w1n1_equals_w2n2(tmp_path):
    data = TOY_BUILDERS[MODULE](tmp_path / "data")
    run_serial(MODULE, tmp_path / "s1", data, ARGS, tmp_path / "o1")
    run_fanned(MODULE, tmp_path / "s2", data, ARGS, tmp_path / "o2")
    assert _units(tmp_path / "s1") == _units(tmp_path / "s2")
    assert _units(tmp_path / "s1")  # non-vacuous: the parity units exist
    assert _metrics(tmp_path / "o1") == _metrics(tmp_path / "o2")
