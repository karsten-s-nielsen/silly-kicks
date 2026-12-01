"""ADR-128 W1N1-vs-W2N2 parity for `12_prod_probe1` (refit 4.144.0, owner ruling 25; toy = the toy full
ghost-GK artifact).

A probe's output is what it printed, and its timing and memory lines measure the machine: no two runs print the same
bytes. So the two runs are compared on everything else -- the lines its golden compares (the entry's
``ignore_lines`` left out) -- and must run the same units."""

from __future__ import annotations

import re
import sys

import pytest

from scripts._toy_corpora import TOY_PARAMS, toy_session
from tests.scripts import _moved_goldens as G
from tests.scripts._parity import run_fanned, run_serial

NAME = "12_prod_probe1"
MODULE = G.ENTRIES[NAME].module
ARGS = list(TOY_PARAMS[MODULE])


def _kept(out_dir) -> list[str]:
    drop = [re.compile(x) for x in G.ENTRIES[NAME].ignore_lines]
    text = (out_dir / "probe.out").read_text(encoding="utf-8")
    return [ln for ln in text.splitlines() if not any(d.search(ln) for d in drop)]


@pytest.mark.slow  # two pipeline runs in subprocesses
@pytest.mark.skipif(sys.platform == "win32", reason="the probe reads resource (POSIX only)")
def test_w1n1_equals_w2n2(tmp_path):
    import os

    with toy_session(MODULE, tmp_path / "data") as (data, extra_env):
        env = {**os.environ, **extra_env}
        run_serial(MODULE, tmp_path / "s1", data, ARGS, tmp_path / "o1", env=env)
        run_fanned(MODULE, tmp_path / "s2", data, ARGS, tmp_path / "o2", env=env)
    assert _kept(tmp_path / "o1") == _kept(tmp_path / "o2")
    assert _kept(tmp_path / "o1")  # non-vacuous: the compared lines exist
