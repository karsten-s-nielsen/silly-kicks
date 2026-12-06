"""ADR-128 W1N1-vs-W2N2 parity for `validate_team_coordination` (refit 4.144.0, group E; toy = its
TOY_BUILDERS tree).

Each unit carries its stage seconds (the per-stage wall clock), which measure the machine: no two runs store the
same bytes. So the two runs are compared on everything else -- the same units completed, and the same ``metrics.json``
by value once its timing block (``stage_timing``) is left out."""

from __future__ import annotations

import json
import os
import pathlib
import re

import pytest

from scripts._toy_corpora import TOY_BUILDERS, TOY_CAMPAIGN_INPUTS
from tests.scripts._parity import run_fanned, run_serial

MODULE = "scripts.validate_team_coordination"
# every TF-58 provider (the toy params leave out Gradient Sports for the golden's sake): its stoppage path too
ARGS = ["--dataset", "toycoord", "--in-package-params", "--corpus-visibility", "sc_extended"]  # ruling 74
_STAGES = re.compile(r"/(metrics|stoppage|occlusion)/[^/]+/[^/_][^/]*[.]parquet$")


def _report(out: pathlib.Path) -> str:
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    m.pop("stage_timing", None)
    return json.dumps(m, sort_keys=True)  # by value, NaN included


def _units(store: pathlib.Path) -> list[str]:
    return sorted(q.relative_to(store).as_posix() for q in store.rglob("*.parquet") if _STAGES.search(q.as_posix()))


@pytest.mark.slow  # two pipeline runs in subprocesses
def test_w1n1_equals_w2n2(tmp_path):
    data = TOY_BUILDERS[MODULE](tmp_path / "data")
    env = dict(os.environ)
    if MODULE in TOY_CAMPAIGN_INPUTS:
        from scripts._driver_sources import CAMPAIGN_INPUTS_ENV

        env[CAMPAIGN_INPUTS_ENV] = json.dumps(TOY_CAMPAIGN_INPUTS[MODULE](data), sort_keys=True)
    run_serial(MODULE, tmp_path / "s1", data, ARGS, tmp_path / "o1", env=env)
    run_fanned(MODULE, tmp_path / "s2", data, ARGS, tmp_path / "o2", env=env)
    assert _units(tmp_path / "s1") == _units(tmp_path / "s2")
    assert _units(tmp_path / "s1")  # non-vacuous: the units exist
    assert _report(tmp_path / "o1") == _report(tmp_path / "o2")
