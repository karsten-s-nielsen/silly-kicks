"""The boundary of `scripts/derive_opengoal_range.py`: the openGoal derivation never imports the
ghost-substitution engine (`silly_kicks.gkdv._engine`) -- measuring the marginal distribution of a shipped feature
is NOT running Layer 3's probe.

The boundary is a property of the JOB's process: the pipeline's entry refuses a process that already holds the
engine, once, with the extractor imported (the pining main checked at its entry). A unit does not re-check: a test
process (the read audit, a shared CI shard) also runs gkdv drivers and holds the engine for reasons of its own, and
the units must still run there (refit 4.144.0)."""

from __future__ import annotations

import subprocess
import sys

_ENGINE = "silly_kicks.gkdv._engine"


def _python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603


def test_the_derivation_closure_holds_no_engine():
    """A fresh process that imports the pipeline and its extractor does not hold the engine."""
    r = _python(
        "import sys; import scripts.derive_opengoal_range; "
        "from silly_kicks.tracking._xshot_occurrence import prepare_xshot_training_data; "
        f"print({_ENGINE!r} in sys.modules)"
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"


def test_the_entry_refuses_a_process_that_holds_the_engine():
    """The job's entry refuses before any unit runs; without the engine the same entry runs (``--help``)."""
    run = (
        "import runpy, sys; sys.argv = ['derive_opengoal_range', '--help']; "
        "runpy.run_module('scripts.derive_opengoal_range', run_name='__main__')"
    )
    clean = _python(run)
    assert clean.returncode == 0, clean.stderr
    held = _python(f"import {_ENGINE}; {run}")
    assert held.returncode != 0
    assert "derivation must not import the ghost-substitution engine" in held.stderr


def test_a_unit_runs_in_a_process_that_holds_the_engine(tmp_path):
    """The units and the report run in a process that also holds the engine (the read audit's shared process)."""
    import importlib
    import json

    importlib.import_module(_ENGINE)
    import scripts.derive_opengoal_range as mod
    from scripts._toy_corpora import TOY_PARAMS, build_toy_for
    from tests.scripts._stage_harness import export, run_in_process

    data = build_toy_for("scripts.derive_opengoal_range", tmp_path / "data")
    ctx = run_in_process(mod.PIPELINE, list(TOY_PARAMS["scripts.derive_opengoal_range"]), store=tmp_path / "store",
                         data_root=data)  # fmt: skip
    out = export(ctx, tmp_path / "out")
    assert json.loads((out / "opengoal_distribution.json").read_text(encoding="utf-8"))["n"] > 0
