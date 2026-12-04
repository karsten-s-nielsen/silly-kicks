"""The data-test campaign (refit 4.144.0; owner rulings 66 and 72): the test modules that hold a
test CI never runs, run as an HF job with the staged datasets mounted.

An ADR-128 pipeline. CI deselects ``e2e`` in every leg, so the population is every test module that holds an
e2e-MARKED test (the pytest marker on a test or in ``pytestmark``; derived from the tree and asserted exactly in
``tests/scripts/hf_jobs/test_test_campaign.py``), minus ``NOT_AN_HF_TEST``. Each module carries its recorded data
sources (``DATA_SOURCES``; owner ruling 72):
  ``staged``      reads the staged datasets: through the test-side seam ``tests/_staged_source.py`` (or the pipeline it
                  runs), under the root the job gives in ``SILLY_KICKS_STAGED_DATA_ROOT``;
  ``fixtures``    reads committed fixtures only;
  ``public``      reads public data over the network (StatsBomb open data, kloppy open data);
  ``pining_raw``  calls pining itself: it tests the pining loader's own build, or reads data no staged dataset holds;
  ``local``       needs a local folder or flag that the owner sets.
A module whose sources are only ``pining_raw`` / ``local`` is on the P2 list (``P2_LIST``) with its reason
(``P2_REASONS``, checked against the staged rosters): its tests skip in the job (owner rulings 72, 79), and the DGX
round of the release checks runs them with the pining token (owner ruling 90). A module whose data a staged dataset
holds reads it through the seam.
  ``tests``   one unit per module. The unit runs the e2e tests of ONE module by its file path (``python -m pytest
              <path> -m e2e -p no:randomly -q -rfs``), never a directory or a node id. Its result is the runner's
              exit code, the counts and the reasons of the skipped tests.
  ``report``  ``data_tests.json`` and ``data_tests.md``: per module pass (at least one e2e test ran and none failed),
              fail with the failing test names, ``skipped`` (no e2e test ran; each skip reason is given) or
              ``cannot_run``; then the P2 list.

The job MOUNTS four datasets under their canonical names (``scripts/hf_jobs/campaigns/data_tests.toml``): the staged
tracking corpus (``--dataset``), the StatsBomb open-data snapshot (``--probe-dataset``), the raw provider files
(``--pool-dataset``) and the staged SB360 corpus (a ``mounts`` entry, recorded as ``--sb360-dataset``)."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
from collections.abc import Mapping

from scripts._stages import FileSet, Param, Pipeline, Stage, main
from scripts.hf_jobs.old_tests import MODULE_TIMEOUT_S, RUNNER, classify, unit_key

#: The tree the modules run in: this checkout (``/work`` on an HF job).
WORK = pathlib.Path(__file__).resolve().parents[2]
#: The environment variable a data test reads the staged data root from.
STAGED_ROOT_ENV = "SILLY_KICKS_STAGED_DATA_ROOT"

#: Why a Databricks module leaves the campaign (owner ruling 72).
_DATABRICKS = "it reads Databricks, which is not an approved data source: it leaves the campaign (owner ruling 72)"

#: The e2e modules that are no HF data test, each with its reason (asserted exactly by the test).
NOT_AN_HF_TEST: Mapping[str, str] = {
    "tests/oracles/test_coordination_production_oracle.py": (
        "it reads the stores of a full-corpus run (the DGX; up to 95 GB), not a staged dataset (owner ruling 55)"
    ),
    "tests/spadl/test_sportec_playeval_e2e.py": _DATABRICKS,
    "tests/test_tracking_real_data_sweep.py": _DATABRICKS,
    "tests/test_xthreat_nll_lakehouse_e2e.py": _DATABRICKS,
    "tests/tracking/test_action_context_real_data_sweep.py": _DATABRICKS,
    "tests/xtgk/test_player_key_contract.py": _DATABRICKS,
}

#: The data-source classes (owner ruling 72).
STAGED, FIXTURES, PUBLIC, PINING_RAW, LOCAL = "staged", "fixtures", "public", "pining_raw", "local"
SOURCE_CLASSES = (STAGED, FIXTURES, PUBLIC, PINING_RAW, LOCAL)

#: Each data-test module's sources (owner ruling 72), asserted against the module's own code by the test.
DATA_SOURCES: Mapping[str, tuple[str, ...]] = {
    "tests/calibration/test_calibration_e2e.py": (STAGED,),
    "tests/causal/test_causal_e2e.py": (FIXTURES,),
    "tests/coordination/test_idsse_half_repro.py": (STAGED,),
    "tests/duels/test_e2e.py": (PUBLIC,),
    "tests/providers/gradientsports/test_appearances.py": (STAGED,),
    "tests/providers/skillcorner/test_appearances.py": (PUBLIC,),
    "tests/providers/sportec/test_appearances.py": (STAGED,),
    "tests/restdefense/test_e2e_method.py": (PUBLIC,),
    "tests/restdefense/test_layer3_arms_e2e.py": (STAGED,),
    "tests/scripts/test_build_sb360_coverage.py": (PUBLIC,),
    "tests/scripts/test_loader_orientation.py": (PINING_RAW,),
    "tests/scripts/test_loader_pining_skillcorner_e2e.py": (PINING_RAW,),
    "tests/scripts/test_loader_skillcorner_native.py": (PINING_RAW,),
    "tests/scripts/test_sb360_open_e2e.py": (PUBLIC,),
    "tests/scripts/test_sb_open_data.py": (PUBLIC,),
    "tests/spadl/test_gradientsports_block_e2e.py": (STAGED,),
    "tests/spadl/test_gradientsports_scoreline_e2e.py": (STAGED,),
    "tests/spadl/test_skillcorner_e2e.py": (STAGED, LOCAL),
    "tests/territory/test_counterfactual_e2e.py": (PUBLIC,),
    "tests/territory/test_e2e.py": (PUBLIC,),
    "tests/test_xthreat_statsbomb_e2e.py": (PUBLIC,),
    "tests/tracking/preprocess/test_velocity_gap_repro_e2e.py": (STAGED,),
    "tests/tracking/test_ball_carrier_numba_parity.py": (FIXTURES,),
    "tests/tracking/test_bekkers_home_away_asymmetry_e2e.py": (STAGED,),
    "tests/tracking/test_builder_kloppy_parity_e2e.py": (PUBLIC, LOCAL),
    "tests/tracking/test_defensive_credit_e2e.py": (STAGED,),
    "tests/tracking/test_fov_companions_licensed_e2e.py": (STAGED,),
    "tests/tracking/test_ghost_gk_frame_restriction.py": (FIXTURES,),
    "tests/tracking/test_gk_skillcorner_roster_e2e.py": (STAGED, LOCAL),
    "tests/tracking/test_gradientsports_player_ids_e2e.py": (STAGED,),
    "tests/tracking/test_obso_orientation_e2e.py": (STAGED,),
    "tests/tracking/test_packing_gs_e2e.py": (STAGED,),
    "tests/tracking/test_restart_coordinates_e2e.py": (STAGED,),
    "tests/tracking/test_shot_goalmouth_sb_e2e.py": (STAGED,),
    "tests/tracking/test_structural_pass_e2e.py": (STAGED,),
    "tests/tracking/test_xcross_attempt_e2e.py": (STAGED,),
    "tests/tracking/test_xshot_occurrence_integration.py": (STAGED,),
}

DATA_TEST_MODULES: tuple[str, ...] = tuple(sorted(DATA_SOURCES))

#: The modules that cannot read a staged dataset (only ``pining_raw`` / ``local`` sources): their tests skip in the
#: job (owner rulings 72, 79). The owner ruled on the list (ruling 90): the DGX round of the release checks runs them
#: with the pining token instead, and no pining token goes to an HF job.
P2_LIST: tuple[str, ...] = tuple(m for m in DATA_TEST_MODULES if set(DATA_SOURCES[m]) <= {PINING_RAW, LOCAL})

#: Why a P2 module cannot read a staged dataset (owner ruling 79).
LOADER_UNDER_TEST, NOT_STAGED = "loader_under_test", "not_staged"
P2_REASON_TEXT: Mapping[str, str] = {
    LOADER_UNDER_TEST: "tests the pining loader's own build; the staged corpus is that loader's output",
    NOT_STAGED: "reads pining data that no staged dataset holds",
}

#: Each P2 module's reason and the real data it reads, as ``(provider, match id)`` pairs (``None``: the first listed
#: match). The test checks the pairs against the staged rosters: ``not_staged`` only where no roster holds them.
P2_REASONS: Mapping[str, tuple[str, tuple[tuple[str, str | None], ...]]] = {
    "tests/scripts/test_loader_orientation.py": (LOADER_UNDER_TEST, (("skillcorner", None),)),
    "tests/scripts/test_loader_pining_skillcorner_e2e.py": (
        LOADER_UNDER_TEST,
        (("skillcorner", None), ("idsse", None), ("gradientsports", None)),
    ),
    "tests/scripts/test_loader_skillcorner_native.py": (LOADER_UNDER_TEST, (("skillcorner", "1886347"),)),
}

_BY_KEY = {unit_key(m): m for m in DATA_TEST_MODULES}
if len(_BY_KEY) != len(DATA_TEST_MODULES):
    raise RuntimeError("data_tests: the unit keys of DATA_TEST_MODULES are not injective")


def module_of(key: str) -> str:
    """The test module of a unit key."""
    return _BY_KEY[key]


def pytest_command(
    module: str, *, data_root: pathlib.Path | str | None, work: pathlib.Path | None = None
) -> tuple[list[str], dict[str, str], pathlib.Path]:
    """The argv, environment and working folder that run ONE test module by its file path. A directory, a node id
    or a pattern is refused: the campaign never runs more than the one module a unit names."""
    if not re.fullmatch(r"tests/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py", module):
        raise ValueError(f"{module!r} is not the file path of one test module")
    work = WORK if work is None else work
    argv = [
        sys.executable,
        "-m",
        RUNNER,
        str(work / module),
        "-m",
        "e2e",
        "-p",
        "no:randomly",
        "-p",
        "no:cacheprovider",
    ]
    argv += ["-q", "-rfs"]
    env = {**os.environ, **({STAGED_ROOT_ENV: str(data_root)} if data_root is not None else {})}
    return argv, env, work


_COUNT = re.compile(r"(\d+) (passed|failed|skipped|errors?)\b")
_OUTCOMES = ("passed", "failed", "skipped", "errors")
#: A skipped test's line in the runner's short summary (``-rs``): ``SKIPPED [1] path:line: reason``.
_SKIP = re.compile(r"^SKIPPED \[\d+\] (?:[^:]+:\d+: )?(.*)$")


def summarize(returncode: int, output: str) -> dict:
    """The runner's exit code and output as a unit's result. The unit runs the module's e2e tests only (``-m e2e``), so
    the counts are its data tests': ``pass`` needs at least one e2e test run and passed and none failed; ``skipped``
    when no e2e test ran (each skip reason is kept, the real cause); fail and cannot_run as `old_tests.classify`."""
    base = classify(returncode, output)
    last = (output.strip().splitlines() or [""])[-1]
    n = dict.fromkeys(_OUTCOMES, 0)
    for value, name in _COUNT.findall(last):
        n["errors" if name.startswith("error") else name] = int(value)
    outcome = base["outcome"]
    if outcome == "pass" and n["passed"] == 0:
        outcome = "skipped" if n["skipped"] > 0 else "cannot_run"
    reasons = sorted({m.group(1).strip() for ln in output.splitlines() if (m := _SKIP.match(ln.strip()))})
    return {
        "outcome": outcome,
        "exit_code": returncode,
        **n,
        "failed_tests": base["failed"],
        "missing": base["missing"],
        "skip_reasons": reasons,
    }


def run_module(module: str, *, data_root: pathlib.Path | str | None, work: pathlib.Path | None = None) -> dict:
    """Run one module of the population in a subprocess; a hung module is reported, never waited out."""
    argv, env, cwd = pytest_command(module, data_root=data_root, work=work)
    try:
        r = subprocess.run(  # noqa: S603 -- this interpreter, the runner, one test module of the population
            argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=MODULE_TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired:
        none = dict.fromkeys(_OUTCOMES, 0)
        return {"module": module, "sources": list(DATA_SOURCES.get(module, ())), "outcome": "cannot_run",
                "exit_code": None, **none, "failed_tests": [], "missing": None, "skip_reasons": [],
                "timeout_s": MODULE_TIMEOUT_S}  # fmt: skip
    return {
        "module": module,
        "sources": list(DATA_SOURCES.get(module, ())),
        **summarize(r.returncode, r.stdout + r.stderr),
    }


def _test(key, ctx) -> dict:
    return run_module(_BY_KEY[key], data_root=ctx.data_root, work=WORK)


def _report(key, ctx) -> FileSet:
    by_key = ctx.upstream("tests")
    results = [by_key[k] for k in sorted(by_key)]
    counts: dict[str, int] = {}
    for r in results:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    p2 = [r["module"] for r in results if r["module"] in P2_LIST]
    doc = {"counts": dict(sorted(counts.items())), "modules": results, "p2_list": p2}
    lines = ["# Data tests against the staged datasets", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(counts.items())] + [""]
    for r in results:
        detail = f" ({r['passed']} passed, {r['failed']} failed, {r['skipped']} skipped, {r['errors']} errors;"
        detail += f" sources: {', '.join(r.get('sources') or ['unrecorded'])})"
        detail += f" -- missing `{r['missing']}`" if r.get("missing") else ""
        detail += "".join(f"\n  - `{t}`" for t in r.get("failed_tests", []))
        detail += "".join(f"\n  - skipped: {s}" for s in r.get("skip_reasons", []))
        lines.append(f"- `{r['module']}`: **{r['outcome']}**{detail}")
    lines += ["", "## P2: modules that cannot read a staged dataset (owner rulings 72, 79)", ""]
    lines += [f"- `{m}` ({', '.join(DATA_SOURCES[m])}): {P2_REASON_TEXT[P2_REASONS[m][0]]}" for m in p2] or ["- none"]
    return FileSet(
        {
            "data_tests.json": json.dumps(doc, indent=2).encode("utf-8"),
            "data_tests.md": ("\n".join(lines) + "\n").encode("utf-8"),
        }
    )


PIPELINE = Pipeline(
    name="data_tests",
    module="scripts.hf_jobs.test_campaign",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("probe_dataset", str, required=True, help="the StatsBomb open-data snapshot"),
        Param("pool_dataset", str, required=True, help="the staged raw provider files"),
        Param("sb360_dataset", str, "sb360_corpus", help="the staged SB360 corpus (a `mounts` entry of the job)"),
    ),
    stages=(
        Stage(
            name="tests",
            units=lambda ctx: sorted(_BY_KEY),
            work=_test,
            reduce=lambda r, ctx: {k: r[k] for k in sorted(r)},
            uses_dataset=True,
            extra_datasets=("probe_dataset", "pool_dataset", "sb360_dataset"),
            dataset_files=lambda ctx: ["*"],  # a test reads what it needs: the job mounts the dataset whole
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("tests",),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
