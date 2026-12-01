"""The old-test job (refit 4.144.0): the old cycle's changed tests, run against the new code.

An ADR-128 pipeline. Its population is the 100 files of ``git diff --name-status 6eee84ce d6bb375b -- tests`` (A and
M; ``OLD_TEST_FILES``, the derived list asserted exactly in ``tests/scripts/hf_jobs/test_old_tests.py``):
  ``checkout``  fetches d6bb375b from ``origin`` (``scripts._old_checkout``); an unreachable commit stops the job
                before any test runs (a tag is the owner's gate).
  ``tests``     one unit per file. The unit runs ONE test module by its path (``python -m pytest <file>``) from an
                overlay OUTSIDE the new tree: d6bb375b's ``tests/`` plus links to every other top-level entry of the
                new tree, so an old test's repo-relative reads (``parents[2] / "scripts"``, ``AGENTS.md``) see the new
                code; the new tree is first on ``PYTHONPATH``. A support file (a helper, a fixture, a conftest) is
                reported as ``support``, not run.
  ``report``    ``old_tests.json`` and ``old_tests.md``: per file, pass, fail with the failing test names, or
                ``cannot_run`` with the missing symbol. the release checks class each failure (a ruling, or a fix before
                commit 2).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

from scripts._stages import FileSet, Pipeline, Stage, main

#: The old cycle's commit (on ``origin/feat/release-refit-144``) and the base the diff is taken against.
OLD_COMMIT = "d6bb375bc008f4f661888c252a52d91c28e10f6e"
NEW_BASE = "6eee84cedaa55b086173c3ca72f8e9bdc129847d"
#: The new tree: this checkout (``/work`` on an HF job).
WORK = pathlib.Path(__file__).resolve().parents[2]
#: One module's wall-clock limit (a hung test is reported, never waited out).
MODULE_TIMEOUT_S = 1800
#: The test runner's module.
RUNNER = "pytest"

OLD_TEST_FILES: tuple[str, ...] = (
    "tests/_idsse_fixtures.py",
    "tests/atomic/test_atomic_features.py",
    "tests/causal/test_causal_e2e.py",
    "tests/conftest.py",
    "tests/coordination/test_orientation_invariance.py",
    "tests/corners/test_effectiveness.py",
    "tests/corners/test_encode.py",
    "tests/corners/test_identify.py",
    "tests/corners/test_reflect.py",
    "tests/corners/test_windows.py",
    "tests/datasets/idsse/README.md",
    "tests/datasets/idsse/per_period_match.parquet",
    "tests/invariants/_loaders.py",
    "tests/invariants/conftest_id_scalar.py",
    "tests/invariants/test_input_convention_detector.py",
    "tests/match_outcome/test_compute.py",
    "tests/providers/sportec/test_parse_penalty_outcome.py",
    "tests/regressions/extratime/test_rt_no_regress.py",
    "tests/sb360/_fixture.py",
    "tests/scripts/_corner_no_window.py",
    "tests/scripts/hf_jobs/test_adopt.py",
    "tests/scripts/hf_jobs/test_adopt_shipped_arm.py",
    "tests/scripts/hf_jobs/test_arm_policy.py",
    "tests/scripts/hf_jobs/test_campaign.py",
    "tests/scripts/hf_jobs/test_campaign_arms.py",
    "tests/scripts/hf_jobs/test_datasets_fields.py",
    "tests/scripts/hf_jobs/test_floor.py",
    "tests/scripts/hf_jobs/test_headtohead.py",
    "tests/scripts/hf_jobs/test_rebaseline_tolerance.py",
    "tests/scripts/test_build_corner_routines.py",
    "tests/scripts/test_build_idsse_per_period_fixture.py",
    "tests/scripts/test_derive_coordination_params.py",
    "tests/scripts/test_loader_pining_events_only.py",
    "tests/scripts/test_loader_pining_kicks.py",
    "tests/scripts/test_loader_pining_skillcorner_e2e.py",
    "tests/scripts/test_loader_pining_stoppage.py",
    "tests/scripts/test_loader_skillcorner_native.py",
    "tests/scripts/test_match_outcome_calibration.py",
    "tests/scripts/test_match_outcome_train.py",
    "tests/scripts/test_open_data_isolation.py",
    "tests/scripts/test_provenance_wiring.py",
    "tests/scripts/test_receiver_validation.py",
    "tests/scripts/test_sb_feature_builds_ignore_time_source.py",
    "tests/scripts/test_train_receiver_model.py",
    "tests/scripts/test_train_win_probability.py",
    "tests/scripts/test_two_arm_ship.py",
    "tests/scripts/test_validate_corners.py",
    "tests/spadl/_sc_restart_scenes.py",
    "tests/spadl/test_add_game_state.py",
    "tests/spadl/test_add_restart_coordinates.py",
    "tests/spadl/test_converter_reorder_regression.py",
    "tests/spadl/test_cross_native_schema.py",
    "tests/spadl/test_cross_provider_parity.py",
    "tests/spadl/test_end_coord_integration.py",
    "tests/spadl/test_gk_fallback_integration.py",
    "tests/spadl/test_goals.py",
    "tests/spadl/test_gradientsports_event_time.py",
    "tests/spadl/test_output_contract.py",
    "tests/spadl/test_schema.py",
    "tests/spadl/test_skillcorner_data_quality.py",
    "tests/spadl/test_skillcorner_penalties.py",
    "tests/spadl/test_skillcorner_restarts.py",
    "tests/spadl/test_sportec_penalty.py",
    "tests/spadl/test_time_source.py",
    "tests/test_add_star_purity.py",
    "tests/test_ci_lint_pins_wired.py",
    "tests/test_ci_pandas_floor_wired.py",
    "tests/test_enrichment_provider_e2e.py",
    "tests/test_idsse_fixture_path.py",
    "tests/test_order_only_readers.py",
    "tests/test_pandas_floor_compat.py",
    "tests/test_public_api_examples.py",
    "tests/test_reflection.py",
    "tests/test_research_artifacts_carry_no_ids.py",
    "tests/test_shot_time_readers.py",
    "tests/tracking/_match_context_probe.py",
    "tests/tracking/test_action_time.py",
    "tests/tracking/test_bekkers_home_away_asymmetry_e2e.py",
    "tests/tracking/test_call_convention_registry.py",
    "tests/tracking/test_d3_direction_invariance.py",
    "tests/tracking/test_declared_constant_values.py",
    "tests/tracking/test_elastic_sync.py",
    "tests/tracking/test_feature_contract.py",
    "tests/tracking/test_geometry_constant_enumeration.py",
    "tests/tracking/test_ghost_gk.py",
    "tests/tracking/test_ghost_gk_id_dtype.py",
    "tests/tracking/test_keeper_identity_roster.py",
    "tests/tracking/test_match_context_lookups.py",
    "tests/tracking/test_match_context_revision_gate.py",
    "tests/tracking/test_mirror_registry.py",
    "tests/tracking/test_pandas_floor_reads.py",
    "tests/tracking/test_provider_skill.py",
    "tests/tracking/test_run_features_blank.py",
    "tests/tracking/test_skillcorner_builder.py",
    "tests/tracking/test_stoppages.py",
    "tests/vaep/test_features.py",
    "tests/vaep/test_vaep.py",
    "tests/win_probability/test_compute.py",
    "tests/win_probability/test_model_hazard.py",
    "tests/win_probability/test_state.py",
)


def is_test_module(path: str) -> bool:
    """A file the runner collects as a module (``test_*.py``); the rest of the population is support."""
    name = pathlib.PurePosixPath(path).name
    return name.startswith("test_") and name.endswith(".py")


def unit_key(path: str) -> str:
    """A stage key for a file path (letters, digits, ``_`` and ``-`` only)."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", path.removeprefix("tests/"))


_BY_KEY = {unit_key(f): f for f in OLD_TEST_FILES}
if len(_BY_KEY) != len(OLD_TEST_FILES):
    raise RuntimeError("old_tests: the unit keys of OLD_TEST_FILES are not injective")


def build_overlay(work: pathlib.Path, old_checkout: pathlib.Path, dest: pathlib.Path) -> pathlib.Path:
    """``dest`` = the old checkout's ``tests/`` (a copy) plus a link to every other top-level entry of ``work``.

    Refuses a ``dest`` inside ``work``: the old tests run outside the new tree. A directory link is a symlink,
    or a junction where a symlink needs a privilege (Windows); a file link is a symlink, or a copy."""
    work, dest = work.resolve(), dest.resolve()
    if dest == work or work in dest.parents:
        raise ValueError(f"the overlay {dest} is inside the new tree {work}; it must be outside")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copytree(old_checkout / "tests", dest / "tests")
    for entry in sorted(work.iterdir()):
        if entry.name in ("tests", ".git") or (dest / entry.name).exists():
            continue
        _link(entry, dest / entry.name)
    return dest


def _link(src: pathlib.Path, dst: pathlib.Path) -> None:
    try:
        dst.symlink_to(src, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir() and os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(src), str(dst))
        elif src.is_file():
            shutil.copy2(src, dst)
        else:
            raise


def pytest_command(
    overlay: pathlib.Path, path: str, *, work: pathlib.Path = WORK
) -> tuple[list[str], dict[str, str], pathlib.Path]:
    """The argv, environment and working folder that run ONE old test module by its path."""
    argv = [sys.executable, "-m", RUNNER, str(overlay / path), "-p", "no:randomly", "-p", "no:cacheprovider"]
    argv += ["-q", "-rf"]
    rest = os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(work), rest) if p)}
    return argv, env, overlay


_MISSING = (
    re.compile(r"ImportError: cannot import name '([^']+)'"),
    re.compile(r"ModuleNotFoundError: No module named '([^']+)'"),
    re.compile(r"AttributeError: module '[^']+' has no attribute '([^']+)'"),
)
_FAILED = re.compile(r"^FAILED (\S+)", re.M)


def classify(returncode: int, output: str) -> dict:
    """The runner's exit code and output as the unit's result: ``pass`` (0), ``fail`` with the failing tests (1),
    or ``cannot_run`` with the missing symbol (a collection error), else ``cannot_run`` with the exit code."""
    failed = _FAILED.findall(output)
    if returncode == 0:
        return {"outcome": "pass", "missing": None, "failed": []}
    if returncode == 1 and failed:
        return {"outcome": "fail", "missing": None, "failed": failed}
    for pattern in _MISSING:
        m = pattern.search(output)
        if m:
            return {"outcome": "cannot_run", "missing": m.group(1), "failed": []}
    return {"outcome": "cannot_run", "missing": None, "failed": failed, "exit_code": returncode}


def run_module(overlay: pathlib.Path, path: str, *, work: pathlib.Path = WORK) -> dict:
    """Run one file of the population; a support file is reported, not run."""
    if not is_test_module(path):
        return {"file": path, "outcome": "support", "missing": None, "failed": []}
    argv, env, cwd = pytest_command(overlay, path, work=work)
    try:
        r = subprocess.run(  # noqa: S603 -- this interpreter, the runner, one test file of the population
            argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=MODULE_TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired:
        return {"file": path, "outcome": "cannot_run", "missing": None, "failed": [], "timeout_s": MODULE_TIMEOUT_S}
    return {"file": path, **classify(r.returncode, r.stdout + r.stderr)}


_OVERLAY: dict[str, pathlib.Path] = {}


def _overlay() -> pathlib.Path:
    """The overlay of this process (built once, in the system temp folder, outside the new tree)."""
    if OLD_COMMIT not in _OVERLAY:
        from scripts._old_checkout import checkout_outside

        root = pathlib.Path(tempfile.gettempdir())
        old = checkout_outside(OLD_COMMIT, root, repo=WORK)
        _OVERLAY[OLD_COMMIT] = build_overlay(WORK, old, root / f"old-tests-overlay-{OLD_COMMIT[:12]}")
    return _OVERLAY[OLD_COMMIT]


def _checkout(key, ctx) -> dict:
    """The fetch, before any test: an unreachable old commit stops the job here."""
    from scripts import _old_checkout

    try:
        _old_checkout.fetch(OLD_COMMIT, repo=WORK)
    except _old_checkout.OldCommitUnreachableError as exc:
        raise RuntimeError(f"old checkout: {exc}") from exc
    return {"old_commit": OLD_COMMIT, "new_base": NEW_BASE}


def _test(key, ctx) -> dict:
    return run_module(_overlay(), _BY_KEY[key])


def _report(key, ctx) -> FileSet:
    by_key = ctx.upstream("tests")
    results = [by_key[k] for k in sorted(by_key)]
    counts: dict[str, int] = {}
    for r in results:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    doc = {"old_commit": OLD_COMMIT, "new_base": NEW_BASE, "counts": dict(sorted(counts.items())), "files": results}
    lines = [f"# Old tests ({OLD_COMMIT[:8]}) against the new code", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(counts.items())] + [""]
    for r in results:
        detail = f" -- missing `{r['missing']}`" if r.get("missing") else ""
        detail += "".join(f"\n  - `{t}`" for t in r.get("failed", []))
        lines.append(f"- `{r['file']}`: **{r['outcome']}**{detail}")
    return FileSet(
        {
            "old_tests.json": json.dumps(doc, indent=2).encode("utf-8"),
            "old_tests.md": ("\n".join(lines) + "\n").encode("utf-8"),
        }
    )


PIPELINE = Pipeline(
    name="old_tests",
    module="scripts.hf_jobs.old_tests",
    params=(),
    stages=(
        Stage(name="checkout", units=lambda ctx: ["only"], work=_checkout, reduce=lambda r, ctx: r["only"]),
        Stage(
            name="tests",
            units=lambda ctx: sorted(_BY_KEY),
            work=_test,
            needs=("checkout",),
            reduce=lambda r, ctx: {k: r[k] for k in sorted(r)},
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
