"""Structural guard: the sharded CI matrix is internally consistent and deterministic.

Sharding the suite with ``pytest-split`` is only a valid PARTITION if (a) the shard axis is contiguous
``1..N``, (b) ``--splits N`` matches ``N``, (c) collection order is pinned (no shuffle plugin) so every
shard collects identically, and (d) no test silently runs in zero shards. This is the pre-flight
complement to the runtime ``shard-reconcile`` job (which proves the node-ID partition on the real run).
Same idiom as ``test_ci_slow_gating_wired`` / ``test_ci_pandas_span_wired``. See the CI-parallelization
ADR.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest
import yaml

pytestmark = pytest.mark.repo_guard

_REPO = pathlib.Path(__file__).resolve().parent.parent
_CI = yaml.safe_load((_REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))


def _defines_njit(src: str) -> bool:
    """True iff ``src`` applies numba ``njit`` -- as a ``@njit(...)`` / ``@numba.njit(...)`` DECORATOR
    or as the ``njit(...)(fn)`` CALL form (``_turnover.py``). AST, not a regex, so a docstring mention
    of ``@njit`` is never a false positive (ADR-056: read code, not prose)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    njit_names = {"njit", "_njit"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                f = dec.func if isinstance(dec, ast.Call) else dec
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                if name in njit_names:
                    return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Call):  # njit(...)(fn)
            inner = node.func.func
            name = inner.attr if isinstance(inner, ast.Attribute) else getattr(inner, "id", None)
            if name in njit_names:
                return True
    return False


def _sharded_cmds() -> list[str]:
    jobs = [_CI["jobs"]["test"]]
    if "slow" in _CI["jobs"]:
        jobs.append(_CI["jobs"]["slow"])
    return [
        s["run"]
        for job in jobs
        for s in job["steps"]
        if "run" in s and "--splits" in s["run"] and "pytest tests/" in s["run"]
    ]


def test_shard_axis_is_contiguous_1_to_N() -> None:
    shards = _CI["jobs"]["test"]["strategy"]["matrix"]["shard"]
    assert shards == list(range(1, len(shards) + 1)), f"test shard axis must be 1..N contiguous, got {shards}"
    slow_shards = _CI["jobs"]["slow"]["strategy"]["matrix"]["slow-shard"]
    assert slow_shards == list(range(1, len(slow_shards) + 1)), (
        f"slow-shard axis must be 1..N contiguous, got {slow_shards}"
    )


def test_splits_value_matches_shard_count() -> None:
    checks = [
        (_CI["jobs"]["test"], len(_CI["jobs"]["test"]["strategy"]["matrix"]["shard"]), "matrix.shard"),
        (_CI["jobs"]["slow"], len(_CI["jobs"]["slow"]["strategy"]["matrix"]["slow-shard"]), "matrix.slow-shard"),
    ]
    for job, n, group_var in checks:
        cmds = [s["run"] for s in job["steps"] if "run" in s and "--splits" in s["run"] and "pytest tests/" in s["run"]]
        assert cmds, f"no sharded pytest commands found for group var {group_var}"
        for cmd in cmds:
            m = re.search(r"--splits\s+(\d+)", cmd)
            assert m and int(m.group(1)) == n, f"--splits must equal shard count {n}: {cmd}"
            assert f"--group ${{{{ {group_var} }}}}" in cmd, f"missing per-shard --group {group_var}: {cmd}"


def test_every_sharded_command_pins_collection_order() -> None:
    for cmd in _sharded_cmds():
        assert "-p no:randomly" in cmd, f"sharded command must pin collection order: {cmd}"


def test_no_collection_shuffling_plugin_in_test_extra() -> None:
    # pytest-randomly (or any shuffle plugin) auto-activates and would break the shard partition; keep
    # it out entirely. Plain text scan on purpose -- `tomllib` is py3.11+ and ABSENT on the CI 3.10 leg
    # (this test itself broke that leg once); a whole-file scan is also stricter (the plugin must not
    # appear ANYWHERE, not just in [test]).
    text = (_REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "pytest-randomly" not in text, (
        "pytest-randomly auto-activates and would break the shard partition; keep it out of pyproject.toml"
    )


def test_benchmark_is_a_standalone_job_not_on_a_shard() -> None:
    assert "benchmark" in _CI["jobs"], "benchmark must be its own parallel job (spec N1)"
    test_runs = " ".join(s.get("run", "") for s in _CI["jobs"]["test"]["steps"])
    assert "--benchmark-only" not in test_runs, "benchmark-only must NOT sit on a sharded test step"


def test_shard_reconcile_job_exists_and_needs_test_and_slow() -> None:
    job = _CI["jobs"].get("shard-reconcile")
    assert job is not None, "shard-reconcile job must exist"
    needs = job["needs"] if isinstance(job["needs"], list) else [job["needs"]]
    assert "test" in needs and "slow" in needs, f"shard-reconcile must need both test and slow, got {needs}"


def test_numba_cache_key_covers_all_njit_files() -> None:
    """Every @njit file (decorator OR call form) must be in the numba actions/cache hashFiles(), or its
    recompiled blob is never saved (cache HIT => no upload) and Lever C silently no-ops for it -- worst
    on the binding windows leg. The ``*_numba*`` naming is NOT relied on (``_turnover.py`` breaks it via
    the call form); this pins coverage so a NEW @njit file fails CI until the key is extended (P5/P10)."""
    njit_files = sorted(
        str(p.relative_to(_REPO)).replace("\\", "/")
        for p in (_REPO / "silly_kicks").rglob("*.py")
        if _defines_njit(p.read_text(encoding="utf-8"))
    )
    # non-vacuity (ADR-056): the detector must still find the awkward call-form file it exists for.
    assert "silly_kicks/xtgk/_turnover.py" in njit_files, (
        "detector no longer finds the call-form njit file (_turnover.py) -- it has drifted"
    )
    # BOTH jobs that compile the kernels (test + the dedicated slow job) must cover every @njit file,
    # or Lever C silently no-ops for the uncovered ones in that job.
    for job_name in ("test", "slow"):
        cache = [s for s in _CI["jobs"][job_name]["steps"] if "actions/cache" in str(s.get("uses", ""))]
        assert cache, f"no numba actions/cache step in the {job_name} job"
        patterns = re.findall(r"'([^']+)'", str(cache[0]["with"]["key"]))
        # Path.glob DOES treat ** as zero-or-more dirs, matching GitHub hashFiles -- fnmatch does NOT.
        covered: set[str] = set()
        for pat in patterns:
            covered |= {str(p.relative_to(_REPO)).replace("\\", "/") for p in _REPO.glob(pat)}
        missing = set(njit_files) - covered
        assert not missing, f"@njit files not covered by the {job_name} numba cache key: {sorted(missing)}"


def test_in_workspace_numba_cache_dir_is_gitignored() -> None:
    """A NUMBA_CACHE_DIR inside the checkout must be gitignored. Untracked, its kernel files make the CI
    tree dirty, and the ADR-128 code identity of a dirty tree is a content hash: a kernel written
    mid-test changes every stage generation (ADR-128's first CI run failed the importance parity test so)."""
    import subprocess

    prefix = "${{ github.workspace }}/"
    dirs = {
        job: str((spec.get("env") or {}).get("NUMBA_CACHE_DIR", ""))
        for job, spec in _CI["jobs"].items()
        if str((spec.get("env") or {}).get("NUMBA_CACHE_DIR", "")).startswith(prefix)
    }
    # non-vacuity: both jobs that compile kernels set an in-workspace cache dir today.
    assert {"test", "slow"} <= set(dirs), f"in-workspace NUMBA_CACHE_DIR jobs drifted: {sorted(dirs)}"
    for job, value in dirs.items():
        probe = f"{value[len(prefix) :]}/probe.nbi"
        rc = subprocess.run(["git", "check-ignore", "-q", probe], cwd=_REPO, check=False).returncode  # noqa: S603, S607 -- fixed argv
        assert rc == 0, f"{job}: NUMBA_CACHE_DIR {value!r} is not gitignored ({probe} not ignored)"
