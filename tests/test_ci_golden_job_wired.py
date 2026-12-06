"""Structural guard: the golden tests run in ONE pinned environment (owner ruling 2026-11-23, refit 4.144.0).

A golden test compares a moved entry point's pipeline with a stored output of its old main. A stored output is
valid only in the environment that made it. Measured: with the library versions of the Python 3.10 leg 4 of 27
goldens fail, with the pandas-floor leg's 6 of 27, and two of the failures are not last-bit differences (a
receiver top-1, a fitted model's bytes). So the golden tests carry the ``golden`` marker, every other CI leg
deselects them, and the ``goldens`` job runs them once on the exact ``uv.lock`` at Python 3.12: the environment
of the HF job image, where the pipelines run. The reconcile job proves that the move dropped no test.

This guard reads ``ci.yml`` and the test sources; the run-time proof is the reconcile job's conservation check.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re

import pytest
import yaml

pytestmark = pytest.mark.repo_guard

_REPO = pathlib.Path(__file__).resolve().parent.parent
_CI = yaml.safe_load((_REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
_SELECTION = "not e2e and not slow and not golden"


def _runs(job: dict) -> list[str]:
    return [str(s["run"]) for s in job["steps"] if "run" in s]


def _pytest_selections(job: dict) -> list[str]:
    """The ``-m`` selection of every pytest call of a job (its run and its collect steps)."""
    out = []
    for run in _runs(job):
        if "pytest tests/" in run:
            m = re.search(r'-m "([^"]+)"', run)
            assert m is not None, f"a pytest call without a selection: {run}"
            out.append(m.group(1))
    return out


def test_the_golden_marker_is_registered() -> None:
    # text, not a TOML parse: tomllib is Python 3.11+ and CI runs 3.10
    text = (_REPO / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(r"^markers = \[$(.*?)^\]", text, flags=re.S | re.M)
    assert block is not None, "no pytest markers list in pyproject.toml"
    assert re.search(r'^\s+"golden: ', block.group(1), flags=re.M), block.group(1)


#: The unit tests of the compare itself. They plant their own files and read no stored output, so they hold in
#: every environment and stay in every leg.
_COMPARE_OWN_TESTS = frozenset({"test_moved_harness_compare.py"})

#: The modules that define and call an ``assert_matches_golden`` of their OWN, not the harness's: main 4.145.0's
#: tracking-batch value snapshots, which hold in every environment. Named one by one (not every module that defines
#: the name), so a new module that wraps the harness compare under the same name is still counted.
_OWN_COMPARE_MODULES = frozenset({"tests/regressions/tracking_batch/test_value_snapshots.py"})

#: Byte checks of a committed file that hold only under the versions that wrote it, which the exact ``uv.lock``
#: pins: they carry the marker so that only the ``goldens`` job runs them, though they compare no stored golden.
#: Each first asserts that the running versions are the file's recorded writers; every other leg checks the content.
_LOCK_BYTE_CHECKS = frozenset({"tests/scripts/test_extract_provider_fixtures_lock.py"})


def _golden_modules() -> dict[pathlib.Path, ast.Module]:
    """Every test module that compares a STORED golden: a call of the harness's ``assert_matches_golden`` outside the
    compare's own unit tests and the named modules with a compare of their own."""
    found = {}
    for path in sorted((_REPO / "tests").rglob("test_*.py")):
        src = path.read_text(encoding="utf-8")
        if "assert_matches_golden" not in src or path.name in _COMPARE_OWN_TESTS:
            continue
        if path.relative_to(_REPO).as_posix() in _OWN_COMPARE_MODULES:
            continue
        tree = ast.parse(src)
        if any(
            isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) == "assert_matches_golden"
            for n in ast.walk(tree)
        ):
            found[path] = tree
    return found


def _module_marks(tree: ast.Module) -> set[str]:
    """The markers a module sets for all its tests (``pytestmark = pytest.mark.x`` or a list of them)."""
    marks: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "pytestmark" for t in node.targets):
            values = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            marks |= {ast.unparse(v).removeprefix("pytest.mark.") for v in values}
    return marks


def test_every_golden_test_carries_the_marker_and_is_not_slow() -> None:
    modules = _golden_modules()
    from tests.scripts._moved_goldens import ENTRIES

    assert len(modules) >= len(ENTRIES), f"{len(modules)} golden test modules for {len(ENTRIES)} golden entries"
    unmarked = [p.name for p, tree in modules.items() if "golden" not in _module_marks(tree)]
    assert not unmarked, f"golden test modules without `pytestmark = pytest.mark.golden`: {unmarked}"
    # one job runs a test: a golden test in the slow job too would run twice (and in the wrong environment)
    slow = [p.name for p, tree in modules.items() if "slow" in ast.unparse(tree).split("def test_", 1)[0]]
    assert not slow, f"a golden test module must not be slow: {slow}"


def test_the_compare_own_tests_plant_their_files() -> None:
    """The exemption above holds only for a module that replaces the golden folder with its own planted files."""
    for name in _COMPARE_OWN_TESTS:
        src = (_REPO / "tests" / "scripts" / name).read_text(encoding="utf-8")
        assert 'monkeypatch.setattr(H, "GOLDENS"' in src, f"{name} reads the stored goldens: it is a golden test"
        assert "mark.golden" not in src, name


def test_the_own_compare_modules_compare_with_their_own_function() -> None:
    """The exemption above holds only for a module that defines its own top-level ``assert_matches_golden``, imports
    none of the harness, and carries no golden marker."""
    for rel in _OWN_COMPARE_MODULES:
        src = (_REPO / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert any(isinstance(n, ast.FunctionDef) and n.name == "assert_matches_golden" for n in tree.body), rel
        imported = [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        assert not [i for i in imported if "_moved_goldens" in i or "_moved_harness" in i], (rel, imported)
        assert "mark.golden" not in src, rel


def test_only_golden_test_modules_carry_the_marker() -> None:
    """The marker moves a test out of every other leg: a module that compares no golden must not carry it."""
    golden = {p for p in _golden_modules()} | {(_REPO / rel).resolve() for rel in _LOCK_BYTE_CHECKS}
    stray = []
    for path in sorted((_REPO / "tests").rglob("test_*.py")):
        src = path.read_text(encoding="utf-8")
        if "mark.golden" in src and path.resolve() not in golden and path != pathlib.Path(__file__).resolve():
            stray.append(path.name)
    assert not stray, stray


def test_each_lock_byte_check_asserts_its_writers_then_compares_bytes() -> None:
    """The exemption above holds only for a module marked golden at module level that checks the running versions
    against the file's recorded writers and compares bytes."""
    for rel in _LOCK_BYTE_CHECKS:
        tree = ast.parse((_REPO / rel).read_text(encoding="utf-8"))
        assert "golden" in _module_marks(tree), rel
        src = ast.unparse(tree)
        assert "pyarrow.__version__" in src and "pd.__version__" in src and ".read_bytes()" in src, rel


def test_every_other_leg_deselects_the_golden_tests() -> None:
    for name in ("test",):
        selections = _pytest_selections(_CI["jobs"][name])
        assert selections, f"job {name} has no pytest call"
        assert set(selections) == {_SELECTION}, f"job {name} selects {selections}"
    # the slow job is disjoint by the marker rule above; its selection stays the slow one
    slow = _pytest_selections(_CI["jobs"]["slow"])
    assert "slow and not e2e" in slow and "not e2e" in slow, slow


def test_the_goldens_job_runs_on_the_cpu_type_that_made_the_goldens() -> None:
    """Owner ruling 50 (2026-11-24): every golden was made on aarch64 (the DGX), and x86 gives other last bits that
    main's arithmetic amplifies (the derive_coordination_params golden: 438 floats; a circular SD -0.0 against 8.5e-07;
    measured on Windows and on Linux x86 with the exact lock) -- so the goldens job runs on GitHub's arm64 runner, and a
    golden made elsewhere fails."""
    assert _CI["jobs"]["goldens"]["runs-on"] == "ubuntu-24.04-arm"
    made_on = {p.parent.name: json.loads(p.read_text(encoding="utf-8")).get("made_on_machine")
               for p in (_REPO / "tests" / "scripts" / "goldens").glob("*/RECORD.json")}  # fmt: skip
    assert made_on and {m for m in made_on.values()} == {"aarch64"}, made_on


def test_the_goldens_job_runs_them_on_the_exact_lock_at_python_312() -> None:
    job = _CI["jobs"]["goldens"]
    assert str(job["runs-on"]).startswith("ubuntu"), job["runs-on"]
    setup = [s for s in job["steps"] if "setup-python" in str(s.get("uses", ""))]
    assert setup and str(setup[0]["with"]["python-version"]) == "3.12"
    runs = _runs(job)
    install = [r for r in runs if "uv sync" in r]
    assert len(install) == 1, runs
    # the exact lock (no resolution), with the extras and the group of the job image
    for token in ("--frozen", "--extra train", "--group hfjobs", "--extra test"):
        assert token in install[0], f"{token!r} missing from {install[0]!r}"
    assert not any("uv pip install" in r or "pip install -e" in r for r in runs), "no second, unpinned install"
    tests = [r for r in runs if "pytest tests/" in r and "--co" not in r]
    assert len(tests) == 1 and '-m "golden and not e2e"' in tests[0], tests
    assert "--splits" not in tests[0], "the golden tests run in one job"


def test_the_reconcile_job_counts_the_golden_tests_once() -> None:
    """Conservation: the tests that left the matrix reappear exactly once, in the goldens job."""
    goldens = _CI["jobs"]["goldens"]
    uploads = [s["with"]["name"] for s in goldens["steps"] if "upload-artifact" in str(s.get("uses", ""))]
    assert uploads == ["golden-full-nodeids"], uploads
    reconcile = _CI["jobs"]["shard-reconcile"]
    needs = reconcile["needs"] if isinstance(reconcile["needs"], list) else [reconcile["needs"]]
    assert "goldens" in needs, needs
    patterns = [s["with"]["pattern"] for s in reconcile["steps"] if "download-artifact" in str(s.get("uses", ""))]
    assert "golden-full-nodeids" in patterns, patterns
    body = "\n".join(_runs(reconcile))
    assert "no golden-full-nodeids" in body, "an empty golden set must fail, not pass having observed nothing"
    assert "nonslow_primary | slow_full | golden_full" in body, "the conservation union must include the golden set"


def _top_level_skips(tree: ast.Module) -> list[str]:
    """The import-time skips of a module: an ``importorskip`` or a ``skip(..., allow_module_level=True)`` call in a
    top-level statement (outside every def and class body)."""
    found = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            module_level = any(
                k.arg == "allow_module_level" and isinstance(k.value, ast.Constant) and k.value.value is True
                for k in node.keywords
            )
            if name.endswith("importorskip") or (name.endswith("skip") and module_level):
                found.append(ast.unparse(node))
    return found


def _golden_marked_modules() -> list[pathlib.Path]:
    """Every test module that carries the golden marker (the stored-golden modules and ``_LOCK_BYTE_CHECKS``)."""
    here = pathlib.Path(__file__).resolve()
    return [
        p
        for p in sorted((_REPO / "tests").rglob("test_*.py"))
        if p.resolve() != here and "mark.golden" in p.read_text(encoding="utf-8")
    ]


def test_the_import_skip_scan_sees_both_forms() -> None:
    planted = "\n".join(
        [
            "import pytest",
            "pytest.importorskip('statsbombpy')",
            "pytest.skip('no lock', allow_module_level=True)",
            "def test_x():",
            "    pytest.importorskip('statsbombpy')",
            "    pytest.skip('in the body')",
        ]
    )
    assert _top_level_skips(ast.parse(planted)) == [
        "pytest.importorskip('statsbombpy')",
        "pytest.skip('no lock', allow_module_level=True)",
    ]


def test_no_golden_module_skips_at_import() -> None:
    """A golden test skips inside its body, never at import. The reconcile job checks that non-slow, slow and golden
    partition the ``not e2e`` set; it collects ``not e2e`` in the slow job's environment, and the goldens job collects
    in the lock's (with the hfjobs group). An import-time skip on a package that only the lock has hides the node from
    the first collection and not the second: cross-runner collection divergence. Every golden-marked module is
    scanned, and both forms count (``importorskip`` and ``skip(..., allow_module_level=True)``)."""
    modules = _golden_marked_modules()
    assert len(modules) >= len(_golden_modules()) + len(_LOCK_BYTE_CHECKS)  # non-vacuous: both classes are scanned
    bad = {p.name: s for p in modules if (s := _top_level_skips(ast.parse(p.read_text(encoding="utf-8"))))}
    assert not bad, f"golden modules that skip at import (skip inside the test instead): {bad}"
