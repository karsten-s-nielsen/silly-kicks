"""The old-test job (refit 4.144.0): the old cycle's changed tests run against the new code.

The 100 files of ``git diff --name-status 6eee84ce d6bb375b -- tests`` (A and M) are the population; each test module
runs by its path from a checkout of d6bb375b's ``tests/`` outside the new tree, the new code first on ``PYTHONPATH``.
A unit's result is pass, fail with the failing test names, or "cannot run" with the missing symbol."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts import _old_checkout
from scripts.hf_jobs import old_tests as ot


def _git_has(commit: str) -> bool:
    argv = ["git", "cat-file", "-e", f"{commit}^{{commit}}"]
    r = subprocess.run(argv, capture_output=True, check=False)  # noqa: S603 -- git, fixed argv
    return r.returncode == 0


def test_campaign_lists_the_100_files():
    assert len(ot.OLD_TEST_FILES) == 100 and len(set(ot.OLD_TEST_FILES)) == 100
    assert all(f.startswith("tests/") for f in ot.OLD_TEST_FILES)
    assert sum(ot.is_test_module(f) for f in ot.OLD_TEST_FILES) == 90  # 10 support files (helpers, fixtures)
    if _git_has(ot.OLD_COMMIT) and _git_has(ot.NEW_BASE):  # the derived population, exactly (ADR-056)
        r = subprocess.run(  # noqa: S603 -- git, fixed argv
            ["git", "diff", "--name-status", ot.NEW_BASE, ot.OLD_COMMIT, "--", "tests"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        )
        derived = sorted(ln.split("\t")[1] for ln in r.stdout.splitlines() if ln[:1] in ("A", "M"))
        assert sorted(ot.OLD_TEST_FILES) == derived
    from scripts._toml import load_toml

    campaign = load_toml(Path("scripts/hf_jobs/campaigns/old_tests.toml"))
    assert [j["job"] for j in campaign["jobs"]] == ["old_tests"]


def test_unreachable_old_commit_stops_the_job(tmp_path, monkeypatch):
    def unreachable(commit, *, repo, remote="origin"):
        raise _old_checkout.OldCommitUnreachableError(f"cannot fetch {commit}")

    monkeypatch.setattr(_old_checkout, "fetch", unreachable)
    from tests.scripts._stage_harness import run_in_process

    with pytest.raises(Exception, match="checkout"):  # the first stage fails: no test unit runs
        run_in_process(ot.PIPELINE, [], store=tmp_path / "s", data_root=tmp_path)
    assert not [p for p in (tmp_path / "s").rglob("*.json") if "/tests/" in p.as_posix()]


def test_old_tests_run_outside_the_new_tree(tmp_path):
    work = tmp_path / "work"
    (work / "silly_kicks").mkdir(parents=True)
    old = tmp_path / "old"
    (old / "tests").mkdir(parents=True)
    with pytest.raises(ValueError, match="outside"):
        ot.build_overlay(work, old, work / "overlay")
    overlay = ot.build_overlay(work, old, tmp_path / "overlay")
    assert (overlay / "tests").is_dir() and (overlay / "silly_kicks").exists()
    assert work.resolve() not in overlay.resolve().parents


def test_new_code_first_on_the_path(tmp_path):
    argv, env, cwd = ot.pytest_command(tmp_path / "overlay", "tests/test_x.py", work=tmp_path / "work")
    assert env["PYTHONPATH"].split(ot.os.pathsep)[0] == str(tmp_path / "work")
    assert argv[:3] == [sys.executable, "-m", "pytest"]
    assert argv[3] == str(tmp_path / "overlay" / "tests" / "test_x.py")
    assert cwd == tmp_path / "overlay"


def test_cannot_run_names_the_missing_symbol():
    out = "E   ImportError: cannot import name 'resolve_gk_geometry' from 'silly_kicks.tracking._gk_geometry'"
    assert ot.classify(2, out) == {"outcome": "cannot_run", "missing": "resolve_gk_geometry", "failed": []}
    out = "E   ModuleNotFoundError: No module named 'silly_kicks.tracking._xt_gk'"
    assert ot.classify(2, out)["missing"] == "silly_kicks.tracking._xt_gk"
    out = "E   AttributeError: module 'scripts._driver' has no attribute 'for_each_old'"
    assert ot.classify(2, out)["missing"] == "for_each_old"


def test_a_failing_module_names_its_failing_tests_and_a_passing_one_passes():
    out = "FAILED tests/test_x.py::test_a - assert 1 == 2\nFAILED tests/test_x.py::test_b[1] - boom\n2 failed, 3 passed"
    assert ot.classify(1, out) == {
        "outcome": "fail",
        "missing": None,
        "failed": ["tests/test_x.py::test_a", "tests/test_x.py::test_b[1]"],
    }
    assert ot.classify(0, "5 passed")["outcome"] == "pass"


def test_a_module_runs_against_the_new_code_end_to_end(tmp_path):
    """A real subprocess: an old test that imports from the new tree passes; one that imports a symbol the new tree
    no longer has is "cannot run"; a support file is reported, not run."""
    work = tmp_path / "work"
    (work / "newpkg").mkdir(parents=True)
    (work / "newpkg" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    old = tmp_path / "old"
    (old / "tests").mkdir(parents=True)
    (old / "tests" / "__init__.py").write_text("", encoding="utf-8")
    ok = "from newpkg import VALUE\n\n\ndef test_v():\n    assert VALUE == 1\n"
    (old / "tests" / "test_ok.py").write_text(ok, encoding="utf-8")
    gone = "from newpkg import GONE\n\n\ndef test_g():\n    pass\n"
    (old / "tests" / "test_gone.py").write_text(gone, encoding="utf-8")
    (old / "tests" / "_helper.py").write_text("X = 1\n", encoding="utf-8")
    overlay = ot.build_overlay(work, old, tmp_path / "overlay")
    assert ot.run_module(overlay, "tests/test_ok.py", work=work)["outcome"] == "pass"
    result = ot.run_module(overlay, "tests/test_gone.py", work=work)
    assert result["outcome"] == "cannot_run" and result["missing"] == "GONE"
    assert ot.run_module(overlay, "tests/_helper.py", work=work)["outcome"] == "support"
