"""A bare ruff run covers the CI lint scope only (owner ruling 2026-11-22).

CI lints ``silly_kicks/ tests/ scripts/`` (`.github/workflows/ci.yml`). ``docs/`` holds research harness scripts
that are not lint-gated. A ``ruff check --fix`` or ``ruff format`` whose file list is EMPTY falls back to the whole
repository; that rewrote 24 files under ``docs/research`` twice (2026-11-21 and 2026-11-22: a shell variable that
held the file list stayed unset after a failed step). ``extend-exclude = ["docs"]`` under ``[tool.ruff]`` makes the
bare default equal the CI scope. ``force-exclude`` stays off, so a docs file that is NAMED is still linted.
"""

from __future__ import annotations

import pathlib

import yaml

from scripts._toml import load_toml

_REPO = pathlib.Path(__file__).resolve().parent.parent


def _ruff() -> dict:
    return load_toml(_REPO / "pyproject.toml")["tool"]["ruff"]


def test_a_bare_ruff_run_skips_docs():
    assert "docs" in _ruff().get("extend-exclude", [])


def test_a_named_docs_file_is_still_linted():
    """``force-exclude`` would make ruff skip a docs file even when it is named: the research scripts that the HF
    move converts are linted by name, so the switch must stay off."""
    assert not _ruff().get("force-exclude", False)


def test_the_exclusion_takes_nothing_from_the_ci_lint_scope():
    """Each directory CI lints is outside the excluded set: the guard narrows the bare default, never the gate."""
    workflow = yaml.safe_load((_REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["lint"]["steps"]
    commands = [s.get("run", "") for s in steps if s.get("run", "").startswith(("ruff check", "ruff format"))]
    assert len(commands) == 2, commands
    excluded = {e.strip("/") for e in _ruff().get("extend-exclude", [])}
    for command in commands:
        scope = [a.strip("/") for a in command.split() if a.endswith("/")]
        assert scope == ["silly_kicks", "tests", "scripts"], command
        assert not excluded & {s.split("/")[0] for s in scope}
