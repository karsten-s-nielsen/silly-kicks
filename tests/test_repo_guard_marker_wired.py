"""The repository guards carry the ``repo_guard`` marker, and only they do (owner ruling 2026-12-05).

A repository guard reads the repository (its files, its CI, its docs), not the library's behaviour. The owner's test
rule: at the end of a build, before the reviews, the builder runs the marked files once, by path. The two commands are
in ``docs/context/ci.md``. This module holds the marked set equal to the rule, in both directions. It reads the sources
only and collects no test.

The rule: a test file is a guard when its basename matches a name pattern (case-exact, so the same on every OS), or
when its source holds a repository-scan token and imports no repository code, or when ``_DECLARED_IN`` names it.
``_DECLARED_OUT`` removes a file that the rule matches in error.

The limit: a guard that matches no name pattern and imports repository code, or that reads the repository with no
listed token, is missed until ``_DECLARED_IN`` names it.
"""

from __future__ import annotations

import ast
import re
from fnmatch import fnmatchcase
from functools import cache
from pathlib import Path

import pytest

pytestmark = pytest.mark.repo_guard

_ROOT = Path(__file__).resolve().parents[1]
_NAME_PATTERNS = ("test_ci_*", "*allowlist*", "*_wired.py")
_SCAN_TOKEN = re.compile(
    r"rglob\(|walk_packages|iter_modules|os\.walk|--collect-only|ast\.parse\(|read_text\(|read_bytes\(|\.github/workflows"
)
_REPO_IMPORT = re.compile(r"^\s*(from|import)\s+(silly_kicks|scripts|tests|_(?!_)\w+)\b", re.MULTILINE)
_LOADS_BY_PATH = "spec_from_file_location"
# The command in docs/context/ci.md lists the marked files with this pattern.
_LIST_LINE = re.compile(r"^pytestmark = .*\brepo_guard\b", re.MULTILINE)
_DECLARED_IN = frozenset({"tests/scripts/test_script_population_call_graph.py"})  # imports scripts; reads the repo
_DECLARED_OUT: frozenset[str] = frozenset()


@cache
def _sources() -> dict[str, str]:
    """Every test module, by its path from the repository root with ``/``."""
    return {
        p.relative_to(_ROOT).as_posix(): p.read_text(encoding="utf-8")
        for p in sorted((_ROOT / "tests").rglob("test_*.py"))
    }


def _by_name(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return any(fnmatchcase(name, pattern) for pattern in _NAME_PATTERNS)


def _by_text(source: str) -> bool:
    return bool(_SCAN_TOKEN.search(source)) and not _REPO_IMPORT.search(source) and _LOADS_BY_PATH not in source


def _rule_matches(path: str, source: str) -> bool:
    return _by_name(path) or _by_text(source)


def _is_marked(source: str) -> bool:
    """A module-level ``pytestmark`` that is ``pytest.mark.repo_guard``, or a list or tuple that holds it."""
    if "repo_guard" not in source:
        return False
    marked = False
    for stmt in ast.parse(source).body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets):
            value = stmt.value
            items = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
            marked = any(ast.unparse(item) == "pytest.mark.repo_guard" for item in items)
    return marked


def _guards() -> set[str]:
    selected = {path for path, source in _sources().items() if _rule_matches(path, source)}
    return (selected | _DECLARED_IN) - _DECLARED_OUT


def _marked() -> set[str]:
    return {path for path, source in _sources().items() if _is_marked(source)}


def test_every_guard_carries_the_marker() -> None:
    missing = sorted(_guards() - _marked())
    assert not missing, f"{len(missing)} repository guard(s) without `pytestmark = pytest.mark.repo_guard`: {missing}"


def test_only_guards_carry_the_marker() -> None:
    extra = sorted(_marked() - _guards())
    assert not extra, (
        f"{len(extra)} file(s) carry the repo_guard marker outside the rule: {extra}. "
        "Take the marker off, or name the file in _DECLARED_IN."
    )


def test_the_declared_lists_are_live() -> None:
    sources = _sources()
    for path in _DECLARED_IN | _DECLARED_OUT:
        assert path in sources, f"{path} is declared but does not exist"
    assert not _DECLARED_IN & _DECLARED_OUT
    redundant = sorted(p for p in _DECLARED_IN if _rule_matches(p, sources[p]))
    assert not redundant, f"the rule already matches {redundant}; take them out of _DECLARED_IN"
    stale = sorted(p for p in _DECLARED_OUT if not _rule_matches(p, sources[p]))
    assert not stale, f"the rule no longer matches {stale}; take them out of _DECLARED_OUT"


@pytest.mark.parametrize(
    ("source", "marked"),
    [
        ("pytestmark = pytest.mark.repo_guard\n", True),
        ("pytestmark = [pytest.mark.slow, pytest.mark.repo_guard]\n", True),
        ("pytestmark = (pytest.mark.repo_guard,)\n", True),
        ("pytestmark = pytest.mark.slow  # not a repo_guard\n", False),
        ("pytestmark = [pytest.mark.slow]  # not a repo_guard\n", False),
        ("def f():\n    pytestmark = pytest.mark.repo_guard\n", False),
        ("pytestmark = pytest.mark.repo_guard\npytestmark = pytest.mark.slow\n", False),
    ],
    ids=["alone", "in-a-list", "in-a-tuple", "other-marker", "other-marker-list", "not-module-level", "last-wins"],
)
def test_marked_reads_the_module_level_marker(source: str, marked: bool) -> None:
    # Made-up sources: no file in the tree holds a list marker or a mention of repo_guard without the marker.
    assert _is_marked(source) is marked


def test_the_name_rule_is_case_exact() -> None:
    # fnmatch.fnmatch folds case on Windows only; fnmatchcase gives the same answer on every leg.
    assert _by_name("tests/test_ci_x.py")
    assert _by_name("tests/x/test_import_allowlist.py")
    assert _by_name("tests/test_x_wired.py")
    assert not _by_name("tests/TEST_CI_X.py")
    assert not _by_name("tests/x/test_import_Allowlist.py")
    assert not _by_name("tests/test_x_WIRED.py")
    assert not any("\\" in path for path in _sources())


def test_the_list_command_finds_every_marked_file() -> None:
    unlisted = sorted(path for path in _marked() if not _LIST_LINE.search(_sources()[path]))
    assert not unlisted, f"write the marker on one line, `pytestmark = ...repo_guard...`, in {unlisted}"


def test_the_documented_list_command_holds_the_pattern() -> None:
    # `--untracked`: a new guard stays untracked until its commit, and plain `git grep` reads tracked files only.
    command = f'git grep -l --untracked -E "{_LIST_LINE.pattern}" -- ":(glob)tests/**/test_*.py"'
    ci_md = (_ROOT / "docs" / "context" / "ci.md").read_text(encoding="utf-8")
    assert command in ci_md, f"docs/context/ci.md must list the repository guards with: {command}"
