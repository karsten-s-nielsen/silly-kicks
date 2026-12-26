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

The function rule (data-repairs L1a, spec section 4, form c2): in a file without the module marker, a test function or
test method that reads source text carries ``@pytest.mark.repo_guard`` at the function. It reads source text when its
body, or the body of a helper that it calls (a module-level function of the same file, or a method of its own class;
one level), has ``inspect.getsource(``, a ``*.py`` glob or ``_driver_sources``; or a ``read_text``, ``read_bytes`` or
``open(`` call together with source-path evidence in the same function: a string literal that ends in ``.py`` or names
the roots ``scripts`` or ``silly_kicks``, a module's ``__file__``, or ``inspect.getsourcefile`` / ``getfile``.
``_DECLARED_FN_IN`` names a reader that the rule misses, and ``_DECLARED_FN_OUT`` removes a false match. The limit: the
rule is a heuristic. A text read with no listed evidence is missed until ``_DECLARED_FN_IN`` names it.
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
# The command in docs/context/ci.md lists the module- and function-marked files with this pattern.
_LIST_LINE = re.compile(r"^(pytestmark = .*\b| *@pytest\.mark\.)repo_guard\b", re.MULTILINE)
# Each one imports repository code and reads the call graph of the repository.
_DECLARED_IN = frozenset({"tests/scripts/test_script_population_call_graph.py", "tests/test_link_population.py"})
_DECLARED_OUT: frozenset[str] = frozenset()
_STRONG = re.compile(r"inspect\.getsource\(|\.r?glob\(\s*[\"'][^\"']*\*\.py[\"']|_driver_sources")
_READ = re.compile(r"\.read_text\(|\.read_bytes\(|\bopen\(")
_PATH_LITERAL = re.compile(r"\.py$|^(scripts|silly_kicks)$|(^|/)(scripts|silly_kicks)/")
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DECLARED_FN_IN: frozenset[str] = frozenset()
_DECLARED_FN_OUT: frozenset[str] = frozenset()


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


def _path_evidence(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and _PATH_LITERAL.search(n.value):
            return True
        if (isinstance(n, ast.Attribute) and n.attr == "__file__") or (
            isinstance(n, ast.Call) and getattr(n.func, "attr", "") in ("getsourcefile", "getfile")
        ):
            return True
    return False


def _reads(lines: list[str], node: ast.AST) -> bool:
    code = "\n".join(line.split("#", 1)[0] for line in lines[node.lineno - 1 : node.end_lineno])  # type: ignore[attr-defined]
    return bool(_STRONG.search(code)) or (bool(_READ.search(code)) and _path_evidence(node))


def _scan(path: str, source: str) -> dict[str, tuple[bool, bool]]:
    """Each test function and test method of one file: ``path::[Class::]name`` -> (matched by the rule, marked)."""
    tree, lines, out = ast.parse(source), source.splitlines(), {}

    def readers(body: list[ast.stmt]) -> set[str]:
        return {n.name for n in body if isinstance(n, _FUNCS) and not n.name.startswith("test_") and _reads(lines, n)}

    module_readers = readers(tree.body)
    for cls, body in [("", tree.body)] + [(c.name, c.body) for c in tree.body if isinstance(c, ast.ClassDef)]:
        class_readers = readers(body) if cls else set()
        for n in (n for n in body if isinstance(n, _FUNCS) and n.name.startswith("test_")):
            calls = [c.func for c in ast.walk(n) if isinstance(c, ast.Call)]
            called = {f.id for f in calls if isinstance(f, ast.Name)} & module_readers
            called |= {
                f.attr for f in calls if isinstance(f, ast.Attribute) and ast.unparse(f.value) == "self"
            } & class_readers
            marked = any(ast.unparse(d) == "pytest.mark.repo_guard" for d in n.decorator_list)
            out["::".join(p for p in (path, cls, n.name) if p)] = (_reads(lines, n) or bool(called), marked)
    return out


@cache
def _functions() -> dict[str, tuple[bool, bool]]:
    """``_scan`` of every test module without the module marker."""
    return {
        k: v for path, source in _sources().items() if not _is_marked(source) for k, v in _scan(path, source).items()
    }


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
    # `-m "repo_guard and not e2e"`: a function-marked file runs its marked tests only.
    command = f'git grep -l --untracked -E "{_LIST_LINE.pattern}" -- ":(glob)tests/**/test_*.py"'
    ci_md = (_ROOT / "docs" / "context" / "ci.md").read_text(encoding="utf-8")
    assert command in ci_md, f"docs/context/ci.md must list the repository guards with: {command}"
    assert '-m "repo_guard and not e2e"' in ci_md, "docs/context/ci.md must run the guards with the repo_guard marker"


def test_every_source_reading_function_carries_the_marker() -> None:
    missing = sorted(k for k, (hit, marked) in _functions().items() if hit and not marked and k not in _DECLARED_FN_OUT)
    assert not missing, f"{len(missing)} source-reading test(s) without `@pytest.mark.repo_guard`: {missing}"


def test_only_source_reading_functions_carry_the_marker() -> None:
    extra = sorted(
        k
        for k, (hit, marked) in _functions().items()
        if marked and not (hit and k not in _DECLARED_FN_OUT) and k not in _DECLARED_FN_IN
    )
    assert not extra, (
        f"{len(extra)} test(s) carry the function marker outside the rule: {extra}; or name them in _DECLARED_FN_IN"
    )


def test_a_module_marked_file_carries_no_function_marker() -> None:
    both = sorted(p for p in _marked() if any(marked for _hit, marked in _scan(p, _sources()[p]).values()))
    assert not both, f"the module marker already marks every test of {both}; take the function markers off"


def test_the_declared_function_lists_are_live() -> None:
    fns = _functions()
    assert all(k in fns for k in _DECLARED_FN_IN | _DECLARED_FN_OUT) and not _DECLARED_FN_IN & _DECLARED_FN_OUT
    assert not [k for k in _DECLARED_FN_IN if fns[k][0]], "the rule already matches a name of _DECLARED_FN_IN"
    assert not [k for k in _DECLARED_FN_OUT if not fns[k][0]], "the rule no longer matches a name of _DECLARED_FN_OUT"


_DETECTOR_CASES = [  # made-up sources: (source, the matched tests); each evidence kind, then the near misses
    ("def test_a(m):\n    inspect.getsource(m)\n", {"test_a"}),
    ("def test_a(p):\n    p.rglob('*.py')\n", {"test_a"}),
    ("def test_a():\n    _driver_sources.read_dataset_parquet('x')\n", {"test_a"}),
    ("def test_a(p):\n    (p / 'x.py').read_text()\n", {"test_a"}),
    ("def test_a(r):\n    (r / 'silly_kicks').read_bytes()\n", {"test_a"}),
    ("def test_a(m):\n    open(m.__file__)\n", {"test_a"}),
    ("def test_a(m):\n    open(inspect.getsourcefile(m))\n", {"test_a"}),
    ("def _h(p):\n    return (p / 'scripts/x').read_text()\ndef test_a(p):\n    _h(p)\n", {"test_a"}),
    (
        "class T:\n    def _h(self, p):\n        return (p / 'a.py').read_text()\n"
        "    def test_a(self, p):\n        self._h(p)\n",
        {"T::test_a"},
    ),
    ("def other():\n    return 'a.py'\ndef test_a(p):\n    p.read_text()\n", set()),  # a .py literal elsewhere
    ("def test_a(p):\n    p.read_text()\n", set()),  # a read with no path evidence
    (
        "def _h2(p):\n    return (p / 'a.py').read_text()\n"
        "def _h1(p):\n    return _h2(p)\ndef test_a(p):\n    _h1(p)\n",
        set(),
    ),  # a helper two levels down
]


@pytest.mark.parametrize(("source", "matched"), _DETECTOR_CASES)
def test_the_function_rule_on_made_up_sources(source: str, matched: set[str]) -> None:
    assert {k.split("::", 1)[1] for k, (hit, _m) in _scan("t.py", source).items() if hit} == matched
