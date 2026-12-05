"""Every live reference to the two retired datasets moved to ``xshot187``.

The retired names stand only in the records (the changelog, the ADRs, specs and plans, a recorded job fixture and
one dated measurement comment) and, while a retired dataset's entry is still declared, in the places that keep it:
the ``dataset`` lines of the artifact manifest, its own entry in the dataset declarations and the lock, the gate tests
on that entry (by test name), and the adoption tests (by file). The entry stays exactly as long as a manifest
``dataset`` field names it (the committed weights' training record), and its gates move with it.

The population is the tracked files (``git ls-files``): a git-ignored file is no part of the tree that CI or a commit
sees. The names are built by concatenation, so this file does not name them itself.
"""

from __future__ import annotations

import ast
import pathlib
import re
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.repo_guard

_ROOT = pathlib.Path(__file__).resolve().parents[3]
RETIRED = ("xshot" + "17", "xshot" + "115")
_NAME = re.compile(r"xshot(?:" + "17|115" + r")(?![0-9])")

#: The records, read never: five classes, the old cycles' locks, one dated comment (its file has no other
#: reference) and the CI-measured test durations (test node ids, not uses).
SKIP = (
    "CHANGELOG.md",
    "docs/superpowers/adrs/",
    "docs/superpowers/specs/",
    "docs/superpowers/plans/",
    "tests/scripts/hf_jobs/fixtures/real_jobinfo.json",
    "tests/fixtures/old_dataset_locks.json",  # the old cycles' locks: the storage plan's delete check reads them
    "scripts/_toy_corpora.py",
    ".test_durations",  # CI-measured test durations (ADR-074): test node ids, their parametrize ids no live use
)

#: The gate tests on a retired entry, by file and test name; they move with the entry when it is deleted.
GATE_TESTS = {
    "tests/scripts/hf_jobs/test_datasets_lock.py": (
        "test_public_dataset_ids_agree_with_the_in_repo_registry",
        "test_expected_identity_uses_the_trainer_function",
    ),
    "tests/scripts/hf_jobs/test_datasets_fields.py": (
        "test_committed_declarations_carry_the_spec_values",
        "test_every_locked_dataset_still_classifies",
    ),
}
#: The adoption tests check the manifest entries on the retired datasets: allowed by file.
GATE_FILES = ("tests/scripts/hf_jobs/test_adopt.py",)


def _git_files(root: pathlib.Path) -> list[str]:
    git = shutil.which("git")
    assert git is not None, "git is required: the population is the tracked files"
    out = subprocess.run([git, "ls-files"], cwd=root, capture_output=True, text=True, check=True)  # noqa: S603
    return out.stdout.splitlines()


def _declared_entries(root: pathlib.Path) -> set[str]:
    p = root / "scripts" / "hf_jobs" / "datasets.toml"
    if not p.is_file():
        return set()
    return {n for n in RETIRED if re.search(rf"^\[datasets\.{n}\]", p.read_text(encoding="utf-8"), re.M)}


def _gate_lines(path: pathlib.Path, names: tuple[str, ...]) -> set[int]:
    """The line numbers inside the named test functions of ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            lines.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    return lines


def _allowed(rel: str, line_no: int, line: str, name: str, root: pathlib.Path, live: set[str]) -> bool:
    if name not in live:
        return False
    if rel == "docs/artifacts/manifest.toml":
        return re.fullmatch(rf'\s*dataset\s*=\s*"{name}"\s*(#.*)?', line) is not None
    if rel in ("scripts/hf_jobs/datasets.toml", "scripts/hf_jobs/datasets.lock.json"):
        return True  # the entry itself (its lines name it)
    if rel in GATE_FILES:
        return True
    if rel in GATE_TESTS:
        return line_no in _gate_lines(root / rel, GATE_TESTS[rel])
    return False


def live_references(root: pathlib.Path) -> list[str]:
    """``path:line: text`` of each retired name outside the records and the allowed places."""
    live = _declared_entries(root)
    bad: list[str] = []
    for rel in _git_files(root):
        if rel.startswith(SKIP):
            continue
        try:
            text = (root / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # a binary file names no dataset
        for i, line in enumerate(text.splitlines(), start=1):
            for m in _NAME.finditer(line):
                if not _allowed(rel, i, line, m.group(0), root, live):
                    bad.append(f"{rel}:{i}: {line.strip()[:100]}")
    return bad


def test_no_live_reference_to_the_retired_datasets():
    assert live_references(_ROOT) == []


def test_the_skip_list_is_the_records_only():
    assert SKIP == (
        "CHANGELOG.md",
        "docs/superpowers/adrs/",
        "docs/superpowers/specs/",
        "docs/superpowers/plans/",
        "tests/scripts/hf_jobs/fixtures/real_jobinfo.json",
        "tests/fixtures/old_dataset_locks.json",
        "scripts/_toy_corpora.py",
        ".test_durations",
    )
    toy = (_ROOT / "scripts" / "_toy_corpora.py").read_text(encoding="utf-8").splitlines()
    hits = [i for i, line in enumerate(toy, start=1) if _NAME.search(line)]
    assert all(toy[i - 1].lstrip().startswith("#") for i in hits)  # its one reference is the dated comment


def _repo(tmp_path: pathlib.Path) -> pathlib.Path:
    git = shutil.which("git")
    assert git is not None
    root = tmp_path / "repo"
    root.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run([git, *args], cwd=root, check=True)  # noqa: S603
    return root


def test_an_ignored_file_does_not_count(tmp_path):
    git = shutil.which("git")
    assert git is not None
    root = _repo(tmp_path)
    (root / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    (root / "ignored.txt").write_text(f"{RETIRED[0]}\n", encoding="utf-8")
    subprocess.run([git, "add", ".gitignore"], cwd=root, check=True)  # noqa: S603
    assert live_references(root) == []
    (root / "tracked.py").write_text(f'DATASET = "{RETIRED[1]}"\n', encoding="utf-8")
    subprocess.run([git, "add", "tracked.py"], cwd=root, check=True)  # noqa: S603
    assert live_references(root) == [f'tracked.py:1: DATASET = "{RETIRED[1]}"']


def _manifest_datasets(root: pathlib.Path) -> set[str]:
    text = (root / "docs" / "artifacts" / "manifest.toml").read_text(encoding="utf-8")
    return set(re.findall(r'^\s*dataset\s*=\s*"([^"]+)"', text, re.M))


@pytest.mark.parametrize("name", RETIRED)
def test_a_retired_dataset_entry_stays_only_while_the_manifest_names_it(name):
    lock = (_ROOT / "scripts" / "hf_jobs" / "datasets.lock.json").read_text(encoding="utf-8")
    declared = name in _declared_entries(_ROOT)
    locked = re.search(rf'^  "{name}": \{{', lock, re.M) is not None
    named = name in _manifest_datasets(_ROOT)
    assert declared == locked == named, (declared, locked, named)
