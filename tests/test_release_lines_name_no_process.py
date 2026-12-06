"""The lines this release adds name no process record outside the spec, the plans and the ADRs.

A ruling id (``R74``, ``O62``), a bar id (``A31``), a reviewer finding (``R4144-SPEC-01``, ``N11``), an audit finding
(``H6``, ``C1``, ``D5``), a plan decision (``PD-2.3``), a plan workstream or task (``W7``, ``Task 8.9``) or the word
"supervisor" belongs in the spec, the plan and the ADRs, where the decision is recorded. In code, tests and user docs
it is noise that a later reader cannot resolve: the line says what the code does and why, in its own words, and
points at the spec section when it needs one (``refit spec 5.6``).

The check reads the added lines of ``git diff`` against the release base (and every line of a new untracked file).
A shallow clone without the base commit cannot run it; the commit gates run it on a full clone.
"""

from __future__ import annotations

import functools
import re
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.repo_guard

_ROOT = Path(__file__).resolve().parents[1]

#: The ``main`` this release stands on: 4.152.0 (PR-S218), merged into the branch on 2026-12-05. Its own lines are not
#: this release's (owner ruling 92); the branch first stood on 6eee84ce (4.143.0), then on 2ab4d474 (4.145.0), on
#: 57d0bdee (4.148.0), on a65f102f (4.149.0, owner rulings 126 and 128), on eed73ced (4.150.0) and on a2b3c5d5
#: (4.151.0).
RELEASE_BASE = "cd0e2bbe"

#: Where the process records live. CHANGELOG.md is exempt until the release commit removes its process lines.
_EXEMPT = (
    "docs/superpowers/",
    "CHANGELOG.md",
    "tests/test_release_lines_name_no_process.py",  # this file plants them
    # a requirement record kept byte-equal to its source (tests/test_requirement_records.py): never edited here
    "docs/research/action-time-repair/reader-sweep.md",
    # the outputs the mains recorded
    "tests/scripts/goldens/",
    # the CI-measured test durations (ADR-074): test node ids, whose parametrize ids are names, not prose
    ".test_durations",
)

#: The oracle references that copy main's code, each with the main sources it copies, ``(commit, path)``. A line of
#: such a reference that occurs verbatim (indentation aside) in one of its sources is main's released text, not this
#: release's prose; every other line of tests/oracles/_reference/ is checked (owner rulings 93 and 95).
REFERENCE_SOURCES: dict[str, tuple[tuple[str, str], ...]] = {
    "tests/oracles/_reference/coordination_d1_reducers.py": (("6eee84ce", "scripts/derive_coordination_params.py"),),
    # this branch's file after the action-time repair; its other lines are main's (owner ruling 95)
    "tests/oracles/_reference/elastic_sync.py": (("6eee84ce", "silly_kicks/tracking/_elastic_sync.py"),),
    "tests/oracles/_reference/kalman_ca.py": (
        ("6eee84ce", "silly_kicks/tracking/preprocess/_kalman.py"),
        ("6eee84ce", "silly_kicks/tracking/preprocess/_velocity.py"),
        ("6eee84ce", "silly_kicks/tracking/preprocess/_smoothing.py"),
    ),
    "tests/oracles/_reference/player_influence.py": (("6eee84ce", "silly_kicks/tracking/_player_influence.py"),),
    "tests/oracles/_reference/receiver_extract.py": (
        ("6eee84ce", "scripts/_receiver_validation.py"),
        ("6eee84ce", "scripts/train_receiver_model.py"),
    ),
}

#: The TF-58 spec of record, which defines the hypotheses H1-H7 and names the drivers D1-D3.
TF58_SPEC = "docs/superpowers/specs/2026-09-26-tf58-team-coordination-design.md"

#: Labels an ADR or a spec of record defined before this release, each named with its source: ``(source, pattern,
#: where, defines)``. A label is blanked before the check in a path that contains ``where`` ("" = any path); a test
#: reads each source at the release base for the labels it ``defines``. They name a decision of the ADR or the spec,
#: not a process record of this release (owner ruling 92).
DURABLE_LABELS: tuple[tuple[str, re.Pattern[str], str, tuple[str, ...]], ...] = (
    ("docs/superpowers/adrs/ADR-031-kloppy-tracking-y-inversion.md", re.compile(r"\bADR-031 T3\b"), "", ("T3",)),
    ("docs/superpowers/adrs/ADR-051-adr028-orientation-defect-class.md", re.compile(r"\bADR-051 D3\b"), "", ("D3",)),
    (
        "docs/superpowers/adrs/ADR-052-corpus-driver-resilience.md",
        re.compile(r"\bADR-052 D(?:7|14)\b"),
        "",
        ("D7", "D14"),
    ),
    (
        "docs/superpowers/adrs/ADR-106-f1b-float32-frames-and-id-category.md",
        re.compile(r"\bADR-106 T10\b"),
        "",
        ("T10",),
    ),
    (
        "docs/superpowers/specs/2026-11-10-hfu-fit-units-carrier-index-hygiene-design.md",
        re.compile(r"\bfit-units spec C3\b"),
        "",
        ("C3",),
    ),
    (
        TF58_SPEC,
        re.compile(r"\bH[1-7]\b|\bD[1-3]\b"),
        "coordination",
        (*(f"H{i}" for i in range(1, 8)), "D1", "D2", "D3"),
    ),
)

#: A ruling (R1-R999, O1-O99), a bar or a reviewer's finding id (A1-B99, N1-N99), a reviewer finding of this release,
#: an audit finding (C1-C99, D, H, L, M), a plan decision (PD-2.3), a plan workstream or task (W7, Task 8.9), the word.
PROCESS_ID = re.compile(
    r"\bR\d{1,3}\b|\bO\d{1,2}\b|\b[AB]\d{1,2}\b|\bR4144-(?:SPEC|PLAN)-\d+\b|\b[Ss]upervisor\b"
    r"|\b[CDHLMN]\d{1,2}\b|\bPD-\d+\.\d+\b|\bW\d\b|\bTask \d+\.\d+\b"
    # a reviewer's finding id of any round (RF4-SPEC-27, SPEC-A-28, GEP-IMPL-58, R11r3-B-01)
    r"|\b(?:[A-Z][A-Z0-9]*-)?(?:SPEC|PLAN|IMPL)-(?:[ABC]-)?\d+\b|\bR\d+r\d+-[ABC]-\d+\b"
    # the dash forms of a reviewer's or a ruling's id (review A-13, owner ruling M-5, B-1, MERGE-A-01, ruling C(a)),
    # a spec invariant (INV-1) and this release's finding labels (Finding G)
    r"|(?<![\w.-])[A-Z]-\d{1,2}(?![\w-])|\b[A-Z]{2,}-[ABC]-\d+\b|\b[Rr]uling [A-Z]\([a-z]\)|\bINV-\d+\b"
    r"|\bFinding [A-Z]\b"
    # a spec label that DURABLE_LABELS does not name with its source (spec S4.1)
    r"|\bspec [A-Z]\d{1,2}(?:\.\d+)?\b"
)

#: The parent spec of record: its section 14 lists every owner ruling of this release by number (owner ruling 94).
PARENT_SPEC = "docs/superpowers/specs/2026-11-20-release-refit-4144-design.md"

#: An owner-ruling reference ("owner ruling 55", "rulings 84-88", "rulings 33 and 38"); a date never matches.
RULING_REF = re.compile(
    r"\b[Rr]ulings? (\d{1,3}(?:(?:\s*-\s*|\s*,\s*(?:and\s+)?|\s+and\s+|\s+to\s+)\d{1,3})*)\b(?![-.]\d)"
)


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _added_lines() -> list[tuple[str, str]]:
    """``(path, line)`` for each line added since the release base, plus each line of a new untracked file."""
    out: list[tuple[str, str]] = []
    path = None
    for line in _git("diff", "-U0", "--no-color", "--no-ext-diff", RELEASE_BASE, "--", ".").stdout.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
        elif path is not None and line.startswith("+"):
            out.append((path, line[1:]))
    for rel in _git("ls-files", "--others", "--exclude-standard").stdout.splitlines():
        try:
            text = (_ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # a binary file holds no prose
        out.extend((rel, line) for line in text.splitlines())
    return out


#: The commits the whole-tree checks read (the release base and the main sources) that this clone lacks.
_MISSING_COMMITS = sorted(
    c
    for c in {RELEASE_BASE} | {commit for sources in REFERENCE_SOURCES.values() for commit, _ in sources}
    if _git("cat-file", "-e", f"{c}^{{commit}}").returncode != 0
)


@functools.cache
def _source_lines(reference: str) -> frozenset[str]:
    """Every stripped, non-empty line of the main sources a reference copies (``REFERENCE_SOURCES``)."""
    lines: set[str] = set()
    for commit, path in REFERENCE_SOURCES[reference]:
        shown = _git("show", f"{commit}:{path}")
        if shown.returncode != 0:
            raise RuntimeError(
                f"{commit}:{path} is not readable in this clone ({shown.stderr.strip()}): the gate reads the main "
                f"sources of {reference} (REFERENCE_SOURCES)"
            )
        lines |= {s for s in (line.strip() for line in shown.stdout.splitlines()) if s}
    return frozenset(lines)


def _checked(lines: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The lines the gate checks: not exempt, and not a main copy's line that occurs in its sources."""
    return [
        (path, line)
        for path, line in lines
        if not path.startswith(_EXEMPT)
        and not (path in REFERENCE_SOURCES and line.strip() and line.strip() in _source_lines(path))
    ]


def process_ids(lines: list[tuple[str, str]]) -> dict[str, list[str]]:
    """``{path: [the ids]}`` over the checked lines."""
    hits: dict[str, list[str]] = {}
    for path, line in _checked(lines):
        for _source, label, where, _defines in DURABLE_LABELS:
            if where in path:
                line = label.sub(" ", line)
        found = PROCESS_ID.findall(line)
        if found:
            hits.setdefault(path, []).extend(found)
    return hits


def cited_rulings(lines: list[tuple[str, str]]) -> set[int]:
    """The owner-ruling numbers the checked lines cite, ranges expanded."""
    numbers: set[int] = set()
    for _path, line in _checked(lines):
        for match in RULING_REF.finditer(line):
            for part in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", match.group(1)):
                a, _, b = re.sub(r"\s+to\s+", "-", part).partition("-")
                numbers |= set(range(int(a), int(b or a) + 1))
    return numbers


def _ruling_entries() -> list[int]:
    """The ruling number of each entry of section 14 of the parent spec (``- **N** (date). Answer: ...``), in order."""
    text = (_ROOT / PARENT_SPEC).read_text(encoding="utf-8")
    section = text.split("## 14. Owner rulings of the execution", 1)[1]
    return [int(n) for n in re.findall(r"(?m)^- \*\*(\d+)\*\*", section)]


def listed_rulings() -> set[int]:
    """The ruling numbers section 14 of the parent spec lists."""
    return set(_ruling_entries())


@pytest.mark.skipif(
    bool(_MISSING_COMMITS),
    reason=f"{_MISSING_COMMITS} not in this clone (shallow); the commit gates run this check",
)
def test_the_lines_this_release_adds_name_no_process_record():
    hits = process_ids(_added_lines())
    assert hits == {}, f"process ids in lines this release adds (say it in words, or move it to the spec): {hits}"


def test_the_detector_fires_on_each_form_and_not_on_release_keys():
    planted = [
        ("silly_kicks/x.py", "# R74: the guard"),
        ("tests/test_x.py", "assert x  # O62"),
        ("scripts/y.py", '"""Bar A31 holds."""'),
        ("README.md", "as R4144-SPEC-01 asked"),
        ("tests/test_z.py", "# the supervisor's check"),
        ("scripts/a.py", "# H8: one extract"),
        ("scripts/b.py", "(C2, D4; refit spec 5.4)"),
        ("tests/test_c.py", "# no stale reuse (N11)"),
        ("scripts/d.py", "plan decision PD-2.3"),
        ("scripts/e.toml", "# the measurement run (W7)"),
        ("tests/test_f.py", "# they move with the entry (Task 8.9)"),
        ("scripts/g.py", "# the bundle the commit pins (B RF4-SPEC-27)"),
        ("scripts/h.py", '"""The storage plan (A SPEC-A-28)."""'),
        ("tests/test_i.py", "# the data tests only (GEP-IMPL-58)"),
        ("tests/test_j.py", "# resolved (R11r3-B-01)"),
    ]
    assert set(process_ids(planted)) == {p for p, _ in planted}
    allowed = [
        ("silly_kicks/x.py", "# PR-S209, ADR-135, TF-46, 4.144.0, numpy>=2, sha256 a31f, xR12y"),
        ("tests/test_y.py", "# W1N1-vs-W2N2 parity; test_d3_direction_invariance; event ids P0, P1; decision P9"),
        ("docs/superpowers/specs/s.md", "R74 bar A31 supervisor"),
        ("CHANGELOG.md", "R74"),
    ]
    assert process_ids(allowed) == {}


def test_durable_labels_stay_where_their_source_defines_them():
    """Owner ruling 92: a label an ADR or a spec of record defined before this release is no process id, and the
    recorded outputs of the mains are not this release's prose; a refit id beside them still fires."""
    allowed = [
        ("scripts/_coordination_projection.py", "# the hypotheses H1-H7 read per table (D3, and D2's confirm)"),
        ("tests/scripts/test_derive_coordination_params.py", "# the D1 occlusion reducers"),
        ("scripts/build_sb360_coverage.py", '"""Resume-before-download (ADR-052 D14)."""'),
        ("scripts/hf_jobs/campaigns/tf46_attribution.toml", "# Preflight check 7 (HFU fit-units spec C3)"),
        ("tests/scripts/goldens/validate_team_coordination/metrics.json", '  "H3": true,'),
    ]
    assert process_ids(allowed) == {}
    still = [
        ("scripts/_coordination_projection.py", "# H8 and O38 decide it"),  # H8 is no TF-58 hypothesis; O38 a ruling
        ("tests/scripts/test_trainer_cache_and_providers.py", "# as on main (H7)"),  # TF-58 labels: its files only
        ("scripts/x.py", "# the D2 golden"),
        ("scripts/y.py", "# ADR-052 D14 and W6"),
    ]
    assert set(process_ids(still)) == {p for p, _ in still}


def test_a_label_its_source_does_not_define_still_fires():
    """Owner ruling 92: the allowlist is named labels, each with its source; a label-shaped id outside it fires."""
    still = [
        ("silly_kicks/providers/sportec/parse.py", "#: ADR-135 R63: a Penalty's outcome"),  # no ADR-135 at the base
        ("scripts/x.py", "# spec R74 applies"),
        ("scripts/y.py", "# ADR-052 W6"),
        ("scripts/validate_shot_goalmouth_sb.py", "# spec H5 strict abort"),  # its spec names H5 as a review id only
        ("scripts/build_gkdv_arm_values.py", "# spec S4.1 pins the carrier"),
    ]
    assert set(process_ids(still)) == {p for p, _ in still}


def test_each_named_label_is_defined_by_its_source_at_the_base():
    for source, _pattern, _where, defines in DURABLE_LABELS:
        shown = _git("show", f"{RELEASE_BASE}:{source}")
        if shown.returncode != 0:
            pytest.skip(f"the release base {RELEASE_BASE} is not in this clone (shallow)")
        for label in defines:
            assert re.search(rf"\b{re.escape(label)}\b", shown.stdout), (source, label)


def test_the_dash_forms_and_this_releases_labels_fire():
    planted = [
        ("scripts/a.py", "# fixed (review A-13)"),
        ("scripts/b.py", "# the params resolution (owner ruling M-5)"),
        ("scripts/c.py", '"""The artifact handoff (M-5)."""'),
        ("scripts/d.py", "# the unit seconds (ruling C(a))"),
        ("scripts/e.py", "# resolved (MERGE-A-01)"),
        ("scripts/f.py", "# a fresh store for the replica gate (INV-1)"),
        ("scripts/g.toml", "# Finding G on the new stage"),
        ("tests/test_h.py", '"""B-1: the cutoff is corpus-wide."""'),
        ("tests/test_i.py", "# backstopped by D-5"),
    ]
    assert set(process_ids(planted)) == {p for p, _ in planted}
    allowed = [
        ("scripts/x.py", "# float64, e-5, 1e-9, x86-64, utf-8, pd.read_csv, ID-2, A-to-B"),
        ("tests/test_y.py", '"original_event_id": "P1"'),
    ]
    assert process_ids(allowed) == {}


def test_a_main_copy_passes_only_the_lines_of_its_sources():
    """Owner ruling 93: a line of an oracle reference that occurs verbatim in its declared main source is main's
    released text; the reference's own lines (its header, this release's edits) are checked."""
    for ref, sources in REFERENCE_SOURCES.items():
        text = (_ROOT / ref).read_text(encoding="utf-8")
        head = "\n".join(text.splitlines()[:8])
        for commit, path in sources:
            assert commit in head and path.rsplit("/", 1)[1] in head, (ref, commit, path)  # the header names each
            if _git("cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
                pytest.skip(f"{commit} is not in this clone (shallow)")
        source_lines = _source_lines(ref)
        copied = [line for line in text.splitlines() if line.strip() and line.strip() in source_lines]
        assert len(copied) >= 10, ref  # non-vacuity: the reference copies its sources
        assert set(process_ids([(ref, "# H10 holds (O54)")])) == {ref}  # its own line still fires


def test_the_reference_folder_is_checked():
    assert not any(e.startswith("tests/oracles/_reference") for e in _EXEMPT)
    assert set(process_ids([("tests/oracles/_reference/ball_contact.py", '"""Oracle reference (H14)."""')]))


def test_ruling_references_expand_to_the_numbers_they_cite():
    lines = [
        ("scripts/a.py", "# owner ruling 55"),
        ("scripts/b.py", "(owner rulings 84-88)"),
        ("scripts/c.py", "owner rulings 33 and 38; rulings 72, 79"),
        ("scripts/d.py", "owner ruling 2026-11-22 (a date, not a number)"),
    ]
    assert cited_rulings(lines) == {55, 84, 85, 86, 87, 88, 33, 38, 72, 79}
    assert cited_rulings([("scripts/e.py", "owner ruling 999")]) - listed_rulings() == {999}


def test_the_parent_spec_lists_every_owner_ruling_once():
    entries = _ruling_entries()
    assert len(entries) == len(set(entries)), sorted({n for n in entries if entries.count(n) > 1})  # no duplicate
    numbers = set(entries)
    assert numbers == set(range(1, max(numbers) + 1)), sorted(set(range(1, max(numbers) + 1)) - numbers)


def test_a_source_commit_missing_from_the_clone_is_named(monkeypatch):
    """A main source the clone cannot read raises with its commit named, never a misleading list of process ids."""
    monkeypatch.setitem(REFERENCE_SOURCES, "tests/oracles/_reference/x.py", (("0000000a", "scripts/x.py"),))
    _source_lines.cache_clear()
    with pytest.raises(RuntimeError, match="0000000a"):
        _source_lines("tests/oracles/_reference/x.py")


@pytest.mark.skipif(
    bool(_MISSING_COMMITS),
    reason=f"{_MISSING_COMMITS} not in this clone (shallow); the commit gates run this check",
)
def test_each_owner_ruling_a_line_cites_is_listed_in_the_parent_spec():
    """Owner ruling 94: "owner ruling N" is a durable reference when the parent spec lists N."""
    missing = cited_rulings(_added_lines()) - listed_rulings()
    assert not missing, f"owner rulings cited but not listed in {PARENT_SPEC} section 14: {sorted(missing)}"


def test_the_tf58_labels_are_defined_by_its_spec():
    spec = (_ROOT / TF58_SPEC).read_text(encoding="utf-8")
    assert all(re.search(rf"\bH{i}\b", spec) for i in range(1, 8)), "the TF-58 spec defines the hypotheses H1-H7"
    assert all(re.search(rf"\bD{i}\b", spec) for i in range(1, 4)), "the TF-58 spec names the drivers D1-D3"
