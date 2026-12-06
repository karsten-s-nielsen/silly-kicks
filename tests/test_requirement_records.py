"""The requirement records of the 4.144.0 release refit (spec 2026-11-20-release-refit-4144-design.md, section 4).

Commit 1 carries each approved requirement of the old cycle as a record: one header line that names its source commit
and the spec section, then a body byte-equal to the file at ``d6bb375b``. The ruled amendment of the corpus-widening
spec is carried as the whole file at ``d6bb375b``. The expected sha256 values are a fixture, not read from git at test
time (the CI checkout has no old-branch objects).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

pytestmark = pytest.mark.repo_guard

REPO = Path(__file__).resolve().parents[1]

HEADER = (
    b"> Record of the approved requirement, from d6bb375b; normative for 4.144.0 through "
    b"docs/superpowers/specs/2026-11-20-release-refit-4144-design.md section 4.\n"
)

#: path -> sha256 of the body (the file without its header line), equal to ``git show d6bb375b:<path>``.
RECORD_BODIES = {
    "docs/superpowers/specs/2026-11-18-action-time-repair-design.md": (
        "6a6bd103c1d3edaca8c9fab6f9bf66baf79a87e3edf3d44e3e004a6cf1a9b587"
    ),
    "docs/superpowers/plans/2026-11-18-action-time-repair-plan.md": (
        "1b3ce1edf18a1680690e44b0ff57bfda271356ce8d2e05a253d3bc81bcf0373b"
    ),
    "docs/superpowers/specs/2026-11-17-release-refit-delta-design.md": (
        "b26635ed6c10a912d3f509df59486e0599fca20af5602068e9ea9c42f5ee9155"
    ),
    "docs/superpowers/plans/2026-11-13-xshot187-refit-plan.md": (
        "e40d3197f2a9ad8d5842752c941e4a9976a45b94491890222fce774a20409dc1"
    ),
    "docs/research/action-time-repair/reader-sweep.md": (
        "50d4df17d2f8124104db2a2f7be866926458398bd47e076c53039ebbb51706a9"
    ),
}

#: The ruled amendment (10 insertions, 2 deletions), carried as the whole file at ``d6bb375b``.
AMENDED_WHOLE = {
    "docs/superpowers/specs/2026-11-12-corpus-widening-design.md": (
        "43fddb70e6d75d1be427b8028da65fe0313e3b518082fee6fe8848d074548190"
    ),
}


@pytest.mark.parametrize("rel", sorted(RECORD_BODIES))
def test_requirement_records_are_byte_equal_to_their_source(rel: str) -> None:
    raw = (REPO / rel).read_bytes()
    assert b"\r" not in raw, f"{rel}: CRLF line ends; the record must stay byte-equal (LF)"
    header, _, body = raw.partition(b"\n")
    assert header + b"\n" == HEADER, f"{rel}: the first line is not the record header"
    assert hashlib.sha256(body).hexdigest() == RECORD_BODIES[rel], f"{rel}: the body differs from d6bb375b"


@pytest.mark.parametrize("rel", sorted(AMENDED_WHOLE))
def test_ruled_amendment_equals_its_source(rel: str) -> None:
    raw = (REPO / rel).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == AMENDED_WHOLE[rel], f"{rel}: differs from the ruled amendment at d6bb375b"
