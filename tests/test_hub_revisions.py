"""Each Hub read of the library passes the commit id of its repo, so a release reads the weights it was tested with."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from silly_kicks._hub_revisions import HUB_REVISIONS, revision_for
from silly_kicks.tracking._ghost_gk import GhostGkModel
from silly_kicks.tracking._ghost_outfield import GhostOutfieldModel
from silly_kicks.tracking._xcross_attempt import XCrossAttemptModel
from silly_kicks.tracking._xshot_occurrence import XShotOccurrenceModel

_MANIFEST = Path(__file__).parents[1] / "docs" / "artifacts" / "manifest.toml"
#: The live Hub repos that no ``from_hub`` of the library loads, each with its reason.
_NOT_READ = {
    "silly-kicks/xsuccess-v1": "the xSuccess model has no Hub read in the library",
}


class _ReadError(Exception):
    """The stand-in download stops here: the test reads only the arguments."""


def _hub_repos() -> set[str]:
    # A line read, not `tomllib`: `tomllib` is 3.11+ and the package supports 3.10 (`test_version_single_source.py`).
    text = _MANIFEST.read_text(encoding="utf-8")
    return set(re.findall(r'^destination = "hub:([^"]+)"$', text, flags=re.MULTILINE))


@pytest.fixture
def seen(monkeypatch) -> dict:
    import huggingface_hub

    arguments: dict = {}

    def download(**kwargs):
        arguments.update(kwargs)
        raise _ReadError

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    return arguments


def test_each_hub_repo_that_the_library_loads_has_a_pinned_commit():
    assert set(_NOT_READ) <= _hub_repos()
    assert set(HUB_REVISIONS) == _hub_repos() - set(_NOT_READ)
    assert all(re.fullmatch(r"[0-9a-f]{40}", v) for v in HUB_REVISIONS.values())


@pytest.mark.parametrize(
    ("load", "repo"),
    [
        (lambda: GhostGkModel.from_variant("full"), "silly-kicks/ghost-gk-v1"),
        (lambda: XCrossAttemptModel.from_variant("sc_extended"), "silly-kicks/xcross-attempt-v1"),
        (
            lambda: XCrossAttemptModel.from_variant("sc_extended_position_only"),
            "silly-kicks/xcross-attempt-position-only-v1",
        ),
        (lambda: XShotOccurrenceModel.from_variant("sc_extended"), "silly-kicks/xshot-occurrence-v1"),
        (
            lambda: XShotOccurrenceModel.from_variant("sc_extended_position_only"),
            "silly-kicks/xshot-occurrence-position-only-v1",
        ),
        (lambda: GhostOutfieldModel.from_hub(), "silly-kicks/ghost-outfield-v1"),
        (lambda: GhostGkModel.from_hub("silly-kicks/ghost-gk-sweeper-v1"), "silly-kicks/ghost-gk-sweeper-v1"),
        (lambda: XShotOccurrenceModel.from_hub("my-org/my-fit"), "my-org/my-fit"),  # not in the map: main
    ],
)
def test_each_hub_read_passes_the_pinned_commit(load, repo, seen):
    with pytest.raises(_ReadError):
        load()
    assert seen == {"repo_id": repo, "revision": HUB_REVISIONS.get(repo)}


@pytest.mark.parametrize(
    "from_hub",
    [GhostGkModel.from_hub, XCrossAttemptModel.from_hub, GhostOutfieldModel.from_hub],
)
def test_a_revision_of_the_caller_wins_over_the_pin(from_hub, seen):
    with pytest.raises(_ReadError):
        from_hub(revision="main")
    assert seen["revision"] == "main"
    assert revision_for(seen["repo_id"]) is not None  # the other side: the repo has a pin


def test_a_revision_of_the_caller_reaches_an_unpinned_repo(seen):
    with pytest.raises(_ReadError):
        XShotOccurrenceModel.from_hub("my-org/my-fit", revision="v2")
    assert seen == {"repo_id": "my-org/my-fit", "revision": "v2"}
