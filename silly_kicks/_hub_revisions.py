"""The Hub commit of each published model that this release reads.

A Hub read of the library passes the commit id of its repo, so an installed release reads the weights that it was
tested with: a later upload to the repo adds a commit and does not change them. A repo that is not in the map is read
at ``main``. A caller's ``revision`` wins over the map. The upload comes first; then a commit of the library holds the
new ids, and the next release reads them.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

#: Repo id -> the commit id that this release reads. Each live ``hub:`` artifact of ``docs/artifacts/manifest.toml``
#: that a ``from_hub`` of the library loads has one. The retired xShot repos have none (the library refuses their
#: variants), and ``silly-kicks/xsuccess-v1`` has none (no Hub read of the library loads it).
HUB_REVISIONS: Mapping[str, str] = MappingProxyType(
    {
        "silly-kicks/ghost-gk-v1": "91fd9b7a9ab22969cb0c04bce72869719b2778a6",
        "silly-kicks/ghost-gk-sweeper-v1": "be6b723b902268d88ef45c4ec926b2f51a12b061",
        "silly-kicks/ghost-gk-sweeper-position-only-v1": "1f5d9a8726c124b5166f0f195734d37a31fb9799",
        "silly-kicks/ghost-outfield-v1": "63a74d8e796ebf959d88e209fd8cdad7ec4e149e",
        "silly-kicks/ghost-outfield-position-only-v1": "c409a2a7b1642830b36728405ee907f8b1fdd7fe",
        "silly-kicks/xcross-attempt-v1": "f705c16f7a10602cffa5acbf4e76a8b31b7fc4ba",
        "silly-kicks/xcross-attempt-position-only-v1": "1507a05ffd4e6dea7dae1031ff36c7fe6df3dc3c",
    }
)


def revision_for(repo_id: str, revision: str | None = None) -> str | None:
    """The revision to read of ``repo_id``: the caller's ``revision``, else the pinned commit, else None (``main``).

    >>> revision_for("my-org/my-fit") is None
    True
    >>> revision_for("silly-kicks/ghost-gk-v1", "main")
    'main'
    """
    return revision if revision is not None else HUB_REVISIONS.get(repo_id)
