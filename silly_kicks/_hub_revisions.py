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
#: that a ``from_hub`` of the library loads has one. ``silly-kicks/xsuccess-v1`` has none (no Hub read of the library
#: loads it).
HUB_REVISIONS: Mapping[str, str] = MappingProxyType(
    {
        "silly-kicks/ghost-gk-v1": "440b0c024a7af9261cb539ce58258155b17f13da",
        "silly-kicks/ghost-gk-sweeper-v1": "5cd65f4a29b5469beb52f02d53b9b689949c5e41",
        "silly-kicks/ghost-gk-sweeper-position-only-v1": "d572d1b34164efb910d0a813660d0bf0d7b8ec3c",
        "silly-kicks/ghost-outfield-v1": "0d8ec2fcd4ac6b7494e63a99dd9544aa121b0734",
        "silly-kicks/ghost-outfield-position-only-v1": "898279d851540b28a1ff403c88c5d43fb4f12ed0",
        "silly-kicks/xcross-attempt-v1": "54275ca4fc5e63005ec65d5f83ea22bcd6b48cdc",
        "silly-kicks/xcross-attempt-position-only-v1": "99f5a46f50ec84af7b38776432e28385d661605b",
        "silly-kicks/xshot-occurrence-v1": "2daa7f8eb401ae841257c56bd5893164815b43dd",
        "silly-kicks/xshot-occurrence-position-only-v1": "da81a2b0673604c9883b74a81d8c99cf34584d5f",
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
