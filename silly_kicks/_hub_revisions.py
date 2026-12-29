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
        "silly-kicks/ghost-gk-v1": "38988c76db0fb9f730a605c63e09fe19866ab0e4",
        "silly-kicks/ghost-gk-sweeper-v1": "e44d0d925f619881799d2edac5b8f9bb16f5dd97",
        "silly-kicks/ghost-gk-sweeper-position-only-v1": "ec6992a9e68977d4699f2d573ec149aca7e0238e",
        "silly-kicks/ghost-outfield-v1": "9f1fe19209545473f3b82d85886993fabd9c9fa5",
        "silly-kicks/ghost-outfield-position-only-v1": "9ce0e717c49251eea005144048bcd32c1a5e730a",
        "silly-kicks/xcross-attempt-v1": "6a6ca98840e446fde0123308c54e943346e816b8",
        "silly-kicks/xcross-attempt-position-only-v1": "99f5a46f50ec84af7b38776432e28385d661605b",
        "silly-kicks/xshot-occurrence-v1": "fe11e3b459dc4b06337e59e14b3eda085c5d681c",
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
