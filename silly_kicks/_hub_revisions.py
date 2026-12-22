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
        "silly-kicks/ghost-gk-v1": "9ceb2e71ad255627a27553f52fb4b4e6c6aff6b5",
        "silly-kicks/ghost-gk-sweeper-v1": "23879670ab1013ac1e88e2c8fa406db0031a796e",
        "silly-kicks/ghost-gk-sweeper-position-only-v1": "9deb27de9fed8d8a4ab96a60288cc3a2de9d6acf",
        "silly-kicks/ghost-outfield-v1": "79eaa3878a61c5f73fb9ae251f48cb73f45ade87",
        "silly-kicks/ghost-outfield-position-only-v1": "0090441a7dfb497a8615518eeff027cd73e8d194",
        "silly-kicks/xcross-attempt-v1": "7023b71182f82c3618259693ae5aae496a8c1339",
        "silly-kicks/xcross-attempt-position-only-v1": "e904009c325694ba776aebe7860f9739e771e995",
        "silly-kicks/xshot-occurrence-v1": "d8d4c0aaf11874e8adcd356d2334a40839987c2b",
        "silly-kicks/xshot-occurrence-position-only-v1": "660e4435c2de18d4e94f498cfb939fe27599d98f",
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
