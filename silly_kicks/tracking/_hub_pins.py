"""Hub pins: each release names the Hub revision of every model it loads (refit 4.144.0, spec 5.11).

Each model module with a ``from_hub`` keeps one ``_HUB_PINS`` table, repository -> :class:`HubPin`. A Hub load of a
repository in its table takes the pinned revision and checks the sha256 of the bundle's LF-normalized
``SHA256SUMS`` (so the bundle's own per-file sums are covered too) against the pin; an explicit ``revision`` loads
that revision with no digest check; a repository outside the table loads as before. Publishing writes a release tag,
never ``main`` of a pinned repository, so ``main`` keeps the bundle that older releases load.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HubPin:
    """One repository's pinned revision and the sha256 of its LF-normalized ``SHA256SUMS``.

    Examples
    --------
    >>> pin = HubPin(revision="9" * 40, sums_sha256="0" * 64)
    >>> len(pin.revision), len(pin.sums_sha256)
    (40, 64)
    """

    revision: str
    sums_sha256: str


def sums_digest(path: Path) -> str:
    """The sha256 of a ``SHA256SUMS`` file with CRLF line ends normalized to LF (a platform-free digest).

    Examples
    --------
    >>> import tempfile, pathlib
    >>> d = pathlib.Path(tempfile.mkdtemp())
    >>> _ = (d / "a").write_bytes(b"x  y\\r\\n"); _ = (d / "b").write_bytes(b"x  y\\n")
    >>> sums_digest(d / "a") == sums_digest(d / "b")
    True
    """
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def snapshot_pinned(
    repo_id: str,
    *,
    revision: str | None,
    pins: Mapping[str, HubPin],
    error_cls: type[Exception],
    download: Callable[..., str],
) -> Path:
    """The local snapshot of ``repo_id``: the pinned revision with its digest checked (``error_cls`` on a
    difference), an explicit ``revision`` as asked, or -- outside the table -- the repository as before.

    Examples
    --------
    >>> calls = []
    >>> def fake(**kw):
    ...     calls.append(kw)
    ...     return "/tmp"
    >>> _ = snapshot_pinned("o/x", revision="v1", pins={}, error_cls=ValueError, download=fake)
    >>> calls
    [{'repo_id': 'o/x', 'revision': 'v1'}]
    """
    if revision is not None:
        return Path(download(repo_id=repo_id, revision=revision))
    pin = pins.get(repo_id)
    if pin is None:
        return Path(download(repo_id=repo_id))
    local = Path(download(repo_id=repo_id, revision=pin.revision))
    got = sums_digest(local / "SHA256SUMS")
    if got != pin.sums_sha256:
        raise error_cls(
            f"{repo_id}@{pin.revision}: SHA256SUMS digest {got} differs from the release pin {pin.sums_sha256}; "
            "the pinned bundle changed or the download is corrupt (refit 4.144.0)"
        )
    return local
