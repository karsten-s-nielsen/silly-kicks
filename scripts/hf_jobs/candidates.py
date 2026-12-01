"""The candidate store (refit spec 8 h): the records commit 2 will hold, read by the launches before it.

Before commit 2, a step-3 launch needs the stage record (the ``datasets.toml`` entries and the lock,
``stage_provenance.json``), the cost record and the image verdict. It cannot read them from the tree: preflight check 1
refuses tracked changes, and a job clones the pushed commit. They live in the cycle's bucket under
``candidates/<commit 1>/``:

- `put` writes the record at ``candidates/<commit>/records/<sha256>`` (content-addressed, owner ruling 116: every
  manifest version stays readable) and a new immutable manifest version
  ``candidates/<commit>/manifest-<n>.json`` (each record's name and sha256, and the sha256 of the manifest before it),
  and returns the new manifest's sha256;
- `get` reads a record through the manifest whose sha256 a launch names: the manifest is checked against that sha256,
  and the record against the manifest; a difference is a `CandidateError`;
- `verify` compares each tracked record file with the manifest's record (commit 2 writes the same bytes into the tree).

The launcher checks every record before the first job (`check_all`), and each job checks them again (`job_check`)
before it reads them. While a launch's manifest is active (`activate`), the dataset record and lock, the image verdict
and the cost record are read from the store (`active_record`), never from the tree. So no campaign file holds a hash.

CLI: ``python -m scripts.hf_jobs.candidates put <commit> <name> <file> --bucket B``, ``get <commit> <name> --manifest
SHA --bucket B [--out F]``, ``verify <commit> --manifest SHA --bucket B``.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

#: The records of commit 2 the store holds, by name, and their tree paths.
TRACKED: dict[str, str] = {
    "datasets.toml": "scripts/hf_jobs/datasets.toml",
    "datasets.lock.json": "scripts/hf_jobs/datasets.lock.json",
    "stage_provenance.json": "scripts/hf_jobs/stage_provenance.json",
    "costs.toml": "scripts/hf_jobs/costs.toml",
    "image_verdict.json": "scripts/hf_jobs/image_verdict.json",
}
_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_MANIFEST = re.compile(r"^manifest-(\d+)\.json$")

#: The reader of the launch's manifest (`activate`); None: the records come from the tree.
_ACTIVE: Callable[[str], bytes] | None = None


class CandidateError(RuntimeError):
    """A manifest that does not match the launch's sha256, or a record that does not match its manifest."""


class CandidateStore(Protocol):
    def read_bytes(self, rel: str) -> bytes | None: ...

    def upload_bytes(self, rel: str, data: bytes) -> None: ...

    def names(self, rel_dir: str) -> set[str]: ...


class LocalStore:
    """A local directory with the bucket store's interface (the tests; a mounted bucket in a job)."""

    def __init__(self, root: pathlib.Path | str) -> None:
        self.root = pathlib.Path(root)

    def read_bytes(self, rel: str) -> bytes | None:
        p = self.root / rel
        return p.read_bytes() if p.is_file() else None

    def upload_bytes(self, rel: str, data: bytes) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def names(self, rel_dir: str) -> set[str]:
        d = self.root / rel_dir
        return {p.name for p in d.iterdir()} if d.is_dir() else set()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dir(commit: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        raise ValueError(f"{commit!r} is not a commit")
    return f"candidates/{commit}"


def _record_rel(commit: str, digest: str) -> str:
    """A record's path: its bytes' sha256 (owner ruling 116), so a new version never overwrites one a manifest lists."""
    return f"{_dir(commit)}/records/{digest}"


def _versions(store: CandidateStore, commit: str) -> list[int]:
    return sorted(int(m.group(1)) for n in store.names(_dir(commit)) if (m := _MANIFEST.match(n)))


def _manifest_raw(store: CandidateStore, commit: str, n: int) -> bytes:
    raw = store.read_bytes(f"{_dir(commit)}/manifest-{n}.json")
    if raw is None:
        raise CandidateError(f"{_dir(commit)}/manifest-{n}.json is missing")
    return raw


def latest_sha256(store: CandidateStore, commit: str) -> str | None:
    """The sha256 of the newest manifest version, or None when the store holds none."""
    versions = _versions(store, commit)
    return _sha(_manifest_raw(store, commit, versions[-1])) if versions else None


def put(store: CandidateStore, commit: str, name: str, data: bytes) -> str:
    """Write the record ``name`` and a new manifest version that lists it; returns that manifest's sha256."""
    if not _NAME.match(name):
        raise ValueError(f"{name!r} is no record name (one file name, no path)")
    versions = _versions(store, commit)
    prev_raw = _manifest_raw(store, commit, versions[-1]) if versions else None
    records = dict(json.loads(prev_raw)["records"]) if prev_raw is not None else {}
    records[name] = _sha(data)
    n = (versions[-1] if versions else 0) + 1
    store.upload_bytes(_record_rel(commit, records[name]), data)
    manifest = {
        "commit": commit,
        "version": n,
        "previous": None if prev_raw is None else _sha(prev_raw),
        "records": dict(sorted(records.items())),
    }
    raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    store.upload_bytes(f"{_dir(commit)}/manifest-{n}.json", raw)
    return _sha(raw)


def manifest(store: CandidateStore, commit: str, *, manifest_sha256: str) -> dict:
    """The manifest version whose bytes have ``manifest_sha256``; a `CandidateError` when none has."""
    for n in reversed(_versions(store, commit)):
        raw = _manifest_raw(store, commit, n)
        if _sha(raw) == manifest_sha256:
            return json.loads(raw)
    raise CandidateError(f"no manifest of {_dir(commit)} has the launch's sha256 {manifest_sha256[:16]}")


def get(store: CandidateStore, commit: str, name: str, *, manifest_sha256: str) -> bytes:
    """The record ``name`` through the launch's manifest, checked against it."""
    man = manifest(store, commit, manifest_sha256=manifest_sha256)
    want = man["records"].get(name)
    if want is None:
        raise CandidateError(f"the manifest {manifest_sha256[:16]} lists no record {name!r}")
    data = store.read_bytes(_record_rel(commit, want))
    if data is None or _sha(data) != want:
        raise CandidateError(f"{name}: the store's record differs from the manifest {manifest_sha256[:16]}")
    return data


def check_all(store: CandidateStore, commit: str, *, manifest_sha256: str) -> list[str]:
    """Every record of the manifest checked (`get`); returns their names. The launcher runs it before the first job."""
    names = sorted(manifest(store, commit, manifest_sha256=manifest_sha256)["records"])
    for name in names:
        get(store, commit, name, manifest_sha256=manifest_sha256)
    return names


def verify(store: CandidateStore, commit: str, *, manifest_sha256: str, tree: Mapping[str, pathlib.Path]) -> list[str]:
    """The names whose tree file differs from the manifest's record (a missing file differs)."""
    records = manifest(store, commit, manifest_sha256=manifest_sha256)["records"]
    out = []
    for name in sorted(set(records) & set(tree)):
        p = pathlib.Path(tree[name])
        if not p.is_file() or _sha(p.read_bytes()) != records[name]:
            out.append(name)
    return out


def reader(store: CandidateStore, commit: str, *, manifest_sha256: str) -> Callable[[str], bytes]:
    """One record by name through the launch's manifest (`get`)."""

    def read(name: str) -> bytes:
        return get(store, commit, name, manifest_sha256=manifest_sha256)

    return read


def activate(read: Callable[[str], bytes] | None) -> None:
    """Read the records from the candidate store (``read``, from `reader`) for the rest of this process; None: the
    tree."""
    global _ACTIVE
    _ACTIVE = read


def active_record(name: str) -> bytes | None:
    """The record ``name`` from the active manifest, or None when no manifest is active (read the tree). A record the
    active manifest does not list is a `CandidateError`: a candidate launch never falls back to the tree."""
    return None if _ACTIVE is None else _ACTIVE(name)


def job_check(store: CandidateStore, commit: str, *, manifest_sha256: str) -> dict[str, str]:
    """A job's check before it reads any record (spec 8 h): every record against the launch's manifest; a difference
    stops the job. Activates the manifest and returns the provenance fields the job records."""
    try:
        check_all(store, commit, manifest_sha256=manifest_sha256)
    except CandidateError as exc:
        raise SystemExit(f"the candidate records changed after the launch: {exc}") from exc
    activate(reader(store, commit, manifest_sha256=manifest_sha256))
    return {"candidate_manifest": manifest_sha256, "candidate_commit": commit}


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m scripts.hf_jobs.candidates", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("put", help="write one record and a new manifest version; prints its sha256")
    p.add_argument("commit")
    p.add_argument("name")
    p.add_argument("file", type=pathlib.Path)
    g = sub.add_parser("get", help="read one record through a manifest")
    g.add_argument("commit")
    g.add_argument("name")
    g.add_argument("--manifest", required=True)
    g.add_argument("--out", type=pathlib.Path, default=None)
    v = sub.add_parser("verify", help="compare the tree's records with a manifest's")
    v.add_argument("commit")
    v.add_argument("--manifest", required=True)
    for s in (p, g, v):
        s.add_argument("--bucket", required=True, help="the cycle's bucket, e.g. karstenskyt/hf-refit-scratch")
    a = ap.parse_args(list(argv) if argv is not None else None)
    from scripts.hf_jobs.store import BucketStore

    store: Any = BucketStore(a.bucket, "")
    if a.cmd == "put":
        print(put(store, a.commit, a.name, a.file.read_bytes()))
    elif a.cmd == "get":
        data = get(store, a.commit, a.name, manifest_sha256=a.manifest)
        if a.out is None:
            sys.stdout.buffer.write(data)
        else:
            a.out.write_bytes(data)
    else:
        root = pathlib.Path(__file__).resolve().parents[2]
        bad = verify(store, a.commit, manifest_sha256=a.manifest, tree={k: root / v for k, v in TRACKED.items()})
        print(json.dumps({"differ": bad}))
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
