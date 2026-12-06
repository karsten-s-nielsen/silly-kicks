"""The storage plan and the delete check (refit 4.144.0).

    python -m scripts.hf_jobs.storage_budget --bucket karstenskyt/hf-refit-scratch --limit-bytes 1000000000000 \\
        --headroom-bytes <n> --add <name>=<bytes> ... --delete <repo> ...
    python -m scripts.hf_jobs.storage_budget --check-deletes <repo> ...

The plan reads the namespace's current private use (`preflight.storage_used`, the count that `preflight.check_storage`
makes), adds each planned dataset, subtracts each planned delete, prints a line per item and the total against the
limit and the headroom, and exits 1 when the total plus the headroom is over the limit. A delete the namespace does not
list is an error, never a silent zero.

``--check-deletes`` matches each repository to delete by full id, exactly, against this cycle's pinned inputs: every
repository of the tree's ``datasets.lock.json`` and the calibration unit's dataset (``calibration.toml``). It prints
the source of each protected id and exits 1 on a match; it exits 1 when a pin source is absent or names no repository
(the check protects only what a step of this cycle reads at a recorded revision).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

_HERE = pathlib.Path(__file__).resolve().parent
_LOCK = _HERE / "datasets.lock.json"
_CALIBRATION = _HERE / "calibration.toml"


class PinSourceError(RuntimeError):
    """A pin source is absent or names no repository: no delete may run without every pin known."""


@dataclasses.dataclass(frozen=True)
class Plan:
    used: int
    added: Mapping[str, int]
    deleted: Mapping[str, int]
    total: int
    rows: Sequence[str]


def _lock_entries(path: pathlib.Path) -> dict:
    if not path.is_file():
        raise PinSourceError(f"{path.name} is absent")
    return json.loads(path.read_text(encoding="utf-8"))


def _calibration_pin(path: pathlib.Path) -> dict:
    if not path.is_file():
        raise PinSourceError(f"the calibration pin {path.name} is absent")
    from scripts._toml import load_toml

    return load_toml(path)


def cycle_pins(*, lock: pathlib.Path | None = None, calibration: pathlib.Path | None = None) -> dict[str, str]:
    """``{repository: source}`` of this cycle's pinned inputs: every repository of the lock and the calibration unit's
    dataset. ``lock`` and ``calibration`` default to the tree's files; a given file is the only state read, and each
    source names the file it came from. Raises `PinSourceError` when a source is absent or names no repository."""
    lock_path, calib_path = lock or _LOCK, calibration or _CALIBRATION
    pins: dict[str, str] = {}
    for name, entry in sorted(_lock_entries(lock_path).items()):
        if not isinstance(entry, dict):
            continue
        repo = entry.get("repo")
        if not repo:
            raise PinSourceError(f"{lock_path.name}:{name} names no repository")
        pins.setdefault(str(repo), f"{lock_path.name}:{name}")
    if not pins:
        raise PinSourceError(f"{lock_path.name} names no repository")
    calib = _calibration_pin(calib_path)
    if not calib.get("dataset") or not calib.get("revision"):
        raise PinSourceError(f"the calibration pin {calib_path.name} names no dataset at a revision")
    pins[str(calib["dataset"])] = f"{calib_path.name}@{calib['revision']}"
    return pins


def delete_check(deletes: Sequence[str], pins: Mapping[str, str]) -> list[str]:
    """The deletes a pin stops, one line each naming the pin's source; ``[]`` when every delete may go. Ids match in
    full (``hf-refit-tc3`` is not ``hf-refit-tc3-8d96d36``)."""
    return [f"{repo}: pinned by {pins[repo]} -- not deleted" for repo in deletes if repo in pins]


def plan(api: Any, *, org: str, add: Mapping[str, int], delete: Sequence[str]) -> Plan:
    """The namespace's use, plus ``add``, less ``delete`` (each delete must be a repository the namespace lists)."""
    from scripts.hf_jobs.preflight import storage_used

    used = storage_used(api, org=org)
    deleted: dict[str, int] = {}
    for repo in delete:
        hit = [k for k in used if k in (repo, f"{repo} (dataset)", f"{repo} (model)")]
        if not hit:
            raise ValueError(f"delete {repo}: the namespace {org} lists no such private repository")
        deleted[repo] = used[hit[0]]
    total = sum(used.values()) + sum(add.values()) - sum(deleted.values())
    rows = [
        *(f"used {k}: {v / 1e9:.2f} GB" for k, v in sorted(used.items(), key=lambda kv: -kv[1])),
        *(f"add {k}: +{v / 1e9:.2f} GB" for k, v in sorted(add.items())),
        *(f"delete {k}: -{v / 1e9:.2f} GB" for k, v in sorted(deleted.items())),
    ]
    return Plan(sum(used.values()), dict(add), deleted, total, rows)


def _check_deletes(deletes: Sequence[str]) -> int:
    try:
        pins = cycle_pins()
    except PinSourceError as exc:
        print(f"pin source: {exc} -- no delete may run")
        return 1
    stops = delete_check(deletes, pins)
    for s in stops:
        print(s)
    if not stops:
        print(f"{len(deletes)} deletes: none is a pinned input of this cycle ({len(pins)} pins)")
    return 1 if stops else 0


def main(argv: Sequence[str] | None = None, *, api: Any = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", help="<namespace>/<bucket>: the plan counts the namespace's private storage")
    ap.add_argument("--limit-bytes", type=int)
    ap.add_argument("--headroom-bytes", type=int)
    ap.add_argument("--add", action="append", default=[], help="<name>=<bytes>, a planned new dataset")
    ap.add_argument("--delete", action="append", default=[], help="<repo>, a planned delete")
    ap.add_argument("--check-deletes", nargs="+", metavar="REPO", help="check each delete against the cycle's pins")
    args = ap.parse_args(argv)
    if args.check_deletes:
        return _check_deletes(args.check_deletes)
    if args.bucket is None or "/" not in args.bucket or args.limit_bytes is None or args.headroom_bytes is None:
        ap.error("a plan needs --bucket <namespace>/<bucket>, --limit-bytes and --headroom-bytes")
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    add = {k: int(v) for k, v in (a.split("=", 1) for a in args.add)}
    p = plan(api, org=args.bucket.split("/", 1)[0], add=add, delete=args.delete)
    for row in p.rows:
        print(row)
    over = p.total + args.headroom_bytes > args.limit_bytes
    print(
        f"total {p.total / 1e9:.2f} GB + headroom {args.headroom_bytes / 1e9:.0f} GB against the "
        f"{args.limit_bytes / 1e9:.0f} GB limit: {'over the limit, plan refused' if over else 'fits'}"
    )
    return 1 if over else 0


if __name__ == "__main__":
    raise SystemExit(main())
