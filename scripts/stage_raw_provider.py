"""Stage the raw provider files on the DGX (refit 4.144.0): `raw_provider`.

The raw files that the 16 raw readers of the cycle's data audit read, copied byte-equal from the pining
cache, and nothing else. Their union: SkillCorner events, tracking and metadata (909 folders; the open-data CSV, JSONL
and match JSON where a folder has them); idsse events, metadata and tracking XML (7; the tracking by the owner's
ruling of 2026-11-22, for the G1 dump); Gradient Sports events, metadata, roster and tracking (64).
The layout mirrors the cache: ``<provider>/<match>/<file>``, so a raw reader keeps its relative paths. Each unit's
shard is its file table (name, bytes, sha256). K disjoint workers write one generation (`scripts._stage_core`).

    PYTHONPATH=. python scripts/stage_raw_provider.py --cache-dir ~/pining_cache --out <dir> \\
        --roster-json scripts/hf_jobs/roster_files/raw_provider.json [--subset-json <slice>] [--worker w0]
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import shutil
import types
from collections.abc import Mapping, Sequence

import pandas as pd

from scripts._raw_build import RAW_SUFFIXES  # the cache file names of each build role (one table)

_SCHEMA = "raw-provider-1"

#: The file kinds each provider's raw readers read (the cycle's data audit).
RAW_KINDS: dict[str, tuple[str, ...]] = {
    "skillcorner": ("events", "metadata", "tracking"),
    "idsse": ("events", "metadata", "tracking"),  # tracking: owner ruling 2026-11-22 (the G1 dump)
    "gradientsports": ("events", "metadata", "roster", "tracking"),
}


def listed(provider: str, name: str) -> bool:
    """Whether a raw reader reads the cache file ``name`` of ``provider``."""
    return any(name.endswith(s) for kind in RAW_KINDS.get(provider, ()) for s in RAW_SUFFIXES[(provider, kind)])


def stage(
    cache_dir: pathlib.Path, *, out: pathlib.Path, roster: Mapping[str, Sequence[str]], subset=None, worker="all"
):
    """Copy the listed raw files of ``subset`` (default: the roster) from ``cache_dir`` into ``out``; the generation is
    keyed on the FULL ``roster``."""
    from scripts._stage_core import stage_units

    subset = subset if subset is not None else roster
    refs = [
        types.SimpleNamespace(key=(p, str(m)), provider=p, match_id=str(m))
        for p in sorted(subset)
        for m in sorted(subset[p])
    ]

    def load(ref):
        folder = pathlib.Path(cache_dir) / ref.provider / ref.match_id
        files = sorted(f for f in folder.iterdir() if f.is_file() and listed(ref.provider, f.name))
        return (ref.provider, ref.match_id, files)

    def _write(item, stem: str) -> pd.DataFrame:
        provider, match_id, files = item
        dest = out / provider / match_id
        dest.mkdir(parents=True, exist_ok=True)
        rows = []
        for f in files:
            shutil.copyfile(f, dest / f.name)
            data = (dest / f.name).read_bytes()
            rows.append({"file": f.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        return pd.DataFrame(rows, columns=["file", "bytes", "sha256"])

    return stage_units(refs, load, out=out, roster=roster, schema=_SCHEMA, write=_write, worker=worker)


def main(argv: list[str] | None = None) -> None:
    from scripts._stage_core import add_args, dry_run, read_rosters, write_manifest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    args = ap.parse_args(argv)
    roster, subset = read_rosters(args)
    if args.dry_run:
        dry_run(subset, args.cache_dir)
        return

    from scripts._provenance import git_provenance, require_clean_tree

    prov = require_clean_tree(git_provenance(), allow_dirty=args.allow_dirty)
    res = stage(args.cache_dir, out=args.out, roster=roster, subset=subset, worker=args.worker)
    write_manifest(args.out, res, prov, roster, args.worker)
    print(f"staged {len(res.shard_keys)} matches into {res.shard_dir}")


if __name__ == "__main__":
    main()
