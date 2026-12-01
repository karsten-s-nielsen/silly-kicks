"""Stage the events corpus on the DGX (refit 4.144.0): `events_corpus`.

The converted SPADL actions of each match that an events-only entry point reads today (StatsBomb 327, SkillCorner
909 listed, idsse 7, Gradient Sports 64), each from `load_match(events_only=True)` through the events-only admission
gate (`scripts._events_admission.events_only_loader`: a SkillCorner match is admitted by its events, so a match the S1
geometry gate excludes from tracking can be here). The layout is ``shards/<gen>/<provider>__<match>.parquet`` (the
actions; no frames). K disjoint workers write one generation (`scripts._stage_core`).

    PYTHONPATH=. python scripts/stage_events_corpus.py --cache-dir ~/pining_cache --out <dir> \\
        --roster-json scripts/hf_jobs/roster_files/events_corpus.json [--subset-json <slice>] [--worker w0]
"""

from __future__ import annotations

import argparse
import json
import pathlib
from collections.abc import Callable, Mapping, Sequence

import pandas as pd

_SCHEMA = "events-corpus-1"


def stage(refs: Sequence, load: Callable, *, out: pathlib.Path, roster: Mapping[str, Sequence[str]], worker="all"):
    """Stage ``refs`` (this worker's slice) into ``out``: each unit's shard is its actions table."""
    from scripts._stage_core import stage_units

    def _write(item, stem: str) -> pd.DataFrame:
        (out / "_home").mkdir(parents=True, exist_ok=True)
        home = {
            "home_team_id": str(item.home_team_id),
            "game_ids": sorted({str(g) for g in item.actions["game_id"].dropna().unique()}),
        }
        (out / "_home" / f"{stem}.json").write_text(json.dumps(home, sort_keys=True), encoding="utf-8")
        return item.actions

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

    from scripts._events_admission import events_only_loader
    from scripts._loader_pining import list_match_refs, resolve_cache_dir
    from scripts._partition import providers_for_slice
    from scripts._provenance import git_provenance, require_clean_tree

    prov = require_clean_tree(git_provenance(), allow_dirty=args.allow_dirty)
    refs = list_match_refs(providers=providers_for_slice(sorted(roster), subset), match_ids=subset, token=args.token)
    load, _record = events_only_loader(refs, cache_dir=resolve_cache_dir(args.cache_dir))
    res = stage(refs, load, out=args.out, roster=roster, worker=args.worker)
    write_manifest(args.out, res, prov, roster, args.worker)
    print(f"staged {len(res.shard_keys)} matches into {res.shard_dir}")


if __name__ == "__main__":
    main()
