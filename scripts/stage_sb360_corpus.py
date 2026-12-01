"""Stage the SB360 corpus on the DGX (refit 4.144.0): `sb360_corpus`.

The converted StatsBomb 360 frames, actions and per-action ``visible_area`` polygons of each SB360 match that the SB360
entry points read (StatsBomb 327), each from `load_match(events_only=False)`. The layout is `flat_tc3`
(``shards/<gen>/<stem>.parquet`` frames, ``_actions/<stem>.parquet``) plus ``_visible_area/<stem>.parquet``; no home
teams (the existing `sb360` dataset declares none). K disjoint workers write one generation (`scripts._stage_core`).

    PYTHONPATH=. python scripts/stage_sb360_corpus.py --cache-dir ~/pining_cache --out <dir> \\
        --roster-json scripts/hf_jobs/roster_files/sb360_corpus.json [--subset-json <slice>] [--worker w0]
"""

from __future__ import annotations

import argparse
import json
import pathlib
from collections.abc import Callable, Mapping, Sequence

import pandas as pd

_SCHEMA = "sb360-corpus-1"


def stage(refs: Sequence, load: Callable, *, out: pathlib.Path, roster: Mapping[str, Sequence[str]], worker="all"):
    """Stage ``refs`` (this worker's slice) into ``out``: frames as the shard, the actions and the visible area as
    sidecars."""
    from scripts._stage_core import stage_units

    def _write(item, stem: str) -> pd.DataFrame:
        (out / "_home").mkdir(parents=True, exist_ok=True)
        home = {
            "home_team_id": str(item.home_team_id),
            "game_ids": sorted({str(g) for g in item.actions["game_id"].dropna().unique()}),
        }
        (out / "_home" / f"{stem}.json").write_text(json.dumps(home, sort_keys=True), encoding="utf-8")
        (out / "_actions").mkdir(parents=True, exist_ok=True)
        item.actions.to_parquet(out / "_actions" / f"{stem}.parquet")
        if item.visible_area is not None:
            (out / "_visible_area").mkdir(parents=True, exist_ok=True)
            from scripts._driver_sources import encode_visible_area

            # The loader's polygons are (n, 2) arrays, which parquet cannot store: a list of [x, y] pairs instead,
            # restored by `_driver_sources.decode_visible_area` at load.
            encode_visible_area(item.visible_area).to_parquet(out / "_visible_area" / f"{stem}.parquet", index=False)
        return item.frames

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

    from scripts._loader_pining import pining_source, resolve_cache_dir
    from scripts._partition import providers_for_slice
    from scripts._provenance import git_provenance, require_clean_tree

    prov = require_clean_tree(git_provenance(), allow_dirty=args.allow_dirty)
    refs, load = pining_source(
        providers_for_slice(sorted(roster), subset),
        match_ids=subset,
        cache_dir=resolve_cache_dir(args.cache_dir),
        token=args.token,
    )
    res = stage(refs, load, out=args.out, roster=roster, worker=args.worker)
    write_manifest(args.out, res, prov, roster, args.worker)
    print(f"staged {len(res.shard_keys)} matches into {res.shard_dir}")


if __name__ == "__main__":
    main()
