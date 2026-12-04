"""Stage the corner dataset on the DGX (refit 4.144.0; spec 5.8b).

The corner jobs (`scripts/build_corner_routines.py`, `scripts/validate_corners.py`) read ONE staged dataset instead of
rebuilding frames from the raw pining cache per run. This driver builds it, on the DGX only (pining stays off HF),
with the corner jobs' own transform: the loader's position smoothing and no velocity step (`with_velocity=False`).
The layout is `flat_tc3` plus two per-match sidecars:

* ``shards/<generation>/<provider>__<match>.parquet``: the frames; ``_actions/<stem>.parquet``: the SPADL actions;
* ``_gi_events/<stem>.parquet`` (SkillCorner): the derived table of the GI fields the jobs read (`GI_FIELDS`);
* ``_matches/<stem>.json``: the match record (`match_record`: the season from the pining manifest date).

K disjoint workers write ONE generation: the generation token is keyed on the FULL roster (``--roster-json``), never
on a worker's slice (``--subset-json``), so every worker lands in the same ``shards/<generation>/``.

    PYTHONPATH=. python scripts/stage_corners.py --cache-dir ~/pining_cache --out <dir> \\
        --roster-json <all corner refs> [--subset-json <this worker's slice>] [--worker w0]
"""

from __future__ import annotations

import argparse
import json
import pathlib
from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from scripts._parquet_bytes import read_parquet_file
from scripts._stage_core import roster_token as roster_token  # re-exported: the corner stage's roster identity

#: The providers of the corner jobs (909 skillcorner, 7 idsse, 327 statsbomb corner refs).
CORNER_PROVIDERS: tuple[str, ...] = ("skillcorner", "idsse", "statsbomb")
#: The GI fields the corner jobs read: `scripts.validate_corners.gi_possession_times` filters on ``event_type`` and
#: reads ``period``, ``minute_start`` and ``second_start``. Named ONCE; a test runs the jobs' reader on the
#: derived table and on the raw file and asserts equal output, so a new field read by the jobs fails it.
GI_FIELDS: tuple[str, ...] = ("event_type", "period", "minute_start", "second_start")
#: Bump when the SHAPE of a shard or sidecar changes (a new generation, never a silent mix).
_SHARD_SCHEMA_VERSION = "corner-stage-1"


def derive_gi_events(raw: pd.DataFrame) -> pd.DataFrame:
    """The derived GI table: the raw GI events restricted to `GI_FIELDS`, values and dtypes as in the raw file,
    every row kept. A field the raw file lacks is absent here too (the jobs' reader then reads no possession)."""
    return raw.loc[:, [c for c in GI_FIELDS if c in raw.columns]].reset_index(drop=True)


def match_record(provider: str, match_id: str, *, season: str | None) -> dict:
    """The per-match record of the corner dataset: what the jobs read besides frames, actions and GI."""
    return {"provider": str(provider), "match_id": str(match_id), "season": season}


def stage(
    refs: Sequence,
    load: Callable,
    *,
    out: pathlib.Path,
    roster: Mapping[str, Sequence[str]],
    gi_events: Callable[[Sequence], pd.DataFrame | None],
    season_of: Callable[[Sequence], str | None],
    worker: str = "all",
):
    """Stage ``refs`` (this worker's slice) into ``out``. ``load(ref)`` returns the loaded match (the loader's tuple
    ``(provider, match_id, actions, frames, home, ...)``); ``gi_events(item)`` its raw GI table or None;
    ``season_of(item)`` its season. The generation is keyed on the FULL ``roster``. Returns the ``for_each``
    result."""
    from scripts._stage_core import stage_units

    def _write(item, stem: str) -> pd.DataFrame:
        provider, match_id, actions, frames, *_ = item
        (out / "_actions").mkdir(parents=True, exist_ok=True)
        (out / "_matches").mkdir(parents=True, exist_ok=True)
        if actions is not None and len(actions) > 0:
            actions.to_parquet(out / "_actions" / f"{stem}.parquet")
        gi = gi_events(item)
        if gi is not None:
            (out / "_gi_events").mkdir(parents=True, exist_ok=True)
            derive_gi_events(gi).to_parquet(out / "_gi_events" / f"{stem}.parquet", index=False)
        record = match_record(str(provider), str(match_id), season=season_of(item))
        (out / "_matches" / f"{stem}.json").write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
        return frames

    return stage_units(refs, load, out=out, roster=roster, schema=_SHARD_SCHEMA_VERSION, write=_write, worker=worker)


#: The (suffix, role) candidate pairs that resolve a GI match's events artifact key (the canonical filename-suffix
#: schema and the 2026-07 role schema): main's `validate_gk_decision` helpers, moved here with their last user.
_GI_EV_TRIES = [("_dynamic_events.csv", "events"), (None, "events")]


def _download_first(dest, artifacts, tries, *, tok, base, mid):
    """First artifact path matching any (suffix, role) in ``tries``, downloaded if absent (or None)."""
    from scripts._loader_pining import _artifact_key, _download_to_temp

    for suffix, role in tries:
        try:
            key = _artifact_key(artifacts, suffix=suffix, role=role)
        except Exception:  # noqa: S112 -- this (suffix, role) is simply absent; try the next candidate
            continue
        if key not in artifacts:
            continue
        target = dest / str(artifacts[key])
        if not (target.exists() and target.stat().st_size > 0):
            _download_to_temp("skillcorner", mid, key, tok, base, dest).replace(target)
        return target
    return None


def main(argv: list[str] | None = None) -> None:
    from scripts._stage_core import add_args, dry_run, read_rosters, write_manifest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    args = ap.parse_args(argv)
    roster, subset = read_rosters(args)
    if args.dry_run:
        dry_run(subset, args.cache_dir)
        return

    from scripts._loader_pining import _base_url, _list_matches, _resolve_token, pining_source, resolve_cache_dir
    from scripts._partition import providers_for_slice
    from scripts._provenance import git_provenance, require_clean_tree
    from scripts.validate_corners import derive_season

    prov = require_clean_tree(git_provenance(), allow_dirty=args.allow_dirty)
    cache_dir = resolve_cache_dir(args.cache_dir)
    tok, base = _resolve_token(args.token), _base_url()

    seasons: dict[tuple[str, str], str | None] = {}
    gi_artifacts: dict[str, dict] = {}
    for provider in sorted(roster):  # one manifest listing per provider (what validate_corners read live)
        for m in _list_matches(provider, tok, base):
            seasons[(provider, str(m["id"]))] = derive_season(m.get("date"))
            if provider == "skillcorner":
                gi_artifacts[str(m["id"])] = dict(m.get("artifacts", {}))

    def gi_events(item) -> pd.DataFrame | None:
        provider, match_id = str(item[0]), str(item[1])
        if provider != "skillcorner" or match_id not in gi_artifacts:
            return None  # honest absence: the match carries no GI events artifact
        gi_dir = (cache_dir or args.out) / "gi_events" / match_id
        gi_dir.mkdir(parents=True, exist_ok=True)
        ev = _download_first(gi_dir, gi_artifacts[match_id], _GI_EV_TRIES, tok=tok, base=base, mid=match_id)
        if ev is None:
            return None
        return read_parquet_file(ev) if str(ev).endswith(".parquet") else pd.read_csv(ev, low_memory=False)

    refs, load = pining_source(
        providers_for_slice(sorted(roster), subset),
        match_ids=subset,
        cache_dir=cache_dir,
        token=args.token,
        with_velocity=False,  # the corner jobs' own transform: position smoothing, no velocity step
    )
    res = stage(
        refs,
        load,
        out=args.out,
        roster=roster,
        gi_events=gi_events,
        season_of=lambda item: seasons.get((str(item[0]), str(item[1]))),
        worker=args.worker,
    )
    write_manifest(args.out, res, prov, roster, args.worker)
    print(f"staged {len(res.shard_keys)} matches into {res.shard_dir}")


if __name__ == "__main__":
    main()
