"""Stage the tracking corpus on the DGX (refit 4.144.0): `tracking_corpus`.

The converted frames, actions and home teams of every tracking match (Gradient Sports 64, idsse 7, SkillCorner 909
listed), each from `load_match(events_only=False)` (the pining loader's full load, its admission gate included): a
SkillCorner match that the S1 geometry gate excludes is recorded in the generation's ``.excluded.json`` with its S1
rates (its ``MatchExcluded`` details), never in the data. One ``reports`` table holds the SkillCorner
`TrackingConversionReport` fields of each SkillCorner match (the S1 rates `build_skillcorner_s1_event_validity` reads).
The layout is `flat_tc3` (``shards/<gen>/<stem>.parquet`` frames, ``_actions/<stem>.parquet``, ``home_teams.json``)
plus ``reports.parquet``. K disjoint workers write one generation (`scripts._stage_core`); ``--assemble`` writes the
dataset-level files once after every worker.

    PYTHONPATH=. python scripts/stage_tracking_corpus.py --cache-dir ~/pining_cache --out <dir> \\
        --roster-json scripts/hf_jobs/roster_files/tracking_corpus.json [--subset-json <slice>] [--worker w0]
    PYTHONPATH=. python scripts/stage_tracking_corpus.py ... --assemble
"""

from __future__ import annotations

import argparse
import json
import pathlib
from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from scripts._tracking_reports import report_row

_SCHEMA = "tracking-corpus-1"


def match_meta_from_manifests(manifests: Mapping[str, Sequence[Mapping]]) -> dict[tuple[str, str], dict[str, str]]:
    """``{(provider, match id): {date, home, away, visibility}}`` from each provider's pining manifest (the fields each
    match entry carries, probed 2026-11-23 for Gradient Sports, IDSSE and SkillCorner); a missing field is left out."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    for provider, entries in manifests.items():
        for m in entries:
            out[(provider, str(m["id"]))] = {
                k: str(m[k]) for k in ("date", "home", "away", "visibility") if m.get(k) is not None
            }
    return out


def stage(
    refs: Sequence,
    load: Callable,
    *,
    out: pathlib.Path,
    roster: Mapping[str, Sequence[str]],
    worker="all",
    match_meta: Mapping[tuple[str, str], Mapping[str, str]] | None = None,
):
    """Stage ``refs`` (this worker's slice) into ``out``; the generation is keyed on the FULL ``roster``. Each unit's
    ``_home/<stem>.json`` carries its home team and, from ``match_meta`` (`match_meta_from_manifests`), the match date,
    the two team names and the licensing visibility (``match_date``, ``home_team_name``, ``away_team_name``,
    ``visibility``) when the manifest gives them."""
    names = {"date": "match_date", "home": "home_team_name", "away": "away_team_name", "visibility": "visibility"}
    from scripts._stage_core import stage_units

    def _write(item, stem: str) -> pd.DataFrame:
        (out / "_actions").mkdir(parents=True, exist_ok=True)
        (out / "_home").mkdir(parents=True, exist_ok=True)
        if item.actions is not None and len(item.actions) > 0:
            item.actions.to_parquet(out / "_actions" / f"{stem}.parquet")
        home = {
            "home_team_id": str(item.home_team_id),
            "game_ids": sorted({str(g) for g in item.frames["game_id"].dropna().unique()}),
        }
        meta = (match_meta or {}).get((str(item.provider), str(item.match_id)), {})
        home.update({names[k]: v for k, v in meta.items() if k in names})
        (out / "_home" / f"{stem}.json").write_text(json.dumps(home, sort_keys=True), encoding="utf-8")
        if item.report is not None:
            (out / "_reports").mkdir(parents=True, exist_ok=True)
            row = {"stem": stem, **report_row(item.report)}
            (out / "_reports" / f"{stem}.json").write_text(json.dumps(row, sort_keys=True), encoding="utf-8")
        return item.frames

    return stage_units(refs, load, out=out, roster=roster, schema=_SCHEMA, write=_write, worker=worker)


def assemble(out: pathlib.Path) -> dict[str, int]:
    """The dataset-level files, once after every worker: ``home_teams.json`` (every staged shard has its home-team
    sidecar, else it refuses: `materialize_tc3_frames.collect_home_team_map`), ``reports.parquet`` and
    ``exclusions.json`` (the generation's exclusion markers, ``{stem: {"reason", "details"}}``: a job fetches the
    files a stage declares, and a marker's name is not known without a listing)."""
    from scripts.materialize_tc3_frames import collect_home_team_map

    gens = [p for p in (out / "shards").iterdir() if p.is_dir() and not p.name.startswith(".")]
    if len(gens) != 1:
        raise ValueError(f"{out}: expected ONE shards/<generation>/, found {sorted(p.name for p in gens)}")
    keys = sorted(p.stem for p in gens[0].glob("*.parquet"))
    homes = collect_home_team_map(out / "_home", keys)
    (out / "home_teams.json").write_text(json.dumps(homes, indent=2, sort_keys=True), encoding="utf-8")
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "_reports").glob("*.json"))]
    pd.DataFrame(rows).to_parquet(out / "reports.parquet", index=False)
    marker = ".excluded.json"
    excluded = {
        p.name[: -len(marker)]: json.loads(p.read_text(encoding="utf-8")) for p in sorted(gens[0].glob(f"*{marker}"))
    }
    (out / "exclusions.json").write_text(json.dumps(excluded, indent=2, sort_keys=True), encoding="utf-8")
    return {"units": len(keys), "home_entries": len(homes), "reports": len(rows), "exclusions": len(excluded)}


def main(argv: list[str] | None = None) -> None:
    from scripts._stage_core import add_args, dry_run, read_rosters, write_manifest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    ap.add_argument(
        "--assemble", action="store_true", help="write home_teams.json, reports.parquet and exclusions.json, once"
    )
    args = ap.parse_args(argv)
    roster, subset = read_rosters(args)
    if args.dry_run:
        dry_run(subset, args.cache_dir)
        return
    if args.assemble:
        print(json.dumps(assemble(args.out), indent=2))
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
    from scripts._loader_pining import _base_url, _list_matches, _resolve_token

    tok = _resolve_token(args.token)
    manifests = {p: _list_matches(p, tok, _base_url()) for p in sorted({r.provider for r in refs})}
    res = stage(
        refs, load, out=args.out, roster=roster, worker=args.worker, match_meta=match_meta_from_manifests(manifests)
    )
    write_manifest(args.out, res, prov, roster, args.worker)
    print(f"staged {len(res.shard_keys)} matches into {res.shard_dir}")


if __name__ == "__main__":
    main()
