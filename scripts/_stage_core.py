"""The DGX staging core (refit 4.144.0): ONE seam for every staging driver.

A staging driver walks the pining cache on the DGX (pining stays off HF) and writes a staged dataset that HF jobs
read through `scripts._driver_sources`. Every one of them runs as K disjoint workers into ONE generation (the owner's
rule): the generation token is keyed on the FULL roster (``--roster-json``), never on a worker's slice
(``--subset-json``). ``--dry-run`` lists the match count and the source bytes per provider and writes nothing (the
owner gate of a staging run reads it). Each worker writes its manifest with the run's provenance.

    stage_corners.py, stage_tracking_corpus.py, stage_events_corpus.py, stage_sb360_corpus.py, stage_raw_provider.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from collections.abc import Callable, Mapping, Sequence

import pandas as pd


def roster_token(roster: Mapping[str, Sequence[str]]) -> str:
    """The roster's identity: both axes canonicalized (providers sorted, each id list sorted)."""
    canon = json.dumps({p: sorted(str(i) for i in ids) for p, ids in roster.items()}, sort_keys=True)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def unit_stem(provider: str, match_id: str) -> str:
    """The stem of a staged unit (``<provider>__<match>``), injective across providers (`_driver.join_key`)."""
    from scripts._driver import join_key

    return join_key((str(provider), str(match_id)))


def stage_units(
    refs: Sequence,
    load: Callable,
    *,
    out: pathlib.Path,
    roster: Mapping[str, Sequence[str]],
    schema: str,
    write: Callable[[object, str], pd.DataFrame],
    worker: str = "all",
):
    """Stage ``refs`` (this worker's slice) into ``out``: ``write(item, stem)`` writes the unit's sidecars and returns
    its shard frame. The generation is keyed on the FULL ``roster`` and ``schema``. Returns the ``for_each`` result
    (an excluded item -- e.g. the S1 geometry gate's ``MatchExcluded`` -- lands in the generation's exclusions)."""
    from scripts._driver import for_each

    return for_each(
        refs,
        key=lambda ref: ref.key,
        load=load,
        work=lambda item: write(item, unit_stem(item[0], item[1])),
        shard_root=out / "shards",
        token_inputs={"providers": sorted(roster), "schema": schema, "roster_sha": roster_token(roster)},
        tag=worker,
        label="match",
    )


def source_bytes(cache_dir: pathlib.Path, provider: str, match_id: str) -> int:
    """The bytes of one match's raw files in the pining cache (``<cache>/<provider>/<match>/``)."""
    root = pathlib.Path(cache_dir) / provider / str(match_id)
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) if root.is_dir() else 0


def dry_run(subset: Mapping[str, Sequence[str]], cache_dir: pathlib.Path) -> dict[str, dict[str, int]]:
    """The match count and the source bytes per provider of ``subset``; printed, nothing written."""
    report = {
        p: {"matches": len(ids), "source_bytes": sum(source_bytes(cache_dir, p, m) for m in ids)}
        for p, ids in sorted(subset.items())
    }
    for p, r in report.items():
        print(f"{p}: {r['matches']} matches, {r['source_bytes']} source bytes")
    total = sum(r["source_bytes"] for r in report.values())
    print(f"total: {sum(r['matches'] for r in report.values())} matches, {total} source bytes")
    return report


def add_args(ap: argparse.ArgumentParser) -> None:
    """The arguments every staging driver takes."""
    ap.add_argument("--cache-dir", type=pathlib.Path, required=True, help="the pining cache root")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="the staged dataset root")
    ap.add_argument("--roster-json", type=pathlib.Path, required=True, help="every unit: {provider: [ids]}")
    ap.add_argument("--subset-json", type=pathlib.Path, default=None, help="this worker's slice (default: all)")
    ap.add_argument("--worker", default="all", help="this worker's manifest tag")
    ap.add_argument("--dry-run", action="store_true", help="list counts and source bytes; write nothing")
    ap.add_argument("--token", default=None)
    ap.add_argument("--allow-dirty", action="store_true")


def read_rosters(args) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """``(roster, subset)`` from ``--roster-json`` / ``--subset-json`` (the subset defaults to the roster)."""
    roster = json.loads(pathlib.Path(args.roster_json).read_text(encoding="utf-8"))
    subset = json.loads(pathlib.Path(args.subset_json).read_text(encoding="utf-8")) if args.subset_json else roster
    return roster, subset


def write_manifest(out: pathlib.Path, res, prov: Mapping, roster: Mapping, worker: str, **extra) -> None:
    """The worker's manifest beside the shards: the pass's own counts and the run's provenance (ADR-037)."""
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        **res.manifest(),
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "roster": roster_token(roster),
        **extra,
    }
    (out / f"manifest_{worker}.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
