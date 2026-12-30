"""Stage what ``validate_corner_gk`` reads beside the frames and the actions of the staged dataset ``corners``.

For a SkillCorner match its possession starts (``identify_corners`` takes the first touch from them), and for a
StatsBomb match its keepers by time (a freeze frame names no player): ``_corner_gk/<unit>.parquet``. For all matches the
competition and the season: ``seasons.json``. The record ``corner_gk_manifest.json`` names the commit that made all of
them. A DGX tool, as ``materialize_tc3_frames`` is: it reads the events files
through pining, as typed tables.

    python -m scripts.stage_corner_gk_inputs --out <the staged tree of corners> --cache-dir <the raw files>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import pandas as pd

from scripts import _loader_pining as lp
from scripts._driver import for_each, shard_path
from scripts._driver_sources import CORNER_GK_RECORD, staged_flat_refs, stems_sha256
from scripts._item_outcome import Load
from scripts._provenance import git_provenance, require_clean_tree
from scripts.validate_corner_gk import SEASONS, SIDE, SIDE_PROVIDERS


def keeper_events(tables) -> list[dict]:
    """What ``extract_keeper_appearances`` reads of the StatsBomb events, in the form of their file. Ids are text."""

    def key(row: dict) -> tuple:
        return row["event_id"], row["copy_index"]

    lineup: dict[tuple, list[dict]] = {}
    for slot in sorted(tables["tactics_lineup_players_statsbomb"].to_pylist(), key=lambda s: s["index"]):
        player = {"player": {"id": slot["player.id"]}, "position": {"name": slot["position.name"]}}
        lineup.setdefault(key(slot), []).append(player)
    change = tables["events_statsbomb"].select(["event_id", "copy_index", "substitution.replacement.id"])
    comes_on = {key(row): row["substitution.replacement.id"] for row in change.to_pylist()}
    return [
        {
            "type": {"name": row["type"]},
            "period": row["period_id"],
            "timestamp": str(row["timestamp"]),
            "team": {"id": row["team_id"]},
            "player": {"id": row["player_id"]},
            "substitution": {"replacement": {"id": comes_on[key(row)]}},
            "tactics": {"lineup": lineup.get(key(row), [])},
        }
        for row in sorted(tables["events"].to_pylist(), key=lambda e: e["sequence"])
    ]


def side_table(ref: lp.MatchRef, cache_dir: pathlib.Path) -> pd.DataFrame:
    """The possession starts of a SkillCorner match, or the keepers of a StatsBomb match by time."""
    from silly_kicks.bridge import to_possession_starts
    from silly_kicks.providers.statsbomb import extract_keeper_appearances

    folder, token = cache_dir / ref.provider / ref.match_id, lp._resolve_token(None)
    paths = lp._download_artifacts(
        ref.provider, ref.match_id, ref.artifacts, token, lp._base_url(), folder, use_cache=True, events_only=True
    )
    tables = lp.typed_tables(ref.provider, paths, store=None)
    if ref.provider == "statsbomb":
        return extract_keeper_appearances(keeper_events(tables), game_id=ref.match_id)
    return to_possession_starts(tables)


def season_of_each(units: list) -> dict[str, tuple[str | None, str | None]]:
    """The competition and the season (by the date) of each staged match, from the pining manifest. A match that is not
    listed stops the run."""
    from scripts.validate_corners import derive_season

    token, base = lp._resolve_token(None), lp._base_url()
    listed = {(p, str(m["id"])): m for p in {u.provider for u in units} for m in lp._list_matches(p, token, base)}
    return {u.stem: (listed[u.key].get("competition_name"), derive_season(listed[u.key].get("date"))) for u in units}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Stage the extra inputs of validate_corner_gk.")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="the staged tree that gets the files")
    ap.add_argument("--cache-dir", type=pathlib.Path, required=True, help="the pining artifact cache root")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    prov = git_provenance()
    require_clean_tree(prov, allow_dirty=args.allow_dirty)
    made_by = {"run_commit": prov["commit"], "run_tree_dirty": prov["dirty"]}

    units = staged_flat_refs(args.out, None)
    pins = {p: sorted(u.game for u in units if u.provider == p) for p in SIDE_PROVIDERS}
    side = args.out / SIDE
    side.mkdir(exist_ok=True)
    record = args.out / CORNER_GK_RECORD
    record.unlink(missing_ok=True)  # a run that stops leaves no record

    res = for_each(
        lp.list_match_refs(providers=[p for p in SIDE_PROVIDERS if pins[p]], match_ids=pins),
        key=lambda ref: ref.key,
        load=Load(lambda ref: side_table(ref, args.cache_dir), None),  # no frames
        work=lambda table: table,
        shard_root=args.out.parent / "corner_gk_inputs_shards",
        token_inputs={"schema": "corner-gk-inputs-2", **made_by},  # another commit or tree makes each again
        label="match",
    )
    missing = sorted({u.stem for u in units if u.provider in SIDE_PROVIDERS} - set(res.shard_keys))
    if missing:
        raise SystemExit(f"{len(missing)} staged matches have no file in {SIDE} (first: {missing[:3]})")
    for stem in res.shard_keys:  # the folder gets the tables of this commit alone
        shutil.copyfile(shard_path(res.shard_dir, stem), side / f"{stem}.parquet")
    (args.out / SEASONS).write_text(json.dumps(season_of_each(units), indent=2, sort_keys=True), encoding="utf-8")
    listed = {"stems_sha256": stems_sha256(u.stem for u in units)}
    record.write_text(json.dumps({**made_by, **listed}, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({**res.manifest(), **made_by}, default=str))


if __name__ == "__main__":
    main()
