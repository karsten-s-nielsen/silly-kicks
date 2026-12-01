"""Build the WorldCup-2018 SPADL fixture for silly-kicks e2e prediction tests.

Converts the StatsBomb open-data raw events of the 64 FIFA World Cup 2018 matches (competition 43, season 3)
with :func:`silly_kicks.spadl.statsbomb.convert_to_actions` and writes two parquet files:

- ``games.parquet`` -- per-match metadata (game_id, home_team_id, away_team_id, scores,
  competition_id, season_id, kick_off, match_date, competition_name), in game-id order
- ``actions.parquet`` -- every match's SPADL actions (the native ``possession`` column kept), in game-id order,
  each match in its own action order

`tests/_worldcup_fixture.WorldCupFixture` reads them like the HDF5 store they replace (owner ruling 2026-11-23:
the converter emits nullable ``boolean`` columns, ``shot_blocked``/``cross_blocked``/``cross_native``, that HDF5
cannot hold, so the main of 6eee84ce crashed writing its store).

An ADR-128 pipeline (refit 4.144.0, the HF move): ``manifest`` lists the release's matches from the pinned
open-data snapshot; ``matches`` converts one match per unit; ``report`` writes the two files. One match that fails
to convert fails the build, as before the move: the fixture is never partial.

The run does not write into the repository. Adopting a new fixture is a copy of the run's two files into
``tests/datasets/statsbomb/spadl-WorldCup-2018/`` (`FIXTURE_DIR`), after the owner has seen the test diffs.

Usage:

    python -m scripts.build_worldcup_fixture --run-all --out D:/Temp/wc2018

License: StatsBomb open-data is non-commercial. The vendored HDF5 is a derivative
work covered by the same license. Attribution lives in
``tests/datasets/statsbomb/README.md``.
"""

from __future__ import annotations

import io
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from scripts._sb_raw import flatten_events
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

# StatsBomb open-data WorldCup-2018: competition_id=43, season_id=3.
_COMPETITION_ID = 43
_SEASON_ID = 3
_EXPECTED_MATCHES = 64

_REPO_ROOT = Path(__file__).resolve().parent.parent
#: The committed fixture folder a run's two files are copied into to adopt them (never written by a run).
FIXTURE_DIR = _REPO_ROOT / "tests" / "datasets" / "statsbomb" / "spadl-WorldCup-2018"

_SIZE_WARN_BYTES = 50 * 1024 * 1024  # 50 MB
_MIN_ACTIONS_PER_MATCH = 100  # sanity floor


def _build_games_metadata_df(matches: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the ``games`` metadata DataFrame from the matches manifest."""
    rows = []
    for m in matches:
        rows.append(
            {
                "game_id": int(m["match_id"]),
                "home_team_id": int(m["home_team"]["home_team_id"]),
                "away_team_id": int(m["away_team"]["away_team_id"]),
                "home_score": int(m["home_score"]) if m.get("home_score") is not None else 0,
                "away_score": int(m["away_score"]) if m.get("away_score") is not None else 0,
                "kick_off": m.get("kick_off", ""),
                "match_date": m.get("match_date", ""),
                "competition_id": int(m["competition"]["competition_id"]),
                "season_id": int(m["season"]["season_id"]),
                "competition_name": m["competition"].get("competition_name", ""),
            }
        )
    df = pd.DataFrame(rows).sort_values("game_id", kind="mergesort").reset_index(drop=True)
    return df


def convert_events(match_id: int, events: list[dict[str, Any]], home_team_id: int) -> pd.DataFrame:
    """One match's raw StatsBomb events as SPADL actions, the native ``possession`` column kept."""
    from silly_kicks.spadl import statsbomb

    adapted = flatten_events(events, match_id, surface_native=("possession",))
    actions, _report = statsbomb.convert_to_actions(adapted, home_team_id=home_team_id, preserve_native=["possession"])
    return actions


def fixture_files(games: pd.DataFrame, actions: pd.DataFrame) -> dict[str, bytes]:
    """The fixture's two parquet files: ``games`` and every match's ``actions`` (both without an index)."""
    files = {}
    for name, frame in (("games.parquet", games), ("actions.parquet", actions)):
        buf = io.BytesIO()
        frame.to_parquet(buf, index=False)
        files[name] = buf.getvalue()
    return files


def _validate_output(games: pd.DataFrame, actions_by_id: Mapping[int, pd.DataFrame], size_bytes: int) -> None:
    """Validate the produced fixture: structure + sanity floors."""
    games_ids = set(games["game_id"].to_list())
    actions_ids = set(actions_by_id.keys())
    missing_in_actions = games_ids - actions_ids
    missing_in_games = actions_ids - games_ids
    if missing_in_actions:
        raise RuntimeError(
            f"validation: {len(missing_in_actions)} games in metadata table have no actions: "
            f"{sorted(missing_in_actions)[:10]}{'...' if len(missing_in_actions) > 10 else ''}"
        )
    if missing_in_games:
        raise RuntimeError(
            f"validation: {len(missing_in_games)} action keys have no metadata row: "
            f"{sorted(missing_in_games)[:10]}{'...' if len(missing_in_games) > 10 else ''}"
        )

    short_matches = [(mid, len(df)) for mid, df in actions_by_id.items() if len(df) < _MIN_ACTIONS_PER_MATCH]
    if short_matches:
        raise RuntimeError(
            f"validation: {len(short_matches)} matches have fewer than {_MIN_ACTIONS_PER_MATCH} actions "
            f"(suspicious): {short_matches[:5]}{'...' if len(short_matches) > 5 else ''}"
        )

    if size_bytes > _SIZE_WARN_BYTES:
        print(
            f"WARN: output size {size_bytes / 1024 / 1024:.1f} MB exceeds "
            f"{_SIZE_WARN_BYTES / 1024 / 1024:.0f} MB warn threshold",
            file=sys.stderr,
        )


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _manifest_work(key, ctx) -> dict:
    """The release's matches from the pinned open-data snapshot, in match-id order (fail-closed public-only)."""
    from scripts._driver_sources import resolve_cache_dir
    from scripts._sb_open_data import _open_matches, assert_statsbomb_open_data_mode

    assert_statsbomb_open_data_mode()
    matches = list(_open_matches(_COMPETITION_ID, _SEASON_ID, resolve_cache_dir(ctx.params["cache_dir"])).values())
    if len(matches) != _EXPECTED_MATCHES:
        print(f"WARN: manifest contains {len(matches)} matches (expected {_EXPECTED_MATCHES}) -- proceeding anyway")
    return {"matches": sorted(matches, key=lambda m: int(m["match_id"]))}


def _match_refs(ctx) -> list:
    """One cheap reference per match of the manifest (its home team rides along), in match-id order."""
    from scripts._sb_open_data import OpenDataRef

    return [
        OpenDataRef(_COMPETITION_ID, _SEASON_ID, str(m["match_id"]), int(m["home_team"]["home_team_id"]))
        for m in ctx.upstream("manifest")["matches"]
    ]


def _load(ref, ctx) -> tuple[Any, list[dict]]:
    """Resume-before-download: the executor calls this only for a pending unit (ADR-052 D14)."""
    from scripts._driver_sources import resolve_cache_dir
    from scripts._sb_open_data import _open_events, assert_statsbomb_open_data_mode

    assert_statsbomb_open_data_mode()  # pins the snapshot revision in THIS worker process (decision P6)
    return ref, _open_events(ref.match_id, resolve_cache_dir(ctx.params["cache_dir"]))


def _match_work(item: tuple[Any, list[dict]], ctx) -> pd.DataFrame:
    ref, events = item
    return convert_events(int(ref.match_id), events, ref.home_team_id)


def _matches_reduce(results, ctx) -> pd.DataFrame:
    """Every match's actions, in game-id order, each match in its own action order (a stable sort)."""
    frame = pd.concat([results[k] for k in sorted(results)], ignore_index=True)
    return frame.sort_values("game_id", kind="stable", ignore_index=True)


def _report(key, ctx) -> FileSet:
    matches = ctx.upstream("manifest")["matches"]
    actions = ctx.upstream("matches")  # every match's actions, in match-id order (the sorted-key reduce)
    actions_by_id = {int(g): part for g, part in actions.groupby("game_id", sort=True)}
    games = _build_games_metadata_df(matches)
    games = games[games["game_id"].isin(actions_by_id.keys())].reset_index(drop=True)
    files = fixture_files(games, actions)
    size = sum(len(b) for b in files.values())
    _validate_output(games, actions_by_id, size)
    print(f"done: {len(actions_by_id)} matches, {len(actions)} total actions, {size / 1024 / 1024:.1f} MB parquet")
    return FileSet(files)


PIPELINE = Pipeline(
    name="build_worldcup_fixture",
    module="scripts.build_worldcup_fixture",
    params=(
        Param("dataset", str, "sb_open", help="declared dataset name (scripts/hf_jobs/datasets.toml)"),
        Param("cache_dir", str, None, help="raw open-data events cache root (else $SILLY_KICKS_CORPUS_CACHE_DIR)"),
    ),
    stages=(
        Stage(
            name="manifest",
            units=lambda ctx: ["only"],
            work=_manifest_work,
            reduce=lambda r, ctx: r["only"],
            uses_dataset=True,
            dataset_files=lambda ctx: (),  # open data from the snapshot: no dataset file
        ),
        ItemStage(
            name="matches",
            refs=_match_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_match_work,
            needs=("manifest",),
            reduce=_matches_reduce,  # sorted-key reduce, then game-id order: one frame, read per match by game id
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("manifest", "matches"),
            declare=lambda p: {"files": ["actions.parquet", "games.parquet"]},
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
