"""Build the WorldCup-2018 SPADL fixture for silly-kicks e2e prediction tests.

Downloads StatsBomb open-data raw events for the 64 FIFA World Cup 2018 matches,
converts each via :func:`silly_kicks.bridge.to_actions`, and
writes a multi-key HDFStore at ``tests/datasets/statsbomb/spadl-WorldCup-2018.h5``
with the structure expected by ``tests/conftest.py::sb_worldcup_data``:

- ``games`` table -- per-match metadata (game_id, home_team_id, away_team_id, scores,
  competition_id, season_id, kick_off, match_date)
- ``actions/game_<game_id>`` keys -- per-match SPADL action DataFrames

Raw event JSONs are cached at ``tests/datasets/statsbomb/raw/.cache/`` (gitignored)
so re-runs are fast. The cache is keyed by match_id only: after a change of the
pinned open-data revision, run with ``--no-cache``. Run the script on pandas 2 and
HDF5 1 (``tables`` before 3.12).

Usage:

    # Default: write to tests/datasets/statsbomb/spadl-WorldCup-2018.h5,
    # cache raw events at tests/datasets/statsbomb/raw/.cache/
    python scripts/build_worldcup_fixture.py --verbose

    # Custom output path
    python scripts/build_worldcup_fixture.py --output /tmp/wc.h5

    # Force re-download (ignore cache)
    python scripts/build_worldcup_fixture.py --no-cache

License: StatsBomb open-data is non-commercial. The vendored HDF5 is a derivative
work covered by the same license. Attribution lives in
``tests/datasets/statsbomb/README.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Late import to avoid silly-kicks import cost when running --help.
# Imported lazily inside main().

# StatsBomb open-data WorldCup-2018: competition_id=43, season_id=3.
_COMPETITION_ID = 43
_SEASON_ID = 3
#: The revision of the campaigns (``sb_open`` in ``scripts/hf_jobs/datasets.toml``): the files of ``master`` change.
_OPEN_DATA_REVISION = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
_OPEN_DATA_BASE = f"https://raw.githubusercontent.com/statsbomb/open-data/{_OPEN_DATA_REVISION}/data"
_MANIFEST_URL = f"{_OPEN_DATA_BASE}/matches/{_COMPETITION_ID}/{_SEASON_ID}.json"

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUTPUT = _REPO_ROOT / "tests" / "datasets" / "statsbomb" / "spadl-WorldCup-2018.h5"
_DEFAULT_CACHE_DIR = _REPO_ROOT / "tests" / "datasets" / "statsbomb" / "raw" / ".cache"

_DOWNLOAD_RETRIES = 3
_DOWNLOAD_BACKOFF_SECONDS = (1, 2, 4)
_HDF_COMPLIB = "zlib"
_HDF_COMPLEVEL = 9
#: HDF5 stores a creation time in each table and in its query index: without both, two runs give the same bytes.
#: With HDF5 2 the file holds the time of the run in other places too, and ``tables`` has no option for them.
_HDF_TABLE: dict[str, Any] = {"format": "table", "index": False, "track_times": False}
_HDF_SIZE_WARN_BYTES = 50 * 1024 * 1024  # 50 MB
_MIN_ACTIONS_PER_MATCH = 100  # sanity floor


def _log(message: str, *, level: str = "info", verbose: bool = False, quiet: bool = False) -> None:
    """Logger. ``verbose`` adds info/debug messages; ``quiet`` suppresses info."""
    if level == "error":
        print(f"ERROR: {message}", file=sys.stderr)
    elif level == "warn":
        print(f"WARN: {message}", file=sys.stderr)
    elif level == "info" and not quiet:
        print(message)
    elif level == "debug" and verbose:
        print(f"  {message}")


def _fetch_url(url: str, *, retries: int = _DOWNLOAD_RETRIES) -> bytes:
    """Fetch a URL with retry-with-backoff on transient failures.

    Raises RuntimeError after ``retries`` attempts.
    """
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310
                return response.read()
        except (urllib.error.URLError, TimeoutError) as e:
            last_error = e
            if attempt < retries - 1:
                time.sleep(_DOWNLOAD_BACKOFF_SECONDS[attempt])
    raise RuntimeError(f"failed to fetch {url} after {retries} attempts: {last_error}")


def _fetch_manifest(cache_dir: Path, *, no_cache: bool, verbose: bool, quiet: bool) -> list[dict[str, Any]]:
    """Fetch the WorldCup-2018 matches manifest. Cached indefinitely unless --no-cache."""
    cache_path = cache_dir / "manifest-43-3.json"
    if not no_cache and cache_path.exists():
        _log(f"manifest: cache hit ({cache_path})", level="debug", verbose=verbose, quiet=quiet)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    _log(f"manifest: downloading from {_MANIFEST_URL}", level="info", verbose=verbose, quiet=quiet)
    raw = _fetch_url(_MANIFEST_URL)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(raw)
    return json.loads(raw.decode("utf-8"))


def _fetch_raw_events(
    match_id: int,
    cache_dir: Path,
    *,
    no_cache: bool,
    verbose: bool,
    quiet: bool,
) -> list[dict[str, Any]]:
    """Fetch raw events JSON for a match. Cached indefinitely unless --no-cache."""
    events_dir = cache_dir / "events"
    cache_path = events_dir / f"{match_id}.json"
    if not no_cache and cache_path.exists():
        _log(f"  match {match_id}: cache hit", level="debug", verbose=verbose, quiet=quiet)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    url = f"{_OPEN_DATA_BASE}/events/{match_id}.json"
    raw = _fetch_url(url)
    events_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(raw)
    size_kb = len(raw) / 1024
    _log(f"  match {match_id}: downloaded {size_kb:.0f} KB", level="debug", verbose=verbose, quiet=quiet)
    return json.loads(raw.decode("utf-8"))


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


def _convert_match(
    match: dict[str, Any],
    cache_dir: Path,
    *,
    no_cache: bool,
    verbose: bool,
    quiet: bool,
) -> tuple[int, pd.DataFrame]:
    """Download + convert a single match. Returns (match_id, spadl_actions_df)."""
    from silly_kicks.bridge import to_actions
    from silly_kicks.ingest.statsbomb import read_statsbomb_match

    match_id = int(match["match_id"])
    _fetch_raw_events(match_id, cache_dir, no_cache=no_cache, verbose=verbose, quiet=quiet)
    events = cache_dir / "events" / f"{match_id}.json"
    tables = read_statsbomb_match(cache_dir / "manifest-43-3.json", events, match_id=str(match_id)).tables
    actions = to_actions(tables)
    possession = tables["events_statsbomb"].select(["event_id", "possession"]).to_pandas().set_index("event_id")
    actions["possession"] = actions["original_event_id"].map(possession["possession"])
    return match_id, _storable(actions)


def _storable(actions: pd.DataFrame) -> pd.DataFrame:
    """The actions in a form that an HDF table takes: integer ids, and a nullable flag as 1.0, 0.0 or NaN."""
    flags = [column for column in actions if actions[column].dtype == "boolean"]
    return actions.astype(
        {**dict.fromkeys(("game_id", "team_id", "player_id"), "int64"), **dict.fromkeys(flags, "float64")}
    )


def _validate_output(
    games: pd.DataFrame,
    actions_by_id: dict[int, pd.DataFrame],
    output_path: Path,
    *,
    verbose: bool,
    quiet: bool,
) -> None:
    """Validate the produced HDF5: structure + sanity floors."""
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

    file_size_bytes = output_path.stat().st_size
    if file_size_bytes > _HDF_SIZE_WARN_BYTES:
        _log(
            f"output file size {file_size_bytes / 1024 / 1024:.1f} MB exceeds "
            f"{_HDF_SIZE_WARN_BYTES / 1024 / 1024:.0f} MB warn threshold",
            level="warn",
            verbose=verbose,
            quiet=quiet,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else "")
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_OUTPUT,
        help=f"HDF5 output path (default: {_DEFAULT_OUTPUT.relative_to(_REPO_ROOT)})",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=_DEFAULT_CACHE_DIR,
        help=f"Raw event cache dir (default: {_DEFAULT_CACHE_DIR.relative_to(_REPO_ROOT)})",
    )
    parser.add_argument("--no-cache", action="store_true", help="Re-download all files even if cached")
    parser.add_argument("--verbose", action="store_true", help="Per-match progress logging")
    parser.add_argument("--quiet", action="store_true", help="Errors only")
    args = parser.parse_args()
    if int(pd.__version__.partition(".")[0]) > 2:
        parser.error("run this script on pandas 2: pandas 2 cannot read the text columns of an HDF file from pandas 3")
    import tables

    if int(tables.hdf5_version.partition(".")[0]) > 1:
        parser.error("run this script on HDF5 1 (tables before 3.12): with HDF5 2 two runs give different bytes")

    if args.verbose and args.quiet:
        parser.error("--verbose and --quiet are mutually exclusive")

    output_path: Path = args.output.resolve()
    cache_dir: Path = args.cache_dir.resolve()
    verbose: bool = args.verbose
    quiet: bool = args.quiet

    _log(f"output:    {output_path}", level="info", verbose=verbose, quiet=quiet)
    _log(f"cache:     {cache_dir}", level="info", verbose=verbose, quiet=quiet)
    _log(f"no_cache:  {args.no_cache}", level="info", verbose=verbose, quiet=quiet)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    start_ts = time.time()

    matches = _fetch_manifest(cache_dir, no_cache=args.no_cache, verbose=verbose, quiet=quiet)
    if len(matches) != 64:
        _log(
            f"manifest contains {len(matches)} matches (expected 64) -- proceeding anyway",
            level="warn",
            verbose=verbose,
            quiet=quiet,
        )

    matches.sort(key=lambda m: int(m["match_id"]))

    actions_by_id: dict[int, pd.DataFrame] = {}
    skipped: list[tuple[int, str]] = []

    for i, match in enumerate(matches, 1):
        match_id = int(match["match_id"])
        _log(f"[{i}/{len(matches)}] match {match_id}", level="info", verbose=verbose, quiet=quiet)
        try:
            mid, actions = _convert_match(match, cache_dir, no_cache=args.no_cache, verbose=verbose, quiet=quiet)
            actions_by_id[mid] = actions
        except Exception as e:
            _log(f"match {match_id}: conversion failed: {e}", level="error", verbose=verbose, quiet=quiet)
            skipped.append((match_id, str(e)))

    if skipped:
        _log(f"{len(skipped)} matches were skipped due to errors", level="error", verbose=verbose, quiet=quiet)
        for mid, err in skipped:
            _log(f"  match {mid}: {err}", level="error", verbose=verbose, quiet=quiet)
        return 1

    games_df = _build_games_metadata_df(matches)
    games_df = games_df[games_df["game_id"].isin(actions_by_id.keys())].reset_index(drop=True)

    _log(
        f"writing HDFStore: {len(actions_by_id)} matches, "
        f"{sum(len(df) for df in actions_by_id.values())} total actions",
        level="info",
        verbose=verbose,
        quiet=quiet,
    )

    with pd.HDFStore(str(output_path), mode="w", complib=_HDF_COMPLIB, complevel=_HDF_COMPLEVEL) as store:
        store.put("games", games_df, **_HDF_TABLE)
        for game_id, actions_df in actions_by_id.items():
            store.put(f"actions/game_{game_id}", actions_df, **_HDF_TABLE)

    _validate_output(games_df, actions_by_id, output_path, verbose=verbose, quiet=quiet)

    elapsed = time.time() - start_ts
    file_size_mb = output_path.stat().st_size / 1024 / 1024
    _log(
        f"done: {len(actions_by_id)} matches, {file_size_mb:.1f} MB HDF5, {elapsed:.0f}s",
        level="info",
        verbose=verbose,
        quiet=quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
