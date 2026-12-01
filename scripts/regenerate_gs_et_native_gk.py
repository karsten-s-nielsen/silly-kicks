"""Regenerate the committed `gs_et` ET fixture with NATIVE goalkeeper labels (TF-23b, ADR-035).

The prior committed `tests/regressions/extratime/gs_et/frames.parquet` carried no
`is_goalkeeper`/roster, so the round-trip test had to synthesize a roster. This script
re-extracts Gradient Sports **WC2022** match 10517, period 3, from the pining-for-the-data
cache as the **raw tracking-adapter input** (`x_centered`/`y_centered` + flags) carrying the
**native** `is_goalkeeper` from the roster join -- so `test_real_et_roundtrip.py` exercises the
production GK anchor and self-corrects a negated ET flag against a geometric ground truth.

Mirrors `scripts/_raw_build._build_gradientsports`'s bronze->`resolved` path (the input to `convert_to_frames`) and
flattens and de-duplicates the records with that builder's own `_gs_frame_rows` / `_dedupe_gs_frame_records`, so
each object's raw `visibility_native` / `confidence_native` flags ride along (refit 4.144.0); it does NOT call
`convert_to_frames` -- the fixture must be raw input so the test can feed it a negated flag.

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged raw provider files (``raw_provider``): the match's
``gradientsports_<match>_{metadata,roster,tracking,events}`` files (the pining cache names, extensions included),
each read whole under the dataset read gate (no network, no token). One unit, the documented match:

    python -m scripts.regenerate_gs_et_native_gk --dataset raw_provider --run-all \
        --out tests/regressions/extratime/gs_et
"""

from __future__ import annotations

import bz2
import io
import json
from collections.abc import Mapping

import pandas as pd

from scripts._raw_build import _dedupe_gs_frame_records, _gs_frame_rows, raw_role
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from silly_kicks.tracking.gradientsports import EXPECTED_INPUT_COLUMNS, add_gradientsports_player_ids

# This match's documented identity (tripwire -- fail loud if the loaded match disagrees).
_EXPECTED_MATCH_ID = 10517
_EXPECTED_HOME_TEAM_ID = 364
_PERIOD = 3


#: The raw files the regeneration reads, by role (the events file is read for its presence: the source record).
_ROLES = ("metadata", "roster", "tracking", "events")


def _match_meta(metadata: bytes) -> tuple[int, dict]:
    """``(game id, the fixture's meta row)`` from the match's GS metadata file."""
    meta = json.loads(metadata.decode("utf-8"))
    meta = meta[0] if isinstance(meta, list) else meta
    game_id = int(meta.get("id", meta.get("gameId", 0)) or 0)
    return game_id, {
        "home_team_id": int(meta["homeTeam"]["id"]),
        "away_team_id": int(meta["awayTeam"]["id"]),
        "home_start_left": bool(meta.get("homeTeamStartLeft", True)),
        "home_team_start_left_extratime": meta.get("homeTeamStartLeftExtraTime"),
    }


def _gradientsports_adapter_input(raw: Mapping[str, bytes], match_id: int) -> tuple[pd.DataFrame, dict]:
    """The match's raw GS files (bytes by role) -> the raw `convert_to_frames` input (native is_goalkeeper).

    A faithful lift of `_raw_build._build_gradientsports` up to (not including) the `convert_to_frames` call -- the
    `resolved` DataFrame is exactly the adapter input.
    """
    missing = [role for role in _ROLES if role not in raw]
    if missing:
        raise FileNotFoundError(f"match {match_id}: missing staged GS raw files {missing}")

    game_id, meta_out = _match_meta(raw["metadata"])
    home_team_id, away_team_id = meta_out["home_team_id"], meta_out["away_team_id"]

    roster_raw = json.loads(raw["roster"].decode("utf-8"))
    roster = pd.DataFrame(
        {
            "team_id": [int(r["team"]["id"]) for r in roster_raw],
            "shirt_number": [str(r["shirtNumber"]) for r in roster_raw],
            "player_id": [int(r["player"]["id"]) for r in roster_raw],
            "position_group_type": [r.get("positionGroupType") for r in roster_raw],
        }
    )

    tracking = raw["tracking"]
    text = bz2.decompress(tracking).decode("utf-8") if tracking[:2] == b"BZ" else tracking.decode("utf-8")
    frames_json = _dedupe_gs_frame_records([json.loads(line) for line in text.splitlines() if line.strip()])

    # The production builder's flattener (one place: the raw per-object flags ride along, refit 4.144.0).
    jersey_frames = pd.DataFrame(_gs_frame_rows(frames_json, game_id))
    resolved, _rep = add_gradientsports_player_ids(
        jersey_frames, roster, home_team_id=home_team_id, away_team_id=away_team_id
    )
    return resolved, meta_out


def regenerate_frames(raw: Mapping[str, bytes], match_id: int, max_frames: int) -> pd.DataFrame:
    """The fixture's frames from the match's raw GS files; every tripwire fails loud."""
    resolved, meta_out = _gradientsports_adapter_input(raw, match_id)

    # Tripwire: the loaded match must be the documented one.
    if meta_out["home_team_id"] != _EXPECTED_HOME_TEAM_ID:
        raise ValueError(
            f"home_team_id={meta_out['home_team_id']} != documented {_EXPECTED_HOME_TEAM_ID} "
            f"for match {match_id} -- wrong match loaded; aborting."
        )

    et = resolved[resolved["period_id"] == _PERIOD].copy()
    if et.empty:
        raise ValueError(f"no period-{_PERIOD} frames for match {match_id}.")

    # Cap to a small committed-fixture window (the first N distinct frame_ids).
    if max_frames and et["frame_id"].nunique() > max_frames:
        keep = sorted(et["frame_id"].unique())[:max_frames]
        et = et[et["frame_id"].isin(keep)].copy()

    # Keep exactly the tracking-adapter input columns (no extra restricted fields), in the flattener's column
    # order: iterating the EXPECTED_INPUT_COLUMNS frozenset orders them by string hash, a different file per run.
    cols = [c for c in et.columns if c in EXPECTED_INPUT_COLUMNS]
    missing = set(EXPECTED_INPUT_COLUMNS) - set(cols)
    if missing:
        raise ValueError(f"adapter input missing required columns: {sorted(missing)}")
    et = et[cols].reset_index(drop=True)

    # Native GK must be present (the whole point of the regen).
    home_gk = et[(et["team_id"] == meta_out["home_team_id"]) & (et["is_goalkeeper"]) & (~et["is_ball"])]
    if home_gk["player_id"].nunique() < 1:
        raise ValueError("no native home goalkeeper in the period-3 slice -- regen would not exercise the GK anchor.")

    return et


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _declare(params) -> dict:
    """Refuses another match at planning, BEFORE any read (the stage token reads it): the committed fixture's identity
    is referenced by the README and the round-trip test."""
    if params["match_id"] != _EXPECTED_MATCH_ID:
        raise SystemExit(
            f"refusing to regenerate gs_et from match {params['match_id']}: the committed fixture's "
            f"identity ({_EXPECTED_MATCH_ID}) is referenced by the README + test; a substitution "
            "must be a deliberate, documented decision (edit _EXPECTED_MATCH_ID + README + meta)."
        )
    return {"fixture": "gs_et", "period": _PERIOD, "home_team_id": _EXPECTED_HOME_TEAM_ID}


def _refs(ctx):
    from scripts._driver_sources import staged_raw_refs

    match_id = ctx.params["match_id"]
    refs = [
        r
        for r in staged_raw_refs(ctx.data_root, ctx.params["dataset"], provider="gradientsports")
        if r.game == str(match_id)
    ]
    if not refs:
        raise SystemExit(
            f"match {match_id} not found in the staged raw files ({ctx.params['dataset']}) -- fail loud, no fallback."
        )
    return refs


def _load_roles(*roles: str):
    """A unit loader of the match's raw files of ``roles`` (bytes by role), each read whole under the read gate."""

    def _load(ref, ctx) -> dict[str, bytes]:
        from scripts._driver_sources import dataset_dir, read_dataset_bytes

        root = dataset_dir(ctx.data_root, ctx.params["dataset"])
        by_role = {raw_role("gradientsports", f.rsplit("/", 1)[1]): f for f in ref.files}
        return {role: read_dataset_bytes(root / by_role[role]) for role in roles if role in by_role}

    return _load


def _only(results, ctx) -> pd.DataFrame:
    (key,) = results  # one unit: the documented match
    return results[key]


def _report(key, ctx) -> FileSet:
    files = {}
    for name, stage in (("frames.parquet", "frames"), ("meta.parquet", "meta")):
        buf = io.BytesIO()
        ctx.upstream(stage).to_parquet(buf, index=False)
        files[name] = buf.getvalue()
    return FileSet(files)


PIPELINE = Pipeline(
    name="regenerate_gs_et_native_gk",
    module="scripts.regenerate_gs_et_native_gk",
    params=(
        Param("dataset", str, required=True, help="the staged raw provider files (scripts/hf_jobs/datasets.toml)"),
        Param("match_id", int, _EXPECTED_MATCH_ID, help="the documented match (any other is refused)"),
        Param(
            "max_frames",
            int,
            500,
            help="Keep only the first N distinct period-3 frame_ids (committed-fixture size cap; "
            "a few hundred frames give a stable home-GK-median anchor). 0 = full period.",
        ),
    ),
    stages=(
        ItemStage(
            name="frames",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load_roles(*_ROLES),
            work=lambda raw, ctx: regenerate_frames(raw, ctx.params["match_id"], ctx.params["max_frames"]),
            reduce=_only,
            params=("match_id", "max_frames"),
            declare=_declare,
            uses_dataset=True,
        ),
        ItemStage(
            name="meta",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load_roles("metadata"),
            work=lambda raw, ctx: pd.DataFrame([_match_meta(raw["metadata"])[1]]),
            reduce=_only,
            params=("match_id",),
            declare=_declare,
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("frames", "meta"),
            params=("match_id", "max_frames"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
