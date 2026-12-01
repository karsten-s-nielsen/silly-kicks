"""Synthetic inputs of the action-time check pipelines (refit 4.144.0).

`write_raw` lays out a ``raw_files`` dataset as `scripts/stage_raw_provider.py` stages it: the raw files at
``<provider>/<match>/<file>`` beside one file table per match (``shards/g/<provider>__<match>.parquet``). The
SkillCorner builders give the fields the checks read: the dynamic events (``player_possession`` rows with their
frame bounds, markers and running score), the tracking (``frame``, the ``ball_data`` struct, the ``player_data`` list)
and the match metadata.
"""

from __future__ import annotations

import importlib
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

ATR = "docs.research.action-time-repair.scripts."


def atr(name: str):
    """A check module by name (its package folder is hyphenated, so it is imported by its dotted path)."""
    return importlib.import_module(ATR + name)


def pp(
    fs: int,
    fe: int,
    *,
    period: int = 1,
    team: int = 1,
    player: int = 10,
    before: str | None = None,
    after: str | None = None,
    score: tuple[float, float] = (0, 0),
    end_type: str = "pass",
    start_type: str = "pass_reception",
) -> dict[str, Any]:
    """One ``player_possession`` row (frames on the 10 Hz SkillCorner clock)."""
    return {
        "event_type": "player_possession",
        "frame_start": fs,
        "frame_end": fe,
        "period": period,
        "team_id": team,
        "player_id": player,
        "game_interruption_before": before,
        "game_interruption_after": after,
        "team_score": score[0],
        "opponent_team_score": score[1],
        "end_type": end_type,
        "start_type": start_type,
    }


def events(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))
    for c in ("game_interruption_before", "game_interruption_after", "end_type", "start_type"):
        df[c] = df[c].astype("string")
    return df


def tracking(frames: Sequence[int], x, y, detected, players: Sequence[Sequence[Mapping[str, Any]]] | None = None):
    """A SkillCorner tracking table: ``frame``, ``ball_data`` {x, y, z, is_detected}, ``player_data`` [{...}]."""
    import pyarrow as pa

    ball = [
        {
            "x": None if xv is None else float(xv),
            "y": None if yv is None else float(yv),
            "z": 0.1,
            "is_detected": bool(d),
        }
        for xv, yv, d in zip(x, y, detected, strict=True)
    ]
    pl = players if players is not None else [[] for _ in frames]
    player_type = pa.list_(
        pa.struct([("x", pa.float64()), ("y", pa.float64()), ("player_id", pa.int64()), ("is_detected", pa.bool_())])
    )
    return pa.table(
        {
            "frame": pa.array(list(frames), pa.int64()),
            "ball_data": pa.array(ball),
            "player_data": pa.array([list(p) for p in pl], player_type),
        }
    )


def write_raw(root: pathlib.Path, matches: Mapping[tuple[str, str], Mapping[str, Any]]) -> None:
    """``{(provider, match): {suffix: content}}`` into a ``raw_files`` tree. A DataFrame becomes parquet, an arrow
    table becomes parquet, a dict becomes JSON, bytes are written as they are."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    for (provider, match), files in matches.items():
        folder = root / provider / match
        folder.mkdir(parents=True, exist_ok=True)
        names = []
        for suffix, content in files.items():
            name = f"{provider}_{match}{suffix}"
            names.append(name)
            p = folder / name
            if isinstance(content, pd.DataFrame):
                content.to_parquet(p, index=False)
            elif isinstance(content, pa.Table):
                pq.write_table(content, p)
            elif isinstance(content, dict):
                p.write_text(json.dumps(content), encoding="utf-8")
            else:
                p.write_bytes(content)
        (root / "shards" / "g").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"file": sorted(names)}).to_parquet(root / "shards" / "g" / f"{provider}__{match}.parquet")


def run(
    module: str, tmp_path: pathlib.Path, data: pathlib.Path, args: Sequence[str], env: Mapping[str, str] | None = None
) -> pathlib.Path:
    """Run a check pipeline end to end (``--run-all``) and return its output folder."""
    import os

    from tests.scripts._parity import run_serial

    out = tmp_path / "out"
    run_serial(ATR + module, tmp_path / "store", data, list(args), out, env={**os.environ, **(env or {})})
    return out


def write_stage(root: pathlib.Path, units: Mapping[str, tuple[pd.DataFrame, pd.DataFrame]], homes=None) -> None:
    """A ``flat_tc3`` stage: ``{stem: (frames, actions)}`` into ``shards/g/<stem>.parquet`` and
    ``_actions/<stem>.parquet``, plus ``home_teams.json``."""
    (root / "shards" / "g").mkdir(parents=True, exist_ok=True)
    (root / "_actions").mkdir(parents=True, exist_ok=True)
    for stem, (frames, actions) in units.items():
        frames.to_parquet(root / "shards" / "g" / f"{stem}.parquet", index=False)
        actions.to_parquet(root / "_actions" / f"{stem}.parquet", index=False)
    (root / "home_teams.json").write_text(json.dumps(homes or {}), encoding="utf-8")


#: The committed CC-BY J03WMX slices (tests/datasets/elastic_sync/j03wmx_slice, tests/datasets/sportec/idsse_slice).
ELASTIC_SLICE = pathlib.Path("tests/datasets/elastic_sync/j03wmx_slice")
IDSSE_SLICE = pathlib.Path("tests/datasets/sportec/idsse_slice")


def elastic_slice_stage(time_source: str = "elastic") -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ELASTIC oracle slice as one staged idsse match: its frames, and its actions with the columns a stage
    carries that the slice drops (``original_event_id``, ``time_source``)."""
    frames = pd.read_parquet(ELASTIC_SLICE / "frames.parquet")
    actions = pd.read_parquet(ELASTIC_SLICE / "actions.parquet")
    actions["original_event_id"] = [f"9{i:05d}" for i in range(len(actions))]
    actions["time_source"] = pd.array([time_source] * len(actions), dtype="string")
    return frames, actions


def idsse_raw(calculated: Mapping[str, int] | None = None) -> dict[str, bytes]:
    """The idsse slice's metadata and events XML; ``calculated`` sets ``CalculatedFrame`` on those event ids."""
    events_xml = (IDSSE_SLICE / "events.xml").read_text(encoding="utf-8")
    for event_id, frame in (calculated or {}).items():
        events_xml = events_xml.replace(f'EventId="{event_id}"', f'EventId="{event_id}" CalculatedFrame="{frame}"', 1)
    return {"_metadata.xml": (IDSSE_SLICE / "info.xml").read_bytes(), "_events.xml": events_xml.encode("utf-8")}


def frames(
    frame_ids: Sequence[int] | np.ndarray,
    ball_x,
    ball_y,
    players: Mapping[int, tuple[int, Any, Any]] | None = None,
    *,
    period: int = 1,
    fps: float = 10.0,
    t0_frame: int | None = None,
    provider: str = "skillcorner",
) -> pd.DataFrame:
    """Synthetic staged frames (`TRACKING_FRAMES_COLUMNS`, their dtypes): one ball row per frame and, per player
    ``{player_id: (team_id, xs, ys)}``, one row per frame. Time is ``(frame - t0_frame) / fps``."""
    from silly_kicks.tracking.schema import TRACKING_FRAMES_COLUMNS

    f = np.asarray(frame_ids, dtype="int64")
    t = (f - (f[0] if t0_frame is None else t0_frame)) / fps
    parts = [pd.DataFrame({"frame_id": f, "time_seconds": t, "x": ball_x, "y": ball_y, "is_ball": True,
                           "player_id": pd.NA, "team_id": None})]  # fmt: skip
    for pid, (team, xs, ys) in (players or {}).items():
        parts.append(pd.DataFrame({"frame_id": f, "time_seconds": t, "x": xs, "y": ys, "is_ball": False,
                                   "player_id": pid, "team_id": str(team)}))  # fmt: skip
    df = pd.concat(parts, ignore_index=True)
    df["game_id"], df["period_id"], df["frame_rate"] = 1, period, fps
    df["is_goalkeeper"], df["z"], df["speed"] = False, 0.1, 0.0
    df["speed_source"], df["ball_state"], df["team_attacking_direction"] = "derived", "alive", "ltr"
    df["visibility"], df["source_provider"], df["is_goalkeeper_source"] = "visible", provider, "provider"
    df["z_source"], df["detection_confidence"] = "measured", "high"
    df = df.sort_values(["frame_id", "is_ball"], kind="mergesort").reset_index(drop=True)
    return df[list(TRACKING_FRAMES_COLUMNS)].astype(TRACKING_FRAMES_COLUMNS)
