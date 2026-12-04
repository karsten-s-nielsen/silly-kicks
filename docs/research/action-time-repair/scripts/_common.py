"""Shared reads and report shape of the action-time acceptance and check pipelines (refit 4.144.0).

Each check runs on HF as an ADR-128 pipeline and reads its staged datasets through the dataset read gate only
(`scripts._driver_sources`): a stage (``flat_tc3``: frames, actions, home teams) and, where a check reads fields that
conversion drops, the private ``raw_provider`` dataset of raw provider files (``raw_files``). Each check writes one
FileSet: ``<name>.out`` (its printed lines, the form of the stage of record's acceptance outputs) and ``<name>.json``
(the values those lines carry), so two runs compare value by value. The checks are evidence, not library code.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

#: The four SkillCorner restart kinds of the game-interruption markers (``<kind>_for`` / ``<kind>_against``).
RESTART_KINDS = ("corner", "free_kick", "goal_kick", "throw_in")
#: The SkillCorner tracking clock: 10 frames per second.
SC_FPS = 10.0


# ---- refs -----------------------------------------------------------------------------------------------------------


def raw_refs(
    ctx, *, param: str, provider: str, suffixes: Sequence[str] = (), require: str | Sequence[str] = ()
) -> list:
    """The ``raw_provider`` units of one provider; ``suffixes`` keeps only the files the stage reads, so a download
    job fetches only those; ``require`` drops a match without a file of each of those suffixes (not a unit)."""
    from scripts._driver_sources import staged_raw_refs

    refs = staged_raw_refs(ctx.data_root, ctx.params[param], provider=provider)
    if suffixes:
        keep = tuple(suffixes)
        refs = [dataclasses.replace(r, files=tuple(f for f in r.files if f.endswith(keep))) for r in refs]
    needed = (require,) if isinstance(require, str) else tuple(require)
    refs = [r for r in refs if all(any(f.endswith(s) for f in r.files) for s in needed)]
    return refs


def stage_refs(ctx, *, param: str = "dataset", providers: Iterable[str] | None = None) -> list:
    """The units (matches) of a ``flat_tc3`` stage, optionally of the given providers only."""
    from scripts._driver_sources import staged_flat_refs

    want = set(providers) if providers is not None else None
    return [r for r in staged_flat_refs(ctx.data_root, ctx.params[param]) if want is None or r.provider in want]


def dataset_path(ctx, rel: str, *, param: str):
    from scripts._driver_sources import dataset_dir

    return dataset_dir(ctx.data_root, ctx.params[param]) / rel


def raw_file(ctx, ref, suffix: str, *, param: str):
    """The path of ``ref``'s one raw file ending in ``suffix``, or None when the match has none."""
    names = [f for f in ref.files if f.endswith(suffix)]
    return dataset_path(ctx, names[0], param=param) if names else None


# ---- raw SkillCorner reads ------------------------------------------------------------------------------------------


def sc_events(ctx, ref, columns: Sequence[str], *, param: str) -> pd.DataFrame | None:
    """The SkillCorner dynamic events of ``ref`` (``*_events.parquet``), ``columns`` only; None without the file."""
    from scripts._driver_sources import read_dataset_table

    p = raw_file(ctx, ref, "_events.parquet", param=param)
    return None if p is None else read_dataset_table(p, columns=columns).to_pandas()


def sc_metadata(ctx, ref, *, param: str) -> dict | None:
    """The SkillCorner match metadata of ``ref`` (``*_metadata.json``); None without the file."""
    from scripts._driver_sources import read_dataset_bytes

    p = raw_file(ctx, ref, "_metadata.json", param=param)
    return None if p is None else json.loads(read_dataset_bytes(p))


def sc_tracking(ctx, ref, columns: Sequence[str], *, param: str):
    """The SkillCorner tracking table of ``ref`` (``*_tracking.parquet``, arrow), ``columns`` only; None without it."""
    from scripts._driver_sources import read_dataset_table

    p = raw_file(ctx, ref, "_tracking.parquet", param=param)
    return None if p is None else read_dataset_table(p, columns=columns)


def ball_arrays(table, *, offset: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, ...]:
    """``(frame, x, y, detected)`` of a SkillCorner tracking table's ``ball_data``: a missing coordinate is NaN, and a
    frame is detected only when the provider says so and its x is known. ``offset`` shifts the centred pitch."""
    import pyarrow.compute as pc

    ball = table["ball_data"].combine_chunks()
    frame = np.asarray(table["frame"].to_numpy(), dtype="int64")
    x = np.asarray(pc.cast(ball.field("x"), "float64").to_numpy(zero_copy_only=False), dtype=float) + offset[0]
    y = np.asarray(pc.cast(ball.field("y"), "float64").to_numpy(zero_copy_only=False), dtype=float) + offset[1]
    seen = np.asarray(pc.fill_null(ball.field("is_detected"), False).to_numpy(zero_copy_only=False), dtype=bool)
    return frame, x, y, seen & ~np.isnan(x)


def possessions(events: pd.DataFrame, *, require_frames: bool = True) -> pd.DataFrame:
    """The ``player_possession`` rows in frame order (a stable sort), renumbered from 0; with ``require_frames``
    (the default) only the rows with both frame bounds."""
    keep = events["event_type"] == "player_possession"
    if require_frames:
        keep &= events["frame_start"].notna() & events["frame_end"].notna()
    return events[keep].sort_values("frame_start", kind="mergesort").reset_index(drop=True)


def gi_kind(value: Any) -> tuple[str, str]:
    """``(kind, side)`` of a game-interruption marker: ``"corner_for"`` -> ``("corner", "for")``; a value without a
    ``_for`` / ``_against`` side, or a missing value, gives ``("", "")``."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return ("", "")
    kind, _, side = str(value).rpartition("_")
    return (kind, side) if side in ("for", "against") and kind else ("", "")


# ---- the on-ball families and the release yardstick (elastic_check, acc_a6_12, release_check) ----------------------

#: The on-ball families of the checks, by SPADL type id.
FAM = {0: "pass", 1: "cross", 2: "throw_in", 3: "freekick", 4: "freekick", 5: "corner", 6: "corner", 11: "shot",
       12: "shot", 13: "shot", 18: "clearance", 22: "goalkick"}  # fmt: skip


def id_key(series: pd.Series) -> pd.Series:
    """A player id as a join token: a numeric id rounded to its integer string, any other id as its string."""
    if series.dtype.kind in "iuf" or str(series.dtype) in ("Int64", "Float64"):
        return series.astype("Float64").round().astype("Int64").astype(str)
    return series.astype(str)


def nearest(times: np.ndarray, t: float, span: float = 4.0) -> float:
    """The offset of the time in ``times`` nearest ``t`` within ``span``; NaN when none."""
    w = times[(times >= t - span) & (times <= t + span)] if len(times) else times
    return float(w[np.argmin(np.abs(w - t))] - t) if len(w) else np.nan


def release_yardstick(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """The release yardstick of each action (``actions`` carries ``pid_key``): within 4 s of its time, the frames where
    the ball is within 2 m of the actor and leaves (the next frame is not within 2 m, and within 1 s it is more than 3 m
    away); ``yard_off`` is the nearest such release minus the action time. One row per action, in period order:
    ``action_id, period_id, t, yard_off, yard_state`` (``ok``, ``no_release``, ``no_ball`` (fewer than 5 ball frames in
    the window), ``no_player`` (no time or no track) or ``no_ball_period`` (fewer than 50 ball frames))."""
    f = frames[frames["x"].notna()]
    is_ball = f["is_ball"].astype(bool)
    ball = f[is_ball].sort_values(["period_id", "time_seconds"])
    players = f[~is_ball].copy()
    players["pid_key"] = id_key(players["player_id"])
    out = []
    for period, act in actions.groupby("period_id"):
        bp = ball[ball["period_id"] == period]
        tb = bp["time_seconds"].to_numpy(dtype=float)
        rows = zip(act["action_id"], act["time_seconds"].to_numpy(dtype=float), act["pid_key"], strict=True)
        if len(tb) < 50:
            out += [(aid, period, ts, np.nan, "no_ball_period") for aid, ts, _pid in rows]
            continue
        bx, by = bp["x"].to_numpy(dtype=float), bp["y"].to_numpy(dtype=float)
        m = max(1, round(1.0 / float(np.median(np.diff(tb)))))
        in_period = players[players["period_id"] == period].sort_values("time_seconds")
        tracks = {
            pid: (g["time_seconds"].to_numpy(dtype=float), g["x"].to_numpy(dtype=float), g["y"].to_numpy(dtype=float))
            for pid, g in in_period.groupby("pid_key", sort=False)
        }
        for aid, ts, pid in rows:
            if np.isnan(ts) or pid not in tracks:
                out.append((aid, period, ts, np.nan, "no_player"))
                continue
            tm, px, py = tracks[pid]
            lo, hi = np.searchsorted(tb, ts - 4.0), np.searchsorted(tb, ts + 4.0)
            if hi - lo < 5:
                out.append((aid, period, ts, np.nan, "no_ball"))
                continue
            tt = tb[lo:hi]
            j = np.clip(np.searchsorted(tm, tt), 0, len(tm) - 1)
            dist = np.hypot(bx[lo:hi] - px[j], by[lo:hi] - py[j])
            dist[np.abs(tm[j] - tt) >= 0.11] = np.nan
            near = dist <= 2.0
            rel = [
                tt[i]
                for i in np.flatnonzero(near)
                if len(nxt := dist[i + 1 : i + 1 + m])
                and not near[i + 1]
                and np.nanmax(np.where(np.isnan(nxt), -1.0, nxt)) > 3.0
            ]
            if not rel:
                out.append((aid, period, ts, np.nan, "no_release"))
                continue
            r = np.asarray(rel)
            out.append((aid, period, ts, float(r[np.argmin(np.abs(r - ts))] - ts), "ok"))
    return pd.DataFrame(out, columns=["action_id", "period_id", "t", "yard_off", "yard_state"])


# ---- report ---------------------------------------------------------------------------------------------------------


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if v is pd.NA or v is pd.NaT:
        return None
    raise TypeError(f"not JSON-serializable: {type(v).__name__}")


def report(name: str, lines: Sequence[str], values: Mapping[str, Any], tables: Mapping[str, pd.DataFrame] = ()):
    """The check's FileSet: ``<name>.out`` (the printed lines), ``<name>.json`` (the values) and each named table."""
    import io

    from scripts._stages import FileSet

    files = {
        f"{name}.out": ("\n".join(lines) + "\n").encode("utf-8"),
        f"{name}.json": (json.dumps(dict(values), indent=2, sort_keys=True, default=_jsonable) + "\n").encode("utf-8"),
    }
    for fname, table in dict(tables).items():
        buf = io.BytesIO()
        table.to_parquet(buf, index=False)
        files[fname] = buf.getvalue()
    return FileSet(files)


def concat_rows(results: Mapping[str, Any], ctx=None) -> pd.DataFrame:
    """The sorted-key reduce (ADR-128) of per-match row tables; an empty table when no match gave a row."""
    from scripts._stages import combine_frames

    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]
    return combine_frames(parts, ids=("game_id", "team_id", "player_id")) if parts else pd.DataFrame()


def q(series: pd.Series, levels: Sequence[float], ndigits: int = 1) -> list[float]:
    """Rounded quantiles (NaN for each level when empty), the form the printed lines use."""
    s = pd.Series(series, dtype=float).dropna()
    if s.empty:
        return [float("nan")] * len(levels)
    return [round(float(v), ndigits) for v in s.quantile(list(levels))]


_RAW_INDEX: dict[tuple[str, str, str], dict[str, Any]] = {}


def raw_index(ctx, *, param: str, provider: str) -> dict[str, Any]:
    """``{match: raw ref}`` of one provider of the raw dataset named by ``param`` (built once per process): a stage
    unit that reads the raw files of its own match as an extra dataset looks its files up here."""
    from scripts._driver_sources import staged_raw_refs

    key = (str(ctx.data_root), str(ctx.params[param]), provider)
    if key not in _RAW_INDEX:
        _RAW_INDEX[key] = {r.game: r for r in staged_raw_refs(ctx.data_root, ctx.params[param], provider=provider)}
    return _RAW_INDEX[key]


_CAMPAIGN_TABLES: dict[str, pd.DataFrame] = {}


def campaign_table(suffix: str) -> pd.DataFrame:
    """The one declared campaign input whose path ends in ``suffix`` (the output table of an earlier check's run,
    ``[[jobs.campaign_inputs]]``), read under the read gate with its sha256 checked; read once per process."""
    if suffix not in _CAMPAIGN_TABLES:
        from scripts._driver_sources import declared_campaign_inputs, read_campaign_artifact

        hits = [d for d in declared_campaign_inputs() if str(d["path"]).endswith(suffix)]
        if len(hits) != 1:
            raise ValueError(
                f"the job declares {len(hits)} campaign inputs named {suffix}; it must declare exactly one"
            )
        d = hits[0]
        _CAMPAIGN_TABLES[suffix] = pd.read_parquet(read_campaign_artifact(d["run_key"], d["path"], sha256=d["sha256"]))
    return _CAMPAIGN_TABLES[suffix]


_UNIT_INDEX: dict[tuple[str, str], dict[tuple[str, str], Any]] = {}


def unit_index(ctx, *, param: str) -> dict[tuple[str, str], Any]:
    """``{(provider, match): ref}`` of the flat dataset named by ``param`` (built once per process): a unit of one
    dataset that reads the same match of another dataset as an extra dataset looks its files up here."""
    from scripts._driver_sources import staged_flat_refs

    key = (str(ctx.data_root), str(ctx.params[param]))
    if key not in _UNIT_INDEX:
        _UNIT_INDEX[key] = {r.key: r for r in staged_flat_refs(ctx.data_root, ctx.params[param])}
    return _UNIT_INDEX[key]


def sc_events_any(ctx, ref, columns: Sequence[str], *, param: str) -> pd.DataFrame | None:
    """The SkillCorner dynamic events of ``ref``: the parquet when the match has one, else the open-data CSV (the
    loader's reader order); ``columns`` only; None without either file."""
    import io

    from scripts._driver_sources import read_dataset_bytes

    events = sc_events(ctx, ref, columns, param=param)
    if events is not None:
        return events
    p = raw_file(ctx, ref, "_dynamic_events.csv", param=param)
    if p is None:
        return None
    return pd.read_csv(io.BytesIO(read_dataset_bytes(p)), usecols=lambda c: c in set(columns), low_memory=False)
