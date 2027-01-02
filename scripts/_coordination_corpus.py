"""The tables of one match, and the way that they are stored (spec 8.3).

``match_tables`` builds the long table of all families for one match, and ``split_tables`` cuts it by table.
``store_tables`` and :class:`StoredTables` carry the tables of each match through the store of the pipeline, so that a
reduce holds one table at a time (ADR-112).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Literal

import pandas as pd

from scripts._parquet_bytes import frame_from_parquet_bytes
from silly_kicks.coordination import (
    COORD_WINDOW_COLUMNS,
    COORDINATION_CLUSTER_PLAYER_COLUMNS,
    COORDINATION_CLUSTER_TEAM_COLUMNS,
    COORDINATION_PAIR_COLUMNS,
    COORDINATION_PAIR_PHASE_COLUMNS,
    COORDINATION_RSI_COLUMNS,
    COORDINATION_SPECTRAL_COLUMNS,
    COORDINATION_TEAM_SYNC_COLUMNS,
    CoordinationParams,
    build_coordination_signals,
    period_windows,
    possession_windows_from_actions,
    possession_windows_from_frames,
    rsi_switch_times,
    score_coordination_signals,
)

#: The providers of the coordination studies. The list ``coordination`` of datasets.lock.json names their matches.
TF58_PROVIDERS = ("skillcorner", "gradientsports", "idsse")

#: The CoordinationResult tables of a match, in a fixed order. ``windows`` is carried so the
#: possession-terminal / period columns are available to the D3 hypothesis reducers (H3/H5) at reduce time.
RESULT_TABLES = ("windows", "pair", "pair_phase", "spectral", "cluster_team", "cluster_player", "team_sync", "rsi")

#: The leading tags every block of a long ``match_tables`` frame carries.
LEAD_COLUMNS = ("provider", "match_id", "variant", "table")
#: The H7 switch-event blocks' own columns (``rsi_switch_times`` / ``possession_change_times``).
RSI_SWITCH_COLUMNS = ("game_id", "period_id", "axis", "time")
POSSESSION_CHANGE_COLUMNS = ("game_id", "period_id", "time")
#: Each table of a long ``match_tables`` frame and its OWN columns -- the schema it was melted from.
TABLE_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "windows": tuple(COORD_WINDOW_COLUMNS),
    "pair": tuple(COORDINATION_PAIR_COLUMNS),
    "pair_phase": tuple(COORDINATION_PAIR_PHASE_COLUMNS),
    "spectral": tuple(COORDINATION_SPECTRAL_COLUMNS),
    "cluster_team": tuple(COORDINATION_CLUSTER_TEAM_COLUMNS),
    "cluster_player": tuple(COORDINATION_CLUSTER_PLAYER_COLUMNS),
    "team_sync": tuple(COORDINATION_TEAM_SYNC_COLUMNS),
    "rsi": tuple(COORDINATION_RSI_COLUMNS),
    "rsi_switch_times": RSI_SWITCH_COLUMNS,
    "possession_changes": POSSESSION_CHANGE_COLUMNS,
}


def split_tables(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """A long ``match_tables`` frame split into per-``table`` frames, each carrying ONLY the lead tags and its own
    schema's columns (:data:`TABLE_COLUMNS`).

    The long frame is an outer union: every table's rows carry every other table's columns as NaN. A reducer that
    merged or filtered on such a foreign column met the windows' ``attacking_team_id`` twice (a ``KeyError`` in
    H3/H5) or read a pair slice through spectral's all-NaN ``team_id`` (empty reliability samples) -- review A-03.
    An unknown table is refused: a reducer must never guess another table's columns.
    """
    if not len(frame) or "table" not in frame.columns:
        return {}
    out: dict[str, pd.DataFrame] = {}
    for table in pd.unique(frame["table"]):
        own = TABLE_COLUMNS.get(str(table))
        if own is None:
            raise ValueError(f"unknown table {table!r} in a match_tables frame (known: {sorted(TABLE_COLUMNS)})")
        keep = [c for c in (*LEAD_COLUMNS, *own) if c in frame.columns]
        out[str(table)] = pd.DataFrame(frame.loc[frame["table"] == table, keep]).reset_index(drop=True)
    return out


def store_tables(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The tables of one match as the result of a unit: one row for each table, with its name and the table as one
    parquet file. A reduce holds the results of all matches at one time, and as frames they fit no job (ADR-112)."""
    return pd.DataFrame({"table": list(tables), "data": [t.to_parquet(index=False) for t in tables.values()]})


class StoredTables(Mapping[str, pd.DataFrame]):
    """The tables of many matches by name, from the results of a stage (:func:`store_tables`), the matches in the order
    of their keys. A table is read when a reader asks for it, and only the last one is held."""

    def __init__(self, units: Mapping[str, pd.DataFrame]) -> None:
        self._files: dict[str, list[bytes]] = {}
        for key in sorted(units):
            for table, data in units[key].itertuples(index=False):
                self._files.setdefault(table, []).append(data)
        self._held: dict[str, pd.DataFrame] = {}

    def __getitem__(self, table: str) -> pd.DataFrame:
        if table not in self._held:
            files = self._files[table]
            self._held.clear()  # before the read, so that two tables are never held
            self._held[table] = concat_categorical(frame_from_parquet_bytes(data) for data in files)
        return self._held[table]

    def __iter__(self) -> Iterator[str]:
        return iter(self._files)

    def __len__(self) -> int:
        return len(self._files)


def by_provider(units: Mapping[str, pd.DataFrame]) -> dict[str, StoredTables]:
    """:class:`StoredTables` of each provider; a unit key is ``<provider>__<match>``."""
    names = sorted({key.partition("__")[0] for key in units})
    return {name: StoredTables({k: u for k, u in units.items() if k.partition("__")[0] == name}) for name in names}


def concat_categorical(parts: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """The parts as one frame, each text column with ONE sorted set of categories, so that a sort and a ``groupby`` keep
    the order of the text (ADR-112). A part is made categorical before the next one is read, so the text of all parts is
    never held."""
    frames: list[pd.DataFrame] = []
    names: dict[str, set[str]] = {}
    for part in parts:
        text = [c for c in part.columns if pd.api.types.infer_dtype(part[c], skipna=True) == "string"]
        for c in text:
            names.setdefault(c, set()).update(part[c].dropna().unique())
        frames.append(part.astype(dict.fromkeys(text, "category")))
    kinds = {c: pd.CategoricalDtype(sorted(v)) for c, v in names.items()}
    frames = [f.astype({c: kind for c, kind in kinds.items() if c in f.columns}) for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def params_token(providers, params_for: Callable[[str], CoordinationParams] = CoordinationParams.for_provider) -> str:
    """A digest of the per-provider :class:`CoordinationParams` a pass computes with -- in its ``token_inputs`` so a
    parameter change re-runs the shards (M-4: a token carries the VALUES the work consumes, not only their source)."""
    blob = {
        str(p): {
            f.name: (dict(v) if isinstance(v, Mapping) else v)
            for f in dataclasses.fields(params)
            if f.compare
            for v in (getattr(params, f.name),)
        }
        for p in sorted(providers)
        for params in (params_for(p),)
    }
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def build_windows(frames: pd.DataFrame, actions: pd.DataFrame | None, params: CoordinationParams) -> pd.DataFrame:
    """Period windows plus possession windows (from events when present, else frames) -- built ONCE (spec 8.3)."""
    built = [period_windows(frames)]
    if actions is not None and len(actions):
        built.append(possession_windows_from_actions(actions, frames, n_phases=params.n_phases))
    else:
        built.append(possession_windows_from_frames(frames, n_phases=params.n_phases, params=params))
    return pd.concat(built, ignore_index=True)


def match_tables(
    loaded,
    params: CoordinationParams,
    *,
    n_surrogates: int,
    stoppage_evidence: Literal["auto", "ball_state", "events", "none"] = "auto",
    detection: Literal["auto", "detection_aware", "fully_observed"] = "auto",
    include_switch_events: bool = False,
) -> pd.DataFrame:
    """One match's coordination metric tables as a long, JSON-able frame (spec 8.3).

    Builds the windows and the filtered/resampled/oriented signals ONCE, then runs all seven families with ``params``
    and ``n_surrogates``. The result has ``provider``, ``match_id``, ``variant`` (``base``) and ``table`` leading
    columns, then that table's own columns; rows from tables with different schemas coexist with NaN-filled absent
    columns (outer union).

    ``include_switch_events`` adds the tables ``rsi_switch_times`` and ``possession_changes``: the RSI sign-switch times
    and the attacking-team-change times that H7 reads, so that a reducer never needs the raw signals (spec 8.5).
    """
    frames = loaded.frames
    if frames is None or not len(frames):
        raise ValueError(f"match_tables needs tracking frames; {loaded.provider}/{loaded.match_id} has none")
    base = dataclasses.replace(params, n_surrogates=n_surrogates)
    windows = build_windows(frames, loaded.actions, base)
    signals = build_coordination_signals(
        frames,
        windows=windows,
        params=base,
        actions=loaded.actions,
        stoppage_evidence=stoppage_evidence,
        detection=detection,
    )
    parts = [_melt_result(score_coordination_signals(signals), loaded.provider, loaded.match_id, "base")]
    if include_switch_events:
        changes = possession_change_times(windows)
        parts.append(_switch_event_blocks(signals, changes, loaded.provider, loaded.match_id, "base"))
    return pd.concat(parts, ignore_index=True)


def possession_change_times(windows: pd.DataFrame) -> pd.DataFrame:
    """Per (game, period), the start times of possession windows where the attacking team changes (H7, spec 8.5)."""
    poss = windows[windows["window_kind"] == "possession"].sort_values(["game_id", "period_id", "start_time_s"])
    rows: list[dict[str, object]] = []
    for _key, g in poss.groupby(["game_id", "period_id"], sort=True, observed=True):
        att = g["attacking_team_id"].to_numpy()
        times = g["start_time_s"].to_numpy(dtype=float)
        game = g["game_id"].iloc[0]
        period = int(g["period_id"].iloc[0])
        for i in range(1, len(att)):
            if not pd.isna(att[i]) and not pd.isna(att[i - 1]) and att[i] != att[i - 1]:
                rows.append({"game_id": game, "period_id": period, "time": float(times[i])})
    return pd.DataFrame(rows, columns=list(POSSESSION_CHANGE_COLUMNS))


def _switch_event_blocks(
    vsignals, changes: pd.DataFrame | None, provider: object, match_id: object, variant: str
) -> pd.DataFrame:
    """The ``rsi_switch_times`` + ``possession_changes`` melted blocks for one variant (H7 inputs)."""

    def _tag(block: pd.DataFrame, table: str) -> pd.DataFrame:
        n = len(block)
        lead = pd.DataFrame(
            {"provider": [provider] * n, "match_id": [match_id] * n, "variant": [variant] * n, "table": [table] * n}
        )
        return pd.concat([lead, block.reset_index(drop=True)], axis=1)

    switches = _tag(rsi_switch_times(vsignals), "rsi_switch_times")
    poss = _tag(
        changes if changes is not None else pd.DataFrame(columns=["game_id", "period_id", "time"]),
        "possession_changes",
    )
    return pd.concat([switches, poss], ignore_index=True)


def _melt_result(result, provider: object, match_id: object, variant: str) -> pd.DataFrame:
    """Stack a CoordinationResult's tables into one long frame, tagged (provider, match_id, variant, table)."""
    parts: list[pd.DataFrame] = []
    for table in RESULT_TABLES:
        tbl = getattr(result, table)
        if tbl is None or not len(tbl):
            continue
        block = tbl.copy()
        block.insert(0, "table", table)
        block.insert(0, "variant", variant)
        block.insert(0, "match_id", match_id)
        block.insert(0, "provider", provider)
        parts.append(block)
    if not parts:
        out = _empty_long_frame()
        out["match_id"] = pd.Series([match_id] * 0)
        return out
    return pd.concat(parts, ignore_index=True)


def _empty_long_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["provider", "match_id", "variant", "table"])
