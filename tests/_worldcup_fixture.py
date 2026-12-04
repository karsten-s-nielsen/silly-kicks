"""The WorldCup-2018 SPADL fixture as two parquet files, read like the HDFStore it replaces.

`scripts/build_worldcup_fixture.py` writes ``games.parquet`` (one row per match) and ``actions.parquet`` (every
match's SPADL actions, in game-id order, each match in its own action order). Parquet replaced the HDF5 store
(owner ruling 2026-11-23): the converter emits nullable ``boolean`` columns that HDF5 cannot hold. This view gives
the reads the fixture's tests make on the store, so they stay as written: ``fx["games"]``,
``fx["actions/game_<id>"]`` (with or without the leading slash), ``fx.get(key)`` and ``fx.keys()``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from silly_kicks._frame_index import group_rows

_ACTIONS_KEY = re.compile(r"/actions/game_(\d+)")


def _store_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    """The store's text dtype: pandas 3 reads a parquet text column as ``str``; the converter and HDF5 give
    ``object``. A nullable ``string`` column (``pd.NA``) keeps its dtype."""
    text = []
    for c in frame.columns:
        dt = frame[c].dtype
        if isinstance(dt, pd.StringDtype) and dt.na_value is not pd.NA:
            text.append(c)
    return frame.astype(dict.fromkeys(text, object)) if text else frame


class WorldCupFixture:
    """A read-only view of the fixture folder ``root``. Every read returns a copy, so a test cannot change it."""

    def __init__(self, root: str | Path) -> None:
        root = Path(root)
        self._games = _store_dtypes(pd.read_parquet(root / "games.parquet"))
        self._actions = _store_dtypes(pd.read_parquet(root / "actions.parquet"))
        self._by_game = group_rows(self._actions, "game_id")  # one O(1) lookup per match (ADR-068)
        self._ids = {int(g) for g in self._games["game_id"]}

    def keys(self) -> list[str]:
        """``/games`` first, then one key per match in game-id order: the order the HDFStore listed them."""
        return ["/games", *(f"/actions/game_{g}" for g in sorted(self._ids))]

    def __getitem__(self, key: str) -> pd.DataFrame:
        k = "/" + key.lstrip("/")
        if k == "/games":
            return self._games.copy()
        m = _ACTIONS_KEY.fullmatch(k)
        if m is None or int(m.group(1)) not in self._ids:
            raise KeyError(f"No object named {key} in the WorldCup-2018 fixture")
        return self._by_game.get(int(m.group(1))).reset_index(drop=True)

    def get(self, key: str) -> pd.DataFrame:
        """``HDFStore.get``: the same read as ``[key]``."""
        return self[key]
