"""Shared inputs for the id tests: the id gate's real SPADL fixture (two WC2018 matches) and the ways a caller
spells or blanks an id (ADR-019)."""

from __future__ import annotations

import pandas as pd

from tests.id_gate._inputs import _wc


def _actions() -> pd.DataFrame:
    return _wc()[0].copy()


def _two_spelled(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Every second row of the first id spelled as text (7582 and "7582"): one id, two spellings (ADR-019)."""
    out = df.copy()
    s = out[col].astype(object)
    first = s.dropna().iloc[0]
    hit = [i for i, v in enumerate(s) if v == first][1::2]
    s.iloc[hit] = str(first)
    out[col] = s
    return out


def _key(v) -> str | None:
    """One text key per id, whatever its spelling (7582, 7582.0 and "7582" give "7582")."""
    if pd.isna(v):
        return None
    s = str(v)
    return s[:-2] if s.endswith(".0") else s


def _as_text(df: pd.DataFrame, cols=("game_id", "team_id")) -> pd.DataFrame:
    out = df.reset_index(drop=True).copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].map(_key)
    return out


def _same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(_as_text(a), _as_text(b), check_dtype=False)
