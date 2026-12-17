"""The committed match of each provider that the bridge reads (ADR-145): its typed tables, and its frames."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pyarrow as pa

from silly_kicks.bridge import to_frames
from silly_kicks.ingest.dfl import read_dfl_match
from silly_kicks.ingest.gradientsports import read_gradientsports_match
from silly_kicks.ingest.skillcorner import read_skillcorner_match
from silly_kicks.ingest.statsbomb import read_statsbomb_match

_DATA = Path(__file__).parent / "datasets"
_DFL = _DATA / "sportec" / "idsse_slice"
_OPEN = _DATA / "skillcorner" / "open_1886347"
_GS = _DATA / "gradientsports" / "delivered"
_SIXTY = _DATA / "statsbomb" / "three-sixty"

FILES = {
    "dfl": {"metadata": _DFL / "info.xml", "events": _DFL / "events.xml", "tracking": _DFL / "positions.xml"},
    "skillcorner": {
        "metadata": _OPEN / "1886347_match.json",
        "events": _OPEN / "1886347_dynamic_events.csv",
        "tracking": _OPEN / "1886347_tracking_extrapolated_cut.jsonl",
    },
    "gradientsports": {
        "metadata": _GS / "gradientsports_99998_metadata.json",
        "roster": _GS / "gradientsports_99998_roster.json",
        "events": _GS / "gradientsports_99998_events.json",
        "tracking": _GS / "gradientsports_99998_tracking.jsonl.bz2",
    },
}


def _read(provider: str):
    f = FILES.get(provider, {})
    if provider == "dfl":
        return read_dfl_match(f["metadata"], f["events"], f["tracking"])
    if provider == "statsbomb":  # a slice: six events and their 360 records
        return read_statsbomb_match(
            _SIXTY / "metadata.json", _SIXTY / "events.json", three_sixty_path=_SIXTY / "frames.json"
        )
    if provider == "skillcorner":
        return read_skillcorner_match(f["metadata"], f["tracking"], events_path=f["events"])
    return read_gradientsports_match(f["metadata"], f["roster"], f["tracking"], events_path=f["events"])


PROVIDERS = tuple(FILES)


@functools.cache
def tables(provider: str) -> Mapping[str, pa.Table]:
    """The typed tables of the provider's committed match. A table is not changeable, so each caller gets the same."""
    return _read(provider).tables


def frames(provider: str) -> pd.DataFrame:
    """New frames of the provider's committed match, as ``to_frames`` gives them."""
    return to_frames(tables(provider))


def home_team_id(provider: str) -> str:
    return tables(provider)["metadata"]["home_team_id"][0].as_py()
