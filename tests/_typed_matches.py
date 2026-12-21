"""The committed match of each provider that the bridge reads (ADR-145): its typed tables, and its frames; and the
committed match of a provider with a false ``on_pitch`` mark (ADR-148)."""

from __future__ import annotations

import copy
import functools
import types
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa

from silly_kicks.bridge import to_frames
from silly_kicks.id_compat import canonical_id_series, ids_match
from silly_kicks.ingest.dfl import read_dfl_match
from silly_kicks.ingest.gradientsports import read_gradientsports_match
from silly_kicks.ingest.skillcorner import read_skillcorner_match
from silly_kicks.ingest.skillcorner._map import map_match
from silly_kicks.ingest.skillcorner._read import read_events, read_match, read_tracking
from silly_kicks.ingest.statsbomb import read_statsbomb_match

_DATA = Path(__file__).parent / "datasets"
_DFL = _DATA / "sportec" / "idsse_slice"
_OPEN = _DATA / "skillcorner" / "open_1886347"
_GS = _DATA / "gradientsports" / "delivered"
_GS_SUB = _DATA / "gradientsports" / "delivered_substitution"
_DFL_SUB = _DATA / "sportec" / "idsse_substitution"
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

#: The files of the committed match of a provider in which a player is in the tracking after going off, so the
#: reader marks rows of that player false (ADR-148). The roles are those of ``FILES``. SkillCorner has no such file:
#: its match is built (``SC_OFF_PLAYER``).
FALSE_MARK_FILES = {
    "dfl": {
        "metadata": _DFL_SUB / "info.xml",
        "events": _DFL_SUB / "events.xml",
        "tracking": _DFL_SUB / "positions.xml",
    },
    "gradientsports": {
        "metadata": _GS_SUB / "gradientsports_99997_metadata.json",
        "roster": _GS_SUB / "gradientsports_99997_roster.json",
        "events": _GS_SUB / "gradientsports_99997_events.json",
        "tracking": _GS_SUB / "gradientsports_99997_tracking.jsonl.bz2",
    },
}


#: The built SkillCorner match with a false mark: the committed open match 1886347, where the match file has player
#: ``SC_OFF_PLAYER`` go off at frame ``SC_OFF_FRAME`` of period 2 (``playing_time.by_period``). His frames after it stay
#: in the tracking, so the reader marks them false. No open SkillCorner match has a false mark (R0.2 step 1).
SC_OFF_PLAYER, SC_OFF_FRAME = 133498, 30000


def _skillcorner_with_false_mark():
    f = FILES["skillcorner"]
    meta: dict[str, Any] = copy.deepcopy(dict(read_match(f["metadata"])))
    (player,) = (p for p in meta["players"] if p["id"] == SC_OFF_PLAYER)
    (second,) = (e for e in player["playing_time"]["by_period"] if e["name"] == "period_2")
    second["end_frame"] = SC_OFF_FRAME
    return map_match(meta, read_tracking(f["tracking"]), read_events(f["events"]))


def _read(provider: str, f: Mapping[str, Path]):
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
    return _read(provider, FILES.get(provider, {})).tables


@functools.cache
def typed_match_with_false_mark(provider: str) -> Mapping[str, pa.Table]:
    """The typed tables of the provider's committed match with a false ``on_pitch`` mark (``FALSE_MARK_FILES``; for
    SkillCorner the built match of ``SC_OFF_PLAYER``)."""
    if provider == "skillcorner":
        return _skillcorner_with_false_mark().tables
    return _read(provider, FALSE_MARK_FILES[provider]).tables


#: The player of the committed DFL slice whose mark the built DFL input sets false. ELASTIC aligns actions near that
#: player, so the seam moves times there; on the DFL substitution cut ELASTIC aligns no action.
DFL_OFF_PLAYER = "DFL-OBJ-0027KL"


@functools.cache
def dfl_slice_with_false_mark() -> Mapping[str, pa.Table]:
    """The typed tables of the committed DFL slice, with ``on_pitch`` false on each row of ``DFL_OFF_PLAYER``."""
    marked = dict(tables("dfl"))
    track = marked["tracking"]
    his = ids_match(pd.Series(track["player_id"].to_pylist(), dtype=object), DFL_OFF_PLAYER).to_numpy()
    mark = pa.array([False if h else m for h, m in zip(his, track["on_pitch"].to_pylist(), strict=True)], pa.bool_())
    marked["tracking"] = track.set_column(track.schema.get_field_index("on_pitch"), "on_pitch", mark)
    return types.MappingProxyType(marked)


def by_event(actions: pd.DataFrame, column: str) -> set[tuple[str, object]]:
    """The value of ``column`` of each action, keyed by its event, in no order (a time step can change the order)."""
    return set(zip(canonical_id_series(actions["original_event_id"]), actions[column], strict=True))


def frames(provider: str) -> pd.DataFrame:
    """New frames of the provider's committed match, as ``to_frames`` gives them."""
    return to_frames(tables(provider))


def dfl_events_with_final_whistle(folder: Path, seconds_after_kickoff: float) -> Path:
    """The DFL slice's events with a first-half ``FinalWhistle`` added (the 30 s cut has none), written in ``folder``.

    Without the positions file the typed reader takes each period's end from its ``FinalWhistle``.
    """
    root = ET.parse(FILES["dfl"]["events"]).getroot()  # noqa: S314  # a repository fixture
    kickoff = next(e for e in root.iter("Event") if e.find("KickOff") is not None)
    moment = datetime.fromisoformat(kickoff.attrib["EventTime"]) + timedelta(seconds=seconds_after_kickoff)
    event = ET.SubElement(root, "Event", {"EventId": "1", "EventTime": moment.isoformat(timespec="milliseconds")})
    ET.SubElement(event, "FinalWhistle", {"GameSection": "firstHalf", "BreakingOff": "false", "FinalResult": "0:0"})
    path = folder / "events.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def home_team_id(provider: str) -> str:
    return tables(provider)["metadata"]["home_team_id"][0].as_py()
