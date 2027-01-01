"""``silly_kicks.bridge.to_actions`` against the converter on the provider's own event file (ADR-146).

The typed tables hold the facts of the file, so the actions must be the same to the last bit.
"""

from __future__ import annotations

import decimal
import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from silly_kicks.bridge import _gs_flat, _gs_typed, on_pitch_view, to_actions, to_frames, to_possession_starts
from silly_kicks.duels import extract_duels
from silly_kicks.id_compat import canonical_id_series, ids_differ, ids_equal
from silly_kicks.ingest.dfl import DflFileError, read_dfl_match
from silly_kicks.ingest.gradientsports import read_gradientsports_match
from silly_kicks.ingest.skillcorner import read_skillcorner_match
from silly_kicks.ingest.statsbomb import read_statsbomb_match
from silly_kicks.ingest.wyscout import read_wyscout_matches
from silly_kicks.providers import sportec as dfl
from silly_kicks.reflection import SPADL_REFLECTION_KINDS, reflect
from silly_kicks.spadl import (
    add_names,
    gradientsports,
    metrica,
    opta,
    skillcorner,
    sportec,
    statsbomb,
    use_tackle_winner_as_actor,
    wyscout,
)
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import match_goal_counts
from silly_kicks.spadl.schema import (
    GRADIENTSPORTS_SPADL_COLUMNS,
    SKILLCORNER_SPADL_COLUMNS,
    SPADL_COLUMNS,
    SPORTEC_SPADL_COLUMNS,
)
from silly_kicks.tracking._action_time import sync_action_times
from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames
from silly_kicks.typed_ids import to_typed_id
from tests._sb_raw import flatten_events, parse_metadata
from tests._skillcorner_sample import skillcorner_keepers
from tests._typed_matches import FILES, by_event, dfl_events_with_final_whistle, dfl_slice_with_false_mark, tables
from tests.ingest.wyscout import test_wy_tables as wy
from tests.invariants._loaders import load_opta_2team_synthetic

_SC = FILES["skillcorner"]
_SB = Path(__file__).parent / "datasets" / "statsbomb" / "three-sixty"
_EVENT_TABLES = (
    "metadata",
    "teams",
    "players",
    "events",
    "events_skillcorner",
    "match_information_skillcorner",
    "players_skillcorner",
)


def _from_the_file(events_path) -> pd.DataFrame:
    meta = json.loads(_SC["metadata"].read_text(encoding="utf-8"))
    events = pd.read_csv(events_path, low_memory=False)
    return skillcorner.convert_to_actions(events, meta, goalkeeper_ids=skillcorner_keepers(meta))[0]


def test_the_actions_are_the_converters_to_the_last_bit():
    actions = to_actions(tables("skillcorner"))
    assert len(actions) > 1000
    pd.testing.assert_frame_equal(actions, _from_the_file(_SC["events"]), check_exact=True)
    match = json.loads(_SC["metadata"].read_text(encoding="utf-8"))
    result = {str(match[f"{side}_team"]["id"]): match[f"{side}_team_score"] for side in ("home", "away")}
    assert match_goal_counts(actions) == result


@pytest.mark.parametrize("missing", ["period", "time_start"])
def test_a_possession_with_no_period_or_no_start_keeps_its_action(tmp_path, missing):
    """The typed tables set such a record aside whole. Its possession took place, so its action stays (ADR-141)."""
    text = pd.read_csv(_SC["events"], dtype=str, keep_default_na=False)
    passes = text.index[(text["event_type"] == "player_possession") & (text["end_type"] == "pass")]
    text.loc[passes[[40, 200]], missing] = ""
    path = tmp_path / "events.csv"
    text.to_csv(path, index=False)
    match = read_skillcorner_match(_SC["metadata"], None, events_path=path)
    assert sum(match.report.left_out.values()) == 2

    actions = to_actions(match.tables)

    assert len(actions) > 1000
    pd.testing.assert_frame_equal(actions, _from_the_file(path), check_exact=True)


def test_the_possession_starts_of_the_typed_match_are_its_native_rows():
    given = tables("skillcorner")
    starts, actions = to_possession_starts(given), to_actions(given)
    names = ["game_id", "original_event_id", "period_id"]
    native = actions.loc[actions["action_provenance"].eq("native"), names].reset_index(drop=True)
    pd.testing.assert_frame_equal(starts[names], native, check_dtype=False)
    at = given["events"].to_pandas().set_index("event_id")["timestamp"]  # the row of the action has the end (ADR-133)
    np.testing.assert_allclose(
        starts["time_seconds"], at.loc[starts["original_event_id"]].dt.total_seconds(), atol=1e-9
    )


def test_the_input_is_not_changed():
    given = tables("skillcorner")
    before = {name: given[name].to_pydict() for name in _EVENT_TABLES}
    to_actions(given)
    assert {name: given[name].to_pydict() for name in _EVENT_TABLES} == before


def test_a_provider_with_no_actions_reader_is_refused():
    """The refusal names the provider and the five providers that ``to_actions`` reads."""
    given = {"metadata": pa.Table.from_pylist([{"provider": "metrica"}])}
    readers = r"it reads \['dfl', 'gradientsports', 'skillcorner', 'statsbomb', 'wyscout'\]"
    with pytest.raises(ValueError, match=rf"to_actions has no rule for the provider 'metrica'; {readers}"):
        to_actions(given)


_ID_KIND = {
    "game_id": "game_id",
    "team_id": "team_id",
    "player_id": "player_id",
    "tackle_winner_player_id": "player_id",
    "tackle_winner_team_id": "team_id",
    "tackle_loser_player_id": "player_id",
    "tackle_loser_team_id": "team_id",
}
"""Each id column of the actions, and the column of the frames that holds ids of its kind."""


def _dfl_from_the_file(files: Mapping[str, Path] = FILES["dfl"]) -> pd.DataFrame:
    """The DFL actions of the events XML, as the released loader made them: the bare DFL MatchId."""
    info = dfl.parse_dfl_match_info(str(files["metadata"]))
    native = dfl.shape_events_to_native(dfl.parse_dfl_events(str(files["events"]), match_info=info, match_id="J03WMX"))
    actions, _ = sportec.convert_to_actions(
        native,
        home_team_id="home",
        home_team_start_left=dfl.derive_idsse_home_team_start_left(native, info.home_team_id),
        home_team_start_left_extratime=dfl.derive_idsse_home_team_start_left_extratime(native, info.home_team_id),
    )
    side = {"home": info.home_team_id, "away": info.away_team_id}
    return actions.assign(team_id=actions["team_id"].map(side).fillna(actions["team_id"]))


DATA = Path(__file__).parent / "datasets" / "sportec"
_DFL_ROLES = {"metadata": "info", "events": "events", "tracking": "positions"}


def _gs_from_the_file() -> pd.DataFrame:
    """The Gradient Sports actions of the events JSON, as the released loader made them: the converter's integer ids."""
    files = FILES["gradientsports"]
    meta = json.loads(files["metadata"].read_text(encoding="utf-8"))[0]
    roster = json.loads(files["roster"].read_text(encoding="utf-8"))
    team = {str(r["player"]["id"]): str(r["team"]["id"]) for r in roster}
    flat = _gs_typed(_gs_flat(json.loads(files["events"].read_text(encoding="utf-8"))), team)
    return gradientsports.convert_to_actions(
        flat,
        home_team_id=int(meta["homeTeam"]["id"]),
        home_team_start_left=bool(meta.get("homeTeamStartLeft", True)),
        home_team_start_left_extratime=meta.get("homeTeamStartLeftExtraTime"),
        goalkeeper_ids={int(r["player"]["id"]) for r in roster if r["positionGroupType"] == "GK"},
    )[0]


def _sb_match(folder: Path, change) -> tuple[Mapping[str, pa.Table], pd.DataFrame]:
    """The typed tables of a StatsBomb match, and its actions from the events file: the converter's integer ids."""
    events, match = (json.loads((_SB / f"{name}.json").read_text(encoding="utf-8")) for name in ("events", "metadata"))
    change(events, match)
    paths = [folder / "match.json", folder / "events.json"]
    for path, content in zip(paths, (match, events), strict=True):
        path.write_text(json.dumps(content), encoding="utf-8")
    given = parse_metadata(match)
    expected, _ = statsbomb.convert_to_actions(
        flatten_events(events, int(match["match_id"])),
        home_team_id=given["home_team_id"],
        xy_fidelity_version=given["xy_fidelity_version"],
        shot_fidelity_version=given["shot_fidelity_version"],
    )
    return read_statsbomb_match(*paths).tables, expected


def _as_given(events, match) -> None:
    """The match as the slice holds it."""


def _with_no_fidelity(events, match) -> None:
    """A match file of data version 1.0: it states no fidelity, and the places are whole numbers."""
    for name in ("xy_fidelity_version", "shot_fidelity_version"):
        match.pop(name, None)
        match.get("metadata", {}).pop(name, None)
    for event in events:
        for record in (event, *(event.get(kind, {}) for kind in ("pass", "carry", "shot", "goalkeeper"))):
            for name in {"location", "end_location"} & set(record):
                record[name] = [round(value) for value in record[name]]


def _with_an_away_shot_that_has_a_height(events, match) -> None:
    """The first pass becomes a shot of the away team with an end of three values, in a match file of data version 1.0.
    There the converter reads the finer cell for that end alone, so a lost height moves it."""
    event = next(e for e in events if e["type"]["name"] == "Pass")
    event["team"] = {"id": match["away_team"]["away_team_id"], "name": "away"}
    event["type"] = {"id": 16, "name": "Shot"}
    event["shot"] = {"end_location": [120.0, 41.3, 1.2], "outcome": {"id": 97, "name": "Goal"}, "statsbomb_xg": 0.1}
    del event["pass"]
    _with_no_fidelity(events, match)


def _with_a_stated_shot_fidelity(events, match) -> None:
    """The match file states the fidelity of the shots alone, and the start of the shot does not show it."""
    _with_an_away_shot_that_has_a_height(events, match)
    match.setdefault("metadata", {})["shot_fidelity_version"] = "2"


def _with_two_passes_at_one_time(events, match) -> None:
    """The place in the file is then the one order of the two."""
    first, second = [e for e in events if e["type"]["name"] == "Pass"][:2]
    second["timestamp"] = first["timestamp"]


_SB_CHANGES = [
    _as_given,
    _with_no_fidelity,
    _with_an_away_shot_that_has_a_height,
    _with_a_stated_shot_fidelity,
    _with_two_passes_at_one_time,
]


def _turned(given: Mapping[str, pa.Table]) -> Mapping[str, pa.Table]:
    """The same match with the rows of each table in the other order."""
    return {name: t.take(pa.array(range(t.num_rows)[::-1], pa.int64())) for name, t in given.items()}


@pytest.mark.parametrize("change", _SB_CHANGES)
def test_statsbomb_actions_equal_the_converter_on_the_providers_own_file(tmp_path, change):
    """The typed tables give the converter the facts of the events file; only the id form is new. The order of the rows
    is no fact: ``sequence`` is."""
    given, expected = _sb_match(tmp_path, change)
    assert len(expected) > 2
    for match in (given, _turned(given)):
        _assert_equal_but_the_id_form(to_actions(match), expected, game_id=given["metadata"]["game_id"][0].as_py())


@pytest.mark.parametrize("fields", [{"type": {"id": 999, "name": "New"}}, {"period": None}])
def test_a_statsbomb_event_that_the_tables_leave_out_gives_no_action(tmp_path, fields):
    """The actions are those of a file with no such event, and ``left_out`` names it (ADR-142)."""

    def the_pass(events):
        return [e for e in events if e["type"]["name"] == "Pass"][1]

    given, _ = _sb_match(tmp_path, lambda events, match: the_pass(events).update(fields))
    _, expected = _sb_match(tmp_path, lambda events, match: events.remove(the_pass(events)))
    assert given["left_out"].num_rows == 1
    _assert_equal_but_the_id_form(to_actions(given), expected, game_id=given["metadata"]["game_id"][0].as_py())


def test_statsbomb_actions_do_not_depend_on_the_frames():
    """A 360 record holds the time of its event, so it moves none."""
    given = tables("statsbomb")
    pd.testing.assert_frame_equal(to_actions(given, to_frames(given)), to_actions(given), check_exact=True)


def _wy_from_the_file(events, *, home: int) -> pd.DataFrame:
    """The actions of the events of one Wyscout match, as the released reader of the file made them. The player that the
    file does not name (``playerId`` 0) is missing."""
    flat = [
        {
            "game_id": e["matchId"],
            "event_id": e["id"],
            "period_id": {"1H": 1, "2H": 2, "E1": 3, "E2": 4, "P": 5}[e["matchPeriod"]],
            "milliseconds": round(e["eventSec"] * 1000),
            "team_id": e["teamId"],
            "player_id": e["playerId"],
            "type_id": e["eventId"],
            "subtype_id": e["subEventId"] or None,
            "positions": e["positions"],
            "tags": e["tags"],
        }
        for e in events
    ]
    return wyscout.convert_to_actions(pd.DataFrame(flat), home)[0]


def _wy_events() -> list:
    """A made match with each place of the percent grid on each axis, as a start and as an end, for the two teams."""
    events = []
    for step in range(202):
        at, team, player = step // 2, (wy.HOME, wy.AWAY)[step % 2], (102, 201)[step % 2]
        places = [{"x": at, "y": 100 - at}, {"x": 100 - at, "y": at}]
        period = "1H" if step < 101 else "2H"
        events.append(wy._event(step + 1, wy.M1, period, step + 0.25, team, player, 8, 85, positions=places))
    events[7]["playerId"] = 0  # the file's word for "not known"
    events[8].update(eventId=10, subEventId=100, tags=[{"id": 101}, {"id": 1801}])
    events[9].update(eventId=1, subEventId=11, tags=[{"id": 503}, {"id": 701}])
    events[10].update(eventId=5, subEventId=50, positions=[{"x": -1, "y": 101}, {"x": 0, "y": 0}])  # placeholders
    events[12]["eventSec"] = events[11]["eventSec"]  # the place in the file is then the one order of the two
    events[13]["eventSec"] += 0.0006  # between two milliseconds: a time is rounded, not cut
    return events


def _wy_tables(folder: Path, events: list, change=lambda files: None) -> Mapping[str, pa.Table]:
    """The typed tables of the made match with these events. ``change`` edits the records of the other files."""

    def write(files) -> None:
        files["events"] = [*events, *wy._events()[5:]]
        change(files)

    paths = wy._write(folder, write)
    names = ("matches", "events", "players", "teams", "competitions")
    (match,) = read_wyscout_matches(*(paths[name] for name in names), match_ids=[str(wy.M1)])
    return match.tables


def test_wyscout_actions_equal_the_converter_on_the_providers_own_file(tmp_path):
    """The typed tables give the converter the facts of the events file; only the ids are new: they are text, and the
    player that the file does not name is missing. The order of the rows is no fact: ``sequence`` is."""
    events = _wy_events()
    given, expected = _wy_tables(tmp_path, events), _wy_from_the_file(events, home=wy.HOME)
    assert len(expected) > 190 and expected["player_id"].isna().sum() == 1 and expected["type_id"].nunique() > 2
    for match in (given, _turned(given)):
        _assert_equal_but_the_id_form(to_actions(match), expected, game_id=str(wy.M1))


@pytest.mark.parametrize("fields", [{"eventId": 99, "subEventId": 990}, {"matchPeriod": None}])
def test_a_wyscout_event_that_the_tables_leave_out_gives_no_action(tmp_path, fields):
    """The actions are those of a file with no such event, and ``left_out`` names it (ADR-142)."""
    before, event, after = (events := _wy_events())[:20], events[20], events[21:]
    given = _wy_tables(tmp_path, [*before, event | fields, *after])
    assert given["left_out"].num_rows == 1
    expected = _wy_from_the_file([*before, *after], home=wy.HOME)
    _assert_equal_but_the_id_form(to_actions(given), expected, game_id=str(wy.M1))


def test_a_wyscout_match_with_extra_time_and_a_shootout_equals_the_converter(tmp_path):
    """The five periods of the file keep their numbers, and a kick of the shoot-out is an action."""
    sides = ((wy.HOME, 102), (wy.AWAY, 201))
    play = [
        wy._event(10 * at + k, wy.M1, period, 5.5 + k, *side, 8, 85)
        for at, period in enumerate(("1H", "2H", "E1", "E2"), start=1)
        for k, side in enumerate(sides)
    ]
    kick = {"positions": [{"x": 88, "y": 50}, {"x": 100, "y": 100}], "tags": [{"id": 101}, {"id": 1801}]}
    events = [*play, *(wy._event(50 + k, wy.M1, "P", 5.5 + k, *side, 3, 35, **kick) for k, side in enumerate(sides))]
    given = _wy_tables(tmp_path, events, lambda files: files["matches"][0].update(duration="Penalties"))
    actions, expected = to_actions(given), _wy_from_the_file(events, home=wy.HOME)
    assert set(actions["period_id"]) == {1, 2, 3, 4, 5}
    _assert_equal_but_the_id_form(actions, expected, game_id=str(wy.M1))


def test_a_wyscout_player_with_no_record_keeps_the_text_id(tmp_path):
    """The players file does not hold each player of an event. The id then comes from the event."""

    def without_201(files) -> None:
        files["players"] = [p for p in files["players"] if p["wyId"] != 201]

    assert "201" in set(to_actions(_wy_tables(tmp_path, _wy_events(), without_201))["player_id"])


def _assert_equal_but_the_id_form(actions: pd.DataFrame, expected: pd.DataFrame, *, game_id: str) -> None:
    """Each column exact; the id columns equal as ids (``canonical_id_series``); ``game_id`` is the typed tables'."""
    ids = [column for column in (*_ID_KIND, "original_event_id") if column in expected.columns]
    pd.testing.assert_frame_equal(actions.drop(columns=ids), expected.drop(columns=ids), check_exact=True)
    assert set(actions["game_id"]) == {game_id}
    for column in ids[1:]:
        given, wanted = canonical_id_series(actions[column]), canonical_id_series(expected[column])
        assert given.isna().equals(wanted.isna()), column
        assert given.dropna().tolist() == wanted.dropna().tolist(), column
        assert {type(value) for value in actions[column].dropna()} <= {str}, column


def test_dfl_actions_equal_the_converter_on_the_providers_own_file():
    """The typed tables give the converter the facts of the events XML; only the game id is new."""
    expected = _dfl_from_the_file()
    assert len(expected) > 5
    assert set(expected["game_id"]) == {"J03WMX"}  # the released form: the bare DFL MatchId
    _assert_equal_but_the_id_form(to_actions(tables("dfl")), expected, game_id="DFL-MAT-J03WMX")


@pytest.mark.parametrize(
    ("folder", "kind", "result", "headers"),
    [("idsse_substitution", "shot_penalty", "success", 7), ("idsse_t10", "shot_freekick", "fail", 1)],
)
def test_a_dfl_shot_inside_a_penalty_or_a_free_kick_is_a_shot(folder, kind, result, headers):
    """DFL nests the shot of a penalty and of a direct free kick, with its outcome one level below. Both matches are
    open data; the XML and the typed tables give the same actions."""
    files = {role: DATA / folder / f"{name}.xml" for role, name in _DFL_ROLES.items()}
    given = read_dfl_match(files["metadata"], files["events"], files["tracking"]).tables
    expected, actions = _dfl_from_the_file(files), to_actions(given)
    _assert_equal_but_the_id_form(actions, expected, game_id=given["metadata"]["game_id"][0].as_py())
    (shot,) = actions[actions["type_id"].eq(spadlconfig.actiontype_id[kind])].to_dict("records")
    assert (shot["result_id"], pd.notna(shot["player_id"])) == (spadlconfig.result_id[result], True)
    shots = actions["type_id"].isin([spadlconfig.actiontype_id[t] for t in ("shot", "shot_penalty", "shot_freekick")])
    assert (shots & actions["bodypart_id"].eq(spadlconfig.bodypart_id["head"])).sum() == headers


def test_gradientsports_actions_equal_the_converter_on_the_providers_own_file():
    """The typed tables give the converter the facts of the events JSON."""
    expected = _gs_from_the_file()
    actions = to_actions(tables("gradientsports"))
    assert len(expected) > 5
    _assert_equal_but_the_id_form(actions, expected, game_id="99998")
    assert all(isinstance(v, str) for v in actions["player_id"].dropna())


def _events_only(provider: str, folder: Path) -> tuple[Mapping[str, pa.Table], Mapping[str, pa.Table]]:
    """The tables of one read with no tracking file, and of the full read of the same events."""
    files = FILES[provider]
    if provider == "dfl":
        events = dfl_events_with_final_whistle(folder, 2700.5)  # without positions a period ends at its whistle
        alone = read_dfl_match(files["metadata"], events, None).tables
        return alone, read_dfl_match(files["metadata"], events, files["tracking"]).tables
    alone = read_gradientsports_match(files["metadata"], files["roster"], None, events_path=files["events"]).tables
    return alone, tables("gradientsports")


@pytest.mark.parametrize("provider", ["dfl", "gradientsports"])
def test_events_only_and_full_read_give_the_same_actions(tmp_path, provider):
    alone, whole = _events_only(provider, tmp_path)
    assert alone["tracking"].num_rows == 0 < whole["tracking"].num_rows
    pd.testing.assert_frame_equal(to_actions(alone), to_actions(whole), check_exact=True)


@pytest.mark.parametrize("provider", ["dfl", "gradientsports", "skillcorner", "statsbomb"])
def test_the_actions_and_the_frames_of_a_match_have_one_id_form(provider):
    """Each id of the actions is an id of the frames, as a value and as a type (id form 1, ADR-146), with the frames and
    without them. The declared dtype is ``object`` on pandas 2 and 3 (``spadl/schema.py``)."""
    given = tables(provider)
    frames = to_frames(given)
    no_player = provider == "statsbomb"  # a 360 record names no player
    for actions in (to_actions(given), to_actions(given, frames)):
        assert set(canonical_id_series(actions["game_id"])) == set(canonical_id_series(frames["game_id"]))
        assert set(actions["game_id"]) == set(frames["game_id"])
        for column, kind in _ID_KIND.items():
            if column in actions.columns:
                assert actions[column].dtype == object, column
                if not (no_player and kind == "player_id"):
                    assert set(actions[column].dropna()) <= set(frames[kind].dropna()), column
        assert actions["player_id"].notna().any()  # non-vacuity


#: A converter, and a call that gives it the events of a match.
_CONVERTERS = {
    "gradientsports": (gradientsports, lambda folder: _gs_from_the_file()),
    "dfl": (sportec, lambda folder: _dfl_from_the_file()),
    "skillcorner": (skillcorner, lambda folder: _from_the_file(_SC["events"])),
    "statsbomb": (statsbomb, lambda folder: _sb_match(folder, _as_given)),
    "wyscout": (wyscout, lambda folder: _wy_from_the_file(_wy_events(), home=wy.HOME)),
    "opta": (opta, lambda folder: load_opta_2team_synthetic()),
    "metrica": (metrica, lambda folder: metrica.convert_to_actions(
        pd.read_parquet(Path(__file__).parent / "datasets" / "metrica" / "sample_match.parquet"),
        home_team_id="Home", home_team_start_left=True)),
}  # fmt: skip


def _the_call(provider: str, folder: Path, monkeypatch):
    """The converter of a provider, and what the last call of it was given."""
    module, make = _CONVERTERS[provider]
    convert, calls = module.convert_to_actions, []
    monkeypatch.setattr(module, "convert_to_actions", lambda *a, **k: calls.append((a, k)) or convert(*a, **k))
    make(folder)
    return convert, *calls[-1]


@pytest.mark.parametrize("dtype", ["category", "string[pyarrow]"])
@pytest.mark.parametrize("provider", _CONVERTERS)
def test_ids_of_a_stored_dtype_give_the_same_actions(tmp_path, monkeypatch, provider, dtype):
    convert, (events, *rest), options = _the_call(provider, tmp_path, monkeypatch)
    ids = [c for c in events if str(c).endswith(("game_id", "team_id", "player_id")) or c in ("team", "player")]
    stored = {c: (events[c] if dtype == "category" else events[c].map(to_typed_id)).astype(dtype) for c in ids}
    got = convert(events.assign(**stored), *rest, **options)[0]
    pd.testing.assert_frame_equal(got, convert(events, *rest, **options)[0])


@pytest.mark.parametrize("kind", ["player", "team"])
@pytest.mark.parametrize("provider", _CONVERTERS)
def test_a_missing_id_of_an_event_has_one_answer_for_each_mark(tmp_path, monkeypatch, provider, kind):
    convert, (events, *rest), options = _the_call(provider, tmp_path, monkeypatch)
    column = next(c for c in (f"{kind}_id", kind) if c in events)

    def without(at, mark):
        ids = pd.Series(events[column].tolist(), index=events.index, dtype=object)
        ids.iloc[at] = mark
        lost = events.assign(**{column: ids})
        got = convert(lost, *rest, **options)[0]
        ids = [c for c in got if str(c).endswith(("team_id", "player_id"))]
        return got.assign(**{c: got[c].where(got[c].notna(), np.nan) for c in ids})  # the mark is no promise (ADR-155)

    complete = convert(events, *rest, **options)[0]
    named = np.flatnonzero(events[column].notna())
    shows = (i for i in named[len(named) // 3 :] if not without(i, None).equals(complete))
    at = next(shows, named[0])  # its loss is in the answer, but GS gives a player the one team of the player (ADR-001)
    assert (provider, kind) == ("gradientsports", "team") or not without(at, None).equals(complete)
    for mark in (np.nan, pd.NA, pd.NaT, decimal.Decimal("NaN")):
        pd.testing.assert_frame_equal(without(at, mark), without(at, None))
        pd.testing.assert_frame_equal(without(slice(None), mark), without(slice(None), None))  # two rows in a row


_SCHEMA = {
    "dfl": SPORTEC_SPADL_COLUMNS,
    "gradientsports": GRADIENTSPORTS_SPADL_COLUMNS,
    "skillcorner": SKILLCORNER_SPADL_COLUMNS,
    "statsbomb": SPADL_COLUMNS,
}
"""The SPADL schema of each provider's converter."""


@pytest.mark.parametrize("provider", ["dfl", "gradientsports", "skillcorner", "statsbomb"])
def test_each_text_column_of_the_actions_has_the_dtype_object(provider):
    """Each column that the schema declares ``object``, and each id column, is ``object`` on pandas 2 and on pandas 3.

    A column that pandas 3 builds from text is ``str`` unless the code gives its dtype.
    """
    given = tables(provider)
    schema = _SCHEMA[provider]
    text = sorted({c for c, dtype in schema.items() if dtype == "object"} | (set(_ID_KIND) & set(schema)))
    assert "original_event_id" in text  # non-vacuity: an id column that no frame holds
    for actions in (to_actions(given), to_actions(given, to_frames(given))):
        assert {c: str(actions[c].dtype) for c in text if actions[c].dtype != object} == {}


def _gs_tables(folder: Path, change) -> Mapping[str, pa.Table]:
    """The made Gradient Sports match. ``change`` gets one home pass in play (``OTB``) and the event after it."""
    files = FILES["gradientsports"]
    events = json.loads(files["events"].read_text(encoding="utf-8"))
    home = (e["gameEvents"]["gameEventType"] == "OTB" and e["gameEvents"]["teamId"] == 100 for e in events)
    at = list(home).index(True)
    change(events[at], events[at + 1])
    path = folder / "events.json"
    path.write_text(json.dumps(events), encoding="utf-8")
    return read_gradientsports_match(files["metadata"], files["roster"], None, events_path=path).tables


def _gs_tables_with_a_challenge(folder: Path) -> Mapping[str, pa.Table]:
    """The pass is a challenge that an away actor wins."""
    away = int(to_actions(tables("gradientsports")).query("team_id == '200'")["player_id"].iloc[0])

    def challenge(carried, _):
        carried["possessionEvents"].update(
            possessionEventType="CH", challengerPlayerId=away, challengeWinnerPlayerId=away
        )

    return _gs_tables(folder, challenge)


def _gs_tables_with_a_save(folder: Path) -> Mapping[str, pa.Table]:
    """The pass is a saved shot that names the away keeper, and the next event is the receipt of that keeper."""

    def save(shot, receipt):
        shot["possessionEvents"].update(possessionEventType="SH", shotOutcomeType="S", keeperPlayerId=2001)
        receipt["gameEvents"].update(teamId=200, playerId=2001)
        receipt["possessionEvents"].update(possessionEventType="IT")

    return _gs_tables(folder, save)


@pytest.mark.parametrize(
    ("made", "count"),
    [
        pytest.param(_gs_tables_with_a_save, 1, id="gradientsports"),
        pytest.param(lambda _: tables("skillcorner"), 3, id="skillcorner"),
    ],
)
def test_the_keepers_of_the_table_reach_the_converter(tmp_path, made, count):
    given = made(tmp_path)
    players = given["players"]
    saves = add_names(to_actions(given)).query("type_name == 'keeper_save'")
    assert saves["result_name"].tolist() == ["success"] * count
    assert set(saves["player_id"]) <= set(players.filter(players["is_goalkeeper"])["player_id"].to_pylist())
    at = players.column_names.index("is_goalkeeper")
    nobody = players.set_column(at, players.schema.field(at), pa.array([False] * len(players)))
    with pytest.warns(UserWarning, match="goalkeeper_ids") as seen:
        actions = add_names(to_actions({**given, "players": nobody}))
    assert len([w for w in seen if "goalkeeper_ids" in str(w.message)]) == 1
    assert "keeper_save" not in set(actions["type_name"])


def test_the_gradientsports_tackle_ids_have_the_form_of_the_actors(tmp_path):
    """The duel reader (``duels.extract_duels``) keys a winner by ``tackle_winner_player_id``; it joins the actors."""
    actions = to_actions(_gs_tables_with_a_challenge(tmp_path))
    duels, report = extract_duels(actions)
    assert report.n_native == 1  # non-vacuity: the challenge is a native duel
    frames = to_frames(tables("gradientsports"))
    for column, kind in _ID_KIND.items():
        assert actions[column].dtype == object, column
        assert set(actions[column].dropna()) <= set(frames[kind].dropna()), column
    winner = duels[0].winner_player
    assert winner in set(actions["player_id"])


def test_the_tackle_winner_as_actor_keeps_the_id_form_of_the_bridge(tmp_path):
    """``use_tackle_winner_as_actor`` writes the winner ids into the actor ids; on the bridge both are text."""
    actions = to_actions(_gs_tables_with_a_challenge(tmp_path))
    won = actions["tackle_winner_player_id"].notna() & actions["tackle_winner_team_id"].notna()
    assert won.sum() == 1  # non-vacuity: the made challenge has a winner
    out = use_tackle_winner_as_actor(actions)
    for actor, winner in (("player_id", "tackle_winner_player_id"), ("team_id", "tackle_winner_team_id")):
        assert ids_equal(out.loc[won, actor], actions.loc[won, winner]).all(), actor
        assert ids_differ(out.loc[won, actor], actions.loc[won, actor]).all(), actor  # the actor changes
        assert out[actor].dtype == object, actor
        assert {type(v) for v in out[actor].dropna()} == {str}, actor
    pd.testing.assert_frame_equal(out.loc[~won], actions.loc[~won], check_exact=True)  # the other rows stay


def test_a_reflection_keeps_the_tackle_ids(tmp_path):
    """``reflect`` copies the four tackle id columns (``invariant``, ``reflection.py:215-218``): text ids stay text."""
    actions = to_actions(_gs_tables_with_a_challenge(tmp_path))
    tackle = [c for c in _ID_KIND if c.startswith("tackle_")]
    assert len(tackle) == 4 and actions[tackle].notna().any().all()  # non-vacuity: the challenge fills each column
    out = reflect(actions, pd.Series(True, index=actions.index), kinds=SPADL_REFLECTION_KINDS, on_unknown="raise")
    pd.testing.assert_frame_equal(out[tackle], actions[tackle], check_exact=True)
    assert not out["start_x"].equals(actions["start_x"])  # the other side: a point column moves


def test_the_game_id_dtype_is_object():
    """``object`` on pandas 2 and 3; a plain array of text is ``str`` on pandas 3 (the CI runs both majors)."""
    for provider in ("dfl", "gradientsports", "statsbomb"):
        actions = to_actions(tables(provider))
        assert actions["game_id"].dtype == object, provider
        assert all(isinstance(v, str) for v in actions["game_id"]), provider


def _dfl_times_in_utc(source: Path, folder: Path, *, digits: int) -> Path:
    """The DFL events with each EventTime in UTC with a ``Z`` and ``digits`` fraction digits: the same instants."""
    root = ET.parse(source).getroot()  # noqa: S314  # a repository fixture
    for event in root.iter("Event"):
        moment = datetime.fromisoformat(event.attrib["EventTime"]).astimezone(timezone.utc)
        event.attrib["EventTime"] = moment.strftime("%Y-%m-%dT%H:%M:%S.%f").ljust(20 + digits, "0") + "Z"
    path = folder / f"events_utc_{digits}.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def test_dfl_event_times_read_on_python_310(tmp_path):
    """Spec 4 item 8: a time with the offset ``Z`` is read; a time of 7 or more fraction digits refuses the file.

    On Python 3.10 ``datetime.fromisoformat`` rejects both, so the XML parse left such an event out. The typed reader
    reads ``Z`` on each version, and refuses 7 or more digits on each version (``ingest/_instants.py``: not a whole
    microsecond). The test means the most on the 3.10 leg of the CI.
    """
    files = FILES["dfl"]
    utc = read_dfl_match(files["metadata"], _dfl_times_in_utc(files["events"], tmp_path, digits=6), files["tracking"])
    actions = to_actions(utc.tables)
    assert len(actions) > 5
    pd.testing.assert_frame_equal(actions, to_actions(tables("dfl")), check_exact=True)
    with pytest.raises(DflFileError, match="0 to 6 fraction digits"):
        read_dfl_match(files["metadata"], _dfl_times_in_utc(files["events"], tmp_path, digits=7), files["tracking"])


def test_a_read_with_no_tracking_file_gives_the_same_event_tables():
    alone = read_skillcorner_match(_SC["metadata"], None, events_path=_SC["events"]).tables
    assert alone["tracking"].num_rows == 0
    for name in _EVENT_TABLES:
        assert alone[name].equals(tables("skillcorner")[name]), name


def test_the_frames_move_the_times_of_dfl_actions():
    """DFL: each row on the event clock takes the time of its frame (ADR-147); without frames the times stay."""
    given = tables("dfl")
    clock, synced = to_actions(given), to_actions(given, to_frames(given))
    assert clock["time_source"].isin(["event", "derived"]).all()
    assert synced["time_source"].eq("elastic").sum() == clock["time_source"].eq("event").sum()
    assert not synced["time_seconds"].equals(clock["time_seconds"])


def test_a_dfl_action_that_the_frames_do_not_cover_keeps_its_time_and_mark():
    """The frames cut at the middle of each period: an action on the event clock with no frame of its period within
    1.0 s keeps the time of the events file and the mark ``"event"`` (ADR-147); the frames do not reach it. The actions
    that the frames cover take the times of their frames."""
    given = tables("dfl")
    frames = to_frames(given)
    middle = frames.groupby("period_id")["time_seconds"].transform(lambda t: (t.min() + t.max()) / 2)
    cut = frames[frames["time_seconds"].le(middle)]
    clock = to_actions(given).assign(row=lambda a: np.arange(len(a)))
    synced = sync_action_times(clock, cut).set_index("row").loc[clock["row"]]
    held = {period: np.sort(t.unique()) for period, t in cut.groupby("period_id")["time_seconds"]}
    gap = np.array(
        [
            np.abs(held[p] - t).min() if p in held else np.inf
            for p, t in zip(clock["period_id"], clock["time_seconds"], strict=True)
        ]
    )
    far = (gap > 1.0) & clock["time_source"].eq("event").to_numpy()
    assert far.sum() >= 2 and synced["time_source"].eq("elastic").any()  # non-vacuity: both kinds of rows
    assert synced["time_source"].to_numpy()[far].tolist() == ["event"] * int(far.sum())
    np.testing.assert_array_equal(synced["time_seconds"].to_numpy()[far], clock["time_seconds"].to_numpy()[far])


@pytest.mark.parametrize("provider", ["skillcorner", "gradientsports"])
def test_the_frames_do_not_move_the_times_of_skillcorner_and_gradient_sports_actions(provider):
    """Their times are native kick times (ADR-133): no row gets ``"elastic"``, and a row on the event clock keeps its
    time. The other side is the DFL test above."""
    given = tables(provider)
    clock, framed = to_actions(given), to_actions(given, to_frames(given))
    if "time_source" not in clock.columns:  # Gradient Sports reads no frames
        pd.testing.assert_frame_equal(framed, clock)
        return
    assert not framed["time_source"].eq("elastic").any()
    event = [
        table.loc[table["time_source"].eq("event"), "time_seconds"].reset_index(drop=True) for table in (clock, framed)
    ]
    assert len(event[0]) > 0
    pd.testing.assert_series_equal(event[1], event[0])


def test_events_only_actions_equal_the_full_build_before_the_step_and_the_step_gives_the_full_build(tmp_path):
    """The events-only read gives the actions of the full read before the step; the step on them gives the full
    build (ADR-147). The slice has no ``FinalWhistle``, so both reads take one."""
    files = FILES["dfl"]
    events = dfl_events_with_final_whistle(tmp_path, 30.0)
    alone = read_dfl_match(files["metadata"], events).tables
    full = read_dfl_match(files["metadata"], events, files["tracking"]).tables
    frames = to_frames(full)
    pd.testing.assert_frame_equal(to_actions(alone), to_actions(full), check_exact=True)
    pd.testing.assert_frame_equal(
        sync_action_times(to_actions(alone), frames), to_actions(full, frames), check_exact=True
    )
    assert to_actions(full, frames)["time_source"].eq("elastic").any()  # non-vacuity: the step moved rows


def test_smoothed_frames_give_the_same_dfl_times():
    """The step reads ``x`` and ``y``; the smoothing and the velocities of the loader add columns of their own."""
    given = tables("dfl")
    frames = to_frames(given)
    preprocessed = derive_velocities(smooth_frames(frames))
    assert {"x_smoothed", "y_smoothed", "vx", "vy"} <= set(preprocessed.columns)  # non-vacuity
    synced = to_actions(given, frames)
    assert synced["time_source"].eq("elastic").any()  # non-vacuity: the step moved rows
    pd.testing.assert_frame_equal(to_actions(given, preprocessed), synced, check_exact=True)


def _assert_the_seam_moves_a_time_and_a_mark(synced: pd.DataFrame, frames: pd.DataFrame) -> None:
    """The built DFL input proves itself: against frames with each row kept, the seam moves a time and a mark."""
    kept = to_actions(tables("dfl"), frames)  # the committed slice holds no false mark, so the seam keeps each row
    for column in ("time_seconds", "time_source"):
        assert by_event(synced, column) != by_event(kept, column), column


def test_the_dfl_times_do_not_depend_on_whether_the_caller_applied_the_seam():
    """The DFL branch puts the caller's frames through ``on_pitch_view`` before the time step (ADR-144, ADR-147)."""
    marked = dfl_slice_with_false_mark()
    frames = to_frames(marked)
    synced = to_actions(marked, frames)
    pd.testing.assert_frame_equal(synced, to_actions(marked, on_pitch_view(frames, marked)), check_exact=True)
    _assert_the_seam_moves_a_time_and_a_mark(synced, frames)
