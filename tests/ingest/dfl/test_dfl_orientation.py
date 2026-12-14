"""T10: orientation on ``tests/datasets/sportec/idsse_t10`` (DFL match J03WN1; ADR-142).

The pairing: each event with a position, against the ball frame of its period nearest in time and within 0.04 s.
A pair is read when the event lies within 3 m of the frame position as given or as reflected; it agrees with the
rule ``static_home_away`` when the position as given is the closer one (events and frames share one orientation).
"""

from __future__ import annotations

import bisect
import math
import xml.etree.ElementTree as ET
from datetime import timedelta
from pathlib import Path

import pytest

from silly_kicks.ingest.dfl import read_dfl_match

T10 = Path(__file__).resolve().parents[2] / "datasets" / "sportec" / "idsse_t10"
WINDOW = timedelta(seconds=0.04)
BOUND_M = 3.0


@pytest.fixture(scope="module")
def match():
    return read_dfl_match(T10 / "info.xml", T10 / "events.xml", T10 / "positions.xml")


def _pairs(match) -> tuple[int, int]:
    """(pairs read, pairs that agree) over the match."""
    balls: dict[int, list[tuple[timedelta, float, float]]] = {}
    for row in match.tables["tracking"].to_pylist():
        if row["player_id"] == "ball" and row["x"] is not None:
            balls.setdefault(row["period_id"], []).append((row["timestamp"], row["x"], row["y"]))
    for frames in balls.values():
        frames.sort()
    read = agree = 0
    for event in match.tables["events"].to_pylist():
        if event["x"] is None or event["period_id"] not in balls:
            continue
        frames = balls[event["period_id"]]
        times = [f[0] for f in frames]
        i = bisect.bisect_left(times, event["timestamp"])
        near = [
            frames[j] for j in (i - 1, i) if 0 <= j < len(frames) and abs(frames[j][0] - event["timestamp"]) <= WINDOW
        ]
        if not near:
            continue
        _, fx, fy = min(near, key=lambda f: abs(f[0] - event["timestamp"]))
        given = math.hypot(event["x"] - fx, event["y"] - fy)
        reflected = math.hypot(event["x"] + fx, event["y"] + fy)
        if min(given, reflected) > BOUND_M:
            continue
        read += 1
        agree += given <= reflected
    return read, agree


def test_t10_the_share_that_agrees_with_static_home_away(match):
    read, agree = _pairs(match)
    assert read >= 50
    assert agree / read >= 0.95


def test_t10_the_fixture_reads_the_measured_pairs(match):
    # The full-match measure (or_share.log) reads 86 pairs for J03WN1, 84 of which agree (share 0.9767).
    assert _pairs(match) == (86, 84)


def test_t10_a_wrong_reflection_fails_the_share(match):
    # Non-vacuity: the events reflected through the centre must fail the share that the given events pass.
    import pyarrow as pa

    events = match.tables["events"]
    for name in ("x", "y"):
        reflected = pa.array([None if v is None else 0.0 - v for v in events[name].to_pylist()], pa.float64())
        events = events.set_column(events.schema.get_field_index(name), events.schema.field(name), reflected)
    broken = type(match)(tables={**match.tables, "events": events}, report=match.report)
    read, agree = _pairs(broken)
    assert read >= 50
    assert agree / read < 0.95


def _keeper_mean_x(match) -> dict[tuple[str, int], float]:
    """Per (ground, period): the mean x of the starting goalkeeper's frames."""
    grounds = {t["team_id"]: t["ground"] for t in match.tables["teams"].to_pylist()}
    keepers = {
        p["player_id"]: grounds[p["team_id"]]
        for p in match.tables["players"].to_pylist()
        if p["is_goalkeeper"] and p["is_starter"]
    }
    sums: dict[tuple[str, int], list[float]] = {}
    for row in match.tables["tracking"].to_pylist():
        if row["player_id"] in keepers and row["x"] is not None:
            sums.setdefault((keepers[row["player_id"]], row["period_id"]), []).append(row["x"])
    return {key: sum(xs) / len(xs) for key, xs in sums.items()}


def test_each_period_puts_the_home_goalkeeper_at_negative_x_and_the_away_goalkeeper_at_positive_x(match):
    """An anchor that the events-against-frames pairing cannot give: one wrong direction moves both sides alike."""
    means = _keeper_mean_x(match)
    assert set(means) == {("home", 1), ("home", 2), ("away", 1), ("away", 2)}
    for (ground, _), mean in means.items():
        assert (mean < -20.0) if ground == "home" else (mean > 20.0), means


@pytest.mark.parametrize("section", ["firstHalf", "secondHalf"])
def test_a_half_with_no_kickoff_teamleft_takes_the_swap_of_the_other_half(tmp_path, section):
    root = ET.parse(T10 / "events.xml").getroot()  # noqa: S314  # a repository fixture
    kickoff = next(k for k in root.iter("KickOff") if k.get("GameSection") == section)
    del kickoff.attrib["TeamLeft"]
    path = tmp_path / "events.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    periods = read_dfl_match(T10 / "info.xml", path).tables["periods"].to_pylist()
    assert {p["period_id"]: p["home_attacks_right"] for p in periods} == {1: False, 2: True}


def test_the_keeper_anchor_reflects_each_positioned_table_of_a_wrong_period(tmp_path, match):
    """A first-half ``TeamLeft`` of the other team mirrors period 1; the anchor corrects it, and each positioned table
    (``tracking``, ``officials_tracking``, the event positions) equals the read with the right kickoff side."""
    root = ET.parse(T10 / "events.xml").getroot()  # noqa: S314  # a repository fixture
    kickoffs = {k.get("GameSection"): k for k in root.iter("KickOff")}
    kickoffs["firstHalf"].set("TeamLeft", kickoffs["secondHalf"].get("TeamLeft", ""))
    path = tmp_path / "events.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    wrong = read_dfl_match(T10 / "info.xml", path, T10 / "positions.xml")
    sources = {(p["period_id"], p["direction_source"]) for p in wrong.tables["periods"].to_pylist()}
    assert sources == {(1, "keeper_anchor"), (2, "provider")}
    for name in ("tracking", "officials_tracking"):
        assert 1 in set(match.tables[name]["period_id"].to_pylist()), name  # non-vacuity: rows of period 1
        assert wrong.tables[name].equals(match.tables[name]), name
    positions = ["event_id", "x", "y", "end_x", "end_y"]
    assert wrong.tables["events"].select(positions).equals(match.tables["events"].select(positions))


def test_without_positions_each_period_keeps_its_direction_and_each_event_its_position(match):
    """The direction comes from the events file (spec 8.2), so a match with no positions file loses no position."""
    events_only = read_dfl_match(T10 / "info.xml", T10 / "events.xml")
    with_frames = {p["period_id"]: p["home_attacks_right"] for p in match.tables["periods"].to_pylist()}
    periods = events_only.tables["periods"].to_pylist()
    assert {p["period_id"]: p["home_attacks_right"] for p in periods} == with_frames == {1: False, 2: True}
    assert {p["zero_source"] for p in periods} == {"kickoff"}
    assert {p["direction_source"] for p in periods} == {"provider_unchecked"}  # no keeper row to check it
    assert (events_only.report.unchecked_periods, match.report.unchecked_periods) == (2, 0)
    assert all(p["duration"] > timedelta(minutes=44) for p in periods)  # kickoff to FinalWhistle
    given = events_only.tables["events"].select(["event_id", "x", "y"])
    assert given.equals(match.tables["events"].select(["event_id", "x", "y"]))


def _events_without_team_left(tmp_path: Path) -> Path:
    root = ET.parse(T10 / "events.xml").getroot()  # noqa: S314  # a repository fixture
    kickoffs = list(root.iter("KickOff"))
    assert kickoffs and all(k.get("TeamLeft") for k in kickoffs)  # the precondition: each kickoff gives a side
    for kickoff in kickoffs:
        del kickoff.attrib["TeamLeft"]
    path = tmp_path / "events.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def test_with_no_kickoff_side_the_keepers_alone_give_each_periods_direction(match, tmp_path):
    """The owner's decision of 2026-12-12 23:29 EST (option A): with no ``TeamLeft`` the keeper check alone orients
    each period (``keeper_only``), to the positions of the read with the kickoff side."""
    blank = read_dfl_match(T10 / "info.xml", _events_without_team_left(tmp_path), T10 / "positions.xml")
    periods = {
        p["period_id"]: (p["home_attacks_right"], p["direction_source"]) for p in blank.tables["periods"].to_pylist()
    }
    assert periods == {1: (False, "keeper_only"), 2: (True, "keeper_only")}
    for name in ("tracking", "officials_tracking"):
        assert blank.tables[name].equals(match.tables[name]), name
    positions = ["event_id", "x", "y", "end_x", "end_y"]
    assert blank.tables["events"].select(positions).equals(match.tables["events"].select(positions))
    assert (blank.report.unchecked_periods, blank.report.unoriented_periods) == (0, 0)


def test_with_no_kickoff_side_and_no_positions_file_each_position_is_null_and_counted(tmp_path):
    events_only = read_dfl_match(T10 / "info.xml", _events_without_team_left(tmp_path))
    periods = events_only.tables["periods"].to_pylist()
    assert [(p["home_attacks_right"], p["direction_source"]) for p in periods] == [(None, None), (None, None)]
    events = events_only.tables["events"].to_pylist()
    assert events and all(e[c] is None for e in events for c in ("x", "y", "end_x", "end_y"))
    assert (events_only.report.unchecked_periods, events_only.report.unoriented_periods) == (0, 2)
