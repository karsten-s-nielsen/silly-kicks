"""The page of the measured error, on a record with two cameras and three constructs."""

from __future__ import annotations

import copy
import re

import numpy as np
import pandas as pd
import pytest

from scripts import _coordination_thresholds as thr
from scripts._coordination_hypotheses import halves_with_a_value
from scripts._coordination_report import render_camera_error, render_report

_STRETCH = "column=coord_rsi_mean_m|axis=x"
_BIN = "column=coord_rp_hist_bin_p000|level=team_team|signal_a=spread|signal_b=spread|axis=scalar"
_ANGLE = "column=coord_rp_mean_deg|level=team_team|signal_a=spread|signal_b=spread|axis=scalar"


def _cell(error: float, spread: float, rows: int = 300, matches: int = 7) -> dict:
    return {"error": error, "interval": [error / 2, error * 2], "spread": spread, "rows": rows, "matches": matches}


def _bar(bar: float, family: str, **matches) -> dict:
    return {
        "bar": bar,
        "family": family,
        "rows": {str(bar): _cell(0.62, 1.8)},
        "matches": matches,
        "one_match_out": [0.2, bar],
    }


def _camera(width: float, share: float, cutoff: float, gap: float) -> dict:
    none = {"rest": 0.0, "rest_agreed": None, "signed": None}
    cells = {"0.4": _cell(0.62, 1.8), "0.5": {"rows": 40, "matches": 4}, "halves": _cell(0.31, 1.2)}
    return {
        "width": {"width_m": width, "share": share, "why": None},
        "cutoff_hz": cutoff,
        "analysis_hz": 10.0,
        "max_detection_gap_s": gap,
        "bars": {
            _STRETCH: _bar(0.4, "rsi", **{"0.7": {"error": 0.9, "limit": 0.6}, "0.8": {"error": 0.2, "limit": 0.6}}),
            _BIN: _bar(1.0, "relative_phase"),
            _ANGLE: _bar(1.0, "relative_phase"),
        },
        "measured": {
            _STRETCH: {**none, "cells": cells, "signed": 0.27, "sign_right": 0.93},
            _BIN: {**none, "cells": {}, "rest": 0.86, "rest_agreed": 0.97},
            _ANGLE: {**none, "cells": {}},
        },
    }


@pytest.fixture
def record() -> dict:
    return {
        "cameras": {"skillcorner": _camera(41.5, 0.62, 0.89, 5.0), "gradientsports": _camera(33.0, 0.51, 1.55, 5.0)}
    }


def _lines(page: str, *words: str) -> list[str]:
    return [line for line in page.splitlines() if all(w in line for w in words)]


def test_each_camera_has_a_table_of_its_own(record):
    page = render_camera_error(record)
    first, second = page.index("## skillcorner"), page.index("## gradientsports")
    assert first < second
    for text, words in (
        (page[first:second], ("41.5 m", "62.0%", "0.89 Hz", "10 samples a second", "gap of 5 s")),
        (page[second:], ("33.0 m", "51.0%", "1.55 Hz", "10 samples a second", "gap of 5 s")),
    ):
        assert all(w in text for w in words) and len(_lines(text, "`coord_rp_mean_deg`, degrees")) == 1
    assert "0.89" not in page[second:] and "1.55" not in page[first:second]


def test_a_cell_gives_the_error_and_the_spread(record):
    cells = _lines(render_camera_error(record), "`coord_rsi_mean_m`, m | x")[0].split(" | ")
    assert (cells[6], cells[7]) == ("0.62 of 1.8", "-")  # the tenth from 0.5 has rows of four matches


def test_whole_halves_have_a_cell_of_their_own(record):
    assert _lines(render_camera_error(record), "`coord_rsi_mean_m`, m | x")[0].split(" | ")[12] == "0.31 of 1.2"


def test_each_entry_below_one_has_its_interval_and_its_range(record):
    page = render_camera_error(record)
    entries = page[page.index("### Each entry below 1.0, skillcorner") : page.index("## gradientsports")]
    entry = _lines(entries, "| `")
    assert len(entry) == 1 and "0.62 (0.31 to 1.24) | 1.8 | 300 | 7 | 0.2 to 0.4" in entry[0]
    assert "0.7 fails for a match; the sign is right in 93%" in entry[0] and "0.8 fails" not in entry[0]


def test_the_page_says_what_an_empty_tenth_does_not_mean(record):
    says = "A bin that is empty with and without the camera is no measured agreement of a value. "
    says += "Read the error of the other rows."
    assert render_camera_error(record).count(says) == 2


def test_the_page_says_what_each_column_means_before_the_first_table(record):
    page = render_camera_error(record)
    for word in ("Of", "from 0.4", "Error", "Spread", "Bar", "Signed error", "At rest", "One match out"):
        assert len([line for line in page[: page.index("## ")].splitlines() if line.startswith(f"- **{word}**: ")]) == 1


def test_a_camera_with_no_width_has_a_line_and_no_table(record):
    record = copy.deepcopy(record)
    record["cameras"]["gradientsports"] = {"width": {"width_m": None, "share": None, "why": "no match with events"}}
    text = render_camera_error(record).partition("## gradientsports")[2]
    assert "No width: no match with events. Each bar is 1.0." in text and "|" not in text


def test_a_resting_construct_says_so(record):
    page = render_camera_error(record)
    assert _lines(page, "`coord_rp_hist_bin_p000`")[0].endswith("| 1.0 | - | 86%, agrees on 97% |")
    assert _lines(page, "`coord_rsi_mean_m`, m | x")[0].endswith("| 0.4 | 0.27 | 0% |")


_NOW = {f"H{k}": {"pass": None if k == 6 else k % 2 == 0} for k in range(1, 8)}
_IDSSE = {"halves": 14, "matches": 7}


def _report(**halves: dict) -> str:
    rest = {"gated_pass": False, "column_summary": {}, "honesty": [], "liveness": {"n_dead": 29}}
    return render_report({"hypotheses": _NOW, "halves_with_a_value": halves, **rest})


def test_each_hypothesis_has_its_old_and_its_new_verdict():
    """The verdicts of October are words of the page. A page that read the committed results would differ in the next
    run with the same numbers."""
    old, new = ("PASS", "PASS", "FAIL", "FAIL", "PASS", None, "FAIL"), ("FAIL", "PASS") * 2 + ("FAIL", None, "FAIL")
    verdicts = enumerate(zip(old, new, strict=True), 1)
    want = [["", f"H{k}", a or "descriptive", b or "descriptive", ""] for k, (a, b) in verdicts]
    head, *rows = ([part.strip() for part in line.split("|")] for line in _lines(_report(idsse=_IDSSE), "| H"))
    assert head == ["", "Hypothesis", "What it says", "October 2026", "This run", ""]
    assert [[*row[:2], *row[3:]] for row in rows] == want


def test_a_reader_learns_what_each_hypothesis_says():
    """A verdict beside "H3" alone tells a reader nothing."""
    page = _report(idsse=_IDSSE)
    says = [line.split("|")[2].strip() for line in _lines(page, "| H")[1:]]
    assert len(set(says)) == 7 and all(re.search(r"\(\w+ 20\d\d\)$", text) for text in says)  # each with its study
    assert _lines(page, "PASS:", "FAIL:")


def test_a_half_counts_where_the_two_teams_have_a_value():
    made = [("a", 1, "x", 0.5), ("a", 1, "y", 0.4), ("a", 2, "x", 0.5), ("b", 1, "x", np.nan), ("c", 1, "x", 0.1)]
    pair = pd.DataFrame(made, columns=["match_id", "period_id", "axis", "coord_rp_resultant_length"])
    pair = pair.assign(level="team_team", window_kind="period", provider="idsse")
    others = [pair.assign(period_id=3, level="dyad"), pair.assign(period_id=4, window_kind="possession")]
    got = halves_with_a_value(pd.concat([pair, *others], ignore_index=True))
    assert got == {"idsse": {"halves": 3, "matches": 2}} and halves_with_a_value(pd.DataFrame()) == {}


def test_the_report_says_which_halves_the_hypotheses_rest_on():
    page = _report(idsse=_IDSSE)
    assert "They rest on 14 halves of 7 matches of idsse. 7 matches do not tell teams apart." in page.splitlines()
    more = _report(idsse=_IDSSE, skillcorner={"halves": 1, "matches": 1})
    assert "They rest on 14 halves of 7 matches of idsse, 1 halves of 1 matches of skillcorner." in more.splitlines()


def test_a_reader_learns_what_the_reliability_numbers_say():
    """Each word of the part has its meaning there, with the limits of the code. No mark of a spec stands there."""
    part = _report(idsse=_IDSSE).partition("## Reliability per column")[2]
    for says in (
        "1 means that each team, player or pair has the same value in both halves of a match",
        "0 means that the value in one half says nothing about the other half",
        "For angles that spread widely, a number between 0 and 1 reads lower than for a length",
        f"fewer than {thr.RELIABILITY_MIN_N_GROUPS} teams, players or pairs have two values",
        "the angles have no main direction",
        f"wider than {2 * thr.RELIABILITY_MAX_CI_HALFWIDTH:g}",
        "No other value takes its place",
        "Metric columns with no value, or with one value in all rows: 29. `metrics.json` names them",
    ):
        assert says in " ".join(part.replace("\n> ", " ").split())
    assert not re.search(r"A-\d\d|[Dd]ead metric", part)
