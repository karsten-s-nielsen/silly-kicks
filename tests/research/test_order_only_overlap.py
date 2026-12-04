"""`order_only_overlap` (spec r15 section 5.2): the order-only SkillCorner restart rows and the phase windows.

For each "after"-only restart row B (an order-only time): does an earlier opener's 10 s window reach past B's time when
the phase reader skips B (option i)? And how many seconds would order-only windows label if they opened?"""

from __future__ import annotations

import json

import pytest

from tests.research._atr_fixtures import atr, events, pp, run, write_raw

M = atr("order_only_overlap")


def _match(b_frame: int):
    # p0 opens a corner window ("before" marker: 10.0 - 0.02 s); p1 carries an "after"-only free kick (p2's "before"
    # is not a free kick), so B is an order-only row at frame_start(p2) / 10 - 0.03 s
    return events([pp(100, 110, before="corner_for"), pp(115, 120, after="free_kick_for"), pp(b_frame, 400)])


def test_an_order_only_row_inside_an_open_window_is_counted():
    rows = M.match_rows(_match(250), "1")  # B at 24.97 s; the corner opened at 9.98 s: its window ended at 19.98 s
    s = M.summarize(rows, n_matches=1)[1]
    assert (s["oo_all"], s["oo_sp"], s["reach"]) == (1, 1, 0)
    near = M.summarize(M.match_rows(_match(150), "2"), n_matches=1)[1]  # B at 14.97 s, inside the window
    assert near["reach"] == 1 and near["reach_s"] == pytest.approx(9.98 + 10 - 14.97)


def test_order_only_window_seconds_end_at_the_next_opener():
    ev = events(
        [
            pp(100, 110, after="corner_for"),
            pp(140, 150),  # B (corner, order-only) at 13.97 s
            pp(180, 200, before="goal_kick_for"),  # the next opener at 17.98 s ends B's window
        ]
    )
    s = M.summarize(M.match_rows(ev, "3"), n_matches=1)[1]
    assert s["own_s"] == pytest.approx(17.98 - 13.97)


def test_a_throw_in_is_order_only_but_opens_no_window():
    ev = events([pp(100, 110, after="throw_in_for"), pp(140, 150)])
    s = M.summarize(M.match_rows(ev, "4"), n_matches=1)[1]
    assert (s["oo_all"], s["oo_sp"], s["own_s"]) == (1, 0, 0.0)


def test_the_pipeline_reads_the_raw_provider_dataset(tmp_path):
    data = tmp_path / "data"
    write_raw(
        data / "raw",
        {
            ("skillcorner", "1"): {"_events.parquet": _match(150)},
            ("skillcorner", "2"): {"_match.json": {"id": 2}},  # no events parquet: not a unit
        },
    )
    out = run("order_only_overlap", tmp_path, data, ["--dataset", "raw"])
    values = json.loads((out / "order_only_overlap.json").read_text(encoding="utf-8"))
    assert values["matches"] == 1 and values["reach"] == 1
    assert "matches 1" in (out / "order_only_overlap.out").read_text(encoding="utf-8")
