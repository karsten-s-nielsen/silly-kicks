"""`restart_release_reach` (spec r15 section 4.4): how often the SkillCorner ball track shows the kick of a restart.

For each first possession after a restart marker, in the 15 s before its ``frame_start`` (not earlier than the end of
the possession before it): the last rest run (5 detected frames within 0.5 m of the run's first point) and whether a
release follows (the next frame detected, and a detected frame more than 2 m away within 1 s)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.research._atr_fixtures import atr, events, pp, run, tracking, write_raw

M = atr("restart_release_reach")


def _ball():
    f = np.arange(200)
    x = np.where(f < 100, f * 1.0, np.where(f < 110, 10.0, 10.0 + 3.0 * (f - 109)))
    return tracking(f.tolist(), x.tolist(), [0.0] * 200, [True] * 200)


def _events():
    return events([pp(0, 50), pp(120, 140, before="corner_for"), pp(141, 160, before="throw_in_against")])


def test_a_rest_then_release_is_seen_with_its_gap():
    rows = M.match_rows(_events(), _ball(), "1")
    corner = rows[rows["kind"] == "corner"].iloc[0]
    assert (corner["side"], bool(corner["rest"]), bool(corner["seen"])) == ("for", True, True)
    assert corner["gap_s"] == pytest.approx((120 - 109) / 10.0)  # the release frame is the rest run's last frame


def test_a_restart_without_room_for_a_rest_run_reads_no_rest():
    rows = M.match_rows(_events(), _ball(), "1")
    throw = rows[rows["kind"] == "throw_in"].iloc[0]  # its window is 140..141: fewer than 6 frames
    assert (bool(throw["rest"]), bool(throw["seen"]), throw["share_det"]) == (False, False, 0.0)


def test_a_moving_ball_has_no_rest():
    f = np.arange(200)
    moving = tracking(f.tolist(), (f * 1.0).tolist(), [0.0] * 200, [True] * 200)
    rows = M.match_rows(_events(), moving, "1")
    assert not rows["rest"].any()
    s = M.summarize(rows, n_matches=1)[1]
    assert s["by_kind"]["corner"]["rest_seen"] == 0.0


def test_the_pipeline_reads_events_and_tracking(tmp_path):
    data = tmp_path / "data"
    write_raw(
        data / "raw",
        {
            ("skillcorner", "1"): {"_events.parquet": _events(), "_tracking.parquet": _ball()},
            ("skillcorner", "2"): {"_events.parquet": _events()},  # no tracking: not a unit
        },
    )
    out = run("restart_release_reach", tmp_path, data, ["--dataset", "raw"])
    values = json.loads((out / "restart_release_reach.json").read_text(encoding="utf-8"))
    assert (values["matches_read"], values["restarts"]) == (1, 2)
    assert values["by_kind"]["corner"]["release_seen"] == 1.0
    assert (out / "restart_release_reach.out").read_text(encoding="utf-8").startswith("matches read 1 | restarts 2")
