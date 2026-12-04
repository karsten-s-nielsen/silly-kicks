"""`corner_kick_check` (spec r15 sections 4.4 to 4.6): the corner kick time from the library engines against the
ball-at-rest rule.

Bracket: SkillCorner = [``frame_end`` of the possession before the restart, ``frame_start`` of the first possession]
(the event frame ids are the tracking frame ids); Gradient Sports / idsse = [t - 2 s, t + 4 s] around the corner row.
The check: the last run of at least 0.5 s within 0.5 m whose first point is within 2 m of a flag, then a frame more
than 2 m away within 1 s (SkillCorner: only raw-detected ball frames count)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.research._atr_fixtures import atr, events, frames, pp, run, tracking, write_raw, write_stage

M = atr("corner_kick_check")
F0 = 1000


def _ball():
    f = np.arange(F0, F0 + 200)
    x = np.where(f < F0 + 50, 50.0, 0.5)
    y = np.where(f < F0 + 50, 30.0, 0.5)
    x = np.where(f >= F0 + 60, 0.5 + 3.0 * (f - (F0 + 59)), x)  # at rest at the corner flag 5.0-5.9 s, then kicked
    return f, x, y


def _sc_stage():
    f, x, y = _ball()
    players = {7: (1, np.full(len(f), 1.0), np.full(len(f), 1.0)), 8: (2, np.full(len(f), 20.0), np.full(len(f), 20.0))}
    return frames(f, x, y, players)


def _sc_raw(detected=True):
    f, x, y = _ball()
    ev = events([pp(F0 + 10, F0 + 40, team=2), pp(F0 + 70, F0 + 90, team=1, before="corner_for"), pp(F0 + 95, F0 + 99)])
    track = tracking(f.tolist(), (x - 52.5).tolist(), (y - 34.0).tolist(), [detected] * len(f))
    return {"_events.parquet": ev, "_tracking.parquet": track}


def test_the_rest_rule_finds_the_last_rest_at_a_flag():
    f, x, y = _ball()
    t = (f - F0) / 10.0
    t_rest, at_corner = M.rest_release(t, x, y, np.ones(len(t), bool), 4.0, 7.0, 10.0)
    assert at_corner and t_rest == pytest.approx(5.9)
    none, flag = M.rest_release(t, x, y, np.zeros(len(t), bool), 4.0, 7.0, 10.0)  # no detected frame: no rest
    assert np.isnan(none) and not flag


def test_a_skillcorner_corner_bracket_and_its_team():
    stage = _sc_stage()
    ftime = M.frame_index(stage)
    br = M.sc_brackets(_sc_raw()["_events.parquet"], ftime)
    (r,) = br.to_dict("records")
    assert (r["side"], str(r["restart_team"]), r["bracket_state"]) == ("for", "1", "ok")
    assert (r["lo"], r["hi"]) == pytest.approx((4.0, 7.0))


def test_the_pipeline_on_a_skillcorner_and_an_uncached_match(tmp_path):
    data = tmp_path / "data"
    write_stage(data / "stage", {"skillcorner__1": (_sc_stage(), pd.DataFrame({"type_id": [0]})),
                                 "skillcorner__2": (_sc_stage(), pd.DataFrame({"type_id": [0]}))})  # fmt: skip
    write_raw(data / "raw", {("skillcorner", "1"): _sc_raw()})  # match 2 has no raw files
    out = run("corner_kick_check", tmp_path, data, ["--dataset", "stage", "--probe-dataset", "raw"])
    one = pd.read_parquet(out / "skillcorner__1.parquet")
    assert one["t_rest"].tolist() == pytest.approx([5.9]) and one["share_ball_detected"].tolist() == [1.0]
    two = pd.read_parquet(out / "skillcorner__2.parquet")
    assert two["bracket_state"].tolist() == ["no_cached_events"]
    assert "skillcorner__1.parquet 1" in (out / "corner_kick_check.out").read_text(encoding="utf-8")
    combined = pd.read_parquet(
        out / "corner_kick_check.parquet"
    )  # one table of every match: a later check's campaign input
    assert len(combined) == sum(len(pd.read_parquet(f)) for f in out.glob("*__*.parquet"))
