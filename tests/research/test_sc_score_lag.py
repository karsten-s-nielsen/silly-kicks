"""`sc_score_lag` (spec r15 section 4.15): the running-score effect rule and its lag, on the raw SkillCorner events.

The new score takes effect at the row time of the possession AFTER the first possession whose running score rose;
an effect before the goal proxy (``frame_end`` of the goal-marked possession) must not happen (0 on clean data)."""

from __future__ import annotations

import json

from tests.research._atr_fixtures import atr, events, pp, run, write_raw

M = atr("sc_score_lag")


def _clean():
    # s=1 carries the goal marker; the score rises at s+1 (the kick-off possession K); E = frame_end(s+2)
    return events(
        [
            pp(0, 50, score=(0, 0)),
            pp(60, 100, score=(0, 0), after="goal_for"),
            pp(200, 230, score=(1, 0)),
            pp(240, 300, score=(1, 0)),
        ]
    )


def test_a_goal_with_a_rise_at_the_kick_off_possession():
    rows = M.match_rows(_clean(), "1")
    (r,) = rows.to_dict("records")
    assert (r["found"], r["rise_at"]) == (True, 1)
    assert r["after_goal_s"] == (300 - 100) / 10.0
    assert r["live_lag_s"] == (300 - 200) / 10.0


def test_the_effect_before_the_goal_count_is_zero_clean_and_not_zero_with_the_defect():
    clean = M.summarize(M.match_rows(_clean(), "1"))[1]
    assert clean["n_effect_before_goal"] == 0
    # the defect: the score already rose two possessions before the goal-marked one, so E lies before its frame_end
    ev = events(
        [
            pp(0, 50, score=(0, 0)),
            pp(60, 80, score=(1, 0)),
            pp(90, 95, score=(1, 0)),
            pp(100, 140, score=(1, 0), after="goal_for"),
            pp(200, 230, score=(1, 0)),
        ]
    )
    bad = M.summarize(M.match_rows(ev, "2"))[1]
    assert bad["n_effect_before_goal"] == 1 and bad["rise_at"] == {"-2": 1}


def test_a_decreasing_score_flags_the_match_and_reads_no_goal():
    ev = events([pp(0, 50, score=(1, 0), after="goal_for"), pp(60, 100, score=(0, 0)), pp(110, 120)])
    rows = M.match_rows(ev, "3")
    assert rows["decreasing"].tolist() == [True]
    assert M.summarize(rows)[1]["decreasing_matches"] == 1


def test_a_goal_at_the_period_end_is_not_read():
    ev = events([pp(0, 50), pp(60, 100, after="goal_for"), pp(200, 230, period=2, score=(1, 0))])
    assert M.match_rows(ev, "4").empty


def test_the_pipeline_reads_the_raw_provider_dataset(tmp_path):
    data = tmp_path / "data"
    write_raw(data / "raw", {("skillcorner", "1"): {"_events.parquet": _clean(), "_tracking.parquet": b"unread"}})
    out = run("sc_score_lag", tmp_path, data, ["--dataset", "raw"])
    values = json.loads((out / "sc_score_lag.json").read_text(encoding="utf-8"))
    assert values["n_goals_with_rise"] == 1 and values["n_effect_before_goal"] == 0
    text = (out / "sc_score_lag.out").read_text(encoding="utf-8")
    assert "effect before the goal proxy (E < frame_end(s)): 0" in text and text.rstrip().endswith("DONE")
