"""`sc_penalty_check` (spec r15 section 4.17): what the SkillCorner data gives for a derived penalty row.

Per penalty marker: the class ("after" on the marked possession, or "before_only" on the next one), the outcome by the
running score, the team by the marker side, and from the tracking the kick (the last rest of at least 0.5 s within
0.5 m, within 1.5 m of a penalty mark, then a detected frame more than 2 m away within 1 s), the taker and the
defending goalkeeper at the kick."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.research._atr_fixtures import atr, events, pp, run, tracking, write_raw

M = atr("sc_penalty_check")

META = {
    "pitch_length": 105,
    "home_team": {"id": 1},
    "away_team": {"id": 2},
    "home_team_side": ["left_to_right", "right_to_left"],
    "players": [
        {"id": 10, "team_id": 1, "player_role": {"acronym": "CF"}},
        {"id": 20, "team_id": 2, "player_role": {"acronym": "GK"}},
    ],
}


def _events():
    return events(
        [
            pp(0, 100, team=1, player=10, after="penalty_for", score=(0, 0)),
            pp(200, 260, team=2, player=20, score=(0, 1)),  # the home side scored: the running score rose
            pp(300, 320, team=2, player=20, before="penalty_against", score=(0, 1)),
        ]
    )


def _tracking():
    f = np.arange(100, 331)
    x = np.where(f < 150, 0.0, 41.5)
    y = np.where(f < 150, 20.0, 0.0)
    x = np.where(f >= 160, 41.5 + 3.0 * (f - 159), x)  # released toward the attacked (right) goal
    y = np.where(f >= 250, 30.0, y)
    players = [
        [
            {"x": 41.0, "y": 0.5, "player_id": 10, "is_detected": True},
            {"x": 52.0, "y": 0.3, "player_id": 20, "is_detected": True},
        ]
        if fr == 159
        else []
        for fr in f
    ]
    return tracking(f.tolist(), x.tolist(), y.tolist(), [True] * len(f), players)


def test_the_count_rule_classes_and_the_team():
    rows = M.match_rows(_events(), META, _tracking(), "1")
    assert rows["cls"].tolist() == ["after", "before_only"]
    first = rows.iloc[0]
    assert (bool(first["scored"]), bool(first["score_team_is_h1"]), first["follower"]) == (True, True, "none")
    assert pd.isna(rows.iloc[1]["scored"]) or not rows.iloc[1]["scored"]


def test_the_kick_the_taker_and_the_goalkeeper():
    r = M.match_rows(_events(), META, _tracking(), "1").iloc[0]
    assert bool(r["found"]) and r["rest_s"] == 1.0 and r["d_mark"] == 0.0 and bool(r["mark_is_attacked_end"])
    assert (r["wait_s"], r["to_b_s"]) == pytest.approx((5.9, 4.1))
    assert bool(r["toward_goal"]) and bool(r["ball_in_goal"])
    assert r["taker_dist"] == pytest.approx(np.hypot(0.5, 0.5)) and bool(r["taker_team_is_h1"])
    assert not bool(r["taker_is_gk"]) and bool(r["gk_in_data"]) and r["gk_to_line"] == pytest.approx(0.5)


def test_a_match_without_tracking_reads_no_kick():
    rows = M.match_rows(_events(), META, None, "1")
    assert not rows["has_tracking"].any() and not rows["found"].any()


def test_the_pipeline_writes_the_table(tmp_path):
    data = tmp_path / "data"
    write_raw(
        data / "raw",
        {
            ("skillcorner", "1"): {
                "_events.parquet": _events(),
                "_metadata.json": META,
                "_tracking.parquet": _tracking(),
            },
            ("skillcorner", "2"): {"_match.json": {"id": 2}},  # a cache folder without events: counted, no penalty
        },
    )
    out = run("sc_penalty_check", tmp_path, data, ["--dataset", "raw"])
    table = pd.read_parquet(out / "sc_penalty_check.parquet")
    assert len(table) == 2 and table["found"].tolist() == [True, False]
    values = json.loads((out / "sc_penalty_check.json").read_text(encoding="utf-8"))
    assert (values["matches"], values["penalties"], values["matches_with_one"]) == (2, 2, 1)
    assert values["team_ok"] == 1 and values["n_scored"] == 1
