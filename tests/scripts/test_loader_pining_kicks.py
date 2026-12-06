"""The loader applies the time step and maps the kicks to the SkillCorner spans (ADR-135; action-time repair spec r15
sections 4.3, 4.9).

`_build_match` calls `sync_action_times` once per match with frames; for SkillCorner it maps each `"kick"` row to
its gap and side (`_action_time.skillcorner_kick_map`, keyed by spec section 4.18; the loader and the
moved acceptance check share it), checks each kick against `restart_gaps` of the
pre-step table, and passes the mapping to `skillcorner_stoppage_spans`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts._loader_pining as lp
import scripts._raw_build as rb  # the builders' own module (moved out of the loader, refit 4.144.0)
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking import _action_time

_T = spadlconfig.actiontype_id


def _frames(t0: float, t1: float, *, period: int = 1) -> pd.DataFrame:
    t = np.round(np.arange(t0, t1 + 1e-9, 0.1), 2)
    return pd.DataFrame(
        {
            "game_id": 1,
            "period_id": period,
            "frame_id": (t * 10).astype("int64"),
            "time_seconds": t,
            "is_ball": True,
            "x": 50.0,
            "y": 34.0,
        }
    )


def _pre(rows: list[dict]) -> pd.DataFrame:
    base = {
        "game_id": 1,
        "period_id": 1,
        "action_provenance": "native",
        "time_source": "tracking",
        "type_id": _T["pass"],
        "result_id": spadlconfig.result_id["success"],
    }
    df = pd.DataFrame([base | r for r in rows])
    df["action_id"] = np.arange(len(df))
    return df


def _events(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"event_type": "player_possession", "event_id": i, "game_interruption_before": b,
             "game_interruption_after": a}
            for i, b, a in rows
        ]
    )  # fmt: skip


def _corner(source: str, t: float) -> dict:
    return {
        "time_seconds": t,
        "original_event_id": "b",
        "type_id": _T["corner_crossed"],
        "action_provenance": "derived",
        "time_source": source,
    }


def test_kick_map_side_before_when_b_carries_the_kinds_marker() -> None:
    pre = _pre(
        [
            {"time_seconds": 10.0, "original_event_id": "a"},
            _corner("placeholder", 39.98),
            {"time_seconds": 45.0, "original_event_id": "b"},
        ]
    )
    post = pre.copy()
    post.loc[1, ["time_seconds", "time_source"]] = [33.0, "kick"]
    events = _events([("a", None, "corner_for"), ("b", "corner_for", None)])
    kicks, outside = _action_time.skillcorner_kick_map(pre, post, _frames(0.0, 60.0), events)
    assert kicks == {("b", "corner"): (330, "before")}
    assert outside == 0


def test_kick_map_side_after_for_an_after_only_restart() -> None:
    pre = _pre(
        [
            {"time_seconds": 10.0, "original_event_id": "a"},
            _corner("order_only", 39.97),
            {"time_seconds": 45.0, "original_event_id": "b"},
        ]
    )
    post = pre.copy()
    post.loc[1, ["time_seconds", "time_source"]] = [33.0, "kick"]
    events = _events([("a", None, "corner_for"), ("b", "goal_kick_for", None)])
    kicks, _ = _action_time.skillcorner_kick_map(pre, post, _frames(0.0, 60.0), events)
    assert kicks == {("b", "corner"): (330, "after")}


def test_kick_map_side_period_end_for_a_period_end_penalty() -> None:
    pen = {
        "time_seconds": 2700.01,
        "original_event_id": "a",
        "type_id": _T["shot_penalty"],
        "action_provenance": "derived",
        "time_source": "order_only",
    }
    pre = _pre([{"time_seconds": 2700.0, "original_event_id": "a"}, pen])
    post = pre.copy()
    post.loc[1, ["time_seconds", "time_source"]] = [2705.0, "kick"]
    events = _events([("a", None, "penalty_for")])
    kicks, _ = _action_time.skillcorner_kick_map(pre, post, _frames(2690.0, 2712.0), events)
    assert kicks == {("a", "penalty"): (27050, "period_end")}


def test_kick_map_counts_a_kick_outside_its_gap() -> None:
    pre = _pre(
        [
            {"time_seconds": 10.0, "original_event_id": "a"},
            _corner("placeholder", 39.98),
            {"time_seconds": 45.0, "original_event_id": "b"},
        ]
    )
    post = pre.copy()
    post.loc[1, ["time_seconds", "time_source"]] = [42.0, "kick"]  # after b's reception: a defect
    events = _events([("a", None, "corner_for"), ("b", "corner_for", None)])
    kicks, outside = _action_time.skillcorner_kick_map(pre, post, _frames(0.0, 60.0), events)
    assert outside == 1
    assert kicks == {}


def test_build_match_idsse_applies_the_step(monkeypatch: pytest.MonkeyPatch) -> None:
    actions = _pre([{"time_seconds": 10.0, "original_event_id": "e0", "time_source": "event"}])
    frames = _frames(0.0, 30.0)
    monkeypatch.setattr(rb, "_build_idsse", lambda *a, **k: (actions, frames, "home"))
    monkeypatch.setattr(
        _action_time,
        "align_events_to_frames",
        lambda acts, _f, **_k: pd.DataFrame({"action_id": acts["action_id"], "elastic_frame_id": [120]}),
    )
    monkeypatch.setattr("silly_kicks.tracking._stoppages.with_stoppage_state", lambda fr, spans=None: fr)
    out, *_ = lp._build_match("idsse", "m", {}, None)
    assert out["time_source"].tolist() == ["elastic"]
    assert out["time_seconds"].tolist() == [pytest.approx(12.0)]


def test_build_match_gradientsports_rows_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    actions = _pre(
        [{"time_seconds": 10.0, "original_event_id": "e0"}, {"time_seconds": 12.0, "original_event_id": "e1"}]
    )
    frames = _frames(0.0, 30.0)
    monkeypatch.setattr(rb, "_build_gradientsports", lambda *a, **k: (actions, frames, "home"))
    out, *_ = lp._build_match("gradientsports", "m", {}, None)
    pd.testing.assert_frame_equal(out.reset_index(drop=True), actions.reset_index(drop=True), check_dtype=False)


@pytest.mark.parametrize(
    ("source", "t", "b_marker"), [("placeholder", 39.98, "corner_for"), ("order_only", 39.97, None)]
)
def test_no_kick_rows_map_nothing(source: str, t: float, b_marker: str | None) -> None:
    pre = _pre(
        [
            {"time_seconds": 10.0, "original_event_id": "a"},
            _corner(source, t),
            {"time_seconds": 45.0, "original_event_id": "b"},
        ]
    )
    events = _events([("a", None, "corner_for"), ("b", b_marker, None)])
    assert _action_time.skillcorner_kick_map(pre, pre.copy(), _frames(0.0, 60.0), events) == ({}, 0)
