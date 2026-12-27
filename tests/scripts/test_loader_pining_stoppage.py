"""The loader adds the stoppage columns to every tracking provider's frames (scripts/_loader_pining.py; ADR-130)."""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pytest

import scripts._loader_pining as lp
import silly_kicks.spadl.config as spc


def _frames(n=10):
    rows = []
    for f in range(n):
        base = {"game_id": 1, "period_id": 1, "frame_id": f, "time_seconds": f * 1.0, "ball_state": "alive"}
        rows += [{**base, "is_ball": True, "x": 50.0, "y": 30.0}, {**base, "is_ball": False, "x": 40.0, "y": 30.0}]
    return pd.DataFrame(rows)


def _actions():
    ids = [spc.actiontype_id[t] for t in ("pass", "throw_in", "pass")]
    return pd.DataFrame({"game_id": 1, "period_id": 1, "time_seconds": [1.0, 4.0, 8.0], "type_id": ids, "result_id": 1})


def _event_tables():
    """Two possessions with a throw-in between them, and two rows of one event id. No table is in the file's order."""
    key = {"event_id": ["b", "a", "a"], "copy_index": [0, 1, 0]}
    marks = {
        "frame_end": [8, 2, 2],
        "game_interruption_after": [None, None, "throw_in_against"],
        "game_interruption_before": ["throw_in_for", None, None],
    }
    facts = {"period_id": [1, 1, 1], "team_id": ["7", "8", "8"], "player_id": ["70", "80", "80"]}
    kinds = {"type": ["player_possession", "off_ball_run", "player_possession"], "frame_id": [6, 1, 1]}
    events = pa.table({**key, "sequence": [2, 1, 0], **facts, **kinds})
    return {"events": events, "events_skillcorner": pa.table({**key, "game_id": ["m"] * 3, **marks}).take([2, 0, 1])}


def test_the_skillcorner_events_have_the_names_and_the_order_of_their_file():
    rows = lp.skillcorner_events(_event_tables())
    assert rows["event_type"].tolist() == ["player_possession", "off_ball_run", "player_possession"]
    assert rows[["frame_start", "frame_end", "period"]].to_numpy().tolist() == [[1, 2, 1], [1, 2, 1], [6, 8, 1]]
    after = rows["game_interruption_after"]
    assert after[0] == "throw_in_against" and after[1:].isna().all()  # the first copy alone has it


@pytest.mark.parametrize("provider", ["idsse", "skillcorner", "gradientsports"])
def test_build_match_adds_the_stoppage_columns(monkeypatch, provider):
    monkeypatch.setattr(lp, "_build_idsse", lambda *a, **k: (_actions(), _frames().assign(ball_state="dead"), 1))
    monkeypatch.setattr(lp, "_build_skillcorner", lambda *a, **k: (_actions(), _frames(), 1, None))
    monkeypatch.setattr(lp, "_build_gradientsports", lambda *a, **k: (_actions(), _frames(), 1))
    monkeypatch.setattr(lp, "typed_tables", lambda provider, paths, *, store: _event_tables())
    _actions_out, frames, *_ = lp._build_match(provider, "m", {"metadata": "m.json", "events": "e.csv"}, None)
    state = frames[frames["is_ball"]].set_index("frame_id")["stoppage_state"]
    source = set(frames["stoppage_source"])
    if provider == "idsse":
        assert set(state) == {"dead"} and source == {"ball_state"}
    elif provider == "skillcorner":
        assert state[3] == "dead" and state[6] == "unknown" and state[9] == "dead"  # the marker pair; after the last
    else:
        assert state[2] == "dead" and state[5] == "live" and state[9] == "dead"  # [1 s, 4 s) dead by the restart
    assert set(frames["ball_state"]) == ({"dead"} if provider == "idsse" else {"alive"})
