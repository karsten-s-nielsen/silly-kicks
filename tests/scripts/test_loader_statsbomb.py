"""Tests for the pining ``statsbomb`` loader path (``scripts/_loader_pining.py``).

The heavy chain (raw events -> SPADL actions -> freeze-frame snapshots -> tracking frames +
visible_area) runs against the committed, redistributable open-360 golden slice at
``tests/datasets/statsbomb/three-sixty/`` (WWC2023, 6 freeze-frames). The network-only pining
fetch is exercised by an owner-run probe, not here.

The public ``load_matches`` 5-tuple contract and the parallel ``load_statsbomb_matches`` 6-tuple
are checked with a monkeypatched build (no network).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import scripts._loader_pining as L
from tests._sb_raw import with_a_made_shot, with_shots_with_no_xg

_360 = Path(__file__).resolve().parents[1] / "datasets" / "statsbomb" / "three-sixty"
_PATHS = {"events": _360 / "events.json", "freeze_frames": _360 / "frames.json", "metadata": _360 / "metadata.json"}
_MATCH_ID = 3893795  # the golden slice's real match id (see tests/datasets/statsbomb/README.md)


def _events() -> list[dict]:
    return json.loads((_360 / "events.json").read_text(encoding="utf-8"))


def _home_from_events() -> int:
    return int(next(e["team"]["id"] for e in _events() if e.get("team")))


def _write(tmp: Path, name: str, obj) -> Path:
    p = tmp / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def test_build_statsbomb_match_shapes():
    actions, frames, home, visible_area, report = L.build_statsbomb_match(_PATHS)

    assert len(actions) > 0
    assert home is not None
    # Freeze-frames carry no per-player temporal history -> speed is structurally unavailable.
    assert (frames["speed_source"] == "unavailable").all()
    # visible_area is one polygon per action that had a frame.
    assert {"action_id", "polygon"}.issubset(visible_area.columns)
    assert len(visible_area) > 0
    assert report is None


@pytest.mark.parametrize(("stated", "cell"), [("1", 1.0), ("2", 0.1)])
def test_build_statsbomb_match_threads_fidelity(tmp_path, stated, cell):
    """The fidelity in the ``metadata`` of the match file gives a pass its correction, in the actions and in the
    frames alike. The shots have their own."""
    match = json.loads(_PATHS["metadata"].read_text(encoding="utf-8"))
    match["metadata"] = {"xy_fidelity_version": stated, "shot_fidelity_version": "2"}
    actions, frames, *_ = L.build_statsbomb_match({**_PATHS, "metadata": _write(tmp_path, "m.json", match)})
    kick = _events()[0]["location"]
    ball = frames[frames["is_ball"]].iloc[0]
    expected = ((kick[0] - cell / 2) * 105 / 120, 68 - (kick[1] - cell / 2) * 68 / 80)
    assert (actions["start_x"].iloc[0], actions["start_y"].iloc[0]) == pytest.approx(expected)
    assert (ball["x"], ball["y"]) == pytest.approx(expected, abs=1e-4)


def _with_a_roster(tmp: Path, events: list[dict], *, nameless: int | None = None) -> pd.DataFrame:
    """The actions of these events, with a made lineup of their players. The name of ``nameless`` is a null."""
    pids = {e["player"]["id"] for e in events if e.get("player")}
    team = _home_from_events()
    name = next(e["team"]["name"] for e in events if (e.get("team") or {}).get("id") == team)
    lineup = [
        {
            "player_id": pid,
            "player_name": None if pid == nameless else f"P{pid}",
            "jersey_number": 1,
            "positions": [{"position": "Midfield"}, {"position": "Forward"}],  # the first one counts
        }
        for pid in pids
    ]
    roster = _write(tmp, "roster.json", [{"team_id": team, "team_name": name, "lineup": lineup}])
    return L.build_statsbomb_match({**_PATHS, "events": _write(tmp, "events.json", events), "roster": roster})[0]


def test_build_statsbomb_match_attaches_roster_identity(tmp_path):
    actions = _with_a_roster(tmp_path, _events())
    assert "player_name" in actions.columns
    assert actions["player_name"].notna().any()
    assert set(actions["player_position"].dropna()) == {"Midfield"} and set(actions["player_jersey"].dropna()) == {1}


def test_build_statsbomb_match_gives_the_provider_xg(tmp_path):
    actions = _with_a_roster(tmp_path, with_a_made_shot(_events()))
    assert actions.set_index("original_event_id")["xg"].dropna().to_dict() == {"made-shot": 0.1}


def test_a_file_that_holds_one_shot_two_times_loads(tmp_path):
    """The first row of the id gives both actions the xG. The names come from the lineup."""
    *events, shot = with_a_made_shot(_events())
    actions = _with_a_roster(tmp_path, [*events, shot, shot])
    shots = actions[actions["original_event_id"] == "made-shot"]
    assert shots["xg"].tolist() == [0.1, 0.1]
    assert shots["player_name"].tolist() == [f"P{shot['player']['id']}"] * 2


def test_a_shot_with_no_xg_and_a_player_with_no_name(tmp_path):
    """What the files do not hold is missing in the actions."""
    events = with_shots_with_no_xg(_events())
    nameless = events[-1]["player"]["id"]
    actions = _with_a_roster(tmp_path, events, nameless=nameless)
    xg = actions.set_index("original_event_id")["xg"]
    assert xg["made-shot"] == 0.1 and xg[["null-shot", "no-shot"]].isna().all()
    named = actions["player_name"].notna()
    assert named.any() and not named[actions["player_id"].eq(str(nameless))].any()


def test_load_matches_public_arity_unchanged(monkeypatch):
    monkeypatch.setattr(L, "_list_matches", lambda provider, tok, base: [{"id": "m1", "artifacts": {}}])
    fake = (pd.DataFrame({"action_id": [0]}), pd.DataFrame({"frame_id": [0]}), 7, None, None)
    monkeypatch.setattr(L, "_build_match_with_retry", lambda *a, **k: fake)

    out = list(L.load_matches(providers=["statsbomb"], token="x"))
    assert len(out) == 1
    assert len(out[0]) == 5  # (provider, match_id, actions, frames, home)


def test_load_statsbomb_matches_yields_visible_area(monkeypatch):
    monkeypatch.setattr(L, "_list_matches", lambda provider, tok, base: [{"id": "m1", "artifacts": {}}])
    va = pd.DataFrame({"action_id": [0], "polygon": [None]})
    fake = (pd.DataFrame({"action_id": [0]}), pd.DataFrame({"frame_id": [0]}), 7, va, None)
    monkeypatch.setattr(L, "_build_match_with_retry", lambda *a, **k: fake)

    out = list(L.load_statsbomb_matches(token="x"))
    assert len(out) == 1
    assert len(out[0]) == 6  # (provider, match_id, actions, frames, home, visible_area)
    assert out[0][5] is va
