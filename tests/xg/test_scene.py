"""The shot scene: one row per (shot, player) in goal-relative coordinates of the attacked goal, from tracking frames
(the last frame at or before the shot) or from a StatsBomb shot freeze frame (the library xG spec, section 5.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import silly_kicks.spadl.config as spadlconfig
from silly_kicks.providers.statsbomb import parse_shot_freeze_frames
from silly_kicks.spadl.statsbomb import _convert_locations
from silly_kicks.xg import shot_scenes_from_frames, shot_scenes_from_freeze_frames
from silly_kicks.xg._scene import SHOT_SCENE_COLUMNS

SHOT = spadlconfig.actiontype_id["shot"]
PASS = spadlconfig.actiontype_id["pass"]

# Team 100 attacks the x=105 end (its keeper stands at x=3); team 200 defends it (its keeper at x=103).
_PLAYERS = [  # (player_id, team_id, is_goalkeeper, x, y)
    (9, 100, False, 90.0, 30.0),  # the shooter
    (10, 100, False, 96.0, 40.0),
    (199, 100, True, 3.0, 34.0),
    (201, 200, False, 95.0, 32.0),
    (202, 200, False, 98.0, 36.0),
    (299, 200, True, 103.0, 34.0),
]


def _frame(frame_id: int, t: float, *, shift: float = 0.0, ball=(90.0, 30.0)) -> pd.DataFrame:
    rows: list[dict[str, object]] = [
        dict(player_id=pid, team_id=team, is_goalkeeper=gk, is_ball=False, x=x + shift, y=y)
        for pid, team, gk, x, y in _PLAYERS
    ]
    rows.append(dict(player_id=pd.NA, team_id=np.nan, is_goalkeeper=False, is_ball=True, x=ball[0], y=ball[1]))
    out = pd.DataFrame(rows)
    out["player_id"] = out["player_id"].astype("Int64")
    out.insert(0, "time_seconds", t)
    out.insert(0, "frame_id", frame_id)
    out.insert(0, "period_id", 1)
    out.insert(0, "game_id", 1)
    return out


def _frames(*frames: pd.DataFrame, provider: str = "sportec") -> pd.DataFrame:
    out = pd.concat(frames, ignore_index=True)
    out["source_provider"] = provider
    return out


def _actions(t: float = 10.0, *, team=100) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [1, 1],
            "period_id": [1, 1],
            "action_id": [0, 1],
            "original_event_id": ["pass-1", "shot-1"],
            "time_seconds": [t - 2.0, t],
            "team_id": [100, team],
            "player_id": [10, 9],
            "type_id": [PASS, SHOT],
            "start_x": [70.0, 90.0],
            "start_y": [40.0, 30.0],
        }
    )


def _scene(scenes: pd.DataFrame, action_id: int = 1) -> pd.DataFrame:
    return scenes[scenes["action_id"] == action_id].reset_index(drop=True)


def _gs(frame: pd.DataFrame, hidden=(), visibility: bool | None = True) -> pd.DataFrame:
    out = _frames(frame, provider="gradientsports")
    out["visibility"] = pd.Series([visibility] * len(out), dtype=object)
    out.loc[out["player_id"].isin(list(hidden)), "visibility"] = False
    return out


def test_scene_columns_and_rows():
    scenes = shot_scenes_from_frames(_actions(), _frames(_frame(100, 10.0)))
    assert list(scenes.columns) == list(SHOT_SCENE_COLUMNS)
    s = _scene(scenes)
    assert sorted(s["player_role"]) == ["attacker", "attacker", "ball", "defender", "defender", "keeper"]
    keeper = s[s["player_role"] == "keeper"].iloc[0]
    assert (keeper["gr_x"], keeper["gr_y"]) == (2.0, 34.0)  # 103 -> 105 - 103; y mirrored 68 - 34
    ball = s[s["player_role"] == "ball"].iloc[0]
    assert (ball["gr_x"], ball["gr_y"]) == (15.0, 38.0)  # the EVENT location (90, 30), goal-relative
    assert 0 not in set(scenes["action_id"])  # the pass has no scene


def test_frame_after_shot_time_is_never_read():
    # the planted later frame (0.1 s after the shot) is NEARER than the earlier one (0.15 s before)
    before = shot_scenes_from_frames(_actions(), _frames(_frame(98, 9.85)))
    with_later = shot_scenes_from_frames(_actions(), _frames(_frame(98, 9.85), _frame(101, 10.1, shift=-20.0)))
    pd.testing.assert_frame_equal(before, with_later)


def test_frame_at_the_shot_time_is_used():
    scenes = shot_scenes_from_frames(_actions(), _frames(_frame(99, 9.9, shift=-20.0), _frame(100, 10.0)))
    keeper = _scene(scenes).query("player_role == 'keeper'").iloc[0]
    assert keeper["gr_x"] == 2.0  # the frame at 10.0, not the shifted one at 9.9


def test_frame_ball_row_is_not_read():
    a = shot_scenes_from_frames(_actions(), _frames(_frame(100, 10.0)))
    b = shot_scenes_from_frames(_actions(), _frames(_frame(100, 10.0, ball=(10.0, 10.0))))
    pd.testing.assert_frame_equal(a, b)


def test_shot_with_no_frame_before_has_no_scene():
    scenes = shot_scenes_from_frames(_actions(), _frames(_frame(101, 10.1)))
    assert scenes.empty and list(scenes.columns) == list(SHOT_SCENE_COLUMNS)
    far = shot_scenes_from_frames(_actions(), _frames(_frame(90, 9.0)))  # outside the backward window
    assert far.empty


def test_shot_frames_is_the_scene_frame_choice():
    """The frame each shot's scene reads, with its time (the validation reports the shot-to-frame gap from it) and its
    masked positions: the latest frame at or before the shot within the window; NaN / <NA> where none (a later frame
    is never chosen)."""
    from silly_kicks.xg._scene import shot_frames

    got = shot_frames(_actions(), _frames(_frame(98, 9.85), _frame(101, 10.1)))
    assert list(got.columns) == ["game_id", "action_id", "frame_id", "frame_time_seconds", "n_masked_positions"]
    assert got["frame_id"].tolist() == [98] and got["frame_time_seconds"].tolist() == [9.85]
    assert got["n_masked_positions"].tolist() == [0]  # a fully observed provider: nothing masked
    none = shot_frames(_actions(), _frames(_frame(90, 9.0)))  # outside the backward window
    assert len(none) == 1 and none["frame_id"].isna().all() and none["frame_time_seconds"].isna().all()
    assert none["n_masked_positions"].isna().all()


def test_shot_frames_counts_the_masked_keeper_of_a_shot_with_no_scene():
    from silly_kicks.xg._scene import shot_frames

    hidden = _gs(_frame(100, 10.0), hidden=(299,))
    assert shot_scenes_from_frames(_actions(), hidden).empty  # no keeper, no scene
    assert shot_frames(_actions(), hidden)["n_masked_positions"].tolist() == [1]


def test_undetected_keeper_gives_no_scene():
    assert shot_scenes_from_frames(_actions(), _gs(_frame(100, 10.0), hidden=(299,))).empty
    assert not shot_scenes_from_frames(_actions(), _gs(_frame(100, 10.0))).empty  # non-vacuity


def test_masked_positions_are_counted():
    s = _scene(shot_scenes_from_frames(_actions(), _gs(_frame(100, 10.0), hidden=(201,))))
    assert set(s["n_masked_positions"]) == {1}
    assert (s["player_role"] == "defender").sum() == 1  # the undetected defender reads as absent
    unmasked = _scene(shot_scenes_from_frames(_actions(), _frames(_frame(100, 10.0))))
    assert set(unmasked["n_masked_positions"]) == {0}  # spec 5.1: a provider read as fully observed masks none
    assert s["n_masked_positions"].dtype == "Int64"


def test_all_null_detection_flag_is_refused():
    with pytest.raises(ValueError):
        shot_scenes_from_frames(_actions(), _gs(_frame(100, 10.0), visibility=None))


def test_scene_is_mirror_invariant():
    frames = _frames(_frame(100, 10.0))
    mirrored = frames.copy()
    mirrored["x"] = spadlconfig.field_length - mirrored["x"]
    mirrored["y"] = spadlconfig.field_width - mirrored["y"]
    pd.testing.assert_frame_equal(
        shot_scenes_from_frames(_actions(), frames), shot_scenes_from_frames(_actions(), mirrored)
    )


def _sb_raw(x: float, y: float, fidelity: int) -> list[float]:
    """The StatsBomb location whose converted SPADL point is (x, y), found on the converter's own grid."""
    grid_x = np.round(np.arange(0.0, 120.1, 0.1 if fidelity == 2 else 1.0), 1)
    grid_y = np.round(np.arange(0.0, 80.1, 0.1 if fidelity == 2 else 1.0), 1)
    cx = _convert_locations(pd.Series([[gx, 40.0] for gx in grid_x]), fidelity)[:, 0]
    cy = _convert_locations(pd.Series([[60.0, gy] for gy in grid_y]), fidelity)[:, 1]
    return [float(grid_x[np.argmin(abs(cx - x))]), float(grid_y[np.argmin(abs(cy - y))])]


def test_freeze_frame_and_tracking_give_the_same_scene():
    raw = {pid: _sb_raw(x, y, 2) for pid, _t, _gk, x, y in _PLAYERS}
    conv = {pid: tuple(_convert_locations(pd.Series([raw[pid]]), 2)[0]) for pid in raw}
    players = [(pid, team, gk, *conv[pid]) for pid, team, gk, _x, _y in _PLAYERS]
    shot_raw = raw[9]
    events = [
        {
            "id": "shot-1",
            "type": {"name": "Shot"},
            "location": [shot_raw[0], shot_raw[1]],
            "shot": {
                "freeze_frame": [
                    {"location": raw[pid], "position": {"id": 1 if gk else 23}, "teammate": team == 100}
                    for pid, team, gk, *_xy in players
                    if pid != 9
                ]
            },
        }
    ]
    actions = _actions()
    actions.loc[1, ["start_x", "start_y"]] = conv[9]
    frame = _frame(100, 10.0)
    frame = frame.set_index("player_id", drop=False)
    for pid, _team, _gk, x, y in players:
        frame.loc[pid, ["x", "y"]] = (x, y)
    frame = frame.reset_index(drop=True)
    from_frames = _scene(shot_scenes_from_frames(actions, _frames(frame)))
    from_ff = _scene(shot_scenes_from_freeze_frames(actions, parse_shot_freeze_frames(events, shot_fidelity_version=2)))
    pd.testing.assert_frame_equal(from_frames, from_ff, check_exact=False, atol=1e-9)


def test_statsbomb_scene_is_keyed_by_original_event_id():
    ff = pd.DataFrame(
        {
            "event_id": ["shot-1", "shot-1", "orphan"],
            "teammate": [False, False, False],
            "keeper": [True, False, True],
            "location": [[118.0, 40.0], [110.0, 38.0], [118.0, 40.0]],
            "fidelity_version": [1, 1, 1],
        }
    )
    scenes = shot_scenes_from_freeze_frames(_actions(), ff)
    assert set(scenes["action_id"]) == {1}
    assert scenes.attrs["n_freeze_frames_without_action"] == 1


@pytest.mark.parametrize("fidelity", [1, 2])
def test_statsbomb_locations_use_the_converter_path(fidelity):
    """A freeze-frame player at the shot's own location lands exactly at the action's ``start_x``/``start_y``."""
    from silly_kicks.spadl import statsbomb as sb

    loc = [100.0, 30.0] if fidelity == 1 else [100.3, 30.7]
    events = pd.DataFrame(
        {
            "game_id": [1],
            "event_id": ["shot-1"],
            "period_id": [1],
            "timestamp": ["00:00:10.000"],
            "team_id": [100],
            "player_id": [9],
            "type_name": ["Shot"],
            "location": [loc],
            "extra": [{"shot": {"outcome": {"name": "Saved"}, "body_part": {"name": "Right Foot"}}}],
        }
    )
    with pytest.warns(UserWarning):  # the converter's own note on its inferred fidelity
        actions, _ = sb.convert_to_actions(events, home_team_id=100)
    raw = [
        {
            "id": "shot-1",
            "type": {"name": "Shot"},
            "location": loc,
            "shot": {
                "freeze_frame": [
                    {"location": loc, "position": {"id": 23}, "teammate": False},
                    {"location": [118.0, 40.0], "position": {"id": 1}, "teammate": False},
                ]
            },
        }
    ]
    ff = parse_shot_freeze_frames(raw)
    assert set(ff["fidelity_version"]) == {fidelity}
    s = shot_scenes_from_freeze_frames(actions, ff)
    on_shot = s[s["player_role"] == "defender"].iloc[0]
    ball = s[s["player_role"] == "ball"].iloc[0]
    assert (on_shot["gr_x"], on_shot["gr_y"]) == pytest.approx((ball["gr_x"], ball["gr_y"]), abs=1e-12)


@pytest.mark.parametrize("unmeasured", ["placeholder", "order_only"])
def test_a_shot_whose_time_is_not_its_moment_reads_no_frame(unmeasured):
    """ADR-135: a reader of a shot's time takes no frame at a shot whose `time_source` says the time is not its
    moment (a SkillCorner derived penalty: "placeholder" or "order_only"), so it has no scene and no frame row. A
    measured kick ("kick") reads its frame as before (non-vacuity: the same frame is there)."""
    from silly_kicks.xg._scene import shot_frames

    frames = _frames(_frame(100, 10.0))
    measured = _actions().assign(time_source=["tracking", "kick"])
    assert shot_frames(measured, frames)["frame_id"].tolist() == [100]
    assert len(shot_scenes_from_frames(measured, frames)) > 0
    timeless = _actions().assign(time_source=["tracking", unmeasured])
    assert shot_frames(timeless, frames).empty
    assert shot_scenes_from_frames(timeless, frames).empty
