"""The xG features: the geometric variant's (event location, body part, shot type) and the shot-context variant's
(the geometric ones plus the shot scene's keeper, open goal, cone and nearest defender) (the library xG spec,
section 5.2)."""

from __future__ import annotations

import ast
import math
import pathlib

import numpy as np
import pandas as pd
import pytest

import silly_kicks.spadl.config as spadlconfig
from silly_kicks.xg import XG_CONTEXT_FEATURES, XG_GEOMETRIC_FEATURES, XGConfig, shot_scenes_from_frames
from silly_kicks.xg._features import context_features, geometric_features
from silly_kicks.xg._scene import SHOT_SCENE_COLUMNS

SHOT = spadlconfig.actiontype_id["shot"]
FREE_KICK = spadlconfig.actiontype_id["shot_freekick"]
HEAD = spadlconfig.bodypart_id["head"]
FOOT = spadlconfig.bodypart_id["foot"]
CFG = XGConfig()
L, W = spadlconfig.field_length, spadlconfig.field_width


def _shots(*xy, type_id=SHOT, bodypart_id=FOOT) -> pd.DataFrame:
    n = len(xy)
    return pd.DataFrame(
        {
            "game_id": [1] * n,
            "period_id": [1] * n,
            "action_id": list(range(n)),
            "team_id": [100] * n,
            "player_id": [9] * n,
            "time_seconds": [10.0 + i for i in range(n)],
            "type_id": [type_id] * n,
            "bodypart_id": [bodypart_id] * n,
            "start_x": [p[0] for p in xy],
            "start_y": [p[1] for p in xy],
        }
    )


def _scene(
    action_id: int, ball: tuple[float, float], *, keeper=(1.0, 34.0), defenders=(), attackers=()
) -> pd.DataFrame:
    """A scene in goal-relative coordinates (the ball row from the event location)."""
    rows = [("keeper", *keeper)] if keeper is not None else []
    rows += [("defender", *d) for d in defenders] + [("attacker", *a) for a in attackers] + [("ball", *ball)]
    out = pd.DataFrame(rows, columns=["player_role", "gr_x", "gr_y"])
    out.insert(0, "action_id", action_id)
    out.insert(0, "game_id", 1)
    out["n_masked_positions"] = pd.array([pd.NA] * len(out), dtype="Int64")
    return out[list(SHOT_SCENE_COLUMNS)]


def _ctx(actions: pd.DataFrame, *scenes: pd.DataFrame) -> pd.DataFrame:
    return context_features(actions, pd.concat(scenes, ignore_index=True))


def test_feature_lists():
    assert XG_GEOMETRIC_FEATURES == ("distance", "goal_angle", "distance_x_angle", "is_header", "is_free_kick")
    assert XG_CONTEXT_FEATURES == (
        *XG_GEOMETRIC_FEATURES,
        "keeper_line_distance",
        "keeper_lane_distance",
        "open_goal_fraction",
        "defenders_in_cone",
        "nearest_defender_distance",
    )


def test_penalty_spot_geometry():
    f = geometric_features(_shots((L - 11.0, W / 2)))
    assert list(f.columns) == list(XG_GEOMETRIC_FEATURES)
    assert f["distance"].iloc[0] == pytest.approx(11.0, abs=1e-12)
    assert f["goal_angle"].iloc[0] == pytest.approx(2 * math.atan(3.66 / 11), abs=1e-12)
    assert f["distance_x_angle"].iloc[0] == pytest.approx(11.0 * 2 * math.atan(3.66 / 11), abs=1e-12)


def test_shot_on_or_behind_the_goal_line():
    actions = _shots((L, W / 2), (L + 0.0, 20.0), (L - 0.5, 50.0))
    actions.loc[1, "start_x"] = L  # on the line, wide of the post
    f = geometric_features(actions)
    assert np.isfinite(f.to_numpy(dtype=float)).all()
    assert f["goal_angle"].iloc[0] == 0.0 and f["goal_angle"].iloc[1] == 0.0  # no view of the mouth on the line
    assert f["goal_angle"].iloc[2] > 0.0  # in front of the line: a view
    ctx = _ctx(actions, _scene(0, (0.0, W / 2)), _scene(1, (0.0, 48.0)), _scene(2, (0.5, 18.0)))
    scene_cols = [c for c in XG_CONTEXT_FEATURES if c not in XG_GEOMETRIC_FEATURES]
    assert ctx.loc[ctx.index[:2], scene_cols].isna().all().all()  # no usable scene on the line
    assert ctx.loc[ctx.index[2], scene_cols].notna().all()


def test_nearest_defender_distance_is_capped():
    actions = _shots((L - 20.0, W / 2), (L - 20.0, W / 2))
    ctx = _ctx(actions, _scene(0, (20.0, 34.0), defenders=[(20.0, 84.0)]), _scene(1, (20.0, 34.0)))
    assert ctx["nearest_defender_distance"].tolist() == [CFG.nearest_defender_cap_m] * 2


def test_header_and_free_kick_flags():
    assert geometric_features(_shots((90.0, 30.0), bodypart_id=HEAD))["is_header"].tolist() == [1.0]
    assert geometric_features(_shots((90.0, 30.0)))["is_header"].tolist() == [0.0]
    assert geometric_features(_shots((80.0, 30.0), type_id=FREE_KICK))["is_free_kick"].tolist() == [1.0]
    assert geometric_features(_shots((80.0, 30.0)))["is_free_kick"].tolist() == [0.0]


def test_scene_with_only_the_keeper():
    ctx = _ctx(_shots((L - 15.0, W / 2)), _scene(0, (15.0, 34.0), keeper=(1.0, 34.0)))
    row = ctx.iloc[0]
    assert row["open_goal_fraction"] == 1.0  # the keeper is no occluder (the keeper features carry the keeper)
    assert row["defenders_in_cone"] == 0
    assert row["nearest_defender_distance"] == CFG.nearest_defender_cap_m


def test_defender_in_cone_lowers_open_goal_fraction():
    actions = _shots((L - 15.0, W / 2), (L - 15.0, W / 2))
    ctx = _ctx(
        actions, _scene(0, (15.0, 34.0), defenders=[(8.0, 34.0)]), _scene(1, (15.0, 34.0), defenders=[(8.0, 50.0)])
    )
    assert ctx["open_goal_fraction"].iloc[0] < ctx["open_goal_fraction"].iloc[1] == 1.0
    assert ctx["defenders_in_cone"].tolist() == [1, 0]


def test_keeper_off_the_line_changes_the_keeper_features():
    actions = _shots((L - 15.0, W / 2), (L - 15.0, W / 2))
    ctx = _ctx(actions, _scene(0, (15.0, 34.0), keeper=(0.5, 34.0)), _scene(1, (15.0, 34.0), keeper=(4.0, 37.0)))
    assert ctx["keeper_line_distance"].tolist() == [0.5, 4.0]
    assert ctx["keeper_lane_distance"].iloc[0] == pytest.approx(0.0, abs=1e-12)  # on the ball-goal line
    assert ctx["keeper_lane_distance"].iloc[1] == pytest.approx(3.0, abs=1e-12)  # 3 m off it


def test_both_sides_of_the_cone():
    # the cone from the ball (15, 34) to the posts (0, 34 -/+ 3.66): at x = 7.5 it spans 34 -/+ 1.83
    actions = _shots((L - 15.0, W / 2), (L - 15.0, W / 2))
    inside = _scene(0, (15.0, 34.0), defenders=[(7.5, 34.0 + 1.83 - 0.01)])
    outside = _scene(1, (15.0, 34.0), defenders=[(7.5, 34.0 + 1.83 + 0.01)])
    assert _ctx(actions, inside, outside)["defenders_in_cone"].tolist() == [1, 0]


def test_features_are_mirror_invariant():
    from tests.xg.test_scene import _actions, _frame, _frames

    actions = _actions().assign(bodypart_id=FOOT)
    frames = _frames(_frame(100, 10.0))
    mirrored = frames.copy()
    mirrored["x"] = L - mirrored["x"]
    mirrored["y"] = W - mirrored["y"]
    a = context_features(actions, shot_scenes_from_frames(actions, frames))
    b = context_features(actions, shot_scenes_from_frames(actions, mirrored))
    pd.testing.assert_frame_equal(a, b)
    assert a.loc[a.index[1]].notna().all()  # non-vacuity: the shot has a scene and every feature


def test_config_is_the_one_source():
    values = {CFG.cone_half_width_m, CFG.link_tolerance_s, CFG.nearest_defender_cap_m, *CFG.positive_rate_band}
    root = pathlib.Path(__file__).resolve().parents[2] / "silly_kicks" / "xg"
    for name in ("_features.py", "_scene.py", "_compute.py"):
        path = root / name
        if not path.exists():
            continue
        literals = {
            n.value for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.Constant)
        }
        assert not {v for v in literals if isinstance(v, float)} & values, name
