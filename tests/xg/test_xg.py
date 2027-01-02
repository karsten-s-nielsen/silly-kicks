"""The xG of a shot from its place, and from the players around it (``silly_kicks.xg``)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking._xshot_occurrence import IntegrityError
from silly_kicks.xg import XG_COLUMNS, XG_FEATURES, XGModel, add_xg, out_of_fold_xg, xg_features

_SHOT = {
    "game_id": "1",
    "period_id": 1,
    "time_seconds": 100.0,
    "team_id": "A",
    "player_id": "a9",
    "start_x": 94.0,
    "start_y": 34.0,
    "type_id": "shot",
    "result_id": "fail",
    "bodypart_id": "foot",
}
_NAMES = {
    "type_id": spadlconfig.actiontype_id,
    "result_id": spadlconfig.result_id,
    "bodypart_id": spadlconfig.bodypart_id,
}


def made_actions(*changes: dict) -> pd.DataFrame:
    """SPADL actions: ``_SHOT`` with the changes of each row."""
    a = pd.DataFrame([_SHOT | change for change in changes]).assign(action_id=range(len(changes)))
    a["end_x"], a["end_y"] = a["start_x"], a["start_y"]
    return a.assign(**{c: a[c].map(names).astype("int64") for c, names in _NAMES.items()})


def made_frame(*players: tuple, provider="sportec", way="ltr", time=100.0) -> pd.DataFrame:
    """One frame: the shooter of team A, the ``(x, y, is_goalkeeper, seen)`` of team B and the ball, with team A to the
    right. ``way="rtl"`` turns the pitch."""
    rows = [("A", "a9", 94.0, 34.0, False, True), *(("B", f"b{i}", *p) for i, p in enumerate(players))]
    rows.append((None, None, 94.0, 34.0, False, True))
    f = pd.DataFrame(rows, columns=["team_id", "player_id", "x", "y", "is_goalkeeper", "visibility"])
    if way == "rtl":
        f["x"], f["y"] = 105.0 - f["x"], 68.0 - f["y"]
    to_the_right = {"ltr": "A", "rtl": "B"}[way]
    f["team_attacking_direction"] = [t and ("ltr" if t == to_the_right else "rtl") for t in f["team_id"]]
    f = f.assign(is_ball=f["team_id"].isna(), game_id="1", period_id=1, frame_id=7, time_seconds=time, frame_rate=25.0)
    return f.assign(speed=0.0, vx=0.0, vy=0.0, z=0.0, source_provider=provider)


def made_shots(variant: str) -> tuple[pd.DataFrame, np.ndarray]:
    """4,000 shots and their goals: a near shot scores more, and 3 of 4 penalties score."""
    rng = np.random.default_rng(0)
    f = pd.DataFrame({name: rng.uniform(0, 1, 4000) for name in XG_FEATURES[variant]})
    f["distance"], f["is_penalty"] = rng.uniform(2, 35, 4000), np.arange(4000) < 40
    goals = rng.uniform(size=4000) < 1 / (1 + np.exp(0.2 * f["distance"] - 1))
    return f, np.where(f["is_penalty"], np.arange(4000) % 4 > 0, goals)


def fitted_model(variant: str) -> XGModel:
    return XGModel(variant).fit(*made_shots(variant))


KEEPER, _IN, _OUT = (104.0, 34.0, True, True), (99.0, 34.0, False, True), (94.0, 44.0, False, True)


def test_the_place_gives_the_distance_the_angle_and_the_kind_of_the_shot():
    on_the_line = {"start_x": 105.0, "start_y": 20.0}
    f = xg_features(
        made_actions({}, on_the_line, {"bodypart_id": "head"}, {"type_id": "shot_freekick"}, {"type_id": "pass"})
    )
    assert len(f) == 4  # a pass is no shot
    assert f["distance"].tolist()[:2] == [11.0, 14.0]
    assert f["goal_angle"].tolist()[:2] == pytest.approx([2 * math.atan(3.66 / 11), 0.0])  # no view from the goal line
    assert f["distance_x_angle"].iloc[0] == pytest.approx(11 * f["goal_angle"].iloc[0])
    assert f["is_header"].tolist() == [0, 0, 1, 0] and f["is_free_kick"].tolist() == [0, 0, 0, 1]
    others = made_actions({"bodypart_id": "head/other"}, {"bodypart_id": "other"})  # the first one is of Wyscout
    assert xg_features(others)["is_header"].tolist() == [1, 0]


@pytest.mark.parametrize("kick", ["corner_crossed", "corner_short", "freekick_crossed"])
@pytest.mark.parametrize(
    ("change", "after"),
    [
        ({}, 1),
        ({"time_seconds": 90.0}, 1),
        ({"time_seconds": 89.9}, 0),
        ({"team_id": "B"}, 0),
        ({"period_id": 2}, 0),
        ({"game_id": "2"}, 0),
        ({"type_id": "throw_in"}, 0),
    ],
)
def test_a_shot_in_the_ten_seconds_after_a_set_piece_of_its_team_is_marked(kick, change, after):
    kicked = {"type_id": kick, "time_seconds": 95.0} | change
    f = xg_features(made_actions(kicked, {"type_id": "dribble", "time_seconds": 98.0}, {}))
    assert f["after_set_piece"].tolist() == [after]


@pytest.mark.parametrize(
    ("times", "after"),
    [
        ([35.0, 95.0, None, 100.0], 1),  # the second free kick is 0 to 5 s before the shot
        ([35.0, 80.0, None, 100.0], np.nan),  # 0 to 20 s
        ([35.0, 60.0, 80.0, None], 0),  # the shot is 20 s after it, or more
        ([35.0, 60.0, 65.0, None], np.nan),  # 5 s or more
    ],
)
def test_a_set_piece_or_a_shot_with_no_time_gives_the_mark_where_each_place_agrees(times, after):
    """The free kick at 35 s is the last one with a time, and no answer to the question."""
    kick, clear = {"type_id": "freekick_crossed"}, {"type_id": "clearance", "team_id": "B"}
    second = [kick, clear, kick, {}] if times[2] is None else [kick, kick, clear, {}]
    table = made_actions(*second).assign(time_seconds=np.array(times, dtype=float))
    f = xg_features(table)["after_set_piece"]
    np.testing.assert_array_equal(f, [after])
    assert add_xg(table, model=fitted_model("place"))["xg"].notna().iloc[-1] == (after == after)


@pytest.mark.parametrize("way", ["ltr", "rtl"])
def test_the_players_around_the_shot_give_the_keeper_the_view_and_the_pressure(way):
    f = xg_features(made_actions({}), made_frame(KEEPER, _IN, _OUT, way=way)).iloc[0]
    assert f["keeper_line_distance"] == pytest.approx(1.0) and f["keeper_lane_distance"] == pytest.approx(0.0)
    assert f["defenders_in_triangle"] == 1  # the keeper is no defender here
    assert f["nearest_defender_distance"] == pytest.approx(5.0)
    assert f["open_goal_fraction"] == pytest.approx(1 - 2 * 11 * math.tan(math.asin(0.375 / 5)) / 7.32)


@pytest.mark.parametrize("way", ["ltr", "rtl"])
def test_the_side_of_the_keeper_and_of_a_defender_counts(way):
    """The shot is 10 m to the left of the goal, so a mirrored keeper or defender gives another number."""
    shot = made_actions({"start_y": 44.0})
    near = xg_features(shot, made_frame((104.0, 35.0, True, True), (99.0, 39.4, False, True), way=way)).iloc[0]
    far = xg_features(shot, made_frame((104.0, 33.0, True, True), (99.0, 28.6, False, True), way=way)).iloc[0]
    assert near["keeper_lane_distance"] == pytest.approx(1 / math.hypot(11, 10))
    assert far["keeper_lane_distance"] == pytest.approx(21 / math.hypot(11, 10))
    assert near["defenders_in_triangle"] == 1 and far["defenders_in_triangle"] == 0
    assert near["open_goal_fraction"] < 1 == far["open_goal_fraction"]


def test_a_keeper_behind_the_ball_has_his_distance_to_the_ball():
    f = xg_features(made_actions({"start_y": 44.0}), made_frame((84.0, 54.0, True, True))).iloc[0]
    assert f["keeper_lane_distance"] == pytest.approx(math.hypot(10, 10))


@pytest.mark.parametrize("others", [[], [(50.0, 34.0, False, True)]])
def test_a_shot_with_no_defender_near_has_the_open_goal_and_the_largest_distance(others):
    f = xg_features(made_actions({}), made_frame(KEEPER, *others)).iloc[0]
    assert (f["defenders_in_triangle"], f["nearest_defender_distance"], f["open_goal_fraction"]) == (0, 30.0, 1.0)


def test_a_shot_reads_the_players_of_its_own_game():
    """The two games have the same period, time and frame id. The rows of a fit take an index that repeats too."""
    from silly_kicks.xg import prepare_xg_training_data

    frames = pd.concat(
        [made_frame(KEEPER), made_frame((95.0, 34.0, True, True)).assign(game_id="2")], ignore_index=True
    )
    actions = made_actions({}, {"type_id": "pass"}, {"game_id": "2", "result_id": "success"})
    assert xg_features(actions, frames)["keeper_line_distance"].tolist() == [1.0, 10.0]
    rows = prepare_xg_training_data(actions.set_axis([0, 1, 0]), frames)
    assert rows[["keeper_line_distance", "game_id", "goal"]].to_numpy().tolist() == [
        [1.0, "1", False],
        [10.0, "2", True],
    ]
    none = prepare_xg_training_data(actions[actions["type_id"] == spadlconfig.actiontype_id["pass"]], frames)
    assert len(none) == 0  # a match with no shot changes nothing in the rows of a fit
    pd.testing.assert_frame_equal(pd.concat([rows, none], ignore_index=True), rows)


@pytest.mark.parametrize(
    "frame",
    [
        pytest.param(made_frame(_IN), id="no keeper"),
        pytest.param(made_frame(KEEPER, (103.0, 30.0, True, True)), id="two keepers"),
        pytest.param(made_frame(KEEPER, (np.nan, np.nan, False, True)), id="a defender with no place"),
        pytest.param(made_frame(KEEPER, time=200.0), id="no frame at the time of the shot"),
        pytest.param(
            made_frame((np.nan, np.nan, True, False), _IN, provider="skillcorner"), id="a keeper with no place"
        ),
        pytest.param(
            made_frame(*[(x, 34.0, True, False) for x in (104.0, 103.0)], _IN, provider="skillcorner"),
            id="two estimated keepers",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore")
def test_players_that_nobody_knows_give_no_value(frame):
    """Never the value of the place alone. The mark of an estimate is missing where no value of a player is known."""
    out = add_xg(made_actions({}), frame, model=fitted_model("players"))
    assert out["xg"].isna().all() and out["xg_source"].isna().all()
    f = xg_features(made_actions({}), frame)
    known = f[["keeper_line_distance", "defenders_in_triangle"]].notna().any(axis=1)
    assert f["xg_reads_estimate"].notna().tolist() == known.tolist()


@pytest.mark.parametrize("seen", [True, False])
def test_a_defender_with_no_place_takes_no_mark_from_the_distance_of_the_keeper(seen):
    """The count of the defenders is missing then, and the distance of the keeper stays."""
    frame = made_frame((104.0, 34.0, True, seen), (np.nan, np.nan, False, True), provider="skillcorner")
    f = xg_features(made_actions({}), frame)
    assert f["defenders_in_triangle"].isna().all() and f["keeper_line_distance"].tolist() == [1.0]
    assert f["xg_reads_estimate"].tolist() == [not seen]


def test_a_shot_with_no_value_of_a_player_has_no_mark():
    frame = made_frame((np.nan, np.nan, True, False), (np.nan, np.nan, False, True), provider="skillcorner")
    f = xg_features(made_actions({}), frame)
    assert f[["keeper_line_distance", "defenders_in_triangle", "xg_reads_estimate"]].isna().all(axis=None)


@pytest.mark.parametrize(
    ("estimated", "reads"),
    [
        pytest.param((100.0, 34.5, False, False), True, id="between the ball and the posts"),
        pytest.param((94.0, 36.0, False, False), True, id="the nearest one, beside the ball"),
        pytest.param((99.0, 35.9, False, False), True, id="outside the posts, and his body hides a part of the goal"),
        pytest.param((60.0, 34.0, False, False), False, id="behind the shot and far away"),
        pytest.param((100.0, 34.5, False, True), False, id="a place that a camera saw"),
    ],
)
def test_the_mark_of_an_estimate_says_if_a_feature_reads_it(estimated, reads):
    """The estimated place of a defender counts as the place; ``xg_reads_estimate`` is true where the shot has other
    features without it."""
    out = add_xg(
        made_actions({}), made_frame(KEEPER, _IN, estimated, provider="skillcorner"), model=fitted_model("players")
    )
    assert out["xg"].notna().all() and out["xg_reads_estimate"].tolist() == [reads]


def test_a_shot_reads_the_place_of_an_estimated_keeper_and_the_mark_says_so():
    seen, estimated = (
        add_xg(
            made_actions({}),
            made_frame((104.0, 34.0, True, flag), _IN, provider="skillcorner"),
            model=fitted_model("players"),
        )
        for flag in (True, False)
    )
    assert estimated["xg"].notna().all() and estimated["xg_reads_estimate"].tolist() == [True]
    assert seen["xg_reads_estimate"].tolist() == [False]
    pd.testing.assert_frame_equal(seen.drop(columns="xg_reads_estimate"), estimated.drop(columns="xg_reads_estimate"))


@pytest.mark.parametrize("seen_first", [True, False])
def test_a_seen_keeper_goes_before_an_estimated_one(seen_first):
    two = [KEEPER, (100.0, 34.0, True, False)]
    f = xg_features(made_actions({}), made_frame(*(two if seen_first else two[::-1]), _IN, provider="skillcorner"))
    assert f["keeper_line_distance"].tolist() == [1.0] and f["xg_reads_estimate"].tolist() == [False]


@pytest.mark.parametrize(
    ("shot", "keeper_x"),
    [
        pytest.param({"type_id": "shot_penalty"}, 104.0, id="a penalty"),
        pytest.param({}, np.nan, id="a shot with no xG"),
    ],
)
def test_an_xg_that_reads_no_player_has_no_mark_of_an_estimate(shot, keeper_x):
    frame = made_frame((keeper_x, 34.0, True, True), (100.0, 34.5, False, False), provider="skillcorner")
    assert add_xg(made_actions(shot), frame, model=fitted_model("players"))["xg_reads_estimate"].isna().all()


@pytest.mark.parametrize("variant", ["place", "players"])
def test_a_near_shot_has_more_xg_and_a_penalty_has_the_rate_of_the_fit(variant):
    frames = made_frame(KEEPER, _IN, _OUT) if variant == "players" else None
    actions = made_actions({"start_x": 98.0}, {"start_x": 80.0}, {"type_id": "shot_penalty"}, {"type_id": "pass"})
    actions.index = pd.Index([5, 5, 6, 7])  # an index of more matches holds one label twice
    before = actions.copy(deep=True)
    out = add_xg(actions, frames, model=fitted_model(variant))
    pd.testing.assert_frame_equal(actions, before)
    pd.testing.assert_frame_equal(out[actions.columns], actions)
    assert out.dtypes[len(actions.columns) :].astype(str).to_dict() == XG_COLUMNS
    near, far, penalty, a_pass = out["xg"]
    assert 0 < far < near < 1 and penalty == 0.75 and np.isnan(a_pass)
    assert out["xg_source"].tolist()[:3] == [variant, variant, "penalty_rate"] and pd.isna(out["xg_source"].iloc[3])
    assert out["xg_reads_estimate"].notna().tolist() == [variant == "players"] * 2 + [False] * 2


def test_an_out_of_fold_value_does_not_read_the_goals_of_its_own_match():
    """Match 0 has only goals, and its shots look like those of the other matches."""
    rng = np.random.default_rng(0)
    f = pd.DataFrame({name: rng.uniform(0, 1, 600) for name in XG_FEATURES["place"]}).assign(is_penalty=False)
    games = np.repeat(list("012345"), 100)
    goals = np.where(games == "0", True, rng.uniform(size=600) < 0.1)
    f.loc[7, "distance"] = np.nan
    values = out_of_fold_xg(f, goals, games, variant="place")
    assert np.flatnonzero(np.isnan(values)).tolist() == [7]
    assert np.nanmean(values[games == "0"]) < 0.2 < np.nanmean(values[games != "0"])
    with pytest.raises(ValueError, match="2 matches"):
        out_of_fold_xg(f[games == "0"], goals[games == "0"], games[games == "0"], variant="place")
    with pytest.raises(TypeError, match="game_ids is not text"):
        out_of_fold_xg(f, goals, games.astype("int64"), variant="place")


@pytest.mark.parametrize("dtype", ["float64", "Float64"])
@pytest.mark.parametrize("unknown", ["team_id", "bodypart_id", "start_x"])
def test_a_shot_with_an_unknown_team_body_part_or_place_has_no_value(unknown, dtype):
    actions = made_actions({}, {}).astype({unknown: object})
    actions.loc[0, unknown] = None
    if unknown != "team_id":
        actions[unknown] = actions[unknown].astype(dtype)
    out = add_xg(actions, model=fitted_model("place"))
    assert out["xg"].isna().tolist() == out["xg_source"].isna().tolist() == [True, False]


@pytest.mark.parametrize("n", [0, 1])
def test_a_table_with_no_shot_gets_the_three_columns(n):
    out = add_xg(made_actions({"type_id": "pass"}).iloc[:n], model=fitted_model("place"))
    assert len(out) == n and out["xg"].isna().all()
    assert out.dtypes[list(XG_COLUMNS)].astype(str).to_dict() == XG_COLUMNS


def test_the_penalties_give_their_rate_and_nothing_else():
    f, goals = made_shots("place")
    penalty = f["is_penalty"].to_numpy()
    without = XGModel("place").fit(f[~penalty], goals[~penalty])
    np.testing.assert_array_equal(without.predict(f)[~penalty], fitted_model("place").predict(f)[~penalty])
    assert np.isnan(without.predict(f)[penalty]).all()  # a fit that saw no penalty knows no rate


def test_the_unit_of_a_feature_changes_no_value():
    f, goals = made_shots("place")
    f["is_free_kick"] = 0.0  # a feature with one value
    other = f.assign(distance_x_angle=f["distance_x_angle"] * 1000)
    a, b = (XGModel("place").fit(x, goals).predict(x) for x in (f, other))
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_the_call_needs_the_input_of_its_model():
    with pytest.raises(ValueError, match="frames"):
        add_xg(made_actions({}), model=fitted_model("players"))
    with pytest.raises(ValueError, match="frames"):
        add_xg(made_actions({}), made_frame(KEEPER), model=fitted_model("place"))
    with pytest.raises(ValueError, match="already"):  # the provider's own xG is not replaced
        add_xg(made_actions({}).assign(xg=0.1), model=fitted_model("place"))


@pytest.mark.parametrize("variant", ["place", "players"])
def test_a_saved_model_gives_the_same_values(variant, tmp_path):
    model = fitted_model(variant)
    model.save(tmp_path)
    again = XGModel.load(tmp_path)
    names = list(XG_FEATURES["players"])
    f = pd.DataFrame(np.random.default_rng(1).uniform(0, 1, (50, len(names))), columns=names).assign(is_penalty=False)
    np.testing.assert_array_equal(again.predict(f), model.predict(f))
    assert again.variant == variant


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("coef", 0), 9.0),
        (("feature_contract", "constants", "set_piece_seconds"), 5.0),
        (("feature_names", 0), "speed"),
    ],
)
def test_a_changed_artifact_is_refused(path, value, signed, tmp_path):
    """Also one with a new checksum: its weights, constants or features are not those of its fit."""
    fitted_model("players").save(tmp_path)
    file = tmp_path / "model.json"
    document = part = json.loads(file.read_text(encoding="utf-8"))
    for name in path[:-1]:
        part = part[name]
    part[path[-1]] = value
    file.write_bytes(json.dumps(document).encode())
    if signed:
        (tmp_path / "SHA256SUMS").write_text(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  model.json\n")
    with pytest.raises(IntegrityError, match=None if signed else "SHA256SUMS"):
        XGModel.load(tmp_path)


def test_a_model_with_no_fit_is_refused():
    with pytest.raises(IntegrityError):
        XGModel("place").predict(xg_features(made_actions({})))


@pytest.mark.repo_guard
def test_no_text_says_that_the_library_has_no_xg():
    """The code and the trainer ship, and no fitted model (ADR-152)."""
    root = Path(__file__).resolve().parents[2]
    files = [f for top in ("silly_kicks", "scripts") for f in sorted((root / top).rglob("*.py"))]
    files += [
        root / "NOTICE",
        root / "AGENTS.md",
        root / "README.md",
        *sorted((root / "docs" / "context").glob("*.md")),
    ]
    old = re.compile(r"\bships? (?:no|none)\b(?! fitted| PSxG)[^.]{0,40}xG|\bno xG[ /a-z]{1,12}model", re.IGNORECASE)
    texts = {f: re.sub(r"[\s#]+", " ", f.read_text(encoding="utf-8")) for f in files}
    assert len(files) > 300 and "ships no fitted xG model" in texts[root / "NOTICE"]
    assert {f.relative_to(root).as_posix(): old.findall(text) for f, text in texts.items() if old.search(text)} == {}
