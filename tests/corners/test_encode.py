"""TF-46 compute_corner_run_encoding: per-corner run vector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.corners._columns import CORNER_ENCODING_MARKS
from silly_kicks.corners._encode import FrameSnapshots, compute_corner_run_encoding
from silly_kicks.corners._zones import RunZoneModel
from silly_kicks.tracking import OrientationUnresolvedWarning, snapshot_to_tracking_frames
from silly_kicks.typed_ids import to_typed_ids


def _model() -> RunZoneModel:
    rng = np.random.default_rng(0)
    init = np.vstack([rng.normal([90.0, 25.0], 1.0, size=(60, 2)), rng.normal([90.0, 43.0], 1.0, size=(60, 2))])
    target = np.vstack(
        [
            rng.normal([100.0, 28.0], 1.0, size=(40, 2)),
            rng.normal([100.0, 40.0], 1.0, size=(40, 2)),
            rng.normal([86.0, 34.0], 1.0, size=(40, 2)),  # top-of-box / second-ball edge (in-region)
        ]
    )
    return RunZoneModel().fit(init, target, init_k=2, target_k=3)


def _corners():
    return pd.DataFrame(
        {
            "game_id": ["g1", "g1"],
            "corner_id": [0, 1],
            "period_id": [1, 1],
            "attacking_team_id": ["tA", "tA"],
            "corner_side": pd.Series(["left", "left"], dtype="category"),
            "corner_kind": pd.Series(["direct", "short"], dtype="category"),
            "t_init": [98.0, 198.0],
            "t_target": [101.5, 201.5],
        }
    )


def _frames():
    # two attacking players: init near the two initial clusters, target near the two active zones
    def block(fid, t, xy):
        return pd.DataFrame(
            {
                "frame_id": [fid, fid],
                "period_id": [1, 1],
                "time_seconds": [t, t],
                "team_id": ["tA", "tA"],
                "player_id": ["pa", "pb"],
                "x": [xy[0][0], xy[1][0]],
                "y": [xy[0][1], xy[1][1]],
                "is_ball": [False, False],
                "team_attacking_direction": ["ltr", "ltr"],
            }
        )

    init_frame = block(1, 98.0, [(90.0, 25.0), (90.0, 43.0)])
    target_frame = block(2, 101.5, [(100.0, 28.0), (100.0, 40.0)])
    return pd.concat([init_frame, target_frame], ignore_index=True)


def test_direct_corner_encodes_short_is_nan():
    model = _model()
    out = compute_corner_run_encoding(_corners(), _frames(), model=model)
    run_cols = model.run_column_names()
    assert list(out.columns) == ["game_id", "corner_id", *CORNER_ENCODING_MARKS, *run_cols]
    assert len(run_cols) == model.n_initial_zones * model.n_target_zones  # 2*3 = 6
    direct = out[out["corner_id"] == 0].iloc[0]
    short = out[out["corner_id"] == 1].iloc[0]
    assert direct[run_cols].to_numpy(dtype=float).sum() > 0  # direct corner encoded
    assert short[run_cols].isna().all()  # short corner excluded (NaN row kept)
    no_game = _corners().assign(game_id=pd.Series([np.nan, np.nan], dtype=object))  # the next step takes the table
    assert compute_corner_run_encoding(no_game, _frames(), model=model)["game_id"].dtype == object


def test_non_vacuous_spread():
    model = _model()
    out = compute_corner_run_encoding(_corners(), _frames(), model=model)
    run_cols = model.run_column_names()
    direct = out[out["corner_id"] == 0].iloc[0][run_cols].to_numpy(dtype=float)
    assert (direct > 1e-6).sum() > 1  # two players to two zones -> more than one run-pair populated


def test_each_match_of_a_table_reads_its_own_frames():
    """The two matches have the same team, periods and times. The places of the second one are others."""
    model, first = _model(), (_corners(), _frames().assign(game_id="g1"))
    second = _corners().assign(game_id="g2"), first[1].assign(game_id="g2", y=first[1]["y"] * 0.8)
    alone = [compute_corner_run_encoding(*match, model=model) for match in (first, second)]
    both = [pd.concat(tables, ignore_index=True) for tables in zip(first, second, strict=True)]
    pd.testing.assert_frame_equal(compute_corner_run_encoding(*both, model=model), pd.concat(alone, ignore_index=True))
    one, two = (t.iloc[0, 5:].to_numpy(dtype=float) for t in alone)
    assert not np.allclose(one, two)  # the two matches differ
    for frames in (first[1], pd.concat([first[1], first[1].assign(game_id="g3")])):  # none of the match g2
        assert compute_corner_run_encoding(second[0], frames, model=model).iloc[:, 2:].isna().all(axis=None)


def test_empty_corners_returns_empty_schema():
    model = _model()
    empty = _corners().iloc[0:0]
    out = compute_corner_run_encoding(empty, _frames(), model=model)
    assert out.empty
    assert list(out.columns) == ["game_id", "corner_id", *CORNER_ENCODING_MARKS, *model.run_column_names()]


def test_a_statsbomb_corner_has_no_run_vector():
    """A 360 record names no player. So a player id that stands in two pictures (a keeper from the roster) is no run."""
    model, frames, corner = _model(), _match_frames(), _one_corner("left")
    assert np.isfinite(_vector(corner, frames, model)).all()
    assert np.isnan(_vector(corner.assign(corner_source="sb360_event"), frames, model)).all()


def test_pure_does_not_mutate():
    model = _model()
    corners, frames = _corners(), _frames()
    cb, fb = corners.copy(deep=True), frames.copy(deep=True)
    compute_corner_run_encoding(corners, frames, model=model)
    pd.testing.assert_frame_equal(corners, cb)
    pd.testing.assert_frame_equal(frames, fb)


_LENGTH, _WIDTH = 105.0, 68.0


def _one_corner(side: str) -> pd.DataFrame:
    return _corners().iloc[[0]].assign(corner_side=pd.Series([side], dtype="category"))


def _match_frames() -> pd.DataFrame:
    """Two frames of one period in which tA attacks toward x = 105. The two runs are not mirror images of each
    other about the long axis of the pitch, so a turn of y changes the vector."""
    rows = [
        # frame, time, team, direction, player, x, y
        (1, 98.0, "tA", "ltr", "pa", 90.0, 25.0),
        (1, 98.0, "tA", "ltr", "pb", 90.0, 43.0),
        (1, 98.0, "tA", "ltr", "ga", 6.0, 34.0),
        (1, 98.0, "tB", "rtl", "gb", 103.0, 34.0),
        (1, 98.0, "tB", "rtl", "d1", 99.0, 30.0),
        (2, 101.5, "tA", "ltr", "pa", 100.0, 40.0),
        (2, 101.5, "tA", "ltr", "pb", 86.0, 34.0),
        (2, 101.5, "tA", "ltr", "ga", 6.0, 34.0),
        (2, 101.5, "tB", "rtl", "gb", 103.0, 35.0),
        (2, 101.5, "tB", "rtl", "d1", 100.0, 31.0),
    ]
    cols = ["frame_id", "time_seconds", "team_id", "team_attacking_direction", "player_id", "x", "y"]
    return pd.DataFrame(rows, columns=cols).assign(period_id=1, is_ball=False)


def _turned_by_180_degrees(frames: pd.DataFrame) -> pd.DataFrame:
    """The same match seen from the other end: each position turned, and each team's direction with it."""
    return frames.assign(
        x=_LENGTH - frames["x"],
        y=_WIDTH - frames["y"],
        team_attacking_direction=frames["team_attacking_direction"].map({"ltr": "rtl", "rtl": "ltr"}),
    )


def _vector(corner: pd.DataFrame, frames: pd.DataFrame, model: RunZoneModel) -> np.ndarray:
    out = compute_corner_run_encoding(corner, frames, model=model)
    return out[model.run_column_names()].to_numpy(dtype=float).ravel()


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_frame_and_its_turn_by_180_degrees_give_one_run_vector(side):
    model = _model()
    corner = _one_corner(side)
    toward_105 = _match_frames()
    expected = _vector(corner, toward_105, model)

    # non-vacuity: the two attackers give two runs, and the scene tells a turn of y from no turn of y
    assert (expected > 1e-6).sum() > 1
    only_y_turned = toward_105.assign(y=_WIDTH - toward_105["y"])
    assert not np.allclose(_vector(corner, only_y_turned, model), expected)

    toward_0 = _turned_by_180_degrees(toward_105)  # the same corner in frames where tA attacks toward x = 0
    assert (toward_0.loc[toward_0["team_id"] == "tA", "team_attacking_direction"] == "rtl").all()
    np.testing.assert_allclose(_vector(corner, toward_0, model), expected, atol=1e-9)


def test_the_frames_label_decides_the_turn_not_the_positions():
    """Fails when the turn is applied to a team that the frames show attacking toward x = 105 (or to no team)."""
    model = _model()
    corner = _one_corner("left")
    toward_105 = _match_frames()
    relabelled = toward_105.assign(
        team_attacking_direction=toward_105["team_attacking_direction"].map({"ltr": "rtl", "rtl": "ltr"})
    )
    assert not np.allclose(_vector(corner, relabelled, model), _vector(corner, toward_105, model))


def test_a_corner_whose_team_has_no_direction_in_the_frames_has_no_run_vector():
    model = _model()
    corner = _one_corner("left")
    frames = _match_frames()
    assert np.isfinite(_vector(corner, frames, model)).all()  # the other side: with its direction, a vector

    unlabelled_team = frames.assign(
        team_attacking_direction=frames["team_attacking_direction"].where(frames["team_id"] != "tA")
    )
    assert np.isnan(_vector(corner, unlabelled_team, model)).all()  # never a guess: no direction, no vector

    with pytest.warns(OrientationUnresolvedWarning):  # no team has a direction: the seam says so
        no_label = _vector(corner, frames.drop(columns="team_attacking_direction"), model)
    assert np.isnan(no_label).all()


@pytest.mark.parametrize("moment", ["t_init", "t_target"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_a_frame_more_than_0_2_s_from_the_time_gives_no_run_vector(moment, sign):
    """Both sides of the limit, at each end of the window. The marks stand on both sides: they say why."""
    model, frames, corner = _model(), _match_frames(), _one_corner("left")
    inside, outside = (corner.assign(**{moment: corner[moment] + sign * d}) for d in (0.2, 0.201))
    np.testing.assert_allclose(_vector(inside, frames, model), _vector(corner, frames, model))
    out = compute_corner_run_encoding(outside, frames, model=model)
    assert out[model.run_column_names()].isna().all(axis=None)
    assert out["init_frame_time"].tolist() == [98.0]


def test_the_marks_say_what_the_camera_saw_at_each_end():
    model, frames, corner = _model(), _match_frames(), _one_corner("left")
    hidden = frames["frame_id"].eq(1) & frames["player_id"].isin(["pa", "pb"]) | frames["player_id"].eq("d1")
    seen = frames.assign(source_provider="skillcorner", visibility=~hidden)
    marks = compute_corner_run_encoding(corner, seen, model=model).iloc[0]
    assert marks[CORNER_ENCODING_MARKS].tolist() == pytest.approx([98.0, 1 / 3, 1.0])  # the defender takes no part
    np.testing.assert_allclose(_vector(corner, seen, model), _vector(corner, frames, model))  # a mark, not a filter

    pair = FrameSnapshots(seen).canonical_pair(1, "tA", "left", 98.0, 101.5)
    assert pair is not None  # each place of a run says if the camera detected it
    assert pair.set_index("player_id")[["detected_i", "detected_t"]].to_dict("index") == {
        "pa": {"detected_i": False, "detected_t": True},
        "pb": {"detected_i": False, "detected_t": True},
        "ga": {"detected_i": True, "detected_t": True},
    }

    no_flag = compute_corner_run_encoding(corner, frames.assign(source_provider="sportec"), model=model).iloc[0]
    assert no_flag[CORNER_ENCODING_MARKS].tolist() == [98.0, 1.0, 1.0]

    short = compute_corner_run_encoding(_corners(), _frames(), model=model).iloc[1]
    assert short[CORNER_ENCODING_MARKS].isna().all()


@pytest.mark.parametrize("provider", ["skillcorner", "gradientsports"])
@pytest.mark.parametrize(
    "read",
    [
        lambda frames: FrameSnapshots(frames).nearest(1, 98.0, "tA"),
        lambda frames: FrameSnapshots(frames).canonical(1, "tA", "left", 98.0),
        lambda frames: compute_corner_run_encoding(_one_corner("left"), frames, model=_model()),
    ],
    ids=["nearest", "canonical", "encoding"],
)
def test_frames_that_do_not_say_whom_the_camera_saw_are_refused(read, provider):
    frames = _match_frames().assign(source_provider=provider)
    with pytest.raises(KeyError, match="visibility"):
        read(frames)
    first = frames["frame_id"].eq(1)  # one frame with places and no flag is enough
    flag = pd.Series(True, index=frames.index, dtype="boolean").mask(first)
    for visibility in (None, flag):
        with pytest.raises(ValueError, match="visibility"):
            read(frames.assign(visibility=visibility))
    read(frames.assign(visibility=flag, x=frames["x"].mask(first)))  # nobody saw a player who has no place
    assert read(frames.assign(visibility=True)) is not None


def _without_position(rows: pd.Series) -> pd.DataFrame:
    frames = _match_frames()
    return frames.assign(x=frames["x"].mask(rows), y=frames["y"].mask(rows))


@pytest.mark.parametrize("frame_id", [1, 2])
@pytest.mark.parametrize("players", [["pa"], ["pa", "pb", "ga"]])
def test_a_corner_with_a_missing_position_has_no_run_vector(players, frame_id):
    """Not a vector of the players who are left, and not a vector of zeros: nobody can say who ran where."""
    rows = _match_frames()["player_id"].isin(players) & _match_frames()["frame_id"].eq(frame_id)
    frames = _without_position(rows)
    assert np.isnan(_vector(_one_corner("left"), frames, _model())).all()
    assert FrameSnapshots(frames).canonical_pair(1, "tA", "left", 98.0, 101.5) is None


def test_a_defender_with_no_position_and_a_player_with_no_row_change_no_run_vector():
    model, corner, frames = _model(), _one_corner("left"), _match_frames()
    vector = _vector(corner, frames, model)
    np.testing.assert_array_equal(_vector(corner, _without_position(frames["team_id"].eq("tB")), model), vector)
    one_row_less = frames[~(frames["player_id"].eq("pa") & frames["frame_id"].eq(2))]
    neither_row = frames[~frames["player_id"].eq("pa")]
    np.testing.assert_array_equal(_vector(corner, one_row_less, model), _vector(corner, neither_row, model))
    assert np.isfinite(_vector(corner, one_row_less, model)).all()


def test_a_right_corner_is_the_mirror_of_a_left_corner():
    """The corner's side decides the y flip: a left corner and its mirror from the right flag give one run vector.
    Fails when the flip is removed."""
    model = _model()
    left = _match_frames()
    right = left.assign(y=_WIDTH - left["y"])
    expected = _vector(_one_corner("left"), left, model)
    assert not np.allclose(_vector(_one_corner("left"), right, model), expected)  # the flip has something to do
    np.testing.assert_allclose(_vector(_one_corner("right"), right, model), expected, atol=1e-9)


def test_the_direction_is_read_for_each_period():
    """The teams change ends: tA attacks toward x = 105 in period 1 and toward x = 0 in period 2. Fails when one
    direction serves both periods."""
    model = _model()
    first = _match_frames()
    second = _turned_by_180_degrees(first).assign(period_id=2, frame_id=first["frame_id"] + 2)
    frames = pd.concat([first, second], ignore_index=True)
    corner = _one_corner("left")
    expected = _vector(corner, first, model)
    np.testing.assert_allclose(_vector(corner, frames, model), expected, atol=1e-9)
    np.testing.assert_allclose(_vector(corner.assign(period_id=2), frames, model), expected, atol=1e-9)


def test_a_period_spelled_two_ways_in_the_frames_gives_the_same_run_vector():
    """One period with two spellings is one: the direction lookup reads it as ``nearest`` does."""
    model = _model()
    one = _match_frames()
    two = one.astype({"period_id": object})
    second_frame = two["frame_id"] == 2
    two.loc[second_frame, "period_id"] = two.loc[second_frame, "period_id"].astype(str)
    assert two["period_id"].map(type).nunique() == 2
    corner = _one_corner("left")
    expected = _vector(corner, one, model)
    assert (expected > 1e-6).sum() > 1
    np.testing.assert_allclose(_vector(corner, two, model), expected, atol=1e-9)


@pytest.mark.parametrize("event_team", ["tA", "tB"])
def test_freeze_frames_do_not_say_where_a_team_attacks(event_team):
    """A freeze frame is in the direction of its own event's team, and both teams carry one label. So the label does
    not say where the corner's team attacks: the run vector is missing, with a warning, for either team's event."""
    scene = _match_frames().query("frame_id == 1")
    if event_team == "tB":
        scene = scene.assign(x=_LENGTH - scene["x"], y=_WIDTH - scene["y"])
    snapshots = scene[["team_id", "x", "y"]].assign(action_id=0, is_goalkeeper=False)
    event = {"action_id": 0, "game_id": "g1", "period_id": 1, "time_seconds": 100.0, "start_x": 105.0, "start_y": 0.0}
    frames, _ = snapshot_to_tracking_frames(snapshots, pd.DataFrame([event]))
    frames = to_typed_ids(frames)  # it numbers the players
    assert set(frames.loc[~frames["is_ball"], "team_attacking_direction"]) == {"ltr"}
    corner = _one_corner("left").assign(t_init=100.0, t_target=100.0)  # the time of the one picture
    with pytest.warns(OrientationUnresolvedWarning, match="one direction"):
        assert np.isnan(_vector(corner, frames, _model())).all()


def test_one_direction_for_both_teams_in_one_period_leaves_the_other_period_alone():
    model = _model()
    first = _match_frames()
    second = first.assign(period_id=2, frame_id=first["frame_id"] + 2, team_attacking_direction="ltr")
    frames = pd.concat([first, second], ignore_index=True)
    corner = _one_corner("left")
    expected = _vector(corner, first, model)
    with pytest.warns(OrientationUnresolvedWarning, match=r"period\(s\) \[2\.0\]"):
        np.testing.assert_allclose(_vector(corner, frames, model), expected, atol=1e-9)
    with pytest.warns(OrientationUnresolvedWarning):
        assert np.isnan(_vector(corner.assign(period_id=2), frames, model)).all()


@pytest.mark.parametrize("labels", ["two tables joined", "one label", "named as a column", "two levels"])
def test_the_row_labels_of_the_frames_do_not_change_the_run_vector(labels):
    """The frames' index is the caller's own: two periods joined with ``pd.concat`` repeat their labels."""
    model = _model()
    first = _match_frames()
    second = _turned_by_180_degrees(first).assign(period_id=2, frame_id=first["frame_id"] + 2)
    frames = pd.concat([first, second])  # each label twice
    n = len(frames)
    if labels == "one label":
        frames.index = [0] * n
    elif labels == "named as a column":
        frames.index = pd.RangeIndex(n, name="team_id")
    elif labels == "two levels":
        frames.index = pd.MultiIndex.from_arrays([frames["period_id"], frames["period_id"]])
    corner = _one_corner("left")
    expected = _vector(corner, first, model)
    assert (expected > 1e-6).sum() > 1
    for period in (1, 2):
        np.testing.assert_allclose(_vector(corner.assign(period_id=period), frames, model), expected, atol=1e-9)
