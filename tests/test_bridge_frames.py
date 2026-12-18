"""``silly_kicks.bridge.to_frames``: one test for each rule, on small made tables (ADR-145)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from silly_kicks.bridge import to_frames
from silly_kicks.ingest.schema import METADATA, PERIODS, PLAYERS, TRACKING, TRACKING_ABSENT, TRACKING_UNIDENTIFIED
from silly_kicks.tracking.preprocess import PreprocessConfig, derive_velocities, smooth_frames
from silly_kicks.tracking.schema import KLOPPY_TRACKING_FRAMES_COLUMNS

_HOME, _AWAY = "100", "200"
_PLAYERS = {"9": _HOME, "10": _HOME, "20": _AWAY, "3": _AWAY}
_KEEPERS = ("9", "20")


def _player(player_id, x: float | None = 0.0, y: float | None = 0.0, *, frame=1, period=1, seconds=None, **more):
    more.setdefault("team_id", _PLAYERS.get(player_id))
    return _row(player_id, x, y, frame=frame, period=period, seconds=seconds, **more)


def _ball(x: float | None = 0.0, y: float | None = 0.0, *, frame=1, period=1, seconds=None, **more):
    return _row("ball", x, y, frame=frame, period=period, seconds=seconds, team_id="ball", **more)


def _row(player_id, x, y, *, frame, period, seconds, **more):
    micros = round((frame / 10 if seconds is None else seconds) * 1_000_000)
    base = {"game_id": "7", "period_id": period, "frame_id": frame, "timestamp": micros, "player_id": player_id}
    return {**base, "x": x, "y": y, **more}


def _table(declared, rows):
    """The rows as a table with the declared types. A column that a row leaves out is null."""
    columns = {
        f.name: pa.array([r.get(f.name) for r in rows], pa.int64() if pa.types.is_duration(f.type) else f.type).cast(
            f.type
        )
        for f in declared.schema
    }
    return pa.table(columns, schema=declared.schema)


def _tables(
    tracking,
    *,
    provider="gradientsports",
    absent=(),
    unidentified=(),
    home_attacks_right=None,
    keepers=_KEEPERS,
    **metadata,
):
    meta = {"provider": provider, "game_id": "7", "home_team_id": _HOME, "away_team_id": _AWAY, "z_source": "measured"}
    meta |= {"pitch_length": 105.0, "pitch_width": 68.0, "fps": 10.0} | metadata
    players = [
        {"game_id": "7", "player_id": p, "team_id": t, "is_goalkeeper": p in keepers, "is_goalkeeper_source": "native"}
        for p, t in _PLAYERS.items()
    ]
    right = {1: True, 2: True} if home_attacks_right is None else home_attacks_right
    return {
        "metadata": _table(METADATA, [meta]),
        "players": _table(PLAYERS, players),
        "periods": _table(
            PERIODS, [{"game_id": "7", "period_id": p, "home_attacks_right": v} for p, v in right.items()]
        ),
        "tracking": _table(TRACKING, tracking),
        "tracking_absent": _table(TRACKING_ABSENT, list(absent)),
        "tracking_unidentified": _table(TRACKING_UNIDENTIFIED, list(unidentified)),
    }


def _of(frames, player_id):
    return frames[frames["player_id"].eq(player_id)].iloc[0]


def test_the_frames_have_the_declared_columns_and_types_and_text_ids():
    frames = to_frames(_tables([_player("9"), _player("20"), _ball()]))
    assert list(frames.columns) == list(KLOPPY_TRACKING_FRAMES_COLUMNS)
    assert {c: str(t) for c, t in frames.dtypes.items()} == KLOPPY_TRACKING_FRAMES_COLUMNS
    assert frames["player_id"].tolist()[:2] == ["9", "20"] and frames["team_id"].tolist()[:2] == [_HOME, _AWAY]
    assert set(frames["game_id"]) == {"7"} and list(frames.index) == [0, 1, 2]


def test_the_ball_row_has_no_id_no_direction_and_no_keeper():
    ball = to_frames(_tables([_player("9"), _ball(1.0, 2.0, z=0.4)])).iloc[-1]
    assert ball["is_ball"] and not ball["is_goalkeeper"]
    assert ball[["player_id", "team_id", "team_attacking_direction", "is_goalkeeper_source"]].isna().all()
    assert (ball["x"], ball["y"], ball["z"]) == (np.float32(53.5), np.float32(36.0), np.float32(0.4))


@pytest.mark.parametrize("provider", ["dfl", "gradientsports", "skillcorner"])
def test_the_input_is_not_changed(provider):
    tables = _tables([_player("9"), _player("3"), _ball()], provider=provider, absent=[_player("20")])
    before = {name: table.to_pylist() for name, table in tables.items()}
    to_frames(tables)
    assert {name: table.to_pylist() for name, table in tables.items()} == before


@pytest.mark.parametrize("provider", ["metrica", "wyscout"])
def test_a_provider_with_no_rule_is_refused_by_name(provider):
    with pytest.raises(ValueError, match=provider):
        to_frames(_tables([_player("9")], provider=provider))


@pytest.mark.parametrize(
    ("provider", "name"), [("dfl", "sportec"), ("gradientsports",) * 2, ("skillcorner",) * 2], ids=lambda v: v
)
def test_the_provider_has_the_librarys_name(provider, name):
    frames = to_frames(_tables([_player("9")], provider=provider))
    assert set(frames["source_provider"]) == {name} and set(frames["z_source"]) == {"measured"}


@pytest.mark.parametrize("provider", ["dfl", "gradientsports", "skillcorner"])
def test_a_position_goes_from_the_pitch_of_the_match_to_105_by_68(provider):
    tables = _tables(
        [_player("9", 25.0, -13.0), _player("10", None, None)], provider=provider, pitch_length=100.0, pitch_width=65.0
    )
    frames = to_frames(tables)
    assert (_of(frames, "9")["x"], _of(frames, "9")["y"]) == (np.float32(78.75), np.float32(20.4))
    assert _of(frames, "10")[["x", "y"]].isna().all()


@pytest.mark.parametrize("provider", ["dfl", "gradientsports", "skillcorner"])
def test_a_body_off_the_pitch_keeps_its_place(provider):
    """A ball that has crossed the goal line is a goal, and a keeper can stand behind it: no position is clamped."""
    frames = to_frames(_tables([_player("9", -54.0, 36.5), _ball(54.5, -35.0)], provider=provider))
    assert frames["x"].tolist() == [-1.5, 107.0] and frames["y"].tolist() == [70.5, -1.0]


def test_skillcorner_turns_the_stored_position_and_the_others_do_not():
    """The released bits: SkillCorner stores a position in the source's direction and then turns it."""
    x, y, right = 11.523, -7.77, {1: False}
    stored_x, stored_y = np.float32((-x / 52.5) * 52.5 + 52.5), np.float32((-y / 34.0) * 34.0 + 34.0)
    row = _of(to_frames(_tables([_player("9", x, y)], provider="skillcorner", home_attacks_right=right)), "9")
    assert (row["x"], row["y"]) == (np.float32(105) - stored_x, np.float32(68) - stored_y)
    other = _of(to_frames(_tables([_player("9", x, y)], home_attacks_right=right)), "9")
    assert (other["x"], other["y"]) == (np.float32(x + 52.5), np.float32(y + 34.0))
    assert row["x"] != other["x"]  # the two orders differ in the last bit of this position


@pytest.mark.parametrize("provider", ["dfl", "gradientsports", "skillcorner"])
def test_a_time_is_the_whole_microsecond_of_the_period(provider):
    second = [_player("9", period=2, seconds=100.1)]
    assert to_frames(_tables(second, provider=provider))["time_seconds"].tolist() == [100.1]
    assert 2800.1 - 2700.0 != 100.1  # the match clock minus the start of the period, as 4.158.0


def test_a_missing_frame_rate_comes_from_the_times():
    rows = [_player("9", frame=f, seconds=f / 25) for f in (10, 11, 12, 20)]
    rows += [_player("9", frame=f, period=2, seconds=f / 25) for f in (30, 31)]
    assert set(to_frames(_tables(rows, fps=None))["frame_rate"]) == {25.0}
    assert set(to_frames(_tables(rows, fps=29.97))["frame_rate"]) == {29.97}


def test_the_home_team_attacks_to_the_right_where_the_direction_is_known():
    rows = [_player(p, period=q) for q in (1, 2, 3) for p in ("9", "20")]
    frames = to_frames(_tables(rows, home_attacks_right={1: True, 2: False, 3: None}))
    labels = {q: g["team_attacking_direction"].tolist() for q, g in frames.groupby("period_id")}
    assert labels[1] == labels[2] == ["ltr", "rtl"]
    assert frames.loc[frames["period_id"].eq(3), "team_attacking_direction"].isna().all()


def test_a_row_with_no_team_has_no_direction():
    frames = to_frames(_tables([_player("9"), _player("77", team_id=None)]))
    assert _of(frames, "9")["team_attacking_direction"] == "ltr"
    assert pd.isna(_of(frames, "77")["team_attacking_direction"]) and pd.isna(_of(frames, "77")["team_id"])


@pytest.mark.parametrize("provider", ["dfl", "gradientsports", "skillcorner"])
def test_a_ball_row_with_no_position_stays(provider):
    frames = to_frames(_tables([_player("9"), _ball(frame=2, x=None, y=None)], provider=provider))
    empty = frames[frames["frame_id"].eq(2)]
    assert empty["is_ball"].tolist() == [True] and empty[["x", "y"]].isna().all(axis=None)


def test_an_absent_player_is_a_row_with_no_position_in_a_frame_with_a_player_record():
    tracking = [
        _player("9", ball_state="dead", speed=3.0, is_detected=True),
        _ball(ball_state="dead"),
        _ball(frame=2, ball_state="alive"),
        _ball(frame=3, ball_state="alive"),
    ]
    absent = [_player("20", frame=f) for f in (1, 2, 3)]
    unidentified = [_player("20", frame=3, label_in_frame=1, copy_index=0)]
    frames = to_frames(_tables(tracking, absent=absent, unidentified=unidentified))
    rows = frames[frames["player_id"].eq("20")]
    assert rows["frame_id"].tolist() == [1, 3]  # frame 2 holds no player record
    assert rows["ball_state"].tolist() == ["dead", "alive"] and rows["time_seconds"].tolist() == [0.1, 0.3]
    assert rows[["x", "y", "z", "speed", "speed_source", "visibility"]].isna().all(axis=None)
    assert rows["team_attacking_direction"].tolist() == ["rtl", "rtl"] and rows["is_goalkeeper"].all()


def test_a_period_whose_players_are_not_known_has_ids_a_direction_and_the_ball():
    """The repaired extra time of Gradient Sports: the player lists stand under the wrong teams."""
    tracking = [_ball(5.0, 5.0, period=3)]
    unidentified = [_player("9", 1.0, 1.0, period=3, label_in_frame=k, copy_index=0) for k in (1, 2)]
    absent = [_player(p, period=3) for p in _PLAYERS]
    tables = _tables(tracking, absent=absent, unidentified=unidentified, home_attacks_right={3: True})
    frames = to_frames(tables)
    players = frames[~frames["is_ball"]]
    assert players["player_id"].tolist() == list(_PLAYERS) and players[["x", "y"]].isna().all(axis=None)
    assert players["team_attacking_direction"].tolist() == ["ltr", "ltr", "rtl", "rtl"]
    assert frames["x"].iloc[-1] == np.float32(57.5)


def test_a_state_a_height_and_a_flag_are_the_typed_value_or_missing():
    given = _player("9", z=0.0, is_detected=False, ball_state="dead")
    frames = to_frames(_tables([given, _player("10"), _ball(is_detected=True)]))
    first, second, ball = (frames.iloc[i] for i in range(3))
    assert (first["z"], first["visibility"], first["ball_state"]) == (0.0, False, "dead")
    assert second[["z", "visibility", "ball_state"]].isna().all() and ball["visibility"] is True


def test_the_detection_flag_stays_through_the_smoothing_and_the_velocity_step():
    rows = [_player("9", f / 10, 0.0, frame=f, is_detected=f % 2 == 0) for f in range(1, 12)]
    frames = to_frames(_tables(rows, provider="skillcorner"))
    prepared = derive_velocities(smooth_frames(frames, config=PreprocessConfig(smoothing_method="ema")))
    assert prepared["visibility"].tolist() == frames["visibility"].tolist() == [f % 2 == 0 for f in range(1, 12)]
    assert prepared["vx"].notna().any()  # the step did its work


def test_a_typed_speed_is_native_and_a_missing_one_has_no_source():
    frames = to_frames(_tables([_player("9", speed=4.5), _player("10")]))
    assert (_of(frames, "9")["speed"], _of(frames, "9")["speed_source"]) == (4.5, "native")
    assert _of(frames, "10")[["speed", "speed_source"]].isna().all()


def test_a_keeper_is_the_one_of_the_players_table_and_a_team_can_have_none():
    frames = to_frames(_tables([_player(p) for p in _PLAYERS], keepers=("9",)))
    assert frames.loc[frames["is_goalkeeper"], "player_id"].tolist() == ["9"]
    assert set(frames["is_goalkeeper_source"]) == {"native"}


@pytest.mark.parametrize(
    ("provider", "order"),
    [
        ("dfl", ["20", "9", "10", "3", None]),
        ("gradientsports", ["20", "9", "10", "3", None]),
        ("skillcorner", ["10", "20", "3", "9", None]),
    ],
)
def test_the_rows_of_a_frame_have_the_released_order(provider, order):
    frame = [_ball(), _player("20"), _player("9")]
    late = [_player("9", frame=2), _player("9", period=2, frame=0)]
    frames = to_frames(_tables([*late, *frame], provider=provider, absent=[_player("10"), _player("3")]))
    assert frames[["period_id", "frame_id"]].drop_duplicates().to_numpy().tolist() == [[1, 1], [1, 2], [2, 0]]
    ids = frames.loc[frames["period_id"].eq(1) & frames["frame_id"].eq(1), "player_id"]
    assert [None if pd.isna(i) else i for i in ids] == order
