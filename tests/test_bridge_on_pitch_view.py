"""The seam ``silly_kicks.bridge.on_pitch_view``: the frames without the player rows that the typed mark puts off the
pitch (ADR-144, ADR-148).

The mark is ``on_pitch`` of the ``tracking`` table. A false mark drops the row, and a true or a null mark keeps it.
The ball rows, and the rows of an absent player, have no mark and stay. The view reads the frames of the tables' match
only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.bridge import on_pitch_view, to_frames
from silly_kicks.id_compat import canonical_id_series, ids_match
from silly_kicks.tracking.schema import KLOPPY_TRACKING_FRAMES_COLUMNS
from tests import _typed_matches as T
from tests.test_bridge_frames import _AWAY, _ball, _player, _tables

#: The false marks of each committed input with a false mark (spec 3.1: the read of the raw file).
FALSE_MARKS = {"dfl": 29, "gradientsports": 20, "skillcorner": 216}


def _frame_ids(frames: pd.DataFrame, player: str) -> list[int]:
    """The frames in which ``player`` has a row."""
    return sorted(frames.loc[ids_match(frames["player_id"], player).to_numpy(), "frame_id"].tolist())


def _keys(frames: pd.DataFrame) -> set[tuple[int, int, str]]:
    """The (period, frame, player) of each player row."""
    rows = frames.loc[~frames["is_ball"].to_numpy(dtype=bool)]
    ids = canonical_id_series(rows["player_id"].astype(object))
    return set(zip(rows["period_id"].tolist(), rows["frame_id"].tolist(), ids.tolist(), strict=True))


def _marked(tables, mark: bool | None) -> set[tuple[int, int, str]]:
    """The (period, frame, player) of each player row of ``tracking`` with the mark ``mark`` (``None``: null)."""
    track = tables["tracking"].to_pandas()
    track = track[track["player_id"].ne("ball")]  # the typed table names the ball "ball"
    rows = track[track["on_pitch"].isna()] if mark is None else track[track["on_pitch"].eq(mark)]
    ids = canonical_id_series(rows["player_id"].astype(object))
    return set(zip(rows["period_id"].tolist(), rows["frame_id"].tolist(), ids.tolist(), strict=True))


def test_a_player_marked_off_the_pitch_leaves_the_frames():
    tables = _tables(
        [
            *(_player(p, on_pitch=True, frame=1) for p in ("9", "10")),
            _ball(frame=1),
            _player("9", on_pitch=False, frame=2),
            _player("10", on_pitch=True, frame=2),
            _ball(frame=2),
        ]
    )
    frames = to_frames(tables)
    view = on_pitch_view(frames, tables)
    assert _frame_ids(frames, "9") == [1, 2]
    assert _frame_ids(view, "9") == [1]  # the false row goes; the same player at a frame marked true stays
    assert _frame_ids(view, "10") == [1, 2]
    assert len(view) == len(frames) - 1


def test_a_row_with_a_null_mark_stays():
    tables = _tables([_player("9", on_pitch=None), _player("10", on_pitch=False), _ball()])
    view = on_pitch_view(to_frames(tables), tables)
    assert _frame_ids(view, "9") == [1]  # the band row: "not known", so it stays
    assert _frame_ids(view, "10") == []  # the false row of the same frame goes


def test_an_absent_player_row_stays():
    absent = [{"game_id": "7", "period_id": 1, "frame_id": 1, "player_id": "20", "team_id": _AWAY}]
    tables = _tables([_player("9", on_pitch=False), _player("10", on_pitch=True), _ball()], absent=absent)
    frames = to_frames(tables)
    view = on_pitch_view(frames, tables)
    assert _frame_ids(frames, "20") == [1]  # to_frames adds the absent player's row
    assert _frame_ids(view, "20") == [1]  # it has no mark, so it stays
    assert _frame_ids(view, "9") == []  # the false row of the same frame goes


def test_the_ball_rows_stay():
    tables = _tables(
        [
            _player("9", on_pitch=False, frame=1),
            _player("10", on_pitch=True, frame=1),
            _ball(frame=1),
            _player("9", on_pitch=False, frame=2),
            _player("10", on_pitch=True, frame=2),
            _ball(None, None, frame=2),
        ]
    )
    frames = to_frames(tables)
    view = on_pitch_view(frames, tables)
    ball = frames["is_ball"].to_numpy(dtype=bool)
    assert frames.loc[ball, "x"].isna().tolist() == [False, True]  # a ball row with and one with no position
    assert len(view) == len(frames) - 2  # non-vacuity: the two false rows go
    pd.testing.assert_frame_equal(
        view[view["is_ball"].to_numpy(dtype=bool)].reset_index(drop=True),
        frames[ball].reset_index(drop=True),
        check_exact=True,
    )


def _nine_off() -> tuple[dict, pd.DataFrame]:
    """Tables with player 9 marked off the pitch and player 10 on it at frame 1, and their frames."""
    tables = _tables([_player("9", on_pitch=False), _player("10", on_pitch=True), _ball()])
    return tables, to_frames(tables)


def _row_of(frames: pd.DataFrame, player: str) -> np.ndarray:
    """The row mask of ``player`` in ``frames``."""
    return ids_match(frames["player_id"], player).to_numpy()


@pytest.mark.parametrize(
    "spelled",
    [
        pytest.param(lambda s, at: s.astype(object).where(~at, None), id="object-none"),
        pytest.param(lambda s, at: s.astype(object).where(~at, np.nan), id="object-nan"),
        pytest.param(lambda s, at: s.astype(object).where(~at, pd.NA), id="object-na"),
        pytest.param(lambda s, at: s.astype("Int64").where(~at, pd.NA), id="extension-na"),
        pytest.param(lambda s, at: s.astype("float64").where(~at, np.nan), id="float-nan"),
    ],
)
def test_a_row_with_no_period_has_no_mark_and_stays(spelled):
    tables, frames = _nine_off()
    assert _frame_ids(on_pitch_view(frames, tables), "9") == []  # other side: with its period, the row goes
    at = _row_of(frames, "9")
    unknown = frames.assign(period_id=spelled(frames["period_id"], at))
    view = on_pitch_view(unknown, tables)
    assert _frame_ids(view, "9") == [1]  # no period: the mark cannot rule the row out (ADR-141)
    pd.testing.assert_frame_equal(view, unknown.reset_index(drop=True), check_exact=True)


@pytest.mark.parametrize(
    "spelled",
    [
        pytest.param(lambda s, at: s.map({True: "True", False: "False"}).astype(object), id="object-text"),
        pytest.param(lambda s, at: s.astype("boolean").where(~at, pd.NA), id="boolean-na"),
        pytest.param(lambda s, at: s.astype("float64").where(~at, np.nan), id="float-nan"),
        pytest.param(lambda s, at: s.astype(object).where(~at, np.nan), id="object-nan"),
    ],
)
def test_the_ball_flag_is_read_by_its_meaning(spelled):
    tables, frames = _nine_off()
    at = _row_of(frames, "9")
    flagged = frames.assign(is_ball=spelled(frames["is_ball"], at))
    view = on_pitch_view(flagged, tables)
    assert _frame_ids(view, "9") == []  # "False", or no value: no ball, so the mark rules the row out
    assert _frame_ids(view, "10") == [1]
    assert len(view) == len(frames) - 1


def test_ball_flag_text_with_no_meaning_is_refused():
    tables, frames = _nine_off()
    with pytest.raises(ValueError, match=r"flag text '[YN]' is neither a true word"):
        on_pitch_view(frames.assign(is_ball=frames["is_ball"].map({True: "Y", False: "N"}).astype(object)), tables)


def test_tables_with_no_tracking_table_give_the_frames_back():
    tables = T.tables("statsbomb")  # the 360 frames come from the freeze frames: the tracking table has no row
    assert tables["tracking"].num_rows == 0
    frames = to_frames(tables)
    view = on_pitch_view(frames, tables)
    assert len(view.columns) == 22
    pd.testing.assert_frame_equal(view, frames, check_exact=True)
    assert view is not frames


def test_the_view_keeps_the_columns_and_dtypes_of_its_input():
    tables = T.typed_match_with_false_mark("dfl")
    frames = to_frames(tables)
    view = on_pitch_view(frames, tables)
    assert len(view) < len(frames)  # non-vacuity: rows go
    assert list(frames.columns) == list(KLOPPY_TRACKING_FRAMES_COLUMNS)
    assert list(view.columns) == list(frames.columns)
    pd.testing.assert_series_equal(view.dtypes, frames.dtypes)


def test_the_view_reads_any_id_form():
    tables = T.typed_match_with_false_mark("gradientsports")
    text = to_frames(tables)
    integer = text.assign(
        game_id=pd.to_numeric(text["game_id"]).astype("int64"),
        player_id=pd.to_numeric(text["player_id"]).astype("Int64"),
        team_id=pd.to_numeric(text["team_id"]).astype("Int64"),
    )
    by_text, by_integer = on_pitch_view(text, tables), on_pitch_view(integer, tables)
    assert len(by_text) == len(text) - FALSE_MARKS["gradientsports"]  # non-vacuity: the false rows go
    assert _keys(by_integer) == _keys(by_text)
    assert by_integer["player_id"].dtype == "Int64"  # the integer form is kept


def test_the_view_changes_neither_input():
    tables = T.typed_match_with_false_mark("dfl")
    held = dict(tables)
    frames = to_frames(tables)
    before = frames.copy(deep=True)
    view = on_pitch_view(frames, tables)
    assert len(view) < len(frames)  # non-vacuity: the view drops rows
    pd.testing.assert_frame_equal(frames, before, check_exact=True)
    assert list(tables) == list(held)
    assert all(tables[name] is held[name] for name in held)
    assert view is not frames


def test_the_view_twice_equals_the_view_once():
    tables = T.typed_match_with_false_mark("dfl")
    frames = to_frames(tables)
    once = on_pitch_view(frames, tables)
    assert len(once) < len(frames)  # non-vacuity: the first call drops at least one row
    pd.testing.assert_frame_equal(on_pitch_view(once, tables), once, check_exact=True)


@pytest.mark.parametrize("provider", sorted(FALSE_MARKS))
def test_each_provider_mark_drops_its_false_rows(provider):
    tables = T.typed_match_with_false_mark(provider)
    false = _marked(tables, False)
    assert len(false) == FALSE_MARKS[provider] > 0  # the read of the raw file gives the false marks
    frames = to_frames(tables)
    view = on_pitch_view(frames, tables)
    assert len(frames) - len(view) == len(false)
    assert _keys(frames) - _keys(view) == false  # the seam drops exactly those rows
    null = _marked(tables, None)
    assert null  # the input holds null marks
    assert null <= _keys(view)  # the null-marked rows of the same input stay


def _match(game_id: str):
    tables = _tables([_player("9", on_pitch=False), _player("10", on_pitch=True), _ball()], game_id=game_id)
    return tables, to_frames(tables)


def test_frames_of_another_match_are_refused_with_both_ids():
    tables, _ = _match("70001")
    _, other = _match("80002")
    with pytest.raises(ValueError, match="70001") as raised:
        on_pitch_view(other, tables)
    assert "80002" in str(raised.value)


def test_frames_of_the_match_and_another_match_are_refused():
    tables, frames = _match("70001")
    _, other = _match("80002")
    assert len(on_pitch_view(frames, tables)) == len(frames) - 1  # the other side: the match's own frames pass
    with pytest.raises(ValueError, match="80002"):
        on_pitch_view(pd.concat([frames, other], ignore_index=True), tables)


def test_frames_with_no_row_are_refused():
    tables, frames = _match("70001")
    with pytest.raises(ValueError, match="70001"):
        on_pitch_view(frames.iloc[:0], tables)
