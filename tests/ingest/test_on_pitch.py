"""The off-pitch mark (ADR-144): the shared rule of ``silly_kicks.ingest._on_pitch``.

Each test is named for the sentence of the rule that it proves, and each has a case on both sides of its band.
Times are µs on the period clock of the ``tracking`` table.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from silly_kicks.ingest import assert_domain, assert_key, assert_schema
from silly_kicks.ingest._on_pitch import (
    OWN_ACTION,
    PROVIDER_CODE,
    TOLERANCE_US,
    Instant,
    PlayerCodes,
    Span,
    _rows_by_player,
    absent_rows,
    codes_from_changes,
    first_rows,
    mark_rows,
    mark_tables,
    spans_from_changes,
    unmarked,
    with_mark,
)
from silly_kicks.ingest.schema import TRACKING, TRACKING_ABSENT, TRACKING_REPEATS, TRACKING_UNIDENTIFIED

S = 1_000_000  # one second in µs
FRAME = 40_000  # one frame at 25 Hz


def _mark(rows: list[tuple[int, int, str]], codes: dict[str, PlayerCodes]) -> list[tuple[bool | None, str | None]]:
    marks, sources = mark_rows([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], codes)
    return list(zip(marks.to_pylist(), sources.to_pylist(), strict=True))


def _sub(t: int, *, starter: bool | None, after: bool | None, banded: bool = True) -> PlayerCodes:
    at = Instant(1, t, banded=banded)
    return PlayerCodes(team_id="10", spans=spans_from_changes(starter, [(at, after)]), instants=(at,))


# --- the rule, in its order --------------------------------------------------------------------------------------


def test_off_code_makes_rows_after_the_band_false_and_rows_before_true():
    codes = {"7": _sub(600 * S, starter=True, after=False)}
    rows = [(1, 600 * S - S - FRAME, "7"), (1, 600 * S + S + FRAME, "7")]
    assert _mark(rows, codes) == [(True, PROVIDER_CODE), (False, PROVIDER_CODE)]


def test_on_code_makes_rows_after_the_band_true_and_rows_before_false():
    codes = {"8": _sub(600 * S, starter=False, after=True)}
    rows = [(1, 600 * S - S - FRAME, "8"), (1, 600 * S + S + FRAME, "8")]
    assert _mark(rows, codes) == [(False, PROVIDER_CODE), (True, PROVIDER_CODE)]


def test_the_band_holds_a_row_one_second_from_the_instant_and_not_one_frame_past_it():
    codes = {"7": _sub(600 * S, starter=True, after=False)}
    rows = [
        (1, 600 * S - S, "7"),  # 1 s before: in the band
        (1, 600 * S + S, "7"),  # 1 s after: in the band
        (1, 600 * S, "7"),  # at the instant
        (1, 600 * S - S - FRAME, "7"),  # 1 s + one frame before: decided
        (1, 600 * S + S + FRAME, "7"),  # 1 s + one frame after: decided
    ]
    assert _mark(rows, codes) == [
        (None, None),
        (None, None),
        (None, None),
        (True, PROVIDER_CODE),
        (False, PROVIDER_CODE),
    ]
    assert TOLERANCE_US == S


def test_a_band_is_on_the_period_of_its_instant_only():
    codes = {"7": _sub(0, starter=True, after=False)}  # an instant at 0 s of period 1
    rows = [(2, 0, "7"), (1, 0, "7")]
    assert _mark(rows, codes) == [(False, PROVIDER_CODE), (None, None)]


def test_a_change_at_a_break_makes_no_row_null():
    # A code with banded=False is a change at the break: no row is in a band, and the spans decide each side.
    codes = {"7": _sub(600 * S, starter=True, after=False, banded=False)}
    rows = [(1, 600 * S - FRAME, "7"), (1, 600 * S, "7"), (1, 600 * S + FRAME, "7")]
    assert _mark(rows, codes) == [(True, PROVIDER_CODE), (False, PROVIDER_CODE), (False, PROVIDER_CODE)]


def test_a_change_with_no_frame_in_its_band_leaves_every_row_decided():
    # The order is certain when no frame lies inside the tolerance.
    codes = {"7": _sub(600 * S, starter=True, after=False)}
    rows = [(1, 600 * S - 3 * S, "7"), (1, 600 * S + 3 * S, "7")]
    assert _mark(rows, codes) == [(True, PROVIDER_CODE), (False, PROVIDER_CODE)]


def test_starter_true_before_the_first_code_and_null_starter_with_no_code_is_null():
    codes = {
        "7": PlayerCodes(team_id="10", spans=spans_from_changes(True, [])),
        "9": PlayerCodes(team_id="10", spans=spans_from_changes(None, [])),
        "11": PlayerCodes(team_id="10", spans=spans_from_changes(False, [])),
    }
    rows = [(1, 0, "7"), (1, 0, "9"), (1, 0, "11")]
    assert _mark(rows, codes) == [(True, PROVIDER_CODE), (None, None), (False, PROVIDER_CODE)]


def test_a_change_to_an_undecided_value_leaves_the_rows_after_it_null():
    codes = {"7": _sub(600 * S, starter=True, after=None)}
    rows = [(1, 600 * S - 2 * S, "7"), (1, 600 * S + 2 * S, "7"), (2, 0, "7")]
    assert _mark(rows, codes) == [(True, PROVIDER_CODE), (None, None), (None, None)]


def test_own_action_proof_makes_rows_true_from_the_action_until_the_next_code():
    off = Instant(1, 600 * S)
    back_on = Instant(2, 900 * S)
    codes = {
        "7": PlayerCodes(
            team_id="10",
            spans=spans_from_changes(True, [(off, None), (back_on, False)]),
            instants=(off, back_on),
            own_actions=((1, 700 * S),),
        )
    }
    rows = [
        (1, 650 * S, "7"),  # after the code, before the action: null
        (1, 700 * S - FRAME, "7"),  # one frame before the action: null
        (1, 700 * S, "7"),  # at the action: true
        (2, 100 * S, "7"),  # later, no code between: true
        (2, 900 * S - S, "7"),  # the next code's band: null (rule 1 first)
        (2, 900 * S + 2 * S, "7"),  # after the next code: its span decides
    ]
    assert _mark(rows, codes) == [
        (None, None),
        (None, None),
        (True, OWN_ACTION),
        (True, OWN_ACTION),
        (None, None),
        (False, PROVIDER_CODE),
    ]


def test_the_tail_before_an_own_action_stays_null():
    # An own action inside the band of a code never makes a band row true.
    off = Instant(1, 600 * S)
    codes = {
        "7": PlayerCodes(
            team_id="10",
            spans=spans_from_changes(True, [(off, None)]),
            instants=(off,),
            own_actions=((1, 600 * S - S // 2),),
        )
    }
    rows = [(1, 600 * S - S // 4, "7"), (1, 600 * S + S // 2, "7"), (1, 600 * S + 2 * S, "7")]
    assert _mark(rows, codes) == [(None, None), (None, None), (None, None)]


def test_an_own_action_does_not_override_a_coded_span():
    codes = {"7": _sub(600 * S, starter=True, after=False)}
    codes["7"] = PlayerCodes(
        team_id="10", spans=codes["7"].spans, instants=codes["7"].instants, own_actions=((1, 700 * S),)
    )
    assert _mark([(1, 800 * S, "7")], codes) == [(False, PROVIDER_CODE)]


def test_a_row_with_no_codes_and_the_ball_row_are_null():
    codes = {"7": PlayerCodes(team_id="10", spans=spans_from_changes(True, []))}
    assert _mark([(1, 0, "ball"), (1, 0, "99")], codes) == [(None, None), (None, None)]


def test_spans_from_changes_refuses_changes_out_of_order():
    with pytest.raises(ValueError, match="order"):
        spans_from_changes(True, [(Instant(2, 0), False), (Instant(1, 0), True)])


def test_a_span_end_is_exclusive():
    span = Span(start=(1, 0), end=(1, 10 * S), on_pitch=True)
    codes = {"7": PlayerCodes(team_id="10", spans=(span,))}
    assert _mark([(1, 10 * S - 1, "7"), (1, 10 * S, "7")], codes) == [(True, PROVIDER_CODE), (None, None)]


# --- point 4: tracking_absent ------------------------------------------------------------------------------------


def test_a_coded_on_player_with_no_row_gives_one_absent_row_and_with_a_row_none():
    codes = {
        "7": PlayerCodes(team_id="10", spans=spans_from_changes(True, [])),
        "8": PlayerCodes(team_id="20", spans=spans_from_changes(False, [])),  # off: never absent
    }
    frames = ([1, 1], [100, 101], [4 * S, 4 * S + FRAME])
    present = ([1], [100], ["7"])
    table = absent_rows("3833", frames, present, codes)
    assert_schema(table, TRACKING_ABSENT)
    assert_key(table, TRACKING_ABSENT)
    assert table.to_pylist() == [
        {"game_id": "3833", "period_id": 1, "frame_id": 101, "player_id": "7", "team_id": "10"}
    ]


def test_an_absent_row_needs_a_decided_on_and_not_a_band_or_an_own_action():
    off = Instant(1, 600 * S)
    codes = {
        "7": PlayerCodes(
            team_id="10",
            spans=spans_from_changes(True, [(off, None)]),
            instants=(off,),
            own_actions=((1, 700 * S),),
        )
    }
    frames = ([1, 1, 1], [1, 2, 3], [600 * S - S // 2, 650 * S, 750 * S])
    assert absent_rows("3833", frames, ([], [], []), codes).num_rows == 0


def test_absent_rows_are_in_period_frame_and_player_string_order_whatever_the_input_order():
    """The order of the frames and of the players in the input does not set the order of the rows; ``player_id``
    sorts as a string ("10" before "9"), not as a number."""
    codes = {
        "9": PlayerCodes(team_id="20", spans=spans_from_changes(True, [])),
        "10": PlayerCodes(team_id="10", spans=spans_from_changes(True, [])),
    }
    frames = ([2, 1, 1], [7, 101, 100], [5 * S, 4 * S + FRAME, 4 * S])
    table = absent_rows("3833", frames, ([], [], []), codes)
    assert [(r["period_id"], r["frame_id"], r["player_id"], r["team_id"]) for r in table.to_pylist()] == [
        (1, 100, "10", "10"),
        (1, 100, "9", "20"),
        (1, 101, "10", "10"),
        (1, 101, "9", "20"),
        (2, 7, "10", "10"),
        (2, 7, "9", "20"),
    ]


def test_a_frame_given_twice_gives_two_equal_absent_rows():
    """Two rows with one key are equal in every column, so the order between them cannot be seen."""
    codes = {"7": PlayerCodes(team_id="10", spans=spans_from_changes(True, []))}
    table = absent_rows("3833", ([1, 1], [100, 100], [4 * S, 4 * S]), ([], [], []), codes)
    row = {"game_id": "3833", "period_id": 1, "frame_id": 100, "player_id": "7", "team_id": "10"}
    assert table.to_pylist() == [row, row]


def test_the_first_row_of_each_key_is_its_first_row_in_input_order():
    """One row per distinct key, in key order, and of the rows of one key the first one (not the last)."""
    assert first_rows(np.array([5, 3, 5, 3, 7], dtype=np.int64)).tolist() == [1, 0, 4]
    assert first_rows(np.empty(0, dtype=np.int64)).tolist() == []


def test_mark_rows_gives_typed_arrays_null_in_both_exactly_where_the_player_has_no_codes():
    codes = {"7": PlayerCodes(team_id="10", spans=spans_from_changes(True, []))}
    marks, sources = mark_rows([1, 1, 1], [S, S, S], ["7", "8", None], codes)
    assert marks.type == pa.bool_()
    assert sources.type == pa.string()
    assert marks.to_pylist() == [True, None, None]
    assert sources.to_pylist() == [PROVIDER_CODE, None, None]


# --- the columns ---------------------------------------------------------------------------------------------------


def _tracking_rows(declared, n: int) -> pa.Table:
    schema = unmarked(declared)
    values = {
        "game_id": ["3833"] * n,
        "frame_id": [100] * n,
        "period_id": [1] * n,
        "timestamp": [700 * S] * n,
        "team_id": ["10"] * (n - 1) + ["ball"],
        "player_id": ["7"] * (n - 1) + ["ball"],
        "copy_index": [1] * n,
        "label_in_frame": [7] * n,
    }
    return pa.table({f.name: pa.array(values.get(f.name, [None] * n), type=f.type) for f in schema}, schema=schema)


def test_with_mark_gives_the_declared_schema_and_a_null_source_exactly_where_the_mark_is_null():
    codes = {"7": PlayerCodes(team_id="10", spans=spans_from_changes(True, []))}
    table = with_mark(_tracking_rows(TRACKING, 2), TRACKING, codes)
    assert_schema(table, TRACKING)
    assert_domain(table, TRACKING)
    assert table.column("on_pitch").to_pylist() == [True, None]
    assert table.column("on_pitch_source").to_pylist() == [PROVIDER_CODE, None]


def test_a_repeat_row_has_the_mark_of_its_first_copy():
    codes = {"7": PlayerCodes(team_id="10", spans=spans_from_changes(True, []))}
    first = with_mark(_tracking_rows(TRACKING, 2), TRACKING, codes)
    repeat = with_mark(_tracking_rows(TRACKING_REPEATS, 2), TRACKING_REPEATS, codes)
    assert_schema(repeat, TRACKING_REPEATS)
    assert repeat.column("on_pitch").to_pylist() == first.column("on_pitch").to_pylist()
    assert repeat.column("on_pitch_source").to_pylist() == first.column("on_pitch_source").to_pylist()


def test_every_unidentified_row_is_null():
    codes = {"7": PlayerCodes(team_id="10", spans=spans_from_changes(True, []))}
    table = with_mark(_tracking_rows(TRACKING_UNIDENTIFIED, 3), TRACKING_UNIDENTIFIED, codes)
    assert_schema(table, TRACKING_UNIDENTIFIED)
    assert table.column("on_pitch").null_count == 3
    assert table.column("on_pitch_source").null_count == 3


def test_unmarked_drops_only_the_two_mark_columns():
    for declared in (TRACKING, TRACKING_REPEATS, TRACKING_UNIDENTIFIED):
        names = [f.name for f in declared.schema]
        assert [f.name for f in unmarked(declared)] == [n for n in names if n not in ("on_pitch", "on_pitch_source")]
        assert len(names) - len(unmarked(declared)) == 2


# --- the provider seam ---------------------------------------------------------------------------------------------


def test_codes_from_changes_orders_each_players_changes_and_reads_only_lineup_players():
    late, early = Instant(1, 600 * S), Instant(1, 300 * S)
    codes = codes_from_changes(
        [("7", "10", True), ("8", "10", False)],
        [("7", late, None), ("8", early, True), ("7", early, False), ("9", early, True)],  # 9: not in the lineup
        [("8", (1, 900 * S)), ("8", (1, 100 * S))],
    )
    assert set(codes) == {"7", "8"}
    assert codes["7"].instants == (early, late)
    assert codes["7"].spans == (Span(None, early.at, True), Span(early.at, late.at, False))
    assert codes["8"].spans == (Span(None, early.at, False), Span(early.at, None, True))
    assert codes["8"].own_actions == ((1, 100 * S), (1, 900 * S))


def test_mark_tables_marks_the_three_tables_and_adds_one_absent_row_per_missing_frame():
    codes = {"7": PlayerCodes(team_id="10", spans=spans_from_changes(True, []))}
    tracking = _tracking_rows(TRACKING, 2)  # frame 100: player 7 and the ball
    ball_only = tracking.slice(1, 1).to_pylist()[0] | {"frame_id": 101, "timestamp": 700 * S + FRAME}
    tracking = pa.concat_tables([tracking, pa.Table.from_pylist([ball_only], schema=tracking.schema)])
    tables = {
        "tracking": tracking,
        "tracking_repeats": _tracking_rows(TRACKING_REPEATS, 2),
        "tracking_unidentified": _tracking_rows(TRACKING_UNIDENTIFIED, 1),
        "periods": pa.table({"period_id": [1]}),
    }
    out = mark_tables(tables, "3833", codes)
    assert out["periods"] is tables["periods"]  # every other table is kept as it is
    for name, declared in (("tracking", TRACKING), ("tracking_repeats", TRACKING_REPEATS)):
        assert_schema(out[name], declared)
        assert out[name].column("on_pitch").to_pylist()[:2] == [True, None]
    assert out["tracking_unidentified"].column("on_pitch").to_pylist() == [None]
    assert_schema(out["tracking_absent"], TRACKING_ABSENT)
    assert out["tracking_absent"].to_pylist() == [  # a frame with only the ball row counts as a frame
        {"game_id": "3833", "period_id": 1, "frame_id": 101, "player_id": "7", "team_id": "10"}
    ]


def test_a_frame_is_read_at_the_time_of_its_first_tracking_row():
    """``tracking_absent`` reads each frame at the time of its first ``tracking`` row: here before player 7's off,
    so 7 is absent from the frame; at the time of the frame's last row (after the off) 7 would not be."""
    off = Instant(1, 700 * S + S // 2, banded=False)
    codes = {"7": PlayerCodes(team_id="10", spans=spans_from_changes(True, [(off, False)]), instants=(off,))}
    ball = _tracking_rows(TRACKING, 2).slice(1, 1).to_pylist()[0]  # frame 100 at 700 s, the ball row
    tracking = pa.Table.from_pylist([ball, ball | {"timestamp": 701 * S}], schema=unmarked(TRACKING))
    tables = {
        "tracking": tracking,
        "tracking_repeats": _tracking_rows(TRACKING_REPEATS, 1),
        "tracking_unidentified": _tracking_rows(TRACKING_UNIDENTIFIED, 1),
    }
    assert mark_tables(tables, "3833", codes)["tracking_absent"].to_pylist() == [
        {"game_id": "3833", "period_id": 1, "frame_id": 100, "player_id": "7", "team_id": "10"}
    ]


@pytest.mark.parametrize(
    "player_id",
    [
        pytest.param(["7", "9", "7", None, "ball", "9", "7"], id="repeats_and_a_null"),
        pytest.param([], id="no_row"),
        pytest.param([None, None], id="only_nulls"),
    ],
)
def test_the_rows_of_each_player_are_grouped_once_as_a_rescan_finds_them(player_id):
    """The grouping gives each player the rows that ``player_id == pid`` finds, in row order; a null id is in no
    group."""
    groups = _rows_by_player(player_id)
    expected = {pid: [i for i, p in enumerate(player_id) if p == pid] for pid in set(player_id) - {None}}
    assert {pid: rows.tolist() for pid, rows in groups.items()} == expected
