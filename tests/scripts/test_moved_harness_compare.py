"""The golden compare of the moved entry points (`_moved_harness.assert_matches_golden`): its rules for numbers.

Owner ruling 2026-11-23: a FLOAT compares at a relative tolerance of 1e-12, the bar for a last-bit difference
between CPU types (the platform's math functions are not correctly rounded on every CPU). Integers, strings, row
counts and keys stay exact. A wider tolerance exists only for an entry the owner ruled on. A number against a
missing value is a difference with its place, never an error of the compare itself."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from tests.scripts import _moved_harness as H

#: Two neighbouring float64 values (one last bit apart): what another CPU type gives for one computation.
A, A_NEXT = 1.1013906806293434, 1.101390680629343


def _plant(tmp_path, monkeypatch, name: str, write) -> None:
    """Plant a golden file ``m/<name>`` and the output file ``out/<name>`` with ``write(path, side)``."""
    monkeypatch.setattr(H, "GOLDENS", tmp_path / "goldens")
    (tmp_path / "goldens" / "m").mkdir(parents=True)
    (tmp_path / "out").mkdir()
    write(tmp_path / "goldens" / "m" / name, "golden")
    write(tmp_path / "out" / name, "got")
    (tmp_path / "goldens" / "m" / "RECORD.json").write_text(json.dumps({"files": {name: ""}}), encoding="utf-8")


def _compare(tmp_path, monkeypatch, golden, got, **kwargs):
    """Compare the JSON output ``got`` with the planted golden ``golden``."""
    sides = {"golden": golden, "got": got}
    _plant(tmp_path, monkeypatch, "out.json", lambda p, side: p.write_text(json.dumps(sides[side]), encoding="utf-8"))
    H.assert_matches_golden("m", tmp_path / "out", **kwargs)


def _compare_frames(tmp_path, monkeypatch, golden: pd.DataFrame, got: pd.DataFrame, **kwargs):
    sides = {"golden": golden, "got": got}
    _plant(tmp_path, monkeypatch, "t.parquet", lambda p, side: sides[side].to_parquet(p))
    H.assert_matches_golden("m", tmp_path / "out", **kwargs)


def _compare_text(tmp_path, monkeypatch, golden: str, got: str, **kwargs):
    sides = {"golden": golden, "got": got}
    _plant(tmp_path, monkeypatch, "run.out", lambda p, side: p.write_text(sides[side], encoding="utf-8"))
    H.assert_matches_golden("m", tmp_path / "out", **kwargs)


def test_the_cpu_bar_is_one_pinned_value():
    assert H.CPU_LAST_BIT_RTOL == 1e-12


def test_equal_values_pass_and_the_provenance_keys_are_left_out(tmp_path, monkeypatch):
    golden = {"a": 0.1, "n": 3, "rows": [{"x": 1.5}], "run_commit": "one"}
    _compare(tmp_path, monkeypatch, golden, {**golden, "run_commit": "another"})


def test_a_last_bit_difference_of_a_float_passes(tmp_path, monkeypatch):
    _compare(tmp_path, monkeypatch, {"a": A, "rows": [{"x": A}]}, {"a": A_NEXT, "rows": [{"x": A_NEXT}]})


def test_a_float_difference_above_the_cpu_bar_fails_with_its_place(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match=r"out\.json\.a"):
        _compare(tmp_path, monkeypatch, {"a": 1.0}, {"a": 1.0 + 1e-9})


@pytest.mark.parametrize(("golden", "got"), [(3, 4), (10**15, 10**15 + 1), ("a", "b"), (True, False)])
def test_integers_strings_and_flags_stay_exact(tmp_path, monkeypatch, golden, got):
    with pytest.raises(AssertionError, match=r"out\.json\.a"):
        _compare(tmp_path, monkeypatch, {"a": golden}, {"a": got})


def test_a_ruled_tolerance_is_wider_and_still_a_bar(tmp_path, monkeypatch):
    """The receiver entry's 1e-9 covers what its fit moves between environments, never another model."""
    _compare(tmp_path, monkeypatch, {"a": 1.0}, {"a": 1.0 + 2e-10}, rtol=1e-9)
    monkeypatch.undo()
    with pytest.raises(AssertionError, match=r"out\.json\.a"):
        _compare(tmp_path / "b", monkeypatch, {"a": 0.9259259259259259}, {"a": 0.9282407407407407}, rtol=1e-9)


def test_two_missing_numbers_are_equal(tmp_path, monkeypatch):
    _compare(tmp_path, monkeypatch, {"a": float("nan")}, {"a": float("nan")})


@pytest.mark.parametrize(("golden", "got"), [(None, 0.5), (0.5, None), (float("nan"), None), ("0.5", 0.5)])
def test_a_number_against_another_kind_of_value_is_a_difference_with_its_place(tmp_path, monkeypatch, golden, got):
    """Before, a missing value against a number raised a TypeError inside the compare (no place, no values)."""
    with pytest.raises(AssertionError, match=r"out\.json\.a"):
        _compare(tmp_path, monkeypatch, {"a": golden}, {"a": got})


def test_a_missing_key_is_named(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match="keys"):
        _compare(tmp_path, monkeypatch, {"a": 1, "b": 2}, {"a": 1})


# ---- tables ----------------------------------------------------------------------------------------------------------


def _table(x=A, n=3, s="a") -> pd.DataFrame:
    return pd.DataFrame({"x": [x, 2.5, float("nan")], "n": [n, 4, 5], "s": [s, "b", "c"]})


def test_a_table_passes_with_a_last_bit_difference_in_a_float_column(tmp_path, monkeypatch):
    _compare_frames(tmp_path, monkeypatch, _table(), _table(x=A_NEXT))


@pytest.mark.parametrize("other", [{"x": A + 1e-9}, {"n": 4}, {"s": "z"}])
def test_a_table_fails_on_a_larger_float_difference_or_any_other_difference(tmp_path, monkeypatch, other):
    with pytest.raises(AssertionError):
        _compare_frames(tmp_path, monkeypatch, _table(), _table(**other))


def test_a_small_float_is_not_passed_by_an_absolute_tolerance(tmp_path, monkeypatch):
    """The tolerance is RELATIVE: 1e-10 against 2e-10 is a factor of two, not a last bit."""
    golden, got = _table(), _table()
    golden["x"], got["x"] = [1e-10, 2.5, 3.5], [2e-10, 2.5, 3.5]
    with pytest.raises(AssertionError):
        _compare_frames(tmp_path, monkeypatch, golden, got)


def test_a_table_with_other_columns_or_rows_fails(tmp_path, monkeypatch):
    with pytest.raises(AssertionError):
        _compare_frames(tmp_path, monkeypatch, _table(), _table().rename(columns={"n": "m"}))
    monkeypatch.undo()
    with pytest.raises(AssertionError):
        _compare_frames(tmp_path / "b", monkeypatch, _table(), _table().iloc[:2])


# ---- printed text ----------------------------------------------------------------------------------------------------


def test_a_printed_float_may_differ_in_its_last_bit(tmp_path, monkeypatch):
    _compare_text(tmp_path, monkeypatch, f"slope: {A}\nn = 3\n", f"slope: {A_NEXT}\nn = 3\n")


@pytest.mark.parametrize(
    ("golden", "got"),
    [
        ("slope: 1.5\n", "slope: 1.5000001\n"),  # a float above the bar
        ("n = 3\n", "n = 4\n"),  # an integer
        ("slope: 1.5\n", "slant: 1.5\n"),  # the words
        ("v 1.2.3\n", "v 1.2.4\n"),  # a version is text, not a float
        ("a 1.5\n", "a 1.5\nb 2.5\n"),  # the lines
    ],
)
def test_printed_text_differs_on_everything_else(tmp_path, monkeypatch, golden, got):
    with pytest.raises(AssertionError, match=r"run\.out"):
        _compare_text(tmp_path, monkeypatch, golden, got)
