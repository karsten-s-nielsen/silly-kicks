"""Unit tests for ``scripts/merge_test_durations.py``: the leg-aware blend of the CI duration slices.

The blend is ADR-074's rule: a matrix test takes the maximum over the legs, a slow test takes the slow
job's value. Each refusal is tested with the input that triggers it and with the input that does not.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from scripts.merge_test_durations import MergeError, load_slices, main, merge

#: The committed file of the tests below: a superset of every slice, as in CI.
_COMMITTED = {"tests/a.py::t": 9.0, "tests/b.py::t": 9.0, "tests/s.py::t": 9.0, "tests/w.py::t": 9.0}


def _write(root: pathlib.Path, artifact: str, data: dict[str, float]) -> None:
    folder = root / artifact
    folder.mkdir(parents=True)
    (folder / ".test_durations").write_text(json.dumps(data), encoding="utf-8")


def _argv(tmp_path: pathlib.Path, out: pathlib.Path) -> list[str]:
    (tmp_path / "committed.json").write_text(json.dumps(_COMMITTED), encoding="utf-8")
    return [
        *("--matrix-dir", str(tmp_path / "m"), "--slow-dir", str(tmp_path / "s")),
        *("--expect-matrix", "1", "--expect-slow", "1"),
        *("--committed", str(tmp_path / "committed.json"), "--out", str(out)),
    ]


def test_matrix_takes_the_maximum_over_legs_and_slow_keeps_its_value() -> None:
    ubuntu = {"tests/a.py::t": 1.0, "tests/b.py::t": 4.0}
    windows = {"tests/a.py::t": 2.5, "tests/b.py::t": 3.0}
    slow = {"tests/s.py::t": 7.0}
    out = merge([ubuntu, windows], [slow], expect_matrix=2, expect_slow=1, committed=_COMMITTED)
    assert out == {"tests/a.py::t": 2.5, "tests/b.py::t": 4.0, "tests/s.py::t": 7.0}


def test_a_test_that_one_leg_did_not_run_keeps_the_other_legs_value() -> None:
    matrix = [{"tests/a.py::t": 1.0}, {"tests/w.py::t": 2.0}]
    out = merge(matrix, [{"tests/s.py::t": 3.0}], expect_matrix=2, expect_slow=1, committed=_COMMITTED)
    assert out == {"tests/a.py::t": 1.0, "tests/w.py::t": 2.0, "tests/s.py::t": 3.0}


@pytest.mark.parametrize(("n_matrix", "n_slow"), [(1, 1), (2, 0)])
def test_a_missing_slice_is_refused(n_matrix: int, n_slow: int) -> None:
    matrix = [{f"tests/m{i}.py::t": 1.0} for i in range(n_matrix)]
    slow = [{f"tests/s{i}.py::t": 1.0} for i in range(n_slow)]
    with pytest.raises(MergeError, match="expected"):
        merge(matrix, slow, expect_matrix=2, expect_slow=1, committed=_COMMITTED)


def test_a_slice_that_equals_the_committed_file_is_refused() -> None:
    # A shard killed before pytest's session end writes nothing; its upload carries the committed file.
    with pytest.raises(MergeError, match="equal the committed file"):
        merge([dict(_COMMITTED)], [{"tests/s.py::t": 3.0}], expect_matrix=1, expect_slow=1, committed=_COMMITTED)


def test_a_node_in_both_selections_is_refused() -> None:
    with pytest.raises(MergeError, match="both a matrix and a slow slice"):
        merge([{"tests/x.py::t": 1.0}], [{"tests/x.py::t": 2.0}], expect_matrix=1, expect_slow=1, committed=_COMMITTED)


def test_load_slices_reads_one_slice_per_artifact_folder(tmp_path: pathlib.Path) -> None:
    _write(tmp_path, "durations-ubuntu-latest-3.12-1", {"tests/a.py::t": 1.0})
    _write(tmp_path, "durations-windows-latest-3.12-1", {"tests/a.py::t": 2.0})
    assert load_slices(tmp_path) == [{"tests/a.py::t": 1.0}, {"tests/a.py::t": 2.0}]


def test_load_slices_refuses_an_empty_slice(tmp_path: pathlib.Path) -> None:
    _write(tmp_path, "durations-ubuntu-latest-3.12-1", {})
    with pytest.raises(MergeError, match="empty"):
        load_slices(tmp_path)


def test_main_writes_the_blend_in_the_committed_layout(tmp_path: pathlib.Path) -> None:
    _write(tmp_path / "m", "durations-ubuntu-latest-3.12-1", {"tests/b.py::t": 1.0, "tests/a.py::t": 2.0})
    _write(tmp_path / "s", "slow-durations-1", {"tests/s.py::t": 3.0})
    out = tmp_path / ".test_durations"
    assert main(_argv(tmp_path, out)) == 0
    text = out.read_text(encoding="utf-8")
    assert text == '{"tests/a.py::t":2.0,"tests/b.py::t":1.0,"tests/s.py::t":3.0}'
    assert json.loads(text) == {"tests/a.py::t": 2.0, "tests/b.py::t": 1.0, "tests/s.py::t": 3.0}


def test_main_may_overwrite_the_committed_file_it_compares_with(tmp_path: pathlib.Path) -> None:
    _write(tmp_path / "m", "durations-ubuntu-latest-3.12-1", {"tests/a.py::t": 2.0})
    _write(tmp_path / "s", "slow-durations-1", {"tests/s.py::t": 3.0})
    same = tmp_path / "committed.json"
    argv = _argv(tmp_path, same)
    assert main(argv) == 0
    assert json.loads(same.read_text(encoding="utf-8")) == {"tests/a.py::t": 2.0, "tests/s.py::t": 3.0}


def test_main_fails_and_writes_nothing_when_a_slice_is_missing(tmp_path: pathlib.Path) -> None:
    _write(tmp_path / "m", "durations-ubuntu-latest-3.12-1", {"tests/a.py::t": 1.0})
    (tmp_path / "s").mkdir()
    out = tmp_path / ".test_durations"
    assert main(_argv(tmp_path, out)) == 1
    assert not out.exists()
