"""The ONE frame float storage dtype (owner ruling 17, refit 4.144.0; ADR-106).

Frame coordinates and kinematics are float32 STORAGE and float64 COMPUTE (ADR-106). The storage dtype is declared once,
``schema.FRAME_FLOAT_STORAGE_DTYPE``, and every storage cast reads it at call time: the five adapter casts, the snapshot
port's cast, and the preprocess casts (``smooth_frames``, ``derive_velocities``). So a measurement-only patch of that
one value in its own process (``scripts/measure_f1b_feature_delta``) builds true float64 frames, and nothing else can
diverge from the declaration. No public parameter and no global switch: the library stays pure.

The byte-identity proof is environment-independent: for every cast site, the default output equals the output built
with the value patched to float64 and then stored as float32, bit for bit and dtype for dtype. So the default path is
exactly "compute in float64, store as float32", the path of the hard-coded casts it replaces.
"""

from __future__ import annotations

import ast
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import schema
from tests.tracking import test_detection_confidence as _adapters

_PACKAGE = pathlib.Path(__file__).resolve().parents[2] / "silly_kicks"


def _snapshot() -> pd.DataFrame:
    from silly_kicks.tracking import snapshot_to_tracking_frames

    actions = pd.DataFrame(
        {"game_id": [1, 1], "action_id": [10, 11], "period_id": [1, 1], "time_seconds": [5.0, 10.0],
         "team_id": [100, 200], "player_id": [1, 4], "start_x": [50.0, 60.0], "start_y": [34.0, 20.0],
         "end_x": [55.0, 65.0], "end_y": [30.0, 25.0], "type_id": [0, 0], "result_id": [1, 1], "bodypart_id": [0, 0]}
    )  # fmt: skip
    snapshots = pd.DataFrame(
        {"action_id": [10] * 6 + [11] * 2, "team_id": [100, 100, 100, 200, 200, 200, 100, 200],
         "player_id": [1, 2, 3, 4, 5, 6, 1, 4], "is_goalkeeper": [True, False, False, True, False, False, False, False],
         "x": [5.0, 40.1, 50.3, 100.7, 60.2, 55.9, 61.3, 70.1], "y": [34.0, 20.2, 40.4, 34.1, 50.6, 15.3, 22.2, 21.1]}
    )  # fmt: skip
    return snapshot_to_tracking_frames(snapshots, actions)[0]


_ADAPTERS = {
    "skillcorner": _adapters._skillcorner,
    "metrica": _adapters._metrica,
    "sportec": _adapters._sportec,
    "kloppy": _adapters._kloppy,
    "gradientsports": _adapters._gradientsports,
}
BUILDERS = {**_ADAPTERS, "snapshot": _snapshot}

#: The columns each preprocess step writes.
_SMOOTH_WRITES = {"x_smoothed", "y_smoothed"}
_VELOCITY_WRITES = {"vx", "vy", "speed", "accel_x", "accel_y", "accel", "pos_var", "vel_var", "accel_var"}


def _quiet(build, *args) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build(*args)


def _smooth(frames: pd.DataFrame) -> pd.DataFrame:
    from silly_kicks.tracking.preprocess import smooth_frames

    return smooth_frames(frames.copy())


def _derive(frames: pd.DataFrame) -> pd.DataFrame:
    from silly_kicks.tracking.preprocess import derive_velocities

    return derive_velocities(frames.copy())


def test_the_declared_float_columns_take_the_one_storage_dtype():
    assert schema.FRAME_FLOAT_STORAGE_DTYPE == "float32"  # ADR-106
    assert {"x", "y", "z", "speed"} <= schema.FRAME_FLOAT_STORAGE_COLUMNS
    for declared in (schema.TRACKING_FRAMES_COLUMNS, schema.KLOPPY_TRACKING_FRAMES_COLUMNS):
        stored = schema.FRAME_FLOAT_STORAGE_COLUMNS & set(declared)
        assert stored == {"x", "y", "z", "speed"}
        assert {declared[c] for c in stored} == {schema.FRAME_FLOAT_STORAGE_DTYPE}


def _assert_reads_the_one_value(build, written: set[str], monkeypatch) -> None:
    """``build`` stores exactly ``written`` at the one value: float32 by default, float64 with the value patched; and
    the default output is the patched output stored as float32, bit for bit (the byte identity)."""
    default = build()
    stored = {c for c in default.columns if c in schema.FRAME_FLOAT_STORAGE_COLUMNS}
    assert written <= stored  # non-vacuous: the site writes every column it must store
    assert {str(default[c].dtype) for c in stored} == {"float32"}
    with monkeypatch.context() as patch:
        patch.setattr(schema, "FRAME_FLOAT_STORAGE_DTYPE", "float64")
        wide = build()
    assert {c for c in stored if str(wide[c].dtype) == "float64"} == written
    pd.testing.assert_frame_equal(default, wide.astype(dict.fromkeys(written, np.float32)), check_exact=True)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_every_storage_cast_reads_the_one_value(name, monkeypatch):
    _assert_reads_the_one_value(lambda: _quiet(BUILDERS[name]), {"x", "y", "z", "speed"}, monkeypatch)


@pytest.mark.parametrize("name", sorted(_ADAPTERS))
def test_every_preprocess_cast_reads_the_one_value(name, monkeypatch):
    """Each step reads the SAME stored frames in both arms (the previous step's default output), so only its own casts
    move: ``smooth_frames`` on the adapter's frames, ``derive_velocities`` on the smoothed frames."""
    frames = _quiet(_ADAPTERS[name])
    _assert_reads_the_one_value(lambda: _quiet(_smooth, frames), _SMOOTH_WRITES, monkeypatch)
    smoothed = _quiet(_smooth, frames)
    _assert_reads_the_one_value(lambda: _quiet(_derive, smoothed), _VELOCITY_WRITES, monkeypatch)


def _hard_coded_float32(tree: ast.AST) -> list[int]:
    """Lines that name ``float32`` in code: a ``np.float32`` attribute, or ANY ``"float32"`` literal (a dtype argument,
    a value of an ``astype`` mapping, ``np.dtype("float32")``, an assignment). Two places are no cast: a docstring, and
    an element of a dtype-dispatch collection tested with ``in`` (``dtype_str in {"int64", "float64", "float32"}``)."""
    dispatch: set[int] = set()
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            for comparator in node.comparators:
                if isinstance(comparator, (ast.Set, ast.Tuple, ast.List)):
                    dispatch.update(id(e) for e in comparator.elts)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "float32":
            lines.append(node.lineno)
        if isinstance(node, ast.Constant) and node.value == "float32" and id(node) not in dispatch | docstrings:
            lines.append(node.lineno)
    return sorted(set(lines))


def test_no_storage_cast_hard_codes_float32():
    offenders = {}
    for path in sorted(_PACKAGE.rglob("*.py")):
        if path.name == "schema.py" and path.parent.name == "tracking":
            continue  # the one declaration
        lines = _hard_coded_float32(ast.parse(path.read_text(encoding="utf-8")))
        if lines:
            offenders[path.relative_to(_PACKAGE).as_posix()] = lines
    assert not offenders, f"read schema.FRAME_FLOAT_STORAGE_DTYPE instead of a hard-coded float32: {offenders}"


def test_the_scan_sees_a_hard_coded_cast():
    """The scan's own precondition: each cast form it must catch is caught."""
    for src in (
        'x.astype("float32")',
        "np.asarray(v, dtype=np.float32)",
        'pd.Series([], dtype="float32")',
        'f.astype({"x": "float32"})',
        'np.dtype("float32")',
        'STORAGE = "float32"',
    ):
        assert _hard_coded_float32(ast.parse(src)), src
    assert not _hard_coded_float32(ast.parse('ok = dtype_str in {"int64", "float64", "float32"}'))
    assert not _hard_coded_float32(ast.parse('def f():\n    """float32"""'))


def test_the_empty_snapshot_frame_reads_the_one_value(monkeypatch):
    """`_snapshot._empty_frames` (the snapshot port's empty result) stores the float columns at the one value too."""
    from silly_kicks.tracking import _snapshot

    stored = sorted(schema.FRAME_FLOAT_STORAGE_COLUMNS & set(schema.TRACKING_FRAMES_COLUMNS))
    assert stored == ["speed", "x", "y", "z"]
    assert {str(_snapshot._empty_frames()[c].dtype) for c in stored} == {"float32"}
    monkeypatch.setattr(schema, "FRAME_FLOAT_STORAGE_DTYPE", "float64")
    assert {str(_snapshot._empty_frames()[c].dtype) for c in stored} == {"float64"}
