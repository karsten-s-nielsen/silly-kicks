"""Unit tests for scripts/measure_f1b_feature_delta.py (ADR-106 T10; an ADR-128 pipeline since refit 4.144.0, owner
ruling 17).

The driver's SCIENCE (real per-feature float32 deltas) is validated on the corpus; here we pin the pure plumbing --
the two-arm cast, the type_name restore, the KEY-ALIGNED per-feature delta math + the selection-instability count, the
status paths, the corpus rollup, the float64 storage patch, and that the report refuses a model that was never
measured. The key-alignment (vs the old positional row-for-row) is the fix for the coord-selection-sensitive models;
`test_delta_rows_key_alignment_not_positional` pins it. The pipeline's output against its current main's is
`test_measure_f1b_feature_delta_pipeline.py` (the golden); its W1N1-vs-W2N2 parity is
`test_parity_measure_f1b_feature_delta.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.measure_f1b_feature_delta import (
    _aggregate,
    _arm,
    _delta_rows,
    _with_type_name,
)


def test_arm_casts_coords_and_preserves_nan():
    df = pd.DataFrame({"x": [1.0, np.nan], "y": [2.0, 3.0], "other": [9.0, 9.0]})
    f32 = _arm(df, "float32")
    assert f32["x"].dtype == np.float32 and f32["y"].dtype == np.float32
    assert f32["other"].dtype == np.float64  # non-coord column untouched
    assert bool(np.isnan(f32["x"].to_numpy()[1]))  # NaN preserved through the cast
    assert _arm(df, "float64")["x"].dtype == np.float64


def test_with_type_name_maps_type_id():
    import silly_kicks.spadl.config as spadlconfig

    pass_id = spadlconfig.actiontype_id["pass"]
    out = _with_type_name(pd.DataFrame({"type_id": [pass_id]}))
    assert out is not None
    assert out["type_name"].iloc[0] == "pass"


def test_with_type_name_noop_when_present_or_absent():
    have = pd.DataFrame({"type_id": [0], "type_name": ["keep"]})
    kept = _with_type_name(have)
    assert kept is not None and kept["type_name"].iloc[0] == "keep"  # not overwritten
    absent = _with_type_name(pd.DataFrame({"foo": [1]}))
    assert absent is not None and "type_name" not in absent.columns  # no type_id -> no col
    assert _with_type_name(None) is None


def _stub_adapter(seq):
    """An adapter returning `seq[i]` on its i-th call (arm f64 then f32); each item is (feats, keys)|None."""
    calls = {"n": 0}

    def adapter(_frames, _actions, _home):
        i = calls["n"]
        calls["n"] += 1
        return seq[i]

    return adapter


def _ok_rows(rows):
    return {r["feature"]: r for r in rows if r["status"] == "ok"}


def _selection_row(rows):
    sel = [r for r in rows if r["status"] == "selection"]
    assert len(sel) == 1
    return sel[0]


def test_delta_rows_computes_per_feature_delta():
    k = pd.DataFrame({"k": [1, 2, 3]})
    f64 = pd.DataFrame({"f": [1.0, 2.0, 3.0], "g": [0.0, 0.0, 0.0]})
    f32 = pd.DataFrame({"f": [1.0, 2.0 + 1e-3, 3.0], "g": [0.0, 0.0, 0.0]})
    rows = _delta_rows("m", "mdl", _stub_adapter([(f64, k), (f32, k)]), None, None, None, None)
    by = _ok_rows(rows)
    assert by["f"]["n_rows"] == 3
    assert by["f"]["max_abs"] == pytest.approx(1e-3)
    assert by["f"]["n_gt_atol"] == 1  # only row 1 exceeds atol
    assert by["g"]["max_abs"] == 0.0 and by["g"]["n_gt_atol"] == 0
    sel = _selection_row(rows)
    assert sel["n_rows"] == 3 and sel["n_only_f64"] == 0 and sel["n_only_f32"] == 0  # identical key sets


def test_delta_rows_key_alignment_not_positional():
    """The two arms select overlapping-but-different key SETS; the SAME key carries the SAME value.

    Key-aligned: the common keys {2,3} have delta 0, and one row is unique to each arm. A POSITIONAL
    row-for-row comparison (the pre-fix behaviour) would subtract different frames and report max_abs=10
    -- so this assertion fails on the old code and passes on the key-aligned code.
    """
    f64 = pd.DataFrame({"f": [10.0, 20.0, 30.0]})
    k64 = pd.DataFrame({"k": [1, 2, 3]})
    f32 = pd.DataFrame({"f": [20.0, 30.0, 40.0]})
    k32 = pd.DataFrame({"k": [2, 3, 4]})
    rows = _delta_rows("m", "mdl", _stub_adapter([(f64, k64), (f32, k32)]), None, None, None, None)
    by = _ok_rows(rows)
    assert by["f"]["max_abs"] == 0.0  # key-aligned: 2->20==20, 3->30==30 (positional would be 10.0)
    assert by["f"]["n_rows"] == 2  # only the 2 common keys are compared
    sel = _selection_row(rows)
    assert sel["n_only_f64"] == 1 and sel["n_only_f32"] == 1  # key 1 only in f64, key 4 only in f32
    assert sel["n_rows"] == 2


def test_delta_rows_status_paths():
    empty = _delta_rows("m", "mdl", _stub_adapter([None, None]), None, None, None, None)
    assert len(empty) == 1 and empty[0]["status"] == "empty"

    # A non-unique key makes the inner join ambiguous -> fail honestly (never a silent wrong match).
    kdup = pd.DataFrame({"k": [1, 1]})
    fdup = pd.DataFrame({"f": [1.0, 2.0]})
    dup = _delta_rows("m", "mdl", _stub_adapter([(fdup, kdup), (fdup, kdup)]), None, None, None, None)
    assert dup[0]["status"] == "dup_keys"

    # Disjoint key sets -> no common keys.
    none_common = _delta_rows(
        "m",
        "mdl",
        _stub_adapter(
            [
                (pd.DataFrame({"f": [1.0]}), pd.DataFrame({"k": [1]})),
                (pd.DataFrame({"f": [1.0]}), pd.DataFrame({"k": [2]})),
            ]
        ),
        None,
        None,
        None,
        None,
    )
    assert none_common[0]["status"] == "no_common_keys"

    def boom(_f, _a, _h):
        raise ValueError("nope")

    err = _delta_rows("m", "mdl", boom, None, None, None, None)
    assert err[0]["status"].startswith("error:ValueError")


def test_delta_rows_ignores_nonfinite_pairs():
    k = pd.DataFrame({"k": [1, 2, 3]})
    f64 = pd.DataFrame({"f": [1.0, np.nan, 3.0]})
    f32 = pd.DataFrame({"f": [1.0 + 2e-3, np.nan, 3.0]})
    rows = _delta_rows("m", "mdl", _stub_adapter([(f64, k), (f32, k)]), None, None, None, None)
    row = _ok_rows(rows)["f"]
    assert row["n_rows"] == 2  # the NaN pair is dropped
    assert row["max_abs"] == pytest.approx(2e-3)


def test_aggregate_rolls_up_counts_and_classifies():
    combined = pd.DataFrame(
        [
            dict(
                match_key="a",
                model="mdl",
                feature="moved",
                status="ok",
                n_rows=10,
                sum_abs=1.0,
                max_abs=5e-3,
                n_gt_atol=4,
                n_only_f64=0,
                n_only_f32=0,
            ),
            dict(
                match_key="b",
                model="mdl",
                feature="moved",
                status="ok",
                n_rows=10,
                sum_abs=1.0,
                max_abs=9e-3,
                n_gt_atol=6,
                n_only_f64=0,
                n_only_f32=0,
            ),
            dict(
                match_key="a",
                model="mdl",
                feature="flat",
                status="ok",
                n_rows=10,
                sum_abs=0.0,
                max_abs=0.0,
                n_gt_atol=0,
                n_only_f64=0,
                n_only_f32=0,
            ),
            dict(
                match_key="a",
                model="mdl",
                feature="",
                status="selection",
                n_rows=10,
                sum_abs=0.0,
                max_abs=0.0,
                n_gt_atol=0,
                n_only_f64=1,
                n_only_f32=2,
            ),
            dict(
                match_key="b",
                model="mdl",
                feature="",
                status="selection",
                n_rows=10,
                sum_abs=0.0,
                max_abs=0.0,
                n_gt_atol=0,
                n_only_f64=0,
                n_only_f32=1,
            ),
            dict(
                match_key="c",
                model="mdl",
                feature="",
                status="empty",
                n_rows=0,
                sum_abs=0.0,
                max_abs=0.0,
                n_gt_atol=0,
                n_only_f64=0,
                n_only_f32=0,
            ),
        ]
    )
    agg = _aggregate(combined)["mdl"]
    moved = agg["features"]["moved"]
    assert moved["n_rows"] == 20
    assert moved["mean_abs_delta"] == pytest.approx(2.0 / 20)
    assert moved["max_abs_delta"] == pytest.approx(9e-3)
    assert moved["frac_gt_atol"] == pytest.approx(10 / 20)
    assert "moved" in agg["moved_features"] and "flat" in agg["unmoved_features"]
    assert agg["max_abs_delta_over_features"] == pytest.approx(9e-3)
    assert agg["match_status_counts"]["empty"] == 1
    si = agg["selection_instability"]
    assert si["n_only_f64"] == 1 and si["n_only_f32"] == 3 and si["n_common"] == 20
    assert si["frac"] == pytest.approx(4 / 24)  # (1 + 3) / (1 + 3 + 20)


def test_prepare_xshot_return_keys_is_strictly_additive():
    """PROVENANCE GUARD (coordinator constraint): return_keys must not touch the training path.

    The default call returns the EXACT 3-tuple it always has (same feats/labels/groups); return_keys=True
    appends a 4th (game_id, period_id, frame_id) frame row-aligned to feats. The retrain anchors commit-1
    on the strength of this: weights are byte-identical whether trained before or after this change.
    """
    from silly_kicks.tracking._xshot_occurrence import prepare_xshot_training_data
    from tests.tracking.test_ghost_gk import _make_ghost_gk_frames

    frames = pd.concat(
        [_make_ghost_gk_frames(frame_id=1, timestamp=1.0), _make_ghost_gk_frames(frame_id=2, timestamp=2.0)],
        ignore_index=True,
    )
    if "ball_state" not in frames.columns:
        frames["ball_state"] = "alive"
    shots = pd.DataFrame(columns=["game_id", "period_id", "team_id", "time_seconds", "type_name"])

    default = prepare_xshot_training_data(frames, shots, home_team_id=1, feature_set="faithful")
    assert len(default) == 3  # unchanged 3-tuple

    keyed = prepare_xshot_training_data(frames, shots, home_team_id=1, feature_set="faithful", return_keys=True)
    assert len(keyed) == 4
    # The 3-tuple is byte-identical to the default call (the additive param cannot perturb it).
    assert keyed[0].equals(default[0])
    assert np.array_equal(keyed[1], default[1])
    assert np.array_equal(np.asarray(keyed[2], dtype=object), np.asarray(default[2], dtype=object))
    # The keys frame is row-aligned to features and carries the selected-frame identity.
    keys = keyed[3]
    assert list(keys.columns) == ["game_id", "period_id", "frame_id"]
    assert len(keys) == len(keyed[0])


def test_prepare_xcross_default_return_is_three_tuple():
    """xcross exposes keys via its existing return_meta=True; the driver uses that, so the DEFAULT
    (return_meta=False) training path stays the exact 3-tuple. Cheap provenance guard."""
    from silly_kicks.tracking._xcross_attempt import prepare_xcross_training_data
    from tests.tracking.test_ghost_gk import _make_ghost_gk_frames

    frames = _make_ghost_gk_frames(frame_id=1, timestamp=1.0)
    if "ball_state" not in frames.columns:
        frames["ball_state"] = "alive"
    actions = pd.DataFrame(columns=["game_id", "period_id", "team_id", "time_seconds", "type_id"])
    out = prepare_xcross_training_data(frames, actions, home_team_id=1, feature_set="faithful")
    assert len(out) == 3


def test_ghost_gk_adapter_returns_row_aligned_identity_keys():
    """The ghost_gk adapter must hand back ``(features, keys)`` with the identity columns the key-aligned
    delta joins on. MEASURED (combined-cycle Phase B): unpacking the DEFAULT 2-tuple as ``(feats, meta)``
    made ``meta`` the LABELS frame, so every corpus match raised KeyError and the per-model status row
    silently read ``error:KeyError`` x 179 -- ghost_gk was never measured. Real extractor, no stub.
    """
    from scripts.measure_f1b_feature_delta import _feat_ghost_gk
    from silly_kicks.tracking._ghost_gk import GHOST_GK_FEATURE_NAMES
    from tests.tracking.test_ghost_gk import _make_ghost_gk_frames

    frames = pd.concat(
        [_make_ghost_gk_frames(frame_id=1, timestamp=1.0), _make_ghost_gk_frames(frame_id=2, timestamp=2.0)],
        ignore_index=True,
    )
    out = _feat_ghost_gk(frames, None, 1)
    assert out is not None
    feats, keys = out
    assert len(feats) > 0  # non-vacuous: the fixture yields ghost-GK rows
    assert list(feats.columns) == list(GHOST_GK_FEATURE_NAMES)
    assert list(keys.columns) == ["game_id", "period_id", "frame_id", "gk_team_id"]
    assert len(keys) == len(feats)


def test_a_model_that_errored_on_EVERY_match_refuses_the_artifact():
    """MEASURED (combined-cycle Phase B, owner-approved guard 2026-10-04): ghost_gk errored on all 179
    matches, the per-model status rows recorded it, and the run still reported n_failed 0 with a
    metrics.json that "covered" six models. A model that was never measured must fail the run."""
    from scripts.measure_f1b_feature_delta import _refuse_unmeasured_models

    with pytest.raises(SystemExit, match=r"ghost_gk.*error:KeyError"):
        _refuse_unmeasured_models(
            {"ghost_gk": {"match_status_counts": {"error:KeyError": 179}}, "xshot": {"match_status_counts": {"ok": 5}}}
        )


def test_a_model_with_SOME_measured_matches_is_kept():
    """The other side: a per-match failure stays a recorded status, never a refusal of the whole run."""
    from scripts.measure_f1b_feature_delta import _refuse_unmeasured_models

    _refuse_unmeasured_models({"xcross": {"match_status_counts": {"ok": 26, "selection": 1, "error:ValueError": 1}}})
    _refuse_unmeasured_models({"receiver": {"match_status_counts": {"empty": 3}}})  # ran, nothing to measure


def test_the_arm_casts_every_float_storage_column_of_the_library():
    """The float32 arm mirrors the library's storage: every column of ``schema.FRAME_FLOAT_STORAGE_COLUMNS``."""
    from silly_kicks.tracking.schema import FRAME_FLOAT_STORAGE_COLUMNS

    df = pd.DataFrame({c: [1.0 / 3.0] for c in sorted(FRAME_FLOAT_STORAGE_COLUMNS)} | {"time_seconds": [0.1]})
    f32 = _arm(df, "float32")
    assert {str(f32[c].dtype) for c in FRAME_FLOAT_STORAGE_COLUMNS} == {"float32"}
    assert f32["time_seconds"].dtype == np.float64


def test_float64_frame_storage_patches_the_one_value_and_restores_it():
    from scripts.measure_f1b_feature_delta import float64_frame_storage
    from silly_kicks.tracking import schema

    assert schema.FRAME_FLOAT_STORAGE_DTYPE == "float32"
    with pytest.raises(RuntimeError, match="planted"), float64_frame_storage():
        assert schema.FRAME_FLOAT_STORAGE_DTYPE == "float64"
        raise RuntimeError("planted")
    assert schema.FRAME_FLOAT_STORAGE_DTYPE == "float32"  # restored on an error too


def test_a_build_that_stored_float32_is_refused():
    """A float32-stored frame cannot expose the rounding: the unit refuses it (the patch did not reach the build)."""
    from scripts.measure_f1b_feature_delta import _assert_float64_coords

    _assert_float64_coords(pd.DataFrame({"x": [1.0], "y": [2.0], "vx": [0.5]}), "ok")
    with pytest.raises(RuntimeError, match="not float64"):
        _assert_float64_coords(pd.DataFrame({"x": np.array([1.0], dtype=np.float32), "y": [2.0]}), "m")
    # every storage column, not the coordinates only: a build that rounded the velocities is refused too
    with pytest.raises(RuntimeError, match="'vx' is float32"):
        _assert_float64_coords(pd.DataFrame({"x": [1.0], "y": [2.0], "vx": np.array([0.5], dtype=np.float32)}), "m")


def test_the_report_refuses_a_model_that_errored_everywhere(tmp_path, monkeypatch):
    """End to end on the pipeline: the guard runs before metrics.json is written."""
    import scripts.measure_f1b_feature_delta as T
    from scripts._toy_corpora import TOY_BUILDERS, TOY_PARAMS
    from tests.scripts._stage_harness import run_in_process

    def boom(*_a, **_k):
        raise KeyError("planted")

    monkeypatch.setitem(T._MODEL_ADAPTERS, "ghost_gk", boom)
    data = TOY_BUILDERS[T.PIPELINE.module](tmp_path / "data")
    with pytest.raises(SystemExit, match="ghost_gk"):
        run_in_process(T.PIPELINE, list(TOY_PARAMS[T.PIPELINE.module]), store=tmp_path / "store", data_root=data)
