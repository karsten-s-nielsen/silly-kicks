"""`n_flipped` must be ATTRIBUTABLE, not merely reported.

Spec 1.1: the migration has exactly two contributors -- the 1 cm band (20.15 -> 20.16) and the depth
boundary (`<` -> `<=`). A flip count that cannot be decomposed is a number that cannot be reasoned
about next cycle.

A consistency assertion (`n_flipped == sum of parts`) is NOT enough on its own: any partition of
`flipped` satisfies it, including one that labels every flip "boundary". Demonstrated. So the real
guard is PER-CASE attribution with hand-derived answers, plus the negative case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.measure_box_constant_delta import classify_flips

_ZERO = {
    "n_flipped": 0,
    "n_flipped_band_only": 0,
    "n_flipped_boundary_only": 0,
    "n_flipped_both": 0,
}


def test_band_only():
    """y inside the 1 cm strip, x comfortably inside: in under 20.16, out under 20.15."""
    out = classify_flips(np.array([5.0]), np.array([34.0 + 20.155]))
    assert out == {**_ZERO, "n_flipped": 1, "n_flipped_band_only": 1}


def test_boundary_only():
    """Exactly on the depth line: `<` excludes, `<=` includes."""
    out = classify_flips(np.array([16.5]), np.array([34.0]))
    assert out == {**_ZERO, "n_flipped": 1, "n_flipped_boundary_only": 1}


def test_both_causes_is_its_own_bucket():
    """Both changes individually NECESSARY -- neither pure bucket may claim it, or the other
    becomes a systematic undercount."""
    out = classify_flips(np.array([16.5]), np.array([34.0 + 20.155]))
    assert out == {**_ZERO, "n_flipped": 1, "n_flipped_both": 1}


def test_unaffected_point_flips_nothing():
    assert classify_flips(np.array([5.0]), np.array([34.0])) == _ZERO


def test_y_in_strip_but_x_outside_does_not_flip():
    """Negative case: the band change is irrelevant when depth already excludes the point."""
    assert classify_flips(np.array([40.0]), np.array([34.0 + 20.155])) == _ZERO


def test_the_shipped_legacy_BAND_form_is_modelled_not_the_abs_form():
    """THE regression that matters.

    `y = 13.85` is the ONLY value separating the two legacy forms (spec 1.1 item 3): the shipped
    min/max band says OUTSIDE (13.85 sits fractionally below `(68-40.3)/2`), the abs form says
    INSIDE (`|13.85-34.0|` is exactly 20.15), and canonical says inside. So it IS a flip -- and a
    driver modelling legacy with the abs form reports 0, an UNDERCOUNT at the exact boundary this
    driver exists to measure.
    """
    out = classify_flips(np.array([5.0]), np.array([13.85]))
    assert out["n_flipped"] == 1, "the shipped band form was replaced by the abs form"
    assert out["n_flipped_band_only"] == 1


def test_the_buckets_partition_flipped_over_a_large_random_sample():
    """Consistency is necessary but NOT sufficient -- see the module docstring. Kept as a companion
    to the per-case tests above, never as a substitute."""
    rng = np.random.default_rng(0)
    gr_x = rng.uniform(-5.0, 25.0, 200_000)
    y = rng.uniform(0.0, 68.0, 200_000)
    out = classify_flips(gr_x, y)
    parts = out["n_flipped_band_only"] + out["n_flipped_boundary_only"] + out["n_flipped_both"]
    assert out["n_flipped"] == parts
    assert out["n_flipped"] > 0, "sample produced no flips; the attribution is untested here"


# ---- the ADR-128 pipeline (refit 4.144.0: the HF move) -------------------------------------------------
#
# The folder-layout tests of `frame_parquets` left with it: the pipeline reads the staged corpus through
# `_driver_sources.staged_source`, whose refs name each unit's frames, actions and home-team files.

MODULE = "scripts.measure_box_constant_delta"


def _run_toy(tmp_path):
    from scripts import measure_box_constant_delta as M
    from scripts._toy_corpora import TOY_PARAMS, build_toy_for
    from tests.scripts._stage_harness import export, run_in_process

    data = build_toy_for(MODULE, tmp_path / "data")
    ctx = run_in_process(M.PIPELINE, list(TOY_PARAMS[MODULE]), store=tmp_path / "store", data_root=data)
    return export(ctx, tmp_path / "out")


def test_the_pipeline_emits_the_training_flip_decision_inputs(tmp_path):
    """End to end over the staged toy: the Phase-B fields land in metrics.json, and the per-match table beside it
    holds one row per match."""
    import json

    out = _run_toy(tmp_path)
    assert sorted(f.name for f in out.iterdir()) == ["box_constant_delta.parquet", "metrics.json"]
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    ghost = metrics["training_flip"]["ghost"]
    assert ghost["n_matches"] == 3 and ghost["n_examples"] > 0
    assert ghost["n_behind_line"] > 0 and ghost["changed_fraction"] > 0.0  # the toy's behind-line attacker
    xcross = metrics["training_flip"]["xcross"]
    assert xcross["n_matches"] == 3 and xcross["n_examples"] > 0  # the cross scenes of the third match
    assert xcross["n_behind_line"] > 0  # its attacker behind the goal line
    assert metrics["n_behind_line"] > 0 and metrics["n_rows"] > 0  # the geometry counts
    assert metrics["off_pitch_margin_m"] == 2.0
    assert (metrics["n_attempted"], metrics["n_failed"], metrics["n_excluded"]) == (3, 0, 0)
    assert isinstance(metrics["run_tree_dirty"], bool) and metrics["run_commit"]

    table = pd.read_parquet(out / "box_constant_delta.parquet")
    assert table["match_key"].tolist() == [f"gradientsports__{g}" for g in (201, 202, 203)]  # the unit stems
    assert int(table["ghost__n_behind_line"].sum()) == ghost["n_behind_line"]


def test_only_the_match_with_a_behind_line_attacker_changes(tmp_path):
    """Non-vacuity both ways: the second toy match has no point behind the line and changes nothing."""
    table = pd.read_parquet(_run_toy(tmp_path) / "box_constant_delta.parquet").set_index("match_key")
    changed = table["ghost__n_changed"].to_dict()
    assert changed["gradientsports__201"] > 0
    assert changed["gradientsports__202"] == 0
    assert table.loc["gradientsports__202", "geom_n_behind_line"] == 0


def test_a_failed_match_is_counted_and_the_rest_are_measured(tmp_path, monkeypatch):
    """As the legacy `for_each` pass did: a match that fails is recorded (``n_failed``), the others still measure."""
    import json

    from scripts import measure_box_constant_delta as M

    real = M.measure_match

    def flaky(match_key, *args, **kwargs):
        if match_key == "gradientsports__202":
            raise ValueError("planted failure")
        return real(match_key, *args, **kwargs)

    monkeypatch.setattr(M, "measure_match", flaky)
    out = _run_toy(tmp_path)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["n_attempted"], metrics["n_failed"]) == (3, 1)
    table = pd.read_parquet(out / "box_constant_delta.parquet")
    assert table["match_key"].tolist() == ["gradientsports__201", "gradientsports__203"]


def test_measure_match_needs_no_actions_for_the_ghost_leg():
    """A unit without actions still measures the ghost leg; the cross leg records that it was absent."""
    from scripts._toy_corpora import ghost_gk_frames
    from scripts.measure_box_constant_delta import measure_match

    frames = pd.concat([ghost_gk_frames(frame_id=k, timestamp=float(k)) for k in (1, 2)], ignore_index=True)
    row = measure_match("m", frames, None, 1).iloc[0]
    assert row["match_key"] == "m" and row["ghost__present"] == 1 and row["xcross__present"] == 0
    assert row["xcross__n_examples"] == 0
