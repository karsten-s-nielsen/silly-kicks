"""One extract per job type (refit spec 5.2).

The xShot and xCross instances of a campaign (two tiers x two feature-set variants) read one dataset, so their
extract is the same work. The extract builds the superset feature set once and is SHARED: its output lives under one
campaign-wide store path keyed by its token, and the driver launches it once. ``feature_set`` leaves the extract key
and becomes the prep's column projection; the arm masks stay in the prep, so a shared extract never puts a licensed
row into a public arm. A changed declared input (the superset column set included) changes the token (no stale
reuse, the 4.77.1 fence).
"""

from __future__ import annotations

import importlib
import pathlib

import numpy as np
import pandas as pd
import pytest

from scripts._stages import LocalStore, build_parser, make_context
from scripts.hf_jobs import campaign as C

_TF46 = pathlib.Path("scripts/hf_jobs/campaigns/tf46_refit.toml")
_PROV = {"commit": "c" * 40, "tree_state": "clean", "code_identity": "c" * 40}
_JOBS = {"xshot_occurrence": "scripts.train_xshot_occurrence", "xcross_attempt": "scripts.train_xcross_attempt"}


def _tokens(inst: C.Instance, tmp_path: pathlib.Path) -> dict[str, str]:
    pipeline = importlib.import_module(inst.module).PIPELINE
    ns = build_parser(pipeline).parse_args([*inst.args, "--plan", "--store", str(tmp_path / "s")])
    params = {p.name: getattr(ns, p.name) for p in pipeline.params}
    return dict(make_context(pipeline, params, _PROV, store=LocalStore(tmp_path / "s"), data_root=None).tokens)


@pytest.mark.parametrize("job", sorted(_JOBS))
def test_four_instances_share_one_extract_token(job, tmp_path):
    insts = [i for i in C.instances(C.load_campaign(_TF46), "c" * 40) if i.job == job]
    g_fits = [i for i in insts if not i.detection_off]
    controls = [i for i in insts if i.detection_off]
    assert len(g_fits) == 4 and len(controls) == 4  # two tiers x two feature-set variants, and one control each
    assert len({_tokens(i, tmp_path)["extract"] for i in g_fits}) == 1
    assert len({_tokens(i, tmp_path)["extract"] for i in controls}) == 1
    assert {_tokens(i, tmp_path)["extract"] for i in g_fits} != {_tokens(i, tmp_path)["extract"] for i in controls}
    pipeline = importlib.import_module(_JOBS[job]).PIPELINE
    assert pipeline.stage("extract").shared  # its output is campaign-wide, launched once


@pytest.mark.parametrize("job", sorted(_JOBS))
def test_extract_token_changes_when_a_declared_input_changes(job, tmp_path, monkeypatch):
    inst = next(i for i in C.instances(C.load_campaign(_TF46), "c" * 40) if i.job == job)
    base = _tokens(inst, tmp_path)["extract"]
    mod = importlib.import_module(_JOBS[job])
    import silly_kicks.tracking as tracking

    # the superset column set changes: the trainer declares the public training record's faithful names (4.148.0)
    training = tracking.XSHOT_TRAINING if job == "xshot_occurrence" else tracking.XCROSS_TRAINING
    monkeypatch.setitem(training.feature_names, "faithful", (*training.feature_names["faithful"], "a_new_column"))
    assert _tokens(inst, tmp_path)["extract"] != base
    monkeypatch.undo()
    hz = [*inst.args, "--horizon-seconds", "2.5"] if "--horizon-seconds" not in inst.args else list(inst.args)
    moved = C.Instance(inst.job, inst.tier, inst.variant, inst.module, tuple(hz), inst.datasets, inst.run_key)
    if "--horizon-seconds" not in inst.args:
        assert _tokens(moved, tmp_path)["extract"] != base  # a declared parameter changes the key too
    assert mod.PIPELINE.stage("extract").declare is not None


def test_prep_projection_equals_the_old_per_instance_extract():
    """The position_only build is the faithful build less its velocity column(s): the same rows, labels and groups,
    and every shared column equal, so the prep's projection of the shared extract equals the old per-variant one."""
    from silly_kicks.tracking import _xcross_attempt as xc
    from silly_kicks.tracking import _xshot_occurrence as xs
    from silly_kicks.tracking import derive_team_in_possession, infer_ball_carrier
    from tests.tracking.test_ball_carrier import _tiny_poss_frames
    from tests.tracking.test_xcross_attempt import _mini_match

    frames = _tiny_poss_frames()
    frames = derive_team_in_possession(frames, infer_ball_carrier(frames))
    from silly_kicks.spadl import config as spc

    shots = pd.DataFrame(
        {
            "game_id": [1],
            "period_id": [1],
            "team_id": [1],
            "time_seconds": [0.1],
            "type_id": [spc.actiontype_id["shot"]],
        }
    )
    cases = [
        (xs.prepare_xshot_training_data, (frames, shots), {"home_team_id": 1, "attacking_third_only": False},
         xs.XSHOT_FEATURE_NAMES_POSITION_ONLY),
        (xc.prepare_xcross_training_data, _mini_match(), {"home_team_id": "A"}, xc.XCROSS_FEATURE_NAMES_POSITION_ONLY),
    ]  # fmt: skip
    for build, args, kw, position_only in cases:
        Xf, yf, gf = build(*args, feature_set="faithful", **kw)
        Xp, yp, gp = build(*args, feature_set="position_only", **kw)
        assert len(Xf) > 0  # non-vacuity
        pd.testing.assert_frame_equal(Xf[list(position_only)].reset_index(drop=True), Xp.reset_index(drop=True))
        np.testing.assert_array_equal(np.asarray(yf), np.asarray(yp))
        np.testing.assert_array_equal(np.asarray(gf), np.asarray(gp))


def test_public_artifact_keeps_is_public_row():
    """The shared extract holds every provider's rows; the public arm mask of the prep keeps only publicly
    obtainable matches (ADR-038 / ADR-132)."""
    from scripts._corpus import PUBLICLY_OBTAINABLE, in_registry
    from scripts.hf_jobs.arm_policy import _injob_key, compute_arms
    from scripts.hf_jobs.datasets import staged_units

    units = staged_units("xshot187")
    public = set(compute_arms(units)["arms"]["public"])
    rows = [(u["source_provider"], u["game"]) for u in units]  # one extract row per staged match
    assert len({p for p, _m in rows}) == 3  # the shared extract holds GS, SkillCorner and idsse rows
    kept = [(p, m) for (p, m), u in zip(rows, units, strict=True) if _injob_key(u) in public]
    assert kept and len(kept) < len(rows)
    assert all(in_registry(PUBLICLY_OBTAINABLE, p, m) for p, m in kept)


def test_a_shared_stage_routes_to_the_shared_store(tmp_path):
    from scripts._stages import RoutingStore, Stage

    own, shared = LocalStore(tmp_path / "own"), LocalStore(tmp_path / "shared")
    store = RoutingStore(own, shared, prefixes=("pipe/extract",))
    store.write_bytes("pipe/extract/tok/0000.json", b"x")
    store.write_bytes("pipe/prep/tok/only.json", b"y")
    assert (
        shared.read_bytes("pipe/extract/tok/0000.json") == b"x" and own.read_bytes("pipe/extract/tok/0000.json") is None
    )
    assert own.read_bytes("pipe/prep/tok/only.json") == b"y"
    assert store.names("pipe/extract/tok") == {"0000.json"}
    assert Stage(name="s", units=lambda c: [], work=lambda k, c: 1).shared is False  # sharing is opt-in
