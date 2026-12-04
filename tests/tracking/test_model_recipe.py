"""A model carries its recipe (refit 4.144.0, spec 5.10).

Each of the five models with the ``detection_off`` switch keeps the set of its fit, as it keeps ``feature_set``:
``fit(..., detection_off=frozenset())`` keeps it, ``save()`` always writes it into its metadata as a sorted list, and
``load()`` reads it. A bundle with no record takes ``main``'s set for its model (``MAIN_DETECTION_OFF``) with a
``PredatesDetectionMaskWarning`` that names the set; nothing refuses for this reason. xShot and xCross are covered in
``test_xshot_xcross_masking.py``; this file covers ghost-GK, ghost-outfield and receiver, the record's place in the
feature contract, the stamp script, and the library callers that build rows for a model.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking._provider_visibility import MAIN_DETECTION_OFF, PredatesDetectionMaskWarning


def _ghost_gk(detection_off=frozenset()):
    from silly_kicks.tracking._ghost_gk import GHOST_GK_FEATURE_NAMES, GhostGkModel

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.standard_normal((80, 26)), columns=GHOST_GK_FEATURE_NAMES)
    labels = pd.DataFrame({"gk_x": rng.uniform(2, 20, 80), "gk_y": rng.uniform(25, 45, 80)})
    return GhostGkModel(n_estimators=10).fit(X, labels, detection_off=detection_off)


def _ghost_outfield(detection_off=frozenset()):
    from silly_kicks.tracking._ghost_outfield import GhostOutfieldModel
    from tests.tracking.test_ghost_outfield_model import _toy_actions, _toy_training_frames

    return GhostOutfieldModel(n_estimators=10, max_depth=3).fit(
        _toy_training_frames(), _toy_actions(), home_team_id=1, detection_off=detection_off
    )


def _receiver(detection_off=frozenset()):
    from silly_kicks.tracking._receiver import ReceiverModel

    X = pd.DataFrame(
        {"ball_dist": [15.0] * 30, "lane_pressure": [0.0] * 15 + [1.5] * 15, "space": [12.0] * 15 + [4.0] * 15}
    )
    return ReceiverModel("public").fit(X, np.array([1] * 15 + [0] * 15), detection_off=detection_off)


_MODELS = {"ghost_gk": _ghost_gk, "ghost_outfield": _ghost_outfield, "receiver": _receiver}


def _metadata_file(path: Path) -> Path:
    for name in ("metadata.json", "model.json"):
        p = path / name
        if p.exists() and "detection_off" in json.loads(p.read_text(encoding="utf-8")):
            return p
    raise AssertionError(f"no file under {path} carries the record")


def _reseal(path: Path) -> None:
    """Recompute SHA256SUMS over the files it lists, in its own format (one or more ``<sha>  <name>`` lines)."""
    sums = path / "SHA256SUMS"
    lines = sums.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        parts = line.split()
        if len(parts) == 2:
            out.append(f"{hashlib.sha256((path / parts[1]).read_bytes()).hexdigest()}  {parts[1]}")
        else:
            out.append(line)
    sums.write_text("\n".join(out) + "\n", newline="\n", encoding="utf-8")


def _load(model: str, path: Path, **kw):
    from silly_kicks.tracking._ghost_gk import GhostGkModel
    from silly_kicks.tracking._ghost_outfield import GhostOutfieldModel
    from silly_kicks.tracking._receiver import ReceiverModel

    return {"ghost_gk": GhostGkModel, "ghost_outfield": GhostOutfieldModel, "receiver": ReceiverModel}[model].load(
        path, **kw
    )


@pytest.mark.parametrize("model", sorted(_MODELS))
def test_fit_save_load_round_trip_keeps_the_set(model, tmp_path):
    fitted = _MODELS[model]()
    assert fitted.detection_off == frozenset()
    fitted.save(tmp_path / "g")
    assert json.loads(_metadata_file(tmp_path / "g").read_text(encoding="utf-8"))["detection_off"] == []
    assert _load(model, tmp_path / "g").detection_off == frozenset()
    control = _MODELS[model](MAIN_DETECTION_OFF[model])
    control.save(tmp_path / "c")
    assert _load(model, tmp_path / "c").detection_off == MAIN_DETECTION_OFF[model]


@pytest.mark.parametrize("model", sorted(_MODELS))
def test_bundle_without_record_warns_with_its_set(model, tmp_path):
    _MODELS[model]().save(tmp_path / "old")
    meta_path = _metadata_file(tmp_path / "old")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del meta["detection_off"]
    meta_path.write_text(json.dumps(meta, indent=2), newline="\n", encoding="utf-8")
    _reseal(tmp_path / "old")
    with pytest.warns(PredatesDetectionMaskWarning, match="gradientsports"):
        loaded = _load(model, tmp_path / "old")
    assert loaded.detection_off == MAIN_DETECTION_OFF[model]


@pytest.mark.parametrize("model", sorted(_MODELS))
def test_fit_refuses_a_provider_the_model_cannot_switch(model):
    with pytest.raises(ValueError, match="detection_off"):
        _MODELS[model](frozenset({"skillcorner"}))


def test_wheel_bundles_without_record_take_the_main_set():
    from silly_kicks.tracking._ghost_gk import GhostGkModel
    from silly_kicks.tracking._ghost_outfield import GhostOutfieldModel
    from silly_kicks.tracking._receiver import ReceiverModel

    root = Path(__import__("silly_kicks.tracking", fromlist=["x"]).__file__).parent
    for cls, folder, model in (
        (GhostGkModel, "_ghost_gk_weights/default", "ghost_gk"),
        (GhostOutfieldModel, "_ghost_outfield_weights/default", "ghost_outfield"),
        (ReceiverModel, "_receiver_weights/default", "receiver"),
    ):
        with pytest.warns(PredatesDetectionMaskWarning):
            m = cls.load(root / folder)
        assert m.detection_off == MAIN_DETECTION_OFF[model]


def test_record_is_not_a_declared_constant():
    # the record lives outside the feature contract's `constants`; the fingerprint's shape does not change
    from silly_kicks.tracking import _xcross_attempt as xc
    from silly_kicks.tracking import _xshot_occurrence as xs

    for block in (xs._feature_contract_block(), xc._feature_contract_block()):
        assert "detection_off" not in json.dumps(block)


def test_stamp_never_writes_a_record(tmp_path, monkeypatch):
    import scripts.stamp_feature_contracts as stamp
    from silly_kicks.tracking import _xshot_occurrence as xs

    bundle = tmp_path / "default"
    m = xs.XShotOccurrenceModel()
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 27)), columns=xs.XSHOT_FEATURE_NAMES_FAITHFUL)
    m.fit(X, pd.Series((X["r"] < 0).astype(int)))
    m.save(bundle)
    without = tmp_path / "without"
    m.save(without)
    meta = json.loads((without / "metadata.json").read_text(encoding="utf-8"))
    del meta["detection_off"]
    (without / "metadata.json").write_text(json.dumps(meta, indent=2), newline="\n", encoding="utf-8")
    targets = [(p, ["model.json", "metadata.json"], xs._feature_contract_block, {}) for p in (bundle, without)]
    monkeypatch.setattr(stamp, "TARGETS", targets)
    stamp.main()
    assert json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))["detection_off"] == []  # kept
    assert "detection_off" not in json.loads((without / "metadata.json").read_text(encoding="utf-8"))  # none added


def test_builder_callers_pass_the_model_set():
    # causal/opportunities.py and tracking/_model_eval.py build a model's rows with its set
    from silly_kicks.causal.opportunities import layer2_config, shot_arm_config, xcross_config
    from silly_kicks.tracking import _model_eval as me

    for build in (xcross_config, shot_arm_config, layer2_config):
        assert build({"detection_off": []}).detection_off == frozenset()
        with pytest.warns(PredatesDetectionMaskWarning):
            assert build({}).detection_off  # a model with no record: main's set
    kw = me._extract_kwargs("xs", 1, 0.0, None, detection_off=frozenset({"skillcorner"}))
    assert kw["detection_off"] == frozenset({"skillcorner"})


@pytest.mark.parametrize("model", ["ghost_gk", "ghost_outfield", "receiver"])
def test_provenance_only_model_scores_gs_as_on_main(model):
    """The reader sweep: the scoring paths of ghost-GK, ghost-outfield and receiver read no detection rule,
    so the record is provenance only -- a fit recorded `[]` and one recorded main's set score alike."""
    on, off = _MODELS[model](), _MODELS[model](MAIN_DETECTION_OFF[model])
    if model == "receiver":
        X = pd.DataFrame({"ball_dist": [10.0, 20.0], "lane_pressure": [0.5, 1.0], "space": [8.0, 3.0]})
        assert np.array_equal(on.predict_candidates(X), off.predict_candidates(X))
    elif model == "ghost_gk":
        from silly_kicks.tracking._ghost_gk import GHOST_GK_FEATURE_NAMES

        X = pd.DataFrame(np.random.default_rng(1).standard_normal((5, 26)), columns=GHOST_GK_FEATURE_NAMES)
        assert np.array_equal(on.predict_mean(X), off.predict_mean(X))
    else:
        from silly_kicks.tracking._ghost_outfield import _extract_all_ghost_outfield_features
        from tests.tracking.test_ghost_outfield_model import _toy_training_frames

        data = _extract_all_ghost_outfield_features(_toy_training_frames(20), None, home_team_id=1, both_teams=True)
        assert np.array_equal(on.predict_mean(data), off.predict_mean(data))


@pytest.mark.parametrize("model", sorted(_MODELS))
def test_legacy_override_does_not_touch_the_record(model, tmp_path):
    # the legacy override escapes a feature-contract mismatch; the model's recipe record stays as it was saved
    _MODELS[model](MAIN_DETECTION_OFF[model]).save(tmp_path / "c")
    assert _load(model, tmp_path / "c", legacy_override=True).detection_off == MAIN_DETECTION_OFF[model]
