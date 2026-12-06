"""The `detection_off` control switch (refit 4.144.0, spec 5.10).

`detection_off` is the set of providers a fit reads as fully observed. It turns off only the detection rules this
cycle adds: Gradient Sports' (its mask, the detected-row filter, the keeper-row drop, the undetected-object mask) for
every model, and the SkillCorner mask of xShot and xCross. The library default is the empty set (every rule on);
`main`'s set per model is `MAIN_DETECTION_OFF`.
"""

from __future__ import annotations

import inspect
import json

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import _provider_visibility as pv


def _gs_keeper_frame(*, visible: bool) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": [1, 2],
            "is_ball": [False, False],
            "is_goalkeeper": [True, False],
            "x": [3.0, 40.0],
            "y": [34.0, 30.0],
            "visibility": [visible, True],
            "source_provider": ["gradientsports", "gradientsports"],
        }
    )


def test_library_default_is_the_empty_set():
    assert inspect.signature(pv.detection_aware_provider).parameters["detection_off"].default == frozenset()
    assert pv.detection_aware_provider(_gs_keeper_frame(visible=False)) == "gradientsports"


def test_main_sets_per_model():
    assert pv.MAIN_DETECTION_OFF == {
        "xshot_occurrence": frozenset({"gradientsports", "skillcorner"}),
        "xcross_attempt": frozenset({"gradientsports", "skillcorner"}),
        "ghost_gk": frozenset({"gradientsports"}),
        "ghost_outfield": frozenset({"gradientsports"}),
        "receiver": frozenset({"gradientsports"}),
    }


def test_a_provider_in_the_set_is_read_as_fully_observed():
    frame = _gs_keeper_frame(visible=False)
    assert pv.detection_aware_provider(frame, detection_off=frozenset({"gradientsports"})) is None
    # the undetected GS keeper is then read as observed, as on `main`
    assert pv.resolve_detected_keeper_xy(frame, detection_off=frozenset({"gradientsports"})) == (3.0, 34.0)
    assert np.isnan(pv.resolve_detected_keeper_xy(frame)[0])  # the default: the rule is on
    assert pv.keeper_detected(frame, 1, detection_off=frozenset({"gradientsports"})) is True  # observed, as on main
    assert pv.keeper_detected(frame, 1) is False


def test_skillcorner_in_the_set_does_not_lift_a_skillcorner_rule_of_main():
    # the shared seam: SkillCorner's keeper rules of `main` stay on whatever the switch says (only xShot / xCross
    # read SkillCorner through the switch, in their own builders)
    frame = _gs_keeper_frame(visible=False).assign(source_provider="skillcorner")
    assert pv.detection_aware_provider(frame, detection_off=frozenset({"skillcorner"})) == "skillcorner"


@pytest.mark.parametrize(
    ("model", "bad"),
    [("ghost_gk", {"skillcorner"}), ("receiver", {"sportec"}), ("xshot_occurrence", {"statsbomb"})],
)
def test_validate_refuses_a_provider_the_model_cannot_switch(model, bad):
    with pytest.raises(ValueError, match="detection_off"):
        pv.validate_detection_off(frozenset(bad), model=model)


def test_validate_refuses_an_unknown_model():
    with pytest.raises(ValueError, match="model"):
        pv.validate_detection_off(frozenset(), model="xsuccess")


def test_validate_returns_a_frozenset():
    out = pv.validate_detection_off(["skillcorner", "gradientsports"], model="xcross_attempt")
    assert out == frozenset({"gradientsports", "skillcorner"})


def _shot_scene(*, keeper_visible: bool):
    """One GS shot linked to one frame whose defending keeper (player 1, team 200) is VISIBLE or ESTIMATED."""
    frames = pd.DataFrame(
        {
            "game_id": [1, 1, 1],
            "period_id": [1, 1, 1],
            "frame_id": [10, 10, 10],
            "time_seconds": [1.0, 1.0, 1.0],
            "frame_rate": [25.0, 25.0, 25.0],
            "player_id": [1, 7, pd.NA],
            "team_id": [200, 100, pd.NA],
            "is_ball": [False, False, True],
            "is_goalkeeper": [True, False, False],
            "x": [100.0, 90.0, 92.0],
            "y": [34.0, 30.0, 31.0],
            "visibility": [keeper_visible, True, True],
            "source_provider": ["gradientsports"] * 3,
        }
    ).astype({"player_id": "Int64", "team_id": "Int64"})
    actions = pd.DataFrame(
        {
            "game_id": [1],
            "action_id": [0],
            "period_id": [1],
            "time_seconds": [1.0],
            "team_id": [100],
            "player_id": [7],
            "start_x": [90.0],
            "start_y": [30.0],
            "end_x": [105.0],
            "end_y": [34.0],
            "type_id": [11],
            "defending_gk_player_id": [1.0],
        }
    )
    return actions, frames


def test_keeper_row_drop_is_switched_by_detection_off():
    from silly_kicks.tracking.utils import _resolve_action_frame_context

    actions, frames = _shot_scene(keeper_visible=False)
    on = _resolve_action_frame_context(actions, frames)
    off = _resolve_action_frame_context(actions, frames, detection_off=frozenset({"gradientsports"}))
    assert len(on.defending_gk_rows) == 0  # the G rule: an ESTIMATED GS keeper row is dropped
    assert len(off.defending_gk_rows) == 1  # GS read as fully observed: the row stays, as on main
    assert inspect.signature(_resolve_action_frame_context).parameters["detection_off"].default == frozenset()


# --- the trainers' side: one CLI parameter, one counter shape, one report (scripts/_detection_off.py) -----------------


def test_the_parameter_is_canonical_and_closed():
    from scripts._detection_off import DETECTION_OFF_PARAM, detection_off_arg, parse_detection_off

    assert DETECTION_OFF_PARAM.name == "detection_off" and DETECTION_OFF_PARAM.default == ""
    assert detection_off_arg(" skillcorner , gradientsports ") == "gradientsports,skillcorner"
    assert detection_off_arg("") == ""
    with pytest.raises(ValueError, match="detection_off"):
        detection_off_arg("sportec")
    assert parse_detection_off("", model="ghost_gk") == frozenset()
    assert parse_detection_off("gradientsports", model="ghost_gk") == frozenset({"gradientsports"})
    with pytest.raises(ValueError, match="detection_off"):
        parse_detection_off("skillcorner", model="ghost_gk")


def test_detection_counters_and_report():
    from scripts._detection_off import detection_counters, detection_report

    a = detection_counters("gradientsports", np.array([True, False, False, True]), unit="gradientsports/1")
    b = detection_counters("gradientsports", np.array([False, False]), unit="gradientsports/2")
    c = detection_counters("sportec", np.array([True, True, True]), unit="sportec/3")
    from scripts._driver import _merge_counters

    totals: dict = {}
    for k, part in (("1", a), ("2", b), ("3", c)):
        _merge_counters(totals, part, k)
    rep = detection_report(totals, frozenset())
    assert rep["detection_off"] == []
    assert rep["per_provider"]["gradientsports"] == {"rows_before": 6, "rows_after": 2, "detected_share": 2 / 6}
    assert rep["per_provider"]["sportec"] == {"rows_before": 3, "rows_after": 3, "detected_share": 1.0}
    assert rep["zero_detected_units"] == {"gradientsports/2": 2}


def _gs_unit(n: int, *, visible: bool):
    feats = pd.DataFrame({"ball_x": np.arange(n, dtype=float)})
    labs = pd.DataFrame({"gk_x": np.zeros(n)})
    meta = pd.DataFrame({"gk_visibility": [visible] * n, "gk_player_id": ["9"] * n})
    return feats, labs, meta


def test_zero_detected_unit_is_reported(capsys):
    from scripts import train_ghost_gk as t

    feats, labs, meta = _gs_unit(3, visible=False)
    t._UNIT_DETECTION.clear()
    out = t._filter_detected_keepers(
        feats, labs, meta, provider="gradientsports", detection_off=frozenset(), unit="gradientsports/123"
    )
    assert all(len(x) == 0 for x in out)  # nothing to fit on, and no raise
    assert t._UNIT_DETECTION["zero_detected_units"] == {"gradientsports/123": 3}
    assert t._UNIT_DETECTION["detection_rows_before"] == {"gradientsports": 3}
    assert t._UNIT_DETECTION["detection_rows_after"] == {"gradientsports": 0}
    assert "gradientsports/123" in capsys.readouterr().out  # the log names the unit
    assert len(feats) == 3  # the unit's rows are untouched in its own frame (the staged frames keep their mark)


def test_ghost_gk_off_keeps_every_gs_keeper_row():
    from scripts import train_ghost_gk as t

    feats, labs, meta = _gs_unit(3, visible=False)
    t._UNIT_DETECTION.clear()
    f, _l, _m = t._filter_detected_keepers(
        feats, labs, meta, provider="gradientsports", detection_off=frozenset({"gradientsports"}), unit="g/1"
    )
    assert len(f) == 3  # GS read as on main: no detected-row filter
    assert t._UNIT_DETECTION["zero_detected_units"] == {}


def test_ghost_gk_skillcorner_filter_is_main_s_whatever_the_switch():
    from scripts import train_ghost_gk as t

    feats, labs, meta = _gs_unit(4, visible=True)
    meta.loc[[0, 1], "gk_visibility"] = False
    f, _l, _m = t._filter_detected_keepers(
        feats, labs, meta, provider="skillcorner", detection_off=frozenset(), unit="s"
    )
    assert len(f) == 2


# --- the models with no detection rule of main (ghost-outfield, receiver): the detected-row filter, Gradient Sports ---


def _slot_rows():
    return pd.DataFrame({"frame_id": [1, 1, 2], "player_id": ["7", "8", "7"], "target_x": [1.0, 2.0, 3.0]})


def _frames_for(provider: str, vis7_f1):
    return pd.DataFrame(
        {
            "frame_id": [1, 1, 2, 1],
            "player_id": pd.array([7, 8, 7, pd.NA], dtype="Int64"),
            "is_ball": [False, False, False, True],
            "visibility": [vis7_f1, True, True, True],
            "source_provider": [provider] * 4,
        }
    )


def test_detected_rows_mask_drops_an_undetected_gs_target():
    from scripts._detection_off import detected_rows_mask

    keep = detected_rows_mask(
        _slot_rows(), _frames_for("gradientsports", False), keys=["frame_id", "player_id"],
        provider="gradientsports", model="ghost_outfield", detection_off=frozenset(),
    )  # fmt: skip
    assert keep.tolist() == [False, True, True]  # ids joined across dtypes (str rows, Int64 frames)


def test_gs_off_keeps_every_target_row():
    from scripts._detection_off import detected_rows_mask

    keep = detected_rows_mask(
        _slot_rows(), _frames_for("gradientsports", False), keys=["frame_id", "player_id"],
        provider="gradientsports", model="receiver", detection_off=frozenset({"gradientsports"}),
    )  # fmt: skip
    assert keep.tolist() == [True, True, True]


def test_skillcorner_targets_are_read_as_on_main_for_a_model_without_a_skillcorner_rule():
    from scripts._detection_off import detected_rows_mask

    keep = detected_rows_mask(
        _slot_rows(), _frames_for("skillcorner", False), keys=["frame_id", "player_id"],
        provider="skillcorner", model="ghost_outfield", detection_off=frozenset(),
    )  # fmt: skip
    assert keep.all()  # ghost-outfield had no SkillCorner rule on main; the switch adds none (spec 5.10)


def test_a_target_with_no_frame_row_is_not_detected():
    from scripts._detection_off import detected_rows_mask

    rows = pd.concat([_slot_rows(), pd.DataFrame({"frame_id": [3], "player_id": ["7"], "target_x": [0.0]})])
    keep = detected_rows_mask(
        rows, _frames_for("gradientsports", True), keys=["frame_id", "player_id"],
        provider="gradientsports", model="ghost_outfield", detection_off=frozenset(),
    )  # fmt: skip
    assert keep.tolist() == [True, True, True, False]


def _receiver_scene(*, undetected_receiver: bool):
    from tests.scripts.test_train_receiver_model import _gs_match

    _prov, _gid, actions, frames, _home = _gs_match(1)
    frames = frames.assign(visibility=True)
    if undetected_receiver:  # the first pass's receiver (player 10) is ESTIMATED in its frame
        first = frames["frame_id"] == frames["frame_id"].min()
        frames.loc[first & (frames["player_id"] == 10), "visibility"] = False
    return actions, frames


def test_receiver_drops_a_pass_whose_receiver_was_not_detected():
    from scripts.train_receiver_model import extract_candidate_rows

    acts, frames = _receiver_scene(undetected_receiver=True)
    on = extract_candidate_rows(acts, frames, feature_set="owner", provider="gradientsports")
    off = extract_candidate_rows(
        acts, frames, feature_set="owner", provider="gradientsports", detection_off=frozenset({"gradientsports"})
    )
    full = extract_candidate_rows(*_receiver_scene(undetected_receiver=False), feature_set="owner")
    assert off.equals(full)  # GS read as on main: the flag is not read
    assert on["action_id"].nunique() == off["action_id"].nunique() - 1  # the pass whose receiver was undetected
    assert (on.groupby("action_id")["label"].sum() == 1).all()  # every kept pass has its one receiver
    assert on["n_candidates"].eq(on.groupby("action_id")["candidate_id"].transform("size")).all()


def test_receiver_drops_undetected_candidates_of_a_kept_pass():
    from scripts.train_receiver_model import extract_candidate_rows

    acts, frames = _receiver_scene(undetected_receiver=False)
    first = frames["frame_id"] == frames["frame_id"].min()
    frames.loc[first & (frames["player_id"] == 11), "visibility"] = False  # a non-receiving teammate
    on = extract_candidate_rows(acts, frames, feature_set="owner", provider="gradientsports")
    full = extract_candidate_rows(*_receiver_scene(undetected_receiver=False), feature_set="owner")
    first_pass = full["action_id"].min()
    assert len(on[on["action_id"] == first_pass]) == len(full[full["action_id"] == first_pass]) - 1
    assert "11" not in set(on["candidate_id"][on["action_id"] == first_pass].astype(str))


# --- the campaign: one control per GS-containing retrain; the attribution run adopts nothing --------------

_SHA = "abcdef1" + "0" * 33
_HEAD = (
    '[campaign]\nname = "c"\nmode = "retrain"\nbucket = "silly-kicks/hf-refit-scratch"\nconcurrency_cap = 4\n'
    "attempts = 3\n"
)


def _campaign(tmp_path, body: str, head: str = _HEAD):
    from scripts.hf_jobs import campaign as C

    p = tmp_path / "c.toml"
    p.write_text(head + body, encoding="utf-8")
    return C.load_campaign(p)


_OUTFIELD_PAIR = (
    '\n[[jobs]]\nname = "outfield"\ncontrol = "outfield_ctl"\njob = "ghost_outfield"\ntier = "owner"\n'
    'dataset = "tc3"\nvariants = ["default"]\n'
    '\n[[jobs]]\nname = "outfield_ctl"\njob = "ghost_outfield"\ntier = "owner"\ndataset = "tc3"\n'
    'variants = ["default"]\ndetection_off = ["gradientsports"]\n'
)


def test_campaign_reads_detection_off_per_instance(tmp_path):
    from scripts.hf_jobs import campaign as C

    c = _campaign(tmp_path, _OUTFIELD_PAIR)
    g, ctl = C.instances(c, _SHA)
    assert g.detection_off == () and "--detection-off" not in g.args
    i = ctl.args.index("--detection-off")
    assert ctl.args[i + 1] == "gradientsports" and ctl.detection_off == ("gradientsports",)
    assert g.run_key != ctl.run_key  # the control has its own store, so its own extract
    assert g.control == ctl.run_key and ctl.control == ""


def test_control_has_its_own_extract_key():
    import importlib

    for module in ("train_ghost_gk", "train_ghost_outfield", "train_receiver_model"):
        pipeline = importlib.import_module(f"scripts.{module}").PIPELINE
        extracts = [st for st in pipeline.stages if st.name in ("extract", "pool")]
        assert extracts and all("detection_off" in st.params for st in extracts), module
        assert "detection_off" in {p.name for p in pipeline.params}, module


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (
            _OUTFIELD_PAIR.replace('detection_off = ["gradientsports"]', 'detection_off = ["skillcorner"]'),
            "skillcorner",
        ),
        (_OUTFIELD_PAIR.replace('control = "outfield_ctl"', 'control = "nope"'), "nope"),
        (_OUTFIELD_PAIR.replace('detection_off = ["gradientsports"]', "detection_off = []"), "control"),
        (
            '\n[[jobs]]\njob = "xsuccess"\ntier = "public"\ndataset = "tc3"\nvariants = ["default"]\n'
            'detection_off = ["gradientsports"]\n',
            "xsuccess",
        ),
    ],
)
def test_campaign_refuses_a_wrong_switch(tmp_path, body, match):
    with pytest.raises(ValueError, match=match):
        _campaign(tmp_path, body)


def _jobs_by_key(path):
    from scripts.hf_jobs import campaign as C

    return C.load_campaign(path).jobs


def test_xshot_xcross_control_turns_off_both_providers():
    from silly_kicks.tracking._provider_visibility import MAIN_DETECTION_OFF

    jobs = _jobs_by_key("scripts/hf_jobs/campaigns/tf46_refit.toml")
    by_name = {j.name: j for j in jobs if j.name}
    model_of = {
        "xshot_occurrence": "xshot_occurrence",
        "xcross_attempt": "xcross_attempt",
        "ghost_gk": "ghost_gk",
        "ghost_outfield": "ghost_outfield",
        "receiver_model": "receiver",
    }
    g_fits = [j for j in jobs if j.job in model_of and not j.detection_off]
    assert len(g_fits) == 7  # xShot x2, xCross x2, ghost-GK, ghost-outfield, receiver
    for g in g_fits:
        assert g.control is not None  # every G fit names its control
        ctl = by_name[g.control]
        assert (ctl.job, ctl.tier, ctl.dataset, ctl.variants, ctl.arms) == (
            g.job,
            g.tier,
            g.dataset,
            g.variants,
            g.arms,
        )
        assert frozenset(ctl.detection_off) == MAIN_DETECTION_OFF[model_of[g.job]]
        assert not ctl.control


def test_attribution_campaign_has_the_two_single_provider_fits_and_adopts_nothing():
    from scripts.hf_jobs import campaign as C

    refit = C.load_campaign("scripts/hf_jobs/campaigns/tf46_refit.toml")
    att = C.load_campaign("scripts/hf_jobs/campaigns/tf46_attribution.toml")
    assert att.adopt is False and refit.adopt is True
    want = {
        (j.job, j.tier, j.dataset, j.variants, j.arms)
        for j in refit.jobs
        if j.job in ("xshot_occurrence", "xcross_attempt") and not j.detection_off
    }
    got: dict = {}
    for j in att.jobs:
        got.setdefault((j.job, j.tier, j.dataset, j.variants, j.arms), set()).add(tuple(j.detection_off))
    assert set(got) == want
    assert all(v == {("gradientsports",), ("skillcorner",)} for v in got.values())


def test_adopt_refuses_a_campaign_that_adopts_nothing(tmp_path):
    from scripts.hf_jobs import adopt as A

    c = _campaign(tmp_path, _OUTFIELD_PAIR, head=_HEAD + "adopt = false\n")
    with pytest.raises(A.AdoptionRefusedError, match="adopt = false"):
        A.adopt(c, _SHA, staging=tmp_path / "staging", run=lambda *a, **k: None, git=dict)


def test_a_gs_frame_set_without_the_flag_column_raises_with_the_gs_remedy():
    from scripts._detection_off import detected_rows_mask

    frames = _frames_for("gradientsports", True).drop(columns=["visibility"])
    with pytest.raises(ValueError, match="visibility_native"):
        detected_rows_mask(
            _slot_rows(), frames, keys=["frame_id", "player_id"],
            provider="gradientsports", model="ghost_outfield", detection_off=frozenset(),
        )  # fmt: skip


@pytest.mark.parametrize("detection_off", ["", "gradientsports"])
def test_trainer_records_its_detection_off(tmp_path, detection_off):
    """The G fit's saved bundle holds [], a control's holds its set; each saved bundle loads, so the SHA256SUMS
    seal holds; the fit's metrics carry its detection record (the model card's source). One trainer end to end (the
    toy ghost-outfield pipeline); the other four pass the same parsed set to the same `fit` keyword."""
    from scripts._toy_corpora import build_outfield_corpus
    from scripts._train_guard import sklearn_supports_training
    from scripts.train_ghost_outfield import PIPELINE
    from silly_kicks.tracking import GhostOutfieldModel
    from tests.scripts._stage_harness import export, run_in_process

    if not sklearn_supports_training():
        pytest.skip("bundled-weights fit needs scikit-learn in [1.9, 2)")
    build_outfield_corpus(tmp_path / "data" / "toyof", n_games=4, heavy_frames=25)
    args = ["--dataset", "toyof", "--variant", "default", "--n-estimators", "10", "--max-depth", "3", "--cv-folds", "2"]
    args += ["--detection-off", detection_off] if detection_off else []
    dirty = {"commit": "testcommit", "tree_state": "dirty", "dirty": True, "code_identity": "dirty-test"}
    ctx = run_in_process(PIPELINE, args, store=tmp_path / "store", data_root=tmp_path / "data", prov=dirty)
    out = export(ctx, tmp_path / "out")
    want = sorted(v for v in detection_off.split(",") if v)
    assert json.loads((out / "metadata.json").read_text(encoding="utf-8"))["detection_off"] == want
    assert GhostOutfieldModel.load(out).detection_off == frozenset(want)
    record = json.loads((out / "metrics.json").read_text(encoding="utf-8"))["detection"]
    assert record["detection_off"] == want
    assert set(record["per_provider"]) == {"gradientsports", "skillcorner"}
    gs = record["per_provider"]["gradientsports"]
    assert gs["rows_after"] == gs["rows_before"] > 0 and gs["detected_share"] == 1.0  # every toy object detected
