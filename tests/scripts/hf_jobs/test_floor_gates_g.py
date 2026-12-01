"""The retrain gates under the detected-row filter (refit 4.144.0, spec 5.10).

Gate A: the control against the prior bundle, as declared, on the rows as today (the standing certification). Gate B:
the G fit against its control, as declared, both scored on the same held-out rows by their own out-of-fold outputs,
joined by row key (for a trainer whose target is a position the G fit's rows are the detected rows, so the common rows
are the detected rows of the switched provider plus every row of the others). The rebaseline rule applies to the
control; the bootstrap bound is reported for both fits, never gated. A failed gate is a STOP.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripts.hf_jobs import floor


def _spec(**kw):
    base = dict(
        name="xshot_occurrence",
        primary_metric="pr_auc",
        metric_direction="higher_better",
        delta=0.02,
        cv_metric="cv.pr_auc",
        cv_tolerance=None,
        certification_for=lambda tier: "owner",
    )
    return SimpleNamespace(**{**base, **kw})


def _oof(run_key: str, p, *, rows=None, y=None, providers=None, matches=None) -> floor.CvOutput:
    n = len(p)
    rows = np.arange(n) if rows is None else np.asarray(rows)
    frame = pd.DataFrame(
        {
            "match": matches if matches is not None else [f"m{i % 4}" for i in rows],
            "row": rows,
            "provider": providers if providers is not None else ["gradientsports"] * n,
            "y": y if y is not None else (rows % 3 == 0).astype(int),
            "p": np.asarray(p, dtype=float),
        }
    )
    return floor.CvOutput(run_key=run_key, sha256=f"sha-{run_key}", rows=frame)


def test_gate_b_scores_both_fits_on_common_rows():
    y = (np.arange(12) % 3 == 0).astype(int)
    control = _oof("ctl", np.where(y == 1, 0.8, 0.2), y=y)  # every row
    keep = np.array([True] * 8 + [False] * 4)  # the G fit's rows are the detected ones
    g = _oof("g", np.where(y == 1, 0.9, 0.1)[keep], rows=np.arange(12)[keep], y=y[keep])
    ok, d = floor.gate_b(_spec(), g, control)
    assert d["n_rows"] == 8  # the common rows: the G fit's detected rows
    assert d["g"]["run_key"] == "g" and d["control"]["run_key"] == "ctl"
    assert ok and d["g"]["value"] >= d["control"]["value"]


def test_gate_b_scores_each_fit_on_its_own_extract():
    y = (np.arange(12) % 3 == 0).astype(int)
    control = _oof("ctl", np.where(y == 1, 0.9, 0.1), y=y)
    g = _oof("g", np.where(y == 1, 0.1, 0.9), y=y)  # its own predictions: the worse fit
    ok, d = floor.gate_b(_spec(), g, control)
    assert not ok and d["g"]["value"] < d["control"]["value"]


def test_gate_b_refuses_a_missing_or_disjoint_row_set():
    with pytest.raises(ValueError, match="common"):
        floor.gate_b(_spec(), _oof("g", [0.5, 0.5], rows=[0, 1]), _oof("ctl", [0.5, 0.5], rows=[5, 6]))


def test_gate_a_control_vs_prior_bundle():
    spec = _spec(cv_metric="cv_mae", metric_direction="lower_better", delta=0.05)
    ok, d = floor.gate_a(spec, "owner", control_metrics={"cv_mae": 1.02}, committed_metrics={"cv_mae": 1.0})
    assert ok and d["basis"] == "cv_parity"
    bad, _ = floor.gate_a(spec, "owner", control_metrics={"cv_mae": 1.2}, committed_metrics={"cv_mae": 1.0})
    assert not bad


def test_r25_applies_to_the_control():
    spec = _spec(cv_metric="cv_mae", metric_direction="lower_better")
    assert floor.r25(spec, control_metrics={"cv_mae": 1.03}, record_metrics={"cv_mae": 1.0})[0]  # inside 5 %
    assert not floor.r25(spec, control_metrics={"cv_mae": 0.9}, record_metrics={"cv_mae": 1.0})[0]  # two-sided


def test_r10_is_reported_not_gated():
    y = (np.arange(40) % 4 == 0).astype(int)
    prov = ["gradientsports"] * 20 + ["skillcorner"] * 20
    out = floor.r10(_oof("g", np.where(y == 1, 0.7, 0.3), y=y, providers=prov), n_boot=50, seed=0)
    assert set(out) == {"gradientsports", "skillcorner"}
    assert all({"value", "lo", "hi", "n_matches"} <= set(v) for v in out.values())
    assert "ok" not in out  # a report, never a gate


def test_failed_gate_is_a_stop():
    floor.require_gates({"gate_a": (True, {}), "gate_b": (True, {})})
    with pytest.raises(floor.GateStopError, match="gate_b"):
        floor.require_gates({"gate_a": (True, {}), "gate_b": (False, {"why": "worse"})})


# --- the attribution run: four fits of one instance, scored on gate B's rows ---------------------------


def _four():
    y = (np.arange(16) % 4 == 0).astype(int)

    def fit(name, good):
        return _oof(name, np.where(y == 1, good, 1 - good), y=y)

    return {
        "g": fit("run-g", 0.9),
        "control": fit("run-ctl", 0.6),
        "gs_only": fit("run-gs", 0.8),  # detection_off = [skillcorner]: only Gradient Sports' rules on
        "sc_only": fit("run-sc", 0.7),  # detection_off = [gradientsports]: only SkillCorner's rules on
    }


def test_attribution_scores_four_fits_on_common_rows():
    fits = _four()
    t = floor.attribution_table(fits, spec=_spec())
    v = t.set_index("fit")["value"]
    _ok, d = floor.gate_b(_spec(), fits["g"], fits["control"])
    assert v["g"] == d["g"]["value"] and v["control"] == d["control"]["value"]  # gate B's two values
    assert v["gs_effect"] == pytest.approx(v["gs_only"] - v["control"])
    assert v["sc_effect"] == pytest.approx(v["sc_only"] - v["control"])
    assert v["interaction"] == pytest.approx(v["g"] - v["gs_only"] - v["sc_only"] + v["control"])


def test_attribution_refuses_a_missing_fit():
    fits = _four()
    del fits["sc_only"]
    with pytest.raises(ValueError, match="sc_only"):
        floor.attribution_table(fits, spec=_spec())


def test_attribution_output_names_run_keys_and_sha256():
    t = floor.attribution_table(_four(), spec=_spec()).set_index("fit")
    assert t.loc["g", "run_key"] == "run-g" and t.loc["sc_only", "sha256"] == "sha-run-sc"
    assert {"n_rows", "metric"} <= set(t.columns)


# --- the set of the rows: written once by the extract, read once by the head-to-head ---------------- ---------


def test_extract_records_its_detection_off():
    from scripts.train_xcross_attempt import PIPELINE as XC
    from scripts.train_xshot_occurrence import PIPELINE as XS

    for pipe in (XS, XC):
        extract = next(st for st in pipe.stages if st.name == "extract")
        assert "detection_off" in extract.params  # so the stage's _inputs.json records it (and keys the extract)


def _rows() -> pd.DataFrame:
    return pd.DataFrame({"r": [1.0, 2.0], "_y": [0, 1], "_group": ["a", "b"]})


def test_eval_rows_carry_the_extract_set(tmp_path):
    from scripts.hf_jobs import headtohead as H

    inputs = {"extract": {"params": {"detection_off": "gradientsports,skillcorner"}}}
    H.write_eval_rows(_rows(), tmp_path / "rows.parquet", inputs)
    assert H.rows_detection_off(tmp_path / "rows.parquet") == frozenset({"gradientsports", "skillcorner"})
    H.write_eval_rows(_rows(), tmp_path / "g.parquet", {"extract": {"params": {"detection_off": ""}}})
    assert H.rows_detection_off(tmp_path / "g.parquet") == frozenset()
    assert pd.read_parquet(tmp_path / "g.parquet").equals(_rows())  # the rows themselves are unchanged


def _bundle(path, detection_off):
    path.mkdir(parents=True)
    meta: dict[str, object] = {"feature_set": "faithful"}
    if detection_off is not None:
        meta["detection_off"] = sorted(detection_off)
    (path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_head_to_head_refuses_rows_without_a_set(tmp_path):
    from scripts.hf_jobs import headtohead as H

    _rows().to_parquet(tmp_path / "rows.parquet", index=False)  # an older retrieve: no set recorded
    a, b = _bundle(tmp_path / "a", None), _bundle(tmp_path / "b", None)
    with pytest.raises(H.DetectionSetMismatchError, match="no detection_off"):
        H.check_detection_sets("xshot_occurrence", tmp_path / "rows.parquet", a, b)


def test_head_to_head_refuses_a_bundle_whose_set_differs_from_the_rows(tmp_path):
    from scripts.hf_jobs import headtohead as H

    H.write_eval_rows(_rows(), tmp_path / "rows.parquet", {"extract": {"params": {"detection_off": ""}}})
    prior, g = _bundle(tmp_path / "prior", None), _bundle(tmp_path / "g", [])  # prior: no record = main's set
    with pytest.raises(H.DetectionSetMismatchError, match="committed"):
        H.check_detection_sets("xshot_occurrence", tmp_path / "rows.parquet", prior, g)


def test_gate_a_rows_are_the_control_extract_rows(tmp_path):
    # gate A: the control's own extract rows (built with the control's set = main's) against the prior bundle (no
    # record = main's set) and the control bundle (its record = main's set): every set equal, so it scores
    from scripts.hf_jobs import headtohead as H

    inputs = {"extract": {"params": {"detection_off": "gradientsports,skillcorner"}}}
    H.write_eval_rows(_rows(), tmp_path / "ctl.parquet", inputs)
    prior = _bundle(tmp_path / "prior", None)
    control = _bundle(tmp_path / "control", ["gradientsports", "skillcorner"])
    assert H.check_detection_sets("xshot_occurrence", tmp_path / "ctl.parquet", prior, control) == frozenset(
        {"gradientsports", "skillcorner"}
    )


# --- each xShot / xCross fit persists its out-of-fold table (gate B's and the attribution run's input) -------------


def test_oof_table_keys_rows_by_match_digest_and_ordinal():
    from scripts._study_shared import oof_from_units

    groups = np.array(["m1", "m1", "m2", "m1", "m2", "m2"])  # the extract rows' match labels, in extract order
    providers = np.array(["gradientsports"] * 3 + ["skillcorner"] * 3)
    units = {  # two folds of the arm "single" (arm rows = all six), held-out positions te and predictions p
        "single__0": {"te": np.array([0, 2]), "p": np.array([0.1, 0.2]), "y": np.array([0, 1])},
        "single__1": {"te": np.array([1, 3, 4, 5]), "p": np.array([0.3, 0.4, 0.5, 0.6]), "y": np.array([1, 0, 0, 1])},
    }
    oof = oof_from_units(units, groups=groups, providers=providers, arm_rows=lambda arm: np.arange(6))
    assert list(oof.columns) == ["arm", "fold", "match", "row", "provider", "y", "p"]
    assert len(oof) == 6 and oof["arm"].eq("single").all()
    m1 = oof[oof["match"] == oof.loc[oof["p"] == 0.1, "match"].iloc[0]]
    assert sorted(m1["row"]) == [0, 1, 2]  # the ordinal of each row within its match
    assert "m1" not in set(oof["match"])  # a digest, never the raw match id (in-job outputs carry digests)


# --- verify routes each instance by its role; adopt writes only a G fit -----------------------


def _inst(run_key, *, detection_off=(), control="", job="xshot_occurrence") -> Any:  # a stand-in for an Instance
    return SimpleNamespace(run_key=run_key, detection_off=detection_off, control=control, job=job, variant="default")


def test_roles():
    from scripts.hf_jobs import adopt as A

    g = _inst("c-x-public", control="c-x-public-off-gradientsports+skillcorner")
    ctl = _inst("c-x-public-off-gradientsports+skillcorner", detection_off=("gradientsports", "skillcorner"))
    att = _inst("c-x-public-off-gradientsports", detection_off=("gradientsports",))
    plain = _inst("c-wp-public", job="win_probability")
    roles = A.gate_roles([g, ctl, att, plain])
    assert roles == {g.run_key: "g", ctl.run_key: "control", att.run_key: "attribution", plain.run_key: ""}


def _artifact(root, inst_id, *, p, y, metrics):
    import io

    d = root / "artifacts" / inst_id.replace("/", "__")
    d.mkdir(parents=True)
    rows = pd.DataFrame({"arm": "public", "fold": 0, "match": [f"m{i % 3}" for i in range(len(p))]})
    rows = rows.assign(row=rows.groupby("match").cumcount(), provider="gradientsports", y=y, p=p)
    buf = io.BytesIO()
    rows.to_parquet(buf, index=False)
    (d / "cv_oof.parquet").write_bytes(buf.getvalue())
    (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return d


def test_verify_sends_the_g_fit_to_gate_b_against_its_control(tmp_path, monkeypatch):
    from scripts.hf_jobs import adopt as A

    monkeypatch.setattr(A, "_artifact_dir", lambda staging, inst_id: staging / "artifacts" / inst_id.replace("/", "__"))
    y = (np.arange(12) % 3 == 0).astype(int)
    g = _inst("g-rk", control="ctl-rk")
    _artifact(tmp_path, "g-rk/default", p=np.where(y == 1, 0.9, 0.1), y=y, metrics={"shipped_variant": "public"})
    _artifact(tmp_path, "ctl-rk/default", p=np.where(y == 1, 0.7, 0.3), y=y, metrics={"shipped_variant": "public"})
    spec = SimpleNamespace(
        name="xshot_occurrence", primary_metric="pr_auc", metric_direction="higher_better", delta=0.02,
        cv_metric="cv.pr_auc", cv_tolerance=None, certification_for=lambda arm: "public",
    )  # fmt: skip
    row = A.gate_b_certification(spec, g, tmp_path, {"shipped_variant": "public"})
    assert row["ok"] and row["basis"] == "gate_b"
    assert row["g"]["run_key"] == "g-rk" and row["control"]["run_key"] == "ctl-rk"
    assert set(row["r10"]) == {"g", "control"}  # reported for both fits, never gated
    worse = _inst("g2-rk", control="ctl-rk")
    _artifact(tmp_path, "g2-rk/default", p=np.where(y == 1, 0.2, 0.8), y=y, metrics={"shipped_variant": "public"})
    assert not A.gate_b_certification(spec, worse, tmp_path, {"shipped_variant": "public"})["ok"]


def test_verify_refuses_a_g_fit_whose_control_was_not_retrieved(tmp_path, monkeypatch):
    from scripts.hf_jobs import adopt as A

    monkeypatch.setattr(A, "_artifact_dir", lambda staging, inst_id: staging / "artifacts" / inst_id.replace("/", "__"))
    spec = SimpleNamespace(name="xshot_occurrence", certification_for=lambda arm: "public")
    row = A.gate_b_certification(spec, _inst("g-rk", control="missing-rk"), tmp_path, {})
    assert not row["ok"] and "missing-rk" in row["reason"]


def test_adopt_writes_only_a_g_fit():
    from scripts.hf_jobs import adopt as A

    assert A.adoptable({"role": "g"}) and A.adoptable({}) and A.adoptable({"role": ""})
    assert not A.adoptable({"role": "control"}) and not A.adoptable({"role": "attribution"})


def test_certify_refuses_eval_rows_of_another_set_before_the_head_to_head(tmp_path):
    # gate A in verify: a control whose rows carry another set than its bundles is refused in-process, even when a
    # head-to-head of its fresh bundle that passes is in the staging folder (owner ruling 24: the HF job's artifact)
    from scripts.hf_jobs import adopt as A
    from scripts.hf_jobs import headtohead as H
    from scripts.hf_jobs.registry import get
    from tests.scripts.hf_jobs.test_adopt import MAN, _cycle1_instance, _headtohead_artifact

    inst = _cycle1_instance("xshot_occurrence")
    fresh = tmp_path / inst.id
    fresh.mkdir(parents=True)
    (fresh / "metadata.json").write_text(json.dumps({"detection_off": ["gradientsports", "skillcorner"]}), "utf-8")
    H.write_eval_rows(_rows(), A._eval_rows_path(tmp_path, inst.id), {"extract": {"params": {"detection_off": ""}}})
    _headtohead_artifact(tmp_path, fresh, {"committed_pr_auc": 0.5, "fresh_pr_auc": 0.5})
    ref = MAN.artifacts["xshot_default"]
    res = A._certify(get("xshot_occurrence"), inst, ref, fresh, A._committed_metrics(ref, {}), {})
    assert not res["ok"] and "detection_off" in res["reason"]


# --- the real flow on a local store: retrieve, then verify a G fit and its control of one public arm ----------------


def _flow_world(tmp_path, *, control_rows_set: str):
    """tf46_refit's xShot public default G fit and its control, each with its own extract (and `_inputs.json`) and
    assemble output (bundle metadata, metrics, out-of-fold table) on a local store; retrieved into a staging dir."""
    import io

    from scripts._stages import FileSet, LocalStore, write_result
    from scripts.hf_jobs import adopt as A
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign("scripts/hf_jobs/campaigns/tf46_refit.toml")
    insts = Camp.instances(c, "abcdef1" + "0" * 33)
    g = next(i for i in insts if (i.job, i.tier, i.variant) == ("xshot_occurrence", "public", "default") and i.control)
    ctl = next(i for i in insts if i.run_key == g.control and i.variant == "default")
    store = LocalStore(tmp_path / "bucket")
    y = (np.arange(24) % 4 == 0).astype(int)
    for _member, tag, good, row_set, bundle_set in (
        (g, "g", 0.9, "", []),
        (ctl, "c", 0.6, control_rows_set, ["gradientsports", "skillcorner"]),
    ):
        store.write_bytes(f"extract/{tag}/_inputs.json", json.dumps({"params": {"detection_off": row_set}}).encode())
        write_result(store, f"extract/{tag}/_output", pd.DataFrame({"r": np.arange(24.0), "_y": y, "_group": "m"}))
        oof = pd.DataFrame({"arm": "public", "fold": 0, "match": "m", "row": np.arange(24), "provider": "skillcorner"})
        buf = io.BytesIO()
        oof.assign(y=y, p=np.where(y == 1, good, 1 - good)).to_parquet(buf, index=False)
        files = {
            "metadata.json": json.dumps({"detection_off": bundle_set}).encode(),
            "metrics.json": json.dumps({"shipped_variant": "public", "acceptance": {"ok": True}}).encode(),
            "cv_oof.parquet": buf.getvalue(),
        }
        write_result(store, f"assemble/{tag}/_output", FileSet(files))
    gens = {g.id: "g", ctl.id: "c"}

    def plan_fn(inst, *, bucket):
        tag = gens.get(inst.id)
        reduced = tag is not None
        return {
            "output": "assemble",
            "stages": [
                {"name": "extract", "generation": f"extract/{tag}", "reduced": reduced, "units": []},
                {"name": "assemble", "generation": f"assemble/{tag}", "reduced": reduced},
            ],
        }

    staging = tmp_path / "staging"
    A.retrieve(c, "abcdef1" + "0" * 33, staging=staging, plan_fn=plan_fn, store_fn=lambda _uri: store)
    return c, g, ctl, staging


def test_verify_sends_the_control_to_gate_a_and_the_g_fit_to_gate_b(tmp_path):
    from scripts.hf_jobs import adopt as A
    from scripts.hf_jobs import headtohead as H
    from tests.scripts.hf_jobs.test_adopt import _headtohead_artifact, _Run

    c, g, ctl, staging = _flow_world(tmp_path, control_rows_set="gradientsports,skillcorner")
    assert H.rows_detection_off(A._eval_rows_path(staging, ctl.id)) == frozenset({"gradientsports", "skillcorner"})
    # the control's head-to-head ran on HF after it (owner ruling 24): its artifact is in the staging folder
    _headtohead_artifact(staging, A._artifact_dir(staging, ctl.id), {"committed_pr_auc": 0.5, "fresh_pr_auc": 0.5})
    rep = A.verify(c, "abcdef1" + "0" * 33, staging=staging, run=_Run())
    rows = rep["instances"]
    assert rows[g.id]["role"] == "g" and rows[g.id]["certification"]["comparison"]["basis"] == "gate_b"
    assert rows[g.id]["certification"]["comparison"]["ok"]  # the G fit beats its control on the common rows
    assert rows[ctl.id]["role"] == "control" and "r25" in rows[ctl.id]
    assert "detection_off" not in str(rows[ctl.id]["certification"].get("comparison", {}).get("reason", ""))
    assert A.adoptable(rows[g.id]) and not A.adoptable(rows[ctl.id])


def test_verify_refuses_a_control_whose_rows_carry_another_set(tmp_path):
    from scripts.hf_jobs import adopt as A
    from tests.scripts.hf_jobs.test_adopt import _headtohead_artifact, _Run

    c, _g, ctl, staging = _flow_world(tmp_path, control_rows_set="")  # rows built with the G fit's set
    _headtohead_artifact(staging, A._artifact_dir(staging, ctl.id), {"committed_pr_auc": 0.5, "fresh_pr_auc": 0.5})
    rep = A.verify(c, "abcdef1" + "0" * 33, staging=staging, run=_Run())
    comparison = rep["instances"][ctl.id]["certification"]["comparison"]
    assert not comparison["ok"] and "detection_off" in comparison["reason"]
    assert not rep["instances"][ctl.id]["ok"]
