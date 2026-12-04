"""`scripts/measure_platform_probe.py`: the feature-contract fingerprint of THIS platform, and the join of two legs.

Refit 4.144.0 (group F): its HF leg is an ADR-128 pipeline (one unit, ``leg.json``); the DGX and Mac
legs run the same pipeline locally, and ``--compare A B --out DIR`` stays the local join of two leg files."""

from __future__ import annotations

import copy
import json

import pytest

from scripts import measure_platform_probe as P


@pytest.fixture(scope="module")
def leg() -> dict:
    return P.measure_leg(prov={"commit": "a" * 40, "dirty": False})


def test_a_leg_carries_every_bundled_contract_and_its_platform(leg):
    assert set(leg["blocks"]) == {"ghost_gk", "xshot", "xcross"}
    assert leg["n_features_total"] == sum(b["n_features"] for b in leg["blocks"].values()) > 0
    assert leg["blocks"]["xcross"]["quantized_features"] == ["space_controlled", "box_off_def_ratio"]
    assert {"machine", "system", "python", "numpy"} <= set(leg["platform"])
    assert (leg["run_commit"], leg["run_tree_dirty"]) == ("a" * 40, False)


def test_two_identical_legs_compare_clean(leg):
    m = P.compare(leg, copy.deepcopy(leg))
    assert m["status"] == "ok" and m["max_abs_delta_overall"] == 0.0 and not m["refusals"]


def test_a_moved_fingerprint_is_measured_both_sides_of_the_tolerance(leg):
    from silly_kicks.tracking._feature_contract import _CONTRACT_ATOL

    within, beyond = copy.deepcopy(leg), copy.deepcopy(leg)
    within["blocks"]["xshot"]["fingerprint"][0] += _CONTRACT_ATOL / 2
    beyond["blocks"]["xshot"]["fingerprint"][0] += _CONTRACT_ATOL * 2
    assert P.compare(leg, within)["status"] == "ok"
    m = P.compare(leg, beyond)
    assert m["status"] == "exceeds_atol" and m["per_model"]["xshot"]["n_features_moved"] == 1


@pytest.mark.parametrize(
    "edit",
    [
        lambda b: b.update(run_commit="b" * 40),  # code, not platform
        lambda b: b.update(run_tree_dirty=True),
        lambda b: b["blocks"]["ghost_gk"].update(probe_sha256="x"),
    ],
)
def test_a_pair_that_could_differ_by_code_is_refused(leg, edit):
    other = copy.deepcopy(leg)
    edit(other)
    m = P.compare(leg, other)
    assert m["status"] == "refused" and m["refusals"]


def test_the_pipeline_writes_the_leg(tmp_path):
    from tests.scripts._stage_harness import export, run_in_process

    ctx = run_in_process(P.PIPELINE, [], store=tmp_path / "store", data_root=tmp_path)
    out = export(ctx, tmp_path / "out")
    assert [f.name for f in out.iterdir()] == ["leg.json"]
    leg = json.loads((out / "leg.json").read_text(encoding="utf-8"))
    assert set(leg["blocks"]) == {"ghost_gk", "xshot", "xcross"} and leg["run_commit"]


def test_compare_joins_two_leg_files_locally(tmp_path, leg):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(leg), encoding="utf-8")
    b.write_text(json.dumps(leg), encoding="utf-8")
    assert P.compare_main(["--compare", str(a), str(b), "--out", str(tmp_path / "cmp")]) == 0
    assert json.loads((tmp_path / "cmp" / "metrics.json").read_text(encoding="utf-8"))["status"] == "ok"
    bad = copy.deepcopy(leg)
    bad["run_commit"] = "b" * 40
    b.write_text(json.dumps(bad), encoding="utf-8")
    assert P.compare_main(["--compare", str(a), str(b), "--out", str(tmp_path / "cmp2")]) == 1
