"""The xgboost-cpu compare (refit spec 5.7): every xgboost consumer, fitted under both job images, compared bitwise.

The release takes the ``xgboost-cpu`` image only on a bitwise verdict for every consumer; any difference keeps the
``xgboost`` image until the owner rules. Launches are never blocked by the compare.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

import pandas as pd
import pytest

from scripts.hf_jobs import campaign as C
from scripts.hf_jobs import image as I
from scripts.hf_jobs import xgb_image_compare as X

CAMPAIGN = pathlib.Path("scripts/hf_jobs/campaigns/xgb_image_compare.toml")


def _scan() -> set[str]:
    """Every .py file of scripts/ and silly_kicks/ (tracked or new) with an import statement of xgboost."""
    import ast

    argv = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "scripts", "silly_kicks"]
    files = subprocess.run(argv, capture_output=True, text=True, check=True).stdout.split()  # noqa: S603
    out = set()
    for rel in files:
        if not rel.endswith(".py"):
            continue
        for node in ast.walk(ast.parse(pathlib.Path(rel).read_bytes(), filename=rel)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(n == "xgboost" or n.startswith("xgboost.") for n in names):
                out.add(rel)
                break
    return out


def test_every_xgboost_importer_is_a_consumer_unit():
    scan = _scan()
    assert scan, "non-vacuous: the tree imports xgboost"
    covered = {f for c in X.CONSUMERS.values() for f in c.files}
    assert covered == scan, (sorted(scan - covered), sorted(covered - scan))
    jobs = {j.job for j in C.load_campaign(CAMPAIGN).jobs}
    assert {c.job for c in X.CONSUMERS.values()} <= jobs  # every consumer row runs in the compare campaign


@pytest.mark.usefixtures("commit2_datasets_mount_by_name")  # the xg pair mounts tracking_corpus
def test_compare_runs_each_unit_in_both_images():
    insts = C.instances(C.load_campaign(CAMPAIGN), "c" * 40)
    for name, consumer in X.CONSUMERS.items():
        images = sorted(i.image for i in insts if i.job == consumer.job)
        assert images == ["xgboost", "xgboost-cpu"], (name, images)
    assert len({i.run_key for i in insts}) == len(insts)  # the two images never share a store


def _store(root: pathlib.Path, files: dict[str, bytes]) -> X.LocalTree:
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return X.LocalTree(root)


def test_compare_is_bitwise(tmp_path):
    files = {
        "gen_study/s0.json": b'{"best": 0.123456789}',
        "gen_study/_output.json": b"{}",
        "gen_study/s0.ledger.json": b'{"t": 1}',
    }
    a = _store(tmp_path / "a", files)
    b = _store(tmp_path / "b", {**files, "gen_study/s0.ledger.json": b'{"t": 2}'})  # a ledger is not an output
    assert X.compare_generations(a, b, ["gen_study"]) == []
    flipped = _store(tmp_path / "c", {**files, "gen_study/s0.json": b'{"best": 0.123456788}'})
    assert X.compare_generations(a, flipped, ["gen_study"]) == ["gen_study/s0.json differs"]
    missing = _store(tmp_path / "d", {k: v for k, v in files.items() if k != "gen_study/s0.json"})
    assert X.compare_generations(a, missing, ["gen_study"]) == ["gen_study/s0.json only in the xgboost run"]


def test_a_failed_compare_keeps_xgboost(tmp_path):
    lock = "0123456789abcdef" + "e" * 48
    path = tmp_path / "image_verdict.json"
    X.write_verdict({"xshot_occurrence": [], "vaep_learners": ["gen_fit/vaep_learners.json differs"]}, lock, path=path)
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["verdict"] == "keep xgboost" and rec["lock_sha256"] == lock
    assert rec["consumers"]["vaep_learners"] == ["gen_fit/vaep_learners.json differs"]
    assert I.compare_verdict(lock, path=path) == "keep xgboost"
    X.write_verdict({"xshot_occurrence": [], "vaep_learners": []}, lock, path=path)
    assert I.compare_verdict(lock, path=path) == "bitwise"


def test_the_unit_consumers_are_the_ones_no_hf_trainer_runs():
    """A unit consumer is fitted by this module's pipeline; every other consumer is a trainer the campaign runs."""
    units = sorted(n for n, c in X.CONSUMERS.items() if c.job == "xgb_image_compare")
    assert units == sorted(X.PIPELINE.stage("fit").units(None))  # type: ignore[arg-type]
    assert units == ["calibration_objective", "vaep_learners", "xsuccess_feature_search"]


def test_a_check_driver_is_never_verified_or_adopted(tmp_path):
    """The compare is a check: `verify` reports it not ok, so `adopt` never writes from it."""
    from scripts.hf_jobs import adopt as A
    from scripts.hf_jobs.registry import DRIVERS

    assert DRIVERS["xgb_image_compare"].certification == "check"
    inst = C.Instance("xgb_image_compare", "check", "default", X.PIPELINE.module, (), (), "rk-xgboost")
    rp = tmp_path / f"{inst.id}.record.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text("{}", encoding="utf-8")
    row = A._verify_one(inst, 1, 1, commit="c" * 40, staging=tmp_path, man=None, observed={}, run=None)  # type: ignore[arg-type]
    assert row is not None and row["ok"] is False and "check" in row["certification"]["reason"]


# ---- the unit consumers' fits, on real inputs (born ready: the HF run is the first production run) ----------------


def _sb_matches(store, n: int):
    from scripts._driver_sources import LoadedMatch

    games = store["games"]
    out = []
    for gid in games["game_id"].iloc[:n]:
        home = games.loc[games["game_id"] == gid, "home_team_id"].iloc[0]
        actions = store[f"actions/game_{int(gid)}"].reset_index(drop=True)
        out.append(LoadedMatch("statsbomb", str(int(gid)), actions, None, home, None, None))
    return out


def test_the_extract_unit_builds_the_vaep_table_and_the_onball_rows(sb_worldcup_data):
    pytest.importorskip("xgboost")
    (lm,) = _sb_matches(sb_worldcup_data, 1)
    vaep, onball = X._vaep_work(lm, None), X._onball_work(lm, None)
    assert len(vaep) == len(lm.actions) and {"scores", "concedes", "game_id"} <= set(vaep.columns)
    assert len(onball) > 100 and "success" in onball.columns


def test_the_vaep_learner_and_feature_search_fits_are_deterministic(sb_worldcup_data):
    pytest.importorskip("xgboost")
    matches = _sb_matches(sb_worldcup_data, 3)
    vaep = X._concat_reduce({str(i): X._vaep_work(lm, None) for i, lm in enumerate(matches)}, None)
    onball = X._concat_reduce({str(i): X._onball_work(lm, None) for i, lm in enumerate(matches)}, None)
    first = X.fit_vaep_learners(vaep)
    assert first == X.fit_vaep_learners(vaep) and set(first["score"]) == {"scores", "concedes"}
    search = X.fit_xsuccess_feature_search(onball)
    assert search == X.fit_xsuccess_feature_search(onball) and search["logloss"] < 1.0


@pytest.mark.slow  # the objective's per-match enrichment (carriers, DAS) on a fixture match (ADR-023)
def test_the_calibration_fit_is_deterministic_on_a_fold():
    pytest.importorskip("xgboost")
    pytest.importorskip("ruthless")
    from tests.calibration.conftest import _single_match

    actions, frames, home = _single_match()
    twin = "twin-" + actions["game_id"].astype(str)  # the objective's provider CV needs two matches (two groups)
    second = (actions.assign(game_id=twin), frames.assign(game_id="twin-" + frames["game_id"].astype(str)), home)
    fold = {"skillcorner": [(actions, frames, home), second]}
    other = actions.assign(game_id="corpus-" + actions["game_id"].astype(str))
    corpus = pd.concat([actions, second[0], other], ignore_index=True)  # held matches are in it, excluded from xT
    first = X.fit_calibration_objective(fold, corpus)
    assert first == X.fit_calibration_objective(fold, corpus) and first["metrics"]


@pytest.mark.usefixtures("commit2_datasets_mount_by_name")  # the xg pair mounts tracking_corpus
def test_the_compare_pipeline_plans_on_its_campaign_args(tmp_path):
    from scripts._stages import LocalStore, build_parser, make_context, plan

    (inst,) = [
        i for i in C.instances(C.load_campaign(CAMPAIGN), "c" * 40) if i.job == X.UNIT_JOB and i.image == "xgboost"
    ]
    assert inst.module == X.PIPELINE.module and "--probe-dataset" in inst.args
    ns = build_parser(X.PIPELINE).parse_args([*inst.args, "--plan", "--store", str(tmp_path / "s")])
    params = {p.name: getattr(ns, p.name) for p in X.PIPELINE.params}
    assert params["probe_dataset"] == "tc3" and params["dataset"] == "sb_open"
    prov = {"commit": "t", "tree_state": "clean", "code_identity": "t"}
    ctx = make_context(X.PIPELINE, params, prov, store=LocalStore(tmp_path / "s"), data_root=None)
    out = plan(ctx)
    assert [s["name"] for s in out["stages"]] == ["refs", "vaep_rows", "onball_rows", "fit"]
    fit = next(s for s in out["stages"] if s["name"] == "fit")
    assert fit["units"] == list(X.UNIT_CONSUMERS) and fit["ready"] is False  # it waits for the extract


@pytest.mark.slow  # the compare pipeline end to end on toy stages: open data and a tracking stage (ADR-023)
def test_the_compare_pipeline_runs_on_toy_stages(tmp_path, capsys):
    from scripts._stages import main
    from scripts._toy_corpora import TOY_PARAMS, build_toy_for

    pytest.importorskip("xgboost")
    pytest.importorskip("ruthless")
    pytest.importorskip("statsbombpy")  # the refs stage reads the open data through it (the `hfjobs` group only)
    data = build_toy_for("scripts.train_xsuccess", tmp_path / "data")
    build_toy_for("scripts.train_ghost_gk", tmp_path / "data")
    args = [*TOY_PARAMS["scripts.train_xsuccess"], "--probe-dataset", "toygk", "--calibration-per-provider", "2"]
    argv = [*args, "--store", str(tmp_path / "s"), "--data-root", str(data), "--allow-dirty"]
    assert main(X.PIPELINE, [*argv, "--run-all", "--workers", "1"]) == 0
    capsys.readouterr()
    assert main(X.PIPELINE, [*argv, "--plan"]) == 0  # the run's own provenance, so its own generations
    fit = next(s for s in json.loads(capsys.readouterr().out)["stages"] if s["name"] == "fit")
    assert fit["reduced"] and fit["done"] == len(X.UNIT_CONSUMERS)
