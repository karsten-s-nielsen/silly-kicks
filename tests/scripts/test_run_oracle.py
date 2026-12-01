"""The oracle runner (refit spec 9): the old and the new implementation of an optimization, run on every unit of the
oracle's input, compared bitwise; one row per unit (equal, or the first differing column and row).
"""

from __future__ import annotations

import ast
import importlib
import pathlib
from typing import cast

import numpy as np
import pandas as pd
import pytest

from scripts.oracles import compare as K
from scripts.oracles import registry as R
from scripts.oracles import tracking_families as TF

_REFERENCE = pathlib.Path("tests/oracles/_reference")

#: The references a test-side oracle proves, not a `run_oracle` job: each one -> the module that imports it and runs
#: the compare. The coordination references follow the Group E projection spec (section 6): the toy oracle runs in CI,
#: the production-scale compare over the stores of a finished run (owner ruling 55). Asserted exactly below.
_TEST_SIDE = {
    "coordination_d1_reducers": "tests/oracles/_coordination_production.py",
    "coordination_read_concat_categorical": "tests/scripts/test_coordination_reduce_categorical_identity.py",
}


def test_every_oracle_is_registered():
    refs = {p.stem for p in _REFERENCE.glob("*.py") if p.stem != "__init__"} if _REFERENCE.is_dir() else set()
    assert refs - set(_TEST_SIDE) <= set(R.ORACLES), sorted(refs - set(_TEST_SIDE) - set(R.ORACLES))
    for name, spec in R.ORACLES.items():  # each entry names a reference that exists and a new implementation
        assert spec.name == name
        assert R.resolve(spec.new) is not None
        assert spec.entry is not None or R.resolve(spec.old) is not None  # else `old` is a commit


def _imported_references(path: pathlib.Path) -> set[str]:
    """The oracle reference modules (``tests.oracles._reference.<name>``) that the module at ``path`` imports."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "tests.oracles._reference":
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("tests.oracles._reference."):
            names.add(cast(str, node.module).rsplit(".", 1)[1])
        elif isinstance(node, ast.Import):
            names |= {a.name.rsplit(".", 1)[1] for a in node.names if a.name.startswith("tests.oracles._reference.")}
    return names


def test_the_test_side_references_are_imported_by_their_oracle():
    refs = {p.stem for p in _REFERENCE.glob("*.py") if p.stem != "__init__"}
    assert set(_TEST_SIDE) <= refs, sorted(set(_TEST_SIDE) - refs)  # each names a reference that exists
    assert not set(_TEST_SIDE) & set(R.ORACLES)  # a reference is proven one way: a job or a test-side oracle
    for name, module in _TEST_SIDE.items():
        assert name in _imported_references(pathlib.Path(module)), (name, module)


def test_the_reference_scan_reads_every_import_form(tmp_path):
    module = tmp_path / "m.py"
    module.write_text(
        "from tests.oracles._reference import a as ref, b\n"
        "from tests.oracles._reference.c import f\n"
        "import tests.oracles._reference.d\n"
        "from tests.oracles import compare\n",
        encoding="utf-8",
    )
    assert _imported_references(module) == {"a", "b", "c", "d"}


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"x": [0.1, 0.2, np.nan, 0.4], "id": pd.array([1, 2, None, 4], dtype="Int64"), "s": ["a", "b", "c", "d"]}
    )


def test_runner_passes_on_equal_output():
    assert K.first_difference(_frame(), _frame()) is None
    assert K.first_difference((_frame(), np.arange(3.0)), (_frame(), np.arange(3.0))) is None
    assert K.first_difference({"a": 1.5}, {"a": 1.5}) is None


def test_runner_reports_the_first_difference():
    other = _frame()
    other.loc[3, "x"] = 0.4000000000000001  # one ulp
    assert K.first_difference(_frame(), other) == "column 'x' row 3: 0.4 != 0.4000000000000001"
    assert K.first_difference(_frame(), _frame().astype({"x": "float32"})) == "column 'x' dtype float64 != float32"
    assert K.first_difference(_frame(), _frame()[["x", "s", "id"]]) == "columns ['x', 'id', 's'] != ['x', 's', 'id']"
    assert K.first_difference(_frame(), _frame().iloc[:3]) == "length 4 != 3"
    assert K.first_difference(_frame(), _frame().set_axis([0, 1, 2, 9])) == "index row 3: 3 != 9"
    na = _frame()
    na.loc[0, "id"] = pd.NA
    assert K.first_difference(_frame(), na) == "column 'id' row 0: 1 != <NA>"
    assert K.first_difference(np.array([1.0, 2.0]), np.array([1.0, 3.0])) == "row 1: 2.0 != 3.0"
    assert K.first_difference({"a": 1.5}, {"a": 2.5}) == "key 'a': 1.5 != 2.5"


def test_the_unit_work_compares_the_two_implementations(monkeypatch):
    from scripts.oracles import run_oracle as O

    spec = R.OracleSpec(
        name="toy",
        old="tests.scripts.test_run_oracle:_old",
        new="tests.scripts.test_run_oracle:_new",
        refs="tests.scripts.test_run_oracle:_refs",
        load="tests.scripts.test_run_oracle:_load",
    )
    monkeypatch.setitem(R.ORACLES, "toy", spec)
    ctx = type("Ctx", (), {"params": {"oracle": "toy"}})()
    assert O._unit_work(_load("u0", ctx), ctx).to_dict("records") == [
        {"unit": "u0", "equal": True, "first_difference": None}
    ]
    (row,) = O._unit_work(_load("u1", ctx), ctx).to_dict("records")
    assert row["equal"] is False and row["first_difference"] == "column 'x' row 1: 0.2 != 0.25"


def _refs(ctx):
    return ["u0", "u1"]


def _load(ref, ctx):
    return ref, _frame()


def _old(unit, frame):
    return frame


def _new(unit, frame):
    return frame.assign(x=[0.1, 0.25, np.nan, 0.4]) if unit == "u1" else frame


def test_runner_is_a_registered_pipeline(tmp_path, monkeypatch):
    from scripts._stages import LocalStore, build_parser, make_context, plan
    from scripts.hf_jobs.registry import DRIVERS
    from scripts.oracles import run_oracle as O

    O.PIPELINE.validate()
    assert O.PIPELINE.module == "scripts.oracles.run_oracle"
    assert any(d.module == O.PIPELINE.module for d in DRIVERS.values())
    toy = R.OracleSpec("toy", *(f"tests.scripts.test_run_oracle:{f}" for f in ("_old", "_new", "_refs", "_load")))
    monkeypatch.setitem(R.ORACLES, "toy", toy)
    ns = build_parser(O.PIPELINE).parse_args(
        ["--oracle", "toy", "--dataset", "tc3", "--plan", "--store", str(tmp_path)]
    )
    params = {p.name: getattr(ns, p.name) for p in O.PIPELINE.params}
    prov = {"commit": "t", "tree_state": "clean", "code_identity": "t"}
    out = plan(make_context(O.PIPELINE, params, prov, store=LocalStore(tmp_path), data_root=None))
    assert [(s["name"], s["units"]) for s in out["stages"]] == [("compare", ["u0", "u1"])]
    importlib.import_module(O.PIPELINE.module)


def test_an_unknown_oracle_is_refused():
    with pytest.raises(KeyError, match="no oracle"):
        R.spec("not-an-oracle")


@pytest.mark.slow  # the per-frame reference on a toy stage (ADR-023)
def test_the_ghost_gk_oracle_runs_on_the_toy_stage(tmp_path):
    """The production entry end to end: the runner over the ghost-GK trainer's toy stage, every unit equal."""
    import json

    from scripts._stages import main
    from scripts._toy_corpora import TOY_PARAMS, build_toy_for
    from scripts.oracles import run_oracle as O

    data = build_toy_for("scripts.train_ghost_gk", tmp_path / "data")
    args = list(TOY_PARAMS["scripts.train_ghost_gk"])
    dataset = args[args.index("--dataset") + 1]
    store, out = tmp_path / "s", tmp_path / "out"
    argv = ["--oracle", "ghost_gk_features", "--dataset", dataset, "--store", str(store), "--data-root", str(data)]
    assert main(O.PIPELINE, [*argv, "--run-all", "--workers", "1", "--allow-dirty", "--out", str(out)]) == 0
    result = json.loads((out / "oracle.json").read_text(encoding="utf-8"))
    assert result["n_units"] > 0 and result["n_equal"] == result["n_units"] and result["differences"] == []


@pytest.mark.parametrize("name", sorted(TF.FAMILY_ORACLES))
def test_family_oracle_sides_agree_on_a_fixture_game(name):
    from tests.oracles._family_run import provider_inputs

    games = [provider_inputs("skillcorner")]
    old = getattr(TF, f"old_{name}")("unit", games)
    new = getattr(TF, f"new_{name}")("unit", games)
    assert K.first_difference(old, new) is None
    assert [set(status.values()) for _enriched, status in new] == [{"ran"}]


@pytest.mark.parametrize("name", sorted(TF.FAMILY_ORACLES))
def test_family_oracle_old_side_runs_with_its_references(name, monkeypatch):
    from types import SimpleNamespace

    families, patches = TF.FAMILY_ORACLES[name]
    seen = {}

    def fake_run(actions, frames, **kw):
        assert tuple(kw["families"]) == families
        for target, attribute, _ref in patches:
            seen[(target, attribute)] = getattr(TF._resolve(target), attribute)
        return actions, SimpleNamespace(family_status={f: "ran" for f in families})

    monkeypatch.setattr("silly_kicks.tracking._run_features.run_tracking_features", fake_run)
    before = {(t, a): getattr(TF._resolve(t), a) for t, a, _r in patches}
    TF._run(name, [(pd.DataFrame(), pd.DataFrame())], reference=True)
    for target, attribute, ref in patches:
        expected = {} if ref == "builtins:dict" else TF._resolve(ref)
        got = seen[(target, attribute)]
        assert got == expected if isinstance(expected, dict) else got is expected, (target, attribute)
        assert getattr(TF._resolve(target), attribute) is before[(target, attribute)]  # restored


def test_the_dfl_positions_oracle_runs_on_a_pining_shaped_folder(tmp_path):
    import shutil
    from types import SimpleNamespace

    from scripts.oracles import dfl_positions as D

    fix = pathlib.Path("tests/datasets/sportec/idsse_slice")
    folder = tmp_path / "idsse" / "DFL-MAT-J03WMX"
    folder.mkdir(parents=True)
    shutil.copy(fix / "positions.xml", folder / "idsse_DFL-MAT-J03WMX_tracking.xml")
    shutil.copy(fix / "info.xml", folder / "idsse_DFL-MAT-J03WMX_metadata.xml")
    (tmp_path / "idsse" / "not-a-match").mkdir()  # a folder without the two files is not a unit
    ctx = SimpleNamespace(data_root=tmp_path, params={"dataset": "idsse"})
    assert D.refs(ctx) == ["DFL-MAT-J03WMX"]
    unit, *args = D.load("DFL-MAT-J03WMX", ctx)
    assert args[2] == "J03WMX"
    assert K.first_difference(D.old(unit, *args), D.new(unit, *args)) is None


def test_the_receiver_extract_oracle_sides_agree_on_fixture_games():
    from scripts.oracles import receiver_extract as RE
    from tests.oracles._family_run import provider_inputs
    from tests.scripts.test_train_receiver_model import _gs_match

    _p, _g, actions, frames, _home = cast(tuple, _gs_match(1))
    games = [(actions, frames), provider_inputs("skillcorner")]
    new = RE.new("unit", games)
    assert K.first_difference(RE.old("unit", games), new) is None
    assert len(new) == 2 and sum(len(rows) for _labels, by_key in new for rows in by_key.values()) > 0


def test_the_chronological_strength_oracle_units_are_releases_and_sides_agree(monkeypatch):
    import scripts._sb_open_data as sbod
    from scripts.oracles import chronological_strength as CS
    from tests.scripts.test_train_win_probability import _synthetic_corpus

    monkeypatch.setattr(sbod, "assert_statsbomb_open_data_mode", lambda: None)
    monkeypatch.setattr(sbod, "all_open_competitions", lambda: [(43, 106), (11, 90)])
    assert CS.refs(None) == ["11-90", "43-106"]
    pooled = _synthetic_corpus(9)
    new = CS.new("43-106", pooled)
    assert K.first_difference(CS.old("43-106", pooled), new) is None and len(new) == 18
    assert CS.old("11-90", None) == CS.new("11-90", None) == {}


def _git(*args, cwd):
    import subprocess

    # a fixed git command on a test-made folder
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603, S607


def _old_and_new_repos(tmp_path):
    """An 'origin' holding a commit whose package says 'old', and a clone whose working copy says 'new'."""
    origin = tmp_path / "origin"
    (origin / "oldpkg").mkdir(parents=True)
    _git("init", "--quiet", cwd=origin)
    (origin / "oldpkg" / "__init__.py").write_text(
        "import pandas as pd\n\ndef side(df):\n    return df.assign(side='old')\n", encoding="utf-8"
    )
    _git("add", ".", cwd=origin)
    _git("-c", "user.email=o@o", "-c", "user.name=o", "commit", "--quiet", "-m", "old", cwd=origin)
    commit = _git("rev-parse", "HEAD", cwd=origin)
    work = tmp_path / "work"
    _git("clone", "--quiet", str(origin), str(work), cwd=tmp_path)
    (work / "oldpkg" / "__init__.py").write_text("raise ImportError('the new tree must not be imported')\n", "utf-8")
    return origin, work, commit


def test_old_checkout_is_outside_the_tree(tmp_path):
    from scripts._old_checkout import checkout_outside

    _origin, work, commit = _old_and_new_repos(tmp_path)
    with pytest.raises(ValueError, match="inside the working tree"):
        checkout_outside(commit, work / "sub", repo=work)
    dest = checkout_outside(commit, tmp_path / "outside", repo=work)
    assert work not in dest.parents and (dest / "oldpkg" / "__init__.py").read_text(encoding="utf-8").count("'old'")


def test_old_side_runs_the_whole_old_checkout_in_its_own_process(tmp_path, monkeypatch):
    import os

    from scripts._old_checkout import checkout_outside, run_old_side

    _origin, work, commit = _old_and_new_repos(tmp_path)
    monkeypatch.syspath_prepend(str(work))  # the new tree's package is importable in THIS process
    dest = checkout_outside(commit, tmp_path / "outside", repo=work)
    pd.DataFrame({"x": [1.5, 2.5]}).to_parquet(tmp_path / "in.parquet")
    info = run_old_side(dest, "oldpkg.side", [tmp_path / "in.parquet"], tmp_path / "out.parquet")
    assert info["pid"] != os.getpid()
    assert pathlib.Path(info["module_file"]).resolve().is_relative_to(dest.resolve())
    assert pd.read_parquet(tmp_path / "out.parquet")["side"].tolist() == ["old", "old"]


def test_an_old_program_runs_in_the_checkout_in_its_own_process(tmp_path, monkeypatch):
    """A fixed program (not one entry function) runs against the old checkout, e.g. the v1 composition
    of the GK-distribution geometry."""
    from scripts._old_checkout import checkout_outside, run_old_program

    _origin, work, commit = _old_and_new_repos(tmp_path)
    monkeypatch.syspath_prepend(str(work))
    dest = checkout_outside(commit, tmp_path / "outside", repo=work)
    program = "import json, sys, oldpkg; print(json.dumps({'arg': json.loads(sys.argv[1]), 'file': oldpkg.__file__}))"
    info = run_old_program(dest, program, {"k": 1})
    assert info["arg"] == {"k": 1}
    assert pathlib.Path(info["file"]).resolve().is_relative_to(dest.resolve())
    with pytest.raises(RuntimeError, match="failed"):
        run_old_program(dest, "raise SystemExit(3)", {})


def test_unreachable_old_commit_stops_the_run(tmp_path):
    from scripts._old_checkout import OldCommitUnreachableError, checkout_outside

    _origin, work, _commit = _old_and_new_repos(tmp_path)
    with pytest.raises(OldCommitUnreachableError, match="owner decides"):
        checkout_outside("0" * 40, tmp_path / "outside", repo=work)


def test_the_action_time_oracle_runs_its_old_side_from_a_checkout(tmp_path, monkeypatch):
    from scripts.oracles import run_oracle

    spec = R.spec("action_time")
    assert spec.old == "d6bb375b" and spec.entry == "silly_kicks.tracking.sync_action_times"
    seen = {}

    def fake_old_side(checkout, entry, inputs, output, kwargs=None):
        seen.update(checkout=checkout, entry=entry, n_inputs=len(inputs))
        pd.read_parquet(inputs[0]).to_parquet(output)
        return {"pid": -1, "module_file": str(checkout)}

    monkeypatch.setattr(run_oracle, "_old_checkout_dir", lambda commit: tmp_path / f"old-{commit}")
    monkeypatch.setattr(run_oracle, "run_old_side", fake_old_side)
    monkeypatch.setattr("scripts.oracles.action_time.new", lambda unit, actions, frames: actions)
    from types import SimpleNamespace

    ctx = SimpleNamespace(params={"oracle": "action_time", "old_checkout": "d6bb375b"})
    frame = pd.DataFrame({"a": [1, 2]})
    row = run_oracle._unit_work(("u1", frame, frame), ctx)
    assert bool(row["equal"].iloc[0]) and seen["entry"] == spec.entry and seen["n_inputs"] == 2
    with pytest.raises(ValueError, match="pass --old-checkout d6bb375b"):
        run_oracle._unit_work(
            ("u1", frame, frame), SimpleNamespace(params={"oracle": "action_time", "old_checkout": None})
        )
    in_tree = SimpleNamespace(params={"oracle": "obso_reuse", "old_checkout": "d6bb375b"})
    with pytest.raises(ValueError, match="has no old checkout"):
        run_oracle._unit_work(("u1", frame, frame), in_tree)


def test_the_h15_oracle_binds_the_reference_where_sync_action_times_calls_it(monkeypatch):
    from scripts.oracles import h15_elastic as H
    from silly_kicks.tracking import _action_time
    from tests.oracles._reference.elastic_sync import align_events_to_frames as reference

    seen = []

    def fake_sync(actions, frames):
        seen.append(_action_time.align_events_to_frames)
        return actions

    monkeypatch.setattr("silly_kicks.tracking.sync_action_times", fake_sync)
    frame = pd.DataFrame({"a": [1]})
    H.old("u", frame, frame)
    H.new("u", frame, frame)
    assert seen[0] is reference and seen[1] is not reference
    assert _action_time.align_events_to_frames is not reference  # restored


def test_the_kalman_oracle_loads_raw_frames_and_compares_both_methods(monkeypatch):
    import scripts._loader_pining as lp
    import scripts._raw_build as rb
    from scripts.oracles import kalman_ca as KC
    from tests.tracking._provider_inputs import load_provider_frames

    raw = load_provider_frames("skillcorner")
    seen = {}

    def fake_refs(*, providers, match_ids):
        seen["asked"] = (providers, match_ids)
        return ["ref"]

    def fake_load(match_ref, *, events_only):
        # bypassed: the frames come back as they are. The builders call `_preprocess` from their own module
        # (`scripts._raw_build`), so that is the name the oracle replaces.
        seen["preprocess"] = rb._preprocess(raw, with_velocity=True)
        return SimpleNamespace(frames=raw)

    from types import SimpleNamespace

    monkeypatch.setattr(lp, "list_match_refs", fake_refs)
    monkeypatch.setattr(lp, "load_match", fake_load)
    unit, frames = KC.load("skillcorner__1021404", None)
    assert seen["asked"] == (["skillcorner"], {"skillcorner": ["1021404"]}) and seen["preprocess"] is raw
    new = KC.new(unit, frames)
    assert sorted(new) == ["kalman", "savgol"]
    assert K.first_difference(KC.old(unit, frames), new) is None
