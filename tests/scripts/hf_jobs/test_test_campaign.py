"""The data-test campaign (refit 4.144.0; owner rulings 66 and 72): the test modules that hold a
test CI never runs, run on HF with the staged datasets mounted.

CI deselects ``e2e`` in every leg, so the population is every test module that holds an e2e-MARKED test (the marker
read from the code's AST, never from its text), derived here and asserted exactly. Each module's recorded data sources
are asserted against its own code. A unit runs the module's e2e tests by its file path; ``pass`` needs at least one e2e
test run and passed; the report names pass, fail, skipped (with each skip reason) or "cannot run", then the P2 list."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import cast

import pytest

from scripts._stages import RunContext
from scripts.hf_jobs import test_campaign as tc

#: The marker's text, joined here so that this module does not hold it.
_E2E = "mark." + "e2e"
_HEAD = "import pytest\n\n\n"
_PLAIN = "def test_plain():\n    assert 1 == 1\n\n\n"
_E2E_PASS = _HEAD + f"@pytest.{_E2E}\ndef test_a():\n    assert 1 == 1\n\n\n@pytest.{_E2E}\ndef test_b():\n    pass\n"
_E2E_FAIL = (
    _HEAD + f"@pytest.{_E2E}\ndef test_ok():\n    pass\n\n\n@pytest.{_E2E}\ndef test_bad():\n    assert 1 == 2\n"
)
_E2E_SKIP_TEST = f'@pytest.{_E2E}\ndef test_needs_data():\n    pytest.skip("its data is not here")\n'
_E2E_SKIP = _HEAD + _E2E_SKIP_TEST
#: A mixed module: plain tests that CI runs pass, the module's one data test skips.
_MIXED = _HEAD + _PLAIN + _E2E_SKIP_TEST


def _marked(tree: ast.Module) -> bool:
    """The module holds an e2e-marked test: the marker on a test function or class, or in ``pytestmark``."""

    def e2e(node: ast.AST) -> bool:
        return re.search(r"\bmark\.e2e\b", ast.unparse(node)) is not None

    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and any(map(e2e, n.decorator_list)):
            return True
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "pytestmark" for x in n.targets):
            if e2e(n.value):
                return True
    return False


def _e2e_modules() -> list[str]:
    return [p.as_posix() for p in sorted(Path("tests").rglob("test_*.py")) if _marked(ast.parse(p.read_text("utf-8")))]


def test_campaign_lists_the_e2e_marked_modules_exactly():
    """Owner rulings 66 and 72: the modules holding an e2e-MARKED test are 42 (ruling 66's 44 was a text count: three
    modules only name the marker in a docstring), minus the full-corpus oracle and the 5 Databricks modules = 36."""
    derived = _e2e_modules()
    assert len(derived) == 42
    assert set(tc.NOT_AN_HF_TEST) <= set(derived)  # each exception is an e2e module of the tree
    assert sorted(tc.DATA_TEST_MODULES) == sorted(set(derived) - set(tc.NOT_AN_HF_TEST))
    assert len(tc.DATA_TEST_MODULES) == 36 and len(tc.NOT_AN_HF_TEST) == 6
    databricks = [m for m, why in tc.NOT_AN_HF_TEST.items() if "Databricks" in why]
    assert len(databricks) == 5
    for m in databricks:  # each left out for a reason its code shows
        assert re.search(r"databricks", Path(m).read_text(encoding="utf-8"), re.I), m
    for docstring_only in ("tests/tracking/test_gk_influence_e2e.py", "tests/tracking/test_player_influence_e2e.py"):
        assert docstring_only not in derived and _E2E in Path(docstring_only).read_text(encoding="utf-8")


#: What a data test's code shows about its source (owner ruling 72): a network read of public data, a local folder or
#: flag the owner sets, a pining DATA call (the token, a download, a listing, a load; not a reuse of a builder).
_PUBLIC = re.compile(
    r"from statsbombpy import sb|statsbombpy\.sb|\bsb\.(events|matches|competitions|lineups|frames)\("
    r"|load_open_data|hf_hub_download|fetch_open_360|_sb_open_data"
)
_LOCAL = re.compile(r"TF23_PARITY_DATA|SKILLCORNER_SAMPLE|SK_LAYER3_|skillcorner_sample")
_PINING = re.compile(
    r"PINING_FOR_THE_DATA_TOKEN|_download_to_temp|_list_matches|_resolve_token|\bload_matches\(|\bload_match\("
    r"|list_match_refs|load_statsbomb_matches|_gs_frame_rows"
)


def _data_code(path: Path) -> tuple[str, list[str]]:
    """A module's data-test code: without docstrings, and without the tests that are no data test (a test function or
    class without the e2e marker, when ``pytestmark`` does not mark the whole module); and the ``tests`` modules it
    imports (the seam apart)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    whole = any(
        isinstance(n, ast.Assign)
        and any(isinstance(x, ast.Name) and x.id == "pytestmark" for x in n.targets)
        and _E2E in ast.unparse(n.value)
        for n in tree.body
    )
    if not whole:
        tree.body = [
            n
            for n in tree.body
            if not (
                isinstance(n, (ast.FunctionDef, ast.ClassDef))
                and n.name.lower().startswith("test")
                and not any(_E2E in ast.unparse(d) for d in n.decorator_list)
            )
        ]
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("tests.") and node.module != "tests._staged_source":
                imports.append(node.module)
            if node.module == "tests":
                imports += [f"tests.{a.name}" for a in node.names if a.name != "_staged_source"]
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            if isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                body[0] = ast.Pass()
    return ast.unparse(tree), imports


def _evidence(module: str) -> set[str]:
    """The data sources a module's data-test code shows (owner ruling 72); none of them is committed fixtures only."""
    code, imports = _data_code(Path(module))
    for imp in imports:
        p = Path(*imp.split(".")).with_suffix(".py")
        if p.is_file():
            code += "\n" + _data_code(p)[0]
    found = set()
    if "_staged_source" in code or "SILLY_KICKS_STAGED_DATA_ROOT" in code:
        found.add(tc.STAGED)
    if _PUBLIC.search(code):
        found.add(tc.PUBLIC)
    if _LOCAL.search(code):
        found.add(tc.LOCAL)
    if tc.STAGED not in found and _PINING.search(code):
        found.add(tc.PINING_RAW)
    return found or {tc.FIXTURES}


@pytest.mark.parametrize("module", sorted(tc.DATA_SOURCES))
def test_each_recorded_data_source_is_what_the_module_reads(module):
    assert set(tc.DATA_SOURCES[module]) == _evidence(module), module
    assert set(tc.DATA_SOURCES[module]) <= set(tc.SOURCE_CLASSES)


def _staged_rosters() -> dict[str, set[str]]:
    """What the staged datasets the job mounts hold, by provider: the rosters they are staged from."""
    from tests import _staged_source as seam

    held: dict[str, set[str]] = {}
    for name in (seam.TRACKING, seam.RAW, seam.SB360):
        roster = json.loads(Path(f"scripts/hf_jobs/roster_files/{name}.json").read_text(encoding="utf-8"))
        for provider, games in roster.items():
            held.setdefault(provider, set()).update(map(str, games))
    return held


def test_the_p2_list_is_the_modules_that_cannot_read_a_staged_dataset():
    """Owner rulings 72 and 79: the modules with only pining_raw / local sources go to the owner as the P2 list, each
    with its reason, checked against the staged rosters -- a module whose data a staged dataset holds reads it through
    the seam, unless the pining loader itself is its subject (the staged corpus is that loader's output). Owner rulings
    90-91: the two loader tests stay (the DGX round of the release checks runs them with the pining token); the
    layer-3 arms e2e reads the seam."""
    assert list(tc.P2_LIST) == [m for m in tc.DATA_TEST_MODULES if set(tc.DATA_SOURCES[m]) <= {tc.PINING_RAW, tc.LOCAL}]
    assert sorted(tc.P2_LIST) == sorted(tc.P2_REASONS) and len(tc.P2_LIST) == 2
    assert set(tc.P2_REASON_TEXT) == {tc.LOADER_UNDER_TEST, tc.NOT_STAGED}
    assert not set(tc.P2_LIST) & {m for m, s in tc.DATA_SOURCES.items() if tc.STAGED in s}
    held = _staged_rosters()
    assert held["skillcorner"] and held["gradientsports"] and held["statsbomb"]  # non-vacuous rosters
    for module, (reason, reads) in tc.P2_REASONS.items():
        code = Path(module).read_text(encoding="utf-8")
        assert all(mid is None or mid in code for _p, mid in reads), module  # the record names what the code reads
        staged = [(p, mid) for p, mid in reads if (held.get(p) if mid is None else mid in held.get(p, set()))]
        if reason == tc.LOADER_UNDER_TEST:
            assert tc.PINING_RAW in tc.DATA_SOURCES[module] and "_loader_pining" in code, module
        else:
            assert reason == tc.NOT_STAGED and reads and not staged, (module, staged)


def test_the_job_mounts_the_datasets_the_seam_reads():
    """The campaign mounts the four datasets under the names the test-side seam and the goalmouth pipeline read."""
    from scripts._toml import load_toml
    from tests import _staged_source as S

    (job,) = load_toml(Path("scripts/hf_jobs/campaigns/data_tests.toml"))["jobs"]
    assert job["job"] == "data_tests"
    assert (job["dataset"], job["probe_dataset"], job["pool_dataset"]) == (S.TRACKING, "sb_open", S.RAW)
    assert job["mounts"] == [S.SB360]
    assert S.ROOT_ENV == tc.STAGED_ROOT_ENV
    params = {p.name: p.default for p in tc.PIPELINE.params}
    assert params["sb360_dataset"] == S.SB360


def test_one_unit_per_module():
    stage = tc.PIPELINE.stage("tests")
    keys = stage.units(cast("RunContext", None))  # the unit list reads no context
    assert len(keys) == len(tc.DATA_TEST_MODULES) == len(set(keys))
    assert sorted(tc.module_of(k) for k in keys) == sorted(tc.DATA_TEST_MODULES)


def test_unit_runs_the_e2e_tests_of_one_file_path_never_a_directory(tmp_path):
    argv, env, cwd = tc.pytest_command("tests/x/test_y.py", data_root=tmp_path / "data", work=tmp_path / "work")
    assert argv[:3] == [sys.executable, "-m", "pytest"]
    assert argv[3] == str(tmp_path / "work" / "tests" / "x" / "test_y.py")
    assert argv[4:6] == ["-m", "e2e"]  # the module's data tests only
    assert all(a.startswith("-") or a.startswith("no:") or a == "e2e" for a in argv[4:])  # one path; options
    assert ["-p", "no:randomly"] == argv[6:8] and "-q" in argv and "-rfs" in argv
    assert env[tc.STAGED_ROOT_ENV] == str(tmp_path / "data") and cwd == tmp_path / "work"
    for not_a_module in ("tests/tracking", "tests/", "tests/x/test_y.py::test_a", "tests/x/*.py"):
        with pytest.raises(ValueError, match="one test module"):
            tc.pytest_command(not_a_module, data_root=tmp_path, work=tmp_path)


def test_a_result_holds_the_exit_code_the_counts_and_the_skip_reasons():
    out = "FAILED tests/test_x.py::test_a - assert 1 == 2\n1 failed, 3 passed, 2 skipped in 0.12s"
    r = tc.summarize(1, out)
    assert {k: r[k] for k in ("outcome", "exit_code", "passed", "failed", "skipped", "errors")} == {
        "outcome": "fail", "exit_code": 1, "passed": 3, "failed": 1, "skipped": 2, "errors": 0,
    }  # fmt: skip
    assert r["failed_tests"] == ["tests/test_x.py::test_a"]
    assert tc.summarize(0, "5 passed, 3 deselected in 1.00s")["outcome"] == "pass"
    skips = "SKIPPED [2] tests/test_x.py:9: PINING_FOR_THE_DATA_TOKEN not set\nSKIPPED [1] tests/test_x.py:20: no data"
    skipped = tc.summarize(0, skips + "\n3 skipped, 5 deselected in 0.01s")  # no e2e test ran
    assert (skipped["outcome"], skipped["passed"], skipped["skipped"]) == ("skipped", 0, 3)
    assert skipped["skip_reasons"] == ["PINING_FOR_THE_DATA_TOKEN not set", "no data"]  # the real cause
    assert tc.summarize(0, "1 passed, 4 skipped in 0.01s")["outcome"] == "pass"  # one e2e test ran and passed
    assert tc.summarize(5, "no tests ran in 0.01s")["outcome"] == "cannot_run"


def test_report_has_pass_fail_skip_per_module(tmp_path, monkeypatch):
    """The pipeline end to end on four planted modules (a subprocess each): one passes, one fails, one skips, and a
    MIXED one whose plain tests pass and whose one e2e test skips -- ``skipped``, never ``pass``."""
    work = tmp_path / "work"
    (work / "tests").mkdir(parents=True)
    modules = {
        "tests/test_pass.py": _E2E_PASS,
        "tests/test_fail.py": _E2E_FAIL,
        "tests/test_skip.py": _E2E_SKIP,
        "tests/test_mixed.py": _MIXED,
    }
    for rel, text in modules.items():
        (work / rel).write_text(text, encoding="utf-8")
    monkeypatch.setattr(tc, "WORK", work)
    monkeypatch.setattr(tc, "_BY_KEY", {tc.unit_key(m): m for m in modules})
    # the skipping module stands for a P2 entry: the report names it with its reason (owner ruling 79)
    monkeypatch.setattr(tc, "P2_LIST", ("tests/test_skip.py",))
    monkeypatch.setattr(tc, "P2_REASONS", {"tests/test_skip.py": (tc.NOT_STAGED, ())})
    monkeypatch.setattr(tc, "DATA_SOURCES", {**tc.DATA_SOURCES, "tests/test_skip.py": (tc.PINING_RAW,)})
    from tests.scripts._stage_harness import export, run_in_process

    argv = ["--dataset", "toy", "--probe-dataset", "toy_open", "--pool-dataset", "toy_raw", "--sb360-dataset", "toy_sb"]
    ctx = run_in_process(tc.PIPELINE, argv, store=tmp_path / "s", data_root=tmp_path / "data")
    out = export(ctx, tmp_path / "out")
    doc = json.loads((out / "data_tests.json").read_text(encoding="utf-8"))
    assert doc["counts"] == {"fail": 1, "pass": 1, "skipped": 2}
    by_module = {m["module"]: m for m in doc["modules"]}
    assert by_module["tests/test_pass.py"]["outcome"] == "pass" and by_module["tests/test_pass.py"]["passed"] == 2
    failed = by_module["tests/test_fail.py"]
    assert (failed["outcome"], failed["exit_code"], failed["passed"], failed["failed"]) == ("fail", 1, 1, 1)
    assert [t.split("::")[-1] for t in failed["failed_tests"]] == ["test_bad"]
    mixed = by_module["tests/test_mixed.py"]
    assert (mixed["outcome"], mixed["passed"], mixed["skipped"]) == ("skipped", 0, 1)  # the plain test is no data test
    assert mixed["skip_reasons"] == ["its data is not here"]
    report = (out / "data_tests.md").read_text(encoding="utf-8")
    assert "`tests/test_fail.py`: **fail**" in report and "test_bad" in report
    assert "`tests/test_pass.py`: **pass**" in report and "`tests/test_skip.py`: **skipped**" in report
    assert "skipped: its data is not here" in report and "## P2" in report
    assert f"- `tests/test_skip.py` (pining_raw): {tc.P2_REASON_TEXT[tc.NOT_STAGED]}" in report  # the entry's reason
