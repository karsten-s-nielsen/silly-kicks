"""Each stored result names the form of the frames that it comes from (ADR-145).

``for_each`` skips a finished match before it loads the match. So results of another form of the frames would stay
beside new ones, with no error. The source says its form, ``for_each`` checks that the token names it, and a stored
frame tree has a mark.
"""

from __future__ import annotations

import ast
import json
import pathlib

import pandas as pd
import pytest

import scripts._coordination_corpus as cc
import scripts._events_admission as ea
import scripts._loader_pining as lp
import scripts._sb_open_data as od
import scripts._stages as st
from scripts._driver import for_each
from scripts._driver_sources import FRAMES_FORM_FILE, frame_parquets, mark_frames_form
from scripts._item_outcome import Load

_SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"


# --------------------------------------------------------------------------------------
# for_each
# --------------------------------------------------------------------------------------
def _pass(tmp_path, load, **token):
    return for_each(
        ["m1"],
        key=lambda ref: ref,
        load=load,
        work=lambda item: pd.DataFrame({"item": [item]}),
        shard_root=tmp_path / "shards",
        token_inputs={"schema": "1", **token},
    )


def test_a_load_that_does_not_say_its_form_stops_the_pass(tmp_path):
    with pytest.raises(ValueError, match="does not say the form of its frames"):
        _pass(tmp_path, lambda ref: ref)
    assert not (tmp_path / "shards").exists()


@pytest.mark.parametrize("token", [{}, {"frames_form": None}, {"frames_form": "typed-0"}])
def test_a_token_that_does_not_name_the_form_stops_the_pass(tmp_path, token):
    with pytest.raises(ValueError, match=r'"frames_form": load\.frames_form'):
        _pass(tmp_path, Load(lambda ref: ref, "typed-1"), **token)


def test_a_source_with_no_frames_passes(tmp_path):
    assert _pass(tmp_path, Load(lambda ref: ref, frames_form=None)).failures == {}


def test_a_result_of_another_form_is_not_reused(tmp_path):
    read = []
    old = Load(lambda ref: read.append("old") or ref, frames_form=None)
    new = Load(lambda ref: read.append("new") or ref, frames_form="typed-1")
    _pass(tmp_path, old)
    for _ in range(2):
        _pass(tmp_path, new, frames_form=new.frames_form)
    assert read == ["old", "new"]


# --------------------------------------------------------------------------------------
# The sources
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("providers", [["idsse", "statsbomb"], ["gradientsports"], ["statsbomb"]])
def test_the_pining_source_has_one_form_for_each_list_of_providers(monkeypatch, providers):
    """A worker can have the matches of one provider only. With a form for each provider, the workers of one run would
    write two folders of results, and the step that joins them would not find all of them."""
    monkeypatch.setattr(lp, "list_match_refs", lambda **k: [])
    assert lp.pining_source(providers)[1].frames_form == lp.FRAMES_FORM


def test_the_other_sources_have_none(monkeypatch):
    monkeypatch.setattr(od, "list_open_data_refs", lambda *a, **k: [])
    assert od.open_data_source([(1, 2)])[1].frames_form is None


def test_an_events_only_load_has_the_form_too():
    """Its actions come from the bridge, as those of a full load: a result of another form must not stay."""
    assert ea.events_only_loader([lp.MatchRef("gradientsports", "1")])[0].frames_form == lp.FRAMES_FORM


def test_a_pass_through_the_coordination_source_must_name_the_form(monkeypatch, tmp_path):
    monkeypatch.setattr(lp, "list_match_refs", lambda **k: [lp.MatchRef("skillcorner", "1")])
    monkeypatch.setattr(cc, "load_match_ids", lambda args: None)

    class Args:
        providers = ("skillcorner",)
        max_matches = cache_dir = token = None

    _refs, load = cc.corpus_source(Args())
    with pytest.raises(ValueError, match="the token does not name it"):
        _pass(tmp_path, load)


# --------------------------------------------------------------------------------------
# A pipeline stage
# --------------------------------------------------------------------------------------
def _stage_token(**declared):
    stage = st.ItemStage(name="match", refs=lambda ctx: [], key=str, work=lambda item, ctx: None, **declared)
    inputs, tokens = st.compute_tokens(st.Pipeline(name="p", module="m", stages=(stage,)), {}, "code", None)
    return inputs["match"], tokens["match"]


def test_the_form_is_in_the_token_of_a_stage_that_declares_it_and_of_no_other():
    plain, name = _stage_token()
    assert "frames_form" not in plain
    assert name == "85463f437d633cb4"  # the released one
    formed, other = _stage_token(frames_form="typed-1")
    assert formed == {**plain, "frames_form": "typed-1"} and other != name


def test_the_receiver_stages_have_the_key_of_their_changed_rows():
    from scripts import train_receiver_model as trm

    versions = {s.name: getattr(s, "cross_commit_version", None) for s in trm.PIPELINE.stages}
    assert (versions["extract"], versions["pool"]) == ("receiver-rows-3", "receiver-rows-3")


# --------------------------------------------------------------------------------------
# A stored frame tree
# --------------------------------------------------------------------------------------
def _frames(folder: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "idsse__1.parquet").write_bytes(b"frames")


def test_a_writer_never_mixes_two_forms_in_one_tree(tmp_path):
    mark_frames_form(tmp_path / "new", "typed-1")
    _frames(tmp_path / "new" / "shards")
    mark = tmp_path / "new" / FRAMES_FORM_FILE
    mark.write_bytes(mark.read_bytes() + b"\n")
    before = mark.read_bytes()
    mark_frames_form(tmp_path / "new", "typed-1")  # the same run again
    assert mark.read_bytes() == before  # a right mark stays as it is: a reader can be at it
    with pytest.raises(SystemExit, match="give a new --out"):
        mark_frames_form(tmp_path / "new", "typed-2")
    _frames(tmp_path / "released" / "shards")
    with pytest.raises(SystemExit, match="give a new --out"):
        mark_frames_form(tmp_path / "released", "typed-1")


def test_a_reader_stops_on_a_tree_of_two_forms(tmp_path):
    for name, form in (("a", "typed-1"), ("b", "typed-1"), ("c", None)):
        _frames(tmp_path / name / "shards" / "tok")
        if form:
            (tmp_path / name / FRAMES_FORM_FILE).write_text(json.dumps({"frames_form": form}), encoding="utf-8")
    assert len(frame_parquets(tmp_path / "a")) == len(frame_parquets(tmp_path / "c" / "shards")) == 1
    with pytest.raises(SystemExit, match="more than one form"):
        frame_parquets(tmp_path)
    (tmp_path / "c" / FRAMES_FORM_FILE).write_text(json.dumps({"frames_form": "typed-1"}), encoding="utf-8")
    assert len(frame_parquets(tmp_path)) == 3


# --------------------------------------------------------------------------------------
# The drivers
# --------------------------------------------------------------------------------------
#: Each script that imports one of ``_SOURCES`` and calls ``for_each``.
_SOURCES = {"pining_source", "corpus_source", "events_only_loader"}
_DRIVERS_WITH_FRAMES = {
    "_loader_pining_to_cache",
    "build_gkdv_arm_values",
    "build_layer2_spells",
    "build_rq_pass_scores",
    "build_tf19_instrument_responsiveness",
    "build_tf56_positioning_validity",
    "build_tf60_layer3_arm_values",
    "calibrate_coordination",
    "calibrate_tracking_defaults",
    "calibrate_xt_bandwidth",
    "derive_coordination_params",
    "derive_opengoal_range",
    "materialize_tc3_frames",
    "measure_ball_contact_validation",
    "measure_cover_shadow_argmax_agreement",
    "measure_gs_shot_distribution",
    "measure_rc4_orientation",
    "run_signoff_power",
    "tune_structural_pass_sigma",
    "validate_coordination_numerics",
    "validate_corners",
    "validate_das_native_parity",
    "validate_gk_decision",
    "validate_sb360_licensed_corpus",
    "validate_shot_goalmouth_sb",
    "validate_team_coordination",
    "validate_territorial_defense",
    "validate_xcross_causal",
    "validate_xs_probe",
    "validate_xshot_causal",
}
#: Passes of these drivers whose ``load`` gives no frames of the loader, by a text of their token.
_PASSES_WITH_NO_FRAMES = {"validate_gk_decision": "gk_decision_native"}
#: The calls of ``for_each`` whose items are loaded already, so ``for_each`` cannot ask for the form.
_CALLS_THAT_CAN_HAVE_NO_LOAD = {
    "check_stage1_argmax": "a stored frame tree: its name is in the token",
    "measure_box_constant_delta": "a stored frame tree: its name is in the token",
    "measure_f1b_feature_delta": "a stored frame tree: its name is in the token",
    "validate_match_outcome_calibration": "match ids: the results of its first pass, over open data",
    "validate_sb360_licensed_corpus": "--fixture-only: the committed StatsBomb slice",
    "validate_team_kpi_reliability": "--provider wyscout: events from local files",
}


def _trees():
    return {p.stem: ast.parse(p.read_text(encoding="utf-8")) for p in sorted(_SCRIPTS.glob("*.py"))}


def _imports(tree, names) -> bool:
    return any(
        isinstance(node, ast.ImportFrom) and any(alias.name in names for alias in node.names) for node in ast.walk(tree)
    )


def _passes(tree):
    """Each call of ``for_each`` with its keywords."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "for_each":
            yield {k.arg: k.value for k in node.keywords}


def _values_of(tree, value) -> str:
    """The text of ``value``, or of what is given to it where it is a name or the call of a function of the script."""
    name = value.id if isinstance(value, ast.Name) else getattr(getattr(value, "func", None), "id", None)
    found = [ast.unparse(value)]
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else []
        targets = [node.target] if isinstance(node, ast.AnnAssign) else targets
        if any(isinstance(t, ast.Name) and t.id == name for target in targets for t in ast.walk(target)):
            found.append(ast.unparse(node))
        elif isinstance(node, ast.FunctionDef) and node.name == name:
            found.append(ast.unparse(node))
    return "\n".join(found)


@pytest.mark.repo_guard
def test_each_driver_that_gets_frames_names_the_form_in_each_token():
    trees = _trees()
    drivers = {
        name for name, tree in trees.items() if _imports(tree, _SOURCES) and next(_passes(tree), None) is not None
    }
    assert drivers == _DRIVERS_WITH_FRAMES
    for name in sorted(drivers):
        for call in _passes(trees[name]):
            token = _values_of(trees[name], call["token_inputs"])
            if name in _PASSES_WITH_NO_FRAMES and _PASSES_WITH_NO_FRAMES[name] in token:
                continue
            assert "'frames_form':" in token, (name, token)


@pytest.mark.repo_guard
def test_the_item_stages_over_the_pining_loader_declare_the_form():
    found = {}
    for name, tree in _trees().items():
        stages = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "ItemStage"]
        if stages and (_imports(tree, {"_loader_pining"}) or "scripts._loader_pining" in ast.unparse(tree)):
            found[name] = [{k.arg: ast.unparse(k.value) for k in s.keywords}.get("frames_form") for s in stages]
    assert found == {"validate_shape_graph_roles": ["FRAMES_FORM"]}


@pytest.mark.repo_guard
def test_the_calls_that_can_have_no_load_are_known():
    """Give a new one its reason in ``_CALLS_THAT_CAN_HAVE_NO_LOAD``."""
    found = set()
    for name, tree in _trees().items():
        if name in {"_driver", "_stages"}:
            continue
        for call in _passes(tree):
            load = call.get("load")
            if load is None or ast.unparse(load) == "None":
                found.add(name)
            elif isinstance(load, ast.Name) and _can_be_none(tree, load.id):
                found.add(name)
    assert found == set(_CALLS_THAT_CAN_HAVE_NO_LOAD)


def _can_be_none(tree, name) -> bool:
    """Whether ``name`` gets ``None``: itself, in a pair, or from a function of the script that returns it in a pair."""

    def parts(value):
        return value.elts if isinstance(value, ast.Tuple) else [value]

    def is_none(value) -> bool:
        return isinstance(value, ast.Constant) and value.value is None

    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if name not in [t.id for t in parts(target) if isinstance(t, ast.Name)]:
                continue
            values = parts(node.value)
            called = functions.get(getattr(getattr(node.value, "func", None), "id", ""))
            if called is not None:
                values = [v for r in ast.walk(called) if isinstance(r, ast.Return) and r.value for v in parts(r.value)]
            if any(is_none(v) for v in values):
                return True
    return False


def test_a_mark_that_another_worker_writes_after_the_look_stops_nobody(monkeypatch, tmp_path):
    """The workers of one run start together on a new tree. One of them can write the mark just after another looked."""
    mark, exists = tmp_path / FRAMES_FORM_FILE, pathlib.Path.exists

    def look(path, **kwargs):
        there = exists(path, **kwargs)
        if path == mark and not there:
            mark.write_text(json.dumps({"frames_form": "typed-1"}), encoding="utf-8")
        return there

    monkeypatch.setattr(pathlib.Path, "exists", look)
    mark_frames_form(tmp_path, "typed-1")
    assert json.loads(mark.read_text(encoding="utf-8")) == {"frames_form": "typed-1"}
