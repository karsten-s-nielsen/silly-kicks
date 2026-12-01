"""TF-60 Task 11: the Layer-3 arm-values corpus driver (mirrors test_build_gkdv_arm_values / _sb360).

Since refit 4.144.0 it is an ADR-128 pipeline: an xT count stage (its reduce is the corpus fit), the arms stage
(each unit reads the fitted surface), and the report. The DGX `--xt-out`/`--xt-in` npz decoupling is gone: the
fitted surface is a stage output (`ExpectedThreat.to_dict`, pickle-free)."""

from __future__ import annotations

import ast
import inspect

import scripts.build_tf60_layer3_arm_values as mod  # bare import: tests/scripts/ has NO __init__.py
from tests.restdefense._fixtures import make_fitted_xt, make_rest_defense_fixture
from tests.scripts._stage_harness import stage_declares
from tests.tracking.test_ghost_gk import _fitted_model
from tests.tracking.test_ghost_outfield_model import _fit_toy


def _toy_models():
    return _fit_toy()[0], _fitted_model()[0]


def test_measure_match_emits_the_declared_shard_schema():
    actions, frames = make_rest_defense_fixture()
    outfield_model, gk_model = _toy_models()
    shard = mod.measure_match(
        "1",
        actions,
        frames,
        home_team_id=1,
        xt=make_fitted_xt(),
        ghost_outfield_model=outfield_model,
        ghost_gk_model=gk_model,
    )
    # The emitted keys are EXACTLY the declared schema (compare the keys the rows carry, never
    # pd.DataFrame(columns=...), which would select-and-hide a drift).
    assert tuple(shard.columns) == mod._EMITTED_SHARD_COLUMNS
    assert len(shard) >= 1  # the fixture has >=1 scored in-possession sample
    # both arms + the two Layer-1 anchor columns are carried
    for col in (
        "rd_outfield_deter_threat",
        "rd_outfield_deter_space",
        "rd_gk_deter_threat",
        "rd_gk_deter_space",
        "rd_num_superiority",
        "rd_compactness_x",
        "keeper_key",
    ):
        assert col in shard.columns


def test_empty_measure_still_carries_the_declared_columns():
    # "ran, produced nothing" must stay distinct from "not yet run" (ADR-052): a barren frame set
    # returns the declared columns, never a schema-less empty frame.
    actions, frames = make_rest_defense_fixture()
    # Put each frame's ball near the in-possession team's OWN goal -> not committed-forward -> zero
    # scored samples. Frame 102 is away (team 2, defends x=105); the rest are home (team 1, defends x=0).
    frames = frames.copy()
    ball = frames["is_ball"].astype(bool)
    frames.loc[ball & (frames["frame_id"] == 102), "x"] = 104.0
    frames.loc[ball & (frames["frame_id"] != 102), "x"] = 1.0
    outfield_model, gk_model = _toy_models()
    shard = mod.measure_match(
        "1",
        actions,
        frames,
        home_team_id=1,
        xt=make_fitted_xt(),
        ghost_outfield_model=outfield_model,
        ghost_gk_model=gk_model,
    )
    assert tuple(shard.columns) == mod._EMITTED_SHARD_COLUMNS
    assert len(shard) == 0


# --- 4.77.1 shard-schema / generation-token pin ---------------------------------------------------

_PINNED_SCHEMA = (
    "tf60-layer3-arms-1",
    (
        "game_id",
        "period_id",
        "team_id",
        "action_id",
        "keeper_key",
        "rd_num_superiority",
        "rd_compactness_x",
        "rd_outfield_deter_threat",
        "rd_outfield_deter_space",
        "rd_gk_deter_threat",
        "rd_gk_deter_space",
        "rd_outfield_source",
        "rd_gk_source",
    ),
)


def test_shard_schema_and_generation_token_move_together():
    token, columns = _PINNED_SCHEMA
    assert mod._EMITTED_SHARD_COLUMNS == columns, (
        "measure_match's emitted columns changed. Bump _SHARD_SCHEMA_VERSION AND update _PINNED_SCHEMA."
    )
    assert mod._SHARD_SCHEMA_VERSION == token


def test_the_token_is_what_actually_reaches_for_each():
    """Pinning a constant proves nothing if the arms stage's declaration hard-codes a different literal."""
    assert mod.PIPELINE.stage("matches").declare is mod._declare_arms
    tree = ast.parse(inspect.getsource(mod._declare_arms).lstrip())
    schema_values = [
        v
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for k, v in zip(node.keys, node.values, strict=True)
        if isinstance(k, ast.Constant) and k.value == "schema"
    ]
    assert schema_values, "no `schema` key in the arms declaration -- the generation is unpinned"
    for value in schema_values:
        assert isinstance(value, ast.Name) and value.id == "_SHARD_SCHEMA_VERSION", (
            f"declared['schema'] must reference _SHARD_SCHEMA_VERSION, not a literal (got {ast.dump(value)})"
        )


# --- provenance / ASCII wiring (mirrors build_gkdv / build_sb360 gates) ---------------------------


def test_driver_offers_allow_dirty_and_refuses_a_dirty_tree_from_its_entry():
    """The entry is the uniform pipeline CLI (`_stages.main`), which calls `require_clean_tree` before any work
    unless `--allow-dirty` is given."""
    import scripts._stages as stages

    parser = stages.build_parser(mod.PIPELINE)
    assert any("--allow-dirty" in a.option_strings for a in parser._actions)
    assert "raise SystemExit(main(PIPELINE))" in inspect.getsource(mod)
    assert "require_clean_tree(git, allow_dirty=args.allow_dirty)" in inspect.getsource(stages.main)


def test_driver_never_shells_out_to_rev_parse():
    tree = ast.parse(inspect.getsource(mod))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            assert "rev-parse" not in ast.dump(node)


def test_driver_source_is_ascii():
    src = inspect.getsource(mod)
    non_ascii = {c for c in src if ord(c) > 127}
    assert not non_ascii, f"non-ASCII in driver source (breaks --help on Windows): {non_ascii}"


def test_driver_fits_xt_via_the_events_only_count_stage():
    # The established convention for a reported-not-gated corpus measurement driver that needs xt is a
    # corpus fit; the load-seam form (ADR-102) is a resumable EVENTS-ONLY count pass reduced by
    # fit_from_counts, never a whole-corpus materialization + inline ExpectedThreat().fit(). On the pipeline:
    # a count ItemStage over the units' actions alone, whose reduce is the fit, read by the arms stage.
    # It is the SHARED count stage (`scripts/_xt_corpus.xt_count_stage`, whose own tests pin the pooled fit and the
    # exact JSON round trip), and the arms read the surface through `xt_from_stage`.
    import scripts._xt_corpus as xc
    from scripts._stages import ItemStage

    counts, arms = mod.PIPELINE.stage("xt_counts"), mod.PIPELINE.stage("matches")
    assert isinstance(counts, ItemStage) and counts.refs is xc._default_refs
    assert counts.dataset_param == "probe_dataset"  # the staged events corpus, beside the tracking corpus
    assert stage_declares(counts, {}) == stage_declares(xc.xt_count_stage(), {})
    assert set(counts.params) == {"providers", "max_per_provider"}
    assert "xt_counts" in arms.needs
    assert "xt_from_stage(ctx)" in inspect.getsource(mod._work)


def test_driver_uses_no_pickle():
    """The repo is pickle-free (ADR-011). The parallel --xt-out/--xt-in surface serializes via npz, so the
    driver must import neither pickle nor call pickle.* (AST, not substring: 'pickle-free' in a comment is
    fine, `pickle.loads(` is not)."""
    tree = ast.parse(inspect.getsource(mod))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name != "pickle" for a in node.names), "no `import pickle` (ADR-011)"
        if isinstance(node, ast.ImportFrom):
            assert node.module != "pickle", "no `from pickle import ...` (ADR-011)"
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert node.value.id != "pickle", "no `pickle.*` usage -- the repo is pickle-free (ADR-011)"


# ----------------------------------------------------------------- the research drivers: the models as a declared input
def test_build_tf60_reads_the_declared_models_not_the_bundled_ones(tmp_path, monkeypatch):
    import pytest

    from silly_kicks.tracking import GhostGkModel, GhostOutfieldModel

    seen = []
    monkeypatch.setattr(GhostOutfieldModel, "load", classmethod(lambda cls, path, **kw: seen.append(path) or "O"))
    monkeypatch.setattr(GhostGkModel, "load", classmethod(lambda cls, path, **kw: seen.append(path) or "G"))
    root = tmp_path / "models"
    for name in ("outfield_default", "ghost_sweeper"):
        (root / name).mkdir(parents=True)
        (root / name / "metadata.json").write_text(name, encoding="utf-8")
    params = {"models": str(root), "models_from": None, "research_rerun": True}
    outfield, gk, dirs = mod._models(params)
    assert (outfield, gk) == ("O", "G") and seen == [root / "outfield_default", root / "ghost_sweeper"]
    models = mod.input_contract(dirs)["models"]  # the manifest names the files read
    assert {(r["model"], r["file"]) for r in models} == {
        ("outfield_default", "metadata.json"),
        ("ghost_sweeper", "metadata.json"),
    }
    # without a re-run the contract keeps its name-only declaration (the default output is unchanged)
    assert mod.input_contract()["models"] == [
        "silly_kicks.tracking._ghost_outfield.GhostOutfieldModel",
        "silly_kicks.tracking._ghost_gk.GhostGkModel",
    ]
    with pytest.raises(SystemExit, match="re-run"):
        mod._models({"models": None, "models_from": None, "research_rerun": True})
    declared = stage_declares(mod.PIPELINE.stage("matches"), {**params, "providers": "gradientsports"})
    assert set(declared["models"]) == {"outfield_default", "ghost_sweeper"}
