"""The four xT-GK entry points on the library xG (the library xG spec,
docs/superpowers/specs/2026-11-23-library-xg-model-design.md, section 5.6, with the output changes the owner ruled):
each is a pipeline that reads ONE cohort run (the gate: one per provider), imports no Databricks loader, writes the xG
model's provenance block, and drops the retired v1 baseline."""

from __future__ import annotations

import ast
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from tests.scripts import _moved_goldens as G

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_FOUR = ("validate_xtgk_v2", "xtgk_v2_kappa_sweep", "xtgk_v2_keeper_discrimination", "validate_xtgk_possession_value")


def _imports(path: pathlib.Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
        elif isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
    return out


@pytest.mark.parametrize("name", _FOUR)
def test_xtgk_scripts_import_no_databricks(name):
    imports = _imports(_ROOT / "scripts" / f"{name}.py")
    assert not {m for m in imports if m.rsplit(".", 1)[-1] == "_loader_databricks"}, imports
    assert "scripts.build_xtgk_cohort" in imports  # non-vacuity: it reads the cohort run through its reader


def test_resolve_retention_model_has_one_home():
    defined, reexported = [], []
    for path in sorted((_ROOT / "scripts").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "resolve_retention_model":
                defined.append(path.name)
            if isinstance(node, ast.ImportFrom) and any(
                a.name == "resolve_retention_model" and a.asname == "resolve_retention_model" for a in node.names
            ):
                reexported.append(path.name)
    assert defined == ["_retention_cohort.py"] and reexported == []


def _cohort_with_a_strong_v1(n_poss: int = 120) -> pd.DataFrame:
    """A cohort where the stored v1 score would be the best baseline: it equals the target (the possession reaches a
    shot), so an old ``lift`` over ``max(raw, dest, v1)`` would be negative by construction."""
    from silly_kicks.spadl import config as spadlconfig

    rng = np.random.default_rng(0)
    rows = []
    aid = 0
    for p in range(n_poss):
        shot = bool(rng.random() < 0.4)
        for k, type_name in enumerate(("goalkick", "pass", "shot") if shot else ("goalkick", "pass")):
            rows.append(
                {
                    "game_id": 1,
                    "period_id": 1,
                    "action_id": aid,
                    "time_seconds": 10.0 * aid,
                    "team_id": 5,
                    "player_id": 1 if k == 0 else 10,
                    "type_id": spadlconfig.actiontype_id[type_name],
                    "result_id": int(rng.random() < 0.6),
                    "bodypart_id": 0,
                    "start_x": float(rng.uniform(60, 100) if type_name == "shot" else rng.uniform(5, 100)),
                    "start_y": float(rng.uniform(5, 63)),
                    "end_x": float(rng.uniform(5, 100)),
                    "end_y": float(rng.uniform(5, 63)),
                    "possession_id": p,
                    "is_gk_distribution": k == 0,
                    "pressure_on_actor__bekkers_pi": float(rng.uniform(0, 1)),
                    "xg": float(rng.uniform(0.02, 0.4)) if type_name == "shot" else np.nan,
                    "xt_gk": float(shot) if k == 0 else np.nan,
                }
            )
            aid += 1
    return pd.DataFrame(rows)


def test_lift_has_no_v1_term():
    from scripts.validate_xtgk_v2 import construct_validity_scores

    s = construct_validity_scores(
        _cohort_with_a_strong_v1(), xg_column="xg", pressure_column="pressure_on_actor__bekkers_pi"
    )
    assert not {"v1_stored", "v2_on_v1_rows"} & set(s)
    baselines = [b for b in (s["raw_completion"]["auc"], s["destination_xt"]["auc"]) if np.isfinite(b)]
    assert np.isfinite(s["xt_gk_v2"]["auc"]) and baselines
    assert s["lift"] == pytest.approx(s["xt_gk_v2"]["auc"] - max(baselines))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Each of the four pipelines once on its toy (the toy cohort runs as declared campaign inputs)."""
    root = tmp_path_factory.mktemp("xtgk")
    return {name: G.toy_run(name, root / name)[2] for name in _FOUR}


@pytest.mark.parametrize("name", _FOUR)
def test_provenance_block_names_the_xg_model(runs, name):
    out = runs[name]
    if name == "validate_xtgk_possession_value":
        gate = json.loads((out / "gate.json").read_text(encoding="utf-8"))
        blocks = [gate[c]["reward_provenance"] for c in ("wc2022", "rm")]
    else:
        blocks = [json.loads((out / "provenance.json").read_text(encoding="utf-8"))]
    for prov in blocks:
        assert prov["xg_variant"] == "geometric" and prov["xg_model_run_key"] == "toy-train-xg"
        assert set(prov["xg_model_sha256"]) == {"geometric/model.json", "geometric/SHA256SUMS"}
        assert "xg_fit_data" in prov
        assert prov["n_shots"] > 0 and prov["n_shots_without_xg"] == 0
        assert prov["xg_source_share"] == {"geometric": 1.0}


def test_authorising_is_not_judged_without_a_provider_bar(runs):
    gate = json.loads((runs["validate_xtgk_possession_value"] / "gate.json").read_text(encoding="utf-8"))
    assert {gate[c]["authorising"] for c in ("wc2022", "rm")} == {"not judged"}
    assert not [c for c in ("wc2022", "rm") if "ood_rate_by_source" in gate[c]]


@pytest.mark.parametrize(
    ("module", "work"),
    [
        ("validate_xtgk_v2", "_validate_work"),
        ("xtgk_v2_keeper_discrimination", "_discrimination_work"),
        ("xtgk_v2_kappa_sweep", "_sweep_work"),
    ],
)
def test_each_per_provider_entry_point_hands_its_provider_to_the_reader(monkeypatch, module, work):
    """The `--provider` of a per-provider job reaches `read_cohort_run`, which refuses another provider's cohort."""
    import importlib
    import types

    import scripts.build_xtgk_cohort as cohort

    seen: dict = {}

    class ReadCalledError(Exception):
        pass

    def fake(**kw):
        seen.update(kw)
        raise ReadCalledError

    monkeypatch.setattr(cohort, "read_cohort_run", fake)
    ctx = types.SimpleNamespace(params={"provider": "skillcorner", "retention_weights": None})
    with pytest.raises(ReadCalledError):
        getattr(importlib.import_module(f"scripts.{module}"), work)("only", ctx)
    assert seen == {"provider": "skillcorner"}


def test_the_gate_refuses_a_campaign_without_both_cohort_runs(monkeypatch):
    """The go/no-go gate reports both cohorts, as the old main did: a job that declares only one cohort run is refused
    (a gate.json without the other cohort would be a silent partial verdict)."""
    import types

    import scripts.build_xtgk_cohort as cohort
    import scripts.validate_xtgk_possession_value as gate

    monkeypatch.setattr(cohort, "read_cohort_runs", lambda: {"gradientsports": (pd.DataFrame(), {})})
    ctx = types.SimpleNamespace(params={"force_unlocked": True})
    with pytest.raises(ValueError, match="skillcorner"):
        gate._gate_work("gate", ctx)
