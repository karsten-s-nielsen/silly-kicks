"""The TF-60 Layer-3 predictive-validity harness as an ADR-128 pipeline (refit 4.144.0: the HF
move).

Its inputs: each match's actions of the staged tracking corpus, the corpus xT of the shared count stage (the same
fit as the arm-values run), and ONE `build_tf60_layer3_arm_values` run declared as two campaign inputs."""

from __future__ import annotations

import importlib
import json

import pandas as pd
import pytest

MODULE = "docs.research.tf60_layer3_construct_validity.harness.predictive_validity"


def _mod():
    return importlib.import_module(MODULE)


def _toy(tmp_path, monkeypatch, *, inputs=None):
    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV
    from scripts._toy_corpora import TOY_CAMPAIGN_INPUTS, build_toy_for

    data = build_toy_for(MODULE, tmp_path / "data")
    declared = TOY_CAMPAIGN_INPUTS[MODULE](data)
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(declared if inputs is None else inputs(declared)))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    return data


def _run(tmp_path, data) -> dict:
    from scripts._toy_corpora import TOY_PARAMS
    from tests.scripts._stage_harness import export, run_in_process

    ctx = run_in_process(_mod().PIPELINE, list(TOY_PARAMS[MODULE]), store=tmp_path / "store", data_root=data)
    out = export(ctx, tmp_path / "out")
    assert [f.name for f in out.iterdir()] == ["predval_findings.json"]
    return json.loads((out / "predval_findings.json").read_text(encoding="utf-8"))


def test_the_pipeline_scores_the_live_ball_turnovers(tmp_path, monkeypatch):
    """Each toy cycle is one committed-forward possession that ends in a live-ball turnover: 60 per match."""
    result = _run(tmp_path, _toy(tmp_path, monkeypatch))
    assert result["n_turnovers"] == 120 and result["n_games"] == 2
    assert result["by_provider_counts"] == {"gradientsports": 120}
    outfield = result["ALL"]["rd_outfield_deter_threat__spearman"]
    assert outfield["n"] == 120 and outfield["spearman_rho"] > 0.3
    assert outfield["valid_direction (rho>0 & p<0.05)"] is True  # the toy's outfield arm predicts the counter
    keeper = result["ALL"]["rd_gk_deter_threat__spearman"]
    assert keeper["valid_direction (rho>0 & p<0.05)"] is False  # and its keeper arm does not
    assert "att" in result["ALL"]["rd_outfield_deter_threat__ATT_ctrl_turnoverx"]  # enough rows for the matched ATT
    assert result["gradientsports_only"]["n_turnovers"] == 120
    assert result["skillcorner_only"]["n_turnovers"] == 0
    assert 0.0 < result["counter_danger_summary"]["shot_rate"] < 1.0


def test_the_pipeline_stamps_its_run(tmp_path, monkeypatch):
    """The committed findings carry the run's commit and tree state first: the keys stay."""
    result = _run(tmp_path, _toy(tmp_path, monkeypatch))
    assert list(result)[:2] == ["run_commit", "run_tree_dirty"]


def test_a_stoppage_gap_is_not_a_counter():
    """A possession of the other team that starts more than five seconds later is a restart, not a counter."""
    from scripts._toy_corpora import tf60_predval_match
    from scripts._xt_corpus import counts_from_frames, counts_to_frame
    from silly_kicks.xthreat import ExpectedThreat

    P = _mod()
    actions, arm = tf60_predval_match(301, cycles=8)
    total = counts_from_frames([counts_to_frame(ExpectedThreat().zone_counts(actions))], l=16, w=12)
    xt = ExpectedThreat().fit_from_counts(**total.as_fit_kwargs())
    live = P.match_rows("301", "gradientsports", actions, arm, xt)
    assert len(live) == 8
    late = actions.copy()
    late.loc[late["team_id"] == 2, "time_seconds"] += 10.0  # every counter starts 12 s after the turnover
    assert P.match_rows("301", "gradientsports", late, arm, xt) == []


def test_the_rows_keep_the_order_of_the_games(tmp_path, monkeypatch):
    """The report reads the turnover rows game by game in game-id order, as the folder-reading main did: the
    matched estimates read the rows in order."""
    P = _mod()
    rows = pd.DataFrame({"game_id": ["b", "a", "b", "a"], "possession_id": [1, 1, 2, 2]})
    ordered = P.in_game_order(rows)
    assert ordered["game_id"].tolist() == ["a", "a", "b", "b"]
    assert ordered["possession_id"].tolist() == [1, 2, 1, 2]


@pytest.mark.parametrize("inputs", [lambda d: d[:1], lambda d: []])
def test_the_job_must_declare_the_arm_values_run(tmp_path, monkeypatch, inputs):
    from scripts._toy_corpora import TOY_PARAMS
    from tests.scripts._stage_harness import StageIncompleteError, run_in_process

    data = _toy(tmp_path, monkeypatch, inputs=inputs)
    with pytest.raises(StageIncompleteError):
        run_in_process(_mod().PIPELINE, list(TOY_PARAMS[MODULE]), store=tmp_path / "store", data_root=data)
    errors = [json.loads(f.read_text(encoding="utf-8"))["error"] for f in (tmp_path / "store").rglob("*.failed.json")]
    assert errors and all("layer3_arm_values.parquet and layer3_arm_values_manifest.json of ONE" in e for e in errors)
