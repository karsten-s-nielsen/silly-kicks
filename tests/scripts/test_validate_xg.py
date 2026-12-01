"""`scripts/validate_xg.py`: the validation of the library xG (the library xG spec,
docs/superpowers/specs/2026-11-23-library-xg-model-design.md, section 7): the per-shot label band, the reproduction
check, the declared fits, the World Cup match rule, the gates of both variants, the provider report and the shot-context
bar."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import scripts.validate_xg as V
from scripts._driver_sources import CAMPAIGN_INPUTS_ENV


def _variant(n_rows=1000, n_positive=93, independent=93, pr_auc=0.3, rate=None):
    return {
        "n_rows": n_rows,
        "n_positive": n_positive,
        "independent_goal_count": independent,
        "positive_rate": n_positive / n_rows if rate is None else rate,
        "pr_auc": pr_auc,
    }


# ---------------------------------------------------------------------------------------------- the per-shot band
def test_per_shot_band_refuses_a_count_mismatch():
    assert V.per_shot_band(_variant())["passes"]
    out = V.per_shot_band(_variant(independent=92))  # a label that took in one more goal than the raw events hold
    assert not out["count_matches"] and not out["passes"]


@pytest.mark.parametrize(("rate", "ok"), [(0.049, False), (0.05, True), (0.15, True), (0.151, False)])
def test_per_shot_band_both_sides_of_the_rate(rate, ok):
    assert V.per_shot_band(_variant(rate=rate))["rate_in_band"] is ok


# ---------------------------------------------------------------------------------------------- the reproduction
def test_reproduction_check_both_sides():
    first = {"geometric": _variant(pr_auc=0.300), "shot_context": _variant(n_rows=600, n_positive=60, independent=60)}
    same = json.loads(json.dumps(first))
    assert V.reproduction_check(first, same)["passes"]
    other_n = json.loads(json.dumps(first))
    other_n["geometric"]["n_positive"] = 94  # another label count: the extraction or the label changed
    assert not V.reproduction_check(first, other_n)["geometric"]
    within = json.loads(json.dumps(first))
    within["geometric"]["pr_auc"] = 0.300 * 1.049  # inside the ADR-126 relative delta of 0.05
    assert V.reproduction_check(first, within)["passes"]
    outside = json.loads(json.dumps(first))
    outside["geometric"]["pr_auc"] = 0.300 * 1.051  # just outside it
    out = V.reproduction_check(first, outside)
    assert not out["geometric"] and out["shot_context"] and not out["passes"]


# ---------------------------------------------------------------------------------------------- the declared fits
def _write_run(root, run_key, *, with_models=True):
    """A train_xg run in a toy bucket: ``metrics.json`` and, for the fit run, both variants' model files."""
    from silly_kicks.xg import XG_CONTEXT_FEATURES, XG_GEOMETRIC_FEATURES, XGModel

    run = root / run_key
    rels = ["metrics.json"]
    if with_models:
        for variant, feats in (("geometric", XG_GEOMETRIC_FEATURES), ("shot_context", XG_CONTEXT_FEATURES)):
            n = len(feats)
            params = {"coef": [0.1] * n, "intercept": -2.0, "mean": [0.0] * n, "scale": [1.0] * n}
            XGModel(variant, "logistic", params=params, penalty_rate=0.76).save(run / variant)
            rels += [f"{variant}/model.json", f"{variant}/SHA256SUMS"]
    run.mkdir(parents=True, exist_ok=True)
    (run / "metrics.json").write_text(json.dumps({"variants": {}, "run": run_key}), encoding="utf-8")
    return [
        {
            "root": str(root),
            "run_key": run_key,
            "path": rel,
            "sha256": hashlib.sha256((run / rel).read_bytes()).hexdigest(),
        }
        for rel in rels
    ]


def test_validation_reads_the_model_as_a_campaign_artifact(tmp_path, monkeypatch):
    from silly_kicks.xg import XGModel

    decl = _write_run(tmp_path / "b", "fit-run") + _write_run(tmp_path / "b", "repro-run", with_models=False)
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    runs = V.resolve_runs("fit-run", "repro-run")
    assert runs["fit"]["metrics"]["run"] == "fit-run" and runs["reproduction"]["metrics"]["run"] == "repro-run"
    assert {XGModel.load(d).variant for d in runs["fit"]["model_dirs"].values()} == {"geometric", "shot_context"}
    assert set(runs["fit"]["sha256"]) == {d["path"] for d in decl if d["run_key"] == "fit-run"}
    monkeypatch.delenv(CAMPAIGN_INPUTS_ENV)
    with pytest.raises(ValueError, match="declared"):
        V.resolve_runs("fit-run", "repro-run")


def test_the_two_fits_are_two_declared_campaign_artifacts(tmp_path, monkeypatch):
    decl = _write_run(tmp_path / "b", "fit-run")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    with pytest.raises(ValueError, match="another run key"):
        V.resolve_runs("fit-run", "fit-run")  # the fit cannot reproduce itself
    with pytest.raises(ValueError, match="repro-run"):
        V.resolve_runs("fit-run", "repro-run")  # the reproduction run is not declared
    other = _write_run(tmp_path / "b", "repro-run", with_models=False)
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl + other))
    assert V.resolve_runs("fit-run", "repro-run")["reproduction"]["run_key"] == "repro-run"


# ------------------------------------------------------------------------------------------ the World Cup match rule
def test_world_cup_match_rule_counts_unmatched_shots():
    gs = pd.DataFrame(
        {"team": ["a", "a", "b", "b"], "period_id": [1, 1, 2, 2], "time_seconds": [100.0, 400.0, 50.0, 900.0]}
    )
    sb = pd.DataFrame(
        {
            "team": ["a", "a", "b", "b", "b"],
            "period_id": [1, 1, 2, 1, 2],
            "time_seconds": [101.5, 402.6, 49.0, 50.0, 1500.0],
        }
    )
    pairs, counts = V.match_world_cup_shots(gs, sb, window_s=2.0)
    # (a, 1, 100) <-> 101.5; (a, 1, 400) has none within 2 s (402.6); (b, 2, 50) <-> 49.0 (not the period-1 shot)
    assert sorted(zip(pairs["gs_row"], pairs["sb_row"], strict=True)) == [(0, 0), (2, 2)]
    assert counts == {"n_gs": 4, "n_sb": 5, "n_matched": 2, "n_gs_unmatched": 2, "n_sb_unmatched": 3, "window_s": 2.0}


def test_a_world_cup_shot_matches_at_most_once():
    gs = pd.DataFrame({"team": ["a", "a"], "period_id": [1, 1], "time_seconds": [100.0, 100.5]})
    sb = pd.DataFrame({"team": ["a"], "period_id": [1], "time_seconds": [100.4]})
    pairs, counts = V.match_world_cup_shots(gs, sb, window_s=2.0)
    assert pairs[["gs_row", "sb_row"]].values.tolist() == [[1, 0]]  # the nearest in time wins the one shot
    assert counts["n_gs_unmatched"] == 1


# ---------------------------------------------------------------------------------------------- gates, providers, bar
def test_skill_gates_run_for_both_variants():
    good = {"n_usable_folds": 5, "skill": {"brier_skill": 0.1, "log_loss_skill": 0.1, "pr_auc_lift": 0.1,
            "bootstrap": {"brier_gain_lb": 0.01, "log_loss_gain_lb": 0.01, "pr_auc_lift_lb": 0.01},
            "by_provider": {"statsbomb": {"brier_skill": 0.1, "log_loss_skill": 0.1}}}}  # fmt: skip
    bad = json.loads(json.dumps(good))
    bad["skill"]["log_loss_skill"] = -0.01
    out = V.variant_gates({"geometric": good, "shot_context": bad})
    assert set(out) == {"geometric", "shot_context"}
    assert all(out["geometric"]["gates"].values()) and out["geometric"]["passes"]
    assert not out["shot_context"]["gates"]["log_loss_skill_gt_0"] and not out["shot_context"]["passes"]


def test_provider_report_splits_by_masked_count():
    rng = np.random.default_rng(1)
    n = 400
    rows = pd.DataFrame(
        {
            "provider": np.where(np.arange(n) < 300, "gradientsports", "idsse"),
            "game": [f"g{i % 10}" for i in range(n)],
            "goal": (rng.random(n) < 0.1).astype(int),
            "xg": rng.uniform(0.02, 0.4, n),
            "xg_n_masked_positions": pd.array([0 if i % 3 else 2 for i in range(n)], dtype="Int64"),
        }
    )
    out = V.provider_report(rows, "xg")
    assert set(out) == {"gradientsports", "idsse"}
    gs = out["gradientsports"]
    assert set(gs["by_masked"]) == {"0", "1+", "no_frame"}  # Gradient Sports is detection-aware
    assert gs["by_masked"]["0"]["n"] + gs["by_masked"]["1+"]["n"] == gs["all"]["n"] == 300
    assert "by_masked" not in out["idsse"]  # IDSSE is not
    assert {"n", "n_goals", "log_loss", "brier", "auc", "calibration_in_the_large"} <= set(gs["all"])


def test_provider_report_keeps_shots_with_no_frame_out_of_the_unmasked_bucket():
    rows = pd.DataFrame(
        {
            "provider": "gradientsports",
            "game": ["g1"] * 6,
            "goal": [0, 1, 0, 0, 1, 0],
            "xg": [0.1, 0.2, np.nan, 0.1, 0.3, np.nan],
            "xg_n_masked_positions": pd.array([0, 0, 1, 2, pd.NA, pd.NA], dtype="Int64"),
        }
    )
    split = V.provider_report(rows, "xg")["gradientsports"]["by_masked"]
    assert set(split) == {"0", "1+", "no_frame"}
    assert {b: s["n"] + s["n_unscored"] for b, s in split.items()} == {"0": 2, "1+": 2, "no_frame": 2}


@pytest.mark.parametrize(
    ("geometric", "chosen", "passes"),
    [
        ([0.300, 0.302, 0.299, 0.301, 0.300], [0.290, 0.291, 0.289, 0.292, 0.290], True),  # mean 0.01 > sd
        ([0.300, 0.290, 0.305, 0.295, 0.300], [0.299, 0.295, 0.300, 0.296, 0.301], False),  # mean <= sd
        ([0.30, 0.30, 0.30], [0.31, 0.31, 0.31], False),  # the shot-context variant is worse
    ],
)
def test_shot_context_bar_against_geometric(geometric, chosen, passes):
    pairs = enumerate(zip(geometric, chosen, strict=True))
    folds = [{"fold": k, "geometric": g, "logistic": c, "boosted": c + 0.01} for k, (g, c) in pairs]
    comparison = {"form": "logistic", "folds": folds}
    out = V.context_bar(comparison)
    assert out["passes"] is passes
    assert out["d"] == pytest.approx([g - c for g, c in zip(geometric, chosen, strict=True)])


def test_world_cup_report_names_the_matches_it_cannot_pair():
    """Spec section 9: unmatched shots are counted and reported, never dropped silently. A World Cup match with no
    Gradient Sports unit, or with two, is named with its shot count; the paired one is matched."""
    refs = [
        {"match_id": m, "competition_id": 43, "season_id": 106, "home_team_id": 1, "match_date": d,
         "home_team_name": h, "away_team_name": a}
        for m, d, h, a in (("1", "2022-11-20", "Qatar", "Ecuador"), ("2", "2022-11-21", "England", "Iran"),
                           ("3", "2022-11-22", "Wales", "Senegal"))
    ]  # fmt: skip
    heldout = pd.DataFrame(
        {
            "match_id": ["1", "1", "2", "3", "3", "3"],
            "kind": "open",
            "team": ["1", "2", "1", "1", "2", "2"],
            "period_id": 1,
            "time_seconds": [100.0, 400.0, 50.0, 10.0, 20.0, 30.0],
            "p_shot_context": 0.1,
            "statsbomb_xg": 0.1,
        }
    )
    tracking = pd.DataFrame(
        {
            "provider": "gradientsports",
            "game": ["g1", "g1", "g3a", "g3b"],
            "team": ["5", "6", "5", "5"],
            "period_id": 1,
            "time_seconds": [100.5, 400.5, 10.0, 10.0],
            "p_shot_context": 0.1,
            "unit_date": ["2022-11-20", "2022-11-20", "2022-11-22", "2022-11-22"],
            "unit_home_name": ["Qatar", "Qatar", "Wales", "Wales"],
            "unit_away_name": ["Ecuador", "Ecuador", "Senegal", "Senegal"],
            "unit_home_team": ["5", "5", "5", "5"],
        }
    )
    out = V.world_cup_report(heldout, tracking, refs, window_s=2.0)
    assert out["n_world_cup_matches"] == 3 and out["n_match_pairs"] == 1 and out["n_matched"] == 2
    assert out["unpaired"] == [
        {"match_id": "2", "n_candidate_units": 0, "n_sb_shots": 1},
        {"match_id": "3", "n_candidate_units": 2, "n_sb_shots": 3},
    ]
    assert out["n_sb_shots_unpaired"] == 4


def test_frame_gap_report_is_per_provider_and_time_source():
    """The shot-to-frame gap of the tracking scene per `time_source` (it checks the frame choice): the count, the shots
    with no frame and the gap's median, 95th percentile and maximum."""
    rows = pd.DataFrame(
        {
            "provider": ["idsse"] * 4 + ["skillcorner"] * 2,
            "time_source": ["event", "event", "kick", "event", "absent", "absent"],
            "frame_gap_s": [0.00, 0.04, 0.12, np.nan, 0.08, 0.08],
        }
    )
    out = V.frame_gap_report(rows)
    assert set(out) == {"idsse", "skillcorner"}
    ev = out["idsse"]["event"]
    assert (ev["n"], ev["n_no_frame"]) == (3, 1)
    assert ev["gap_median_s"] == pytest.approx(0.02) and ev["gap_max_s"] == pytest.approx(0.04)
    assert out["idsse"]["kick"]["n"] == 1 and out["skillcorner"]["absent"]["gap_p95_s"] == pytest.approx(0.08)


def test_flag_coverage_reports_each_providers_share_of_the_three_flags():
    """Owner ruling 98: per provider, the shares of headers and free kicks among the non-penalty shots and of penalties
    among all shots, beside StatsBomb's held-out shots as the reference (a provider whose converter cannot see a
    flag shows 0)."""
    tracking = pd.DataFrame(
        {
            "provider": ["gradientsports"] * 5 + ["idsse"] * 2,
            "kind": ["open", "open", "free_kick", "penalty", "open", "open", "open"],
            "is_header": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # a header on the penalty row is out of the share
        }
    )
    heldout = pd.DataFrame(
        {
            "kind": ["open", "open", "open", "penalty", "shootout"],
            "is_header": [1.0, 1.0, 0.0, 0.0, 0.0],
            "is_free_kick": [0.0, 0.0, 1.0, 0.0, 0.0],
        }
    )
    out = V.flag_coverage(tracking, heldout)
    gs = out["gradientsports"]
    assert (gs["n_shots"], gs["n_penalty"], gs["n_free_kick"], gs["n_header"]) == (5, 1, 1, 1)
    assert gs["header_share"] == pytest.approx(0.25) and gs["penalty_share"] == pytest.approx(0.2)
    assert out["idsse"]["header_share"] == 0.0 and out["idsse"]["free_kick_share"] == 0.0
    sb = out["statsbomb_heldout"]  # the shoot-out shot is out
    assert (sb["n_shots"], sb["n_header"], sb["n_free_kick"], sb["n_penalty"]) == (4, 2, 1, 1)


def test_tracking_rows_carry_each_shots_time_source_and_frame_gap():
    """The wiring of `tracking_rows`: each shot's own `time_source` and the gap back to the frame its scene reads
    (here 0.15 s: the shot at 10.0, the last frame at 9.85; a frame after the shot is never read)."""
    import types

    from silly_kicks.spadl import config as spadlconfig
    from tests.xg.test_compute import _model
    from tests.xg.test_scene import _actions, _frame, _frames

    actions = _actions().assign(
        bodypart_id=[spadlconfig.bodypart_id["foot"], spadlconfig.bodypart_id["head"]],
        result_id=[1, 0],
        time_source=["event", "kick"],
    )
    item = types.SimpleNamespace(
        actions=actions,
        frames=_frames(_frame(98, 9.85), _frame(101, 10.1)),
        provider="idsse",
        match_id="m1",
        home_team_id=100,
    )
    models = {"geometric": _model("geometric"), "shot_context": _model("shot_context")}
    rows = V.tracking_rows(item, models, {"match_date": "2024-01-01"})
    shot = rows[rows["action_id"] == 1].iloc[0].to_dict()
    assert shot["time_source"] == "kick" and shot["kind"] == "open" and shot["is_header"] == 1.0
    assert shot["frame_gap_s"] == pytest.approx(0.15)


def test_tracking_rows_leave_out_a_shootout_shot():
    """`tracking_rows` scores the match's shots only: a shoot-out shot (period 5) is no part of the match
    (`spadl._goals.in_match_mask`, ADR-135), so the report never counts it."""
    import types

    from silly_kicks.spadl import config as spadlconfig
    from tests.xg.test_compute import _model
    from tests.xg.test_scene import _actions, _frame, _frames

    actions = _actions().assign(bodypart_id=spadlconfig.bodypart_id["foot"], result_id=[1, 0], time_source="event")
    item = types.SimpleNamespace(
        actions=actions,
        frames=_frames(_frame(98, 9.85), _frame(101, 10.1)),
        provider="idsse",
        match_id="m1",
        home_team_id=100,
    )
    models = {"geometric": _model("geometric"), "shot_context": _model("shot_context")}
    meta = {"match_date": "2024-01-01"}
    every = set(V.tracking_rows(item, models, meta)["action_id"])
    assert 1 in every  # non-vacuous: the shot is scored while it is part of the match
    item.actions = actions.assign(period_id=[1, 5])
    assert set(V.tracking_rows(item, models, meta)["action_id"]) == every - {1}
