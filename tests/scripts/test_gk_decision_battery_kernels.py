"""Known-truth tests for the pure stat kernels of the owner-run gk_decision battery.

The battery's corpus ORCHESTRATION is owner-run (needs the owner-tier corpus) and is NOT exercised
here -- only its pure kernels (separates / transfer_signs), plus the module loads.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

_spec = importlib.util.spec_from_file_location(
    "_vgd", pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate_gk_decision.py"
)
assert _spec is not None and _spec.loader is not None
vgd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vgd)


def test_transfer_signs_guard_below_three_crossing_keepers():
    # < 3 usable transfer keepers -> the sign-agreement / corr are meaningless -> NaN (guard fires),
    # but the count is still reported (dropped-and-counted, not a crash).
    df = pd.DataFrame(
        {
            "team": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "keeper": [1, 1, 1, 2, 1, 1, 1, 3],  # only keeper 1 crosses a->b
            "x": [9.0, 9.0, 9.0, 1.0, 19.0, 19.0, 19.0, 11.0],
        }
    )
    out = vgd.transfer_signs(df, "x", min_per_team=3)
    assert out["n_transfer_keepers"] == 1
    assert np.isnan(out["sign_agreement"]) and np.isnan(out["resid_corr"])


def test_transfer_signs_all_travel_when_ranks_consistent():
    # 3 keepers crossing a<->b, each holding a consistent rank at BOTH clubs (club offset +10):
    # keeper 1 always above its two teammates, keeper 3 always below -> residuals same sign at both
    # clubs -> sign-agreement 1.0 and a perfect residual correlation.
    rows = []
    for club, offset in [("a", 0.0), ("b", 10.0)]:
        for keeper, val in [(1, 10.0), (2, 6.0), (3, 2.0)]:
            rows += [{"team": club, "keeper": keeper, "x": val + offset}] * 3  # >= min_per_team
    out = vgd.transfer_signs(pd.DataFrame(rows), "x", min_per_team=3)
    assert out["n_transfer_keepers"] == 3
    assert out["sign_agreement"] == pytest.approx(1.0)
    assert out["resid_corr"] == pytest.approx(1.0)


def _decisions(*, keeper_step: float, team_step: float, season_step: float = 0.0) -> pd.DataFrame:
    """Two keepers in each of six teams, eight matches each, three decisions in a match. The first keeper has six of the
    eight matches in the first season, and the second keeper six in the second one."""
    rng = np.random.default_rng(0)
    rows = [
        {
            "team": f"t{t}",
            "keeper": f"k{t}{k}",
            "game_id": f"{t}{k}{m}",
            "season": f"s{late}",
            "x": team_step * t + keeper_step * k + season_step * late + e,
        }
        for t in range(6)
        for k in range(2)
        for m in range(8)
        for late in [int((m < 6) == (k == 1))]
        for e in rng.normal(0, 0.3, 3)
    ]
    return pd.DataFrame(rows)


def test_a_team_effect_is_no_keeper_effect_inside_the_team():
    df = _decisions(keeper_step=0.0, team_step=1.0)
    assert vgd.separates(df, "x")["p"] < 0.05 < vgd.separates(df, "x", net_of_team=True)["p"]


def test_a_team_that_changes_between_seasons_is_no_keeper():
    df = _decisions(keeper_step=0.0, team_step=0.0, season_step=1.0)
    assert vgd.separates(df, "x", net_of_team=True)["p"] > 0.05
    assert vgd.separates(df.assign(season="s0"), "x", net_of_team=True)["p"] < 0.05  # with no season it is


def test_a_keeper_effect_is_found_inside_the_team():
    out = vgd.separates(_decisions(keeper_step=1.0, team_step=1.0), "x", net_of_team=True)
    assert out["n_groups"] == 12 and out["n_units"] == 96
    assert out["icc"] > out["null_p95"] and out["p"] < 0.05


def test_reduce_samples_verdict_structure_and_counts():
    # end-to-end pooling of per-decision native samples into the aggregate verdicts (all kernels wired).
    rows = []
    for keeper, team, base in [("A", "t1", 0.6), ("B", "t1", 0.4), ("C", "t2", 0.55), ("D", "t2", 0.45)]:
        for i in range(6):  # >= _MIN_PER_KEEPER so the ICC filter keeps every keeper
            rows.append(
                dict(
                    game_id=f"g{i // 2}",
                    period_id=1,
                    decision_id=f"{keeper}{i}",
                    keeper=keeper,
                    keeper_raw=keeper,
                    team_id=team,
                    season="2024/2025",
                    decision_value=base - 0.5,
                    chosen_ev=1.0,
                    best_ev=2.0,
                    sel_efficiency=base,
                    decision_pct=base,
                    n_options=3,
                    option_set_source="native",
                )
            )
    v = vgd.reduce_samples(pd.DataFrame(rows))
    assert v["n_decisions"] == 24 and v["n_keepers"] == 4 and v["n_teams"] == 2
    assert set(v) >= {"responsiveness", "discrimination_one_way", "net_of_team", "transfer"}
    assert set(v["responsiveness"]) >= {
        "decision_pct_mean",
        "decision_pct_t_vs_0.5",
        "decision_value_mean",
        "decision_value_t_vs_0",
    }
    for col in ("decision_value", "sel_efficiency", "decision_pct"):
        assert "icc" in v["discrimination_one_way"][col]
        assert {"keeper_inside_team_season"} == set(v["net_of_team"][col])


def test_fidelity_spearman_perfect_reversed_and_shared_key_join():
    recon = pd.DataFrame({"keeper": ["A", "B", "C", "D"], "game_id": ["g"] * 4, "decision_value": [0.1, 0.2, 0.3, 0.4]})
    agree = pd.DataFrame({"keeper": ["A", "B", "C", "D"], "game_id": ["g"] * 4, "decision_value": [1.0, 2.0, 3.0, 4.0]})
    out = vgd.fidelity_spearman(recon, agree, value_col="decision_value", keys=["keeper", "game_id"])
    assert out["rho"] == pytest.approx(1.0) and out["n"] == 4  # monotone-agreeing ranking
    rev = pd.DataFrame({"keeper": ["A", "B", "C", "D"], "game_id": ["g"] * 4, "decision_value": [4.0, 3.0, 2.0, 1.0]})
    assert vgd.fidelity_spearman(recon, rev, value_col="decision_value", keys=["keeper", "game_id"])[
        "rho"
    ] == pytest.approx(-1.0)
    # non-shared keys are dropped from the join (E is only in native) -> n == 3 shared, counts reported
    partial = pd.DataFrame(
        {"keeper": ["A", "B", "C", "E"], "game_id": ["g"] * 4, "decision_value": [1.0, 2.0, 3.0, 9.0]}
    )
    p = vgd.fidelity_spearman(recon, partial, value_col="decision_value", keys=["keeper", "game_id"])
    assert p["n"] == 3 and p["n_recon"] == 4 and p["n_native"] == 4


def test_reachability_sweep_threshold_grid_recommends_crossing():
    # per decision: a short chosen (byp 0, high completion) + 2 near alts (byp 0) it beats + 3 far alts
    # (completion 0.72, byp 4 -> high EV via the progression term) that beat it. At low threshold the far
    # options invert decision_pct; at 0.85 they are pruned (0.72 < 0.85) leaving chosen + 2 near (3 options)
    # -> chosen beats both -> responsive. 0.90 prunes a near (0.88 < 0.90) -> < min_options -> no decisions.
    def _dec(did):
        base = dict(game_id="g", decision_id=did)
        return [
            {**base, "is_chosen": True, "completion": 0.95, "opponents_bypassed": 0},
            {**base, "is_chosen": False, "completion": 0.90, "opponents_bypassed": 0},
            {**base, "is_chosen": False, "completion": 0.88, "opponents_bypassed": 0},
            {**base, "is_chosen": False, "completion": 0.72, "opponents_bypassed": 4},
            {**base, "is_chosen": False, "completion": 0.73, "opponents_bypassed": 4},
            {**base, "is_chosen": False, "completion": 0.71, "opponents_bypassed": 4},
        ]

    rows = pd.DataFrame(_dec("d1") + _dec("d2"))
    out = vgd.reachability_sweep(rows, thresholds=(0.5, 0.85, 0.9))
    by = {c["threshold"]: c for c in out["curve"]}
    assert by[0.5]["decision_pct_mean"] < 0.5  # far high-EV options invert the signal
    assert by[0.85]["decision_pct_mean"] > 0.5 and by[0.85]["n_decisions"] == 2  # pruned -> responsive
    assert by[0.9]["n_decisions"] == 0  # 0.90 prunes a near option -> < min_options -> dropped
    assert out["recommended_threshold"] == 0.85 and out["shipped_default"] == 0.85


# --- list_gi_refs: GI-availability resolved from the manifest WITHOUT downloading (ADR-052 D14) -----

_GI_MANIFEST = [
    {"id": "m_full", "artifacts": {"a": "m_full_dynamic_events.csv", "b": "m_full_match.json"}},
    {"id": "m_no_meta", "artifacts": {"a": "m_no_meta_dynamic_events.csv"}},  # events but no metadata
    {"id": "m_role", "artifacts": {"events": "e.csv", "metadata": "md.json"}},  # 2026-07 role schema
    {"id": "m_tracking_only", "artifacts": {"t": "tracking.jsonl"}},  # neither -> unavailable
]


def test_list_gi_refs_counts_unavailable_without_downloading(monkeypatch):
    import scripts._loader_pining as lp

    monkeypatch.setattr(lp, "_list_matches", lambda *_a, **_k: _GI_MANIFEST)
    refs, unavailable = vgd.list_gi_refs(token=None, match_ids=None, max_matches=None)

    # A match needs BOTH an events and a metadata artifact (either schema) to be GI-available.
    assert [r.match_id for r in refs] == ["m_full", "m_role"]
    assert unavailable == ["m_no_meta", "m_tracking_only"]  # counted, never silently dropped
    assert all(r.provider == "skillcorner" for r in refs)
    assert refs[0].key == ("skillcorner", "m_full")  # a MatchRef the native for_each keys on


def test_list_gi_refs_respects_match_ids_and_max(monkeypatch):
    import scripts._loader_pining as lp

    monkeypatch.setattr(lp, "_list_matches", lambda *_a, **_k: _GI_MANIFEST)
    refs, unavailable = vgd.list_gi_refs(token=None, match_ids=["m_role", "m_full"], max_matches=1)

    assert [r.match_id for r in refs] == ["m_role"]  # match_ids order, then capped to 1
    assert unavailable == []


def test_a_gi_match_gives_its_options_its_keepers_and_its_season(monkeypatch, tmp_path):
    """One possession of a keeper with three options, from the typed tables."""
    import scripts._loader_pining as lp

    key = {"event_id": ["1_0", "2_0", "3_0", "4_0"], "copy_index": [0] * 4}
    facts = {"period_id": [1] * 4, "team_id": ["7"] * 4, "player_id": ["70", "71", "72", "73"]}
    kinds = {"type": ["player_possession", *["passing_option"] * 3], "frame_id": [10, 12, 12, 12]}
    option = {
        "associated_player_possession_event_id": [None, "1_0", "1_0", "1_0"],
        "player_in_possession_id": [None, "70", "70", "70"],
        "x_start": [-45.0, -20.0, 5.0, 10.0],
        "y_start": [0.0, 10.0, -3.0, 20.0],
        "targeted": [None, False, True, False],
        "xpass_completion": [None, 0.9, 0.5, 0.2],
        "n_opponents_bypassed": [None, 1, 6, 6],
    }
    people = {"player_id": ["70", "71", "72"], "team_id": ["7"] * 3, "position": ["GK", "LB", None]}
    tables = {
        "events": pa.table({**key, "sequence": [0, 1, 2, 3], **facts, **kinds}),
        "events_skillcorner": pa.table({**key, "game_id": ["m"] * 4, **option}),
        "players": pa.table(people),
        "match_information_skillcorner": pa.table({"date_time": [pd.Timestamp("2025-03-02 18:00", tz="UTC")]}),
    }
    asked = []
    monkeypatch.setattr(vgd, "_download_first", lambda dest, artifacts, tries, **_k: dest / tries[0][0])
    monkeypatch.setattr(lp, "_resolve_token", lambda _t: "none")
    monkeypatch.setattr(lp, "typed_tables", lambda provider, paths, *, store: asked.append((provider, store)) or tables)
    item = vgd.load_gi_match(lp.MatchRef("skillcorner", "m", {}), token=None, cache_dir=tmp_path)
    assert asked == [("skillcorner", None)]
    assert item[0] == "m" and item[2:] == (["70"], "2024/2025")
    got = vgd._measure_match(item)
    assert got[["decision_id", "keeper", "team_id", "n_options", "season"]].to_numpy().tolist() == [
        ["1_0", "70", "7", 3, "2024/2025"]
    ]


def test_a_kept_block_names_the_run_that_made_it(tmp_path):
    """A block that is kept two times still names its own run, and not the run that kept it."""
    path = tmp_path / "metrics.json"
    block = {"fidelity": {"decision_value": {"rho": 0.25}}}
    path.write_text(json.dumps({"run_commit": "a1", "verdicts": {"reconstruction": block}}), encoding="utf-8")
    kept = vgd.kept_reconstruction(str(path))
    assert kept == {"run_commit": "a1", **block}
    path.write_text(json.dumps({"run_commit": "b2", "verdicts": {"reconstruction": kept}}), encoding="utf-8")
    assert vgd.kept_reconstruction(str(path)) == kept


def test_the_reconstructed_legs_leave_out_a_decision_of_an_estimated_keeper():
    """A decision with no mark comes from a provider with no flag, or from the options of the provider."""
    marks = pd.array([False, True, pd.NA], dtype="boolean")
    table = pd.DataFrame({"decision_id": [1, 2, 3], "gk_reads_estimate": marks})
    assert vgd._of_seen_keepers(table)["decision_id"].tolist() == [1, 3]
