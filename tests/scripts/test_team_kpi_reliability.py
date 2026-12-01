"""Pure reliability-reduce kernels for the TF-52 team-KPI reliability driver (owner-run corpus, CI kernels)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts._sb_open_data import assert_statsbomb_open_data_mode
from scripts.validate_team_kpi_reliability import (
    _shape_pappalardo_event,
    aggregate_possession_ground_truth,
    compare_providers,
    icc1,
    reduce_possession_ground_truth,
    reduce_reliability,
    split_half_reliability,
    type_ii_slope,
)


def _synthetic(seed: int = 0) -> pd.DataFrame:
    """6 teams x 8 matches: a 'reliable' KPI carries team structure; 'noise' has none."""
    rng = np.random.default_rng(seed)
    teams = [f"t{i}" for i in range(6)]
    team_level = {t: float(rng.normal(0.0, 2.0)) for t in teams}
    rows = []
    for t in teams:
        for m in range(8):
            rows.append(
                {
                    "team_id": t,
                    "game_id": f"{t}_g{m}",
                    "reliable": team_level[t] + float(rng.normal(0.0, 0.25)),
                    "noise": float(rng.normal(0.0, 2.0)),
                }
            )
    return pd.DataFrame(rows)


def test_icc1_separates_structured_from_noise():
    df = _synthetic()
    icc_reliable = icc1(df["reliable"].to_numpy(), df["team_id"].to_numpy())
    icc_noise = icc1(df["noise"].to_numpy(), df["team_id"].to_numpy())
    assert icc_reliable > 0.7
    assert icc_noise < 0.3


def test_split_half_reliability_recovers_structure():
    df = _synthetic()
    assert split_half_reliability(df, "reliable")["r"] > 0.7
    assert split_half_reliability(df, "reliable")["n_teams"] == 6
    # noise has no per-team structure -> low correlation
    assert split_half_reliability(df, "noise")["r"] < 0.5


def test_type_ii_slope_known_value():
    x = np.linspace(0, 10, 50)
    y = 2.0 * x
    assert abs(type_ii_slope(x, y) - 2.0) < 1e-9
    # perfectly anti-correlated -> negative slope
    assert type_ii_slope(x, -3.0 * x) < 0


def test_reduce_reliability_structure_and_values():
    df = _synthetic()
    out = reduce_reliability(df, ["reliable", "noise", "not_a_column"])
    assert out["n_teams"] == 6 and out["n_matches"] == 48
    assert "not_a_column" not in out["per_kpi"]  # absent columns skipped
    assert out["per_kpi"]["reliable"]["icc"] > 0.7
    assert out["per_kpi"]["reliable"]["split_half_r"] > 0.7
    assert out["per_kpi"]["reliable"]["n_observed"] == 48


def test_reduce_reliability_empty():
    out = reduce_reliability(pd.DataFrame(columns=["team_id", "game_id"]), ["reliable"])
    assert out == {"n_teams": 0, "n_matches": 0, "per_kpi": {}}


def test_aggregate_possession_ground_truth():
    per_match = [
        {"recall": 0.9, "precision": 0.4, "f1": 0.55},
        {"recall": 0.8, "precision": 0.5, "f1": 0.62},
    ]
    agg = aggregate_possession_ground_truth(per_match)
    assert agg["n_matches"] == 2
    assert abs(agg["recall_mean"] - 0.85) < 1e-9
    assert np.isnan(aggregate_possession_ground_truth([])["f1_mean"])


def test_reduce_possession_ground_truth_dedups_per_match():
    # 2 matches, 2 team rows each; poss_* repeated on both rows of a match -> deduped per game_id.
    df = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g2", "g2"],
            "team_id": [1, 2, 3, 4],
            "poss_recall": [0.9, 0.9, 0.8, 0.8],
            "poss_precision": [0.4, 0.4, 0.5, 0.5],
            "poss_f1": [0.55, 0.55, 0.62, 0.62],
        }
    )
    agg = reduce_possession_ground_truth(df)
    assert agg["n_matches"] == 2
    assert abs(agg["recall_mean"] - 0.85) < 1e-9
    # no possession columns (e.g. Wyscout, no native id) -> empty
    assert reduce_possession_ground_truth(pd.DataFrame({"game_id": [1], "team_id": [1]}))["n_matches"] == 0


def test_compare_providers_poolable_and_not():
    reports = {
        "statsbomb": {"reliability": {"per_kpi": {"ppda": {"icc": 0.60, "split_half_r": 0.7}, "noise": {"icc": 0.01}}}},
        "wyscout": {"reliability": {"per_kpi": {"ppda": {"icc": 0.55, "split_half_r": 0.6}, "noise": {"icc": -0.30}}}},
    }
    out = compare_providers(reports)
    assert out["n_providers"] == 2
    assert out["per_kpi"]["ppda"]["poolable"] is True  # 0.60 vs 0.55: same sign, spread 0.05 < 0.20
    assert out["per_kpi"]["noise"]["poolable"] is False  # 0.01 vs -0.30: opposite sign
    assert compare_providers({"statsbomb": reports["statsbomb"]})["per_kpi"] == {}  # single provider


def test_shape_pappalardo_event_matches_wyscout_contract():
    from silly_kicks.spadl.wyscout import EXPECTED_INPUT_COLUMNS

    e = {
        "matchId": 2576335,
        "id": 111,
        "matchPeriod": "2H",
        "eventSec": 12.5,
        "teamId": 1609,
        "playerId": 25413,
        "eventId": 8,
        "subEventId": 85,
        "positions": [{"x": 49, "y": 49}, {"x": 31, "y": 78}],
        "tags": [{"id": 1801}],
    }
    row = _shape_pappalardo_event(e)
    assert set(row) == EXPECTED_INPUT_COLUMNS  # exactly the wyscout input contract
    assert row["game_id"] == 2576335 and row["event_id"] == 111
    assert row["period_id"] == 2 and row["milliseconds"] == 12500
    assert row["team_id"] == 1609 and row["player_id"] == 25413
    assert row["type_id"] == 8 and row["subtype_id"] == 85
    assert row["positions"] == [{"x": 49, "y": 49}, {"x": 31, "y": 78}]
    assert row["tags"] == [{"id": 1801}]


def test_assert_statsbomb_open_data_mode_fails_closed_on_credentials(monkeypatch):
    # no credentials -> open-data (public) mode -> no raise
    monkeypatch.delenv("SB_USERNAME", raising=False)
    monkeypatch.delenv("SB_PASSWORD", raising=False)
    assert_statsbomb_open_data_mode()
    # credentials set -> statsbombpy would pull the PRIVATE API -> fail closed
    monkeypatch.setenv("SB_USERNAME", "someone")
    with pytest.raises(SystemExit, match="public-only"):
        assert_statsbomb_open_data_mode()


def test_wyscout_refs_reject_a_non_public_competition(tmp_path):
    # a snapshot file naming a competition outside the public Pappalardo set fails closed.
    from scripts.validate_team_kpi_reliability import wyscout_refs

    (tmp_path / "matches_PrivateLeague.json").write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="public-only"):
        wyscout_refs(tmp_path)


def test_wyscout_refs_are_one_unit_per_public_competition(tmp_path):
    from scripts._toy_corpora import PAPPALARDO_TOY_TEAMS, build_pappalardo
    from scripts.validate_team_kpi_reliability import wyscout_refs

    build_pappalardo(tmp_path)
    refs = wyscout_refs(tmp_path)
    assert [r.key for r in refs] == [("wyscout", "England"), ("wyscout", "Italy")]
    assert refs[0].files == ("events_England.json", "matches_England.json")
    n = {c: len(t) * (len(t) - 1) // 2 for c, t in PAPPALARDO_TOY_TEAMS.items()}
    assert [len(r.match_ids) for r in refs] == [n["England"], n["Italy"]]
    # the global cap and the pin select matches in competition order, then match order
    capped = wyscout_refs(tmp_path, max_matches=n["England"] + 2)
    assert [len(r.match_ids) for r in capped] == [n["England"], 2]
    pinned = wyscout_refs(tmp_path, match_ids=[refs[1].match_ids[0]])
    assert [r.key for r in pinned] == [("wyscout", "Italy")] and len(pinned[0].match_ids) == 1


def test_wyscout_competition_actions_convert_each_kept_match(tmp_path):
    import json

    from scripts._toy_corpora import build_pappalardo
    from scripts.validate_team_kpi_reliability import wyscout_competition_actions

    build_pappalardo(tmp_path)
    events = json.loads((tmp_path / "events_Italy.json").read_text(encoding="utf-8"))
    matches = json.loads((tmp_path / "matches_Italy.json").read_text(encoding="utf-8"))
    keep = [str(m["wyId"]) for m in matches][:2]
    out = list(wyscout_competition_actions(events, matches, keep=keep))
    assert [mid for mid, _ in out] == keep
    assert all(len(a) and set(a["game_id"].astype(str)) == {mid} for mid, a in out)


def _kpi_run(tmp_path, params, *, open_data=False):
    """The pipeline on the module's toy (the Pappalardo snapshot ``toywys`` and the open-data tree); the StatsBomb
    leg serves the open-data tree itself (the module is not an open-data-only toy)."""
    import contextlib
    import json

    from scripts import validate_team_kpi_reliability as K
    from scripts._toy_corpora import _OPEN_DATA_DIR, build_toy_for, serve_open_data
    from tests.scripts._stage_harness import export, run_in_process

    data = build_toy_for(K.PIPELINE.module, tmp_path / "data")
    with contextlib.ExitStack() as stack:
        mp = stack.enter_context(pytest.MonkeyPatch.context())
        if open_data:
            mp.setenv("SILLY_KICKS_OPEN_DATA_BASE", stack.enter_context(serve_open_data(data / _OPEN_DATA_DIR)))
        ctx = run_in_process(K.PIPELINE, params, store=tmp_path / "s", data_root=data)
        out = export(ctx, tmp_path / "out")
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def test_the_wyscout_leg_pipeline(tmp_path):
    m = _kpi_run(tmp_path, ["--provider", "wyscout", "--dataset", "toywys"])
    assert m["input_contract"]["provider"] == "wyscout"
    assert m["verdicts"]["reliability"]["n_matches"] == 21 and m["verdicts"]["reliability"]["n_teams"] == 10
    assert m["run_commit"]


def test_the_statsbomb_leg_pipeline(tmp_path):
    pytest.importorskip("statsbombpy")
    from tests._statsbombpy_guard import preserved_open_data_paths

    with preserved_open_data_paths():
        m = _kpi_run(tmp_path, ["--provider", "statsbomb"], open_data=True)
    assert m["input_contract"]["provider"] == "statsbomb" and m["verdicts"]["reliability"]["n_matches"] > 0


def test_compare_joins_two_provider_reports_locally(tmp_path):
    import json

    from scripts.validate_team_kpi_reliability import compare_main

    for prov, icc in (("statsbomb", 0.5), ("wyscout", 0.55)):
        (tmp_path / prov).mkdir()
        (tmp_path / prov / "metrics.json").write_text(
            json.dumps(
                {
                    "input_contract": {"provider": prov},
                    "verdicts": {"reliability": {"per_kpi": {"ppda": {"icc": icc, "split_half_r": 0.6}}}},
                }
            ),
            encoding="utf-8",
        )
    a, b = (str(tmp_path / p / "metrics.json") for p in ("statsbomb", "wyscout"))
    assert compare_main(["--compare", a, b, "--out", str(tmp_path / "cmp"), "--allow-dirty"]) == 0
    doc = json.loads((tmp_path / "cmp" / "comparison.json").read_text(encoding="utf-8"))
    assert "ppda" in json.dumps(doc["comparison"])
