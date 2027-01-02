"""The shots and the matches that the xG trainer reads (``scripts/train_xg.py``)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import train_xg as trainer
from scripts._stages import build_parser
from scripts._toy_corpora import build_open_data
from scripts.hf_jobs.campaign import load_campaign
from silly_kicks.ingest.statsbomb import read_statsbomb_match
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.xg import XG_FEATURES, out_of_fold_xg
from tests.xg.test_xg import made_shots


def test_a_match_gives_one_row_for_each_shot_of_its_events_with_the_goal(tmp_path):
    data = build_open_data(tmp_path, match_ids=["7298"], heavy_first=False) / "data"
    events = json.loads((data / "events" / "7298.json").read_text(encoding="utf-8"))
    shots = [e["shot"] for e in events if e["type"]["name"] == "Shot" and e["period"] < 5]
    match = read_statsbomb_match(data / "matches" / "43" / "106.json", data / "events" / "7298.json", match_id="7298")
    rows = trainer.shot_rows(match.tables)
    assert (len(rows), int(rows["goal"].sum())) == (len(shots), sum(s["outcome"]["name"] == "Goal" for s in shots))
    assert rows["is_header"].sum() == sum(s["body_part"]["name"] == "Head" for s in shots)
    keepers = [
        sum(p["position"]["name"] == "Goalkeeper" and not p["teammate"] for p in s["freeze_frame"]) for s in shots
    ]
    assert rows[list(XG_FEATURES["players"])].notna().all(axis=1).tolist() == [n == 1 for n in keepers]


def test_the_shoot_out_is_no_part_of_the_rows(tmp_path, monkeypatch):
    data = build_open_data(tmp_path, match_ids=["7298"], heavy_first=False) / "data"
    match = read_statsbomb_match(data / "matches" / "43" / "106.json", data / "events" / "7298.json", match_id="7298")
    actions, n = trainer.to_actions(match.tables), len(trainer.shot_rows(match.tables))
    last = (
        actions["time_seconds"]
        .where(actions["period_id"].eq(2) & actions["type_id"].eq(spadlconfig.actiontype_id["shot"]))
        .idxmax()
    )
    monkeypatch.setattr(
        trainer,
        "to_actions",
        lambda tables: actions.assign(period_id=actions["period_id"].where(actions.index != last, 5)),
    )
    assert len(trainer.shot_rows(match.tables)) == n - 1


def test_the_corpus_is_the_senior_releases_of_men_or_of_women_without_the_world_cup_2022(monkeypatch):
    kinds = {(2, 27): ("male", False), (37, 4): ("female", False), (43, 106): ("male", False), (1, 1): ("male", True)}
    listed = [
        {"competition_id": c, "season_id": s, "competition_gender": gender, "competition_youth": youth}
        for (c, s), (gender, youth) in kinds.items()
    ]
    refs = [{"competition_id": c, "season_id": s, "match_id": str(c)} for c, s in kinds]
    found = {"competitions": [list(k) for k in kinds], "refs": refs}
    monkeypatch.setattr(trainer.od, "refs_work", lambda key, ctx: json.loads(json.dumps(found)))
    monkeypatch.setattr(trainer.sbod, "_open_competitions", lambda root: listed)
    men, women, one = (
        SimpleNamespace(params={"all_competitions": every, "women": flag, "cache_dir": None})
        for every, flag in ((True, False), (True, True), (False, False))
    )
    assert trainer._refs_work("only", men) == {"competitions": [[2, 27]], "refs": refs[:1]}
    assert trainer._refs_work("only", women) == {"competitions": [[37, 4]], "refs": refs[1:2]}
    assert trainer._refs_work("only", one) == found  # a release that the call names is read as it is


def test_the_campaign_fits_the_men_and_the_women():
    spec = trainer.ADAPTER.spec
    parser, base = build_parser(trainer.PIPELINE), (*spec.base_args, "--plan", "--store", "s")
    given = {b.variant: parser.parse_args([*base, *b.run_args]) for b in spec.builds}
    (job,) = (j for j in load_campaign("scripts/hf_jobs/campaigns/refit.toml").jobs if j.job == "xg")
    assert [given[v].women for v in job.variants] == [False, True]


def test_the_metrics_of_both_variants_are_of_the_same_shots():
    rows, goals = made_shots("players")
    n = range(len(rows))
    rows = rows.assign(goal=goals, game_id=[str(i % 7) for i in n], after_set_piece=[float(i % 3 == 0) for i in n])
    rows.loc[rows.index[~rows["is_penalty"]][0], "keeper_line_distance"] = float("nan")
    place, players = (trainer.metrics(rows, variant) for variant in ("place", "players"))
    assert place["n_shots"] == players["n_shots"] == int((~rows["is_penalty"]).sum()) - 1
    assert place["log_loss"] < place["log_loss_of_the_goal_rate"]
    assert place["acceptance"]["brier_beats_base_rate"]
    shots = rows[~rows["is_penalty"]].dropna()
    after = shots["after_set_piece"].eq(1)
    for variant, of in (("place", place), ("players", players)):  # each score is of its own variant
        xg = out_of_fold_xg(shots, shots["goal"], shots["game_id"], variant=variant)
        assert of["goals_after_a_set_piece"] == shots["goal"][after].sum()
        assert of["xg_after_a_set_piece"] == pytest.approx(xg[after].sum(), rel=1e-12)
