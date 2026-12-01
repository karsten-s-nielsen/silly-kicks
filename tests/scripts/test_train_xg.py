"""`scripts/train_xg.py`: the fit population, the run-time hold-out, the fit rows, the fold rule and the report (the
library xG spec, docs/superpowers/specs/2026-11-23-library-xg-model-design.md, sections 5.3-5.5 and 7)."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import scripts.train_xg as T

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_EVENTS = _ROOT / "tests" / "datasets" / "statsbomb" / "raw" / "events"


def _ref(mid, comp, date="2021-03-01", home="Home Town", away="Away City"):
    return {
        "match_id": str(mid),
        "competition_id": comp[0],
        "season_id": comp[1],
        "home_team_id": 1,
        "match_date": date,
        "home_team_name": home,
        "away_team_name": away,
    }


def _unit(stem, date, home, away):
    return {"stem": stem, "match_date": date, "home_team_name": home, "away_team_name": away}


_RECENT = (11, 90)  # La Liga 2020/2021
_HISTORIC = (43, 51)  # FIFA World Cup 1974
_WOMEN = (37, 90)  # FA Women's Super League 2020/2021


# ---------------------------------------------------------------------------------------------- the population
def test_the_competition_constants_partition_the_snapshot():
    """The three committed tuples and the youth release are exactly the 80 pairs of the pinned sb_open lock."""
    lock = json.loads((_ROOT / "scripts" / "hf_jobs" / "datasets.lock.json").read_text(encoding="utf-8"))
    snapshot = {tuple(c) for c in lock["sb_open"]["competitions"]}
    men, women = set(T.XG_FIT_COMPETITIONS), set(T.XG_WOMENS_COMPETITIONS)
    assert len(men) == len(T.XG_FIT_COMPETITIONS) == 66 and len(women) == 13
    assert not men & women
    assert set(T.XG_HISTORIC_COMPETITIONS) < men and len(T.XG_HISTORIC_COMPETITIONS) == 19
    assert set(T.XG_HELD_OUT_COMPETITIONS) == {(43, 106)} and (43, 106) in men
    assert snapshot - men - women == {(1470, 274)}  # the FIFA U20 World Cup 1979: youth, in no group
    assert men | women <= snapshot


def test_fit_population_is_the_committed_competitions():
    refs = [_ref(1, _RECENT), _ref(2, _HISTORIC), _ref(3, _WOMEN), _ref(4, (1470, 274)), _ref(5, (999, 1))]
    out = T.hold_out(refs, [])
    assert out["fit"] == ["1", "2"]
    assert out["evaluation"] == ["3"]  # women's: scored for the per-group report, never fit
    assert {T.competition_group(*_RECENT), T.competition_group(*_HISTORIC), T.competition_group(*_WOMEN)} == {
        "men_recent",
        "men_historic",
        "women",
    }
    assert T.competition_group(1470, 274) is None and T.competition_group(999, 1) is None
    assert out["fit_competitions"] == [list(_RECENT), list(_HISTORIC)]  # (competition, season) order


def test_world_cup_2022_never_enters_the_fit():
    out = T.hold_out([_ref(10, (43, 106)), _ref(11, _RECENT)], [])
    assert out["fit"] == ["11"]
    assert out["held_out"] == [{"match_id": "10", "reason": "competition", "units": []}]
    assert "10" not in out["evaluation"]


# ---------------------------------------------------------------------------------------------- the run-time hold-out
@pytest.mark.parametrize(
    ("home", "away"),
    [
        ("Real Betis", "Getafe"),  # the same names
        ("Getafe CF", "Real Betis"),  # the other home/away order, a club suffix
        ("Betis Balompié", "Somewhere Else"),  # one team in common through the alias table
    ],
)
def test_a_tracking_match_is_held_out_at_the_run(home, away):
    refs = [_ref(20, _RECENT, "2021-03-01", "Real Betis", "Getafe"), _ref(21, _RECENT, "2021-03-02")]
    units = [_unit("skillcorner__7", "2021-03-01T20:00:00Z", home, away)]
    out = T.hold_out(refs, units)
    assert out["held_out"] == [{"match_id": "20", "reason": "tracking", "units": ["skillcorner__7"]}]
    assert out["fit"] == ["21"] and out["same_date"] == []


def test_a_same_date_match_is_listed_not_held_out():
    refs = [_ref(30, _RECENT, "2021-03-01", "Real Betis", "Getafe")]
    out = T.hold_out(refs, [_unit("idsse__8", "2021-03-01", "Hertha BSC", "Union Berlin")])
    assert out["fit"] == ["30"] and out["held_out"] == []
    assert out["tracking_units"] == ["idsse__8"]
    # the entry carries what the owner compares: the date and both sides' names as each source spells them
    assert out["same_date"] == [
        {
            "match_id": "30",
            "match_date": "2021-03-01",
            "sb_open_teams": ["Real Betis", "Getafe"],
            "units": [{"stem": "idsse__8", "teams": ["Hertha BSC", "Union Berlin"]}],
        }
    ]


def test_a_unit_without_a_date_holds_out_nothing_and_is_counted():
    out = T.hold_out([_ref(31, _RECENT, "2021-03-01", "Real Betis", "Getafe")], [_unit("x__1", "", "Real Betis", "")])
    assert out["fit"] == ["31"] and out["units_without_meta"] == ["x__1"]
    # a unit the hold-out could not judge is not in the listing the xT-GK cohort checks: the cohort refuses it
    assert out["tracking_units"] == []


def test_team_name_normalisation():
    assert T.normalise_team_name("  Atlético  Madrid ") == T.normalise_team_name("Atletico Madrid") == "atletico madrid"
    assert T.normalise_team_name("Getafe CF") == T.normalise_team_name("getafe")
    assert T.normalise_team_name("Betis Balompié") == T.normalise_team_name("Real Betis")  # the alias table
    assert T.normalise_team_name("Real Madrid CF W") != T.normalise_team_name("Real Madrid")  # a women's side stays
    assert T.normalise_team_name("") == ""


# ---------------------------------------------------------------------------------------------- the fit rows
def _fixture(mid="3754058"):
    from scripts._sb_open_data import open_data_actions

    events = json.loads((_EVENTS / f"{mid}.json").read_text(encoding="utf-8"))
    home = int(next(e["team"]["id"] for e in events if e["type"]["name"] == "Starting XI"))
    return open_data_actions(events, mid, home), events


def test_penalties_and_shootout_shots_leave_the_fit():
    actions, events = _fixture()
    from silly_kicks.spadl import config as spadlconfig

    shot = spadlconfig.actiontype_id["shot"]
    shot_ids = actions.loc[actions["type_id"] == shot, "original_event_id"].astype(str).tolist()
    moved = shot_ids[0]  # plant a shoot-out shot: period 5 in both the actions and the raw event
    actions.loc[actions["original_event_id"].astype(str) == moved, "period_id"] = 5
    next(e for e in events if e["id"] == moved)["period"] = 5
    rows = T.shot_rows(actions, events, match_id="3754058", group="men_recent")
    assert set(rows["kind"]) == {"open", "penalty", "shootout"}
    assert (rows["kind"] == "penalty").sum() == 1 and (rows["kind"] == "shootout").sum() == 1
    fit = T.fit_rows(rows, "geometric")
    assert set(fit["kind"]) == {"open"}
    assert len(fit) == len(rows) - 2
    assert set(rows.loc[rows["kind"] == "shootout", "raw_kind"]) == {"shootout"}  # the independent count sees it
    assert set(rows.loc[rows["kind"] == "penalty", "raw_kind"]) == {"penalty"}


def test_context_fit_uses_shots_with_a_keeper_in_the_freeze_frame():
    actions, events = _fixture()
    shots = [e for e in events if e["type"]["name"] == "Shot" and e["shot"].get("freeze_frame")]
    no_keeper = shots[0]
    no_keeper["shot"]["freeze_frame"] = [
        p for p in no_keeper["shot"]["freeze_frame"] if p.get("teammate") or p["position"]["name"] != "Goalkeeper"
    ]
    rows = T.shot_rows(actions, events, match_id="3754058", group="men_recent")
    geo, ctx = T.fit_rows(rows, "geometric"), T.fit_rows(rows, "shot_context")
    eid = rows["original_event_id"].astype(str)
    assert (eid == no_keeper["id"]).sum() == 1
    assert no_keeper["id"] in set(geo["original_event_id"].astype(str))
    assert no_keeper["id"] not in set(ctx["original_event_id"].astype(str))
    assert 0 < len(ctx) < len(geo)
    from silly_kicks.xg import XG_CONTEXT_FEATURES

    assert np.isfinite(ctx[list(XG_CONTEXT_FEATURES)].to_numpy(dtype=float)).all()


def test_the_label_and_the_independent_count_agree_on_a_clean_match():
    actions, events = _fixture("7584")
    rows = T.shot_rows(actions, events, match_id="7584", group="men_recent")
    fit = T.fit_rows(rows, "geometric")
    raw_goals = sum(
        1
        for e in events
        if e["type"]["name"] == "Shot"
        and e["shot"]["type"]["name"] != "Penalty"
        and e["period"] != 5
        and e["shot"]["outcome"]["name"] == "Goal"
    )
    assert int(fit["goal"].sum()) == raw_goals == T.independent_goal_count(rows, "geometric") == 5


def _count_rows(**over):
    """Four open-play shots with usable scenes (two goals), a penalty and a shoot-out goal; ``over`` sets columns."""
    base = {
        "kind": ["open", "open", "open", "open", "penalty", "shootout"],
        "goal": [1, 1, 0, 0, 1, 1],
        "raw_kind": ["open", "open", "open", "open", "penalty", "shootout"],
        "raw_goal": [1, 1, 0, 0, 1, 1],
    }
    base.update(over)
    rows = pd.DataFrame(base)
    from silly_kicks.xg import XG_CONTEXT_FEATURES

    for f in XG_CONTEXT_FEATURES:
        rows[f] = 1.0
    return rows


def test_the_independent_count_equals_n_positive_on_a_clean_label():
    rows = _count_rows()
    for variant in ("geometric", "shot_context"):
        assert int(T.fit_rows(rows, variant)["goal"].sum()) == T.independent_goal_count(rows, variant) == 2


def test_the_independent_count_covers_exactly_the_fit_shots():
    """A goal with no usable scene (an Olympic goal from behind the goal line, or a freeze frame without one keeper)
    is out of the shot-context fit and out of its count; the geometric variant keeps it in both."""
    rows = _count_rows()
    rows.loc[1, "keeper_line_distance"] = np.nan
    assert int(T.fit_rows(rows, "shot_context")["goal"].sum()) == T.independent_goal_count(rows, "shot_context") == 1
    assert int(T.fit_rows(rows, "geometric")["goal"].sum()) == T.independent_goal_count(rows, "geometric") == 2


@pytest.mark.parametrize(
    ("over", "why"),
    [
        ({"goal": [1, 1, 1, 0, 1, 1]}, "the label takes in an own goal the raw event does not score for the shooter"),
        ({"kind": ["open", "open", "open", "open", "open", "shootout"]}, "the label takes in a penalty as open play"),
        ({"kind": ["open", "open", "open", "open", "penalty", "open"]}, "the label takes in a shoot-out shot"),
    ],
)
def test_the_independent_count_breaks_on_a_label_error(over, why):
    rows = _count_rows(**over)
    assert int(T.fit_rows(rows, "geometric")["goal"].sum()) != T.independent_goal_count(rows, "geometric"), why


# ---------------------------------------------------------------------------------------------- folds and forms
def test_match_folds_are_deterministic_by_sorted_match():
    folds = T.match_folds(["b", "a", "c", "a", "d", "e", "f"], k=3)
    assert folds == {"a": 0, "b": 1, "c": 2, "d": 0, "e": 1, "f": 2}


@pytest.mark.parametrize(
    ("d", "wins"),
    [
        ([0.020, 0.030, 0.025, 0.020, 0.030], True),  # mean 0.025 > sd 0.005
        ([0.010, -0.010, 0.020, 0.000, 0.005], False),  # mean 0.005 <= sd 0.011
        ([0.0, 0.0, 0.0], False),  # mean == sd: the simpler form stays
        ([0.0, 0.03, 0.01], False),  # mean 0.0133 <= sample sd 0.0153 (the population sd 0.0125 would win)
        ([-0.02, -0.03, -0.025], False),  # the boosted form is worse
        ([0.5], False),  # one fold has no spread: the simpler form stays
    ],
)
def test_fold_rule(d, wins):
    assert T.boosted_wins(d) is wins


def _toy_rows(n_matches=10, per=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        for i in range(per):
            dist = rng.uniform(5, 30)
            angle = rng.uniform(0.1, 1.2)
            p = 1 / (1 + np.exp(-(1.5 - 0.15 * dist + 1.2 * angle)))
            rows.append(
                {
                    "match_id": f"m{m:02d}",
                    "action_id": i,
                    "group": "men_recent" if m < n_matches - 2 else "men_historic",
                    "kind": "open",
                    "goal": int(rng.random() < p),
                    "distance": dist,
                    "goal_angle": angle,
                    "distance_x_angle": dist * angle,
                    "is_header": float(rng.random() < 0.15),
                    "is_free_kick": float(rng.random() < 0.05),
                    "keeper_line_distance": rng.uniform(0, 5),
                    "keeper_lane_distance": rng.uniform(0, 3),
                    "open_goal_fraction": rng.uniform(0, 1),
                    "defenders_in_cone": float(rng.integers(0, 4)),
                    "nearest_defender_distance": rng.uniform(0.5, 10),
                    "raw_kind": "open",
                    "raw_goal": 0,
                }
            )
    df = pd.DataFrame(rows)
    df["raw_goal"] = df["goal"]
    return df


def test_form_comparison_uses_the_same_shots_and_folds(monkeypatch):
    pytest.importorskip("xgboost")
    from silly_kicks.xg import XGModel

    seen: list[tuple[str, str, tuple]] = []
    real_fit = XGModel.fit

    def spy(self, features, goals, *, form="logistic"):
        seen.append((self.variant, form, tuple(features.index)))
        return real_fit(self, features, goals, form=form)

    monkeypatch.setattr(XGModel, "fit", spy)
    rows = _toy_rows()
    folds = T.match_folds(rows["match_id"], k=T.XG_CV_FOLDS)
    out = T.compare_forms(rows, folds)
    fits = {(v, f): [ix for vv, ff, ix in seen if (vv, ff) == (v, f)] for v, f in T._COMPARED}
    assert {len(ix) for ix in fits.values()} == {T.XG_CV_FOLDS}
    # the same training rows, fold by fold, for both forms and for the geometric variant of the bar
    assert fits[("shot_context", "logistic")] == fits[("shot_context", "boosted")] == fits[("geometric", "logistic")]
    assert all({"logistic", "boosted", "geometric"} <= set(f) for f in out["folds"])
    assert [f["n_test"] for f in out["folds"]] == [
        int((rows["match_id"].map(folds) == k).sum()) for k in range(T.XG_CV_FOLDS)
    ]
    assert out["form"] == ("boosted" if T.boosted_wins(out["d"]) else "logistic")
    assert len(out["d"]) == T.XG_CV_FOLDS


# ---------------------------------------------------------------------------------------------- the report
def test_penalty_rate_counts_the_fit_population_penalties():
    rows = pd.DataFrame(
        {
            "match_id": ["a", "a", "b", "c", "c", "d"],
            "group": ["men_recent", "men_recent", "men_historic", "women", "men_recent", "men_recent"],
            "kind": ["penalty", "penalty", "penalty", "penalty", "shootout", "open"],
            "goal": [1, 0, 1, 1, 1, 1],
        }
    )
    assert T.penalty_rate(rows) == {"rate": 2 / 3, "n_penalties": 3, "n_goals": 2}


def test_penalty_rate_without_a_penalty_refuses():
    with pytest.raises(ValueError, match="no penalty"):
        T.penalty_rate(pd.DataFrame({"match_id": ["a"], "group": ["men_recent"], "kind": ["open"], "goal": [1]}))


def test_report_holds_the_fit_population_and_the_reproduction_inputs():
    rows = _toy_rows()
    rows.loc[rows.index[:4], ["kind", "raw_kind"]] = "penalty"
    women = _toy_rows(n_matches=2, seed=1).assign(group="women", match_id=lambda d: "w" + d["match_id"])
    rows = pd.concat([rows, women], ignore_index=True)
    holdout = {
        "fit": sorted(rows.loc[rows["group"] != "women", "match_id"].unique().tolist()),
        "evaluation": ["wm00", "wm01"],
        "fit_competitions": [[11, 90]],
        "held_out": [{"match_id": "z", "reason": "competition", "units": []}],
        "same_date": [
            {
                "match_id": "m03",
                "match_date": "2021-03-01",
                "sb_open_teams": ["A", "B"],
                "units": [{"stem": "skillcorner__1", "teams": ["C", "D"]}],
            }
        ],
        "units_without_meta": [],
        "tracking_units": ["idsse__2", "skillcorner__1"],
    }
    geo = T.fit_variant(rows, "geometric", form="logistic")
    ctx = T.fit_variant(rows, "shot_context", form="logistic")
    fit_data = {"name": "sb_open", "repo": "statsbomb/open-data", "revision": "4b73468f"}
    fits = {"geometric": geo, "shot_context": ctx}
    report = T.build_report(rows, holdout, fits, prov={"commit": "c0ffee", "dirty": 0}, fit_data=fit_data)
    assert report["fit_match_ids"] == holdout["fit"] and report["fit_competitions"] == [[11, 90]]
    assert report["held_out"] == holdout["held_out"] and report["same_date"] == holdout["same_date"]
    assert report["tracking_units"] == holdout["tracking_units"]
    for variant in ("geometric", "shot_context"):
        r = report["variants"][variant]
        fit = T.fit_rows(rows[rows["group"] != "women"], variant)
        assert r["n_rows"] == len(fit) and r["n_positive"] == int(fit["goal"].sum())
        assert r["independent_goal_count"] == int(fit["raw_goal"].sum()) == r["n_positive"]
        assert r["positive_rate"] == pytest.approx(r["n_positive"] / r["n_rows"])
        assert 0.0 < r["pr_auc"] <= 1.0
        assert set(r["skill_by_group"]) == {"men_recent", "men_historic", "women"}
        for g in r["skill_by_group"].values():
            assert {"n", "n_goals", "log_loss", "brier", "auc", "base_rate_log_loss"} <= set(g)
        assert r["artifact"]["sha256"]["model.json"]
        assert {"brier_skill", "log_loss_skill", "pr_auc_lift", "bootstrap", "by_provider"} <= set(r["skill"])
        assert set(r["skill"]["by_provider"]) == {"statsbomb"} and 1 <= r["n_usable_folds"] <= T.XG_CV_FOLDS
        from silly_kicks.tracking._artifact_integrity import skill_gates

        assert len(skill_gates(r)) == 9  # the ADR-131 gates read the variant's block as it stands
    assert report["penalty"] == T.penalty_rate(rows)
    assert report["training_commit"] == "c0ffee"
    assert report["fit_data"] == fit_data  # the open-data identity of the fit, read into each xT-GK provenance


# ---------------------------------------------------------------------------------------------- tokens
def test_competition_list_and_holdout_join_the_stage_token(monkeypatch):
    from scripts._stages import compute_tokens

    params = {"dataset": "sb_open", "probe_dataset": "tc", "cache_dir": None, "max_matches": None}
    ident = {"name": "sb_open", "revision": "r"}

    def tokens(probe_identity):
        return compute_tokens(T.PIPELINE, params, "code", ident, dataset_identities={"probe_dataset": probe_identity})[
            1
        ]

    base = tokens({"name": "tc", "revision": "a"})
    assert tokens({"name": "tc", "revision": "b"})["shots"] != base["shots"]  # another hold-out input
    monkeypatch.setattr(T, "XG_FIT_COMPETITIONS", T.XG_FIT_COMPETITIONS[:-1])
    assert tokens({"name": "tc", "revision": "a"})["shots"] != base["shots"]  # another competition tuple
