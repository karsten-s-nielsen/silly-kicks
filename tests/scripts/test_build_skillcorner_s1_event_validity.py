"""Task 0 driver tests (spec 2026-09-22 section 8): the SkillCorner S1 event-validity measurement.

The driver is an ADR-128 pipeline (refit 4.144.0): the statistic kernels and the reduce are tested on plain data,
and the pipeline on its staged toy (six synthetic SkillCorner matches, `scripts._toy_corpora._s1_toy`).
"""

from __future__ import annotations

import ast
import json
import pathlib

import pandas as pd
import pytest

import scripts.build_skillcorner_s1_event_validity as drv
from silly_kicks.spadl import config as spadlconfig


def _anchored_row(*, game_id, team_id, period_id, type_name, start_x):
    return {
        "game_id": str(game_id),
        "team_id": team_id,
        "period_id": period_id,
        "type_id": spadlconfig.actiontype_id[type_name],
        "start_x": float(start_x),
        "start_y": 34.0,
    }


# --- Step 1: anchored-consistency statistic ------------------------------------------------


def test_own_half_anchored_consistent_below_halfway():
    """goalkick / clearance are consistent iff start_x < 52.5 (action-LTR own half)."""
    actions = pd.DataFrame(
        [
            _anchored_row(game_id="m", team_id="A", period_id=1, type_name="goalkick", start_x=10.0),
            _anchored_row(game_id="m", team_id="A", period_id=1, type_name="clearance", start_x=90.0),
        ]
    )
    anchored = drv.anchored_consistency(actions)
    consistent = dict(zip(anchored["type_name"], anchored["consistent"], strict=True))
    assert consistent == {"goalkick": True, "clearance": False}


def test_attacking_half_anchored_consistent_above_halfway():
    """shot / corner_short / corner_crossed are consistent iff start_x > 52.5."""
    actions = pd.DataFrame(
        [
            _anchored_row(game_id="m", team_id="A", period_id=1, type_name="shot", start_x=95.0),
            _anchored_row(game_id="m", team_id="A", period_id=1, type_name="corner_short", start_x=5.0),
            _anchored_row(game_id="m", team_id="A", period_id=1, type_name="corner_crossed", start_x=104.0),
        ]
    )
    anchored = drv.anchored_consistency(actions)
    consistent = dict(zip(anchored["type_name"], anchored["consistent"], strict=True))
    assert consistent == {"shot": True, "corner_short": False, "corner_crossed": True}


def test_non_anchored_types_are_dropped():
    """A pass / dribble carries no half-of-the-pitch law, so it is not scored."""
    actions = pd.DataFrame(
        [
            _anchored_row(game_id="m", team_id="A", period_id=1, type_name="pass", start_x=10.0),
            _anchored_row(game_id="m", team_id="A", period_id=1, type_name="dribble", start_x=90.0),
            _anchored_row(game_id="m", team_id="A", period_id=1, type_name="goalkick", start_x=10.0),
        ]
    )
    anchored = drv.anchored_consistency(actions)
    assert list(anchored["type_name"]) == ["goalkick"]


def test_cell_counts_group_by_team_and_period_and_score_at_five():
    """A cell is (game, team, period); n = anchored actions, k = consistent; scored iff n >= 5."""
    rows = [_anchored_row(game_id="m", team_id="A", period_id=1, type_name="goalkick", start_x=10.0) for _ in range(4)]
    rows += [_anchored_row(game_id="m", team_id="A", period_id=1, type_name="clearance", start_x=95.0)]  # wrong side
    rows += [_anchored_row(game_id="m", team_id="B", period_id=1, type_name="shot", start_x=95.0) for _ in range(3)]
    anchored = drv.anchored_consistency(pd.DataFrame(rows))
    cells = {(r["team_id"], r["period_id"]): r for r in drv.cell_counts(anchored).to_dict("records")}
    a = cells[("A", 1)]
    assert (a["n"], a["k"], a["scored"]) == (5, 4, True)
    b = cells[("B", 1)]
    assert (b["n"], b["k"], b["scored"]) == (3, 3, False)


# --- Step 2: reversal + boundary statistics (both sides of the band) ------------------------


def _cell(type_name, start_xs):
    rows = [_anchored_row(game_id="m", team_id="A", period_id=1, type_name=type_name, start_x=x) for x in start_xs]
    return drv.anchored_consistency(pd.DataFrame(rows))


def test_reversed_cell_fires_both_conjuncts_its_twin_does_not():
    p_t = {"goalkick": 0.9}
    good = _cell("goalkick", [10.0] * 6)  # all own-half consistent: k=6
    mirror = _cell("goalkick", [95.0] * 6)  # reflected across 52.5: k=0
    assert drv.cell_is_reversed(mirror, p_t=p_t, m=1) is True
    assert drv.cell_is_reversed(good, p_t=p_t, m=1) is False


def test_reversal_needs_significance_not_just_minority():
    """k/n < 0.5 alone is not enough: a tiny, weak minority must not be called reversed."""
    p_t = {"goalkick": 0.55}
    cell = _cell("goalkick", [95.0, 95.0, 95.0, 10.0, 10.0])  # k=2, n=5, k/n=0.4 but weak
    # P(K<=2 | 5 Bernoulli(0.55)) is not < 0.05, so not reversed despite the minority.
    assert drv.cell_is_reversed(cell, p_t=p_t, m=1) is False


def test_cell_null_cdf_matches_brute_force_enumeration():
    import itertools

    cell = drv.anchored_consistency(
        pd.DataFrame(
            [
                _anchored_row(game_id="m", team_id="A", period_id=1, type_name="goalkick", start_x=10.0),
                _anchored_row(game_id="m", team_id="A", period_id=1, type_name="goalkick", start_x=95.0),
                _anchored_row(game_id="m", team_id="A", period_id=1, type_name="shot", start_x=95.0),
            ]
        )
    )
    p_t = {"goalkick": 0.9, "shot": 0.6}
    probs = [0.9, 0.9, 0.6]
    k = int(cell["consistent"].sum())
    brute = 0.0
    for combo in itertools.product([0, 1], repeat=3):
        if sum(combo) <= k:
            prob = 1.0
            for bit, p in zip(combo, probs, strict=True):
                prob *= p if bit else (1.0 - p)
            brute += prob
    assert drv.cell_null_cdf(cell, p_t=p_t) == pytest.approx(brute)


def test_boundary_pileup_flags_a_clamped_match_not_its_clean_twin():
    passing_b = [0.0, 0.001, 0.002, 0.0]
    tau = drv.boundary_tau(passing_b)
    assert tau == pytest.approx(0.05)  # 3 * q99.9 is tiny, so the 0.05 floor wins

    def _open_play(start_xs, start_ys):
        rows = []
        for x, y in zip(start_xs, start_ys, strict=True):
            r = _anchored_row(game_id="m", team_id="A", period_id=1, type_name="pass", start_x=x)
            r["start_y"] = float(y)
            rows.append(r)
        return pd.DataFrame(rows)

    clamped = _open_play([0.005] * 6 + [50.0] * 4, [34.0] * 10)  # 6/10 on the x=0 edge
    clean = _open_play([50.0] * 10, [34.0] * 10)
    n_c, b_c = drv.boundary_counts(clamped)
    assert (n_c, b_c) == (10, 6)
    assert drv.match_is_boundary_flagged(6 / 10, tau) is True
    n_k, b_k = drv.boundary_counts(clean)
    assert drv.match_is_boundary_flagged(b_k / n_k, tau) is False


# --- Step 3: per-match verdict precedence ---------------------------------------------------


def _match_anchored(cells_spec):
    """cells_spec: list of (team, period, n_consistent_start_x, n_inconsistent_start_x) goalkick counts."""
    rows = []
    for team, period, n_ok, n_bad in cells_spec:
        for _ in range(n_ok):
            rows.append(_anchored_row(game_id="m", team_id=team, period_id=period, type_name="goalkick", start_x=10.0))
        for _ in range(n_bad):
            rows.append(_anchored_row(game_id="m", team_id=team, period_id=period, type_name="goalkick", start_x=95.0))
    return drv.anchored_consistency(pd.DataFrame(rows))


_FULL_REG = [("A", 1, 5, 0), ("A", 2, 5, 0), ("B", 1, 5, 0), ("B", 2, 5, 0)]
_PT = {"goalkick": 0.9}


def test_verdict_sound_when_all_regulation_cells_scored_and_clean():
    m = _match_anchored(_FULL_REG)
    assert drv.match_event_verdict(m, boundary_fraction=0.0, p_t=_PT, tau=0.05, m=1) == "sound"


def test_verdict_reversed_takes_precedence_over_everything():
    # A reversed cell (6 goalkicks all on the wrong side) plus a boundary pile-up: reversed wins.
    m = _match_anchored([("A", 1, 0, 6), ("A", 2, 5, 0), ("B", 1, 5, 0), ("B", 2, 5, 0)])
    assert drv.match_event_verdict(m, boundary_fraction=0.9, p_t=_PT, tau=0.05, m=1) == "reversed"


def test_verdict_boundary_beats_insufficient():
    # No reversed cell; a regulation cell is unscored (would be insufficient) but boundary fires first.
    m = _match_anchored([("A", 1, 5, 0), ("A", 2, 2, 0), ("B", 1, 5, 0), ("B", 2, 5, 0)])
    assert drv.match_event_verdict(m, boundary_fraction=0.9, p_t=_PT, tau=0.05, m=1) == "boundary_pileup"


def test_verdict_insufficient_when_a_regulation_cell_is_unscored():
    m = _match_anchored([("A", 1, 5, 0), ("A", 2, 2, 0), ("B", 1, 5, 0), ("B", 2, 5, 0)])
    assert drv.match_event_verdict(m, boundary_fraction=0.0, p_t=_PT, tau=0.05, m=1) == "insufficient"


def test_unscored_extra_time_cell_is_reported_not_insufficient():
    m = _match_anchored([*_FULL_REG, ("A", 3, 2, 0)])  # ET cell unscored
    assert drv.match_event_verdict(m, boundary_fraction=0.0, p_t=_PT, tau=0.05, m=1) == "sound"


# --- a match's actions for the reduce tests ----------------------------------------------------


def _sc_actions(match_id):
    """A SkillCorner-shaped events frame: a full regulation set of anchored goalkicks per team."""
    rows = []
    for team in ("A", "B"):
        for period in (1, 2):
            for _ in range(5):
                rows.append(
                    _anchored_row(game_id=match_id, team_id=team, period_id=period, type_name="goalkick", start_x=10.0)
                )
    # a few open-play passes, none on the boundary
    for _ in range(4):
        r = _anchored_row(game_id=match_id, team_id="A", period_id=1, type_name="pass", start_x=50.0)
        rows.append(r)
    return pd.DataFrame(rows)


def _stats(match_id) -> pd.DataFrame:
    """One match's event statistics (`events_statistics`): a full regulation set of anchored goalkicks per team."""
    return drv.events_statistics(_sc_actions(match_id), game_id=match_id)


_PASSED = {"status": "s1_passed", "player_off_pitch_rate": 0.0001, "ball_off_pitch_rate": 0.0}


# --- Step 4: the two sides ---------------------------------------------------------------------


def test_tracking_records_give_each_match_its_s1_side():
    """A match whose tracking loaded is s1_passed with the rates of its conversion report (NaN without a report:
    a provider with no S1 gate); a match the gate excluded is s1_excluded with the rates of its marker."""
    import dataclasses
    import math

    from scripts._tracking_reports import report_row
    from tests.scripts.test_stage_new_datasets import _report

    rep = dataclasses.replace(_report(), player_off_pitch_rate=0.02, ball_off_pitch_rate=0.03)
    reports = {"skillcorner__1": {"stem": "skillcorner__1", **report_row(rep)}}
    rates = {"player_off_pitch_rate": 0.34, "ball_off_pitch_rate": 0.002}
    exclusions = {"skillcorner__3": {"reason": "S1 geometry gate", "details": rates}}
    got = drv.tracking_records(["idsse__2", "skillcorner__1"], reports, exclusions)
    assert sorted(got) == ["idsse__2", "skillcorner__1", "skillcorner__3"]
    assert got["skillcorner__1"] == {"status": "s1_passed", "player_off_pitch_rate": 0.02, "ball_off_pitch_rate": 0.03}
    assert got["idsse__2"]["status"] == "s1_passed" and math.isnan(got["idsse__2"]["player_off_pitch_rate"])
    assert got["skillcorner__3"] == {"status": "s1_excluded", **rates}


# --- Step 5: the reduce -------------------------------------------------------------------------


def test_reduce_refuses_on_failures_and_allow_failed_records():
    keys = [f"skillcorner__{i}" for i in (1, 2, 3, 4)]
    events = {k: _stats(k.split("__")[1]) for k in keys[:3]}  # the events of match 4 did not load
    tracking = {k: dict(_PASSED) for k in (keys[0], keys[1], keys[3])}  # match 3 has no tracking record
    failures = {keys[3]: "FileNotFoundError: skillcorner__4: no staged raw file for role(s) ['metadata']"}

    with pytest.raises(
        RuntimeError, match=r"events stage: \['skillcorner__4'\]; tracking corpus: \['skillcorner__3'\]"
    ):
        drv.reduce_verdicts(keys, events, tracking, events_failures=failures)

    art = drv.reduce_verdicts(keys, events, tracking, events_failures=failures, allow_failed=True)
    m = art["matches"]
    assert art["allowed_failed"] is True
    assert m[keys[2]]["status"] == "tracking_unloadable" and m[keys[2]]["error"] == drv.NO_TRACKING_RECORD
    assert m[keys[2]]["event_verdict"] == "sound"  # events loaded, so a verdict is still computed
    assert m[keys[3]]["status"] == "events_unloadable" and "no staged raw file" in m[keys[3]]["error"]
    assert m[keys[3]]["event_verdict"] is None and m[keys[3]]["boundary_fraction"] is None


def test_an_events_failure_takes_precedence_over_a_missing_tracking_record():
    keys = ["skillcorner__1", "skillcorner__2"]
    art = drv.reduce_verdicts(
        keys, {keys[0]: _stats("1")}, {keys[0]: dict(_PASSED)}, events_failures={keys[1]: "boom"}, allow_failed=True
    )
    assert art["matches"][keys[1]]["status"] == "events_unloadable"


def test_reduce_assigns_status_verdict_and_matching_digest():
    import scripts._events_admission as ea
    from scripts._events_verdicts import listing_digest

    k1, k2 = "skillcorner__1", "skillcorner__2"
    excluded = {"status": "s1_excluded", "player_off_pitch_rate": 0.34, "ball_off_pitch_rate": 0.002}
    art = drv.reduce_verdicts([k2, k1], {k1: _stats("1"), k2: _stats("2")}, {k1: dict(_PASSED), k2: excluded})
    m = art["matches"]
    assert list(m) == [k1, k2]  # sorted, whatever the order of the listing
    assert m[k1]["status"] == "s1_passed"
    assert m[k2]["status"] == "s1_excluded"
    assert m[k1]["event_verdict"] == "sound"
    assert m[k2]["event_verdict"] == "sound"
    assert m[k2]["player_off_pitch_rate"] == pytest.approx(0.34)
    assert art["digest"] == listing_digest(m)  # the digest admission recomputes on load
    assert ea.listing_digest is listing_digest  # ONE function for the producer and the reader


# --- the pipeline on its toy --------------------------------------------------------------------


def _run_toy(tmp_path, *args, mutate=None):
    from scripts._toy_corpora import _s1_toy
    from tests.scripts._stage_harness import export, run_in_process

    _s1_toy(tmp_path / "data")
    if mutate is not None:
        mutate(tmp_path / "data")
    ctx = run_in_process(
        drv.PIPELINE,
        ["--dataset", "toys1raw", "--probe-dataset", "toys1", *args],
        store=tmp_path / "store",
        data_root=tmp_path / "data",
    )
    return export(ctx, tmp_path / "out")


def test_the_toy_builds_under_the_ci_direction_invariant(tmp_path, monkeypatch):
    """The toy plants a reversed cell on purpose (match 103). CI sets ``SILLY_KICKS_ASSERT_INVARIANTS=1``, and then
    the converter refuses (ADR-006) a team with 10 or more shots whose mean x is not past halfway. The planted team
    keeps fewer shots, so the defect reaches the S1 check and does not stop in the converter."""
    from scripts._toy_corpora import _s1_toy

    monkeypatch.setenv("SILLY_KICKS_ASSERT_INVARIANTS", "1")
    _s1_toy(tmp_path / "data")


def test_the_pipeline_measures_every_listed_match_from_its_raw_events(tmp_path):
    """Every listed match gets an event verdict -- the three that the S1 gate excluded too: their events are in the
    raw files, and the producer never reads the events corpus (which admission filters) -- and its tracking side
    from the tracking corpus (a report row, or an exclusion marker)."""
    from scripts._events_verdicts import listing_digest

    out = _run_toy(tmp_path)
    assert sorted(f.name for f in out.iterdir()) == ["findings.md", "verdicts.json"]
    art = json.loads((out / "verdicts.json").read_text(encoding="utf-8"))
    m = art["matches"]
    assert {k.split("__")[1]: (v["status"], v["event_verdict"]) for k, v in m.items()} == {
        "101": ("s1_passed", "sound"),
        "102": ("s1_passed", "sound"),
        "103": ("s1_excluded", "reversed"),
        "104": ("s1_excluded", "sound"),
        "105": ("s1_passed", "insufficient"),
        "106": ("s1_excluded", "boundary_pileup"),
    }
    assert (m["skillcorner__101"]["player_off_pitch_rate"], m["skillcorner__101"]["ball_off_pitch_rate"]) == (
        0.001,
        0.002,
    )
    assert (m["skillcorner__103"]["player_off_pitch_rate"], m["skillcorner__103"]["ball_off_pitch_rate"]) == (
        0.31,
        0.42,
    )
    assert art["m"] == 12  # the scored cells of the three excluded matches: each has its events
    assert art["tau"] == 0.05 and art["allowed_failed"] is False
    assert art["digest"] == listing_digest(m)
    assert "- skillcorner__104: s1_excluded / sound" in (out / "findings.md").read_text(encoding="utf-8")


def test_max_per_provider_keeps_the_first_listed_matches(tmp_path):
    out = _run_toy(tmp_path, "--max-per-provider", "2")
    art = json.loads((out / "verdicts.json").read_text(encoding="utf-8"))
    assert sorted(art["matches"]) == ["skillcorner__101", "skillcorner__102"]


def _drop_metadata_of_102(data: pathlib.Path) -> None:
    (data / "toys1raw" / "skillcorner" / "102" / "skillcorner_102_match.json").unlink()


def test_a_match_whose_events_do_not_load_refuses_the_report(tmp_path):
    from tests.scripts._stage_harness import StageIncompleteError

    with pytest.raises(StageIncompleteError, match="report"):
        _run_toy(tmp_path, mutate=_drop_metadata_of_102)
    (failed,) = (tmp_path / "store").rglob("only.failed.json")
    error = json.loads(failed.read_text(encoding="utf-8"))["error"]
    assert "refusing to write verdicts with outstanding load failures" in error
    assert "events stage: ['skillcorner__102']" in error
    assert not list((tmp_path / "store").rglob("*.fileset.json"))  # no artifact from a refused report


def test_allow_failed_records_the_match_as_events_unloadable(tmp_path):
    out = _run_toy(tmp_path, "--allow-failed", mutate=_drop_metadata_of_102)
    art = json.loads((out / "verdicts.json").read_text(encoding="utf-8"))
    rec = art["matches"]["skillcorner__102"]
    assert art["allowed_failed"] is True
    assert rec["status"] == "events_unloadable" and rec["event_verdict"] is None
    assert "skillcorner_102_match.json" in rec["error"]
    assert art["matches"]["skillcorner__101"]["event_verdict"] == "sound"  # the others are measured as before


def test_producer_recomputes_and_never_consults_the_admission_layer(tmp_path, monkeypatch):
    """The producer must not read its own verdicts.json, so a stale artifact cannot freeze a verdict and a missing
    one cannot block a first run, and it must never consult the admission layer (the S1 spec)."""
    import scripts._events_admission as ea

    def _boom(*_a, **_k):
        raise AssertionError("producer consulted the admission layer / its own artifact")

    monkeypatch.setattr(ea.EventsOnlyAdmission, "load", classmethod(lambda *a, **k: _boom()))
    monkeypatch.setattr(ea, "ADMISSION_ARTIFACT", tmp_path / "absent" / "verdicts.json")
    out = _run_toy(tmp_path)
    art = json.loads((out / "verdicts.json").read_text(encoding="utf-8"))
    assert art["matches"]["skillcorner__103"]["event_verdict"] == "reversed"  # recomputed from the statistics

    tree = ast.parse(pathlib.Path(drv.__file__).read_text(encoding="utf-8"))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not [m for m in imported if "_events_admission" in m or "_loader_pining" in m], imported


# --- Step 6: provenance / driver hygiene ---------------------------------------------------


def test_driver_source_is_ascii():
    """--help executes main() on parserless scripts elsewhere, and a non-ASCII byte in a driver
    breaks --help on a non-UTF-8 Windows console (the driver ASCII gate)."""
    import pathlib

    src = pathlib.Path(drv.__file__).read_text(encoding="utf-8")
    non_ascii = [(i, ch) for i, ch in enumerate(src) if ord(ch) > 127]
    assert not non_ascii, f"non-ASCII in driver source: {non_ascii[:5]}"
