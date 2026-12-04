"""The launch gate, preflight check 8 (refit spec 8 a, 8 b, 8 f, 8 g, 8 h; owner rulings 109, 110).

It runs at `launch`, `resume` and `--dry-run`, with that launch's arguments (ruling 110). `L = min(--max-jobs, L_max)`,
with `L_max` the campaign's `concurrency_cap` (ruling 109). The ratio of the limits is the larger of 4.87 (the reference
load record) and the highest worst ratio of record at any load at or below `L`. The gate refuses an unmeasured stage, a
breached margin and a format-only record (except a declared-sizing check campaign), and refuses no plan for its length.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import types

import pytest

from scripts.hf_jobs import costs_build as B
from scripts.hf_jobs import driver as D
from scripts.hf_jobs import preflight as P
from scripts.hf_jobs.campaign import load_campaign
from scripts.hf_jobs.costs import Costs, LoadRecord, StageCost, UnitCost
from tests.scripts.hf_jobs.test_hf_driver import _campaign

REF_LOAD = B.REFERENCE_LOAD_RECORD
CAMPAIGNS = pathlib.Path("scripts/hf_jobs/campaigns")
PRICE = P.Price(unit_cost_usd=0.01, unit_label="minute")


def _costs(*, loads=(REF_LOAD,), stages=None, chains=None, state="measured") -> Costs:
    ratios = (0.9, 1.0, 1.2)
    default = {("xshot", "extract"): StageCost(ratios, {"a": UnitCost(4000.0, 3600.0), "b": UnitCost(2000.0, 1800.0)})}
    return Costs(state, 300, default if stages is None else stages, chains or {}, tuple(loads))


def _stage(stage="extract", *, job="xshot", inst="xshot/default", keys=("a", "b"), limit=36000, reduced=False):
    return P.GateStage(instance=inst, job=job, stage=stage, limit_s=limit, keys=keys, reduced=reduced)


def _camp(name="tf46_refit", sizing="derived"):
    return dataclasses.replace(_campaign(25), name=name, sizing=sizing)


def _gate(camp=None, costs=None, stages=None, **kw):
    kw.setdefault("l_max", 25)
    kw.setdefault("price", PRICE)
    return P.check_launch_gate(
        camp or _camp(), _costs() if costs is None else costs, stages=[_stage()] if stages is None else stages, **kw
    )


# ---- declared sizing (spec 8 h) -----------------------------------------------------------------------------------


def test_declared_sizing_only_for_check_campaigns():
    """The mark `sizing = "declared"` (limits by hand) is admitted for the check campaigns alone, also on a format-only
    record; any other campaign that carries it is refused."""
    empty = Costs("format-only", 300, {}, {}, (REF_LOAD,))
    for name in sorted(P.DECLARED_SIZING_CAMPAIGNS):
        got = _gate(_camp(name, "declared"), empty)
        assert got.ok, (name, got.detail)
    assert P.DECLARED_SIZING_CAMPAIGNS == {
        "hf_oracles", "xgb_image_compare", "old_tests", "tf46_refit_measure", "paired_timing",
    }  # fmt: skip
    got = _gate(_camp("move_b", "declared"), empty)
    assert not got.ok and "move_b" in got.detail and "declared" in got.detail


def test_release_and_parity_campaigns_refuse_declared_sizing():
    for name, role in (("tf46_refit", "release"), ("cycle1", "parity")):
        got = _gate(_camp(name, "declared"))
        assert not got.ok and role in got.detail and name in got.detail


def test_data_test_campaign_refuses_declared_sizing():
    """The data tests run with the limits of the record (spec 8 h), never by hand."""
    got = _gate(_camp("data_tests", "declared"))
    assert not got.ok and "data_tests" in got.detail


def test_campaign_files_carry_their_sizing_mark():
    """The check campaigns that launch before the record has entries carry the mark; the release, parity and data-test
    campaigns use the record."""
    for name in ("old_tests", "xgb_image_compare", "tf46_refit_measure"):
        assert load_campaign(CAMPAIGNS / f"{name}.toml").sizing == "declared", name
    for name in ("tf46_refit", "cycle1", "data_tests", "tf46_attribution"):
        assert load_campaign(CAMPAIGNS / f"{name}.toml").sizing == "derived", name


def test_campaign_refuses_an_unknown_sizing_mark(tmp_path):
    text = (CAMPAIGNS / "old_tests.toml").read_text(encoding="utf-8").replace('sizing = "declared"', 'sizing = "hand"')
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="sizing"):
        load_campaign(p)


def test_launch_gate_refuses_a_format_only_record():
    """While the record is format-only, every launch but a declared-sizing check campaign is refused."""
    got = _gate(_camp(), Costs("format-only", 300, {}, {}, (REF_LOAD,)))
    assert not got.ok and "format-only" in got.detail


# ---- the record's source -------------------------------------------------------------------------------------------


def test_launch_gate_reads_candidate_records_before_commit_2():
    """Before commit 2 the record comes from the candidate store of the launch's manifest (binds the reader),
    never from the tree."""
    text = B.dump_costs(_costs())
    asked: list[str] = []

    def candidate(name: str) -> bytes:
        asked.append(name)
        return text.encode("utf-8")

    got = P.gate_costs(candidate=candidate)
    assert asked == ["costs.toml"] and got.state == "measured" and ("xshot", "extract") in got.stages
    assert P.gate_costs().state == "format-only"  # the tree's record before the measurement run
    assert _gate(costs=got).ok


# ---- the refusals --------------------------------------------------------------------------------------------------


def test_launch_gate_refuses_unmeasured_stage():
    """Review Focus 4: a stage with no cost entry is refused by name (`MissingCostError`); so is a unit the record does
    not hold."""
    got = _gate(stages=[_stage(), _stage("prep", keys=("p0",))])
    assert not got.ok and "xshot/prep" in got.detail and "no cost record" in got.detail
    got = _gate(stages=[_stage(keys=("a", "zz"))])
    assert not got.ok and "'zz'" in got.detail


def test_launch_gate_refuses_a_breached_margin():
    """The longest unit's limit cost x the ratio of the limits must stay at or below 0.6 x the stage's limit."""
    got = _gate(stages=[_stage(limit=7200)])  # 4000 x 4.87 = 19,480 > 4,320
    assert not got.ok and "xshot/extract" in got.detail and "0.6" in got.detail
    assert _gate(stages=[_stage(limit=32467)]).ok  # 19,480 <= 0.6 x 32,467 = 19,480.2


def test_launch_gate_measures_a_stage_of_unknown_keys_by_its_record():
    """A stage whose units are not known yet (its upstream is not reduced) is checked over the record's units."""
    assert not _gate(stages=[_stage(keys=None, limit=7200)]).ok
    assert _gate(stages=[_stage(keys=None)]).ok


def test_launch_gate_skips_a_reduced_stage():
    """A reused stage computes nothing: it needs no entry and no margin."""
    assert _gate(stages=[_stage(), _stage("prep", keys=(), reduced=True)]).ok


def test_launch_gate_refuses_no_plan_for_its_length():
    """No wall-time bar. A projection of days is shown, never refused."""
    units = {f"u{i}": UnitCost(4000.0, 3600.0) for i in range(2000)}
    costs = _costs(stages={("xshot", "extract"): StageCost((1.0, 1.0, 1.0), units)})
    assert _gate(costs=costs, stages=[_stage(keys=tuple(units))]).ok


# ---- the load and the ratio of the limits (spec 8 g) ----------------------------------------------------------


def test_l_is_the_min_of_max_jobs_and_l_max():
    assert P.MAX_JOBS == 25
    assert P.launch_load(25, 25) == 25
    assert P.launch_load(30, 40) == 30  # 30 accepted
    assert P.launch_load(30, 28) == 28
    assert "--max-jobs 30, L = 28" in _gate(max_jobs=30, l_max=28).detail


def test_limits_ratio_never_drops_below_4_87():
    """A record of 1.5 at 30: the limits at 30 take 4.87."""
    costs = _costs(loads=(REF_LOAD, LoadRecord("r1", 30, 1.5)))
    assert P.limits_ratio(costs, 30) == pytest.approx(4.87)


def test_a_higher_record_raises_the_limits():
    costs = _costs(loads=(REF_LOAD, LoadRecord("r1", 30, 5.2)))
    assert P.limits_ratio(costs, 30) == pytest.approx(5.2)
    assert P.limits_ratio(costs, 25) == pytest.approx(4.87)
    assert "ratio of the limits 5.20" in _gate(costs=costs, max_jobs=30, l_max=30).detail


def test_limits_below_25_take_4_87():
    """Below 25 the limits never take less than 4.87."""
    assert P.limits_ratio(_costs(), 15) == pytest.approx(4.87)
    costs = _costs(loads=(REF_LOAD, LoadRecord("r1", 15, 1.5)))
    assert P.limits_ratio(costs, 15) == pytest.approx(4.87)
    assert P.limits_ratio(costs, 20) == pytest.approx(4.87)


def test_gate_text_warns_above_the_highest_load_of_record():
    assert "WARNING" in _gate(max_jobs=30, l_max=30).detail
    assert "WARNING" not in _gate(max_jobs=25, l_max=30).detail


def test_gate_text_lists_unfolded_runs_at_that_load(tmp_path):
    """The launcher passes the `<staging>/*.load.json` records not yet in the cost record; the warning lists those at
    `L` with their worst ratio."""
    for rec in (LoadRecord("tf46_refit-aaaaaaa", 30, 3.1), LoadRecord("tf46_refit-bbbbbbb", 20, 2.2), REF_LOAD):
        B.write_load_record(tmp_path, rec)
    unfolded = B.unfolded_load_records(tmp_path, _costs())
    assert sorted(r.source for r in unfolded) == ["tf46_refit-aaaaaaa", "tf46_refit-bbbbbbb"]  # is folded
    text = _gate(max_jobs=30, l_max=30, unfolded=unfolded).detail
    assert "tf46_refit-aaaaaaa" in text and "3.10" in text and "tf46_refit-bbbbbbb" not in text


def test_the_record_load_is_l_not_n(tmp_path):
    """`--max-jobs 30` with `L_max` = 28: the run ledger's load is 28, and the load record reads 28."""
    store = _DirStore(tmp_path)
    limits = D.Limits(max_jobs=30, load=P.launch_load(30, 28), ratio=4.87)
    D.record_launch(["rk-1"], limits, commit="c" * 40, store_for=lambda rk: store.at(rk), now="2026-11-29T00:00:00")
    assert B._run_ledger_loads(tmp_path / "rk-1") == [28]


def test_run_ledger_records_max_jobs_and_l(tmp_path):
    """One line per launch per run key: `N`, `L`, the ratio of the limits and the commit; a relaunch appends."""
    store = _DirStore(tmp_path)
    for n in (30, 20):
        limits = D.Limits(max_jobs=n, load=P.launch_load(n, 25), ratio=4.87)
        D.record_launch(["rk-1", "rk-2", "rk-1"], limits, commit="c" * 40, store_for=store.at, now="t")
    rows = [json.loads(x) for x in (tmp_path / "rk-1" / B.RUN_LEDGER).read_text(encoding="utf-8").splitlines()]
    assert [(r["max_jobs"], r["load"]) for r in rows] == [(30, 25), (20, 20)]
    assert rows[0]["ratio"] == 4.87 and rows[0]["commit"] == "c" * 40
    assert (tmp_path / "rk-2" / B.RUN_LEDGER).exists()


# ---- the launcher --------------------------------------------------------------------------------------------------


def test_launcher_passes_the_ratio_to_derive_sizing(monkeypatch):
    """`_decide` hands the gate's ratio of the limits to `decide`, which passes it to `derive_sizing`."""
    seen = {}
    monkeypatch.setattr(D, "_cost_record", lambda: _costs())
    monkeypatch.setattr(D, "decide", lambda **kw: seen.update(kw))
    state = D._State([], [], {}, (), {}, {}, {}, {}, {}, False)
    D._decide(_camp(), state, frozenset(), limits=D.Limits(max_jobs=30, load=30, ratio=5.2))
    assert seen["worst_ratio"] == 5.2 and seen["costs"] is not None
    D._decide(_camp(), state, frozenset(), limits=D.Limits(max_jobs=25, load=25, ratio=4.87, declared=True))
    assert seen["costs"] is None  # a declared-sizing campaign sizes by hand


def test_step_caps_jobs_in_flight_at_l(tmp_path):
    """The in-flight budget is `L`, not the campaign's cap."""
    from scripts import _stages as s
    from tests.scripts.hf_jobs.test_hf_driver import _ctx, _inst, _LaunchRecorder, _realplan, _step, _work

    ctx = _ctx(tmp_path, (s.Stage(name="extract", units=lambda c: [s.int_key(i) for i in range(25)], work=_work()),))
    plan = _realplan(ctx)
    recorder = _LaunchRecorder()
    result = _step(
        _campaign(concurrency_cap=100, units_per_job=1, max_shards=100, launch_batch=100),
        instances=[_inst()], read_plan=lambda _i: plan, live_records=lambda: [], launch_fn=recorder,
        limits=D.Limits(max_jobs=6, load=6, ratio=4.87),
    )  # fmt: skip
    assert result.launched == 6


def test_launch_runs_the_gate_first_and_refuses_on_its_fail(tmp_path):
    """`launch` (and `resume`) run check 8 with `--max-jobs` before the run (ruling 110): a failed gate launches
    nothing; a passed gate hands its limits to the run."""
    calls = {}

    def gate(campaign, commit, *, api, max_jobs, staging, replica):
        calls["max_jobs"] = max_jobs
        return P.Check("launch_gate", calls.get("ok", False), "text"), D.Limits(max_jobs, 25, 4.87)

    def runner(campaign, commit, **kw):
        calls["limits"] = kw["limits"]
        return 0

    kw = dict(load=lambda f: _camp(), make_api=lambda: (object(), "t"), head=lambda: "c" * 40, runner=runner)
    assert D.main(["x.toml", "launch", "--max-jobs", "30"], launch_gate_fn=gate, **kw) == 2
    assert calls["max_jobs"] == 30 and "limits" not in calls
    calls["ok"] = True
    assert D.main(["x.toml", "resume"], launch_gate_fn=gate, **kw) == 0
    assert calls["max_jobs"] == 25 and calls["limits"] == D.Limits(25, 25, 4.87)


class _Hardware:
    def list_jobs_hardware(self):
        return [type("H", (), {"name": "cpu-upgrade", "unit_cost_usd": 0.01, "unit_label": "minute"})()]


def test_launch_gate_prices_each_plan_of_the_campaign(tmp_path):
    """`launch_gate` reads each instance's plan into the gate's stages (pending and failed units; None while the
    upstream is not reduced; the stage limit or 7,200 s), the record through ``candidate``, the unfolded records of
    ``--staging`` and the catalog price; an unreadable plan cannot be priced and is refused."""
    camp = dataclasses.replace(_campaign(30), name="tf46_refit")
    inst = types.SimpleNamespace(id="xshot/default", job="xshot", run_key="rk")
    plan = {
        "stages": [
            {"name": "refs", "reduced": True, "pending_units": [], "failed_units": {}},
            {"name": "extract", "reduced": False, "pending_units": ["a"], "failed_units": {"b": 1}, "timeout_s": 36000},
            {"name": "fit", "reduced": False, "pending_units": None, "timeout_s": 36000},
        ]
    }
    got = [(g.stage, g.keys, g.limit_s, g.reduced) for g in D.gate_stages([inst], {inst.id: plan})]
    assert got == [("refs", (), 7200, True), ("extract", ("a", "b"), 36000, False), ("fit", None, 36000, False)]
    stages = {**_costs().stages, ("xshot", "fit"): StageCost((1.0, 1.0, 1.0), {"f": UnitCost(10.0, 9.0)})}
    text = B.dump_costs(_costs(stages=stages)).encode("utf-8")
    B.write_load_record(tmp_path, LoadRecord("tf46_refit-aaaaaaa", 30, 3.1))

    def gate(read_plan):
        return D.launch_gate(
            camp, "c" * 40, api=_Hardware(), max_jobs=40, staging=tmp_path, candidate=lambda _n: text,
            instances=[inst], read_plan=read_plan,
        )  # fmt: skip

    check, limits = gate(lambda _i: plan)
    assert check.ok, check.detail
    assert limits == D.Limits(max_jobs=40, load=30, ratio=4.87)
    assert "tf46_refit-aaaaaaa" in check.detail and "cost $" in check.detail

    def broken(_i):
        raise RuntimeError("--plan exited 1")

    check, _ = gate(broken)
    assert not check.ok and "xshot/default" in check.detail


def test_gate_text_without_a_catalog_price():
    assert "the catalog price of cpu-upgrade is unknown" in _gate(price=None).detail
    assert "the catalog price of cpu-upgrade is unknown" in _gate(price=P.Price(0.01, "fortnight")).detail
    assert P.catalog_price(_Hardware()) == P.Price(0.01, "minute")


def test_run_records_the_launch_before_the_first_step():
    order = []

    def step_fn(*a, **kw):
        order.append(("step", kw.get("limits")))
        return D.StepResult(fatal=None, launched=0, done=True, reports=())

    limits = D.Limits(max_jobs=25, load=25, ratio=4.87)
    D.run(
        _camp(), "c" * 40, api=None, token="t", step_fn=step_fn, baseline_fn=frozenset, limits=limits,
        ledger_fn=lambda lim: order.append(("ledger", lim)),
    )  # fmt: skip
    assert order == [("ledger", limits), ("step", limits)]


# ---- the gate text for the owner (spec 8 a, 8 e) ---------------------------------------------------------


def test_gate_text_shows_wall_time_job_hours_and_cost():
    """W = 3,600 + 1,800 box-s; the longest unit (3,600 s) bounds the wall at L = 25; price $0.01 a minute."""
    text = _gate().detail
    assert "wall 1.6 h at ratio 1.6, 4.9 h at ratio 4.87" in text
    assert "job-hours 2.4 at 1.6, 7.3 at 4.87" in text
    assert "cost $1.44 at 1.6, $4.38 at 4.87" in text
    assert "--max-jobs 25, L = 25, ratio of the limits 4.87" in text


def test_gate_text_shows_ratio_spread():
    stages = {
        ("xshot", "extract"): StageCost((0.9, 1.0, 1.2), {"a": UnitCost(4000.0, 3600.0), "b": UnitCost(10.0, 9.0)}),
        ("xshot", "fit"): StageCost((0.9, 1.0, 1.2), {"f": UnitCost(10.0, 9.0)}, borrowed_from="extract"),
    }
    text = _gate(costs=_costs(stages=stages), stages=[_stage(), _stage("fit", keys=("f",))]).detail
    assert "xshot/extract: 0.90 1.00 1.20 (spread 1.33x)" in text
    assert "xshot/fit: 0.90 1.00 1.20 (spread 1.33x) borrowed from extract" in text


def test_gate_text_lists_computed_and_reused_stages_for_parity():
    """Spec 12 step 10: for the parity launch, each job's computed and reused stages from the dry run."""
    stages = [_stage("refs", keys=(), reduced=True), _stage()]
    costs = _costs()
    text = _gate(_camp("cycle1"), costs, stages).detail
    assert "xshot/default: computed extract; reused refs" in text
    assert "computed extract" not in _gate(_camp("tf46_refit"), costs, stages).detail


def test_gate_text_shows_no_critical_path_for_a_campaign_without_hpo():
    assert "critical path: none (no HPO)" in _gate().detail
    stages = {
        ("xshot", "extract"): StageCost((1.0, 1.0, 1.0), {"a": UnitCost(4000.0, 3600.0), "b": UnitCost(10.0, 9.0)}),
        ("xsuccess", "hpo"): StageCost((1.0, 1.0, 1.0), {"only": UnitCost(7389.0, 7389.0)}),
    }
    costs = _costs(stages=stages, chains={"xsuccess": 8534.0})
    hpo = _stage("hpo", job="xsuccess", inst="xsuccess/default", keys=("only",), limit=60000)
    text = _gate(costs=costs, stages=[_stage(), hpo]).detail
    assert "critical path: xsuccess chain 8534 s (3.8 h at 1.6, 11.5 h at 4.87)" in text


def test_gate_text_shows_the_cost_of_one_interruption():
    """Spec 8 e: a unit restarts from its start; the loss is at most its limit cost x the ratio of the limits."""
    assert "interruption: up to 19480 s lost (xshot/extract unit 'a') plus its relaunch" in _gate().detail


# ---- helpers -------------------------------------------------------------------------------------------------------


class _DirStore:
    """A run-key store over a local folder: `read_bytes` and `upload_bytes` of the bucket store."""

    def __init__(self, root: pathlib.Path, prefix: str = ""):
        self.root, self.prefix = root, prefix

    def at(self, rk: str) -> _DirStore:
        return _DirStore(self.root, rk)

    def read_bytes(self, rel: str) -> bytes | None:
        p = self.root / self.prefix / rel
        return p.read_bytes() if p.exists() else None

    def upload_bytes(self, rel: str, data: bytes) -> None:
        p = self.root / self.prefix / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


# ---- review fixes ------------------------------------------------------


def test_the_margin_rule_reads_the_longest_unit():
    """Only the longest unit breaks the margin; the gate still refuses (a gate that read another unit passes)."""
    stages = {
        ("xshot", "extract"): StageCost((1.0, 1.0, 1.0), {"a": UnitCost(4000.0, 3600.0), "b": UnitCost(10.0, 9.0)})
    }
    got = _gate(costs=_costs(stages=stages), stages=[_stage(limit=12000)])  # a: 19,480 > 7,200; b: 48.7
    assert not got.ok and "'a'" in got.detail


def test_gate_text_asks_for_the_advance_go():
    """Spec 8 c: a cancel of running jobs needs the owner's advance go, given in the launch gate text."""
    for got in (_gate(), _gate(_camp("old_tests", "declared"), Costs("format-only", 300, {}, {}, (REF_LOAD,)))):
        assert "advance go" in got.detail and "--advance-go" in got.detail


def test_a_declared_launch_shows_its_spend_cap():
    """A declared launch shows the bound of its hand limits: each stage's jobs x its limit, in job-hours
    and USD at the catalog price."""
    stages = [_stage(keys=("a", "b", "c"), limit=7200), _stage("study", keys=("s",), limit=3600)]
    stages = [dataclasses.replace(stages[0], units_per_job=2), dataclasses.replace(stages[1], units_per_job=1)]
    got = _gate(_camp("old_tests", "declared"), Costs("format-only", 300, {}, {}, (REF_LOAD,)), stages)
    assert got.ok and "spend cap (hand limits): 5.0 job-hours, $3.00" in got.detail  # 2 x 7,200 + 3,600 s


def test_gate_stages_read_the_declared_job_sizes():
    """The gate prices a declared campaign's jobs by their hand limits and sizes (owner ruling 114)."""
    import types

    inst = types.SimpleNamespace(id="i/default", job="xshot", stage_units_per_job={"extract": 2},
                                 stage_timeout_s={"extract": 9000}, stop_after="", measure_units=(),
                                 one_shard=False)  # fmt: skip
    plan = {"stages": [{"name": "extract", "reduced": False, "pending_units": ["a", "b", "c"], "failed_units": {}}]}
    (g,) = D.gate_stages([inst], {inst.id: plan}, units_per_job=20)
    assert (g.limit_s, g.units_per_job) == (9000, 2)


def test_the_spend_cap_of_a_measurement_run_counts_the_calibration_allowance():
    """Each job of a measurement campaign adds its two calibration readings to the cap (spec 8 b)."""
    from scripts.hf_jobs.driver import calibration_allowance_s

    camp = dataclasses.replace(_camp("tf46_refit_measure", "declared"), measurement=True)
    stage = dataclasses.replace(_stage(keys=("a",), limit=3600), units_per_job=1)
    got = _gate(camp, Costs("format-only", 300, {}, {}, (REF_LOAD,)), [stage])
    want = (3600 + calibration_allowance_s()) / 3600
    assert f"spend cap (hand limits): {want:.1f} job-hours" in got.detail


def test_the_spend_cap_estimates_a_stage_whose_units_are_not_known_yet():
    """Owner ruling 124: a stage behind an unreduced upstream is counted from the generator's 2026-11-17 unit count
    (its `[jobs.units]`), and the line marks it as estimated."""
    known = dataclasses.replace(_stage(keys=("a", "b"), limit=3600), units_per_job=2)
    later = dataclasses.replace(_stage("study", keys=None, limit=7200), units_per_job=2, estimated_units=5)
    got = _gate(_camp("old_tests", "declared"), Costs("format-only", 300, {}, {}, (REF_LOAD,)), [known, later])
    assert "spend cap (hand limits): 7.0 job-hours" in got.detail  # 3,600 + 3 x 7,200 s
    assert "estimated: xshot/study" in got.detail and "not yet counted" not in got.detail


def test_a_one_job_stage_counts_one_job_whatever_its_keys():
    """(a, b): a measured stop stage or a one-shard stage runs in ONE job: the cap counts one job, also before
    its keys are known (never one job per estimated unit, never 'not yet counted')."""
    stop = dataclasses.replace(_stage(keys=None, limit=7200), units_per_job=1, estimated_units=6, one_job=True)
    shard = dataclasses.replace(_stage("fit", keys=None, limit=3600), units_per_job=1, one_job=True)
    got = _gate(_camp("old_tests", "declared"), Costs("format-only", 300, {}, {}, (REF_LOAD,)), [stop, shard])
    assert "spend cap (hand limits): 3.0 job-hours" in got.detail and "not yet counted" not in got.detail


def test_gate_stages_carry_the_estimate_and_the_one_job_mark():
    """(gate_estimated_zero),: `gate_stages` hands the generator's count, its other-tier mark (ruling
    125) and the one-job mark of a measured stop stage to the gate."""
    import types

    inst = types.SimpleNamespace(id="i/default", job="xshot", stage_units_per_job={"study": 2},
                                 stage_timeout_s={"study": 9000}, stage_units={"study": 21, "cv": 5},
                                 stage_units_other={"cv"}, stop_after="extract", measure_units=("a", "b"),
                                 one_shard=False)  # fmt: skip
    plan = {"stages": [{"name": "extract", "reduced": False, "pending_units": None},
                       {"name": "study", "reduced": False, "pending_units": None},
                       {"name": "cv", "reduced": False, "pending_units": None}]}  # fmt: skip
    ext, study, cv = D.gate_stages([inst], {inst.id: plan}, units_per_job=20)
    assert ext.one_job and not study.one_job
    assert (study.estimated_units, study.other_tier) == (21, False) and (cv.estimated_units, cv.other_tier) == (5, True)


def test_a_one_job_stage_of_a_measurement_run_counts_its_calibration_allowance():
    """(one_job_no_allowance): a one-job stage of a measurement campaign adds its job's two readings."""
    from scripts.hf_jobs.driver import calibration_allowance_s

    camp = dataclasses.replace(_camp("tf46_refit_measure", "declared"), measurement=True)
    stage = dataclasses.replace(_stage(keys=None, limit=3600), units_per_job=1, one_job=True)
    got = _gate(camp, Costs("format-only", 300, {}, {}, (REF_LOAD,)), [stage])
    assert f"spend cap (hand limits): {(3600 + calibration_allowance_s()) / 3600:.1f} job-hours" in got.detail


def test_gate_text_marks_an_other_tier_estimate():
    """(other_tier_label_off), ruling 125: a count taken from another tier is marked as such."""
    later = dataclasses.replace(
        _stage("cv", keys=None, limit=3600), units_per_job=5, estimated_units=5, other_tier=True
    )
    got = _gate(_camp("old_tests", "declared"), Costs("format-only", 300, {}, {}, (REF_LOAD,)), [later])
    assert "estimated: xshot/cv (other tier)" in got.detail
