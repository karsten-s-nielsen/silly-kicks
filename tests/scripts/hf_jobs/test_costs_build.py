"""The cost record builder (refit spec 8 b, 8 c, 8 g): the costs of each stage from the measurement run
against the reference day (2026-11-17), and the load records of each run."""

from __future__ import annotations

import json
import pathlib

import pytest

from scripts.hf_jobs import costs as K
from scripts.hf_jobs import costs_build as B

J, S = "xshot_occurrence-public", "extract"


def _m(key, seconds, *, host=1.0, job=J, stage=S, label="job-1", size=0, trials=(), folds=(), rss=None):
    return B.MeasuredUnit(
        job=job, stage=stage, key=key, seconds=seconds, host_ratio=host, job_label=label, input_bytes=size,
        trial_seconds=tuple(trials), fold_seconds=tuple(folds), peak_rss_bytes=rss,
    )  # fmt: skip


def _ref(**times):
    return B.ReferenceStage(times=dict(times))


def _build(measured, reference, planned, **kw):
    return B.build_costs_from(measured, reference, planned, run_key="measure-1", load=25, **kw)


# ---------------------------------------------------------------------------------------------- the stage costs
def test_three_ratios_per_stage():
    """The shortest, median and longest units of the reference day: measured time / host ratio / reference time."""
    ref = {(J, S): _ref(a=100.0, b=200.0, c=400.0, d=300.0)}
    measured = [_m("a", 240.0, host=2.0), _m("b", 300.0, host=1.5), _m("c", 600.0, host=1.0)]
    st = _build(measured, ref, {(J, S): ["a", "b", "c", "d"]}).stage(J, S)
    assert st.ratios == pytest.approx((1.2, 1.0, 1.5))  # in the order short, median, long (by reference time)


def test_limit_cost_uses_the_largest_ratio():
    ref = {(J, S): _ref(a=100.0, b=200.0, c=400.0, d=300.0)}
    measured = [_m("a", 120.0), _m("b", 200.0), _m("c", 600.0)]
    costs = _build(measured, ref, {(J, S): ["a", "b", "c", "d"]})
    assert costs.unit(J, S, "d").limit_s == pytest.approx(300.0 * 1.5)


def test_central_cost_uses_the_median_ratio():
    ref = {(J, S): _ref(a=100.0, b=200.0, c=400.0, d=300.0)}
    measured = [_m("a", 120.0), _m("b", 200.0), _m("c", 600.0)]
    costs = _build(measured, ref, {(J, S): ["a", "b", "c", "d"]})
    assert costs.unit(J, S, "d").central_s == pytest.approx(300.0 * 1.2)  # the median of (1.2, 1.0, 1.5)


def test_unit_without_reference_takes_the_longest_measured():
    """A unit with no reference time costs what the measured unit with the largest input costs at reference speed."""
    ref = {(J, S): _ref(a=100.0, b=200.0, c=400.0)}
    measured = [_m("a", 120.0, size=10), _m("b", 200.0, size=50, host=2.0), _m("c", 600.0, size=30)]
    unit = _build(measured, ref, {(J, S): ["a", "b", "c", "new"]}).unit(J, S, "new")
    assert unit.limit_s == unit.central_s == pytest.approx(100.0)  # b: the largest input, 200 s at host ratio 2


def test_hpo_cost_from_one_trial():
    """The HPO does equal work on both days: its cost is its reference time x the factor of one measured trial."""
    hs = "hpo"
    ref = {("xsuccess-public", hs): B.ReferenceStage(times={"hpo": 7389.0}, trial_shares=((0.05, 0.5, 1.0),))}
    one_trial = _m("hpo", 400.0, host=1.0, job="xsuccess-public", stage=hs, trials=(400.0,))
    costs = _build([one_trial], ref, {("xsuccess-public", hs): ["hpo"]}, hpo_stages={("xsuccess-public", hs)})
    factor = 400.0 / (7389.0 * 0.05)
    assert costs.unit("xsuccess-public", hs, "hpo").central_s == pytest.approx(7389.0 * factor)


def test_reference_profile_is_the_median_trial_share_of_the_reference_day():
    st_name = "study"
    shares = ((0.1, 0.4, 1.0), (0.2, 0.6, 1.0), (0.3, 0.5, 1.0))
    ref = {(J, st_name): B.ReferenceStage(times={"a": 100.0, "b": 200.0, "c": 300.0}, trial_shares=shares)}
    measured = [_m(k, t, stage=st_name, trials=(t / 2, t)) for k, t in (("a", 100.0), ("b", 200.0), ("c", 300.0))]
    assert _build(measured, ref, {(J, st_name): ["a", "b", "c"]}).stage(J, st_name).profile == pytest.approx(
        (0.2, 0.5, 1.0)
    )


def test_stage_without_reference_takes_its_measured_profile():
    st_name = "study"
    measured = [_m("a", 100.0, stage=st_name, trials=(20.0, 50.0, 100.0)),
                _m("b", 200.0, stage=st_name, trials=(60.0, 120.0, 200.0)),
                _m("c", 300.0, stage=st_name, trials=(30.0, 150.0, 300.0))]  # fmt: skip
    st = _build(measured, {}, {(J, st_name): ["a", "b", "c"]}).stage(J, st_name)
    assert st.profile == pytest.approx((0.2, 0.5, 1.0))


def test_a_measured_trial_share_is_over_the_unit_wall_time():
    """Spec 8 c: the share of a unit's time used by trial k; a study unit's wall time also holds its set-up and its
    final fit, so the last trial is not the whole unit."""
    st_name = "study"
    measured = [_m(k, 100.0, stage=st_name, trials=(20.0, 50.0)) for k in ("a", "b", "c")]
    assert _build(measured, {}, {(J, st_name): ["a", "b", "c"]}).stage(J, st_name).profile == pytest.approx((0.2, 0.5))


def test_packing_is_measured_from_the_fold_time_spread():
    """Five folds of 20 s on 8 slots: 1 unit takes 20 s per unit, 2 take 20, 3 take 13.3 (makespan 40 / 3), 4 take 15:
    three units per pool give the least time per unit."""
    ref = {(J, "cv"): _ref(a=100.0, b=100.0, c=100.0)}
    measured = [_m(k, 100.0, stage="cv", folds=(20.0,) * 5) for k in ("a", "b", "c")]
    assert _build(measured, ref, {(J, "cv"): ["a", "b", "c"]}, slots=8).stage(J, "cv").packing == 3


# ---------------------------------------------------------------------------------------------- the load records
def test_cost_record_holds_the_o13_record():
    assert B.REFERENCE_LOAD_RECORD == B.LoadRecord(source="tf46_refit-d6bb375", load=25, worst_ratio=4.87)
    costs = _build([_m("a", 100.0)], {(J, S): _ref(a=100.0)}, {(J, S): ["a"]})
    assert costs.loads[0] == B.REFERENCE_LOAD_RECORD


def test_first_build_holds_the_measurement_run_record():
    """The measurement run's own record comes from the same unit times as the central costs, in the same pass."""
    costs = _build(
        [_m("a", 100.0), _m("b", 300.0, label="job-2")], {(J, S): _ref(a=100.0, b=200.0)}, {(J, S): ["a", "b"]}
    )
    (own,) = [r for r in costs.loads if r.source == "measure-1"]
    assert own.load == 25 and own.worst_ratio > 0


def _central(costs_by_key):
    units = {k: K.UnitCost(v, v) for k, v in costs_by_key.items()}
    return K.Costs(state="measured", fuse_below_s=300, chains={}, stages={(J, S): K.StageCost((1.0, 1.0, 1.0), units)})


def test_job_ratio_is_the_median_of_its_finished_units():
    rows = [B.UnitRow(J, S, "a", 100.0, "j1"), B.UnitRow(J, S, "b", 300.0, "j1"), B.UnitRow(J, S, "c", 400.0, "j1")]
    rec = B.run_load_record(rows, _central({"a": 100.0, "b": 100.0, "c": 100.0}), run_key="r", launch_loads=[25])
    assert rec.worst_ratio == pytest.approx(3.0)  # the median of 1, 3, 4


def test_run_worst_ratio_is_the_highest_job_median():
    rows = [B.UnitRow(J, S, "a", 200.0, "j1"), B.UnitRow(J, S, "b", 500.0, "j2"), B.UnitRow(J, S, "c", 100.0, "j2")]
    rec = B.run_load_record(rows, _central({"a": 100.0, "b": 100.0, "c": 100.0}), run_key="r", launch_loads=[25])
    assert rec.worst_ratio == pytest.approx(3.0)  # j1: 2.0; j2: median(5, 1) = 3.0


def test_highest_unit_ratio_is_recorded_beside_it():
    rows = [B.UnitRow(J, S, "a", 200.0, "j1"), B.UnitRow(J, S, "b", 500.0, "j2"), B.UnitRow(J, S, "c", 100.0, "j2")]
    rec = B.run_load_record(rows, _central({"a": 100.0, "b": 100.0, "c": 100.0}), run_key="r", launch_loads=[25])
    assert rec.highest_unit_ratio == pytest.approx(5.0)


def test_unfinished_units_are_counted_not_used():
    rows = [B.UnitRow(J, S, "a", 200.0, "j1"), B.UnitRow(J, S, "b", None, "j1")]
    rec = B.run_load_record(rows, _central({"a": 100.0, "b": 100.0}), run_key="r", launch_loads=[25])
    assert (rec.worst_ratio, rec.n_finished, rec.n_unfinished) == (pytest.approx(2.0), 1, 1)


def test_a_run_ledger_with_no_l_needs_load():
    rows = [B.UnitRow(J, S, "a", 200.0, "j1")]
    with pytest.raises(ValueError, match="--load"):
        B.run_load_record(rows, _central({"a": 100.0}), run_key="r", launch_loads=[])
    assert B.run_load_record(rows, _central({"a": 100.0}), run_key="r", launch_loads=[], load=20).load == 20


def test_a_run_with_several_launches_takes_its_lowest_l():
    rows = [B.UnitRow(J, S, "a", 200.0, "j1")]
    assert B.run_load_record(rows, _central({"a": 100.0}), run_key="r", launch_loads=[25, 18, 30]).load == 18


def test_fold_loads_adds_and_never_changes_an_entry():
    base = _build([_m("a", 100.0)], {(J, S): _ref(a=100.0)}, {(J, S): ["a"]})
    new = B.LoadRecord(source="run-2", load=30, worst_ratio=2.1)
    changed_o13 = B.LoadRecord(source="tf46_refit-d6bb375", load=25, worst_ratio=9.9)
    folded = B.fold_loads(base, [new, changed_o13])
    assert folded.loads[: len(base.loads)] == base.loads and folded.loads[-1] == new
    assert [r for r in folded.loads if r.source == "tf46_refit-d6bb375"] == [B.REFERENCE_LOAD_RECORD]


def test_rebuild_keeps_the_load_entries():
    first = _build([_m("a", 100.0)], {(J, S): _ref(a=100.0)}, {(J, S): ["a"]})
    folded = B.fold_loads(first, [B.LoadRecord(source="run-2", load=30, worst_ratio=2.1)])
    again = _build([_m("a", 110.0)], {(J, S): _ref(a=100.0)}, {(J, S): ["a"]}, existing=folded)
    assert {r.source for r in folded.loads} <= {r.source for r in again.loads}


def test_the_record_round_trips_through_costs_toml(tmp_path):
    costs = _build([_m("a", 100.0), _m("b", 300.0)], {(J, S): _ref(a=100.0, b=200.0)}, {(J, S): ["a", "b"]})
    path = tmp_path / "costs.toml"
    path.write_text(B.dump_costs(costs), encoding="utf-8")
    back = K.load_costs(path)
    assert back.state == "measured" and back.stage(J, S).ratios == costs.stage(J, S).ratios
    assert back.loads == costs.loads and back.unit(J, S, "b") == costs.unit(J, S, "b")


def _borrowing():
    ref = {(J, "study"): _ref(a=100.0, b=200.0, c=400.0), (J, "cv"): _ref(only=50.0)}
    measured = [_m("a", 120.0, stage="study"), _m("b", 200.0, stage="study"), _m("c", 600.0, stage="study")]
    planned = {(J, "study"): ["a", "b", "c"], (J, "cv"): ["only"]}
    return measured, ref, planned


def test_a_stage_the_run_cannot_reach_borrows_its_instance_ratios(tmp_path):
    """Owner ruling 107: a stage after its instance's stop stage never runs in the measurement run; it costs its
    reference times x the 3 ratios of the measured stop stage, and the record names the stage it borrows from."""
    measured, ref, planned = _borrowing()
    costs = _build(measured, ref, planned, borrow={(J, "cv"): "study"})
    study, cv = costs.stage(J, "study"), costs.stage(J, "cv")
    assert study.ratios == pytest.approx((1.2, 1.0, 1.5)) and study.borrowed_from == ""
    assert cv.ratios == study.ratios and cv.borrowed_from == "study"
    assert (cv.units["only"].limit_s, cv.units["only"].central_s) == pytest.approx((75.0, 60.0))
    assert costs.chains[J] == pytest.approx(480.0 + 60.0)  # the borrowed stage is on the job's chain
    path = tmp_path / "costs.toml"
    path.write_text(B.dump_costs(costs), encoding="utf-8")
    assert K.load_costs(path).stage(J, "cv").borrowed_from == "study"


def test_a_borrowing_stage_needs_reference_times_and_a_measured_lender():
    measured, ref, planned = _borrowing()
    with pytest.raises(ValueError, match="cv"):
        _build(measured, {(J, "study"): ref[(J, "study")]}, planned, borrow={(J, "cv"): "study"})
    with pytest.raises(ValueError, match="fit"):
        _build(measured, ref, planned, borrow={(J, "cv"): "fit"})


def test_a_new_unit_costs_the_longest_measured_unit_of_its_stage(tmp_path):
    """Spec 8 b: a unit with no 2026-11-17 time (a new unit, known only once its upstream ran) costs the measured cost
    of the longest unit of its stage by input size; the record keeps that cost per stage for the lookup."""
    ref = {(J, S): _ref(a=100.0, b=200.0)}
    costs = _build([_m("a", 100.0, size=10), _m("b", 300.0, size=50)], ref, {(J, S): ["a", "b"]})
    new = costs.unit(J, S, "not_on_the_reference_day")
    assert new == costs.stage(J, S).new_unit and (new.limit_s, new.central_s) == pytest.approx((300.0, 300.0))
    path = tmp_path / "costs.toml"
    path.write_text(B.dump_costs(costs), encoding="utf-8")
    assert K.load_costs(path).unit(J, S, "another_new_unit") == new


def test_a_borrowed_stage_prices_a_new_unit_by_its_longest_reference_unit():
    measured, ref, planned = _borrowing()
    costs = _build(measured, ref, planned, borrow={(J, "cv"): "study"})
    new = costs.unit(J, "cv", "new")
    assert (new.limit_s, new.central_s) == pytest.approx((75.0, 60.0))  # 50 s x the largest and the median ratio


# ---------------------------------------------------------------------------------------------- a retrieved run
def test_load_record_takes_the_run_l_from_the_run_ledger(tmp_path):
    """`load-record` reads the run's launch loads from its run ledger and the unit ledgers of its store."""
    run = tmp_path / "staging" / "r1"
    (run / "extract" / "t1").mkdir(parents=True)
    (run / B.RUN_LEDGER).write_text(json.dumps({"max_jobs": 30, "load": 28}) + "\n", encoding="utf-8")
    for key, wall in (("a", 200.0), ("b", 300.0)):
        rec = {"stage": S, "key": key, "outcome": "done", "wall_s": wall, "job_label": "j1"}
        (run / "extract" / "t1" / f"{key}.ledger.json").write_text(json.dumps(rec), encoding="utf-8")
    rec = B.load_record_of(run, _central({"a": 100.0, "b": 100.0}), run_key="r1", job=J)
    assert rec.load == 28 and rec.worst_ratio == pytest.approx(2.5) and rec.n_finished == 2
    out = B.write_load_record(tmp_path / "staging", rec)
    assert pathlib.Path(out).name == "r1.load.json" and json.loads(pathlib.Path(out).read_text())["load"] == 28


# ---------------------------------------------------------------------------------------------- a measurement run
def _stage_run(tmp_path, *, verdict="use", end=True):
    """A fetched measurement run key: one job (label ``j1``) with its calibration record, two study unit ledgers
    (one with inner times) and the job's log with the study's trial lines."""
    run = tmp_path / "rk"
    (run / "_calibration").mkdir(parents=True)
    rec = {"start": {"wall_s": 316.8, "host_ratio": 1.1}, "stages": ["study"], "label": "j1", "verdict": verdict}
    if end:
        rec.update(end={"wall_s": 374.4, "host_ratio": 1.3}, host_ratio=1.2)
    (run / "_calibration" / "j1.json").write_text(json.dumps(rec), encoding="utf-8")
    gen = run / "xshot_occurrence" / "study" / "abc"
    gen.mkdir(parents=True)
    for key, wall, inner in (("public_f0", 120.0, [["0000", 10.0], ["0001", 12.5]]), ("public_f1", 60.0, [])):
        led = {"stage": "study", "key": key, "outcome": "done", "wall_s": wall, "job_label": "j1",
               "peak_rss_bytes": 1000, "inner_seconds": inner}  # fmt: skip
        (gen / f"{key}.ledger.json").write_text(json.dumps(led), encoding="utf-8")
    (run / "_logs").mkdir()
    (run / "_logs" / "j1.log").write_text(
        "[progress] study public_f0 trial 1/2 best=0.5 in 50.0 s\n"
        "[progress] study public_f1 trial 1/2 best=0.4 in 20.0 s\n"
        "[progress] study public_f0 trial 2/2 best=0.4 in 110.0 s\n",
        encoding="utf-8",
    )
    return run


def test_measured_units_take_their_job_host_ratio_and_their_trial_and_fold_times(tmp_path):
    units, left_out = B.measured_units_of(_stage_run(tmp_path), job=J)
    by_key = {u.key: u for u in units}
    assert left_out == () and sorted(by_key) == ["public_f0", "public_f1"]
    f0 = by_key["public_f0"]
    assert (f0.stage, f0.seconds, f0.host_ratio, f0.job_label) == ("study", 120.0, 1.2, "j1")
    assert f0.trial_seconds == (50.0, 110.0) and f0.fold_seconds == (10.0, 12.5) and f0.peak_rss_bytes == 1000
    assert by_key["public_f1"].trial_seconds == (20.0,)


def test_a_job_without_a_use_verdict_is_left_out(tmp_path):
    """A pair of readings more than 1.25x apart repeats the job (spec 8 b): its units are not measured."""
    units, left_out = B.measured_units_of(_stage_run(tmp_path, verdict="repeat"), job=J)
    assert units == [] and left_out == ("j1",)


def test_the_one_trial_hpo_is_read_as_a_done_unit_with_its_trial_time(tmp_path):
    """Owner ruling 113: the measurement HPO runs one trial and ends by itself: a done unit with both readings, its
    trial time from its log; its stage is priced as an HPO by its stage name."""
    run = tmp_path / "rk"
    (run / "_calibration").mkdir(parents=True)
    rec = {"start": {"wall_s": 288.0, "host_ratio": 1.1}, "end": {"wall_s": 300.0, "host_ratio": 1.1},
           "host_ratio": 1.1,
           "stages": ["hpo"], "label": "h1", "verdict": "use"}  # fmt: skip
    (run / "_calibration" / "h1.json").write_text(json.dumps(rec), encoding="utf-8")
    gen = run / "xsuccess" / "hpo" / "g"
    gen.mkdir(parents=True)
    led = {"stage": "hpo", "key": "only", "outcome": "done", "wall_s": 700.0, "job_label": "h1"}
    (gen / "only.ledger.json").write_text(json.dumps(led), encoding="utf-8")
    (run / "_logs").mkdir()
    (run / "_logs" / "h1.log").write_text("[progress] study xsuccess trial 1/1 best=0.5 in 600.0 s\n", encoding="utf-8")
    units, left_out = B.measured_units_of(run, job="xsuccess")
    assert left_out == ()
    (u,) = units
    assert (u.stage, u.key, u.seconds, u.trial_seconds, u.host_ratio) == ("hpo", "only", 700.0, (600.0,), 1.1)
    assert B.hpo_stages_of(units) == {("xsuccess", "hpo")}


def test_reference_stages_merge_tiers_and_variants_at_the_longest_time():
    """The record is keyed by (job, stage): a unit key on several tiers or variants keeps its longest time."""
    times = {J: {"public": {"default": {S: {"a": 10.0, "b": 20.0}}, "position_only": {S: {"a": 15.0}}},
                 "sc_extended": {"default": {S: {"c": 30.0}}}}}  # fmt: skip
    (ref,) = B.reference_stages(times).values()
    assert dict(ref.times) == {"a": 15.0, "b": 20.0, "c": 30.0}


def _measure_campaign(tmp_path) -> pathlib.Path:
    from scripts.hf_jobs import campaign as C

    header = pathlib.Path("scripts/hf_jobs/campaigns/move_b.toml").read_text(encoding="utf-8").split("[[jobs]]")[0]
    body = (
        '[[jobs]]\njob = "ghost_outfield"\ntier = "owner"\ndataset = "tc3"\nvariants = ["default"]\n'
        'stop_after = "extract"\n[jobs.measure]\nextract = ["m1", "m2", "m3"]\n'
    )
    p = tmp_path / "measure.toml"
    p.write_text(header.replace("[campaign]\n", "[campaign]\nmeasurement = true\n", 1) + body, encoding="utf-8")
    assert C.load_campaign(p).measurement
    return p


def test_build_reads_a_fetched_measurement_run(tmp_path):
    """`build`: the measured units of each run key against the 2026-11-17 times, the stages after the stop stage
    borrowing its ratios (ruling 107), and the run's own load record at the `L` of its run ledger."""
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    c = C.load_campaign(camp)
    rk = C.run_key(c, "c" * 40, "ghost_outfield", "owner")
    run = tmp_path / "staging" / rk
    (run / "_calibration").mkdir(parents=True)
    cal = {"verdict": "use", "host_ratio": 1.0, "start": {"host_ratio": 1.0}, "end": {"host_ratio": 1.0}}
    (run / "_calibration" / "j1.json").write_text(json.dumps(cal), encoding="utf-8")
    gen = run / "ghost_outfield" / "extract" / "g"
    gen.mkdir(parents=True)
    for key, wall in (("m1", 12.0), ("m2", 20.0), ("m3", 45.0)):
        led = {"stage": "extract", "key": key, "outcome": "done", "wall_s": wall, "job_label": "j1"}
        (gen / f"{key}.ledger.json").write_text(json.dumps(led), encoding="utf-8")
    (run / B.RUN_LEDGER).write_text(json.dumps({"max_jobs": 25, "load": 20}) + "\n", encoding="utf-8")
    times = {"ghost_outfield": {"owner": {"default": {
        "extract": {"m1": 10.0, "m2": 20.0, "m3": 30.0, "m4": 40.0},
        "cv": {"0000": 5.0}, "fit": {"only": 50.0}, "assemble": {"only": 8.0},
    }}}}  # fmt: skip
    costs = B.build_from_run(camp, tmp_path / "staging", times, commit="c" * 40)
    ext = costs.stage("ghost_outfield", "extract")
    assert (
        ext.ratios == pytest.approx((1.2, 1.0, 1.5)) and costs.unit("ghost_outfield", "extract", "m4").limit_s == 60.0
    )
    assert costs.stage("ghost_outfield", "fit").borrowed_from == "extract"
    assert costs.unit("ghost_outfield", "fit", "only").central_s == pytest.approx(60.0)  # 50 s x the median 1.2
    assert [r.load for r in costs.loads] == [25, 20]  # the reference load record, then this run's own at its L


class _FakeHub:
    """The HF reads `fetch` makes: a bucket listing, a batch download, the run's jobs and their logs."""

    def __init__(self, files: dict[str, bytes], jobs: list):
        self.files, self.jobs, self.downloads = files, jobs, 0

    def list_bucket_tree(self, bucket, *, prefix, recursive):
        return [type("E", (), {"path": p})() for p in sorted(self.files) if p.startswith(prefix)]

    def download_bucket_files(self, bucket, pairs, *, raise_on_missing_files):
        self.downloads += 1
        for src, dest in pairs:
            pathlib.Path(dest).write_bytes(self.files[src])

    def list_jobs(self, *, labels):
        return [j for j in self.jobs if all(j.labels.get(k) == v for k, v in labels.items())]

    def fetch_job_logs(self, *, job_id):
        return [f"log of {job_id}"]


def test_fetch_mirrors_ledgers_calibration_records_and_job_logs(tmp_path):
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    c = C.load_campaign(camp)
    commit = "c" * 40
    rk = C.run_key(c, commit, "ghost_outfield", "owner")
    files = {
        f"{rk}/ghost_outfield/extract/g/m1.ledger.json": b"{}",
        f"{rk}/ghost_outfield/extract/g/m1.parquet": b"result, not fetched",
        f"{rk}/_calibration/j1.json": b"{}",
        f"{rk}/{B.RUN_LEDGER}": b"{}",
    }
    labels = {"campaign": c.name, "commit": commit, "run_key": rk, "job": "ghost_outfield", "variant": "default",
              "stage": "extract", "shard": "0of1"}  # fmt: skip
    old = type("J", (), {"id": "old", "labels": labels, "created_at": "2026-12-01T00:00:00"})()
    new = type("J", (), {"id": "new", "labels": labels, "created_at": "2026-12-01T01:00:00"})()
    hub = _FakeHub(files, [old, new])
    (run,) = B.fetch_run(camp, tmp_path / "staging", commit=commit, api=hub)
    got = sorted(p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file())
    assert got == ["_calibration/j1.json", "_logs/ghost_outfield.default.extract.0of1.log", B.RUN_LEDGER,
                   "ghost_outfield/extract/g/m1.ledger.json"]  # fmt: skip
    assert (run / "_logs" / "ghost_outfield.default.extract.0of1.log").read_text(encoding="utf-8") == "log of new"
    assert hub.downloads == 1


def test_reference_reads_the_unit_times_and_the_trial_shares_of_a_run(tmp_path):
    """`reference`: the reference day's unit times from its unit ledgers (done units only), and each study or HPO
    unit's share of its wall time at each trial from its job's log (spec 8 c: the reference profile)."""
    rk = "tf46_refit-3ec4b79-xsuccess-public"
    led = {"stage": "hpo", "key": "only", "outcome": "done", "wall_s": 1000.0, "job_label": "xsuccess.default.hpo.0of1"}
    bad = {"stage": "extract", "key": "m9", "outcome": "failed", "wall_s": 5.0, "job_label": "x.default.extract.0of1"}
    ext = {"stage": "extract", "key": "m1", "outcome": "done", "wall_s": 3.0, "job_label": "x.default.extract.0of1"}
    files = {
        f"{rk}/xsuccess/hpo/g/only.ledger.json": json.dumps(led).encode(),
        f"{rk}/xsuccess/extract/g/m1.ledger.json": json.dumps(ext).encode(),
        f"{rk}/xsuccess/extract/g/m9.ledger.json": json.dumps(bad).encode(),
    }
    labels = {"campaign": "tf46_refit", "commit": "3" * 40, "run_key": rk, "job": "xsuccess", "variant": "default",
              "stage": "hpo", "shard": "0of1"}  # fmt: skip
    job = type("J", (), {"id": "h", "labels": labels, "created_at": "2026-11-17T00:00:00"})()

    extract_job = type("J", (), {"id": "x", "labels": {**labels, "stage": "extract"}, "created_at": "t"})()
    asked: list[str] = []

    class _Logs(_FakeHub):
        def fetch_job_logs(self, *, job_id):
            asked.append(job_id)
            return [
                "[progress] study xsuccess trial 1/2 best=0.5 in 100.0 s",
                "[progress] study xsuccess trial 2/2 best=0.4 in 900.0 s",
            ]

    times, shares = B.reference_of(
        _Logs(files, [job, extract_job]), bucket="b", campaign="tf46_refit", commit="3" * 40,
                                   prefix="tf46_refit-3ec4b79", staging=tmp_path)  # fmt: skip
    assert times == {"xsuccess": {"public": {"default": {"hpo": {"only": 1000.0}, "extract": {"m1": 3.0}}}}}
    assert shares == {"xsuccess": {"hpo": [[0.1, 0.9]]}}
    assert asked == ["h"]  # only a study or HPO job has trial lines: no other log is read
    (ref,) = [r for (j, s), r in B.reference_stages(times, shares).items() if s == "hpo"]
    assert ref.trial_shares == ((0.1, 0.9),)


# ---- review fixes ------------------------------------------------------------


def test_a_stage_keeps_the_three_ratios_of_its_shortest_median_and_longest_unit():
    """Spec 8 b: the 3 ratios are those of the stage's shortest, median and longest measured unit by their
    2026-11-17 time; the fillers (ruling 106) and the other units of a full run never enter the max or the median."""
    ref = {(J, S): _ref(a=100.0, b=200.0, c=300.0, d=400.0, e=500.0)}
    measured = [_m("a", 100.0), _m("b", 600.0), _m("c", 330.0), _m("d", 1000.0), _m("e", 600.0)]  # b, d: fillers
    st = _build(measured, ref, {(J, S): ["a", "b", "c", "d", "e"]}).stage(J, S)
    assert st.ratios == pytest.approx((1.0, 1.1, 1.2))
    assert st.units["b"].limit_s == pytest.approx(200.0 * 1.2) and st.units["b"].central_s == pytest.approx(200.0 * 1.1)


def test_the_measurement_run_record_reads_the_measured_times():
    """Spec 8 g: the run's own load record takes each unit's time as measured (as `load-record` does),
    so a host 2x slower than the reference day records a worst ratio of 2.0, not 1.0."""
    ref = {(J, S): _ref(a=100.0, b=200.0, c=300.0)}
    measured = [_m("a", 200.0, host=2.0), _m("b", 400.0, host=2.0), _m("c", 600.0, host=2.0)]
    costs = _build(measured, ref, {(J, S): ["a", "b", "c"]})
    (own,) = [r for r in costs.loads if r.source == "measure-1"]
    assert own.worst_ratio == pytest.approx(2.0)


# ---- the calibration repeat (owner ruling 115) ------------------------------------------------------------------


def _attempt(staging, rk, *, start, end, wall=12.0):
    """One attempt store of the measured ghost_outfield instance: its calibration pair and one extract unit."""
    run = staging / rk
    (run / "_calibration").mkdir(parents=True)
    from scripts.hf_jobs.calibrate import calibration_verdict

    rec = {"start": {"wall_s": 288.0 * start, "host_ratio": start}, "end": {"wall_s": 288.0 * end, "host_ratio": end},
           "host_ratio": (start + end) / 2, "stages": ["extract"], "label": "j1",
           "verdict": calibration_verdict([(start, end)]).action}  # fmt: skip
    (run / "_calibration" / "j1.json").write_text(json.dumps(rec), encoding="utf-8")
    gen = run / "ghost_outfield" / "extract" / "g"
    gen.mkdir(parents=True)
    for key in ("m1", "m2", "m3"):
        led = {"stage": "extract", "key": key, "outcome": "done", "wall_s": wall, "job_label": "j1"}
        (gen / f"{key}.ledger.json").write_text(json.dumps(led), encoding="utf-8")
    (run / B.RUN_LEDGER).write_text(json.dumps({"max_jobs": 25, "load": 20}) + "\n", encoding="utf-8")


def _times():
    return {"ghost_outfield": {"owner": {"default": {"extract": {"m1": 10.0, "m2": 10.0, "m3": 10.0},
                                                     "cv": {"0000": 5.0}, "fit": {"only": 50.0},
                                                     "assemble": {"only": 8.0}}}}}  # fmt: skip


def test_a_wide_calibration_pair_refuses_the_build_and_names_the_remeasure(tmp_path):
    """Ruling 115: a job whose two readings differ by more than 1.25x is never dropped silently: the build refuses and
    names the remeasure command of its instance with the next attempt."""
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    rk = C.run_key(C.load_campaign(camp), "c" * 40, "ghost_outfield", "owner")
    _attempt(tmp_path / "staging", rk, start=1.0, end=1.5)
    with pytest.raises(SystemExit, match=r"remeasure --instance \S+ --attempt 1"):
        B.build_from_run(camp, tmp_path / "staging", _times(), commit="c" * 40)


def test_a_remeasured_job_is_used_from_its_attempt(tmp_path):
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    rk = C.run_key(C.load_campaign(camp), "c" * 40, "ghost_outfield", "owner")
    _attempt(tmp_path / "staging", rk, start=1.0, end=1.5, wall=99.0)
    _attempt(tmp_path / "staging", f"{rk}-m1", start=1.0, end=1.1, wall=21.0)
    costs = B.build_from_run(camp, tmp_path / "staging", _times(), commit="c" * 40)
    ext = costs.stage("ghost_outfield", "extract")
    assert ext.ratios == pytest.approx((2.0, 2.0, 2.0))  # 21 s / host 1.05 / 10 s: the attempt's units only
    assert ext.host_ratio == pytest.approx(1.05)


def test_the_third_wide_pair_is_a_report_with_its_three_readings(tmp_path):
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    rk = C.run_key(C.load_campaign(camp), "c" * 40, "ghost_outfield", "owner")
    for n, (a, b) in enumerate(((1.0, 1.5), (1.0, 1.4), (1.2, 1.9))):
        _attempt(tmp_path / "staging", rk if n == 0 else f"{rk}-m{n}", start=a, end=b)
    with pytest.raises(SystemExit, match="REPORT to the owner") as info:
        B.build_from_run(camp, tmp_path / "staging", _times(), commit="c" * 40)
    assert "(1.0, 1.5)" in str(info.value) and "(1.0, 1.4)" in str(info.value) and "(1.2, 1.9)" in str(info.value)


def test_build_reads_every_campaign_of_the_measurement_run(tmp_path):
    """Owner ruling 121: the xG follow-on phases are campaigns of their own; `build` takes every campaign file of the
    measurement run and reads the units of each."""
    from scripts.hf_jobs import campaign as C

    first = _measure_campaign(tmp_path)
    second = tmp_path / "phase.toml"
    second.write_text(
        first.read_text(encoding="utf-8")
        .replace('name = "move_b"', 'name = "move_b_phase"', 1)
        .replace('extract = ["m1", "m2", "m3"]', 'extract = ["m4"]'),
        encoding="utf-8",
    )
    rk1 = C.run_key(C.load_campaign(first), "c" * 40, "ghost_outfield", "owner")
    rk2 = C.run_key(C.load_campaign(second), "c" * 40, "ghost_outfield", "owner")
    _attempt(tmp_path / "staging", rk1, start=1.0, end=1.0, wall=10.0)  # m1-m3 at ratio 1.0
    run2 = tmp_path / "staging" / rk2
    _attempt(tmp_path / "staging", rk2, start=1.0, end=1.0)
    for key in ("m1", "m2", "m3"):
        (run2 / "ghost_outfield" / "extract" / "g" / f"{key}.ledger.json").unlink()
    led = {"stage": "extract", "key": "m4", "outcome": "done", "wall_s": 50.0, "job_label": "j1"}
    (run2 / "ghost_outfield" / "extract" / "g" / "m4.ledger.json").write_text(json.dumps(led), encoding="utf-8")
    times = _times()
    times["ghost_outfield"]["owner"]["default"]["extract"]["m4"] = 10.0
    costs = B.build_from_run([first, second], tmp_path / "staging", times, commit="c" * 40)
    assert max(costs.stage("ghost_outfield", "extract").ratios) == pytest.approx(5.0)  # m4 of the second campaign


# ---- (owner ruling 122) ---------------------------------------------


def _two_jobs(staging, rk, pairs, wall=12.0):
    """An attempt store with two jobs of the instance: ``j1`` (units m1, m2) and ``j2`` (unit m3), each with its
    pair."""
    run = staging / rk
    (run / "_calibration").mkdir(parents=True)
    gen = run / "ghost_outfield" / "extract" / "g"
    gen.mkdir(parents=True)
    for label, (start, end), keys in (("j1", pairs[0], ("m1", "m2")), ("j2", pairs[1], ("m3",))):
        if start is not None:
            rec = {"start": {"host_ratio": start}, "host_ratio": start, "stages": ["extract"], "label": label,
                   "verdict": "started"}  # fmt: skip
            if end is not None:
                rec.update(end={"host_ratio": end}, host_ratio=(start + end) / 2, verdict="use")
            (run / "_calibration" / f"{label}.json").write_text(json.dumps(rec), encoding="utf-8")
        for key in keys:
            led = {"stage": "extract", "key": key, "outcome": "done", "wall_s": wall, "job_label": label}
            (gen / f"{key}.ledger.json").write_text(json.dumps(led), encoding="utf-8")
    (run / B.RUN_LEDGER).write_text(json.dumps({"max_jobs": 25, "load": 20}) + "\n", encoding="utf-8")


def test_each_job_is_used_from_its_latest_narrow_attempt(tmp_path):
    """Ruling 122: a remeasure reruns the whole instance; a job narrow in attempt 0 and wide in the rerun keeps
    attempt 0, and the job that was wide is used from the rerun: no further remeasure."""
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    rk = C.run_key(C.load_campaign(camp), "c" * 40, "ghost_outfield", "owner")
    _two_jobs(tmp_path / "staging", rk, [(1.0, 1.0), (1.0, 1.5)])
    _two_jobs(tmp_path / "staging", f"{rk}-m1", [(1.0, 1.4), (1.0, 1.1)])
    costs = B.build_from_run(camp, tmp_path / "staging", _times(), commit="c" * 40)
    assert costs.stage("ghost_outfield", "extract").units


def test_a_job_with_no_end_reading_refuses_the_build_by_name(tmp_path):
    """(ii): a job whose units finished but whose record has no end reading is never dropped silently."""
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    rk = C.run_key(C.load_campaign(camp), "c" * 40, "ghost_outfield", "owner")
    _two_jobs(tmp_path / "staging", rk, [(1.0, 1.0), (1.0, None)])
    with pytest.raises(SystemExit, match=r"j2.*no end reading.*remeasure"):
        B.build_from_run(camp, tmp_path / "staging", _times(), commit="c" * 40)


def test_fetch_mirrors_each_remeasure_store(tmp_path):
    """(i): `fetch` mirrors the remeasure stores `<run key>-m<N>` beside the run key, so `build` reads them."""
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    rk = C.run_key(C.load_campaign(camp), "c" * 40, "ghost_outfield", "owner")
    files = {
        f"{rk}/ghost_outfield/extract/g/m1.ledger.json": b"{}",
        f"{rk}-m1/ghost_outfield/extract/g/m1.ledger.json": b"{}",
        f"{rk}-m1/_calibration/j1.json": b"{}",
        f"{rk}-other/ghost_outfield/extract/g/m1.ledger.json": b"{}",  # another run key: not this instance
    }
    dirs = B.fetch_run(camp, tmp_path / "staging", commit="c" * 40, api=_FakeHub(files, []))
    assert (tmp_path / "staging" / f"{rk}-m1" / "_calibration" / "j1.json").exists()
    assert not (tmp_path / "staging" / f"{rk}-other").exists()
    assert {d.name for d in dirs} == {rk, f"{rk}-m1"}


def test_only_an_hpo_stage_with_its_trial_is_priced_as_an_hpo():
    """The HPO is the `hpo` stage with a trial time; a study unit with trial lines is not, and an `hpo` unit
    with no trial line is not."""
    hpo = _m("only", 700.0, job="xsuccess", stage="hpo", trials=(600.0,))
    assert B.hpo_stages_of([hpo]) == {("xsuccess", "hpo")}
    assert B.hpo_stages_of([_m("only", 700.0, job="xsuccess", stage="hpo")]) == set()
    assert B.hpo_stages_of([_m("a", 100.0, stage="study", trials=(10.0, 100.0))]) == set()


# ---- review fixes --------------------------------------------------------------


def test_a_job_is_used_from_its_latest_narrow_attempt_not_an_earlier_one(tmp_path):
    """Of two narrow attempts the latest is used, and only its units (narrow_first, narrow_all)."""
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    rk = C.run_key(C.load_campaign(camp), "c" * 40, "ghost_outfield", "owner")
    _attempt(tmp_path / "staging", rk, start=1.0, end=1.0, wall=10.0)
    _attempt(tmp_path / "staging", f"{rk}-m1", start=1.0, end=1.0, wall=30.0)
    ext = B.build_from_run(camp, tmp_path / "staging", _times(), commit="c" * 40).stage("ghost_outfield", "extract")
    assert ext.ratios == pytest.approx((3.0, 3.0, 3.0))


def test_a_pair_of_exactly_1_25_is_narrow_in_the_build(tmp_path):
    """(narrow_lt): spec 8 b repeats a pair more than 1.25x apart; exactly 1.25x is used."""
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    rk = C.run_key(C.load_campaign(camp), "c" * 40, "ghost_outfield", "owner")
    _attempt(tmp_path / "staging", rk, start=1.0, end=1.25)
    assert B.build_from_run(camp, tmp_path / "staging", _times(), commit="c" * 40).stage("ghost_outfield", "extract")


def test_a_job_with_no_end_reading_names_the_next_attempt_and_reaches_the_report(tmp_path):
    """(no_end_attempt_minus): a missing end reading asks for the next attempt under its own header, and
    counts toward the cap: the third attempt with no usable pair is a report to the owner."""
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    rk = C.run_key(C.load_campaign(camp), "c" * 40, "ghost_outfield", "owner")
    _two_jobs(tmp_path / "staging", rk, [(1.0, 1.0), (1.0, None)])
    with pytest.raises(SystemExit) as info:
        B.build_from_run(camp, tmp_path / "staging", _times(), commit="c" * 40)
    text = str(info.value)
    assert "--attempt 1" in text and "no end reading" in text and "more than 1.25x" not in text
    _two_jobs(tmp_path / "staging", f"{rk}-m1", [(1.0, 1.0), (1.0, 1.5)])
    _two_jobs(tmp_path / "staging", f"{rk}-m2", [(1.0, 1.0), (1.0, None)])
    with pytest.raises(SystemExit, match="REPORT to the owner") as info:
        B.build_from_run(camp, tmp_path / "staging", _times(), commit="c" * 40)
    assert "no end reading" in str(info.value) and "(1.0, 1.5)" in str(info.value)


def test_a_start_only_job_with_no_finished_unit_is_named(tmp_path):
    """A job that wrote its start reading and finished no unit refuses the build by name."""
    from scripts.hf_jobs import campaign as C

    camp = _measure_campaign(tmp_path)
    rk = C.run_key(C.load_campaign(camp), "c" * 40, "ghost_outfield", "owner")
    _two_jobs(tmp_path / "staging", rk, [(1.0, 1.0), (1.0, None)])
    for p in (tmp_path / "staging" / rk / "ghost_outfield" / "extract" / "g").glob("m3.ledger.json"):
        p.unlink()  # j2 finished no unit
    with pytest.raises(SystemExit, match=r"j2.*no end reading"):
        B.build_from_run(camp, tmp_path / "staging", _times(), commit="c" * 40)
