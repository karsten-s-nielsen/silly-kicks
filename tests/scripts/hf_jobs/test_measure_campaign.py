"""The measurement job (refit 4.144.0, spec 8 b; owner rulings 106 and 107).

A measurement campaign (``[campaign] measurement = true``) runs the calibration in every job. A job of it can stop
after one stage (``stop_after``) and run only chosen units of that stage (``[jobs.measure] <stage> = [keys]``): the
stages before it run in full, the chosen units run in ONE job, the stage is never reduced, and no stage after it
runs. The instance is done when its chosen units are done."""

from __future__ import annotations

import pathlib

import pytest

from scripts import _stages as s
from scripts.hf_jobs import campaign as C
from scripts.hf_jobs.campaign import load_campaign
from scripts.hf_jobs.driver import _instances_done, decide
from tests.scripts.hf_jobs.test_hf_driver import _ctx, _inst, _realplan, _run, _work

SHA = "abcdef1" + "0" * 33
_HEADER = pathlib.Path("scripts/hf_jobs/campaigns/move_b.toml").read_text(encoding="utf-8").split("[[jobs]]", 1)[0]
_JOB = '[[jobs]]\njob = "validate_cover_shadow_rq1"\ntier = "owner"\nvariants = ["default"]\n'


def _campaign(tmp_path, body: str, *, measurement: bool = True) -> pathlib.Path:
    header = _HEADER.replace("[campaign]\n", "[campaign]\nmeasurement = true\n", 1) if measurement else _HEADER
    assert ("measurement = true" in header) == measurement
    p = tmp_path / "c.toml"
    p.write_text(header + body, encoding="utf-8")
    return p


# ---- the campaign format --------------------------------------------------------------------------------------


def test_a_measurement_job_carries_its_stop_stage_and_chosen_units(tmp_path):
    p = _campaign(tmp_path, _JOB + 'stop_after = "study"\n[jobs.measure]\nstudy = ["u2", "u4", "u5"]\n')
    c = C.load_campaign(p)
    assert c.measurement is True
    assert (c.jobs[0].stop_after, c.jobs[0].measure_units) == ("study", ("u2", "u4", "u5"))
    (inst,) = C.instances(c, SHA)
    assert (inst.stop_after, inst.measure_units) == ("study", ("u2", "u4", "u5"))


def test_a_campaign_without_the_mark_is_no_measurement(tmp_path):
    c = C.load_campaign(_campaign(tmp_path, _JOB, measurement=False))
    assert c.measurement is False and c.jobs[0].stop_after is None and c.jobs[0].measure_units == ()


def test_a_stop_stage_outside_a_measurement_campaign_is_refused(tmp_path):
    p = _campaign(tmp_path, _JOB + 'stop_after = "study"\n', measurement=False)
    with pytest.raises(ValueError, match="measurement"):
        C.load_campaign(p)


def test_only_the_stop_stage_may_be_restricted(tmp_path):
    p = _campaign(tmp_path, _JOB + 'stop_after = "study"\n[jobs.measure]\nextract = ["a"]\n')
    with pytest.raises(ValueError, match="stop stage"):
        C.load_campaign(p)


def test_chosen_units_need_a_stop_stage(tmp_path):
    p = _campaign(tmp_path, _JOB + '[jobs.measure]\nstudy = ["u1"]\n')
    with pytest.raises(ValueError, match="stop_after"):
        C.load_campaign(p)


@pytest.mark.parametrize("units", ["[]", '["u1", "u1"]', "[1]", '"u1"'])
def test_chosen_units_are_distinct_keys(tmp_path, units):
    p = _campaign(tmp_path, _JOB + f'stop_after = "study"\n[jobs.measure]\nstudy = {units}\n')
    with pytest.raises(ValueError, match="measure"):
        C.load_campaign(p)


def test_a_one_shard_job_loads_only_in_a_measurement_campaign(tmp_path):
    """Spec 8 b: each moved pipeline and each xG pipeline runs "on one shard": every stage in ONE job."""
    c = C.load_campaign(_campaign(tmp_path, _JOB + "one_shard = true\n"))
    assert c.jobs[0].one_shard is True and C.instances(c, SHA)[0].one_shard is True
    with pytest.raises(ValueError, match="measurement"):
        C.load_campaign(_campaign(tmp_path, _JOB + "one_shard = true\n", measurement=False))
    with pytest.raises(ValueError, match="one_shard"):
        C.load_campaign(_campaign(tmp_path, _JOB + 'one_shard = "yes"\n'))


# ---- the driver -----------------------------------------------------------------------------------------------


def _two_stage_ctx(tmp_path):
    """``extract`` (2 units), then ``study`` (6 units) that needs it, then ``fit`` (1 unit) that needs the study."""
    return _ctx(
        tmp_path,
        (
            s.Stage(name="extract", units=lambda c: ["a", "b"], work=_work()),
            s.Stage(name="study", units=lambda c: [f"u{i}" for i in range(1, 7)], work=_work(), needs=("extract",)),
            s.Stage(name="fit", units=lambda c: ["only"], work=_work(), needs=("study",)),
        ),
    )


def _measured(stop: str = "study", units: tuple[str, ...] = ("u2", "u4", "u5")):
    from dataclasses import replace

    return replace(_inst(), stop_after=stop, measure_units=units)


def _dec(inst, plan, **kw):
    return decide(instances=[inst], plans={inst.id: plan}, live_jobs=[], attempts=3, max_shards=12, **kw)


def test_the_stages_before_the_stop_stage_run_in_full(tmp_path):
    ctx = _two_stage_ctx(tmp_path)
    d = _dec(_measured(), _realplan(ctx), units_per_job=20)
    assert d.fatal is None and not d.done
    assert [lx.stages for lx in d.launches] == [("extract",)]
    assert sorted(k for lx in d.launches for k in lx.keys) == ["a", "b"]


def test_the_chosen_units_run_in_one_job(tmp_path):
    ctx = _two_stage_ctx(tmp_path)
    _run(ctx, "extract", "a", "b")
    s.reduce_stage(ctx, "extract")
    d = _dec(_measured(), _realplan(ctx), units_per_job=1)  # one unit per job elsewhere: still ONE job here
    assert d.fatal is None and not d.done
    (launch,) = d.launches
    assert (launch.kind, launch.stages, launch.keys) == ("run", ("study",), ("u2", "u4", "u5"))


def test_a_measured_instance_is_done_when_its_chosen_units_are_done(tmp_path):
    """No reduce of the stop stage and no launch of the stage after it."""
    ctx = _two_stage_ctx(tmp_path)
    _run(ctx, "extract", "a", "b")
    s.reduce_stage(ctx, "extract")
    _run(ctx, "study", "u2", "u4", "u5")
    inst, plan = _measured(), _realplan(ctx)
    d = _dec(inst, plan, units_per_job=20)
    assert d.fatal is None and d.launches == () and d.done
    assert _instances_done([inst], {inst.id: plan}) == 1


def test_no_stage_after_an_unrestricted_stop_stage_runs(tmp_path):
    ctx = _two_stage_ctx(tmp_path)
    _run(ctx, "extract", "a", "b")
    s.reduce_stage(ctx, "extract")
    inst = _measured(units=())
    _run(ctx, "study", *[f"u{i}" for i in range(1, 7)])
    d = _dec(inst, _realplan(ctx), units_per_job=20)
    assert [lx.kind for lx in d.launches] == ["reduce"]  # an unrestricted stop stage reduces
    s.reduce_stage(ctx, "study")
    plan = _realplan(ctx)
    d = _dec(inst, plan, units_per_job=20)
    assert d.launches == () and d.done  # and `fit` never launches
    assert _instances_done([inst], {inst.id: plan}) == 1


def test_an_instance_without_a_stop_stage_counts_done_at_its_output(tmp_path):
    ctx = _two_stage_ctx(tmp_path)
    _run(ctx, "extract", "a", "b")
    s.reduce_stage(ctx, "extract")
    inst = _inst()
    assert _instances_done([inst], {inst.id: _realplan(ctx)}) == 0


@pytest.mark.parametrize(
    ("stop", "units", "match"),
    [("nope", (), "stop stage 'nope'"), ("study", ("u2", "u9"), "u9")],
)
def test_an_unknown_stop_stage_or_chosen_unit_is_fatal(tmp_path, stop, units, match):
    ctx = _two_stage_ctx(tmp_path)
    _run(ctx, "extract", "a", "b")
    s.reduce_stage(ctx, "extract")
    d = _dec(_measured(stop, units), _realplan(ctx), units_per_job=20)
    assert d.fatal is not None and d.fatal[0] == "measurement" and match in d.fatal[1]


def test_a_one_shard_instance_runs_each_stage_in_one_job(tmp_path):
    from dataclasses import replace

    ctx = _two_stage_ctx(tmp_path)
    _run(ctx, "extract", "a", "b")
    s.reduce_stage(ctx, "extract")
    inst = replace(_inst(), one_shard=True)
    (launch,) = _dec(inst, _realplan(ctx), units_per_job=1).launches
    assert (launch.stages, launch.keys) == (("study",), tuple(f"u{i}" for i in range(1, 7)))


def test_chosen_units_need_a_keyed_instance(tmp_path):
    """A download instance runs ``--shard I/N`` slices, so it cannot run chosen units: a configuration error."""
    from dataclasses import replace

    from scripts.hf_jobs.launch import DatasetMount

    ctx = _two_stage_ctx(tmp_path)
    inst = replace(_measured(), datasets=(DatasetMount("d", "ns/d", "rev", "download"),))
    d = _dec(inst, _realplan(ctx), units_per_job=20)
    assert d.fatal is not None and d.fatal[0] == "measurement" and "download" in d.fatal[1]


# ---- the launch: the calibration at the start and the end of every measurement job -----------------------------


def test_a_calibration_job_mounts_the_pinned_dataset_and_passes_its_source():
    from scripts.hf_jobs import launch as L
    from scripts.hf_jobs.calibrate import load_pin
    from tests.scripts.hf_jobs.test_launch_typed import _spec

    pin = load_pin()
    spec = _spec(calibration=True)
    (calib,) = [v for v in L.volumes_for(spec) if v.mount_path == L.CALIBRATION_MOUNT]
    assert (calib.type, calib.source, calib.revision, calib.read_only) == ("dataset", pin.dataset, pin.revision, True)
    argv = L._run_argv(spec)
    assert argv[argv.index("--calibration-source") + 1] == L.CALIBRATION_MOUNT
    plain = _spec()
    assert "--calibration-source" not in L._run_argv(plain)
    assert all(v.mount_path != L.CALIBRATION_MOUNT for v in L.volumes_for(plain))


def test_a_measurement_campaign_job_calibrates_inside_its_limit(tmp_path):
    """Every job of a measurement campaign carries the calibration; its limit gains the time of the two readings."""
    from dataclasses import replace

    from scripts.hf_jobs import driver as D
    from tests.scripts.hf_jobs.test_hf_driver import _campaign as _driver_campaign
    from tests.scripts.hf_jobs.test_hf_driver import _FakeStore

    ctx = _two_stage_ctx(tmp_path)
    inst, plan = _measured(), _realplan(ctx)
    (launch,) = _dec(inst, plan, units_per_job=20).launches
    plain = D._job_spec(_driver_campaign(), "c" * 40, inst, launch, plan, store=_FakeStore())
    measured = D._job_spec(
        replace(_driver_campaign(), measurement=True), "c" * 40, inst, launch, plan, store=_FakeStore()
    )
    assert plain is not None and measured is not None
    assert (plain.calibration, measured.calibration) == (False, True)
    assert measured.timeout_s == plain.timeout_s + D.calibration_allowance_s()


def test_a_measured_job_writes_its_calibration_record(tmp_path, monkeypatch):
    """`_stages.main --calibration-source` runs the calibration before and after the job's stages and writes the
    record of both readings to the store's `_calibration/` folder, one file per job."""
    import json

    from scripts.hf_jobs import calibrate as cal
    from tests.scripts._toy_pipeline import PIPELINE

    store = tmp_path / "store"
    seen: list[tuple[str, int]] = []  # (source, stage files in the store) at each reading
    readings = iter([cal.CalibrationReading(288.0, 1.0), cal.CalibrationReading(316.8, 1.1)])

    def fake_calibration(work_dir, *, source_root, **_):
        files = [f for f in store.rglob("*") if f.is_file() and "_calibration" not in f.parts]
        seen.append((pathlib.Path(source_root).as_posix(), len(files)))
        return next(readings)

    monkeypatch.setattr(cal, "run_calibration", fake_calibration)
    monkeypatch.setenv("SILLY_KICKS_JOB_LABEL", "toy.default.env.0of1-abc")
    argv = ["--stages", "env", "--store", str(store), "--calibration-source", "/cal", "--allow-dirty"]
    assert s.main(PIPELINE, argv) == 0
    assert [src for src, _ in seen] == ["/cal", "/cal"]
    assert seen[0][1] == 0 and seen[1][1] > 0  # the first reading before the stage wrote, the second after
    rec = json.loads((store / "_calibration" / "toy.default.env.0of1-abc.json").read_text(encoding="utf-8"))
    assert rec["host_ratio"] == pytest.approx(1.05) and rec["verdict"] == "use" and rec["stages"] == ["env"]


# ---- the measurement plan -------------------------------------------------------------------------------------


def test_chosen_units_are_the_shortest_median_and_longest_plus_fillers():
    from scripts.hf_jobs.measure_plan import chosen_units

    times = {f"k{i:02d}": float(i) for i in range(11)}  # k00 is the shortest, k05 the median, k10 the longest
    assert chosen_units(times, 3) == ("k00", "k05", "k10")
    four = chosen_units(times, 4)
    assert len(four) == 4 and {"k00", "k05", "k10"} <= set(four)
    assert chosen_units(times, 20) == tuple(sorted(times))  # a stage with fewer units than the pack runs them all
    assert len(set(chosen_units({f"u{i}": 1.0 for i in range(50)}, 20))) == 20  # ties order by key, no repeats


def test_the_stop_stage_is_the_last_heavy_stage():
    from scripts.hf_jobs.measure_plan import pipeline_stages, stop_stage

    assert stop_stage(pipeline_stages("xshot_occurrence")) == "study"
    assert stop_stage(pipeline_stages("xsuccess")) == "hpo"
    assert stop_stage(pipeline_stages("ghost_outfield")) == "extract"


def test_coverage_measures_up_to_the_stop_stage_and_borrows_after_it(tmp_path):
    from scripts.hf_jobs.measure_plan import coverage

    body = (
        '[[jobs]]\njob = "xshot_occurrence"\ntier = "public"\nvariants = ["default"]\ndataset = "xshot187"\n'
        'arms = ["public"]\nstop_after = "study"\n'
    )
    measured, borrow = coverage(C.load_campaign(_campaign(tmp_path, body)))
    job = "xshot_occurrence"
    assert measured == {(job, s) for s in ("extract", "prep", "study")}
    assert borrow == {(job, s): "study" for s in ("cv", "select", "fit", "assemble")}


# ---- the measurement campaign file ----------------------------------------------------------------------------

_MEASURE = pathlib.Path("scripts/hf_jobs/campaigns/tf46_refit_measure.toml")
_THREE = ("tf46_refit", "cycle1", "tf46_attribution")


def _stages_of(names):
    from scripts.hf_jobs.measure_plan import pipeline_stages

    out = set()
    for name in names:
        for j in C.load_campaign(f"scripts/hf_jobs/campaigns/{name}.toml").jobs:
            out.update((j.job, s.name) for s in pipeline_stages(j.job))
    return out


def test_measure_campaign_covers_every_stage_of_the_three_campaigns():
    """Spec 8 b: no stage of the three campaigns lacks an entry: each is measured, or borrows (ruling 107) the ratios
    of a measured stop stage of its own job."""
    from scripts.hf_jobs.measure_plan import coverage

    c = C.load_campaign(_MEASURE)
    assert c.measurement and not c.adopt
    measured, borrow = coverage(c)
    assert _stages_of(_THREE) <= measured | set(borrow)
    assert all((job, lender) in measured for (job, _), lender in borrow.items())


def test_xshot_and_win_probability_run_in_full():
    """Owner ruling 108: their late stages have no 2026-11-17 time to borrow, so one instance of each runs every
    stage."""
    c = C.load_campaign(_MEASURE)
    for job in ("xshot_occurrence", "win_probability"):
        (j,) = [j for j in c.jobs if j.job == job]
        assert j.stop_after is None and j.measure_units == () and not j.one_shard


def test_xg_stages_have_cost_entries():
    """`train_xg` runs first, on one shard; the cohort, the four xT-GK entry points and `validate_xg`
    join with its artifact as their campaign input after it is retrieved (as in `xg_research.toml`). Each stage of
    each of them is measured, so the cost record holds an entry for every stage."""
    from scripts.hf_jobs import costs_build as B
    from scripts.hf_jobs.measure_plan import coverage

    c = C.load_campaign(_MEASURE)
    (train,) = [j for j in c.jobs if j.job == "xg"]
    assert train.one_shard and train.stop_after is None
    xg = C.load_campaign("scripts/hf_jobs/campaigns/xg_research.toml")
    phase2 = dataclasses_replace_jobs(xg, one_shard=True)
    measured, borrow = coverage(phase2)
    assert borrow == {} and measured == _stages_of(["xg_research"])
    units = [B.MeasuredUnit(job=j, stage=s, key="only", seconds=10.0, host_ratio=1.0) for j, s in sorted(measured)]
    costs = B.build_costs_from(units, {}, {}, run_key="m", load=25)
    assert all(costs.stage(j, s).units["only"].central_s == 10.0 for j, s in measured)


def dataclasses_replace_jobs(c, **changes):
    from dataclasses import replace

    return replace(c, jobs=tuple(replace(j, **changes) for j in c.jobs))


def test_cost_record_has_an_entry_for_each_attribution_instance():
    """Spec 8 b: the attribution run's fits are the release's xShot and xCross stages with their own instance keys;
    the record, keyed by (job, stage) as the driver reads it, gives every stage of every attribution instance an
    entry: measured, or borrowed from its job's measured stop stage."""
    from scripts.hf_jobs import costs_build as B
    from scripts.hf_jobs.measure_plan import coverage, pipeline_stages

    measured, borrow = coverage(C.load_campaign(_MEASURE))
    units = [B.MeasuredUnit(job=j, stage=s, key="k", seconds=10.0, host_ratio=1.0) for j, s in sorted(measured)]
    reference = {js: B.ReferenceStage(times={"k": 5.0}) for js in measured | set(borrow)}
    planned = {js: ["k"] for js in measured | set(borrow)}
    costs = B.build_costs_from(units, reference, planned, run_key="m", load=25, borrow=borrow)
    for inst in C.instances(C.load_campaign("scripts/hf_jobs/campaigns/tf46_attribution.toml"), SHA):
        for st in pipeline_stages(inst.job):
            assert costs.stage(inst.job, st.name).units, (inst.id, st.name)


def test_measure_file_is_the_generator_output():
    """The committed file is `measure_plan.render_campaign` over the committed 2026-11-17 times."""

    from scripts.hf_jobs import measure_plan as M

    assert M.render_campaign(_times()) == _MEASURE.read_text(encoding="utf-8")  # the committed times (ruling 119)


def test_the_generator_measures_the_last_heavy_stage_of_one_instance_per_job():
    from scripts.hf_jobs import measure_plan as M

    times = {f"m{i:03d}": float(i) for i in range(100)}
    late = {"cv": {"0000": 1.0}, "fit": {"only": 2.0}, "assemble": {"only": 3.0}}
    reference = {"ghost_outfield": {"owner": {"default": {"extract": times, **late}}}}
    (job,) = [j for j in M.measure_jobs(reference, sources=("tf46_refit",)) if j["job"] == "ghost_outfield"]
    assert job["variants"] == ["default"] and job["stop_after"] == "extract" and "detection_off" not in job
    assert job["measure"]["extract"] == list(M.chosen_units(times, M.ITEM_PACK))
    del reference["ghost_outfield"]["owner"]["default"]["fit"]  # a borrowing stage with no 2026-11-17 time
    with pytest.raises(ValueError, match="fit"):
        M.measure_jobs(reference, sources=("tf46_refit",))


# ---- (owner rulings 113, 114, 119) ---------------------------

_TIMES = pathlib.Path("tests/fixtures/ref1117_times.json.gz")


def _times() -> dict:
    import gzip
    import json

    return json.loads(gzip.decompress(_TIMES.read_bytes()))


def test_the_times_fixture_is_the_fetched_reference():
    import gzip
    import hashlib

    raw = gzip.decompress(_TIMES.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == "4789ebc93941a53b1206ec55aa079dda8bce0e195de8140be00586a8fc2eb19f"


def test_each_measurement_job_fits_its_hand_limit_and_about_an_hour():
    """Spec 8 b, 8 h (ruling 114): over the 2026-11-17 times each job of a heavy stage, chunked as the driver chunks
    it, holds about 1 h of work at the reference speed on its slots, and that work x 4.87 fits 0.6 x its hand limit
    (floor 7,200 s); the xShot public study (run in full, ruling 108) is sized this way too."""
    from scripts.hf_jobs import driver as D
    from scripts.hf_jobs import measure_plan as M
    from scripts.hf_jobs.costs import job_load

    c = load_campaign(_MEASURE)
    times = _times()
    sized = 0
    for j in c.jobs:
        slots = {s.name: M.job_slots(s) for s in M.pipeline_stages(j.job)}
        have = times.get(j.job, {}).get(j.tier, {}).get(j.variants[0], {})
        for stage, limit in j.stage_timeout_s.items():
            keys = list(j.measure_units) if stage == j.stop_after else sorted(have[stage])
            upj = len(keys) if stage == j.stop_after else j.stage_units_per_job[stage]
            chunks = D._contiguous(keys, D._nshards(len(keys), upj, c.max_shards))
            loads = [job_load([have[stage][k] for k in ch], slots[stage]) for ch in chunks]
            assert limit >= 7200 and all(x * 4.87 <= 0.6 * limit for x in loads), (j.name, stage)
            if stage != j.stop_after:
                assert max(loads) <= M.MEASURE_JOB_S or upj == 1, (j.name, stage, max(loads))
            sized += 1
    assert sized >= 10
    xshot = next(j for j in c.jobs if j.name == "measure_xshot_occurrence_public")
    assert "study" in xshot.stage_units_per_job and "study" in xshot.stage_timeout_s


def test_sizing_keys_belong_to_a_declared_campaign(tmp_path):
    text = pathlib.Path("scripts/hf_jobs/campaigns/move_b.toml").read_text(encoding="utf-8")
    text += "\n[jobs.units_per_job]\nextract = 2\n"
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="declared"):
        load_campaign(p)


def test_the_measurement_hpo_runs_one_trial_and_ends_by_itself():
    """Ruling 113: the xSuccess measurement instance runs `--hpo-trials 1` (no cancel, no relaunch); `measure_args`
    belong to a measurement campaign only."""
    from scripts.hf_jobs.campaign import instances

    c = load_campaign(_MEASURE)
    j = next(j for j in c.jobs if j.job == "xsuccess")
    assert j.measure_args == ("--hpo-trials", "1") and j.stop_after == "hpo"
    import dataclasses

    (inst,) = instances(dataclasses.replace(c, jobs=(j,)), "c" * 40)
    assert inst.args[-2:] == ("--hpo-trials", "1")
    assert "cancel" not in _MEASURE.read_text(encoding="utf-8").lower()


def test_measure_args_belong_to_a_measurement_campaign(tmp_path):
    text = pathlib.Path("scripts/hf_jobs/campaigns/tf46_refit.toml").read_text(encoding="utf-8")
    text = text.replace("[[jobs]]\n", '[[jobs]]\nmeasure_args = ["--hpo-trials", "1"]\n', 1)
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="measurement"):
        load_campaign(p)


def test_the_driver_honours_the_declared_job_sizes(tmp_path):
    """A declared campaign's per-stage units per job and hand limit reach the launches and the job spec."""
    import dataclasses

    from scripts import _stages as s
    from scripts.hf_jobs.driver import _job_spec, decide
    from tests.scripts.hf_jobs.test_hf_driver import _campaign, _ctx, _FakeStore, _inst, _realplan, _work

    plan = _realplan(_ctx(tmp_path, (s.Stage(name="extract", units=lambda c: ["a", "b", "c"], work=_work()),)))
    inst = dataclasses.replace(_inst(), stage_units_per_job={"extract": 1}, stage_timeout_s={"extract": 9000})
    d = decide(instances=[inst], plans={inst.id: plan}, live_jobs=[], attempts=3, units_per_job=20, max_shards=12)
    runs = [lx for lx in d.launches if lx.kind == "run"]
    assert sorted(len(lx.keys) for lx in runs) == [1, 1, 1]
    spec = _job_spec(_campaign(), "c" * 40, inst, runs[0], plan, store=_FakeStore())
    assert spec is not None and spec.timeout_s == 9000


def test_remeasure_runs_one_instance_in_its_attempt_store(tmp_path):
    """Ruling 115: `campaign <file> remeasure --instance ID --attempt N` runs that measured instance again in a fresh
    store, `<run key>-m<N>`, through the launch gate; only a measurement campaign takes it."""
    import dataclasses

    from scripts.hf_jobs import driver as D
    from scripts.hf_jobs import preflight as P
    from tests.scripts.hf_jobs.test_costs_build import _measure_campaign

    c = load_campaign(_measure_campaign(tmp_path))
    from scripts.hf_jobs.campaign import instances

    (inst,) = instances(c, "c" * 40)
    seen: dict = {}

    def gate(campaign, commit, *, api, max_jobs, staging, replica, instances=None):
        seen["gate"] = [i.run_key for i in instances or ()]
        return P.Check("launch_gate", True, "ok"), D.Limits(max_jobs, 25, 4.87, declared=True)

    def runner(campaign, commit, **kw):
        seen["run"] = [i.run_key for i in kw["instances"]]
        return 0

    kw = dict(load=lambda _f: c, make_api=lambda: (object(), "t"), head=lambda: "c" * 40, runner=runner,
              launch_gate_fn=gate)  # fmt: skip
    assert D.main(["m.toml", "remeasure", "--instance", inst.id, "--attempt", "1"], **kw) == 0
    assert seen["gate"] == seen["run"] == [f"{inst.run_key}-m1"]
    with pytest.raises(SystemExit, match="measurement"):
        D.main(["m.toml", "remeasure", "--instance", inst.id, "--attempt", "1"],
               **{**kw, "load": lambda _f: dataclasses.replace(c, measurement=False)})  # fmt: skip
    with pytest.raises(SystemExit, match="no instance"):
        D.main(["m.toml", "remeasure", "--instance", "nope/default", "--attempt", "1"], **kw)


# ---- the xG follow-on phases (owner ruling 121) -----------------------------------------------------------------

_C = "c" * 40


def _put(root: pathlib.Path, rel: str, data: bytes) -> str:
    import hashlib

    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _xg_staging(tmp_path) -> tuple[pathlib.Path, dict]:
    """Retrieved runs: the measured train_xg (both variants), the phase-1 reproduction fit and the two cohort runs."""
    import json

    from scripts.hf_jobs import measure_plan as M

    st = tmp_path / "staging"
    rk = M.xg_run_keys(_C)
    out = {"fit": {}, "repro": {}, "cohort": {}}
    for rel in ("fit/t1/_output/metrics.json", "fit/t1/_output/geometric/model.json",
                "fit/t1/_output/geometric/SHA256SUMS",
                "fit/t1/_output/shot_context/model.json", "fit/t1/_output/shot_context/SHA256SUMS"):  # fmt: skip
        out["fit"][rel] = _put(st, f"{rk['fit']}/{rel}", rel.encode())
    out["repro"]["fit/t2/_output/metrics.json"] = _put(st, f"{rk['repro']}/fit/t2/_output/metrics.json", b"r")
    for prov in ("gradientsports", "skillcorner"):
        for name in ("cohort.parquet", "manifest.json"):
            data = json.dumps({"provider": prov}).encode() if name == "manifest.json" else prov.encode()
            out["cohort"][f"cohort/{prov[:2]}/_output/{name}"] = _put(
                st, f"{rk['cohort']}/cohort/{prov[:2]}/_output/{name}", data
            )
    return st, out


def _phase(tmp_path, n: int, st: pathlib.Path):
    from scripts.hf_jobs import measure_plan as M

    p = tmp_path / f"xg{n}.toml"
    p.write_text(M.render_xg_phase(n, st, commit=_C), encoding="utf-8")
    return load_campaign(p)


def test_xg_phase_1_measures_the_cohorts_from_the_measured_fit(tmp_path):
    from scripts.hf_jobs import measure_plan as M

    st, files = _xg_staging(tmp_path)
    c = _phase(tmp_path, 1, st)
    assert c.measurement and c.sizing == "declared" and c.records == "candidate" and c.adopt is False
    jobs = {j.name: j for j in c.jobs}
    assert set(jobs) == {"measure_xg_research_xtgk_cohort_gradientsports",
                         "measure_xg_research_xtgk_cohort_skillcorner",
                         "measure_xg_reproduce_train_xg_reproduce"}  # fmt: skip
    assert all(j.one_shard for j in c.jobs)
    want = {k for k in files["fit"] if "shot_context" not in k}
    cohort = jobs["measure_xg_research_xtgk_cohort_gradientsports"]
    assert {(i.run_key, i.path, i.sha256) for i in cohort.campaign_inputs} == {
        (M.xg_run_keys(_C)["fit"], k, files["fit"][k]) for k in want
    }
    assert jobs["measure_xg_reproduce_train_xg_reproduce"].campaign_inputs == ()


def test_xg_phase_2_measures_each_entry_point_from_its_providers_cohort(tmp_path):
    st, files = _xg_staging(tmp_path)
    jobs = {j.name: j for j in _phase(tmp_path, 2, st).jobs}
    assert len(jobs) == 6
    gs = {i.path for i in jobs["measure_xg_research_validate_xtgk_v2_gradientsports"].campaign_inputs}
    assert gs == {"cohort/gr/_output/cohort.parquet", "cohort/gr/_output/manifest.json"}
    both = {i.path for i in jobs["measure_xg_research_validate_xtgk_possession_value"].campaign_inputs}
    assert both == set(files["cohort"])


def test_xg_phase_3_validates_the_fit_against_the_reproduction(tmp_path):
    from scripts.hf_jobs import measure_plan as M

    st, files = _xg_staging(tmp_path)
    (j,) = _phase(tmp_path, 3, st).jobs
    rk = M.xg_run_keys(_C)
    assert {(i.run_key, i.path) for i in j.campaign_inputs} == {
        *((rk["fit"], k) for k in files["fit"]),
        (rk["repro"], "fit/t2/_output/metrics.json"),
    }
    assert j.args[-4:] == ("--fit-run", rk["fit"], "--reproduction-run", rk["repro"])


def test_an_xg_phase_refuses_a_missing_upstream_file(tmp_path):
    from scripts.hf_jobs import measure_plan as M

    st, _files = _xg_staging(tmp_path)
    (st / M.xg_run_keys(_C)["fit"] / "fit/t1/_output/geometric/model.json").unlink()
    with pytest.raises(ValueError, match=r"model\.json"):
        M.render_xg_phase(1, st, commit=_C)


def test_the_measurement_hpo_keeps_its_declared_limit():
    """(ruling 113): the HPO job is created with the HPO's declared limit; a hand limit never lowers a stage's
    own `timeout_s`."""
    from scripts.hf_jobs import measure_plan as M

    c = load_campaign(_MEASURE)
    j = next(j for j in c.jobs if j.job == "xsuccess")
    hpo = next(s for s in M.pipeline_stages("xsuccess") if s.name == "hpo")
    assert hpo.timeout_s and j.stage_timeout_s["hpo"] >= hpo.timeout_s


def test_each_sized_stage_carries_its_unit_count():
    """Owner ruling 124: beside the hand sizes, `[jobs.units]` holds each stage's 2026-11-17 unit count (the gate's
    estimate before the stage's units are known)."""
    c = load_campaign(_MEASURE)
    times = _times()
    xshot = next(j for j in c.jobs if j.name == "measure_xshot_occurrence_public")
    have = times[xshot.job][xshot.tier][xshot.variants[0]]
    assert xshot.stage_units["study"] == len(have["study"])
    assert all(set(j.stage_timeout_s) <= set(j.stage_units) for j in c.jobs if j.stage_timeout_s)


def test_every_running_stage_carries_a_count_from_its_own_or_another_tier():
    """Owner ruling 125, (with_sizes_units_off): each stage the instance runs gets a 2026-11-17 count,
    from its own tier and variant or else the largest of the same job's stage on another (`units_other_tier`); the
    counts reach the instance."""
    import dataclasses

    from scripts.hf_jobs.campaign import instances

    c = load_campaign(_MEASURE)
    xshot = next(j for j in c.jobs if j.name == "measure_xshot_occurrence_public")
    assert xshot.stage_units["cv"] == 5 and "cv" in xshot.stage_units_other
    (inst,) = instances(dataclasses.replace(c, jobs=(xshot,)), "c" * 40)
    assert inst.stage_units == xshot.stage_units and set(inst.stage_units_other) == set(xshot.stage_units_other)


def test_a_hand_limit_never_lowers_a_full_stage_s_declared_limit():
    """(floor_sized_off): the floor holds for a stage run in full too."""
    from scripts.hf_jobs import measure_plan as M

    info = M.StageInfo("extract", True, False, timeout_s=99999)
    assert M.stage_sizes({"a": 10.0, "b": 10.0}, info, max_shards=12)[1] == 99999


def test_the_times_reader_takes_the_committed_gzip_and_plain_json(tmp_path):
    """`measure_plan write` and `costs_build build --reference` read the committed.json.gz as it is, and a
    plain JSON file too."""
    import gzip
    import json

    from scripts.hf_jobs import measure_plan as M

    assert M.read_times(_TIMES) == json.loads(gzip.decompress(_TIMES.read_bytes()))
    plain = tmp_path / "t.json"
    plain.write_text('{"a": 1}', encoding="utf-8")
    assert M.read_times(plain) == {"a": 1}
