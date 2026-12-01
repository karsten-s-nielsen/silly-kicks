"""The watch tool and its stop rule (refit spec 8 c).

A reading of a study or HPO unit at trial k after t seconds is t / (central cost x f(k)), where f(k) is the stage's
reference profile (the cost record's ``profile``; its element ``k - 1`` is the share used by trial k). An extract unit
is read at its end. The platform rule reads the median of the running units' latest readings; the critical-path rule
reads the HPO; the slow-job rule reads a job's own median; the fail-safe reads the ``[alive]`` lines.
"""

from __future__ import annotations

import json
import statistics
import types

import pytest

from scripts.hf_jobs import watch as W
from scripts.hf_jobs.costs import Costs, StageCost, UnitCost

PROFILE = tuple(round(0.02 * k, 4) for k in range(1, 51))  # trial k of 50 uses k/50 of the unit's time


def _costs(*, chains=None, hpo=True) -> Costs:
    study = StageCost((1.0, 1.0, 1.0), {f"u{i}": UnitCost(2000.0, 1000.0) for i in range(12)}, profile=PROFILE)
    stages = {("xshot", "study"): study, ("xshot", "extract"): StageCost((1.0,) * 3, {"e0": UnitCost(200.0, 100.0)})}
    if hpo:
        stages[("xsuccess", "hpo")] = StageCost((1.0,) * 3, {"only": UnitCost(9000.0, 7000.0)}, profile=PROFILE[:30])
    return Costs("measured", 300, stages, chains or {"xsuccess": 8534.0})


class _Rec:
    def __init__(self):
        self.got: list[W.Decision] = []

    def __call__(self, d: W.Decision) -> None:
        self.got.append(d)

    def kinds(self) -> list[tuple[str, str | None]]:
        return [(d.kind, d.job_id) for d in self.got]


def _watch(*, advance_go=False, costs=None, log=None, **kw):
    rec = _Rec()
    w = W.Watch(costs or _costs(), read_job_logs=lambda _j: [], act=rec, advance_go=advance_go, log_path=log, **kw)
    return w, rec


def _trial(unit: str, k: int, n: int, t: float) -> str:
    return f"[progress] study {unit} trial {k}/{n} best=0.5 in {t:.1f} s"


def _alive(w, now):  # every registered job prints an alive line (keeps the fail-safe quiet)
    for job_id in list(w.jobs):
        w.on_line(job_id, "[alive] x worker pid=1 up=1s unit=- age=- at=- children=", now)


def _platform(w, ratio: float, now: float, *, jobs=3, per_job=2, k=10):
    """``jobs`` study jobs with ``per_job`` running units each, all reading ``ratio`` at trial ``k`` of 50."""
    t = ratio * 1000.0 * PROFILE[k - 1]
    out = []
    for j in range(jobs):
        jid = f"s{j}"
        if jid not in w.jobs:
            w.add_job(jid, job="xshot", stage="study", keys=[f"u{2 * j + i}" for i in range(per_job)], created_s=0.0)
        for i in range(per_job):
            u = f"u{2 * j + i}"
            if (jid, u) not in w.units:
                w.on_line(jid, f"[unit] study/{u} start", now)
            out += w.on_line(jid, _trial(u, k, 50, t), now)
    return out


# ---- the reading ------------------------------------------------------------------------------------------------


def test_r_break_is_the_fixed_slowdown_threshold():
    """1.69 whatever the chain of the cost record (it is no wall-time bar)."""
    assert W.R_BREAK == 1.69
    for chain in (8534.0, 4000.0, 20000.0):
        w, _ = _watch(costs=_costs(chains={"xsuccess": chain}))
        assert w.r_break == 1.69


def test_reading_ratio_uses_the_stage_profile():
    profile = [0.0] * 50
    profile[10 - 1] = 0.25  # trial 10 uses 0.25 of the unit's time
    assert W.reading_ratio(300.0, 10, 50, 1000.0, profile) == pytest.approx(1.2)


def test_reading_ratio_on_the_reference_day_is_1():
    """The record's own reference units (their profile is the median of their shares) read 1.00 at the median."""
    shares = [(0.08, 0.30, 1.0), (0.10, 0.35, 1.0), (0.12, 0.40, 1.0), (0.11, 0.36, 1.0), (0.09, 0.31, 1.0)]
    unit_s = [900.0, 1000.0, 1100.0, 1200.0, 1300.0]
    profile = [statistics.median(s[k] for s in shares) for k in range(3)]
    for k in (1, 2, 3):
        got = [W.reading_ratio(s[k - 1] * u, k, 3, u, profile) for s, u in zip(shares, unit_s, strict=True)]
        assert statistics.median(got) == pytest.approx(1.0)


def test_an_extract_unit_is_read_at_its_end():
    w, _ = _watch()
    w.add_job("e", job="xshot", stage="extract", keys=["e0"], created_s=0.0)
    w.on_line("e", "[unit] extract/e0 start", 10.0)
    w.on_line("e", "[unit] extract/e0 done in 250.0 s", 260.0)
    assert w.units[("e", "e0")].ratio == pytest.approx(2.5)


# ---- the platform rule ------------------------------------------------------------------------------------------


def test_platform_needs_least_evidence():
    """At least 5 running units from at least 3 jobs: 6 units of 2 jobs, or 4 units of 4 jobs, never act."""
    for jobs, per_job in ((2, 3), (4, 1)):
        w, rec = _watch()
        for step in range(6):
            _platform(w, 2.5, 100.0 + 400.0 * step, jobs=jobs, per_job=per_job)
        assert rec.got == [], (jobs, per_job)
    w, rec = _watch()
    _platform(w, 2.5, 100.0, jobs=3, per_job=2)
    assert w.platform_median() == pytest.approx(2.5)


def test_platform_acts_at_second_reading_300s_later():
    w, rec = _watch()
    _platform(w, 2.0, 100.0)
    _alive(w, 350.0)
    _platform(w, 2.0, 350.0)  # 250 s after the first reading above: not yet
    assert rec.got == []
    _alive(w, 400.0)
    _platform(w, 2.0, 400.0)  # 300 s after
    assert sorted(k for k, _j in rec.kinds()) == ["report", "stop_launching"]
    _alive(w, 800.0)
    _platform(w, 2.0, 800.0)
    assert len(rec.got) == 2  # it acts once


def test_platform_resets_on_a_reading_at_or_below():
    w, rec = _watch()
    _platform(w, 2.0, 100.0)
    _alive(w, 300.0)
    _platform(w, 1.69, 300.0)  # at r_break: the run of readings above restarts
    _alive(w, 400.0)
    _platform(w, 2.0, 400.0)
    _alive(w, 650.0)
    _platform(w, 2.0, 650.0)  # 250 s after the new first reading above
    assert rec.got == []
    _alive(w, 700.0)
    _platform(w, 2.0, 700.0)
    assert "stop_launching" in [k for k, _j in rec.kinds()]


# ---- the critical path ------------------------------------------------------------------------------------------


def _hpo(w, t: float, k: int, now: float):
    if "h" not in w.jobs:
        w.add_job("h", job="xsuccess", stage="hpo", keys=["only"], created_s=0.0)
        w.on_line("h", "[unit] hpo/only start", 0.0)
    return w.on_line("h", f"[progress] study xsuccess trial {k}/30 best=0.4 in {t:.1f} s", now)


def test_critical_path_acts_only_above_r_break():
    w, rec = _watch(advance_go=True)
    _platform(w, 1.0, 900.0)
    _hpo(w, 1.69 * 7000.0 * PROFILE[4], 5, 900.0)  # at r_break exactly
    assert rec.got == []


def test_critical_path_relaunch_only_when_earlier():
    """HPO at trial 3 of 30 reading 3.0 (1,260 s in; at 3.0 it ends 19,740 s from now), a platform median of 1.0: a
    fresh HPO takes 7,000 s from now, so it finishes earlier: cancel and relaunch, once."""
    w, rec = _watch(advance_go=True)
    _platform(w, 1.0, 1000.0)
    _hpo(w, 3.0 * 7000.0 * PROFILE[2], 3, 1000.0)
    assert rec.kinds() == [("cancel_relaunch", "h")]
    d = rec.got[0]
    assert d.readings["hpo_ratio"] == pytest.approx(3.0) and d.readings["platform_median"] == pytest.approx(1.0)
    _hpo(w, 3.2 * 7000.0 * PROFILE[3], 4, 1100.0)
    assert len(rec.got) == 1  # once


def test_critical_path_reports_when_relaunch_is_not_earlier():
    """HPO at trial 27 of 30 reading 1.8: at 1.8 it ends 5,796 s from now; a fresh HPO at the platform median 1.7
    takes 11,900 s: no relaunch, a report at once."""
    w, rec = _watch(advance_go=True)
    _platform(w, 1.7, 1000.0)
    _hpo(w, 1.8 * 7000.0 * PROFILE[26], 27, 1000.0)
    assert rec.kinds() == [("report", "h")]
    assert rec.got[0].rule == "critical_path"


def test_no_critical_path_rule_without_hpo():
    """A campaign with no HPO (the attribution run) has no critical-path rule; nothing reads as the HPO."""
    w, rec = _watch(costs=_costs(hpo=False))
    _platform(w, 1.0, 1000.0)
    w.add_job("x", job="xshot", stage="study", keys=["u11"], created_s=0.0)
    w.on_line("x", "[unit] study/u11 start", 1000.0)
    w.on_line("x", _trial("u11", 3, 50, 10.0 * 1000.0 * PROFILE[2]), 1000.0)  # one unit at 10x: not the HPO
    assert all(d.rule != "critical_path" for d in rec.got)


# ---- the slow job -----------------------------------------------------------------------------------------------


def _slow(w, jid: str, ratio: float, k: int, now: float, unit: str = "u11"):
    if jid not in w.jobs:
        w.add_job(jid, job="xshot", stage="study", keys=[unit], created_s=0.0)
        w.on_line(jid, f"[unit] study/{unit} start", 0.0)
    return w.on_line(jid, _trial(unit, k, 50, ratio * 1000.0 * PROFILE[k - 1]), now)


def test_slow_job_relaunch_once_then_report():
    """Own median above 1.5 x the platform median after its first unit has 20 % progress, and a relaunch at the
    platform median finishes earlier: cancel and relaunch once; the relaunched job's slow reading is a report."""
    w, rec = _watch(advance_go=True)
    _platform(w, 1.0, 500.0)
    _slow(w, "x", 4.0, 9, 500.0)  # 9/50 = 18 %: too early
    assert rec.got == []
    _slow(w, "x", 4.0, 10, 520.0)  # 20 %: own 4.0 > 1.5; a fresh unit at 1.0 takes 1,000 s, the job 3,480 s more
    assert rec.kinds() == [("cancel_relaunch", "x")]
    w.add_job("x2", job="xshot", stage="study", keys=["u11"], created_s=600.0, relaunch_of="x")
    w.on_line("x2", "[unit] study/u11 start", 600.0)
    _alive(w, 900.0)
    _slow(w, "x2", 4.0, 10, 900.0)
    assert rec.kinds()[-1] == ("report", "x2") and rec.got[-1].rule == "slow_job"


def test_no_cancel_without_advance_go():
    """A cancel needs the owner's advance go, given in the launch gate text: without it every cancel is a report."""
    w, rec = _watch(advance_go=False)
    _platform(w, 1.0, 1000.0)
    _hpo(w, 3.0 * 7000.0 * PROFILE[2], 3, 1000.0)
    _slow(w, "x", 4.0, 10, 1000.0)
    assert [k for k, _j in rec.kinds()] == ["report", "report"]
    assert all("advance go" in d.reason for d in rec.got)


# ---- the fail-safe ----------------------------------------------------------------------------------------------


def test_failsafe_alive_lines_not_progress_lines():
    """A running job with no `[alive]` line for 900 s is a stop, whatever its progress lines say."""
    w, rec = _watch()
    w.add_job("s", job="xshot", stage="study", keys=["u0"], created_s=0.0)
    w.on_line("s", "[alive] s worker pid=1 up=0s unit=- age=- at=- children=", 10.0)
    w.on_line("s", "[unit] study/u0 start", 20.0)
    for now in (300.0, 600.0, 900.0):
        w.on_line("s", _trial("u0", int(now // 100), 50, now), now)  # progress lines do not count
    assert rec.got == []
    w.tick(910.0)
    assert sorted(k for k, _j in rec.kinds()) == ["report", "stop_launching"]
    assert rec.got[0].rule == "failsafe"
    w2, rec2 = _watch()
    w2.add_job("s", job="xshot", stage="study", keys=["u0"], created_s=0.0)
    for now in (10.0, 300.0, 600.0, 900.0):
        w2.on_line("s", "[alive] s worker pid=1 up=0s unit=- age=- at=- children=", now)
    w2.tick(1700.0)
    assert rec2.got == []  # its last alive line was 800 s ago
    w2.end_job("s", 1750.0)
    w2.tick(5000.0)
    assert rec2.got == []  # an ended job is not running


def test_failsafe_job_without_first_alive_line():
    w, rec = _watch()
    w.add_job("s", job="xshot", stage="study", keys=["u0"], created_s=100.0)
    w.tick(999.0)
    assert rec.got == []
    w.tick(1000.0)
    assert [d.rule for d in rec.got] == ["failsafe", "failsafe"]


# ---- the decision log -------------------------------------------------------------------------------------------


def test_decision_log_holds_the_readings(tmp_path):
    log = tmp_path / "watch.jsonl"
    w, rec = _watch(advance_go=True, log=log)
    _platform(w, 1.0, 1000.0)
    _hpo(w, 3.0 * 7000.0 * PROFILE[2], 3, 1000.0)
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert [(r["kind"], r["job_id"], r["rule"]) for r in rows] == [("cancel_relaunch", "h", "critical_path")]
    assert rows[0]["at"] == 1000.0 and rows[0]["readings"]["hpo_ratio"] == pytest.approx(3.0)
    assert rows[0]["readings"]["platform_median"] == pytest.approx(1.0) and rows[0]["reason"]
    assert [d.reason for d in rec.got] == [rows[0]["reason"]]  # `act` got the decision that the log holds


def test_poll_reads_new_log_lines_of_each_job():
    """`poll` reads each running job's log through ``read_job_logs`` and feeds only the lines it has not seen."""
    logs = {"e": ["[alive] e worker", "[unit] extract/e0 start"]}
    rec = _Rec()
    w = W.Watch(_costs(), read_job_logs=lambda j: list(logs[j]), act=rec, advance_go=False)
    w.add_job("e", job="xshot", stage="extract", keys=["e0"], created_s=0.0)
    w.poll(10.0)
    logs["e"].append("[unit] extract/e0 done in 150.0 s")
    w.poll(200.0)
    w.poll(300.0)
    assert w.units[("e", "e0")].ratio == pytest.approx(1.5) and w.jobs["e"].seen == 3


# ---- the live runner (owner ruling 111) -------------------------------------------------------------------------


class _Info:
    def __init__(self, job_id, *, stage, status="RUNNING", job="xshot", run_key="rk", created="2026-11-29T10:00:00"):
        import datetime as dt

        self.id = job_id
        self.labels = {"campaign": "c", "commit": "c" * 40, "run_key": run_key, "job": job, "variant": "default",
                       "stage": stage, "shard": "0of1"}  # fmt: skip
        self.status = types.SimpleNamespace(stage=status, message=None)
        self.created_at = dt.datetime.fromisoformat(created).replace(tzinfo=dt.timezone.utc)
        self.started_at = self.finished_at = None


class _Api:
    def __init__(self, infos, logs):
        self.infos, self.logs, self.cancelled, self.listed = infos, logs, [], 0

    def list_jobs(self, *, labels):
        self.listed += 1
        return [i for i in self.infos if all(i.labels.get(k) == v for k, v in labels.items())]

    def fetch_job_logs(self, *, job_id):
        return list(self.logs.get(job_id, []))

    def cancel_job(self, *, job_id):
        self.cancelled.append(job_id)


class _Store:
    def __init__(self):
        self.files: dict[str, bytes] = {}

    def read_bytes(self, rel):
        return self.files.get(rel)

    def upload_bytes(self, rel, data):
        self.files[rel] = data

    def delete(self, rel):
        self.files.pop(rel, None)


def test_live_jobs_reads_the_campaign_jobs():
    api = _Api([_Info("a", stage="prep-study"), _Info("b", stage="extract", status="COMPLETED")], {})
    got = W.live_jobs(api, campaign="c", commit="c" * 40)
    assert [(j.job_id, j.job, j.stage, j.ended) for j in got] == [
        ("a", "xshot", "prep", False),
        ("b", "xshot", "extract", True),
    ]
    assert got[0].created_s == pytest.approx(1795946400.0)  # 2026-11-29T10:00:00Z


def test_watch_once_registers_new_jobs_reads_their_logs_and_ends_finished_ones():
    api = _Api([_Info("e", stage="extract")], {"e": ["[alive] e", "[unit] extract/e0 start"]})
    w, _rec = _watch()
    w.read_job_logs = lambda j: api.fetch_job_logs(job_id=j)
    W.watch_once(w, api, campaign="c", commit="c" * 40, now=10.0)
    assert "e" in w.jobs and w.jobs["e"].keys == () and w.jobs["e"].ended is None
    api.logs["e"].append("[unit] extract/e0 done in 150.0 s")
    api.infos[0].status.stage = "COMPLETED"
    W.watch_once(w, api, campaign="c", commit="c" * 40, now=200.0)
    assert w.units[("e", "e0")].ratio == pytest.approx(1.5)  # the last lines are read before the job ends
    assert w.jobs["e"].ended == 200.0


def test_a_relaunch_is_linked_to_the_cancelled_job():
    """After a `cancel_relaunch`, the next job of the same instance and stage is its relaunch: its slow reading is a
    report."""
    api = _Api([_Info("x", stage="study")], {})
    w, _rec = _watch(advance_go=True)
    W.watch_once(w, api, campaign="c", commit="c" * 40, now=0.0)
    w._relaunched.add("x")
    w.end_job("x", 50.0)
    api.infos.append(_Info("x2", stage="study", created="2026-11-29T10:05:00"))
    api.infos.append(_Info("y", stage="study", run_key="other", created="2026-11-29T10:04:00"))  # older, other group
    W.watch_once(w, api, campaign="c", commit="c" * 40, now=60.0)
    assert w.jobs["x2"].relaunch_of == "x" and w.jobs["y"].relaunch_of is None


def test_slow_job_uses_the_units_seen_when_its_keys_are_not_known():
    w, rec = _watch(advance_go=True)
    _platform(w, 1.0, 500.0)
    w.add_job("x", job="xshot", stage="study", keys=(), created_s=0.0)
    w.on_line("x", "[unit] study/u11 start", 0.0)
    w.on_line("x", _trial("u11", 10, 50, 4.0 * 1000.0 * PROFILE[9]), 520.0)
    assert rec.kinds() == [("cancel_relaunch", "x")]


def test_live_actions_print_mark_the_stop_and_cancel():
    api, store, said = _Api([], {}), _Store(), []
    act = W.LiveActions(api, store=store, campaign="c", commit="c" * 40, say=said.append)
    act(W.Decision("report", "h", "critical_path", "slow", {}, 1.0))
    assert api.cancelled == [] and store.files == {} and "REPORT critical_path h: slow" in said[0]
    act(W.Decision("stop_launching", None, "platform", "slow platform", {"platform_median": 2.0}, 2.0))
    marker = json.loads(store.files[W.STOP_REL.format(campaign="c", commit7="ccccccc")])
    assert marker["rule"] == "platform" and marker["readings"]["platform_median"] == 2.0
    act(W.Decision("cancel_relaunch", "x", "slow_job", "slow", {}, 3.0))
    assert api.cancelled == ["x"]


def test_step_launches_nothing_while_the_stop_marker_is_set(tmp_path):
    """The driver obeys the watch's stop: no new launch while the marker is in the bucket; jobs in flight run on."""
    from scripts import _stages as s
    from tests.scripts.hf_jobs.test_hf_driver import _campaign, _ctx, _inst, _LaunchRecorder, _realplan, _step, _work

    plan = _realplan(_ctx(tmp_path, (s.Stage(name="extract", units=lambda c: ["a", "b"], work=_work()),)))
    rec = _LaunchRecorder()
    kw = dict(instances=[_inst()], read_plan=lambda _i: plan, live_records=lambda: [], launch_fn=rec)
    assert _step(_campaign(), stop=lambda: "slow platform", **kw).launched == 0 and rec.specs == []
    assert _step(_campaign(), stop=lambda: None, **kw).launched >= 1
    store = _Store()
    assert W.read_stop(store, campaign="c", commit="c" * 40) is None
    store.files[W.STOP_REL.format(campaign="c", commit7="ccccccc")] = json.dumps({"reason": "slow"}).encode()
    assert W.read_stop(store, campaign="c", commit="c" * 40) == "slow"


def test_main_polls_and_clears_the_stop(tmp_path):
    from tests.scripts.hf_jobs.test_hf_driver import _campaign

    api, store, slept = _Api([_Info("e", stage="extract", job="xshot")], {"e": ["[alive] e"]}), _Store(), []
    camp = _campaign()

    def run(*argv: str) -> int:
        return W.main(
            ["camp.toml", *argv], load=lambda _f: camp, make_api=lambda: (api, "t"), head=lambda: "c" * 40,
            make_store=lambda _c, _a: store, costs=_costs(), clock=lambda: 100.0, sleep=slept.append,
        )  # fmt: skip

    assert run("--log", str(tmp_path / "w.jsonl"), "--max-polls", "2", "--poll-s", "30") == 0
    assert api.listed == 2 and slept == [30.0]
    rel = W.STOP_REL.format(campaign=camp.name, commit7="ccccccc")
    store.files[rel] = b"{}"
    assert run("--clear-stop") == 0 and rel not in store.files


# ---- review fixes -------------------------------------------------


def test_critical_path_reads_every_hpo_line_after_a_report_before_evidence():
    """A first reading above r_break before least evidence is a report; the rule keeps reading, and relaunches
    once a relaunch becomes earlier (spec 8 c: it reads every HPO line)."""
    w, rec = _watch(advance_go=True)
    _hpo(w, 3.0 * 7000.0 * PROFILE[2], 3, 100.0)  # no platform evidence yet
    assert rec.kinds() == [("report", "h")]
    _hpo(w, 3.0 * 7000.0 * PROFILE[3], 4, 150.0)  # still none: the same report is not repeated
    assert len(rec.got) == 1
    _platform(w, 1.0, 900.0)
    _hpo(w, 3.0 * 7000.0 * PROFILE[4], 5, 900.0)
    assert rec.kinds() == [("report", "h"), ("cancel_relaunch", "h")]


def test_critical_path_relaunches_the_hpo_once_only():
    """The relaunched HPO's slow reading is a report, never a second cancel."""
    w, rec = _watch(advance_go=True)
    _platform(w, 1.0, 1000.0)
    _hpo(w, 3.0 * 7000.0 * PROFILE[2], 3, 1000.0)
    assert rec.kinds() == [("cancel_relaunch", "h")]
    w.add_job("h2", job="xsuccess", stage="hpo", keys=["only"], created_s=1100.0, relaunch_of="h")
    w.on_line("h2", "[unit] hpo/only start", 1100.0)
    _alive(w, 1200.0)
    w.on_line("h2", f"[progress] study xsuccess trial 3/30 best=0.4 in {3.0 * 7000.0 * PROFILE[2]:.1f} s", 1200.0)
    assert rec.kinds()[-1] == ("report", "h2") and "once" in rec.got[-1].reason
    assert [k for k, _j in rec.kinds()].count("cancel_relaunch") == 1


def test_watch_ends_jobs_found_ended_before_the_failsafe():
    """A job that died before its first [alive] line and is first seen long after its creation is ended before
    the fail-safe runs: no stop."""
    api = _Api(
        [_Info("dead", stage="extract", status="ERROR", created="2026-11-29T09:00:00")], {"dead": ["mount failed"]}
    )
    w, rec = _watch()
    w.read_job_logs = lambda j: api.fetch_job_logs(job_id=j)
    W.watch_once(w, api, campaign="c", commit="c" * 40, now=1795946400.0)  # an hour after its creation
    assert rec.got == [] and w.jobs["dead"].ended is not None


def test_watch_reads_the_candidate_record_and_warns_on_an_empty_one(tmp_path):
    """The live watch of a candidate launch reads the cost record of the launch's manifest; a record with no
    entries is announced (the ratio rules are off)."""
    from scripts.hf_jobs import candidates as K
    from scripts.hf_jobs import costs_build as B
    from tests.scripts.hf_jobs.test_hf_driver import _campaign

    store = K.LocalStore(tmp_path / "bucket")
    sha = K.put(store, "c" * 40, "costs.toml", B.dump_costs(_costs()).encode("utf-8"))
    api, said = _Api([], {}), []
    camp = _campaign()
    seen = {}

    def run(*argv: str) -> int:
        return W.main(
            ["camp.toml", "--log", str(tmp_path / "w.jsonl"), "--max-polls", "1", *argv], load=lambda _f: camp,
            make_api=lambda: (api, "t"), head=lambda: "c" * 40, make_store=lambda _c, _a: store, clock=lambda: 1.0,
            sleep=lambda _s: None, say=said.append, on_watch=lambda w: seen.update(costs=w.costs),
        )  # fmt: skip

    try:
        assert run("--candidate-manifest", sha) == 0
        assert seen["costs"].state == "measured" and ("xshot", "study") in seen["costs"].stages
        K.activate(None)
        said.clear()
        assert run() == 0  # the tree's record: format-only
        assert any("WARNING" in s and "ratio rules are off" in s for s in said)
    finally:
        K.activate(None)
