"""The watch tool and its stop rule (refit spec 8 c): it reads the job logs of a running campaign and
decides, on each line, whether to report, to stop launching, or to cancel and relaunch one job.

A reading of a study or HPO unit at trial k of n after t seconds is ``t / (central cost x f(k))``
(`reading_ratio`), where f(k) is the stage's reference profile from the cost record (``StageCost.profile``; its
element ``k - 1`` is the median share of a unit's time used by trial k on the reference day). A unit with no trial
lines (an extract unit) is read at its end: its time over its central cost. The rules:

- least evidence: at least 5 running units from at least 3 jobs, each with at least one progress line;
- slow platform: the median of the running units' latest readings, taken at each progress line, is above
  ``r_break`` (1.69, a fixed threshold) at a reading at least 300 s after the first reading above it, with no
  reading at or below ``r_break`` between them: ``stop_launching`` and ``report``, once;
- critical path (the HPO, stage ``hpo``; a campaign with none has no such rule): on each HPO reading above
  ``r_break``, a fresh HPO at the platform median from now is compared with the HPO's own finish; earlier:
  ``cancel_relaunch`` once, else ``report`` at once;
- slow job (not the HPO): its own median above 1.5 x the platform median after its first unit has 20 % progress,
  and a relaunch at the platform median finishes earlier: ``cancel_relaunch`` once; the relaunched job's slow
  reading is a ``report``;
- fail-safe: a running job with no ``[alive]`` line for 900 s, or none 900 s after its creation (progress lines do
  not count): ``stop_launching`` and ``report``.

A cancel needs the owner's advance go, given in the launch gate text (``advance_go``): without it each cancel is a
report. Every decision goes to ``act`` and, with its readings, to the decision log (JSON lines).

The live runner (owner ruling 111): ``python -m scripts.hf_jobs.watch <campaign file> [--advance-go] --log <path>``
polls the campaign's jobs (`live_jobs`) and their logs, and acts through `LiveActions`: a report is printed; a stop
writes the marker `STOP_REL` in the bucket, which the driver's step obeys (no new launch, `read_stop`); a cancel is
``cancel_job``, and the driver relaunches the units as after any ended job. ``--clear-stop`` removes the marker (the
owner's go to launch again).
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from scripts.hf_jobs.costs import Costs, MissingCostError, job_load

#: The slowdown against the reference day above which the platform is called slow (spec 8; 14,400 / 8,534 kept as a
#: fixed threshold, so the back-tests of 8 d hold).
R_BREAK = 1.69
#: The platform rule acts at a reading this long after the first reading above ``r_break``.
PLATFORM_HOLD_S = 300.0
#: Least evidence: running units and the jobs they come from.
MIN_UNITS, MIN_JOBS = 5, 3
#: The slow-job rule: own median over the platform median, and the first unit's progress before it reads.
SLOW_JOB_FACTOR, SLOW_JOB_PROGRESS = 1.5, 0.2
#: The fail-safe: seconds with no ``[alive]`` line (`liveness.ALIVE_INTERVAL_S` is 300).
FAILSAFE_S = 900.0
#: The HPO stage: the chain of the critical path (spec 8).
HPO_STAGE = "hpo"
KINDS = ("report", "stop_launching", "cancel_relaunch")
#: The stop marker in the campaign root of the bucket: while it is there, the driver launches nothing.
STOP_REL = "_campaign/{campaign}/{commit7}/watch_stop.json"

_TRIAL = re.compile(r"^\[progress\] study (\S+) trial (\d+)/(\d+) best=\S+ in ([0-9.]+) s$")
_START = re.compile(r"^\[unit\] ([^/\s]+)/(\S+) start$")
_END = re.compile(r"^\[unit\] ([^/\s]+)/(\S+) (\w+) in ([0-9.]+) s$")


@dataclasses.dataclass(frozen=True)
class Decision:
    """One decision of the watch: ``kind`` is one of `KINDS`; ``readings`` are the values that made it."""

    kind: str
    job_id: str | None
    rule: str
    reason: str
    readings: Mapping[str, Any]
    at: float


@dataclasses.dataclass
class WatchedJob:
    job_id: str
    job: str
    stage: str
    keys: tuple[str, ...]
    created_s: float
    relaunch_of: str | None = None
    #: (run key, variant, stage): a job of the same group created after a cancel is its relaunch.
    group: tuple[str, ...] = ()
    start_s: float | None = None
    last_alive: float | None = None
    ended: float | None = None
    seen: int = 0
    acted: bool = False  # the critical-path or slow-job rule acted on it (a cancel, or a slow job's report)
    #: The critical-path reports already sent, by reason: each is sent once; a report never stops the rule (spec 8 c).
    reported: set[str] = dataclasses.field(default_factory=set)
    failsafe: bool = False


@dataclasses.dataclass
class WatchedUnit:
    job_id: str
    key: str
    start_s: float
    done_s: float | None = None
    ratio: float | None = None
    k: int = 0
    n: int = 0
    trials: bool = False  # it printed trial lines


def reading_ratio(t: float, k: int, n: int, unit_cost: float, profile: Sequence[float]) -> float:
    """``t / (unit_cost x f(k))`` (spec 8 c): ``f(k)`` is ``profile[k - 1]``, the share of a unit's time used by trial
    k. A profile of another length than ``n`` is read at the same fraction of the trials."""
    if not profile:
        raise ValueError("an empty profile reads nothing")
    idx = k - 1 if len(profile) == n else min(len(profile) - 1, max(0, round(k * len(profile) / n) - 1))
    return float(t) / (float(unit_cost) * float(profile[idx]))


class Watch:
    """The stop rule over the job logs. Register each job with `add_job`, feed its lines with `on_line` (or `poll`,
    which reads them through ``read_job_logs``), and call `tick` for the fail-safe."""

    def __init__(
        self,
        costs: Costs,
        *,
        r_break: float = R_BREAK,
        read_job_logs: Callable[[str], Iterable[str]],
        act: Callable[[Decision], None],
        advance_go: bool,
        log_path: pathlib.Path | None = None,
    ) -> None:
        self.costs, self.r_break, self.read_job_logs, self.act = costs, float(r_break), read_job_logs, act
        self.advance_go, self.log_path = bool(advance_go), log_path
        self.jobs: dict[str, WatchedJob] = {}
        self.units: dict[tuple[str, str], WatchedUnit] = {}
        self._above_since: float | None = None
        self._platform_acted = False
        self._relaunched: set[str] = set()

    # ---- the jobs ---------------------------------------------------------------------------------------------
    def add_job(
        self,
        job_id: str,
        *,
        job: str,
        stage: str,
        keys: Sequence[str],
        created_s: float,
        relaunch_of: str | None = None,
        group: Sequence[str] = (),
    ) -> None:
        """A job to watch: its cost-record job and stage, its units (empty: the units its log starts) and its creation
        time; ``relaunch_of`` names the job it replaces after a ``cancel_relaunch``."""
        self.jobs[job_id] = WatchedJob(job_id, job, stage, tuple(keys), float(created_s), relaunch_of, tuple(group))

    def end_job(self, job_id: str, now: float) -> None:
        self.jobs[job_id].ended = float(now)

    def poll(self, now: float, *, failsafe: bool = True) -> list[Decision]:
        """Each running job's new log lines (``read_job_logs`` returns the whole log), then the fail-safe (unless
        ``failsafe`` is False: the caller ends the jobs that ended first, then calls `tick`)."""
        out: list[Decision] = []
        for job in list(self.jobs.values()):
            if job.ended is not None:
                continue
            lines = list(self.read_job_logs(job.job_id))
            new, job.seen = lines[job.seen :], len(lines)
            for line in new:
                out += self.on_line(job.job_id, line, now)
        return out + (self.tick(now) if failsafe else [])

    # ---- the lines --------------------------------------------------------------------------------------------
    def on_line(self, job_id: str, line: str, now: float) -> list[Decision]:
        job = self.jobs.get(job_id)
        if job is None:
            return []
        text = str(line).strip()
        if text.startswith("[alive]"):
            job.last_alive = float(now)
            return []
        m = _START.match(text)
        if m:
            self.units[(job_id, m.group(2))] = WatchedUnit(job_id, m.group(2), float(now))
            job.start_s = job.start_s if job.start_s is not None else float(now)
            return []
        m = _END.match(text)
        if m:
            return self._unit_end(job, m.group(2), m.group(3), float(m.group(4)), float(now))
        m = _TRIAL.match(text)
        if m:
            return self._trial(job, m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4)), float(now))
        return []

    def _central(self, job: WatchedJob, key: str) -> float | None:
        try:
            return self.costs.unit(job.job, job.stage, key).central_s
        except MissingCostError:
            return None

    def _unit_end(self, job: WatchedJob, key: str, outcome: str, seconds: float, now: float) -> list[Decision]:
        unit = self.units.setdefault((job.job_id, key), WatchedUnit(job.job_id, key, now - seconds))
        unit.done_s = now
        central = self._central(job, key)
        if outcome != "done" or unit.trials or central is None:
            return []
        unit.ratio = round(seconds / central, 9)  # an extract unit is read at its end only
        return self._slow_job(job, now)

    def _trial(self, job: WatchedJob, tag: str, k: int, n: int, t: float, now: float) -> list[Decision]:
        try:
            st = self.costs.stage(job.job, job.stage)
        except MissingCostError:
            return []
        key = tag if tag in st.units else (next(iter(st.units)) if len(st.units) == 1 else None)
        central = None if key is None else self._central(job, key)
        if key is None or central is None or not st.profile:
            return []
        try:
            ratio = round(reading_ratio(t, k, n, central, st.profile), 9)
        except ZeroDivisionError:
            return []
        unit = self.units.setdefault((job.job_id, key), WatchedUnit(job.job_id, key, now - t))
        unit.ratio, unit.k, unit.n, unit.trials = ratio, k, n, True
        out = self._platform(now)
        if job.stage == HPO_STAGE:
            return out + self._critical_path(job, unit, central, t, now)
        return out + self._slow_job(job, now)

    # ---- the rules --------------------------------------------------------------------------------------------
    def _running(self) -> list[WatchedUnit]:
        return [
            u
            for u in self.units.values()
            if u.trials and u.ratio is not None and u.done_s is None and self.jobs[u.job_id].ended is None
        ]

    def platform_median(self) -> float | None:
        """The median of the running units' latest readings, with the least evidence; else None."""
        run = self._running()
        if len(run) < MIN_UNITS or len({u.job_id for u in run}) < MIN_JOBS:
            return None
        return float(statistics.median(u.ratio for u in run if u.ratio is not None))

    def _platform(self, now: float) -> list[Decision]:
        med = self.platform_median()
        if med is None or self._platform_acted:
            return []
        if med <= self.r_break:
            self._above_since = None
            return []
        if self._above_since is None:
            self._above_since = now
            return []
        if now - self._above_since < PLATFORM_HOLD_S:
            return []
        self._platform_acted = True
        run = self._running()
        readings = {
            "platform_median": med,
            "r_break": self.r_break,
            "first_above_s": self._above_since,
            "n_units": len(run),
            "n_jobs": len({u.job_id for u in run}),
        }
        reason = f"the platform median {med:.2f} stayed above {self.r_break} for {now - self._above_since:.0f} s"
        return [
            self._emit("stop_launching", None, "platform", reason, readings, now),
            self._emit("report", None, "platform", reason, readings, now),
        ]

    def _critical_path(
        self, job: WatchedJob, unit: WatchedUnit, central: float, t: float, now: float
    ) -> list[Decision]:
        ratio = unit.ratio
        if job.acted or ratio is None or ratio <= self.r_break:
            return []
        med = self.platform_median()
        readings: dict[str, Any] = {"hpo_ratio": ratio, "platform_median": med, "trial": unit.k, "n": unit.n}
        if med is None:
            reason = f"the HPO reads {ratio:.2f} > {self.r_break}; no platform median yet to compare a relaunch with"
            return self._report_once(job, "no_median", reason, readings, now)
        remaining, fresh = ratio * central - t, med * central
        readings.update(remaining_s=remaining, relaunch_s=fresh)
        if fresh < remaining and job.relaunch_of is not None and job.relaunch_of in self._relaunched:
            reason = (
                f"the relaunched HPO reads {ratio:.2f} > {self.r_break}; a fresh one at {med:.2f} would end earlier, "
                "but the HPO is relaunched once only"
            )
            return self._report_once(job, "relaunched", reason, readings, now)
        if fresh < remaining:
            if not self.advance_go:
                reason = (
                    f"the HPO reads {ratio:.2f} > {self.r_break}: a fresh HPO at {med:.2f} ends "
                    f"{remaining - fresh:.0f} s earlier; no advance go to cancel"
                )
                return self._report_once(job, "no_go", reason, readings, now)
            job.acted = True
            reason = (
                f"the HPO reads {ratio:.2f} > {self.r_break}: a fresh HPO at {med:.2f} ends "
                f"{remaining - fresh:.0f} s earlier"
            )
            return [self._cancel(job, "critical_path", reason, readings, now)]
        reason = f"the HPO reads {ratio:.2f} > {self.r_break}: a relaunch at {med:.2f} does not end earlier"
        return self._report_once(job, "not_earlier", reason, readings, now)

    def _report_once(
        self, job: WatchedJob, why: str, reason: str, readings: Mapping[str, Any], now: float
    ) -> list[Decision]:
        """A critical-path report, sent once per reason; the rule keeps reading the HPO's lines."""
        if why in job.reported:
            return []
        job.reported.add(why)
        return [self._emit("report", job.job_id, "critical_path", reason, readings, now)]

    def _slow_job(self, job: WatchedJob, now: float) -> list[Decision]:
        if job.stage == HPO_STAGE or job.acted or job.ended is not None:
            return []
        mine = [u for u in self.units.values() if u.job_id == job.job_id]
        read = [u.ratio for u in mine if u.ratio is not None]
        if not read:
            return []
        first = min(mine, key=lambda u: u.start_s)
        if first.done_s is None and not (first.n and first.k / first.n >= SLOW_JOB_PROGRESS):
            return []
        med = self.platform_median()
        own = float(statistics.median(read))
        if med is None or own <= SLOW_JOB_FACTOR * med:
            return []
        readings: dict[str, Any] = {"own_median": own, "platform_median": med}
        if job.relaunch_of is not None and job.relaunch_of in self._relaunched:
            job.acted = True
            reason = f"the relaunched job reads {own:.2f} > {SLOW_JOB_FACTOR} x {med:.2f} again"
            return [self._emit("report", job.job_id, "slow_job", reason, readings, now)]
        try:
            keys = job.keys or tuple(u.key for u in mine)
            centrals = [self.costs.unit(job.job, job.stage, k).central_s for k in keys]
            packing = self.costs.stage(job.job, job.stage).packing
        except MissingCostError:
            return []
        load = job_load(centrals, packing)
        remaining = own * load - (now - (job.start_s if job.start_s is not None else job.created_s))
        fresh = med * load
        readings.update(remaining_s=remaining, relaunch_s=fresh)
        if fresh >= remaining:
            return []
        job.acted = True
        reason = (
            f"the job reads {own:.2f} > {SLOW_JOB_FACTOR} x the platform {med:.2f}: a relaunch ends "
            f"{remaining - fresh:.0f} s earlier"
        )
        return [self._cancel(job, "slow_job", reason, readings, now)]

    def tick(self, now: float) -> list[Decision]:
        """The fail-safe: a running job silent (no ``[alive]`` line) for `FAILSAFE_S`, counted from its last alive line
        or, before its first one, from its creation."""
        out: list[Decision] = []
        for job in self.jobs.values():
            if job.ended is not None or job.failsafe:
                continue
            since = job.last_alive if job.last_alive is not None else job.created_s
            if now - since < FAILSAFE_S:
                continue
            job.failsafe = True
            readings = {"created_s": job.created_s, "last_alive_s": job.last_alive, "silent_s": now - since}
            what = "no [alive] line" if job.last_alive is None else "no [alive] line since its last one"
            reason = f"job {job.job_id}: {what} for {now - since:.0f} s"
            out += [
                self._emit("stop_launching", job.job_id, "failsafe", reason, readings, now),
                self._emit("report", job.job_id, "failsafe", reason, readings, now),
            ]
        return out

    # ---- the decisions ----------------------------------------------------------------------------------------
    def _cancel(self, job: WatchedJob, rule: str, reason: str, readings: Mapping[str, Any], now: float) -> Decision:
        if not self.advance_go:
            return self._emit("report", job.job_id, rule, f"{reason}; no advance go to cancel", readings, now)
        self._relaunched.add(job.job_id)
        job.ended = now
        return self._emit("cancel_relaunch", job.job_id, rule, reason, readings, now)

    def _emit(
        self, kind: str, job_id: str | None, rule: str, reason: str, readings: Mapping[str, Any], now: float
    ) -> Decision:
        d = Decision(kind=kind, job_id=job_id, rule=rule, reason=reason, readings=dict(readings), at=float(now))
        if self.log_path is not None:
            with pathlib.Path(self.log_path).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(dataclasses.asdict(d), sort_keys=True) + "\n")
        self.act(d)
        return d


# ---------------------------------------------------------------------------------- the live runner (ruling 111)
@dataclasses.dataclass(frozen=True)
class LiveJob:
    """One HF job of the campaign: its cost-record job, its first stage, its group (run key, variant, stage), its
    creation time (epoch seconds) and whether it has ended."""

    job_id: str
    job: str
    stage: str
    group: tuple[str, ...]
    created_s: float
    ended: bool


def _epoch(iso: str | None) -> float:
    import datetime as dt

    if not iso:
        return 0.0
    when = dt.datetime.fromisoformat(str(iso))
    return (when if when.tzinfo else when.replace(tzinfo=dt.timezone.utc)).timestamp()


def live_jobs(api: Any, *, campaign: str, commit: str) -> list[LiveJob]:
    """The campaign's jobs from ``list_jobs`` by its labels (`launch.jobs_for`), oldest first."""
    from scripts.hf_jobs.failures import JobOutcome, classify
    from scripts.hf_jobs.launch import jobs_for
    from scripts.hf_jobs.ledger import job_record

    out = []
    for info in jobs_for(api, campaign=campaign, commit=commit):
        rec = job_record(info)
        labels = rec["labels"]
        stage = next((p for p in str(labels.get("stage") or "").split("-") if p), "")
        out.append(
            LiveJob(
                job_id=str(rec["id"]),
                job=str(labels.get("job") or ""),
                stage=stage,
                group=(str(labels.get("run_key") or ""), str(labels.get("variant") or ""), stage),
                created_s=_epoch(rec["created_at"]),
                ended=classify(rec).outcome is not JobOutcome.IN_FLIGHT,
            )
        )
    return sorted(out, key=lambda j: (j.created_s, j.job_id))


def watch_once(w: Watch, api: Any, *, campaign: str, commit: str, now: float) -> list[Decision]:
    """One poll: register each new job (a job created after a cancelled job of its group is that job's relaunch),
    read every running job's new lines and the fail-safe (`Watch.poll`), then end the jobs that ended."""
    jobs = live_jobs(api, campaign=campaign, commit=commit)
    linked = {j.relaunch_of for j in w.jobs.values() if j.relaunch_of}
    for lj in jobs:
        if lj.job_id in w.jobs:
            continue
        prior = [
            j
            for j in w.jobs.values()
            if j.job_id in w._relaunched
            and j.job_id not in linked
            and j.group == lj.group
            and j.created_s <= lj.created_s
        ]
        relaunch_of = prior[-1].job_id if prior else None
        if relaunch_of:
            linked.add(relaunch_of)
        w.add_job(
            lj.job_id,
            job=lj.job,
            stage=lj.stage,
            keys=(),
            created_s=lj.created_s,
            relaunch_of=relaunch_of,
            group=lj.group,
        )
    out = w.poll(now, failsafe=False)  # the last lines of each job, also of one that ended since the last poll
    for lj in jobs:
        if lj.ended and w.jobs[lj.job_id].ended is None:
            w.end_job(lj.job_id, now)
    return out + w.tick(now)  # the fail-safe reads only the jobs still running


def read_stop(store: Any, *, campaign: str, commit: str) -> str | None:
    """The reason of the watch's stop marker, or None when there is none."""
    raw = store.read_bytes(STOP_REL.format(campaign=campaign, commit7=commit[:7]))
    if raw is None:
        return None
    return str(json.loads(raw or b"{}").get("reason") or "the watch's stop marker is set")


class LiveActions:
    """``act`` of the live runner: a report is printed; a stop writes `STOP_REL`; a cancel is ``cancel_job`` (the
    driver relaunches the units as after any ended job)."""

    def __init__(self, api: Any, *, store: Any, campaign: str, commit: str, say: Callable[[str], object] = print):
        self.api, self.store, self.campaign, self.commit, self.say = api, store, campaign, commit, say

    def __call__(self, d: Decision) -> None:
        self.say(f"[watch] {d.kind.upper()} {d.rule} {d.job_id or '-'}: {d.reason}")
        if d.kind == "stop_launching":
            rel = STOP_REL.format(campaign=self.campaign, commit7=self.commit[:7])
            self.store.upload_bytes(rel, json.dumps(dataclasses.asdict(d), sort_keys=True).encode("utf-8"))
        elif d.kind == "cancel_relaunch" and d.job_id is not None:
            self.api.cancel_job(job_id=d.job_id)


def _default_api():
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if token is None:
        raise SystemExit("no HF token: run `hf auth login` first")
    return HfApi(), token


def _default_store(campaign: Any, api: Any) -> Any:
    from scripts.hf_jobs.store import BucketStore

    return BucketStore(campaign.bucket, "", api=api)


def main(
    argv: Sequence[str] | None = None,
    *,
    load: Callable[[Any], Any] | None = None,
    make_api: Callable[[], tuple[Any, str]] | None = None,
    head: Callable[[], str] | None = None,
    make_store: Callable[[Any, Any], Any] | None = None,
    costs: Costs | None = None,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], object] | None = None,
    say: Callable[[str], object] = print,
    on_watch: Callable[[Watch], object] | None = None,
) -> int:
    """``python -m scripts.hf_jobs.watch <campaign file> [--advance-go] --log PATH [--poll-s S] [--max-polls N]
    [--candidate-manifest SHA]``, or ``--clear-stop``. Before commit 2 the watch of a candidate launch reads the cost
    record of the launch's manifest (refit spec 8 h); a record with no entries is announced, since the ratio rules then
    read nothing and only the fail-safe acts. The keyword arguments are test seams; their defaults do the real I/O."""
    import argparse
    import time

    from scripts.hf_jobs.campaign import _head, load_campaign

    ap = argparse.ArgumentParser(prog="python -m scripts.hf_jobs.watch", description=__doc__)
    ap.add_argument("file", type=pathlib.Path)
    ap.add_argument("--advance-go", action="store_true", help="the owner's advance go for cancels (launch gate text)")
    ap.add_argument("--log", type=pathlib.Path, default=None, help="the decision log (JSON lines), outside the repo")
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--max-polls", type=int, default=None, help="stop after N polls (default: until interrupted)")
    ap.add_argument("--clear-stop", action="store_true", help="remove the stop marker (the owner's go to launch again)")
    ap.add_argument("--candidate-manifest", default="", help="the watched candidate launch's manifest sha256")
    args = ap.parse_args(list(argv) if argv is not None else None)
    campaign = (load or load_campaign)(args.file)
    commit = (head or _head)()
    api, _token = (make_api or _default_api)()
    store = (make_store or _default_store)(campaign, api)
    if args.clear_stop:
        store.delete(STOP_REL.format(campaign=campaign.name, commit7=commit[:7]))
        print(f"[watch] the stop marker of {campaign.name}@{commit[:7]} is removed")
        return 0
    if args.log is None:
        raise SystemExit("the watch needs --log PATH (the decision log, outside the repo)")
    if args.candidate_manifest:  # the record of the launch it watches (refit spec 8 h)
        from scripts.hf_jobs import candidates

        candidates.check_all(store, commit, manifest_sha256=args.candidate_manifest)
        candidates.activate(candidates.reader(store, commit, manifest_sha256=args.candidate_manifest))
    if costs is None:
        from scripts.hf_jobs.preflight import gate_costs

        costs = gate_costs()  # the active manifest's record, else the tree's
    if not costs.stages:
        say(
            f"[watch] WARNING: the cost record is {costs.state} with no entries: the ratio rules are off; "
            "only the fail-safe runs"
        )
    act = LiveActions(api, store=store, campaign=campaign.name, commit=commit, say=say)
    w = Watch(
        costs,
        read_job_logs=lambda job_id: api.fetch_job_logs(job_id=job_id),
        act=act,
        advance_go=args.advance_go,
        log_path=args.log,
    )
    if on_watch is not None:
        on_watch(w)
    now, pause = (clock or time.time), (sleep or time.sleep)
    polls = 0
    while args.max_polls is None or polls < args.max_polls:
        if polls:
            pause(args.poll_s)
        watch_once(w, api, campaign=campaign.name, commit=commit, now=now())
        polls += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
