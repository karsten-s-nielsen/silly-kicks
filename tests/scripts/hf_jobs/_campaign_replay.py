"""Replay a saved campaign fixture (`scripts/make_campaign_log_fixture.py`) through the watch (refit spec 8 d)."""

from __future__ import annotations

import dataclasses
import gzip
import json
import pathlib
import statistics

from scripts.hf_jobs import watch as W
from scripts.hf_jobs.costs import Costs, StageCost, UnitCost

FIXTURES = pathlib.Path(__file__).parents[2] / "fixtures" / "campaign_logs"


def load(name: str) -> list[dict]:
    with gzip.open(FIXTURES / f"{name}.jsonl.gz", "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def reference_costs(refs: list[dict]) -> Costs:
    """The cost record the back-test reads: each reference unit's central cost is its 2026-11-17 time (true ratio 1.0
    on that day), and each stage's profile is the median share of its units' time at each trial (spec 8 c), keyed by
    the pipeline job (the instance's prefix) and the stage."""
    shares: dict[tuple[str, str], dict[int, list[float]]] = {}
    units: dict[tuple[str, str], dict[str, UnitCost]] = {}
    for r in refs:
        if not r["unit_s"]:
            continue
        units.setdefault((r["inst"], r["stage"]), {})[r["unit"]] = UnitCost(r["unit_s"], r["unit_s"])
        family = (r["inst"].split("-", 1)[0], r["stage"])
        for k, t in r["trials"].items():
            shares.setdefault(family, {}).setdefault(int(k), []).append(t / r["unit_s"])
    stages = {}
    for (inst, stage), us in units.items():
        f = shares.get((inst.split("-", 1)[0], stage), {})
        n = max(f, default=0)
        profile = tuple(statistics.median(f[k]) if k in f else 0.0 for k in range(1, n + 1))
        stages[(inst, stage)] = StageCost((1.0, 1.0, 1.0), us, profile=profile)
    return Costs("measured", 300, stages, {})


@dataclasses.dataclass
class Replay:
    jobs: dict[int, dict]
    decisions: list[W.Decision]
    done_at: dict[tuple[int, str], float]  # the end of each unit with a progress line
    medians: list[tuple[float, float]]  # (time, platform median) at each progress line with the least evidence
    units_read: int  # units with at least one reading (non-vacuity)
    first_print: dict[int, float]  # each logged job's first progress or unit-end line

    def first(self, rule: str, kind: str = "stop_launching") -> W.Decision | None:
        return next((d for d in self.decisions if d.rule == rule and d.kind == kind), None)

    def job_hours(self, when: float) -> float:
        """The job time used by ``when`` (each started job, to its end or to ``when``), in hours."""
        end = max((j["finished"] for j in self.jobs.values() if j["finished"] is not None), default=when)
        s = 0.0
        for j in self.jobs.values():
            if j["started"] is None or j["started"] > when:
                continue
            s += min(j["finished"] if j["finished"] is not None else end, when) - j["started"]
        return s / 3600

    def total_job_hours(self) -> float:
        end = max(j["finished"] for j in self.jobs.values() if j["finished"] is not None)
        return self.job_hours(end)

    def units_done(self, when: float) -> int:
        return sum(1 for t in self.done_at.values() if t <= when)


def replay(records: list[dict], costs: Costs, *, r_break: float = W.R_BREAK) -> Replay:
    jobs = {r["job"]: r for r in records if r["rec"] == "job"}
    got: list[W.Decision] = []
    w = W.Watch(costs, r_break=r_break, read_job_logs=lambda _j: [], act=got.append, advance_go=False)
    start: dict[tuple[int, str], float] = {}
    for r in records:
        if r["rec"] == "progress":
            start.setdefault((r["job"], r["unit"]), r["t"] - r["elapsed"])
    events: list[tuple[float, int, dict]] = []
    for r in records:
        if r["rec"] == "job" and r["logged"]:
            events.append((r["created"], 0, {**r, "rec": "add"}))
            if r["finished"] is not None:
                events.append((r["finished"], 3, {"rec": "end", "job": r["job"]}))
        elif r["rec"] in ("alive", "progress"):
            events.append((r["t"], 2, r))
        elif r["rec"] == "done" and (r["job"], r["unit"]) in start:
            events.append((start[(r["job"], r["unit"])] + r["seconds"], 1, r))
    done_at: dict[tuple[int, str], float] = {}
    medians: list[tuple[float, float]] = []
    first_print: dict[int, float] = {}
    for t, _order, r in sorted(events, key=lambda e: (e[0], e[1])):
        job = jobs[r["job"]]
        jid = str(r["job"])
        if r["rec"] == "add":
            w.add_job(jid, job=job["inst"], stage=job["stage"], keys=(), created_s=r["created"])
        elif r["rec"] == "end":
            w.end_job(jid, t)
        elif r["rec"] == "alive":
            w.on_line(jid, "[alive]", t)
        elif r["rec"] == "progress":
            line = f"[progress] study {r['unit']} trial {r['k']}/{r['n']} best=0 in {r['elapsed']} s"
            w.on_line(jid, line, t)
            first_print.setdefault(r["job"], t)
            med = w.platform_median()
            if med is not None:
                medians.append((t, med))
        else:
            first_print.setdefault(r["job"], t)
            done_at[(r["job"], r["unit"])] = t
            w.on_line(jid, f"[unit] {job['stage']}/{r['unit']} done in {r['seconds']} s", t)
        w.tick(t)
    units_read = sum(1 for u in w.units.values() if u.ratio is not None)
    return Replay(jobs, got, done_at, medians, units_read, first_print)
