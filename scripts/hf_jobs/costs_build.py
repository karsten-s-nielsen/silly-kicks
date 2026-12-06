"""The cost record builder (refit 4.144.0, spec 8 b, 8 c, 8 g).

``build_costs_from`` makes `costs.toml` from the measurement run: each heavy stage's 3 ratios (measured time / host
ratio / reference-day time of its shortest, median and longest units), each unit's limit cost (the largest ratio)
and central cost (the median ratio), the study and HPO profiles, the peak RSS, the packing and each job's chain. In
the same pass it makes the measurement run's own load record from the same unit times; it reads no earlier cost
record, and a rebuild keeps each ``[[load]]`` entry that exists.

``run_load_record`` gives a run's worst ratio at its load: a unit's ratio is its time over its central cost, a job's
ratio the median of its finished units', the run's the highest job ratio, with the highest single-unit ratio
beside it; the load is the lowest ``L`` of the run's launches (its run ledger), or ``--load N`` for a ledger without
one. ``fold_loads`` adds records to the cost record and never changes an entry.

    python -m scripts.hf_jobs.costs_build load-record <campaign file> <run key> [--staging DIR] [--load N]
    python -m scripts.hf_jobs.costs_build fold-loads <run key>... [--staging DIR] [--costs PATH]
    python -m scripts.hf_jobs.costs_build fetch <measure campaign> --commit C [--staging DIR]
    python -m scripts.hf_jobs.costs_build build <measure campaign> --commit C --reference TIMES [--staging DIR]

``fetch`` mirrors a measurement run's unit ledgers, calibration records, run ledgers and job logs (read-only HF
reads); ``build`` writes `costs.toml` from them and the 2026-11-17 times (spec 8 b; owner rulings 106 to 108).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import re
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from scripts.hf_jobs.costs import COSTS, Costs, LoadRecord, StageCost, UnitCost, load_costs

#: The reference load record: the worst ratio 4.87 measured at load 25 (the run of 2026-11-20); written by every
#: build, never changed.
REFERENCE_LOAD_RECORD = LoadRecord(source="tf46_refit-d6bb375", load=25, worst_ratio=4.87)
#: The file of a run key's store that holds one JSON line per launch: ``{"max_jobs": N, "load": L}``.
RUN_LEDGER = "_run_ledger.jsonl"
#: The largest packing that `packing_from_folds` tries.
MAX_PACKING = 4


@dataclasses.dataclass(frozen=True)
class MeasuredUnit:
    """One finished unit of the measurement run: its wall time, its job's host ratio (calibration), its input size,
    and, for a study or HPO unit, its elapsed time at the end of each trial; for an inner-parallel unit, its fold
    times."""

    job: str
    stage: str
    key: str
    seconds: float
    host_ratio: float
    job_label: str = ""
    input_bytes: int = 0
    trial_seconds: tuple[float, ...] = ()
    fold_seconds: tuple[float, ...] = ()
    peak_rss_bytes: int | None = None

    @property
    def reference_seconds(self) -> float:
        """The unit's time at the reference speed."""
        return self.seconds / self.host_ratio


@dataclasses.dataclass(frozen=True)
class ReferenceStage:
    """A stage on the reference day (2026-11-17): each unit's time, and for a study or HPO stage each unit's share of
    its time used by trial k (cumulative, ending at 1.0)."""

    times: Mapping[str, float]
    trial_shares: tuple[tuple[float, ...], ...] = ()


@dataclasses.dataclass(frozen=True)
class UnitRow:
    """One unit of a run for its load record: ``seconds`` is ``None`` for a unit that did not finish."""

    job: str
    stage: str
    key: str
    seconds: float | None
    job_label: str


# ---------------------------------------------------------------------------------------------- the stage costs
def _median_profile(shares: Sequence[Sequence[float]]) -> tuple[float, ...]:
    n = min(len(s) for s in shares)
    return tuple(statistics.median(s[k] for s in shares) for k in range(n))


def _measured_shares(units: Sequence[MeasuredUnit]) -> list[tuple[float, ...]]:
    """Each unit's share of its wall time used by trial k (spec 8 c)."""
    return [tuple(t / u.seconds for t in u.trial_seconds) for u in units if u.trial_seconds]


def packing_from_folds(fold_times: Sequence[Sequence[float]], slots: int) -> int:
    """The units per pool, 1 to `MAX_PACKING`, with the least time per unit when the units' fold tasks are
    list-scheduled (longest first) on ``slots`` slots; ties to the smaller number; 1 without fold times."""
    units = [list(f) for f in fold_times if f]
    if not units:
        return 1
    best, best_per_unit = 1, math.inf
    for p in range(1, MAX_PACKING + 1):
        tasks = sorted((t for u in (units * p)[:p] for t in u), reverse=True)
        loads = [0.0] * max(1, slots)
        for t in tasks:
            loads[loads.index(min(loads))] += t
        per_unit = max(loads) / p
        if per_unit < best_per_unit - 1e-12:
            best, best_per_unit = p, per_unit
    return best


def _stage_cost(
    units: Sequence[MeasuredUnit],
    ref: ReferenceStage | None,
    planned: Sequence[str],
    *,
    run_key: str,
    hpo: bool,
    slots: int,
) -> StageCost:
    ref_times = dict(ref.times) if ref is not None else {}
    with_ref = sorted((u for u in units if u.key in ref_times), key=lambda u: ref_times[u.key])
    if hpo:
        (u,) = units
        share = _median_profile(ref.trial_shares)[0] if ref is not None and ref.trial_shares else 1.0
        factor = (u.trial_seconds[0] / u.host_ratio) / (ref_times[u.key] * share)
        ratios: tuple[float, ...] = (factor,)
    else:  # spec 8 b: the shortest, the median and the longest unit by their 2026-11-17 time (never the fillers)
        three = [with_ref[0], with_ref[len(with_ref) // 2], with_ref[-1]] if len(with_ref) > 3 else with_ref
        ratios = tuple(u.reference_seconds / ref_times[u.key] for u in three)
    limit_r, central_r = (max(ratios), statistics.median(ratios)) if ratios else (1.0, 1.0)
    longest = max(units, key=lambda u: (u.input_bytes, u.reference_seconds))  # by input size (spec 8 b)
    costs: dict[str, UnitCost] = {}
    for key in planned:
        if key in ref_times:
            costs[key] = UnitCost(limit_s=ref_times[key] * limit_r, central_s=ref_times[key] * central_r)
        else:
            costs[key] = UnitCost(limit_s=longest.reference_seconds, central_s=longest.reference_seconds)
    shares = list(ref.trial_shares) if ref is not None and ref.trial_shares else _measured_shares(units)
    rss = [u.peak_rss_bytes for u in units if u.peak_rss_bytes is not None]
    return StageCost(
        ratios=ratios,
        units=costs,
        packing=packing_from_folds([u.fold_seconds for u in units], slots),
        profile=_median_profile(shares) if shares else (),
        peak_rss_bytes=max(rss) if rss else None,
        host_ratio=statistics.median(u.host_ratio for u in units),
        measured_by=run_key,
        new_unit=UnitCost(limit_s=longest.reference_seconds, central_s=longest.reference_seconds),
    )


def _borrowed_cost(
    js: tuple[str, str],
    lender: str,
    stages: Mapping[tuple[str, str], StageCost],
    ref: ReferenceStage | None,
    planned: Sequence[str] | None,
) -> StageCost:
    """The entry of a stage the measurement run cannot reach (owner ruling 107): each planned unit's reference time x
    the largest (limit) and the median (central) ratio of the measured stage ``lender`` of the same job."""
    src = stages.get((js[0], lender))
    if src is None or src.borrowed_from:
        raise ValueError(f"{js[0]}/{js[1]} borrows from {js[0]}/{lender}, which the measurement run did not measure")
    times = dict(ref.times) if ref is not None else {}
    keys = list(planned) if planned is not None else sorted(times)
    missing = [k for k in keys if k not in times]
    if not keys or missing:
        raise ValueError(f"{js[0]}/{js[1]} borrows ratios but has no reference time for {missing or 'any unit'}")
    limit_r, central_r = max(src.ratios), statistics.median(src.ratios)
    units = {k: UnitCost(limit_s=times[k] * limit_r, central_s=times[k] * central_r) for k in keys}
    top = max(times.values())  # a new unit: the stage's longest reference unit at the lender's ratios
    return dataclasses.replace(
        src,
        units=units,
        packing=1,
        profile=(),
        peak_rss_bytes=None,
        borrowed_from=lender,
        new_unit=UnitCost(limit_s=top * limit_r, central_s=top * central_r),
    )


def build_costs_from(
    measured: Sequence[MeasuredUnit],
    reference: Mapping[tuple[str, str], ReferenceStage],
    planned: Mapping[tuple[str, str], Sequence[str]],
    *,
    run_key: str,
    load: int,
    hpo_stages: frozenset[tuple[str, str]] | set[tuple[str, str]] = frozenset(),
    slots: int = 8,
    existing: Costs | None = None,
    borrow: Mapping[tuple[str, str], str] | None = None,
) -> Costs:
    """The cost record of the measurement run ``run_key`` (at ``load``): an entry for each planned (job, stage)
    measured, and for each (job, stage) of ``borrow`` (a stage the run cannot reach, after its instance's stop stage;
    owner ruling 107) an entry from its reference times x the 3 ratios of the named measured stage of the same job;
    the chain of each job (the sum of its stages' largest central costs); the reference load record, the run's own
    record from the same unit times, and each ``[[load]]`` entry of ``existing`` (a rebuild never drops one)."""
    by_stage: dict[tuple[str, str], list[MeasuredUnit]] = {}
    for u in measured:
        by_stage.setdefault((u.job, u.stage), []).append(u)
    stages = {
        js: _stage_cost(units, reference.get(js), planned.get(js, [u.key for u in units]), run_key=run_key,
                        hpo=js in hpo_stages, slots=slots)
        for js, units in sorted(by_stage.items())
    }  # fmt: skip
    for js, lender in sorted((borrow or {}).items()):
        stages[js] = _borrowed_cost(js, lender, stages, reference.get(js), planned.get(js))
    chains: dict[str, float] = {}
    for (job, _stage), st in stages.items():
        chains[job] = chains.get(job, 0.0) + max(c.central_s for c in st.units.values())
    built = Costs(state="measured", fuse_below_s=300, stages=stages, chains=chains)
    rows = [UnitRow(u.job, u.stage, u.key, u.seconds, u.job_label or u.job) for u in measured]  # as measured (8 g)
    own = run_load_record(rows, built, run_key=run_key, launch_loads=[load])
    loads = [REFERENCE_LOAD_RECORD, *(existing.loads if existing is not None else ())]
    return fold_loads(dataclasses.replace(built, loads=()), [*loads, own])


# ---------------------------------------------------------------------------------------------- a measurement run
#: A study's trial line (`scripts._study_shared.TrialPrinter`): the study's tag (its unit key; the HPO's is its
#: trainer), the trial, and the seconds since the study started.
_TRIAL_LINE = re.compile(r"^\[progress\] study (\S+) trial (\d+)/(\d+) best=\S+ in ([0-9.]+) s$", re.MULTILINE)
#: The stages whose jobs print trial lines (`TrialPrinter`): the xShot and xCross studies and the xSuccess HPO.
TRIAL_STAGES = ("study", "hpo")
#: The folders of a fetched measurement run key beside its store's files: the calibration records and the job logs.
CALIBRATION_DIR, LOGS_DIR = "_calibration", "_logs"


def _trial_times(log: str) -> dict[str, tuple[float, ...]]:
    """``{tag: (seconds at trial 1, at trial 2, ...)}`` of one job's log, each tag's trials in order."""
    out: dict[str, dict[int, float]] = {}
    for tag, k, _n, secs in _TRIAL_LINE.findall(log):
        out.setdefault(tag, {})[int(k)] = float(secs)
    return {tag: tuple(t for _, t in sorted(trials.items())) for tag, trials in out.items()}


def measured_units_of(run_dir: pathlib.Path, *, job: str) -> tuple[list[MeasuredUnit], tuple[str, ...]]:
    """The measured units of one fetched run key (or attempt store) and the labels of the jobs left out.

    A job counts when its calibration record (``_calibration/<label>.json``) says ``use``: each finished unit of its
    unit ledgers then gets the job's host ratio, its trial times from the job's log (``_logs/<label>.log``; a study's
    tag is its unit key, and a job of one unit takes every trial line: the HPO's tag is its trainer), its fold times
    (the ledger's ``inner_seconds``) and its peak RSS. A job with another verdict is left out (its readings decide a
    remeasure or a report: `build_from_run`). The measurement HPO runs one trial and ends by itself (owner ruling 113),
    so it is read as any finished unit."""
    records = {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / CALIBRATION_DIR).glob("*.json"))
    }
    logs = {p.stem: p.read_text(encoding="utf-8") for p in sorted((run_dir / LOGS_DIR).glob("*.log"))}
    ledgers = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(run_dir.rglob("*.ledger.json"))]
    per_label: dict[str, int] = {}
    for rec in ledgers:
        per_label[str(rec.get("job_label") or "")] = per_label.get(str(rec.get("job_label") or ""), 0) + 1
    units: list[MeasuredUnit] = []
    left_out: set[str] = set()
    for rec in ledgers:
        label = str(rec.get("job_label") or "")
        if rec.get("outcome") != "done":
            continue
        cal = records.get(label)
        if cal is None or cal.get("verdict") != "use":
            left_out.add(label)
            continue
        by_tag = _trial_times(logs.get(label, ""))
        trials = by_tag.get(str(rec["key"]), ())
        if not trials and per_label[label] == 1:  # one unit: every trial line is its own
            trials = tuple(x for ts in by_tag.values() for x in ts)
        units.append(
            MeasuredUnit(
                job=job,
                stage=str(rec["stage"]),
                key=str(rec["key"]),
                seconds=float(rec["wall_s"]),
                host_ratio=float(cal["host_ratio"]),
                job_label=label,
                trial_seconds=trials,
                fold_seconds=tuple(float(s) for _, s in rec.get("inner_seconds") or ()),
                peak_rss_bytes=rec.get("peak_rss_bytes"),
            )
        )
    return units, tuple(sorted(left_out))


def calibration_pairs(run_dir: pathlib.Path) -> dict[str, tuple[float, float]]:
    """Each job's calibration pair ``(start, end)`` host ratios in one store, by its label (a record with no end
    reading has none)."""
    out = {}
    for p in sorted((run_dir / CALIBRATION_DIR).glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("start") and rec.get("end"):
            out[p.stem] = (float(rec["start"]["host_ratio"]), float(rec["end"]["host_ratio"]))
    return out


def calibration_starts(run_dir: pathlib.Path) -> set[str]:
    """The labels whose calibration record holds a start reading and no end reading (a job that stopped)."""
    out = set()
    for p in sorted((run_dir / CALIBRATION_DIR).glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("start") and not rec.get("end"):
            out.add(p.stem)
    return out


def attempt_dirs(staging: pathlib.Path, run_key: str) -> list[pathlib.Path]:
    """The stores of one instance in attempt order: its run key, then each remeasure ``<run key>-m<n>`` (owner
    ruling 115; ``-r<n>`` is a replica store)."""
    extra = sorted(
        (int(m.group(1)), d)
        for d in pathlib.Path(staging).glob(f"{run_key}-m*")
        if (m := re.fullmatch(re.escape(run_key) + r"-m(\d+)", d.name)) and d.is_dir()
    )
    return [pathlib.Path(staging) / run_key, *(d for _n, d in extra)]


def hpo_stages_of(units: Sequence[MeasuredUnit]) -> set[tuple[str, str]]:
    """The stages priced as an HPO (spec 8 b: the 2026-11-17 time x the factor of one measured trial): the ``hpo``
    stages, whose one unit runs one trial in the measurement run (owner ruling 113)."""
    return {(u.job, u.stage) for u in units if u.stage == "hpo" and u.trial_seconds}


def reference_stages(
    times: Mapping[str, Any], shares: Mapping[str, Mapping[str, Sequence[Sequence[float]]]] | None = None
) -> dict[tuple[str, str], ReferenceStage]:
    """The 2026-11-17 times ``{job: {tier: {variant: {stage: {key: seconds}}}}}`` per (job, stage), the key of the
    cost record: a unit key on several tiers or variants keeps its longest time. ``shares`` (`reference_of`) gives a
    study or HPO stage its units' trial shares (the reference profile, spec 8 c)."""
    merged: dict[tuple[str, str], dict[str, float]] = {}
    for job, tiers in times.items():
        for variants in tiers.values():
            for stages in variants.values():
                for stage, units in stages.items():
                    into = merged.setdefault((job, stage), {})
                    for key, secs in units.items():
                        into[key] = max(float(secs), into.get(key, 0.0))
    got = shares or {}
    return {
        (job, stage): ReferenceStage(
            times=t, trial_shares=tuple(tuple(float(x) for x in s) for s in got.get(job, {}).get(stage, ()))
        )
        for (job, stage), t in sorted(merged.items())
    }


def _run_ledger_loads(run_dir: pathlib.Path) -> list[int]:
    ledger = run_dir / RUN_LEDGER
    if not ledger.exists():
        return []
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [int(r["load"]) for r in rows if r.get("load") is not None]


def build_from_run(
    campaign_file: pathlib.Path | Sequence[pathlib.Path],
    staging: pathlib.Path,
    times: Mapping[str, Any],
    *,
    commit: str,
    load: int | None = None,
    existing: Costs | None = None,
    shares: Mapping[str, Mapping[str, Sequence[Sequence[float]]]] | None = None,
) -> Costs:
    """The cost record of a fetched measurement run (`fetch`): each job's measured units (`measured_units_of`) from
    ``<staging>/<run key>/``, the 2026-11-17 times (`reference_stages`), the borrowing stages of the campaign
    (`measure_plan.coverage`), the HPO stages (`hpo_stages_of`), and the run's load: the lowest ``L`` of its run
    ledgers, or ``load``. Every unit key of 2026-11-17 is planned, so a release unit of that day has its own cost.
    ``campaign_file`` may name every campaign of the measurement run (owner ruling 121: the xG follow-on phases)."""
    from scripts.hf_jobs.campaign import load_campaign, run_key
    from scripts.hf_jobs.measure_plan import coverage

    files = [campaign_file] if isinstance(campaign_file, str | pathlib.Path) else list(campaign_file)
    campaigns = [(pathlib.Path(f), load_campaign(f)) for f in files]
    c = campaigns[0][1]
    units: list[MeasuredUnit] = []
    loads: list[int] = []
    from scripts.hf_jobs.calibrate import MAX_WIDE, SPREAD_LIMIT

    remeasure: list[str] = []
    no_end: list[str] = []
    report: list[str] = []
    for f, camp in campaigns:
        for j in camp.jobs:
            rk = run_key(camp, commit, j.job, j.tier, image=j.image, detection_off=j.detection_off)
            dirs = attempt_dirs(staging, rk)
            per_attempt = [measured_units_of(d, job=j.job) for d in dirs]
            pairs = [calibration_pairs(d) for d in dirs]
            left = {lb for _units, out in per_attempt for lb in out}
            starts = [calibration_starts(d) for d in dirs]
            for label in sorted({lb for ps in pairs for lb in ps} | left | {lb for s in starts for lb in s}):
                # owner ruling 122: each job is used from its latest attempt within 1.25x
                narrow = [
                    n for n, ps in enumerate(pairs) if label in ps and max(ps[label]) / min(ps[label]) <= SPREAD_LIMIT
                ]
                if narrow:
                    units += [u for u in per_attempt[narrow[-1]][0] if u.job_label == label]
                    continue
                # every attempt with no usable pair: a wide pair, or no end reading
                states = [
                    f"({pairs[n][label][0]!r}, {pairs[n][label][1]!r})" if label in pairs[n] else "no end reading"
                    for n in range(len(dirs))
                    if label in pairs[n] or label in starts[n] or label in per_attempt[n][1]
                ]
                variant = label.split(".")[1] if label.count(".") >= 3 else (j.variants[0] if j.variants else "default")
                readings = ", ".join(states)
                command = f"campaign {f} remeasure --instance {rk}/{variant} --attempt {len(dirs)}"
                if len(states) >= MAX_WIDE:  # spec 8 b: the third such attempt goes to the owner
                    report.append(f"{rk}:{label}: {len(states)} attempts with no usable pair: {readings}")
                elif states[-1] == "no end reading":
                    no_end.append(f"{rk}:{label} ({readings}): {command}")
                else:
                    remeasure.append(f"{rk}:{label} (readings {readings}): {command}")
            for d in dirs:
                loads += _run_ledger_loads(d)
    if report or remeasure or no_end:  # never a silent drop (owner ruling 115)
        lines = [f"REPORT to the owner (spec 8 b): {r}" for r in report]
        lines += [f"repeat the job, readings more than 1.25x apart: {r}" for r in remeasure]
        lines += [f"repeat the job, no end reading: {r}" for r in no_end]
        raise SystemExit("[build] the cost record waits for its calibration:\n" + "\n".join(lines))
    reference = reference_stages(times, shares)
    measured_keys: dict[tuple[str, str], set[str]] = {}
    for u in units:
        measured_keys.setdefault((u.job, u.stage), set()).add(u.key)
    planned = {
        js: sorted(set(reference[js].times if js in reference else ()) | measured_keys.get(js, set()))
        for js in set(reference) | set(measured_keys)
    }
    run_load = min(loads) if loads else load
    if run_load is None:
        raise ValueError("the run ledgers of the measurement run record no L: pass --load N")
    borrow: dict = {}
    for _f, camp in campaigns:
        borrow.update(coverage(camp)[1])
    return build_costs_from(
        units,
        reference,
        planned,
        run_key=f"{c.name}-{commit[:7]}",
        load=run_load,
        hpo_stages=hpo_stages_of(units),
        existing=existing,
        borrow=borrow,
    )


def _fetched(path: str) -> bool:
    """A store file `fetch` mirrors: a unit ledger, a calibration record or the run ledger."""
    return path.endswith(".ledger.json") or f"/{CALIBRATION_DIR}/" in path or path.endswith(f"/{RUN_LEDGER}")


def fetch_run(campaign_file: pathlib.Path, staging: pathlib.Path, *, commit: str, api: Any) -> list[pathlib.Path]:
    """Mirror a measurement run for `build` (read-only HF reads): each run key's unit ledgers, calibration records and
    run ledger into ``<staging>/<run key>/``, in batches of one `download_bucket_files` call, and the log of each job
    of the run into ``<staging>/<run key>/_logs/<job label>.log`` (the latest job of a label: a repeat replaces it)."""
    from scripts.hf_jobs.campaign import load_campaign, run_key
    from scripts.hf_jobs.launch import jobs_for, label_of

    c = load_campaign(campaign_file)
    dirs = []
    for j in c.jobs:
        rk = run_key(c, commit, j.job, j.tier, image=j.image, detection_off=j.detection_off)
        # the run key's store and its remeasure stores `<run key>-m<N>` (owner rulings 115, 122)
        own = re.compile(re.escape(rk) + r"(-m\d+)?")
        paths = [
            e.path
            for e in api.list_bucket_tree(c.bucket, prefix=rk, recursive=True)
            if own.fullmatch(str(e.path).split("/", 1)[0]) and _fetched(e.path)
        ]
        for i in range(0, len(paths), 1000):
            batch = paths[i : i + 1000]
            for p in batch:
                (staging / p).parent.mkdir(parents=True, exist_ok=True)
            api.download_bucket_files(c.bucket, [(p, str(staging / p)) for p in batch], raise_on_missing_files=False)
        dirs += [staging / store for store in sorted({p.split("/", 1)[0] for p in paths} | {rk})]
    latest: dict[tuple[str, str], Any] = {}
    for job in jobs_for(api, campaign=c.name, commit=commit):
        labels = dict(getattr(job, "labels", None) or {})
        key = (labels.get("run_key", ""), label_of(labels))
        if key not in latest or str(getattr(job, "created_at", "")) > str(getattr(latest[key], "created_at", "")):
            latest[key] = job
    for (rk, label), job in sorted(latest.items()):
        out = staging / rk / LOGS_DIR / f"{label}.log"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "\n".join(str(line).rstrip("\n") for line in api.fetch_job_logs(job_id=job.id)), encoding="utf-8"
        )
    return dirs


def reference_of(
    api: Any, *, bucket: str, campaign: str, commit: str, prefix: str, staging: pathlib.Path
) -> tuple[dict, dict]:
    """The reference day (spec 8 b, 8 c; read-only HF reads): ``(times, shares)``. ``times`` is
    ``{job: {tier: {variant: {stage: {key: wall seconds}}}}}`` of every done unit in the unit ledgers under the
    run keys starting with ``prefix`` (mirrored into ``staging``, one `download_bucket_files` call per 1,000 files).
    ``shares`` is ``{job: {stage: [[share at trial 1, ...], ...]}}``: each study or HPO unit's trial times from its
    job's log over its wall time (a study's tag is its unit key; a one-unit stage takes every trial line of its job)."""
    from scripts.hf_jobs.launch import jobs_for

    paths = [
        e.path
        for e in api.list_bucket_tree(bucket, prefix=prefix, recursive=True)
        if str(getattr(e, "path", "")).endswith(".ledger.json")
    ]
    for i in range(0, len(paths), 1000):
        batch = [p for p in paths[i : i + 1000] if not (staging / p).is_file()]
        for p in batch:
            (staging / p).parent.mkdir(parents=True, exist_ok=True)
        if batch:
            api.download_bucket_files(bucket, [(p, str(staging / p)) for p in batch], raise_on_missing_files=False)
    times: dict = {}
    by_label: dict[str, dict[str, tuple[str, str, float]]] = {}  # label -> key -> (job, stage, wall seconds)
    for p in paths:
        rec = json.loads((staging / p).read_text(encoding="utf-8"))
        if rec.get("outcome") != "done":
            continue
        _campaign_name, _commit7, job, tier = p.split("/", 1)[0].split("-", 3)
        label = str(rec.get("job_label") or "")
        variant = label.split(".")[1] if label.count(".") >= 3 else "default"
        stage, key, wall = str(rec["stage"]), str(rec["key"]), float(rec["wall_s"])
        times.setdefault(job, {}).setdefault(tier, {}).setdefault(variant, {}).setdefault(stage, {})[key] = wall
        by_label.setdefault(label, {})[key] = (job, stage, wall)
    shares: dict = {}
    from scripts.hf_jobs.launch import label_of

    for j in jobs_for(api, campaign=campaign, commit=commit):
        labels = dict(getattr(j, "labels", None) or {})
        if labels.get("stage") not in TRIAL_STAGES:  # only a study or HPO job prints trial lines
            continue
        units = by_label.get(label_of(labels), {})
        trials = _trial_times("\n".join(str(line).rstrip("\n") for line in api.fetch_job_logs(job_id=j.id)))
        for tag, ts in sorted(trials.items()):
            key = tag if tag in units else next(iter(units)) if len(units) == 1 else None
            if key is None:
                continue
            job, stage, wall = units[key]
            shares.setdefault(job, {}).setdefault(stage, []).append([round(t / wall, 6) for t in ts])
    return times, shares


# ---------------------------------------------------------------------------------------------- the load records
def run_load_record(
    rows: Sequence[UnitRow],
    costs: Costs,
    *,
    run_key: str,
    launch_loads: Sequence[int],
    load: int | None = None,
) -> LoadRecord:
    """A run's worst ratio at its load (spec 8 g)."""
    if launch_loads:
        run_load = min(int(x) for x in launch_loads)
    elif load is not None:
        run_load = int(load)
    else:
        raise ValueError(f"the run ledger of {run_key} records no L: pass --load N")
    finished = [(r, r.seconds) for r in rows if r.seconds is not None]
    ratios_by_job: dict[str, list[float]] = {}
    for r, seconds in finished:
        ratios_by_job.setdefault(r.job_label, []).append(seconds / costs.unit(r.job, r.stage, r.key).central_s)
    job_ratios = [statistics.median(v) for v in ratios_by_job.values()]
    return LoadRecord(
        source=run_key,
        load=run_load,
        worst_ratio=max(job_ratios) if job_ratios else 0.0,
        highest_unit_ratio=max((x for v in ratios_by_job.values() for x in v), default=None),
        n_finished=len(finished),
        n_unfinished=len(rows) - len(finished),
    )


def fold_loads(costs: Costs, records: Sequence[LoadRecord]) -> Costs:
    """``costs`` with each record whose source has no entry yet added at the end; an existing entry never changes."""
    loads = list(costs.loads)
    seen = {r.source for r in loads}
    for r in records:
        if r.source not in seen:
            loads.append(r)
            seen.add(r.source)
    return dataclasses.replace(costs, loads=tuple(loads))


def load_record_of(
    run_dir: pathlib.Path, costs: Costs, *, run_key: str, job: str, load: int | None = None
) -> LoadRecord:
    """The load record of a retrieved run key: its launch loads from its run ledger, its units from the unit ledgers
    (``<key>.ledger.json``) under its store."""
    ledger = run_dir / RUN_LEDGER
    launch_loads = []
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line).get("load") is not None:
                launch_loads.append(int(json.loads(line)["load"]))
    rows = []
    for path in sorted(run_dir.rglob("*.ledger.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        seconds = float(rec["wall_s"]) if rec.get("outcome") == "done" else None
        rows.append(UnitRow(job, str(rec["stage"]), str(rec["key"]), seconds, str(rec.get("job_label") or "")))
    return run_load_record(rows, costs, run_key=run_key, launch_loads=launch_loads, load=load)


def write_load_record(staging: pathlib.Path, rec: LoadRecord) -> pathlib.Path:
    out = pathlib.Path(staging) / f"{rec.source}.load.json"
    out.write_text(json.dumps(dataclasses.asdict(rec), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def put_costs(store: Any, commit: str, costs: Costs) -> str:
    """Before commit 2, the cost record goes to the candidate store (refit spec 8 h): `candidates.put` of its text as
    ``costs.toml``; returns the new manifest's sha256."""
    from scripts.hf_jobs.candidates import put

    return put(store, commit, "costs.toml", dump_costs(costs).encode("utf-8"))


def unfolded_load_records(staging: pathlib.Path, costs: Costs) -> list[LoadRecord]:
    """The ``<staging>/*.load.json`` records (`write_load_record`) whose run is not yet a ``[[load]]`` entry of
    ``costs``: the launch gate lists them, for information, under its warning (spec 8 g)."""
    folded = {r.source for r in costs.loads}
    out = []
    for path in sorted(pathlib.Path(staging).glob("*.load.json")):
        rec = LoadRecord(**json.loads(path.read_text(encoding="utf-8")))
        if rec.source not in folded:
            out.append(rec)
    return out


# ---------------------------------------------------------------------------------------------- costs.toml
def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return json.dumps(str(v))


def dump_costs(costs: Costs) -> str:
    """``costs`` as `costs.toml` text (`costs.load_costs` reads it back)."""
    lines = [
        "# The cost record of the campaign stages (scripts/hf_jobs/costs.py; refit spec 5.4, 8), written by",
        "# scripts/hf_jobs/costs_build.py from the measurement run.",
        "[meta]",
        f"state = {_toml_value(costs.state)}",
        f"fuse_below_s = {_toml_value(costs.fuse_below_s)}",
        "",
    ]
    for (job, stage), st in sorted(costs.stages.items()):
        lines += [f'[stage."{job}/{stage}"]', f"ratios = {_toml_value(st.ratios)}", f"packing = {st.packing}"]
        if st.profile:
            lines.append(f"profile = {_toml_value(st.profile)}")
        if st.peak_rss_bytes is not None:
            lines.append(f"peak_rss_bytes = {st.peak_rss_bytes}")
        lines += [f"host_ratio = {_toml_value(st.host_ratio)}", f"measured_by = {_toml_value(st.measured_by)}"]
        if st.borrowed_from:
            lines.append(f"borrowed_from = {_toml_value(st.borrowed_from)}")
        if st.new_unit is not None:
            n = st.new_unit
            lines.append(f"new_unit = {{ limit_s = {_toml_value(n.limit_s)}, central_s = {_toml_value(n.central_s)} }}")
        lines += [f'[stage."{job}/{stage}".units]']
        lines += [
            f"{json.dumps(k)} = {{ limit_s = {_toml_value(u.limit_s)}, central_s = {_toml_value(u.central_s)} }}"
            for k, u in sorted(st.units.items())
        ]
        lines.append("")
    for job, central in sorted(costs.chains.items()):
        lines += [f'[chain."{job}"]', f"central_s = {_toml_value(central)}", ""]
    for r in costs.loads:
        lines += ["[[load]]", f"source = {_toml_value(r.source)}", f"load = {r.load}",
                  f"worst_ratio = {_toml_value(r.worst_ratio)}"]  # fmt: skip
        if r.highest_unit_ratio is not None:
            lines.append(f"highest_unit_ratio = {_toml_value(r.highest_unit_ratio)}")
        lines += [f"n_finished = {r.n_finished}", f"n_unfinished = {r.n_unfinished}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- the CLI
def _job_of_run_key(campaign_file: pathlib.Path, run_key: str) -> str:
    from scripts.hf_jobs.campaign import load_campaign

    c = load_campaign(campaign_file)
    for j in c.jobs:
        if run_key.startswith(f"{c.name}-") and f"-{j.job}-{j.tier}" in run_key:
            return j.job
    raise ValueError(f"run key {run_key} names no job of {campaign_file}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.hf_jobs.costs_build")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lr = sub.add_parser("load-record", help="the worst ratio of a retrieved run at its load")
    lr.add_argument("campaign", type=pathlib.Path)
    lr.add_argument("run_key")
    lr.add_argument("--staging", type=pathlib.Path, default=pathlib.Path("staging"))
    lr.add_argument("--load", type=int, default=None, help="the run's L when its run ledger records none")
    lr.add_argument("--costs", type=pathlib.Path, default=COSTS)
    fl = sub.add_parser("fold-loads", help="add the load records of retrieved runs to the cost record")
    fl.add_argument("run_keys", nargs="+")
    fl.add_argument("--staging", type=pathlib.Path, default=pathlib.Path("staging"))
    fl.add_argument("--costs", type=pathlib.Path, default=COSTS)
    fe = sub.add_parser("fetch", help="mirror a measurement run's ledgers, calibration records and job logs")
    fe.add_argument("campaign", type=pathlib.Path)
    fe.add_argument("--commit", required=True)
    fe.add_argument("--staging", type=pathlib.Path, default=pathlib.Path("staging"))
    bu = sub.add_parser("build", help="write the cost record from a fetched measurement run")
    bu.add_argument("campaign", type=pathlib.Path, nargs="+", help="every campaign file of the measurement run")
    bu.add_argument("--commit", required=True)
    bu.add_argument("--reference", type=pathlib.Path, required=True, help="the 2026-11-17 times JSON")
    bu.add_argument("--staging", type=pathlib.Path, default=pathlib.Path("staging"))
    bu.add_argument("--load", type=int, default=None, help="the run's L when its run ledgers record none")
    bu.add_argument("--costs", type=pathlib.Path, default=COSTS)
    bu.add_argument("--shares", type=pathlib.Path, default=None, help="the 2026-11-17 trial shares JSON")
    rf = sub.add_parser("reference", help="the 2026-11-17 unit times and trial shares (read-only HF reads)")
    rf.add_argument("--bucket", default="karstenskyt/hf-refit-scratch")
    rf.add_argument("--campaign", default="tf46_refit")
    rf.add_argument("--commit", default="3ec4b79adea4c5b0c4135ddb2df412f45399c08c")
    rf.add_argument("--staging", type=pathlib.Path, required=True, help="where the unit ledgers are mirrored")
    rf.add_argument("--times", type=pathlib.Path, required=True, help="the times JSON to write")
    rf.add_argument("--shares", type=pathlib.Path, required=True, help="the trial shares JSON to write")
    args = ap.parse_args(argv)
    if args.cmd == "reference":
        from huggingface_hub import HfApi

        prefix = f"{args.campaign}-{args.commit[:7]}"
        times, shares = reference_of(
            HfApi(), bucket=args.bucket, campaign=args.campaign, commit=args.commit, prefix=prefix, staging=args.staging
        )
        args.times.write_text(json.dumps(times, sort_keys=True), encoding="utf-8")
        args.shares.write_text(json.dumps(shares, sort_keys=True), encoding="utf-8")
        print(f"wrote {args.times} and {args.shares}")
        return 0
    if args.cmd == "fetch":
        from huggingface_hub import HfApi

        for d in fetch_run(args.campaign, args.staging, commit=args.commit, api=HfApi()):
            print(d)
        return 0
    costs = load_costs(args.costs)
    if args.cmd == "build":
        from scripts.hf_jobs.measure_plan import read_times

        times = read_times(args.reference)
        shares = json.loads(args.shares.read_text(encoding="utf-8")) if args.shares else None
        built = build_from_run(
            args.campaign, args.staging, times, commit=args.commit, load=args.load, existing=costs, shares=shares
        )
        args.costs.write_text(dump_costs(built), encoding="utf-8")
        print(f"wrote {args.costs}: {len(built.stages)} stages")
        return 0
    if args.cmd == "load-record":
        job = _job_of_run_key(args.campaign, args.run_key)
        rec = load_record_of(args.staging / args.run_key, costs, run_key=args.run_key, job=job, load=args.load)
        print(write_load_record(args.staging, rec))
        return 0
    records = []
    for rk in args.run_keys:
        raw = json.loads((args.staging / f"{rk}.load.json").read_text(encoding="utf-8"))
        records.append(LoadRecord(**raw))
    args.costs.write_text(dump_costs(fold_loads(costs, records)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
