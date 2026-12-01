"""The measurement plan (refit 4.144.0, spec 8 b; owner rulings 106 and 107).

The measurement run measures each pipeline instance up to its stop stage: the stages before the stop stage run in
full, the stop stage runs chosen units in ONE packed job (`chosen_units`), and no stage after it runs. A stage after
the stop stage borrows the 3 ratios of the stop stage (owner ruling 107). `coverage` reads a measurement campaign and
returns the (job, stage) pairs it measures and the pairs that borrow; `costs_build` builds the cost record from both.

The stop stage of a pipeline is its last heavy stage (`stop_stage`): an `ItemStage` (one unit per item) or an
inner-parallel stage (a study or an HPO); a pipeline without one runs in full.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import pathlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

#: The units of an item stage that a measurement job runs: the campaigns' job size (`Campaign.units_per_job`), so the
#: measured units run with the planned number of units on the box (spec 8 b).
ITEM_PACK = 20
#: The units of an inner-parallel stage that a measurement job runs: two full rounds of a pool of the default packing
#: (`scripts._stages.DEFAULT_PACKING` = 2), so the box holds the planned load from the first unit to the last.
INNER_PACK = 4
#: A measurement job's work at the reference speed (spec 8 b: "at most about 1 h, so two readings span it").
MEASURE_JOB_S = 3600.0
#: The hand-limit rule of spec 8 h: the job's work x the worst ratio / the margin, with the default limit as the floor.
LIMIT_RATIO, LIMIT_MARGIN, LIMIT_FLOOR_S = 4.87, 0.6, 7200
#: The units an item stage's job runs at once: the job's workers (`driver.decide`, W = 8).
ITEM_SLOTS = 8
#: The measurement HPO's trials (owner ruling 113): one trial, so the job ends by itself (no cancel).
HPO_MEASURE_ARGS = ("--hpo-trials", "1")


@dataclasses.dataclass(frozen=True)
class StageInfo:
    """A pipeline stage as the plan sees it: its name and whether it is heavy (an item or inner-parallel stage)."""

    name: str
    heavy: bool
    inner: bool = False
    #: The stage's own declared limit (`Stage.timeout_s`); a hand limit never lowers it (owner ruling 113).
    timeout_s: int | None = None


def pipeline_stages(job: str) -> tuple[StageInfo, ...]:
    """The stages of ``job``'s pipeline (the registry's module ``PIPELINE``), in DAG order."""
    from scripts._stages import ItemStage
    from scripts.hf_jobs.registry import DriverSpec, spec_for

    spec = spec_for(job)
    module = spec.module if isinstance(spec, DriverSpec) else (spec.pipeline or spec.module)
    pipeline = importlib.import_module(module).PIPELINE
    return tuple(
        StageInfo(
            st.name,
            isinstance(st, ItemStage) or bool(st.inner_parallel),
            bool(st.inner_parallel),
            getattr(st, "timeout_s", None),
        )
        for st in pipeline.stages
    )


def stop_stage(stages: Sequence[StageInfo]) -> str | None:
    """The last heavy stage, or None for a pipeline without one (it runs in full)."""
    heavy = [s.name for s in stages if s.heavy]
    return heavy[-1] if heavy else None


def read_times(path: pathlib.Path) -> dict:
    """The 2026-11-17 times JSON: the committed ``.json.gz`` (`tests/fixtures/ref1117_times.json.gz`) or a plain
    file."""
    import gzip

    raw = pathlib.Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def job_slots(stage: StageInfo) -> int:
    """The units one job of ``stage`` runs at once: the inner-parallel packing, else the job's workers."""
    from scripts._stages import DEFAULT_PACKING

    return DEFAULT_PACKING if stage.inner else ITEM_SLOTS


def hand_limit(work_s: float) -> int:
    """Spec 8 h: a declared job's limit = its work at the reference speed x 4.87 / 0.6, at least 7,200 s."""
    import math

    return max(LIMIT_FLOOR_S, math.ceil(work_s * LIMIT_RATIO / LIMIT_MARGIN))


def stage_sizes(
    times: Mapping[str, float], stage: StageInfo, *, chosen: Sequence[str] = (), max_shards: int
) -> tuple[int, int]:
    """``(units per job, hand limit)`` of one stage of a measurement instance (owner ruling 114). The chosen units of a
    stop stage run in ONE job; a stage run in full takes the most units per job whose every job, chunked as the driver
    chunks it (`driver._contiguous`), holds at most `MEASURE_JOB_S` of work on its slots (one unit per job at least).
    The limit covers the largest such job by `hand_limit`."""
    from scripts.hf_jobs.costs import job_load
    from scripts.hf_jobs.driver import _contiguous, _nshards

    slots = job_slots(stage)
    floor = int(stage.timeout_s or 0)  # the stage's own declared limit stays (the HPO's 59,293 s; ruling 113)
    if chosen:
        return len(chosen), max(floor, hand_limit(job_load([times[k] for k in chosen], slots)))
    keys = sorted(times)

    def loads(upj: int) -> list[float]:
        return [
            job_load([times[k] for k in ch], slots) for ch in _contiguous(keys, _nshards(len(keys), upj, max_shards))
        ]

    upj = next((u for u in range(len(keys), 0, -1) if max(loads(u)) <= MEASURE_JOB_S), 1)
    return upj, max(floor, hand_limit(max(loads(upj))))


def pack_size(stage: StageInfo) -> int:
    """The units of ``stage`` one measurement job runs (`ITEM_PACK` or `INNER_PACK`)."""
    return INNER_PACK if stage.inner else ITEM_PACK


def chosen_units(times: Mapping[str, float], pack: int) -> tuple[str, ...]:
    """The units a measurement job runs, in time order (spec 8 b): the shortest, the median and the longest unit of the
    reference day, then fillers spread evenly over the time order up to ``pack`` units; every unit of a stage that
    has at most ``pack``. Ties order by key."""
    order = sorted(times, key=lambda k: (times[k], k))
    n = len(order)
    if n <= max(pack, 3):
        return tuple(order)
    picks = [0, (n - 1) // 2, n - 1]
    for i in range(pack):
        pos = round(i * (n - 1) / (pack - 1)) if pack > 1 else 0
        if len(picks) < pack and pos not in picks:
            picks.append(pos)
    middle = (n - 1) // 2
    for pos in sorted(range(n), key=lambda p: (abs(p - middle), p)):
        if len(picks) >= pack:
            break
        if pos not in picks:
            picks.append(pos)
    return tuple(order[p] for p in sorted(picks))


def coverage(campaign: Any) -> tuple[frozenset[tuple[str, str]], dict[tuple[str, str], str]]:
    """``(measured, borrow)`` of a measurement campaign: each (job, stage) a job runs (up to its ``stop_after``, or
    every stage), and each (job, stage) after a stop stage that no job runs, mapped to the stop stage whose ratios it
    takes (owner ruling 107)."""
    measured: set[tuple[str, str]] = set()
    borrow: dict[tuple[str, str], str] = {}
    for j in campaign.jobs:
        names = [s.name for s in pipeline_stages(j.job)]
        stop = j.stop_after or names[-1]
        if stop not in names:
            raise ValueError(f"job {j.name or j.job!r}: stop stage {stop!r} is not a stage of its pipeline {names}")
        cut = names.index(stop) + 1
        measured.update((j.job, s) for s in names[:cut])
        for s in names[cut:]:
            borrow.setdefault((j.job, s), stop)
    return frozenset(measured), {k: v for k, v in sorted(borrow.items()) if k not in measured}


# ---------------------------------------------------------------------------------------------- the campaign file
#: The campaigns whose stages the measurement run covers job by job (spec 8 b), in the order their jobs are read.
SOURCES = ("tf46_refit", "cycle1", "tf46_attribution")
#: The campaigns whose jobs run on one shard (spec 8 b): the moved pipelines and the data tests.
ONE_SHARD_SOURCES = (
    "move_a1", "move_a2", "move_a3", "move_b", "move_c", "move_d", "move_e", "move_f", "move_g", "data_tests",
)  # fmt: skip
#: The xG job that runs first, on one shard; the others read its artifact.
XG_FIRST = ("xg_research", "xg")
#: Owner ruling 108: these jobs run every stage (their late stages have no 2026-11-17 time to borrow).
FULL_RUN = frozenset({"xshot_occurrence", "win_probability"})
#: The job fields a measurement job keeps from its source job. Its name, `control`, `mode` and `detection_off`
#: belong to the source run, not to a measurement.
_KEPT = ("job", "tier", "dataset", "probe_dataset", "pool_dataset", "arms", "image", "args", "mounts")
_CAMPAIGN_DIR = pathlib.Path(__file__).resolve().with_name("campaigns")
MEASURE_FILE = _CAMPAIGN_DIR / "tf46_refit_measure.toml"


def _raw(name: str) -> dict:
    from scripts._toml import load_toml

    return load_toml(_CAMPAIGN_DIR / f"{name}.toml")


def _kept(j: Mapping[str, Any]) -> dict:
    return {k: j[k] for k in _KEPT if k in j}


def measure_jobs(reference: Mapping[str, Any], *, sources: Sequence[str] = SOURCES, max_shards: int = 12) -> list[dict]:
    """The measured jobs: one instance per job of ``sources`` (its first job without `detection_off`, the variant
    ``default`` where it has one). It stops after its last heavy stage, which runs the chosen units of the 2026-11-17
    times ``reference`` (``{job: {tier: {variant: {stage: {key: seconds}}}}}``). A job of `FULL_RUN`, and a job whose
    stop stage has no 2026-11-17 time, runs every stage. A borrowing stage without a 2026-11-17 time is refused."""
    out: list[dict] = []
    seen: set[str] = set()
    for name in sources:
        for j in _raw(name).get("jobs", []):
            if j["job"] in seen or j.get("detection_off"):
                continue
            seen.add(j["job"])
            variant = "default" if "default" in j["variants"] else j["variants"][0]
            entry: dict[str, Any] = {**_kept(j), "variants": [variant], "name": f"measure_{j['job']}_{j['tier']}"}
            stages = pipeline_stages(j["job"])
            stop = None if j["job"] in FULL_RUN else stop_stage(stages)
            have = reference.get(j["job"], {}).get(j["tier"], {}).get(variant, {})
            chosen: tuple[str, ...] = ()
            if stop is not None and have.get(stop):
                names = [s.name for s in stages]
                lacking = [s for s in names[names.index(stop) + 1 :] if not have.get(s)]
                if lacking:
                    raise ValueError(f"{j['job']}: stage(s) {lacking} after {stop!r} have no 2026-11-17 time to borrow")
                info = next(s for s in stages if s.name == stop)
                chosen = chosen_units(have[stop], pack_size(info))
                entry["stop_after"] = stop
                entry["measure"] = {stop: list(chosen)}
                if stop == "hpo":  # owner ruling 113: one trial, and the job ends by itself
                    entry["measure_args"] = list(HPO_MEASURE_ARGS)
            names = [s.name for s in stages]
            last = names.index(entry["stop_after"]) if "stop_after" in entry else len(names) - 1
            upj: dict[str, int] = {}
            limits: dict[str, int] = {}
            counts: dict[str, int] = {}
            other: dict[str, int] = {}
            for s in stages[: last + 1]:  # every stage it runs: its 2026-11-17 count (owner rulings 124, 125)
                if s.name == entry.get("stop_after") and chosen:
                    counts[s.name] = len(chosen)
                elif have.get(s.name):
                    counts[s.name] = len(have[s.name])
                else:
                    elsewhere = [
                        len(st[s.name])
                        for vs in reference.get(j["job"], {}).values()
                        for st in vs.values()
                        if st.get(s.name)
                    ]
                    if elsewhere:
                        other[s.name] = max(elsewhere)
            for s in stages[: last + 1]:  # the heavy stages this instance runs, by the 2026-11-17 times (ruling 114)
                if not (s.heavy and have.get(s.name)):
                    continue
                n, limit = stage_sizes(
                    have[s.name], s, chosen=chosen if s.name == entry.get("stop_after") else (), max_shards=max_shards
                )
                if s.name != entry.get("stop_after"):
                    upj[s.name] = n
                limits[s.name] = limit
            if upj:
                entry["units_per_job"] = upj
            if limits:
                entry["timeout_s"] = limits
            if counts:
                entry["units"] = counts  # the gate's estimate before a stage's units are known (owner ruling 124)
            if other:
                entry["units_other_tier"] = other  # counted on another tier or variant (owner ruling 125)
            out.append(entry)
    return out


def one_shard_jobs() -> list[dict]:
    """The jobs that run on one shard: every job of `ONE_SHARD_SOURCES` and the xG job that runs first, each with the
    variants its source declares, named after its source."""
    picked = [(n, j) for n in ONE_SHARD_SOURCES for j in _raw(n).get("jobs", [])]
    picked += [(XG_FIRST[0], j) for j in _raw(XG_FIRST[0]).get("jobs", []) if j["job"] == XG_FIRST[1]]
    out: list[dict] = []
    for source, j in picked:
        label = j.get("name") or f"{j['job']}_{j['tier']}"
        out.append(
            {**_kept(j), "variants": list(j["variants"]), "name": f"measure_{source}_{label}", "one_shard": True}
        )
    return out


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list | tuple):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    raise TypeError(f"no TOML form for {v!r}")


_HEADER = """\
# The measurement run of the 4.144.0 release refit (spec 8 b; owner rulings 106, 107 and 108). GENERATED by
#   python -m scripts.hf_jobs.measure_plan write <2026-11-17 times JSON>
# from the 2026-11-17 unit times (run tf46_refit-3ec4b79). Do not edit it by hand.
# - One instance per job of tf46_refit, cycle1 and tf46_attribution. The stages before its last heavy stage run in
#   full. That stage runs its chosen units (the shortest, median and longest of 2026-11-17, plus fillers to the
#   planned pack) in ONE job. No stage after it runs; those stages borrow its ratios (ruling 107). xShot and
#   win_probability run every stage (ruling 108).
# - Each moved pipeline, the data tests and train_xg run on one shard (every stage in ONE job). The cohort, the four
#   xT-GK entry points and validate_xg join with train_xg's artifact as their campaign input after it is retrieved.
# - Every job runs the calibration at its start and at its end (measurement = true). attempts = 1: nothing relaunches
#   by itself; a job whose two readings differ by more than 1.25x is measured again with `campaign <file> remeasure`
#   (owner ruling 115).
# - Each heavy stage's jobs hold about 1 h of 2026-11-17 work, and each has its hand limit (work x 4.87 / 0.6, at
#   least 7,200 s): [jobs.units_per_job] and [jobs.timeout_s] (spec 8 b, 8 h; owner ruling 114).
# - sizing = "declared" (spec 8 h): the run makes the cost record, so its jobs take their stages' hand limits.
# - The xsuccess HPO job is created with its declared limit (HF's acceptance of it) and runs one trial
#   (`--hpo-trials 1`, owner ruling 113), so it ends by itself: the HPO's cost is its 2026-11-17 time x that trial's
#   factor.
#   .venv-hfjobs/Scripts/python -m scripts.hf_jobs campaign scripts/hf_jobs/campaigns/tf46_refit_measure.toml <command>
"""
_HEAD_KEYS = (
    "units_per_job", "max_shards", "launch_batch", "backoff_max_s", "mount_fault_budget", "mount_cap",
    "storage_limit_bytes", "storage_headroom_bytes",
)  # fmt: skip


def _head_lines(name: str, header: str) -> list[str]:
    """The ``[campaign]`` table of a measurement campaign file (and its two sub-tables), under ``header``."""
    base = _raw("tf46_refit")["campaign"]
    caps: dict[str, int] = {}
    rss: dict[str, int] = {}
    for source in (*SOURCES, *ONE_SHARD_SOURCES, XG_FIRST[0]):
        c = _raw(source)["campaign"]
        for k, v in (c.get("mount_cap_by_dataset") or {}).items():
            caps[k] = min(int(v), caps.get(k, int(v)))
        for k, v in (c.get("peak_rss_by_stage") or {}).items():
            rss[k] = max(int(v), rss.get(k, int(v)))
    head: dict[str, Any] = {
        "name": name,
        "mode": "refit",
        "adopt": False,
        "measurement": True,
        "sizing": "declared",
        "records": "candidate",
        "bucket": base["bucket"],
        "concurrency_cap": base["concurrency_cap"],
        "attempts": 1,
        **{k: base[k] for k in _HEAD_KEYS if k in base},
    }
    lines = [header.rstrip("\n"), "", "[campaign]", *(f"{k} = {_value(v)}" for k, v in head.items())]
    for table, values in (("mount_cap_by_dataset", caps), ("peak_rss_by_stage", rss)):
        if values:
            lines += ["", f"[campaign.{table}]", *(f"{_value(k)} = {v}" for k, v in sorted(values.items()))]
    return lines


def _job_lines(jobs: Sequence[dict]) -> list[str]:
    lines: list[str] = []
    for job in jobs:
        job = dict(job)
        names = ("measure", "units_per_job", "timeout_s", "units", "units_other_tier")
        tables = {k: job.pop(k) for k in names if k in job}
        inputs = job.pop("campaign_inputs", [])
        lines += ["", "[[jobs]]", *(f"{k} = {_value(v)}" for k, v in job.items())]
        for name, values in tables.items():
            lines += [f"[jobs.{name}]", *(f"{k} = {_value(v)}" for k, v in values.items())]
        for inp in inputs:
            lines += ["[[jobs.campaign_inputs]]", *(f"{k} = {_value(v)}" for k, v in inp.items())]
    return lines


def render_campaign(reference: Mapping[str, Any]) -> str:
    """The text of `campaigns/tf46_refit_measure.toml`: `measure_jobs`, then `one_shard_jobs`."""
    lines = _head_lines("tf46_refit_measure", _HEADER)
    max_shards = int(_raw("tf46_refit")["campaign"]["max_shards"])
    lines += _job_lines([*measure_jobs(reference, max_shards=max_shards), *one_shard_jobs()])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the xG follow-on phases (owner ruling 121)
#: The xg_research jobs measured after train_xg, by phase: each phase reads the retrieved runs of the step before.
XG_PHASES: dict[int, tuple[str, ...]] = {
    1: ("xtgk_cohort_gradientsports", "xtgk_cohort_skillcorner"),
    2: (
        "validate_xtgk_v2_gradientsports",
        "validate_xtgk_v2_skillcorner",
        "xtgk_v2_keeper_discrimination_gradientsports",
        "xtgk_v2_keeper_discrimination_skillcorner",
        "xtgk_v2_kappa_sweep_gradientsports",
        "validate_xtgk_possession_value",
    ),
    3: ("validate_xg",),
}
#: The xG variants (`scripts.build_xtgk_cohort._XG_VARIANTS`) and a cohort run's files (`COHORT_FILES`).
XG_VARIANTS = ("geometric", "shot_context")
COHORT_FILES = ("cohort.parquet", "manifest.json")
_XG_HEADER = """\
# A follow-on phase of the measurement run's library xG pipelines (refit spec 8 b; owner ruling 121). GENERATED by
#   python -m scripts.hf_jobs.measure_plan write-xg --phase {n} --staging <retrieved runs> --commit <commit>
# from the retrieved runs of the step before. Do not edit it by hand. Phase 1: the two xT-GK cohorts (from the
# measured train_xg) and xg_reproduce's fit; phase 2: the xT-GK entry points (from the phase-1 cohorts); phase 3:
# validate_xg (the measured train_xg against the phase-1 reproduction). Each job runs on one shard and calibrates.
#   .venv-hfjobs/Scripts/python -m scripts.hf_jobs campaign <this file> <command>
"""


def xg_phase_name(n: int) -> str:
    return f"tf46_refit_measure_xg{n}"


def xg_run_keys(commit: str) -> dict[str, str]:
    """The run keys the phases read: the measured train_xg (``fit``), the phase-1 reproduction (``repro``) and the
    phase-1 cohorts (``cohort``; both providers share it, each in its own folder)."""
    from types import SimpleNamespace

    from scripts.hf_jobs.campaign import run_key

    repro_tier = next(j["tier"] for j in _raw("xg_reproduce").get("jobs", []))
    return {
        "fit": run_key(SimpleNamespace(name="tf46_refit_measure"), commit, "xg", "owner"),  # type: ignore[arg-type]
        "repro": run_key(SimpleNamespace(name=xg_phase_name(1)), commit, "xg", repro_tier),  # type: ignore[arg-type]
        "cohort": run_key(SimpleNamespace(name=xg_phase_name(1)), commit, "xtgk_cohort", "owner"),  # type: ignore[arg-type]
    }


def _inputs(staging: pathlib.Path, run_key: str, keep: Callable[[pathlib.PurePosixPath], bool]) -> list[dict]:
    """The campaign inputs of the retrieved files of ``run_key`` under ``staging`` that ``keep`` selects."""
    import hashlib

    root = pathlib.Path(staging) / run_key
    out = []
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        rel = pathlib.PurePosixPath(p.relative_to(root).as_posix())
        if keep(rel):
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            out.append({"bucket": _raw("tf46_refit")["campaign"]["bucket"], "run_key": run_key, "path": str(rel),
                        "sha256": sha})  # fmt: skip
    return out


def _require(inputs: list[dict], names: Sequence[str], what: str) -> None:
    have = {pathlib.PurePosixPath(i["path"]).parent.name + "/" + pathlib.PurePosixPath(i["path"]).name for i in inputs}
    have |= {pathlib.PurePosixPath(i["path"]).name for i in inputs}
    missing = [n for n in names if n not in have]
    if missing:
        raise ValueError(f"{what}: the retrieved run holds no {missing}")


def _fit_inputs(staging: pathlib.Path, run_key: str, variants: Sequence[str]) -> list[dict]:
    """The train_xg run's metrics.json and each variant's model files (`build_xtgk_cohort`, `validate_xg`)."""

    def keep(rel: pathlib.PurePosixPath) -> bool:
        top = rel.name == "metrics.json" and rel.parent.name not in XG_VARIANTS
        return top or (rel.parent.name in variants and rel.name in ("model.json", "SHA256SUMS", "booster.json"))

    got = _inputs(staging, run_key, keep)
    _require(got, ["metrics.json", *(f"{v}/{n}" for v in variants for n in ("model.json", "SHA256SUMS"))], run_key)
    return got


def _cohort_inputs(staging: pathlib.Path, run_key: str, provider: str) -> list[dict]:
    """The cohort run folder of ``provider`` (its manifest names it): `COHORT_FILES`."""
    root = pathlib.Path(staging) / run_key
    for manifest in sorted(root.rglob("manifest.json")):
        if json.loads(manifest.read_text(encoding="utf-8")).get("provider") == provider:
            folder = pathlib.PurePosixPath(manifest.parent.relative_to(root).as_posix())
            got = _inputs(
                staging, run_key, lambda rel, folder=folder: rel.parent == folder and rel.name in COHORT_FILES
            )
            _require(got, COHORT_FILES, f"{run_key} ({provider})")
            return got
    raise ValueError(f"{run_key}: no retrieved cohort of provider {provider!r}")


def xg_phase_jobs(n: int, staging: pathlib.Path, *, commit: str) -> list[dict]:
    """The jobs of xG follow-on phase ``n``, each on one shard with its campaign inputs from ``staging``."""
    rk = xg_run_keys(commit)
    research = {j.get("name"): j for j in _raw("xg_research").get("jobs", [])}
    out: list[dict] = []
    for name in XG_PHASES[n]:
        j = research[name]
        entry: dict[str, Any] = {**_kept(j), "variants": list(j["variants"]), "name": f"measure_xg_research_{name}",
                                 "one_shard": True}  # fmt: skip
        if j["job"] == "xtgk_cohort":
            entry["campaign_inputs"] = _fit_inputs(staging, rk["fit"], ("geometric",))
        elif j["job"] == "validate_xg":
            fit = _fit_inputs(staging, rk["fit"], XG_VARIANTS)
            repro = _inputs(staging, rk["repro"], lambda rel: rel.name == "metrics.json")
            _require(repro, ["metrics.json"], rk["repro"])
            entry["campaign_inputs"] = [*fit, *repro]
            entry["args"] = [*j.get("args", []), "--fit-run", rk["fit"], "--reproduction-run", rk["repro"]]
        else:
            providers = list(j["variants"]) if j["variants"] != ["default"] else ["gradientsports", "skillcorner"]
            entry["campaign_inputs"] = [i for p in providers for i in _cohort_inputs(staging, rk["cohort"], p)]
        out.append(entry)
    if n == 1:  # validate_xg needs a second fit: xg_reproduce's (owner ruling 121)
        for j in _raw("xg_reproduce").get("jobs", []):
            out.append({**_kept(j), "variants": list(j["variants"]), "name": f"measure_xg_reproduce_{j['name']}",
                        "one_shard": True})  # fmt: skip
    return out


def render_xg_phase(n: int, staging: pathlib.Path, *, commit: str) -> str:
    """The text of `campaigns/tf46_refit_measure_xg<n>.toml` (owner ruling 121)."""
    lines = _head_lines(xg_phase_name(n), _XG_HEADER.format(n=n))
    lines += _job_lines(xg_phase_jobs(n, staging, commit=commit))
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m scripts.hf_jobs.measure_plan", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="write campaigns/tf46_refit_measure.toml from the 2026-11-17 times")
    w.add_argument(
        "reference", type=pathlib.Path, help="the 2026-11-17 times (job/tier/variant/stage/key): .json or .json.gz"
    )
    x = sub.add_parser("write-xg", help="write campaigns/tf46_refit_measure_xg<N>.toml from the retrieved runs")
    x.add_argument("--phase", type=int, choices=sorted(XG_PHASES), required=True)
    x.add_argument("--staging", type=pathlib.Path, required=True, help="the retrieved runs as <run key>/<path>")
    x.add_argument("--commit", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "write-xg":
        out = _CAMPAIGN_DIR / f"{xg_phase_name(args.phase)}.toml"
        out.write_text(render_xg_phase(args.phase, args.staging, commit=args.commit), encoding="utf-8", newline="\n")
        print(f"wrote {out}")
        return 0
    text = render_campaign(read_times(args.reference))
    MEASURE_FILE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {MEASURE_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
