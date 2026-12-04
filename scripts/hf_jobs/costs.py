"""The cost record of the campaign stages and the job sizes derived from it (refit spec 5.1, 5.4, 8).

``costs.toml`` holds, per ``"<job>/<stage>"``: ``ratios`` (the short, median and long limit ratios of the stage's
units), ``units`` (each unit's ``limit_s`` and ``central_s`` at the reference speed), ``profile`` (the share of the
work at each trial of a study or HPO stage), ``peak_rss_bytes``, ``packing`` (units run at once on one pool),
``host_ratio``, ``measured_by`` (the run key of the measurement) and ``borrowed_from`` (owner ruling 107: for a stage
the measurement run cannot reach, the stage of the same job whose 3 ratios it takes; empty for a measured stage).
``[meta]`` holds ``state`` (``format-only`` until the measurement run writes the entries, then ``measured``) and
``fuse_below_s``; ``[chain."<job>"]`` holds the central cost of a job's critical chain.

:func:`derive_sizing` replaces the hand-set job sizes: a job of a stage holds the most units, in sorted key order,
whose :func:`job_load` (the list-scheduling bound of their limit costs on ``packing`` slots), times the worst limit
ratio (spec 8 g), stays at or below ``margin`` x the stage's limit. A unit that alone passes the margin needs a longer
``timeout_s`` (spec 8 f: packing runs units side by side, it never shortens one): the stage is refused, never split
into one job per unit.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from collections.abc import Mapping, Sequence

#: The ratio of the limits of spec 8 g (the run of 2026-11-20 at load 25): the default worst slowdown.
WORST_RATIO = 4.87
#: The share of a job's limit its planned units may fill.
MARGIN = 0.6
COSTS = pathlib.Path(__file__).with_name("costs.toml")


class MissingCostError(KeyError):
    """The cost record has no entry for ``(job, stage)`` (or for one of its units)."""

    def __init__(self, job: str, stage: str, unit: str | None = None) -> None:
        self.job, self.stage, self.unit = job, stage, unit
        what = f"{job}/{stage}" + (f" unit {unit!r}" if unit is not None else "")
        super().__init__(f"no cost record for {what}")


@dataclasses.dataclass(frozen=True)
class UnitCost:
    limit_s: float
    central_s: float


@dataclasses.dataclass(frozen=True)
class StageCost:
    ratios: tuple[float, ...]
    units: Mapping[str, UnitCost]
    packing: int = 1
    profile: tuple[float, ...] = ()
    peak_rss_bytes: int | None = None
    host_ratio: float = 1.0
    measured_by: str = ""
    #: The stage of the same job whose ratios this stage takes (owner ruling 107); "" = measured itself.
    borrowed_from: str = ""
    #: The cost of a unit the record does not list (spec 8 b: a new unit, known only once its upstream ran): the
    #: measured cost of the stage's longest unit by input size. None: an unlisted unit is a `MissingCostError`.
    new_unit: UnitCost | None = None


@dataclasses.dataclass(frozen=True)
class LoadRecord:
    """A run's worst ratio at its load (spec 8 g): ``load`` is the lowest ``L`` of its launches,
    ``worst_ratio`` the highest median unit ratio of its jobs, ``highest_unit_ratio`` its highest single unit's."""

    source: str
    load: int
    worst_ratio: float
    highest_unit_ratio: float | None = None
    n_finished: int = 0
    n_unfinished: int = 0


@dataclasses.dataclass(frozen=True)
class Costs:
    state: str
    fuse_below_s: float
    stages: Mapping[tuple[str, str], StageCost]
    chains: Mapping[str, float]
    #: The ``[[load]]`` records, in the order they were added; an entry is never changed (spec 8 g).
    loads: tuple[LoadRecord, ...] = ()

    def stage(self, job: str, stage: str) -> StageCost:
        try:
            return self.stages[(job, stage)]
        except KeyError:
            raise MissingCostError(job, stage) from None

    def unit(self, job: str, stage: str, key: str) -> UnitCost:
        st = self.stage(job, stage)
        if key in st.units:
            return st.units[key]
        if st.new_unit is not None:
            return st.new_unit
        raise MissingCostError(job, stage, key)


@dataclasses.dataclass(frozen=True)
class Sizing:
    units_per_job: int
    n_jobs: int


def load_costs(path: pathlib.Path = COSTS) -> Costs:
    from scripts._toml import load_toml

    return parse_costs(load_toml(pathlib.Path(path)), where=str(path))


def costs_from_bytes(data: bytes, *, where: str) -> Costs:
    """The record from its bytes (refit spec 8 h: before commit 2 the launch reads it from the candidate store)."""
    from scripts._toml import loads_toml

    return parse_costs(loads_toml(data.decode("utf-8")), where=where)


def parse_costs(raw: Mapping, *, where: str) -> Costs:
    """The record of a parsed ``costs.toml``; ``where`` names its source in each error."""
    meta = raw.get("meta") or {}
    state = str(meta.get("state", "format-only"))
    if state not in ("format-only", "measured"):
        raise ValueError(f"{where}: [meta] state {state!r} is not format-only or measured")
    stages: dict[tuple[str, str], StageCost] = {}
    for name, rec in (raw.get("stage") or {}).items():
        job, _, stage = str(name).partition("/")
        if not stage:
            raise ValueError(f"{where}: stage {name!r} is not <job>/<stage>")
        units = {
            str(k): UnitCost(float(v["limit_s"]), float(v["central_s"])) for k, v in (rec.get("units") or {}).items()
        }
        stages[(job, stage)] = StageCost(
            ratios=tuple(float(r) for r in rec.get("ratios", ())),
            units=units,
            packing=int(rec.get("packing", 1)),
            profile=tuple(float(s) for s in rec.get("profile", ())),
            peak_rss_bytes=None if rec.get("peak_rss_bytes") is None else int(rec["peak_rss_bytes"]),
            host_ratio=float(rec.get("host_ratio", 1.0)),
            measured_by=str(rec.get("measured_by", "")),
            borrowed_from=str(rec.get("borrowed_from", "")),
            new_unit=(
                UnitCost(float(rec["new_unit"]["limit_s"]), float(rec["new_unit"]["central_s"]))
                if rec.get("new_unit")
                else None
            ),
        )
    if state == "format-only" and stages:
        raise ValueError(f"{where}: a format-only record holds no stage")
    chains = {str(k): float(v["central_s"]) for k, v in (raw.get("chain") or {}).items()}
    loads = tuple(
        LoadRecord(
            source=str(r["source"]),
            load=int(r["load"]),
            worst_ratio=float(r["worst_ratio"]),
            highest_unit_ratio=None if r.get("highest_unit_ratio") is None else float(r["highest_unit_ratio"]),
            n_finished=int(r.get("n_finished", 0)),
            n_unfinished=int(r.get("n_unfinished", 0)),
        )
        for r in (raw.get("load") or [])
    )
    return Costs(
        state=state, fuse_below_s=float(meta.get("fuse_below_s", 300)), stages=stages, chains=chains, loads=loads
    )


def job_load(limits: Sequence[float], packing: int) -> float:
    """The wall time bound of a job that runs units of ``limits`` seconds on ``packing`` slots: the longest unit when
    they all run at once, else Graham's list-scheduling bound ``sum / p + (1 - 1 / p) x max`` (in any order, a unit
    starts when a slot frees, so no job takes longer)."""
    if not limits:
        return 0.0
    p = max(1, int(packing))
    if len(limits) <= p:
        return float(max(limits))
    return float(sum(limits)) / p + (1.0 - 1.0 / p) * float(max(limits))


def derive_sizing(
    costs: Costs,
    job: str,
    stage: str,
    keys: Sequence[str],
    *,
    limit_s: int,
    worst_ratio: float = WORST_RATIO,
    margin: float = MARGIN,
) -> Sizing:
    """The units per job and the job count of ``keys`` of ``job/stage`` (spec 5.4, 8 f)."""
    st = costs.stage(job, stage)
    budget = margin * float(limit_s)
    ordered = sorted(keys)
    unit_s = [costs.unit(job, stage, k).limit_s for k in ordered]
    too_long = [k for k, x in zip(ordered, unit_s, strict=True) if x * worst_ratio > budget]
    if too_long:
        raise ValueError(
            f"{job}/{stage}: unit(s) {too_long[:3]} alone pass {margin} x the {limit_s} s limit at ratio "
            f"{worst_ratio}; set the stage's timeout_s"
        )
    if not keys:
        return Sizing(units_per_job=1, n_jobs=0)
    best = 1
    for k in range(1, len(unit_s) + 1):  # the most units whose every chunk, in sorted key order, fits the margin
        if all(job_load(unit_s[i : i + k], st.packing) * worst_ratio <= budget for i in range(0, len(unit_s), k)):
            best = k
        else:
            break
    return Sizing(units_per_job=best, n_jobs=math.ceil(len(keys) / best))
