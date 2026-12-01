"""The calibration unit (refit 4.144.0, spec section 8 b): a fixed piece of work that measures how fast a job's box
runs, so a measurement job's unit times can be compared with the times of 2026-11-17.

The work is the reference job of `calibration.toml`: the 19 units of one xShot extract job of the run of 2026-11-17,
run by the code of the pinned commit (never the new code) on 8 workers. Its wall time over the reference job's 288 s
is the box's host ratio. A measurement job runs it at its start and at its end (`executor.run_measured`), and the two
readings decide whether the job's times are used, the job is repeated, or the owner gets a report
(`calibration_verdict`).
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence

#: The pin of the calibration work (the reference run, its job, the 19 units, the pinned commit and dataset).
CALIBRATION_TOML = pathlib.Path(__file__).resolve().with_name("calibration.toml")
#: The public repository the pinned commit is fetched from (the commit is on `main`).
REPO_URL = "https://github.com/karsten-s-nielsen/silly-kicks.git"
#: The name under which the staged copy of the 19 units is given to the old code (any name its lock does not hold: it
#: then reads the directory; see `run_calibration`).
STAGED_NAME = "calibration"
#: Two readings of one job further apart than this ratio repeat the job (Review Focus 5).
SPREAD_LIMIT = 1.25
#: Wide pairs of readings allowed before the owner gets a report (the first and two repeats).
MAX_WIDE = 3

_JOB_LINE = re.compile(r"^\[job\] (\d+)/(\d+) done, (\d+) failed, exit (\d+), ([0-9.]+) s$", re.MULTILINE)


@dataclasses.dataclass(frozen=True)
class CalibrationPin:
    commit: str
    reference_run: str
    reference_job: str
    job: str
    stage: str
    units: tuple[str, ...]
    workers: int
    dataset: str
    revision: str
    reference_s: float


@dataclasses.dataclass(frozen=True)
class CalibrationReading:
    """One run of the calibration work: its executor wall time and the host ratio (wall time / reference time)."""

    wall_s: float
    host_ratio: float


@dataclasses.dataclass(frozen=True)
class Verdict:
    """What a job's calibration readings decide: ``use`` (``ratio`` is the job's host ratio), ``repeat`` the job, or
    ``report`` to the owner (``readings`` are the three wide pairs; the stage gets no cost entry)."""

    action: str
    ratio: float | None = None
    readings: tuple[tuple[float, float], ...] = ()


def load_pin(path: pathlib.Path = CALIBRATION_TOML) -> CalibrationPin:
    """The pin, every key required."""
    from scripts._toml import load_toml

    raw = load_toml(path)
    missing = [f.name for f in dataclasses.fields(CalibrationPin) if f.name not in raw]
    if missing:
        raise ValueError(f"{path}: the calibration pin lacks {missing}")
    return CalibrationPin(
        commit=str(raw["commit"]),
        reference_run=str(raw["reference_run"]),
        reference_job=str(raw["reference_job"]),
        job=str(raw["job"]),
        stage=str(raw["stage"]),
        units=tuple(str(u) for u in raw["units"]),
        workers=int(raw["workers"]),
        dataset=str(raw["dataset"]),
        revision=str(raw["revision"]),
        reference_s=float(raw["reference_s"]),
    )


def parse_job_seconds(output: str) -> float:
    """The wall time of the old executor's job line (``[job] 19/19 done, 0 failed, exit 0, 288 s``); a run with a
    failed unit or a nonzero exit is refused (its time does not measure the box)."""
    hits = _JOB_LINE.findall(output)
    if not hits:
        raise ValueError("the calibration run printed no job line")
    done, total, failed, code, seconds = hits[-1]
    if int(failed) or int(code) or done != total:
        raise ValueError(
            f"the calibration run did not finish cleanly: {done}/{total} done, {failed} failed, exit {code}"
        )
    return float(seconds)


def _git(args: Sequence[str], cwd: pathlib.Path | None = None) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)  # noqa: S603, S607


def _run(argv: Sequence[str], *, cwd: pathlib.Path, env: Mapping[str, str]) -> str:
    done = subprocess.run(list(argv), cwd=cwd, env=dict(env), check=False, capture_output=True, text=True)  # noqa: S603
    return done.stdout + done.stderr


def _stage_inputs(pin: CalibrationPin, source_root: pathlib.Path, target: pathlib.Path) -> None:
    """Copy the pin's units (the shard and the actions of each) and the dataset metadata from the mounted dataset to
    ``target``, every file read whole through the dataset read gate."""
    from scripts._driver_sources import DATASET_METADATA, read_dataset_bytes

    gens = sorted(p.name for p in (source_root / "shards").iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(gens) != 1:
        raise ValueError(f"{source_root}: expected ONE shards/<generation>/ directory, found {gens}")
    shards, actions = target / "shards" / gens[0], target / "_actions"
    shards.mkdir(parents=True)
    actions.mkdir()
    for stem in pin.units:
        (shards / f"{stem}.parquet").write_bytes(
            read_dataset_bytes(source_root / "shards" / gens[0] / f"{stem}.parquet")
        )
        src = source_root / "_actions" / f"{stem}.parquet"
        if src.exists():
            (actions / f"{stem}.parquet").write_bytes(read_dataset_bytes(src))
    for name in DATASET_METADATA:
        if (source_root / name).exists():
            (target / name).write_bytes(read_dataset_bytes(source_root / name))


def run_calibration(
    work_dir: pathlib.Path,
    *,
    source_root: pathlib.Path,
    pin: CalibrationPin | None = None,
    git: Callable[..., None] = _git,
    run: Callable[..., str] = _run,
) -> CalibrationReading:
    """One run of the calibration work in ``work_dir``.

    The pinned commit is checked out into ``work_dir/calib``: its xShot extract code equals the reference run's, and
    the new code is never used. The pin's units are copied from ``source_root`` (the mounted dataset at the pinned
    revision) through the read gate into ``work_dir/data``. The old code then runs the extract stage on them with the
    pin's workers, from its checkout (``python -m`` puts the checkout first on ``sys.path``), with
    ``SILLY_KICKS_IN_HF_JOB`` unset: the staged copy is in no lock, so the old code reads its directory. Returns the
    wall time of its job line and the host ratio over the reference time."""
    pin = pin or load_pin()
    checkout, data_root, store = work_dir / "calib", work_dir / "data", work_dir / "store"
    for path in (checkout, data_root, store):
        if path.exists():
            shutil.rmtree(path)
    work_dir.mkdir(parents=True, exist_ok=True)
    # the pinned commit alone, at depth 1: never a clone of the whole history per reading
    git(["init", "--quiet", str(checkout)])
    git(["fetch", "--depth", "1", REPO_URL, pin.commit], cwd=checkout)
    git(["checkout", pin.commit], cwd=checkout)
    _stage_inputs(pin, source_root, data_root / STAGED_NAME)
    store.mkdir()
    argv = [
        sys.executable, "-m", f"scripts.train_{pin.job}",
        "--stages", pin.stage,
        "--store", str(store),
        "--data-root", str(data_root),
        "--dataset", STAGED_NAME,
        "--arms-json", json.dumps({"arms": {}, "ship_order": []}),  # required; the extract stage never reads it
        "--workers", str(pin.workers),
    ]  # fmt: skip
    env = {k: v for k, v in os.environ.items() if k not in ("SILLY_KICKS_IN_HF_JOB", "PYTHONPATH")}
    seconds = parse_job_seconds(run(argv, cwd=checkout, env=env))
    return CalibrationReading(wall_s=seconds, host_ratio=seconds / pin.reference_s)


def host_ratio(start: CalibrationReading, end: CalibrationReading) -> float:
    """A job's host ratio: the mean of its start and end readings."""
    return (start.host_ratio + end.host_ratio) / 2.0


def calibration_verdict(pairs: Sequence[tuple[float, float]]) -> Verdict:
    """The decision over a job's attempts, each a ``(start, end)`` pair of host ratios, in order. The last pair within
    ``SPREAD_LIMIT`` of each other is used (their mean); a wider last pair repeats the job, up to ``MAX_WIDE`` wide
    pairs; the ``MAX_WIDE``-th is a report to the owner with the wide pairs, and the stage gets no entry."""
    last = pairs[-1]
    if max(last) / min(last) <= SPREAD_LIMIT:
        return Verdict("use", ratio=(last[0] + last[1]) / 2.0)
    wide = tuple(p for p in pairs if max(p) / min(p) > SPREAD_LIMIT)
    if len(wide) >= MAX_WIDE:
        return Verdict("report", readings=wide[-MAX_WIDE:])
    return Verdict("repeat")
