"""Place one stage's units as W memory-capped worker processes (ADR-128, spec 5.2).

Reuses the DGX launcher model (2026-09-29 spec) rather than a `ProcessPoolExecutor`: a pool worker killed
by the OOM killer breaks the whole pool (`BrokenProcessPool`), while a capped SUBPROCESS dies alone and
its relaunch resumes from the persisted units (INV-3). Workers are capped by `_mem_cap` (a cgroup on the
DGX; inside an HF container, which has no systemd, the executor itself watches the largest single RSS in
each worker's process tree and kills one over its cap -- the ``rss`` backend; ``RLIMIT_AS`` capped
address space, not RSS, and failed every unit on real HF), started with `_thread_pin.deterministic_env`
(INV-2), sized by
`_resources.size_workers` over the cgroup's CPUs and RAM (a container's `os.cpu_count()` and
`/proc/meminfo` are the host's) and gated by `should_launch` backpressure.

Workers take keys from a JOB-LOCAL claim queue (O_EXCL claim files on local disk, never on the bucket
mount), so one slow unit never stalls a static partition. Across jobs the partition is static
(`_driver.shard_select`), so two jobs never run one unit.

A laptop, the DGX and an HF job run this same code (ruling 11): an HF job is only
`python -m <module> --stages S --shard I/N --workers W` inside the pinned image.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import json
import multiprocessing
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

GiB = 1024**3
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
#: Fallback RAM budget where neither /proc/meminfo nor psutil exists (a Windows dev box): the cpu-upgrade size.
_FALLBACK_RAM = 32 * GiB


class StageFailedError(RuntimeError):
    """A stage exceeded its failure tolerance, or a worker kept dying. ``report`` holds the stage's unit counts at
    the failure (set by ``LocalExecutor.run_stage``), so the job's ``[job]`` line counts the units (HFU spec 13.6)."""

    report: StageReport | None = None


@dataclasses.dataclass(frozen=True)
class ExecutorConfig:
    workers: int = 1
    inner_workers: int = 1
    #: Units of an inner_parallel stage run at once on its one pool (refit spec 5.1).
    packing: int = 1
    cap_bytes: int | None = None
    peak_rss_bytes: int | None = None
    headroom_bytes: int = 2 * GiB
    max_relaunch: int = 3
    poll_interval_s: float = 0.2
    profile_units: int | None = None
    mem_backend: str | None = None
    #: Also run units DEFERRED by a memory failure (the controller's W=1, whole-box escalation job).
    escalate: bool = False


@dataclasses.dataclass(frozen=True)
class StageReport:
    stage: str
    n_mine: int
    n_done: int
    n_excluded: int
    n_failed: int
    workers: int
    relaunched: int
    completion_order: tuple[str, ...]


def _inner_init(
    cap_bytes: int | None, backend: str, role: str, counter: Any
) -> None:  # pragma: no cover - pool children
    from scripts.hf_jobs.liveness import start_job_watch

    with counter.get_lock():  # a `multiprocessing.Value("i")` shared by the pool's children
        index = counter.value
        counter.value += 1
    start_job_watch(f"{role}{index}")  # in an HF job only (HFU spec §11.1): the child reports its own frame and stacks
    if backend == "rlimit" and cap_bytes:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (int(cap_bytes), int(cap_bytes)))  # type: ignore[attr-defined]


def _timed_call(fn: Callable[..., Any], args: tuple) -> tuple[Any, float]:
    """``(fn(*args), seconds)``: a task's run time measured where it runs (refit spec 8 b: the fold times of a
    packed stage). Module-level, so a spawn child unpickles it by reference."""
    t0 = time.perf_counter()
    value = fn(*args)
    return value, time.perf_counter() - t0


class InnerPool:
    """The pool an ``inner_parallel`` unit maps its inner keys over (spec 5.2: no pool inside a pool).

    Spawn context; children inherit the worker's deterministic environment, so each is single-threaded.
    ``map_keyed(fn, {inner_key: args})`` returns ``{inner_key: value}`` and records completion order;
    callers MUST combine with `_stages.ordered_values` (sorted inner keys), never completion order.
    ``fn`` must be a module-level function (pickled by reference).
    """

    def __init__(
        self, workers: int, *, cap_bytes: int | None = None, backend: str = "none", role: str = "pool"
    ) -> None:
        self.workers = max(1, int(workers))
        self._cap, self._backend, self._role = cap_bytes, backend, role
        self._ex: concurrent.futures.ProcessPoolExecutor | None = None
        self._log: list[str] = []
        self._seconds: list[tuple[str, float]] = []

    def _executor(self) -> concurrent.futures.ProcessPoolExecutor:
        if self._ex is None:
            spawn = multiprocessing.get_context("spawn")
            self._ex = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=spawn,
                initializer=_inner_init,
                # The counter gives each child its own liveness role (`w0.pool0`, `w0.pool1`, ...), so its own
                # deadline dump time (owner decision 2026-11-05, 3b).
                initargs=(self._cap, self._backend, self._role, spawn.Value("i", 0)),
            )
        return self._ex

    def map_keyed(
        self,
        fn: Callable[..., Any],
        items: Mapping[str, tuple],
        *,
        on_done: Callable[[str, Any], None] | None = None,
    ) -> dict[str, Any]:
        """``{key: fn(*items[key])}``; ``on_done(key, result)`` after each completion (a progress hook)."""
        out: dict[str, Any] = {}
        if self.workers == 1:
            for k in sorted(items):
                out[k], secs = _timed_call(fn, items[k])
                self._log.append(k)
                self._seconds.append((k, secs))
                if on_done is not None:
                    on_done(k, out[k])
            return out
        ex = self._executor()
        futures = {ex.submit(_timed_call, fn, args): k for k, args in items.items()}
        for fut in concurrent.futures.as_completed(futures):
            k = futures[fut]
            out[k], secs = fut.result()
            self._log.append(k)
            self._seconds.append((k, secs))
            if on_done is not None:
                on_done(k, out[k])
        return out

    def drain_log(self) -> list[str]:
        log, self._log = self._log, []
        return log

    def drain_seconds(self) -> list[tuple[str, float]]:
        """Each task's ``(inner key, run time)`` since the last drain, in completion order."""
        secs, self._seconds = self._seconds, []
        return secs

    def shutdown(self) -> None:
        if self._ex is not None:
            self._ex.shutdown(wait=True, cancel_futures=True)
            self._ex = None


def available_cpus(cpu_max: pathlib.Path = pathlib.Path("/sys/fs/cgroup/cpu.max")) -> int:
    """The CPUs this job may use: the cgroup v2 ``cpu.max`` quota over its period, else ``os.cpu_count()``."""
    fallback = os.cpu_count() or 1
    try:
        quota, period = cpu_max.read_text(encoding="utf-8").split()[:2]
    except (OSError, ValueError):
        return fallback
    if quota == "max":
        return fallback
    return max(1, int(quota) // int(period))


def _child_init(cap_bytes: int | None, backend: str, role: str) -> None:  # pragma: no cover - pool children
    from scripts.hf_jobs.liveness import start_job_watch

    start_job_watch(role)  # in an HF job only (HFU spec §11.1): the child reports its own frame and stacks
    if backend == "rlimit" and cap_bytes:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (int(cap_bytes), int(cap_bytes)))  # type: ignore[attr-defined]


class UnitAffinePool:
    """One job-wide pool of spawn children for an ``inner_parallel`` stage (refit spec 5.1).

    ``slots`` children, each a single-process executor (its own queue). A unit LEASES free children for its whole
    run (:meth:`lease`), so a child serves one unit at a time and its prepared-fold cache holds one unit's folds.
    Several units of a stage run at once on threads of the worker (:func:`run_packed`); the threads only submit and
    wait, all compute is in the children. Waiting units are served by ``priority`` (higher first), then in arrival
    order. ``slots == 1`` runs in-process, as :class:`InnerPool` does for one worker. Children inherit the worker's
    deterministic environment (single-threaded), so a packed run equals the serial run.
    """

    def __init__(
        self,
        slots: int,
        *,
        cap_bytes: int | None = None,
        backend: str = "none",
        role: str = "pool",
        priority: Callable[[str], int] | None = None,
    ) -> None:
        self.slots = max(1, int(slots))
        self._cap, self._backend, self._role = cap_bytes, backend, role
        self._priority = priority or (lambda _key: 0)
        self._children: dict[int, concurrent.futures.ProcessPoolExecutor] = {}
        self._free: list[int] = list(range(self.slots))
        self._waiting: list[tuple[int, int, str]] = []  # (-priority, arrival, unit): a heap
        self._arrival = 0
        self._cv = threading.Condition()
        #: ``(event, child, unit)`` for each lease and release, in order (the role log).
        self.log: list[tuple[str, int, str]] = []

    @property
    def n_waiting(self) -> int:
        with self._cv:
            return len(self._waiting)

    def lease(self, unit_key: str, want: int) -> UnitLease:
        """Block until this unit is the first waiter and a child is free; take at most ``want`` free children."""
        import heapq

        with self._cv:
            entry = (-int(self._priority(unit_key)), self._arrival, unit_key)
            self._arrival += 1
            heapq.heappush(self._waiting, entry)
            while not (self._free and self._waiting[0] == entry):
                self._cv.wait()
            heapq.heappop(self._waiting)
            take = self._free[: max(1, min(int(want), len(self._free)))]
            self._free = self._free[len(take) :]
            self.log.extend(("lease", c, unit_key) for c in take)
            self._cv.notify_all()  # the next waiter may take what is left
            return UnitLease(self, unit_key, tuple(take))

    def _release(self, unit_key: str, children: tuple[int, ...]) -> None:
        with self._cv:
            self.log.extend(("release", c, unit_key) for c in children)
            self._free = sorted([*self._free, *children])
            self._cv.notify_all()

    def _child(self, index: int) -> concurrent.futures.ProcessPoolExecutor:
        with self._cv:
            if index not in self._children:
                self._children[index] = concurrent.futures.ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_child_init,
                    initargs=(self._cap, self._backend, f"{self._role}{index}"),
                )
            return self._children[index]

    def shutdown(self) -> None:
        with self._cv:
            children, self._children = self._children, {}
        for ex in children.values():
            ex.shutdown(wait=True, cancel_futures=True)


class UnitLease:
    """The children one unit holds (:meth:`UnitAffinePool.lease`); the ``InnerPool`` contract for the unit."""

    def __init__(self, pool: UnitAffinePool, unit_key: str, children: tuple[int, ...]) -> None:
        self._pool, self.unit_key, self.children = pool, unit_key, children
        self._log: list[str] = []
        self._seconds: list[tuple[str, float]] = []
        self._released = False

    @property
    def workers(self) -> int:
        return len(self.children)

    def map_keyed(
        self,
        fn: Callable[..., Any],
        items: Mapping[str, tuple],
        *,
        on_done: Callable[[str, Any], None] | None = None,
    ) -> dict[str, Any]:
        """``{key: fn(*items[key])}`` over this lease's children, one task in flight per child; ``on_done(key,
        result)`` after each completion. Callers MUST combine with ``_stages.ordered_values`` (sorted keys)."""
        out: dict[str, Any] = {}
        if self._pool.slots == 1:
            for k in sorted(items):
                out[k], secs = _timed_call(fn, items[k])
                self._log.append(k)
                self._seconds.append((k, secs))
                if on_done is not None:
                    on_done(k, out[k])
            return out
        queue = sorted(items)
        running: dict[concurrent.futures.Future, tuple[str, int]] = {}

        def submit(child: int) -> None:
            k = queue.pop(0)
            running[self._pool._child(child).submit(_timed_call, fn, items[k])] = (k, child)

        for child in self.children[: len(queue)]:
            submit(child)
        while running:
            done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in sorted(done, key=lambda f: running[f][0]):
                k, child = running.pop(fut)
                out[k], secs = fut.result()
                self._log.append(k)
                self._seconds.append((k, secs))
                if on_done is not None:
                    on_done(k, out[k])
                if queue:
                    submit(child)
        return out

    def drain_log(self) -> list[str]:
        log, self._log = self._log, []
        return log

    def drain_seconds(self) -> list[tuple[str, float]]:
        """Each task's ``(inner key, run time)`` since the last drain, in completion order."""
        secs, self._seconds = self._seconds, []
        return secs

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._pool._release(self.unit_key, self.children)


def run_packed(
    keys: Sequence[str],
    run_one: Callable[[str, UnitLease], Any],
    pool: UnitAffinePool,
    *,
    packing: int,
    want: int,
    admit: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Run the units ``keys`` on ``packing`` threads (refit spec 5.1): each thread takes the next key that ``admit``
    accepts, leases up to ``want`` children for the unit's whole run, runs ``run_one(key, lease)`` and releases them.
    ``{key: result}`` for the units that ran; the first unit error is raised after every thread stops."""
    lock = threading.Lock()
    todo = list(keys)
    out: dict[str, Any] = {}
    errors: list[BaseException] = []

    def thread() -> None:
        while True:
            with lock:
                if errors or not todo:
                    return
                key = todo.pop(0)
            if admit is not None and not admit(key):
                continue
            lease = pool.lease(key, want)
            try:
                result = run_one(key, lease)
            except BaseException as exc:  # the worker reports it; the other threads stop taking units
                with lock:
                    errors.append(exc)
                return
            finally:
                lease.release()
            with lock:
                out[key] = result

    threads = [threading.Thread(target=thread, name=f"unit{i}") for i in range(max(1, int(packing)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return out


def _claim(claims: pathlib.Path, key: str, wid: str) -> bool:
    try:
        fd = os.open(claims / f"{key}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        fh.write(wid)
    return True


def _claims_of(claims: pathlib.Path, wid: str) -> list[str]:
    out = []
    for p in claims.glob("*.claim"):
        try:
            if p.read_text(encoding="ascii") == wid:
                out.append(p.name[: -len(".claim")])
        except OSError:
            continue
    return out


def _read_outcomes(outdir: pathlib.Path) -> list[dict]:
    rows: list[dict] = []
    for p in outdir.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return sorted(rows, key=lambda r: r["finished_ns"])


def _first_k_all_failed(st, rows: list[dict]) -> bool:
    """The systematic-bug rule: the first ``abort_first_k`` completed units (by finish time) all failed."""
    k = st.abort_first_k
    first = rows[:k]
    return k > 0 and len(first) == k and all(r["outcome"] == "failed" for r in first)


def _worker_should_stop(st, outdir: pathlib.Path, decided: dict) -> bool:
    """The worker-side mirror of `LocalExecutor._check_failure_rule` (the systematic first-k stop only;
    ``max_failures`` is a reduce-time rule, HFU spec §4.1).

    The parent checks the rule every poll interval; a worker whose units finish faster than one poll would
    otherwise run the whole slice before the parent can stop it. The worker checks before each claim and
    stops claiming (exit 0); the parent's check stays authoritative and raises. ``decided`` caches that
    the first-k window is full and not all failed, after which that rule can never fire again.
    """
    if decided.get("first_k"):
        return False
    rows = _read_outcomes(outdir)
    if _first_k_all_failed(st, rows):
        return True
    if len(rows) >= st.abort_first_k:
        decided["first_k"] = True
    return False


def _charge_death(wid: str, unit_kills: set[str], attempts: dict[str, int]) -> int:
    """Worker ``wid`` died: its deaths charged against ``max_relaunch``. A kill over the memory cap WITH
    its in-progress unit recorded (``unit_kills``) made progress -- the unit escalates -- so it is not
    charged (and is consumed); any other death is."""
    if wid in unit_kills:
        unit_kills.discard(wid)
    else:
        attempts[wid] = attempts.get(wid, 0) + 1
    return attempts.get(wid, 0)


def _terminate(procs: dict[str, subprocess.Popen]) -> None:
    for p in procs.values():
        if p.poll() is None:
            p.terminate()
    for p in procs.values():
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()


def _partial_report(ctx, st, keys: list[str]) -> StageReport:
    """The stage's unit counts from the store when it stops early."""
    from scripts._stages import unit_states

    final = unit_states(ctx, st, keys, verify=False)
    return StageReport(
        st.name,
        len(keys),
        sum(v == "done" for v in final.values()),
        sum(v == "excluded" for v in final.values()),
        sum(v == "failed" for v in final.values()),
        0,
        0,
        (),
    )


@contextlib.contextmanager
def _fileset_cache():
    """The stage owns the job-local FileSet cache (HFU spec 13.3): create it before the workers start, pass it to
    them in ``FILESET_CACHE_ENV``, remove it after the stage, when no worker is left. A nested or pre-set variable
    is kept as is (its owner removes it)."""
    from scripts._stages import FILESET_CACHE_ENV

    if os.environ.get(FILESET_CACHE_ENV):
        yield
        return
    root = tempfile.mkdtemp(prefix="sk-fileset-")
    os.environ[FILESET_CACHE_ENV] = root
    try:
        yield
    finally:
        os.environ.pop(FILESET_CACHE_ENV, None)
        shutil.rmtree(root, ignore_errors=True)


def run_measured(
    body: Callable[[], int], *, calibrate: Callable[[], Any], on_start: Callable[[Any], None] | None = None
) -> tuple[int, dict]:
    """A measurement job (refit spec 8 b): the calibration work once before ``body`` (the job's stages) and once after.
    ``on_start`` gets the start reading before ``body`` runs, so a job cancelled during its stages (the HPO, after its
    first trial) still leaves it. Returns ``body``'s exit code and the record of both readings: each reading, the job's
    host ratio (their mean) and the verdict of the pair (`calibrate.calibration_verdict`: a pair further apart than
    1.25x repeats the job)."""
    from scripts.hf_jobs.calibrate import calibration_verdict, host_ratio

    start = calibrate()
    if on_start is not None:
        on_start(start)
    rc = body()
    end = calibrate()
    verdict = calibration_verdict([(start.host_ratio, end.host_ratio)])
    record = {
        "start": dataclasses.asdict(start),
        "end": dataclasses.asdict(end),
        "host_ratio": host_ratio(start, end),
        "verdict": verdict.action,
    }
    return rc, record


class LocalExecutor:
    def __init__(self, cfg: ExecutorConfig, *, rss_of: Callable[[int], tuple[int, int] | None] | None = None) -> None:
        """``rss_of(pid)`` returns ``(pid, bytes)`` of the biggest single process in a worker's tree for
        the ``rss`` backend (default `_mem_cap.largest_rss`; a test injects one)."""
        self.cfg = cfg
        if rss_of is None:
            from scripts._mem_cap import largest_rss

            rss_of = largest_rss
        self._rss_of = rss_of

    def _cpus(self) -> int:
        from scripts._resources import available_cpus

        return available_cpus()

    def _ram(self) -> int:
        from scripts._resources import available_ram_bytes

        try:
            return available_ram_bytes()
        except RuntimeError:
            return _FALLBACK_RAM

    # ---- reduce ---------------------------------------------------------------------------------
    def try_reduce(self, ctx, name: str) -> bool:
        """Reduce ``name`` if every unit is done/excluded (failures within tolerance). Idempotent: two
        jobs that both see a complete stage write identical bytes atomically. Returns presence."""
        from scripts._stages import (
            deferred_memory_units,
            exceeds_tolerance,
            output_present,
            sorted_units,
            unit_states,
        )

        if output_present(ctx, name, verify=True):
            return True
        st = ctx.pipeline.stage(name)
        keys = sorted_units(ctx, st)
        states = unit_states(ctx, st, keys, verify=False)
        if any(v == "pending" for v in states.values()):
            return False
        if deferred_memory_units(ctx, st, keys):  # waiting for its escalation: a reduce would drop it
            return False
        if exceeds_tolerance(st.max_failures, sum(v == "failed" for v in states.values())):
            return False  # the reduce would refuse: no subprocess, and the run job exits 0 (HFU spec §4.1)
        self._subprocess(ctx, ["reduce", "--stage", name])
        return output_present(ctx, name, verify=True)

    def require_reduced(self, ctx, name: str) -> None:
        from scripts._stages import StageIncompleteError, sorted_units, unit_states

        if self.try_reduce(ctx, name):
            return
        st = ctx.pipeline.stage(name)
        states = unit_states(ctx, st, sorted_units(ctx, st), verify=False)
        n_pending = sum(v == "pending" for v in states.values())
        n_failed = sum(v == "failed" for v in states.values())
        raise StageIncompleteError(
            f"{ctx.pipeline.name}: upstream stage {name!r} is incomplete: {n_pending} pending, {n_failed} failed "
            f"(tolerance {st.max_failures})"
        )

    def _subprocess(self, ctx, args: list[str]) -> None:
        from scripts._stages import context_to_json
        from scripts._thread_pin import deterministic_env

        tmp = pathlib.Path(tempfile.mkdtemp(prefix="sk-reduce-"))
        try:
            (tmp / "ctx.json").write_text(context_to_json(ctx), encoding="utf-8")
            cmd = [sys.executable, "-m", "scripts.hf_jobs.executor", *args, "--ctx", str(tmp / "ctx.json")]
            rc = subprocess.run(cmd, env=deterministic_env(), cwd=REPO_ROOT, check=False).returncode  # noqa: S603
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if rc != 0:
            raise StageFailedError(f"{ctx.pipeline.name}: '{' '.join(args)}' failed (rc={rc})")

    # ---- units ----------------------------------------------------------------------------------
    def run_stage(
        self, ctx, name: str, *, shard: tuple[int, int] = (0, 1), keys: list[str] | None = None
    ) -> StageReport:
        """Run this job's slice of stage ``name``: the round-robin ``shard`` (default), or exactly ``keys``
        (a planner LPT part). Outputs never depend on the slice (INV-1); this is placement only."""
        from scripts._driver import shard_select
        from scripts._stages import deferred_memory_units, sorted_units

        st = ctx.pipeline.stage(name)
        for need in st.needs:
            self.require_reduced(ctx, need)
        units = sorted_units(ctx, st)
        if keys is not None:
            unknown = sorted(set(keys) - set(units))
            if unknown:
                raise ValueError(
                    f"{ctx.pipeline.name}/{name}: --shard-keys lists keys that are not units: {unknown[:5]}"
                )
            mine = sorted(set(keys))
        else:
            mine = shard_select(units, shard[0], shard[1])
        if not self.cfg.escalate:  # a deferred memory unit runs only in its escalation job (W=1, whole box)
            deferred = deferred_memory_units(ctx, st, mine)
            mine = [k for k in mine if k not in deferred]
        with _fileset_cache():
            if self.cfg.profile_units:
                return self._profile(ctx, st, mine)
            try:
                return self._run(ctx, st, mine, workers=self.cfg.workers, inner=self.cfg.inner_workers)
            except StageFailedError as exc:  # the systematic stop: keep the unit counts for the [job] line
                exc.report = _partial_report(ctx, st, mine)
                raise

    def _run(self, ctx, st, keys: list[str], *, workers: int, inner: int) -> StageReport:
        from scripts._resources import size_workers
        from scripts._stages import deferred_memory_units, unit_states

        states = unit_states(ctx, st, keys, verify=True)  # INV-3: a resume re-hashes before it skips
        pending = [k for k in keys if states[k] in ("pending", "failed")]
        relaunched, order, w = 0, (), 0
        if pending:
            w = 1 if st.inner_parallel else max(1, min(workers, len(pending)))
            if self.cfg.peak_rss_bytes and not st.inner_parallel:
                w = min(w, size_workers(self.cfg.peak_rss_bytes, self._ram(), self._cpus(), self.cfg.headroom_bytes))
            relaunched, order = self._dispatch(ctx, st, pending, w, inner if st.inner_parallel else 1)
        final = unit_states(ctx, st, keys, verify=False)
        deferred = deferred_memory_units(ctx, st, keys)  # waiting for escalation: not a stage failure yet
        n_failed = sum(v == "failed" and k not in deferred for k, v in final.items())
        report = StageReport(
            st.name,
            len(keys),
            sum(v == "done" for v in final.values()),
            sum(v == "excluded" for v in final.values()),
            n_failed,
            w,
            relaunched,
            order,
        )
        return report

    def _check_failure_rule(self, st, outdir: pathlib.Path, procs) -> None:
        """The systematic stop: the first ``abort_first_k`` completed units all failed (a loud exit 3 by
        design). ``max_failures`` is NOT checked here: it is a reduce-time rule (HFU spec §4.1)."""
        rows = _read_outcomes(outdir)
        if _first_k_all_failed(st, rows):
            _terminate(procs)
            raise StageFailedError(f"{st.name}: the first {st.abort_first_k} completed units all failed (systematic)")

    def _dispatch(self, ctx, st, pending: list[str], workers: int, inner: int) -> tuple[int, tuple[str, ...]]:
        from scripts._mem_cap import detect_backend, kill_tree, preflight, wrap
        from scripts._resources import should_launch
        from scripts._stages import context_to_json, unit_states
        from scripts._thread_pin import deterministic_env

        tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"sk-{st.name}-"))
        procs: dict[str, subprocess.Popen] = {}
        try:
            (tmp / "ctx.json").write_text(context_to_json(ctx), encoding="utf-8")
            (tmp / "pending.json").write_text(json.dumps(pending), encoding="utf-8")
            claims, outdir = tmp / "claims", tmp / "outcomes"
            claims.mkdir()
            outdir.mkdir()
            backend = detect_backend(self.cfg.mem_backend, watched=True)  # type: ignore[arg-type]
            cap = self.cfg.cap_bytes
            if cap:
                preflight(backend, cap_bytes=cap)
            env = deterministic_env()

            def launch(wid: str) -> None:
                argv = [
                    sys.executable,
                    "-m",
                    "scripts.hf_jobs.executor",
                    "worker",
                    "--ctx",
                    str(tmp / "ctx.json"),
                    "--stage",
                    st.name,
                    "--pending",
                    str(tmp / "pending.json"),
                    "--claims",
                    str(claims),
                    "--outcomes",
                    str(outdir),
                    "--worker-id",
                    wid,
                    "--inner-workers",
                    str(inner),
                    "--packing",
                    str(self.cfg.packing if st.inner_parallel else 1),
                    "--mem-backend",
                    backend,
                ]
                if cap:
                    argv += ["--cap-bytes", str(cap)]
                pre = None
                if cap:
                    argv, pre = wrap(backend, argv, cap_bytes=cap)
                procs[wid] = subprocess.Popen(argv, env=env, cwd=REPO_ROOT, preexec_fn=pre)  # noqa: S603 -- own argv

            slots = [f"w{i}" for i in range(workers)]
            launch(slots.pop(0))  # the first worker always starts: sizing already proved one fits
            attempts: dict[str, int] = {}
            over_cap: dict[str, str] = {}  # the last over-cap kill per worker (the relaunch-limit message)
            unit_kills: set[str] = set()  # workers killed over the cap WITH a unit recorded as failed
            relaunched = 0
            while procs or slots:
                time.sleep(self.cfg.poll_interval_s)
                while slots and (
                    not self.cfg.peak_rss_bytes
                    or should_launch(self._ram(), self.cfg.peak_rss_bytes, self.cfg.peak_rss_bytes)
                ):
                    launch(slots.pop(0))
                self._check_failure_rule(st, outdir, procs)
                if backend == "rss" and cap:
                    unit_kills |= self._enforce_rss_cap(ctx, st, procs, claims, cap, over_cap, kill_tree)
                for wid, p in list(procs.items()):
                    rc = p.poll()
                    if rc is None:
                        continue
                    del procs[wid]
                    if rc == 0:
                        continue
                    held = _claims_of(claims, wid)
                    for k, state in unit_states(ctx, st, held, verify=False).items():
                        if state == "pending":
                            (claims / f"{k}.claim").unlink(missing_ok=True)  # the dead worker's unit is free again
                    left = [
                        k
                        for k, v in unit_states(ctx, st, pending, verify=False).items()
                        if v == "pending" and not (claims / f"{k}.claim").exists()
                    ]
                    if not left:
                        continue
                    if _charge_death(wid, unit_kills, attempts) > self.cfg.max_relaunch:
                        _terminate(procs)
                        why = f"; {over_cap[wid]}" if wid in over_cap else ""
                        raise StageFailedError(
                            f"{st.name}: worker {wid} died {attempts[wid]} times (last rc={rc}){why}"
                        )
                    print(f"relaunching worker {wid} (rc={rc}); {len(left)} unit(s) left", file=sys.stderr, flush=True)
                    relaunched += 1
                    launch(wid)
                if not procs and slots:
                    # Backpressure must never deadlock: with nothing running, waiting frees no RAM, and
                    # sizing already proved ONE worker fits. Launch one if unclaimed work is left.
                    states = unit_states(ctx, st, pending, verify=False)
                    if any(v == "pending" and not (claims / f"{k}.claim").exists() for k, v in states.items()):
                        launch(slots.pop(0))
                    else:
                        slots.clear()
            self._check_failure_rule(st, outdir, {})
            order = tuple(r["key"] for r in _read_outcomes(outdir))
            return relaunched, order
        finally:
            _terminate(procs)
            shutil.rmtree(tmp, ignore_errors=True)

    def _enforce_rss_cap(self, ctx, st, procs, claims: pathlib.Path, cap: int, over_cap: dict, kill_tree) -> set[str]:
        """The ``rss`` backend: kill a live worker whose tree holds a process over ``cap`` (the cap is per
        process, `_mem_cap.largest_rss`). Its unit is unclaimed and retried by a relaunch (the dead-worker
        path). The unit in progress is recorded as FAILED for memory (`_stages.record_memory_failure`), so
        the job's other units go on and the controller escalates it to a job of its own with the whole box;
        it is never re-run here. Returns the workers whose in-progress unit was recorded (a kill with no
        unit in progress still counts toward the relaunch limit, whose message names the cap)."""
        from scripts._stages import record_memory_failure, unit_states

        recorded: set[str] = set()
        for wid, p in list(procs.items()):
            if p.poll() is not None:
                continue
            top = self._rss_of(p.pid)
            if top is None or top[1] <= cap:
                continue
            held = _claims_of(claims, wid)
            busy = [k for k, v in unit_states(ctx, st, sorted(held), verify=False).items() if v == "pending"]
            who = "" if top[0] == p.pid else f" in child pid {top[0]}"
            what = f"on unit(s) {busy}" if busy else "with no unit in progress"
            over_cap[wid] = f"over its memory cap (RSS {top[1]} B > cap {cap} B{who}) {what}"
            for k in busy:
                record_memory_failure(ctx.store, ctx.generation(st.name), k, over_cap[wid])
            if busy:
                recorded.add(wid)
            print(f"killing worker {wid}: {over_cap[wid]}", file=sys.stderr, flush=True)
            if not kill_tree(p.pid):
                p.kill()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
        return recorded

    # ---- profile (spec 5.5) -----------------------------------------------------------------------
    def _peak_of(self, ctx, st, keys: list[str]) -> int | None:
        peaks = []
        for k in keys:
            raw = ctx.store.read_bytes(f"{ctx.generation(st.name)}/{k}.ledger.json")
            if raw:
                v = json.loads(raw).get("peak_rss_bytes")
                if v:
                    peaks.append(int(v))
        return max(peaks) if peaks else None

    def _profile(self, ctx, st, mine: list[str]) -> StageReport:
        """Run K evenly spaced units: two at W=1 (inner W=1), the rest at the RAM-bounded maximum W
        (inner W for an inner_parallel stage). Writes ``_profile.json``. The units are real: their
        results persist and the campaign never redoes them."""
        from scripts._resources import size_workers
        from scripts._stages import _canon_json, profile_sample

        sample = profile_sample(mine, self.cfg.profile_units)
        first, rest = sample[:2], sample[2:]
        t0 = time.monotonic()
        self._run(ctx, st, first, workers=1, inner=1)
        wall_1 = time.monotonic() - t0
        peak = self._peak_of(ctx, st, first) or self.cfg.peak_rss_bytes
        if st.inner_parallel:
            wmax, inner = 1, max(1, self.cfg.inner_workers)
        else:
            inner = 1
            wmax = self.cfg.workers
            if peak:
                wmax = min(wmax, size_workers(int(peak * 1.3), self._ram(), self._cpus(), self.cfg.headroom_bytes))
        t1 = time.monotonic()
        report = (
            self._run(ctx, st, rest, workers=wmax, inner=inner) if rest else self._run(ctx, st, [], workers=1, inner=1)
        )
        wall_max = time.monotonic() - t1
        par = inner if st.inner_parallel else wmax
        rate_1 = len(first) / wall_1 if wall_1 > 0 else None
        rate_max = len(rest) / wall_max if (rest and wall_max > 0) else None
        record = {
            "stage": st.name,
            "sample": sample,
            "w1": {"units": first, "wall_s": wall_1},
            "wmax": {
                "workers": wmax,
                "inner_workers": inner,
                "slots": inner if st.inner_parallel else None,
                "packing": self.cfg.packing if st.inner_parallel else 1,
                "units": rest,
                "wall_s": wall_max,
            },
            "peak_rss_bytes": peak,
            "efficiency": (rate_max / (par * rate_1)) if (rate_max and rate_1) else None,
            "nproc": self._cpus(),
        }
        ctx.store.write_bytes(f"{ctx.generation(st.name)}/_profile.json", _canon_json(record))
        return report


def worker_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="executor worker")
    ap.add_argument("--ctx", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--pending", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--outcomes", required=True)
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--inner-workers", type=int, default=1)
    ap.add_argument("--packing", type=int, default=1)
    ap.add_argument("--mem-backend", default="none")
    ap.add_argument("--cap-bytes", type=int, default=None)
    a = ap.parse_args(argv)
    from scripts._stages import ItemStage, context_from_json, run_unit

    ctx = context_from_json(pathlib.Path(a.ctx).read_text(encoding="utf-8"))
    st = ctx.pipeline.stage(a.stage)
    pending = json.loads(pathlib.Path(a.pending).read_text(encoding="utf-8"))
    refs = st.ref_map(ctx) if isinstance(st, ItemStage) else {}
    outdir = pathlib.Path(a.outcomes)
    log = outdir / f"{a.worker_id}.jsonl"
    claims = pathlib.Path(a.claims)
    decided: dict = {}
    write = threading.Lock()

    def record(key: str, outcome: str) -> None:
        with write, open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "outcome": outcome, "finished_ns": time.time_ns()}) + "\n")

    if not st.inner_parallel:
        for key in pending:
            if _worker_should_stop(st, outdir, decided):
                break
            if not _claim(claims, key, a.worker_id):
                continue
            record(key, run_unit(ctx, st, key, worker=a.worker_id, ref=refs.get(key)))
    else:  # one job-wide pool, `packing` units at once, each on the children it leases (refit spec 5.1)
        pool = UnitAffinePool(a.inner_workers, cap_bytes=a.cap_bytes, backend=a.mem_backend, role=f"{a.worker_id}.pool")

        def admit(key: str) -> bool:
            with write:
                if _worker_should_stop(st, outdir, decided):
                    return False
            return _claim(claims, key, a.worker_id)

        def run_one(key: str, lease: UnitLease) -> str:
            outcome = run_unit(ctx, st, key, worker=a.worker_id, pool=lease, ref=refs.get(key), packed=a.packing > 1)
            record(key, outcome)
            return outcome

        try:
            # one unit at a time takes the whole pool (as InnerPool did); packed units take their own width
            want = pool.slots if a.packing <= 1 else max(1, int(getattr(st, "inner_width", 1)))
            run_packed(pending, run_one, pool, packing=a.packing, want=want, admit=admit)
        finally:
            pool.shutdown()
    from scripts import _write_confirm

    # After the units: repair a rename the HF bucket mount lost (HFU spec §12). A loss it cannot repair raises,
    # this worker exits non-zero, and `_dispatch` relaunches it on the units that are now pending.
    _write_confirm.confirm_job_writes()
    return 0


def reduce_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="executor reduce")
    ap.add_argument("--ctx", required=True)
    ap.add_argument("--stage", required=True)
    a = ap.parse_args(argv)
    from scripts._stages import StageIncompleteError, context_from_json, reduce_stage

    ctx = context_from_json(pathlib.Path(a.ctx).read_text(encoding="utf-8"))
    try:
        reduce_stage(ctx, a.stage)
    except StageIncompleteError as exc:
        print(f"STAGE FAILED: {exc}", file=sys.stderr)
        return 3
    from scripts import _write_confirm

    _write_confirm.confirm_job_writes()  # the reduce output and its marker (HFU spec §12)
    return 0


def _role(argv: list[str]) -> str:
    """The liveness role of an executor subprocess: the worker id, or ``reduce`` (HFU spec §11.1)."""
    if argv[:1] == ["worker"] and "--worker-id" in argv[:-1]:
        return argv[argv.index("--worker-id") + 1]
    return argv[0] if argv else "executor"


if __name__ == "__main__":
    _CMDS = {"worker": worker_main, "reduce": reduce_main}
    from scripts.hf_jobs.liveness import start_job_watch

    start_job_watch(_role(sys.argv[1:]))  # before argument parsing: in an HF job only (HFU spec §11)
    if len(sys.argv) < 2 or sys.argv[1] not in _CMDS:
        raise SystemExit(f"usage: python -m scripts.hf_jobs.executor {{{','.join(_CMDS)}}} ...")
    raise SystemExit(_CMDS[sys.argv[1]](sys.argv[2:]))
