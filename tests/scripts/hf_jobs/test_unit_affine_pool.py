"""UnitAffinePool: one job-wide pool of spawn children for an ``inner_parallel`` stage, leased per unit.

A unit leases free children for its whole run (unit affinity: a child serves one unit at a time, so its prepared-fold
cache holds one unit's folds). Several units of one stage run at once on ``packing`` threads of the worker; results
are keyed, and callers combine them in sorted-key order, so a packed run equals the serial run bit for bit.
"""

from __future__ import annotations

import os
import threading
import time

import pytest

from scripts._stages import ordered_values
from scripts.hf_jobs.executor import UnitAffinePool, available_cpus, run_packed
from tests.scripts.hf_jobs._affine_tasks import child_pid, fold_loss


def _cgroup(tmp_path, text: str):
    p = tmp_path / "cpu.max"
    p.write_text(text, encoding="utf-8")
    return p


def test_pool_has_available_cpus_slots(tmp_path):
    assert available_cpus(_cgroup(tmp_path, "800000 100000\n")) == 8
    assert available_cpus(_cgroup(tmp_path, "max 100000\n")) == (os.cpu_count() or 1)  # no quota
    assert available_cpus(tmp_path / "absent") == (os.cpu_count() or 1)  # no cgroup v2 file


def _in_thread(fn):
    out: dict = {}
    t = threading.Thread(target=lambda: out.setdefault("v", fn()), daemon=True)
    t.start()
    return t, out


def test_a_child_serves_one_unit_at_a_time():
    pool = UnitAffinePool(4)
    a = pool.lease("unit-a", want=2)
    b = pool.lease("unit-b", want=2)
    assert set(a.children).isdisjoint(b.children) and a.workers == b.workers == 2
    a.release()
    c = pool.lease("unit-c", want=4)
    b.release()
    c.release()
    open_unit: dict[int, str | None] = {}
    for event, child, unit in pool.log:  # between a child's lease and its release, one unit only
        if event == "lease":
            assert open_unit.get(child) is None, (child, unit)
            open_unit[child] = unit
        else:
            assert open_unit.get(child) == unit, (child, unit)
            open_unit[child] = None


def test_unit_dispatched_when_a_slot_is_free_not_as_a_fixed_pair():
    pool = UnitAffinePool(8)
    u1 = pool.lease("u1", want=5)
    u2 = pool.lease("u2", want=5)
    assert (u1.workers, u2.workers) == (5, 3)
    t, got = _in_thread(lambda: pool.lease("u3", want=5))
    time.sleep(0.2)
    assert "v" not in got  # no child free: the third unit waits
    u2.release()  # one unit ends; u1 still runs
    t.join(timeout=5)
    assert got["v"].workers == 3  # the third unit starts on the freed children, not after both units end
    got["v"].release()
    u1.release()


def test_results_combine_in_sorted_key_order():
    pool = UnitAffinePool(3)
    try:
        lease = pool.lease("u0", want=3)
        items = {f"{f:04d}": (0, 1, f) for f in range(6)}
        out = lease.map_keyed(fold_loss, items)
        log = lease.drain_log()
        lease.release()
    finally:
        pool.shutdown()
    assert sorted(log) == sorted(items)
    assert ordered_values(out) == [fold_loss(0, 1, f) for f in range(6)]  # the serial result, in key order


def test_a_lease_runs_its_tasks_on_its_own_children_only():
    pool = UnitAffinePool(4)
    try:
        lease = pool.lease("u0", want=2)
        pids = set(lease.map_keyed(child_pid, {f"{k:04d}": (str(k),) for k in range(8)}).values())
        lease.release()
    finally:
        pool.shutdown()
    assert len(pids) == 2 and os.getpid() not in pids


def test_priority_unit_leases_first():
    pool = UnitAffinePool(4, priority=lambda key: 1 if key.startswith("hpo") else 0)
    holder = pool.lease("study-0", want=4)
    ts, study = _in_thread(lambda: pool.lease("study-1", want=4))
    while pool.n_waiting < 1:
        time.sleep(0.01)
    th, hpo = _in_thread(lambda: pool.lease("hpo", want=4))
    while pool.n_waiting < 2:
        time.sleep(0.01)
    holder.release()
    th.join(timeout=5)
    assert "v" in hpo and "v" not in study  # the HPO key, by priority, gets the free children first
    hpo["v"].release()
    ts.join(timeout=5)
    study["v"].release()


def test_plan_reports_the_packing_of_an_inner_parallel_stage(tmp_path):
    from scripts._stages import DEFAULT_PACKING, LocalStore, build_parser, make_context, plan
    from tests.scripts._toy_pipeline import PIPELINE

    ns = build_parser(PIPELINE).parse_args(["--plan", "--store", str(tmp_path / "s")])
    params = {p.name: getattr(ns, p.name) for p in PIPELINE.params}
    prov = {"commit": "t", "tree_state": "clean", "code_identity": "t"}
    ctx = make_context(PIPELINE, params, prov, store=LocalStore(tmp_path / "s"), data_root=None)
    rec = {s["name"]: s for s in plan(ctx)["stages"]}
    assert rec["folds"]["packing"] == DEFAULT_PACKING == 2  # 2 until the cost record has an entry (refit spec 5.1)
    assert rec["gen"]["packing"] == 1


def _study(unit: str, lease) -> dict:
    """A toy study: 4 trials, each the mean loss over 5 folds; the best trial by its value."""
    u = int(unit)
    trials = []
    for trial in range(4):
        losses = ordered_values(lease.map_keyed(fold_loss, {f"{f:04d}": (u, trial, f) for f in range(5)}))
        value = 0.0
        for v in losses:  # sequential, order-sensitive: the canonical inner reduce
            value += v
        trials.append(value / 5)
    return {"best": min(range(4), key=lambda i: trials[i]), "trials": trials}


@pytest.mark.parametrize("slots", [4])
def test_packed_job_equals_serial_bitwise(slots):
    units = [f"{u:04d}" for u in range(3)]
    serial = run_packed(units, _study, UnitAffinePool(1), packing=1, want=5)
    pool = UnitAffinePool(slots)
    try:
        packed = run_packed(units, _study, pool, packing=2, want=5)
    finally:
        pool.shutdown()
    assert packed == serial  # every trial value and the best trial, bit for bit
    assert len({u for event, _c, u in pool.log if event == "lease"}) == 3


def test_a_lease_records_each_task_duration():
    pool = UnitAffinePool(2)
    try:
        lease = pool.lease("u0", want=2)
        items = {f"{f:04d}": (0, 1, f) for f in range(4)}
        lease.map_keyed(fold_loss, items)
        log, seconds = lease.drain_log(), lease.drain_seconds()
        lease.release()
    finally:
        pool.shutdown()
    assert [k for k, _ in seconds] == log and all(s >= 0.0 for _, s in seconds)
