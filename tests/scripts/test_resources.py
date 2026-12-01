"""The box resources and worker sizing of ``scripts/_resources.py`` (moved from the retired
``scripts/_parallel_launch.py`` with these tests, verbatim; refit 4.144.0, owner ruling 28)."""

import pytest

from scripts import _resources as res

GiB = 1024**3


def _cgroup(root, **files):
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / name.replace("_", ".")).write_text(text, encoding="ascii")
    return root


def test_ram_bound_below_cores():
    # 119 GiB total - 20 GiB headroom = 99 usable; 99 // 11 = 9, not the 20 cores.
    assert res.size_workers(11 * GiB, 119 * GiB, nproc=20, headroom_bytes=20 * GiB) == 9


def test_capped_at_nproc_when_ram_is_ample():
    assert res.size_workers(1 * GiB, 500 * GiB, nproc=8, headroom_bytes=20 * GiB) == 8


def test_clamped_to_at_least_one_when_tight():
    # One worker (11) does not fit under (30 - 20 = 10) usable, but fits in total (30) -> 1, never 0.
    assert res.size_workers(11 * GiB, 30 * GiB, nproc=20, headroom_bytes=20 * GiB) == 1


def test_refuses_when_even_one_worker_cannot_fit():
    with pytest.raises(res.RefusalError):
        res.size_workers(200 * GiB, 119 * GiB, nproc=20, headroom_bytes=20 * GiB)


def test_backpressure_blocks_when_headroom_gone():
    assert res.should_launch(mem_available_bytes=8 * GiB, peak_rss_bytes=11 * GiB, margin_bytes=1 * GiB) is False
    assert res.should_launch(mem_available_bytes=13 * GiB, peak_rss_bytes=11 * GiB, margin_bytes=1 * GiB) is True


def test_available_cpus_reads_the_cgroup_quota(tmp_path):
    cg = _cgroup(tmp_path / "cg", cpu_max="800000 100000")
    assert res.available_cpus(cgroup=cg, fallback=64) == 8
    assert res.available_cpus(cgroup=_cgroup(tmp_path / "frac", cpu_max="150000 100000"), fallback=64) == 2
    assert res.available_cpus(cgroup=_cgroup(tmp_path / "unl", cpu_max="max 100000"), fallback=64) == 64
    assert res.available_cpus(cgroup=tmp_path / "none", fallback=64) == 64


def test_available_ram_is_the_smaller_of_the_host_and_the_cgroup_headroom(tmp_path):
    cg = _cgroup(tmp_path / "cg", memory_max="32000000000", memory_current="420462592")
    assert res.available_ram_bytes(cgroup=cg, host_available=503_427_024 * 1024) == 32000000000 - 420462592
    cache = _cgroup(
        tmp_path / "cache",
        memory_max="32000000000",
        memory_current="16000000000",
        memory_stat="anon 1\ninactive_file 15000000000\n",
    )
    # whole-file reads filled 15 GB of reclaimable cache: it does not count against the budget
    assert res.available_ram_bytes(cgroup=cache, host_available=10**12) == 32000000000 - 1000000000
    unl = _cgroup(tmp_path / "unl", memory_max="max", memory_current="1")
    assert res.available_ram_bytes(cgroup=unl, host_available=10**9) == 10**9
    assert res.available_ram_bytes(cgroup=tmp_path / "none", host_available=10**9) == 10**9
