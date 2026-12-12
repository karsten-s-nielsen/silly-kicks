"""CI guard: every sharded pytest step stores and uploads its duration slice, and ``durations-merge`` blends them.

ADR-074 balances the shards by the committed ``.test_durations``. Its refresh came from a serial capture job
that ran the whole suite on one runner (2 h on ubuntu, over 3.5 h on windows). The shards now measure
themselves: each sharded step runs with ``--store-durations --clean-durations`` and uploads its slice, and
the ``durations-merge`` job blends the slices with ``scripts/merge_test_durations.py`` into the
``test-durations-blended`` artifact. After the run, the slice moves aside and the committed file comes back, so
each later ``--splits`` step (the node-ID lists of ``shard-reconcile``) splits as the run did. This guard pins
that wiring; the script's blend rule has its own unit
tests in ``tests/scripts/test_merge_test_durations.py``. Same idiom as ``test_ci_shard_wiring``.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.repo_guard

_REPO = pathlib.Path(__file__).resolve().parent.parent
_CI: dict[str, Any] = yaml.safe_load((_REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
_JOBS: dict[str, Any] = _CI["jobs"]

#: Sharded job -> (slice artifact name prefix, its download pattern in ``durations-merge``).
_SLICE_PREFIX = {"test": "durations-", "slow": "slow-durations-"}
_NOT_CANCELLED = "${{ !cancelled() }}"


def _sharded_step_index(job: dict[str, Any]) -> int:
    hits = [
        i
        for i, s in enumerate(job["steps"])
        if "run" in s and "pytest tests/" in s["run"] and "--splits" in s["run"] and "--co" not in s["run"]
    ]
    assert len(hits) == 1, f"expected ONE sharded pytest run step, found {len(hits)}"
    return hits[0]


def _uploads(job: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact@")]


def _matrix_legs() -> int:
    matrix = _JOBS["test"]["strategy"]["matrix"]
    combos = {(o, p) for o in matrix["os"] for p in matrix["python-version"]}
    for ex in matrix.get("exclude", []):
        combos.discard((ex["os"], ex["python-version"]))
    # An include that matches no existing combination would ADD a leg; every include here only adds keys.
    for inc in matrix.get("include", []):
        assert inc["python-version"] in matrix["python-version"] and "os" not in inc, inc
    return len(combos)


@pytest.mark.parametrize("job_name", sorted(_SLICE_PREFIX))
def test_each_sharded_step_stores_only_its_own_slice(job_name: str) -> None:
    run = _JOBS[job_name]["steps"][_sharded_step_index(_JOBS[job_name])]["run"]
    assert "--store-durations" in run and "--clean-durations" in run, run
    # `--durations-path` is ALSO the file pytest-split reads to split: moving it would unbalance the shards.
    assert "--durations-path" not in run, run


def _restores_committed_file(step: dict[str, Any]) -> bool:
    run = str(step.get("run", ""))
    return "mv .test_durations durations-slice/" in run and "git checkout -- .test_durations" in run


def _splits_before_restore(job: dict[str, Any]) -> list[str]:
    """Each later ``--splits`` step that would split from the shard's own slice, not the committed file.

    pytest-split reads ``.test_durations`` again at configure time in every invocation that passes
    ``--splits``. After the run step, that file holds only the shard's slice (``--clean-durations``), so a
    later ``--splits`` step (the ``--co`` node-ID list of ``shard-reconcile``) must come after the step that
    restores the committed file, or its groups differ from the groups that ran.
    """
    steps = job["steps"]
    run_at = _sharded_step_index(job)
    restore_at = next((i for i, s in enumerate(steps) if i > run_at and _restores_committed_file(s)), len(steps))
    return [
        str(s["run"])
        for i, s in enumerate(steps)
        if run_at < i < len(steps) and "--splits" in str(s.get("run", "")) and i < restore_at
    ] + ([] if restore_at < len(steps) else ["<no step restores the committed .test_durations>"])


@pytest.mark.parametrize("job_name", sorted(_SLICE_PREFIX))
def test_each_sharded_step_uploads_its_slice_even_when_red(job_name: str) -> None:
    job = _JOBS[job_name]
    at = _sharded_step_index(job)
    restore, upload = job["steps"][at + 1], job["steps"][at + 2]
    assert _restores_committed_file(restore), restore
    assert restore.get("if") == _NOT_CANCELLED and restore.get("shell") == "bash", restore
    assert str(upload.get("uses", "")).startswith("actions/upload-artifact@"), upload
    assert upload.get("if") == _NOT_CANCELLED, upload
    assert upload["with"]["path"] == "durations-slice/.test_durations", upload
    assert upload["with"]["include-hidden-files"] is True, upload
    assert upload["with"]["name"].startswith(_SLICE_PREFIX[job_name]), upload


@pytest.mark.parametrize("job_name", sorted(_SLICE_PREFIX))
def test_every_later_split_step_reads_the_committed_file(job_name: str) -> None:
    job = _JOBS[job_name]
    late = _splits_before_restore(job)
    assert not late, f"{job_name}: these steps split from the shard's own slice, not the committed file: {late}"
    # Non-vacuity: each job has a later `--splits` step (its node-ID list), so the order check bites.
    at = _sharded_step_index(job)
    assert any("--splits" in str(s.get("run", "")) for s in job["steps"][at + 1 :]), job_name


def test_the_order_check_flags_a_split_step_before_the_restore() -> None:
    # Anti-rot, against the real defect: the node-ID step ran after the run step with no restore between.
    at = _sharded_step_index(_JOBS["test"])
    steps = [s for i, s in enumerate(_JOBS["test"]["steps"]) if not (i > at and _restores_committed_file(s))]
    assert _splits_before_restore({"steps": steps}), "the order check cannot see a split step with no restore"


def test_no_other_artifact_collides_with_the_slice_patterns() -> None:
    names = [(job, s["with"]["name"]) for job, j in _JOBS.items() for s in _uploads(j)]
    for job, name in names:
        for owner, prefix in _SLICE_PREFIX.items():
            if name.startswith(prefix):
                assert job == owner, f"{job} uploads {name!r}, which the {owner} slice pattern would match"


def test_merge_job_blends_every_slice_after_the_shards() -> None:
    job = _JOBS["durations-merge"]
    assert set(job["needs"]) == {"test", "slow"}
    assert job.get("if") == _NOT_CANCELLED
    patterns = {s["with"]["pattern"] for s in job["steps"] if str(s.get("uses", "")).startswith("actions/download")}
    assert patterns == {f"{p}*" for p in _SLICE_PREFIX.values()}

    blend = [s for s in job["steps"] if "merge_test_durations.py" in s.get("run", "")]
    assert len(blend) == 1
    env = blend[0]["env"]
    n_shards = len(_JOBS["test"]["strategy"]["matrix"]["shard"])
    n_slow = len(_JOBS["slow"]["strategy"]["matrix"]["slow-shard"])
    assert int(env["EXPECTED_MATRIX"]) == _matrix_legs() * n_shards
    assert int(env["EXPECTED_SLOW"]) == n_slow
    run = blend[0]["run"]
    assert '--expect-matrix "$EXPECTED_MATRIX"' in run and '--expect-slow "$EXPECTED_SLOW"' in run, run
    # The refusal of an unwritten slice compares each slice with the committed file of the checkout.
    assert "--committed .test_durations" in run, run

    (upload,) = _uploads(job)
    assert upload["with"]["name"] == "test-durations-blended"
    assert upload["with"]["path"] == ".test_durations"
    assert upload["with"]["include-hidden-files"] is True


def test_the_matrix_slice_count_is_non_vacuous() -> None:
    # Anti-rot: a matrix with no legs or no shards would make the derived expectation 0 and pass vacuously.
    assert _matrix_legs() >= 2
    assert len(_JOBS["test"]["strategy"]["matrix"]["shard"]) >= 2
