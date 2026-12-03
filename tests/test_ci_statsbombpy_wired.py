"""CI guard: every job that collects the ``not e2e`` tests installs statsbombpy at uv.lock's version (owner ruling 142).

The open-data parity runs and the open-data isolation test skip at import without statsbombpy, which lives in the
``hfjobs`` group. Without it in a job, those tests never run in CI (a silent skip), and the reconcile job's collections
would differ between the jobs that feed it. The ``goldens`` job installs the group from the exact lock; the three
jobs below take the same version through their ``uv pip install`` line.
"""

from __future__ import annotations

import pathlib
import re

import yaml

_REPO = pathlib.Path(__file__).resolve().parents[1]
_CI = yaml.safe_load((_REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))

#: The jobs whose collections the reconcile job reads (the matrix legs, the slow job's slow and combined sets, and the
#: pandas floor, which runs the same non-slow selection).
COLLECTING_JOBS = ("test", "slow", "pandas-floor")


def _lock_version(package: str) -> str:
    text = (_REPO / "uv.lock").read_text(encoding="utf-8")
    m = re.search(rf'^name = "{re.escape(package)}"\nversion = "([^"]+)"', text, flags=re.M)
    assert m is not None, f"{package} is not in uv.lock"
    return m.group(1)


def test_every_collecting_job_installs_the_locked_statsbombpy() -> None:
    want = f'"statsbombpy=={_lock_version("statsbombpy")}"'
    for job in COLLECTING_JOBS:
        runs = [str(s.get("run", "")) for s in _CI["jobs"][job]["steps"]]
        installs = [r for r in runs if r.startswith("uv pip install")]
        assert installs, f"job {job} has no `uv pip install` step"
        assert all(want in run for run in installs), f"job {job} does not install {want}: {installs}"
