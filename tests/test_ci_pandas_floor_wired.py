"""The CI job ``pandas-floor`` tests the declared pandas floor.

``pyproject.toml`` promises ``pandas>=2.1.1``, but every ``test`` leg resolves the latest pandas, so a failure that
exists only at the floor shipped unseen. The job runs the matrix's selection on the floor version. This guard pins
it on the parsed YAML: the pinned pandas equals the pyproject floor, the selection equals the matrix's, the
``--splits`` value equals the shard count, and the job checks the installed version before it runs.
"""

from __future__ import annotations

import pathlib
import re

import yaml

_REPO = pathlib.Path(__file__).resolve().parent.parent
_CI = yaml.safe_load((_REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
_PYPROJECT = (_REPO / "pyproject.toml").read_text(encoding="utf-8")  # text: tomllib is Python 3.11+ (CI runs 3.10)


def _floor(package: str) -> str:
    """The ``>=`` floor of ``package`` in the ``[project]`` runtime ``dependencies`` list."""
    block = re.search(r"^dependencies = \[(.*?)^\]", _PYPROJECT, re.M | re.S)
    assert block is not None, "no [project] dependencies list"
    m = re.search(rf'^\s*"{package}>=([0-9.]+)', block.group(1), re.M)
    assert m is not None, f"no {package}>= floor in [project].dependencies"
    return m.group(1)


def _runs(job: dict) -> list[str]:
    return [s["run"] for s in job["steps"] if "run" in s]


def _job() -> dict:
    assert "pandas-floor" in _CI["jobs"], "the CI job `pandas-floor` is missing"
    return _CI["jobs"]["pandas-floor"]


def test_the_floor_job_installs_the_declared_pandas_floor():
    install = [r for r in _runs(_job()) if "pip install" in r]
    assert len(install) == 1, install
    assert f'"pandas=={_floor("pandas")}"' in install[0], install[0]
    assert '"numpy<2"' in install[0], "pandas 2.1 wheels predate numpy 2"
    assert '"pyarrow<26"' in install[0], "pyarrow 26 needs numpy 2 (the floor job failed at collection without it)"


def test_the_floor_job_checks_the_installed_version_before_the_tests():
    runs = _runs(_job())
    check = next(i for i, r in enumerate(runs) if "pandas.__version__" in r)
    tests = next(i for i, r in enumerate(runs) if "pytest tests/" in r)
    assert f"== '{_floor('pandas')}'" in runs[check]
    assert check < tests


def test_the_floor_job_runs_the_matrix_selection_sharded():
    job = _job()
    shards = job["strategy"]["matrix"]["floor-shard"]
    assert shards == list(range(1, len(shards) + 1)), shards
    cmds = [r for r in _runs(job) if "pytest tests/" in r]
    assert len(cmds) == 1, cmds
    matrix = next(r for r in _runs(_CI["jobs"]["test"]) if "pytest tests/" in r and "--benchmark-skip" in r)
    selection = re.search(r'-m "([^"]+)"', matrix)
    assert selection is not None
    assert f'-m "{selection.group(1)}"' in cmds[0], "the floor job runs the matrix's selection"
    m = re.search(r"--splits\s+(\d+)", cmds[0])
    assert m and int(m.group(1)) == len(shards), cmds[0]
    assert "--group ${{ matrix.floor-shard }}" in cmds[0]
    assert "-p no:randomly" in cmds[0], "a sharded command pins the collection order"
