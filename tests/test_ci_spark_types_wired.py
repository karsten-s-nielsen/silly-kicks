"""Structural guard: CI runs T7 of the ingest format (Spark SQL reads each declared table's types) in its own job.

``tests/ingest/test_spark_types.py`` needs ``pyspark`` and a Java runtime, which no other CI job installs: there it
skips. If the ``spark-types`` job were dropped, lost Java or ``pyspark``, or lost its ``SK_REQUIRE_SPARK`` flag,
every leg would stay green having checked nothing. Parsed-YAML topology, as
``tests/test_ci_das_reference_contract_wired.py`` pins its job.
"""

from __future__ import annotations

import pathlib
import re

import pytest
import yaml

pytestmark = pytest.mark.repo_guard

_REPO = pathlib.Path(__file__).resolve().parent.parent
_CI = yaml.safe_load((_REPO / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
_JOB = "spark-types"
_T7 = "tests/ingest/test_spark_types.py"


def _runs(job: dict) -> str:
    return "\n".join(str(s.get("run", "")) for s in job.get("steps", []))


def test_the_job_installs_java_17_and_the_pinned_pyspark_and_runs_t7():
    job = _CI["jobs"].get(_JOB)
    assert job is not None, f"the {_JOB!r} job is missing from ci.yml"
    java = [s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/setup-java@")]
    assert len(java) == 1 and str(java[0]["with"]["java-version"]) == "17", java
    runs = _runs(job)
    assert re.search(r'"pyspark==4\.0\.1"', runs), runs
    assert re.search(rf"pytest\s+{re.escape(_T7)}", runs), runs
    assert (_REPO / _T7).is_file()


def test_a_missing_pyspark_or_java_fails_the_job_instead_of_skipping():
    job = _CI["jobs"][_JOB]
    step = next(s for s in job["steps"] if _T7 in str(s.get("run", "")))
    env = {**job.get("env", {}), **step.get("env", {})}
    assert str(env.get("SK_REQUIRE_SPARK")) == "1"
    # ...and the module really honours that flag (a skip there would make the job vacuous)
    assert 'os.environ.get("SK_REQUIRE_SPARK") == "1"' in (_REPO / _T7).read_text(encoding="utf-8")


def test_spark_stays_out_of_every_other_job():
    # Spark is no dependency of the library; the matrix must keep proving that.
    for name, job in _CI["jobs"].items():
        if name != _JOB:
            assert "pyspark" not in _runs(job), f"job {name!r} installs pyspark"
