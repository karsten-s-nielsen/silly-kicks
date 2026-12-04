"""The HF job image (refit spec 5.7): the locked dependencies, pinned by digest, built only by CI.

Two images come from one Dockerfile, chosen by the build argument ``XGB``: the ``xgboost`` image installs the job
set (``--extra train --group hfjobs``); the ``xgboost-cpu`` image installs the same set without ``xgboost`` and then
the ``cpu-jobs`` group, which holds only ``xgboost-cpu`` at the locked ``xgboost`` version. The two wheels both write
the ``xgboost`` package, so they never install together. The build context is an allowlist (the dependency files and
``docker/``), with no secret: the image holds no data and no token.

The checks of a built image's installed distributions need the CI artifact of the image build: the directory that
``SILLY_KICKS_IMAGE_DISTS`` names holds ``<xgb>.json`` (``uv pip list --format json`` in that image). Without it the
tests read the Dockerfile's install lines, which select those sets.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess

import pytest
import yaml

from scripts._toml import loads_toml

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "docker" / "jobs.Dockerfile"
#: BuildKit reads ``<Dockerfile>.dockerignore`` beside the Dockerfile for that Dockerfile's build context.
IGNORE = ROOT / "docker" / "jobs.Dockerfile.dockerignore"
WORKFLOW = ROOT / ".github" / "workflows" / "job-image.yml"
LOCK = ROOT / "uv.lock"
REGISTRY = "ghcr.io/karsten-s-nielsen/silly-kicks-jobs"
BASE = "python:3.12.14-bookworm@sha256:dbbe4ceb97851e2e5fa83798b239811f871cb743b259ba3563737349f6bcfaa0"
JOB_SYNC = "uv sync --frozen --no-install-project --python /usr/local/bin/python3.12 --extra train --group hfjobs"
CPU_SYNC = "uv sync --frozen --no-install-project --python /usr/local/bin/python3.12 --inexact --only-group cpu-jobs"
DISTS_ENV = "SILLY_KICKS_IMAGE_DISTS"


def _lock() -> dict:
    return loads_toml(LOCK.read_text(encoding="utf-8"))


def _versions(name: str) -> set[str]:
    return {p["version"] for p in _lock()["package"] if p["name"] == name}


def _job_xgboost_version() -> str:
    """The xgboost version of the job image's python (3.12): the pin of ``[tool.uv] constraint-dependencies``."""
    py = loads_toml((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pins = [c for c in py["tool"]["uv"]["constraint-dependencies"] if c.startswith("xgboost==")]
    assert len(pins) == 1, pins
    return pins[0].split("==")[1].split(";")[0].strip()


def _run_lines() -> str:
    """The Dockerfile with its line continuations joined."""
    return re.sub(r"\\\s*\n\s*", " ", DOCKERFILE.read_text(encoding="utf-8"))


def _built(xgb: str) -> set[str] | None:
    root = os.environ.get(DISTS_ENV)
    if not root:
        return None
    rows = json.loads((pathlib.Path(root) / f"{xgb}.json").read_text(encoding="utf-8"))
    return {f"{r['name'].lower().replace('_', '-')}=={r['version']}" for r in rows}


def _image_env() -> dict[str, str]:
    """The marker environment of the job image: CPython of the Dockerfile's base tag, on Linux x86_64 (the image
    workflow builds on ubuntu-24.04, for the HF cpu-upgrade hosts)."""
    m = re.search(r"^FROM python:(\d+)\.(\d+)\.(\d+)-", DOCKERFILE.read_text(encoding="utf-8"), flags=re.M)
    assert m is not None, "the Dockerfile's base is not a python:X.Y.Z image"
    full = ".".join(m.groups())
    return {
        "implementation_name": "cpython",
        "implementation_version": full,
        "os_name": "posix",
        "platform_machine": "x86_64",
        "platform_python_implementation": "CPython",
        "platform_system": "Linux",
        "python_full_version": full,
        "python_version": ".".join(m.groups()[:2]),
        "sys_platform": "linux",
    }


def _exported(*args: str) -> set[str]:
    """The pins `uv export` gives for ``args`` that the image installs: the lock is universal, so each line's
    environment marker (a Python 3.10 pin, a Windows-only package, a CUDA variant) is evaluated for the image."""
    from packaging.markers import Marker

    out = subprocess.run(  # noqa: S603 -- fixed argv
        ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project", "--no-header", *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout
    env = _image_env()
    reqs = set()
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        spec, _, marker = line.partition(";")
        if marker.strip() and not Marker(marker.strip()).evaluate(env):
            continue
        name, _, version = spec.strip().partition("==")
        reqs.add(f"{name.lower().replace('_', '-')}=={version}")
    return reqs


def test_xgboost_cpu_version_equals_xgboost_version():
    version = _job_xgboost_version()
    assert _versions("xgboost-cpu") == {version}
    assert version in _versions("xgboost")
    py = loads_toml((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert py["dependency-groups"]["cpu-jobs"] == [f"xgboost-cpu=={version}; python_version >= '3.12'"]


def test_dockerfile_base_is_pinned_by_digest():
    froms = [
        ln.split(None, 1)[1].strip()
        for ln in DOCKERFILE.read_text(encoding="utf-8").splitlines()
        if ln.startswith("FROM ")
    ]
    assert froms == [BASE]
    assert re.fullmatch(r".+@sha256:[0-9a-f]{64}", froms[0])


def check_image_build_context(ignore_text: str, dockerfile_text: str) -> list[str]:
    """The image's build context is the allowlist (the dependency files and ``docker/``), the Dockerfile copies only
    the dependency files, and no secret reaches the build (refit spec 5.7: no data, no token in the image)."""
    out = []
    rules = [ln.strip() for ln in ignore_text.splitlines() if ln.strip() and not ln.startswith("#")]
    if rules != ["*", "!pyproject.toml", "!uv.lock", "!docker/"]:
        out.append(f"the build context admits {rules}, not only the dependency files and docker/")
    if "--mount=type=secret" in dockerfile_text:
        out.append("the Dockerfile mounts a secret")
    args = re.findall(r"^ARG\s+(\w+)", dockerfile_text, flags=re.MULTILINE)
    out += [
        f"the build argument {a} names a credential" for a in args if re.search(r"TOKEN|SECRET|PASSWORD|KEY", a, re.I)
    ]
    copies = re.findall(r"^COPY\s+(?!--from)(.+)$", dockerfile_text, flags=re.MULTILINE)
    if copies != ["pyproject.toml uv.lock ./"]:
        out.append(f"the Dockerfile copies {copies}, not only the dependency files")
    return out


def test_image_build_context_is_the_allowlist():
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert re.findall(r"^ARG\s+(\w+)", text, flags=re.MULTILINE)  # non-vacuous: the argument check reads some
    assert check_image_build_context(IGNORE.read_text(encoding="utf-8"), text) == []


def test_workflow_pushes_only_from_ci():
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert wf["permissions"] == {"contents": "read", "packages": "write"}
    text = WORKFLOW.read_text(encoding="utf-8")
    assert set(re.findall(r"secrets\.(\w+)", text)) <= {"GITHUB_TOKEN"}  # the workflow token only
    assert "--mount=type=secret" not in text and "secret-files" not in text and "secrets:" not in text
    on = wf.get("on", wf.get(True))  # YAML 1.1 reads the bare key `on` as True
    assert set(on["push"]["paths"]) == {"uv.lock", "pyproject.toml", "docker/**", ".github/workflows/job-image.yml"}
    argv = ["git", "ls-files", "--cached", "--others", "--exclude-standard"]  # the tree, new files included
    tracked = subprocess.run(argv, capture_output=True, text=True, check=True, cwd=ROOT).stdout.split()  # noqa: S603
    pushers = []
    for rel in tracked:
        p = ROOT / rel
        if p.suffix not in (".py", ".yml", ".yaml", ".sh", ".toml", ".md") or "docs/superpowers" in rel:
            continue
        if rel == "tests/test_job_image.py":  # this file names the patterns it looks for
            continue
        body = p.read_text(encoding="utf-8", errors="replace")
        if REGISTRY in body and re.search(r"docker push|push:\s*true|--push", body):
            pushers.append(rel)
    assert pushers == [".github/workflows/job-image.yml"]


def test_each_image_package_set_equals_its_install_lines():
    lines = _run_lines()
    assert JOB_SYNC in lines and f"{JOB_SYNC} --no-install-package xgboost" in lines and CPU_SYNC in lines
    job, cpu = _built("xgboost"), _built("xgboost-cpu")
    if job is None or cpu is None:
        pytest.skip(f"{DISTS_ENV} is not set: the built images' lists exist in the image workflow only")
    want_job = _exported("--extra", "train", "--group", "hfjobs")
    want_cpu = {r for r in want_job if not r.startswith("xgboost==")} | _exported("--only-group", "cpu-jobs")
    assert job == want_job
    assert cpu == want_cpu


def test_cpu_image_installs_xgboost_cpu_not_xgboost():
    lines = _run_lines()
    cpu_branch = lines[lines.index('"xgboost-cpu"') :]
    assert "--no-install-package xgboost" in cpu_branch and "--only-group cpu-jobs" in cpu_branch
    built = _built("xgboost-cpu")
    if built is None:
        pytest.skip(f"{DISTS_ENV} is not set")
    names = {r.split("==")[0] for r in built}
    assert "xgboost-cpu" in names and "xgboost" not in names


def test_xgb_image_installs_xgboost_not_xgboost_cpu():
    lines = _run_lines()
    assert f"{JOB_SYNC} ;" in lines or f"{JOB_SYNC};" in lines or lines.rstrip().endswith(JOB_SYNC)
    built = _built("xgboost")
    if built is None:
        pytest.skip(f"{DISTS_ENV} is not set")
    names = {r.split("==")[0] for r in built}
    assert "xgboost" in names and "xgboost-cpu" not in names


def _venv_pins(text: str, venv: str) -> dict[str, str]:
    """A DAS venv's hash pins: its own RUN line's, plus the shared base file's (the das-ref set) when it installs it."""
    lines = text.splitlines()
    block = next(ln for ln in lines if venv in ln and "pip install" in ln and "--require-hashes" in ln)
    assert "--no-deps" in block, f"{venv}: no resolution at build"
    pins = dict(re.findall(r"'([A-Za-z0-9_.-]+)==([^ ']+) --hash=sha256:[0-9a-f]{64}", block))
    if "-r /opt/das-req/base.txt" in block and "> /opt/das-req/base.txt" not in block:
        base = next(ln for ln in lines if "> /opt/das-req/base.txt" in ln)
        pins = {**dict(re.findall(r"'([A-Za-z0-9_.-]+)==([^ ']+) --hash=sha256:[0-9a-f]{64}", base)), **pins}
    return pins


def test_the_das_benchmark_venvs_are_pinned_by_hash():
    """Owner rulings 29 (revised) and 30: the DAS benchmark's two paths run under pandas<3 in their own venvs, every
    package pinned by hash on the das-ref set. The OLD path holds the released silly-kicks 4.127.0; the NEW path holds
    only the dependencies (the job image carries no code, spec 5.7: the benchmark puts the checkout on its
    PYTHONPATH)."""
    text = _run_lines()
    ref = _venv_pins(text, "/opt/das-ref")
    old = _venv_pins(text, "/opt/das-oldpath")
    new = _venv_pins(text, "/opt/das-newpath")
    for pins in (old, new):
        assert {k: pins[k] for k in ("pandas", "numpy", "scipy", "pyarrow")} == {
            k: ref[k] for k in ("pandas", "numpy", "scipy", "pyarrow")
        }
    assert old["silly-kicks"] == "4.127.0" and old["accessible-space"] == "2.0.15"
    assert "silly-kicks" not in new and "numba" in new and "llvmlite" in new and "scikit-learn" in new
    assert re.search(r"^ENV\s+SK_DAS_OLDPATH_PYTHON=/opt/das-oldpath/bin/python\b", text, flags=re.MULTILINE)
    assert re.search(r"^ENV\s+SK_DAS_NEWPATH_PYTHON=/opt/das-newpath/bin/python\b", text, flags=re.MULTILINE)


def test_the_das_reference_venv_is_pinned_by_hash_to_the_reference_env():
    """validate_das_native_parity's reference leg runs accessible-space 2.0.15 under pandas 2 (broken under pandas 3,
    ADR-107/108) in its own interpreter (owner ruling 2026-11-22, refit 4.144.0). The image carries it as a separate
    venv, every package pinned by hash (no dependency resolution at build), at the versions of the DGX reference env
    that produced the committed parity artifact, and names it in SK_DAS_REFERENCE_PYTHON."""
    import json

    text = _run_lines()
    block = next(ln for ln in text.splitlines() if "/opt/das-ref" in ln and "pip install" in ln)
    assert "--require-hashes" in block and "--no-deps" in block
    pins = dict(re.findall(r"'([A-Za-z0-9_.-]+)==([^ ']+) --hash=sha256:[0-9a-f]{64}", block))
    stamped = json.loads((ROOT / "docs" / "research" / "das_native_parity" / "metrics.json").read_text("utf-8"))
    ref = stamped["reference_env"]
    assert pins["accessible-space"] == ref["accessible_space"] == "2.0.15"
    assert pins["pandas"] == ref["pandas"] and pins["numpy"] == ref["numpy"]
    assert re.search(r"^ENV\s+SK_DAS_REFERENCE_PYTHON=/opt/das-ref/bin/python\b", text, flags=re.MULTILINE)
