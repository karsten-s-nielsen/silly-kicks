"""An old commit's whole checkout, OUTSIDE the working tree, and its code run in a process of its own (refit spec 9). No
file of an old commit enters the new tree: the oracle runner's old side (``--old-checkout``) and the old-test job run
the old code from this checkout.

Before any checkout, the commit is fetched from ``origin`` (the reachability check). A commit that cannot be fetched
stops the run with :class:`OldCommitUnreachableError`; the owner decides what holds it (a tag is his gate).
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile


class OldCommitUnreachableError(RuntimeError):
    """The old commit cannot be fetched from the remote: the run stops and the owner decides."""


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 -- argv is git plus fixed literals, paths and a commit id, never a shell
        ["git", *args],  # noqa: S607 -- git from PATH is the house pattern (scripts/_provenance.py)
        capture_output=True,
        text=True,
        check=check,
    )


def repo_root(start: pathlib.Path | None = None) -> pathlib.Path:
    """The working tree's root (``git rev-parse --show-toplevel``)."""
    return pathlib.Path(_git("-C", str(start or pathlib.Path.cwd()), "rev-parse", "--show-toplevel").stdout.strip())


def fetch(commit: str, *, repo: pathlib.Path, remote: str = "origin") -> None:
    """Fetch ``commit`` from ``remote`` into ``repo``; :class:`OldCommitUnreachableError` when it cannot."""
    r = _git("-C", str(repo), "fetch", "--quiet", remote, commit, check=False)
    if r.returncode != 0:
        raise OldCommitUnreachableError(
            f"cannot fetch {commit} from {remote!r} ({r.stderr.strip()}). The run stops: the owner decides what "
            "holds the old commit (a tag is his gate)."
        )


def checkout_outside(
    commit: str, dest_root: pathlib.Path | None = None, *, repo: pathlib.Path | None = None
) -> pathlib.Path:
    """The whole checkout of ``commit`` in ``<dest_root>/old-<commit>`` (default: the system temp folder).

    Refuses a destination inside the working tree. The checkout is a ``--shared`` clone of the working tree's
    repository (after the fetch, the commit's objects are there), detached at ``commit`` and verified.
    """
    repo = (repo or repo_root()).resolve()
    root = pathlib.Path(dest_root or tempfile.gettempdir()).resolve()
    dest = root / f"old-{commit}"
    if dest == repo or repo in dest.parents:
        raise ValueError(f"the old checkout {dest} is inside the working tree {repo}; it must be outside")
    fetch(commit, repo=repo)
    if not (dest / ".git").exists():
        _git("clone", "--quiet", "--shared", "--no-checkout", str(repo), str(dest))
    _git("-C", str(dest), "checkout", "--quiet", "--detach", commit)
    head = _git("-C", str(dest), "rev-parse", "HEAD").stdout.strip()
    full = _git("-C", str(repo), "rev-parse", f"{commit}^{{commit}}").stdout.strip()
    if head != full:
        raise RuntimeError(f"the old checkout {dest} is at {head}, not {full}")
    return dest


#: The old side's process: it imports the entry from the checkout (and refuses one that resolves elsewhere), reads its
#: parquet inputs (pyarrow on the path: the old checkout has no `_parquet_bytes`), calls the entry and writes the
#: output as parquet. Passed with ``-c``: no file of the new tree runs.
_OLD_SIDE = r"""
import importlib, json, os, sys
import pyarrow.parquet as pq

spec = json.loads(sys.argv[1])
module_name, _, function = spec["entry"].rpartition(".")
module = importlib.import_module(module_name)
root = os.path.realpath(spec["checkout"])
source = os.path.realpath(module.__file__)
if os.path.commonpath([root, source]) != root:
    raise SystemExit(f"the old side imported {source}, not the checkout {root}")
# pyarrow opens the path itself (no Python file object), so no read can abort the exit (scripts/_parquet_bytes.py)
args = [pq.read_table(path).to_pandas() for path in spec["inputs"]]
getattr(module, function)(*args, **spec["kwargs"]).to_parquet(spec["output"])
print(json.dumps({"pid": os.getpid(), "module_file": source}))
"""


def run_old_side(
    checkout: pathlib.Path, entry: str, inputs: list[pathlib.Path], output: pathlib.Path, kwargs: dict | None = None
) -> dict:
    """Run ``entry`` (``"package.module.function"``) of the old checkout in its own process on the parquet ``inputs``,
    the output written to ``output``. The checkout, and only it, is on ``PYTHONPATH``; the process runs in it.

    Returns ``{"pid", "module_file"}`` of the old process.
    """
    spec = {
        "entry": entry,
        "checkout": str(checkout),
        "inputs": [str(p) for p in inputs],
        "output": str(output),
        "kwargs": kwargs or {},
    }
    return run_old_program(checkout, _OLD_SIDE, spec, label=entry)


def run_old_program(checkout: pathlib.Path, program: str, spec: dict, *, label: str = "program") -> dict:
    """Run the fixed ``program`` (passed with ``-c``) against the old checkout in its own process, with ``spec`` as its
    one JSON argument. The checkout, and only it, is on ``PYTHONPATH``; the process runs in it. The program prints one
    JSON object on its last line, which is returned. A program that exits non-zero raises ``RuntimeError``.
    """
    r = subprocess.run(  # noqa: S603 -- argv is this interpreter, a fixed program of the caller and its JSON spec
        [sys.executable, "-c", program, json.dumps(spec)],
        cwd=checkout,
        env={**os.environ, "PYTHONPATH": str(checkout)},
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"the old side ({label} at {checkout}) failed:\n{r.stderr[-4000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])
