"""Cross-commit reuse with no stale reuse (refit spec 5.9).

The prep, study, cv, select and fit stages of the xShot and xCross trainers, and the refs, hpo and fit stages of
xsuccess, carry a ``cross_commit_version`` and declare (ADR-056 ``declare_inputs``) the digest of every repo module
their trainer can run and of ``uv.lock``. So a commit that changes neither keeps their identity (their units are
reused), and a change to any declared input, any module of the closure, the lock or an upstream column moves it.
The closure is static (every import statement, at module and at function level, with each package's
``__init__``); the import-time and the toy-run checks below fail the gate when a stage runs a repo module that the
closure does not hold.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import re
import subprocess
import sys

import pytest

from scripts import _input_contract as ic
from scripts._stages import build_parser, compute_tokens
from scripts._toy_corpora import TOY_OPEN_DATA, TOY_PARAMS

#: The stages that reuse across commits, per trainer. `select` (xShot, xCross) and `refs` (xsuccess) join the named
#: five because `fit` needs `select`, and `extract`/`hpo` need `refs`: a commit-keyed upstream would move them.
CROSS = {
    "scripts.train_xshot_occurrence": ("prep", "study", "cv", "select", "fit"),
    "scripts.train_xcross_attempt": ("prep", "study", "cv", "select", "fit"),
    "scripts.train_xsuccess": ("refs", "hpo", "fit"),
}
#: The 4.77.1 trap: the symbol an upstream extract declares its column set from (module, attribute).
#: Where each trainer reads its upstream column set: a module attribute, or (since 4.148.0) the faithful names of the
#: model's public training record, `silly_kicks.tracking.XSHOT_TRAINING` / `XCROSS_TRAINING` (`feature_names`).
UPSTREAM_COLUMNS = {
    "scripts.train_xshot_occurrence": ("silly_kicks.tracking", "XSHOT_TRAINING"),
    "scripts.train_xcross_attempt": ("silly_kicks.tracking", "XCROSS_TRAINING"),
    "scripts.train_xsuccess": ("scripts.train_xsuccess", "XS"),  # the trainer's name for XSUCCESS_TRAINING
}
_DATASET = {"name": "toy", "revision": "0" * 40}


def _params(mod: str) -> dict:
    pipe = importlib.import_module(mod).PIPELINE
    ns = build_parser(pipe).parse_args([*TOY_PARAMS[mod], "--plan", "--store", "unused"])
    return {p.name: getattr(ns, p.name) for p in pipe.params}


def _tokens(mod: str, *, code_id: str = "c1", params: dict | None = None) -> dict[str, str]:
    pipe = importlib.import_module(mod).PIPELINE
    ids = {"probe_dataset": {"name": "toyprobe", "revision": "1" * 40}}
    return compute_tokens(pipe, params or _params(mod), code_id, _DATASET, dataset_identities=ids)[1]


@pytest.fixture(autouse=True)
def _fresh_digests():
    ic.clear_digest_cache()
    yield
    ic.clear_digest_cache()


@pytest.mark.parametrize("mod", sorted(CROSS))
def test_cross_commit_stages_carry_a_version_and_a_code_declaration(mod):
    pipe = importlib.import_module(mod).PIPELINE
    for name in CROSS[mod]:
        st = pipe.stage(name)
        assert st.cross_commit_version == f"{pipe.name.split('_')[0]}-{name}-1", name
        assert st.declare is not None
        declared = st.declare(_params(mod))
        assert declared["code"] == ic.code_digest(mod) and declared["lock"] == ic.lock_digest()


@pytest.mark.parametrize("mod", sorted(CROSS))
def test_an_unrelated_commit_keeps_the_identity(mod):
    a, b = _tokens(mod, code_id="c1"), _tokens(mod, code_id="c2")
    assert {n: a[n] for n in CROSS[mod]} == {n: b[n] for n in CROSS[mod]}
    commit_keyed = [
        n
        for n in a
        if n not in CROSS[mod] and importlib.import_module(mod).PIPELINE.stage(n).cross_commit_version is None
    ]
    assert all(a[n] != b[n] for n in commit_keyed)  # non-vacuous: a commit-keyed stage still moves


@pytest.mark.parametrize("mod", sorted(CROSS))
def test_each_declared_input_changes_the_identity_or_fails_the_gate(mod, monkeypatch):
    base = _tokens(mod)
    closure = ic.code_closure(mod)
    assert f"{mod.replace('.', '/')}.py" in closure and "scripts/_stages.py" in closure
    real = ic._file_sha
    for rel in closure:  # every module the trainer can run: a one-byte change moves every cross-commit stage
        ic.clear_digest_cache()
        monkeypatch.setattr(ic, "_file_sha", lambda r, rel=rel: real(r) if r != rel else "mutated")
        moved = _tokens(mod)
        assert all(moved[n] != base[n] for n in CROSS[mod]), rel
    monkeypatch.setattr(ic, "_file_sha", real)
    ic.clear_digest_cache()
    monkeypatch.setattr(ic, "_lock_bytes", lambda: b"another lock")
    assert all(_tokens(mod)[n] != base[n] for n in CROSS[mod])  # the third-party versions
    monkeypatch.undo()
    ic.clear_digest_cache()
    pipe = importlib.import_module(mod).PIPELINE
    params = _params(mod)
    for name in CROSS[mod]:  # each declared parameter of each stage moves that stage
        for p in pipe.stage(name).params:
            other = dict(params)
            other[p] = _another(params[p])
            assert _tokens(mod, params=other)[name] != base[name], (name, p)
    # the 4.77.1 trap: an upstream column set changes and no version moves
    owner, attr = UPSTREAM_COLUMNS[mod]
    module = importlib.import_module(owner)
    target = getattr(module, attr)  # the public training record
    if isinstance(target.feature_names, dict):  # a two-arm record: its faithful names
        monkeypatch.setitem(target.feature_names, "faithful", (*target.feature_names["faithful"], "a_new_column"))
    else:  # a frozen one-arm record: a copy with one more column, where the trainer reads it
        new = dataclasses.replace(target, feature_names=(*target.feature_names, "a_new_column"))
        monkeypatch.setattr(module, attr, new)
    trapped = _tokens(mod)
    assert all(trapped[n] != base[n] for n in CROSS[mod] if n != "refs")


def _another(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1
    if value is None:
        return 0.5
    return f"{value}-other"


_IMPORT = re.compile(r"^import time:\s+\d+\s+\|\s+\d+\s+\|\s+(?P<name>[\w.]+)\s*$")


def _imported_repo_modules(stderr: str) -> set[str]:
    names = {m["name"] for line in stderr.splitlines() if (m := _IMPORT.match(line))}
    out: set[str] = set()
    for name in names:
        if name.split(".")[0] in ("scripts", "silly_kicks"):
            rel = ic.module_path(name)
            if rel is not None:
                out.add(rel)
    return out


@pytest.mark.parametrize("mod", sorted(CROSS))
def test_the_closure_holds_every_module_the_trainer_imports(mod):
    env = {**os.environ, "PYTHONPROFILEIMPORTTIME": "1"}
    p = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True, env=env, check=True)  # noqa: S603
    imported = _imported_repo_modules(p.stderr)
    assert imported, "non-vacuous: the import trace names repo modules"
    assert imported <= set(ic.code_closure(mod)), sorted(imported - set(ic.code_closure(mod)))


@pytest.mark.slow  # one serial toy run per trainer (ADR-023)
@pytest.mark.parametrize("mod", sorted(CROSS))
def test_the_closure_holds_every_module_a_toy_run_imports(mod, tmp_path):
    from scripts._toy_corpora import build_toy_for

    if mod in TOY_OPEN_DATA:  # an open-data trainer reads StatsBomb through statsbombpy (the `hfjobs` group only)
        pytest.importorskip("statsbombpy")
    data = build_toy_for(mod, tmp_path / "data")
    env = {**os.environ, "PYTHONPROFILEIMPORTTIME": "1"}  # inherited by every worker process
    argv = [sys.executable, "-m", mod, *TOY_PARAMS[mod], "--store", str(tmp_path / "s"), "--data-root", str(data)]
    p = subprocess.run([*argv, "--allow-dirty", "--run-all", "--workers", "1"], capture_output=True, text=True, env=env)  # noqa: S603
    assert p.returncode == 0, p.stderr[-4000:]
    imported = _imported_repo_modules(p.stderr)
    assert imported <= set(ic.code_closure(mod)), sorted(imported - set(ic.code_closure(mod)))
