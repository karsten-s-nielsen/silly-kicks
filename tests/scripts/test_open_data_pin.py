"""Decision P6: StatsBomb open data is read at ONE pinned commit.

The tests run the pin against a stand-in ``statsbombpy`` (its ``config.OPEN_DATA_PATHS`` in statsbombpy's own URL form),
so every CI leg runs them: statsbombpy is installed in the slow job only. monkeypatch takes the stand-in out of
``sys.modules`` after each test, so no test saves or restores a URL.
"""

from __future__ import annotations

import sys
import types

import pytest

from scripts import _sb_open_data as O

REV = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
_MASTER = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
_OWN = {
    "competitions": f"{_MASTER}/competitions.json",
    "matches": f"{_MASTER}/matches/{{competition_id}}/{{season_id}}.json",
    "lineups": f"{_MASTER}/lineups/{{match_id}}.json",
    "events": f"{_MASTER}/events/{{match_id}}.json",
    "frames": f"{_MASTER}/three-sixty/{{match_id}}.json",
}


@pytest.fixture
def config(monkeypatch):
    """A stand-in ``statsbombpy`` with statsbombpy's own URLs (1.22.0's form), and neither pin variable set."""
    stand_in = types.ModuleType("statsbombpy.config")
    stand_in.OPEN_DATA_PATHS = dict(_OWN)  # type: ignore[attr-defined]
    package = types.ModuleType("statsbombpy")
    package.config = stand_in  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "statsbombpy", package)
    monkeypatch.setitem(sys.modules, "statsbombpy.config", stand_in)
    monkeypatch.delenv(O.OPEN_DATA_REVISION_ENV, raising=False)
    monkeypatch.delenv(O.OPEN_DATA_BASE_ENV, raising=False)
    return stand_in


def test_pin_rewrites_every_open_data_url(config):
    assert O.pin_open_data_revision(REV) == REV
    assert all(f"/open-data/{REV}/data/" in u for u in config.OPEN_DATA_PATHS.values())
    assert O.pin_open_data_revision(REV) == REV  # idempotent
    assert all(f"/open-data/{REV}/data/" in u for u in config.OPEN_DATA_PATHS.values())


def test_pin_reads_the_environment(monkeypatch, config):
    monkeypatch.setenv(O.OPEN_DATA_REVISION_ENV, REV)
    O.assert_statsbomb_open_data_mode()
    assert all(REV in u for u in config.OPEN_DATA_PATHS.values())


def test_unset_environment_leaves_the_urls_alone(config):
    O.assert_statsbomb_open_data_mode()
    assert config.OPEN_DATA_PATHS == _OWN


def test_a_non_sha_revision_is_refused(config):
    with pytest.raises(ValueError, match="40-hex"):
        O.pin_open_data_revision("master")


def test_an_earlier_base_pin_does_not_stay(monkeypatch, config):
    """The URLs are a function of the environment at each call: a base pin, then the variable gone.

    The pin state is read from the config of the ``statsbombpy`` that an import returns now, so a later stand-in
    ``statsbombpy`` without that config (a test's fake module) is left alone, as the guard says.
    """
    monkeypatch.setenv(O.OPEN_DATA_BASE_ENV, "http://127.0.0.1:9")
    O.assert_statsbomb_open_data_mode()
    assert all(u.startswith("http://127.0.0.1:9/data/") for u in config.OPEN_DATA_PATHS.values())
    monkeypatch.delenv(O.OPEN_DATA_BASE_ENV)
    O.assert_statsbomb_open_data_mode()
    assert config.OPEN_DATA_PATHS == _OWN  # statsbombpy's own URLs again
    assert O.pin_open_data_revision(REV) == REV
    assert all(f"/open-data/{REV}/data/" in u for u in config.OPEN_DATA_PATHS.values())
    # The pinned config stays in sys.modules, and a fake statsbombpy without it comes in (the shape of
    # test_sb_open_data_refs' fake): the guard must not import a config from the fake.
    monkeypatch.setitem(sys.modules, "statsbombpy", types.SimpleNamespace(sb=None))
    O.assert_statsbomb_open_data_mode()
    assert all(f"/open-data/{REV}/data/" in u for u in config.OPEN_DATA_PATHS.values())  # not touched


@pytest.mark.repo_guard
def test_every_statsbombpy_reader_pins_the_open_data_first():
    """ADR-128 decision P6 (owner ruling 2026-12-04): a function in scripts/ that imports statsbombpy's ``sb`` calls
    ``assert_statsbomb_open_data_mode()`` before its first ``sb`` read, so it reads the pinned commit, never the private
    API. ``_sb_open_data.py`` defines the guard; its own readers sit behind its guarded entry points."""
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "scripts"
    readers, unguarded = [], []
    for path in sorted(root.rglob("*.py")):
        if path.name == "_sb_open_data.py":
            continue
        for fn in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            nodes = list(ast.walk(fn))
            if not any(isinstance(n, ast.ImportFrom) and n.module == "statsbombpy" for n in nodes):
                continue
            name = f"{path.relative_to(root).as_posix()}::{fn.name}"
            readers.append(name)
            guard = [
                n.lineno
                for n in nodes
                if isinstance(n, ast.Call)
                and getattr(n.func, "id", getattr(n.func, "attr", None)) == "assert_statsbomb_open_data_mode"
            ]
            reads = [n.lineno for n in nodes if isinstance(n, ast.Attribute) and getattr(n.value, "id", None) == "sb"]
            if not guard or (reads and min(guard) > min(reads)):
                unguarded.append(name)
    assert readers  # the rule has a population (ADR-051: no vacuous gate)
    assert not unguarded, unguarded


def test_the_stand_in_holds_statsbombpys_own_urls():
    """The stand-in's URLs are the installed statsbombpy's own (owner ruling 2026-12-04: every CI job that collects the
    tests installs statsbombpy at uv.lock's version, so this test runs unmarked). The pin keeps the real module's own
    URLs on it once it has pinned, so a pin made earlier in the process does not change what is compared."""
    config = pytest.importorskip("statsbombpy.config")
    own = getattr(config, O._PRISTINE_ATTR, None) or dict(config.OPEN_DATA_PATHS)
    assert own == _OWN
