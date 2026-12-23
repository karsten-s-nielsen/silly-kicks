"""The store of the typed tables of one match (scripts/_typed_store.py, ADR-145)."""

from __future__ import annotations

import ast
import os
import threading
import warnings
import zipfile
from pathlib import Path

import pandas as pd
import pytest

import scripts._typed_store as ts
import silly_kicks
from silly_kicks.bridge import FRAME_TABLES, to_frames

_DATA = Path(__file__).resolve().parents[1] / "datasets"
_DFL = _DATA / "sportec" / "idsse_slice"
_SKILLCORNER = _DATA / "skillcorner" / "open_1886347" / "1886347_"
_GS = _DATA / "gradientsports" / "delivered" / "gradientsports_99998_"
_PATHS = {
    "idsse": {"metadata": _DFL / "info.xml", "events": _DFL / "events.xml", "tracking": _DFL / "positions.xml"},
    "skillcorner": {
        "metadata": f"{_SKILLCORNER}match.json",
        "events": f"{_SKILLCORNER}dynamic_events.csv",
        "tracking": f"{_SKILLCORNER}tracking_extrapolated_cut.jsonl",
    },
    "gradientsports": {
        "metadata": f"{_GS}metadata.json",
        "roster": f"{_GS}roster.json",
        "events": f"{_GS}events.json",
        "tracking": f"{_GS}tracking.jsonl.bz2",
    },
}


def _assert_same(got, want):
    assert sorted(got) == sorted(want)
    for name in want:
        assert got[name].schema.equals(want[name].schema, check_metadata=True), name
        assert got[name].equals(want[name], check_metadata=True), name


@pytest.mark.parametrize("provider", sorted(_PATHS))
def test_the_stored_tables_and_their_frames_are_the_converted_ones(monkeypatch, tmp_path, provider):
    converted = ts.typed_tables(provider, _PATHS[provider], store=None)
    assert list(tmp_path.iterdir()) == []
    ts.typed_tables(provider, _PATHS[provider], store=tmp_path)
    assert [file.name for file in tmp_path.iterdir()] == [ts.STORE_FILE]
    monkeypatch.setattr(ts, "_read", lambda *a: pytest.fail("the reader ran although the store has the match"))
    stored = ts.typed_tables(provider, _PATHS[provider], store=tmp_path)
    _assert_same(stored, converted)
    pd.testing.assert_frame_equal(to_frames(stored), to_frames(converted))


@pytest.fixture
def match(monkeypatch, tmp_path):
    """One match in a cache folder: ``load()`` gives its tables, and ``reads`` counts the conversions."""

    cached = tmp_path / "7"
    raw = {role: cached / role for role in ("metadata", "tracking")}

    class Match:
        folder = cached
        file = cached / ts.STORE_FILE
        paths = raw
        tables = ts._read("gradientsports", _PATHS["gradientsports"])
        reads = 0

        def load(self):
            return ts.typed_tables("gradientsports", self.paths, store=self.folder)

    held = Match()
    held.folder.mkdir()
    for role, path in held.paths.items():
        path.write_bytes(b"the raw file: " + role.encode())

    def read(provider, paths):
        held.reads += 1
        return held.tables

    monkeypatch.setattr(ts, "_read", read)
    held.load()
    held.load()
    assert held.reads == 1
    return held


def _change_a_raw_file(match, monkeypatch, tmp_path):
    file = match.paths["tracking"]
    before = file.stat()
    file.write_bytes(file.read_bytes().replace(b"raw", b"row"))
    os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (file.stat().st_size, file.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def _change_the_reader(match, monkeypatch, tmp_path):
    files = dict(ts._reader_files("gradientsports"))
    copy = tmp_path / "_map.py"
    copy.write_bytes(files["ingest/gradientsports/_map.py"].read_bytes() + b"\n")
    monkeypatch.setattr(ts, "_reader_files", lambda provider: {**files, "ingest/gradientsports/_map.py": copy})


def _change_a_version(match, monkeypatch, tmp_path):
    monkeypatch.setattr("pyarrow.__version__", "0.0.0")


def _change_the_layout(match, monkeypatch, tmp_path):
    monkeypatch.setattr(ts, "_LAYOUT", ts._LAYOUT + 1)


@pytest.mark.parametrize("change", [_change_a_raw_file, _change_the_reader, _change_a_version, _change_the_layout])
def test_a_change_of_what_the_tables_come_from_converts_the_match_again(monkeypatch, tmp_path, match, change):
    change(match, monkeypatch, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # another key is the normal case after a change: no warning
        match.load()
        assert match.reads == 2
        match.load()  # the new file took the place of the old one
        assert match.reads == 2


def _cut(file: Path):
    file.write_bytes(file.read_bytes()[:-400])


def _damage_one_part(file: Path):
    data = bytearray(file.read_bytes())
    with zipfile.ZipFile(file) as held:
        data[held.getinfo("tracking.parquet").header_offset + 5_000] ^= 0xFF
    file.write_bytes(data)


def _leave_out_a_column(file: Path):
    """Parts that can be read, with a table that has not its declared schema."""
    import io

    import pyarrow.parquet as pq

    with zipfile.ZipFile(file) as held:
        parts = {name: held.read(name) for name in held.namelist()}
    part = io.BytesIO()
    pq.write_table(pq.read_table(io.BytesIO(parts["players.parquet"])).drop(["is_goalkeeper"]), part)
    with zipfile.ZipFile(file, "w") as held:
        for name, data in {**parts, "players.parquet": part.getvalue()}.items():
            held.writestr(name, data)


def _leave_out_a_table(file: Path):
    """A whole file without one of the tables that ``tables.json`` names."""
    with zipfile.ZipFile(file) as held:
        parts = {name: held.read(name) for name in held.namelist() if name != "players.parquet"}
    with zipfile.ZipFile(file, "w") as held:
        for name, data in parts.items():
            held.writestr(name, data)


@pytest.mark.parametrize("damage", [_cut, _damage_one_part, _leave_out_a_column, _leave_out_a_table])
def test_a_damaged_file_is_not_read_and_is_replaced(match, damage):
    damage(match.file)
    with pytest.warns(UserWarning, match=r"typed_tables\.zip: the stored tables are damaged") as caught:
        _assert_same(match.load(), match.tables)
    assert len(caught) == 1 and match.reads == 2
    _assert_same(match.load(), match.tables)
    assert match.reads == 2


def test_the_temporary_file_of_a_stopped_write_is_not_read(match):
    part = match.folder / f".tmp-{ts.STORE_FILE}.1234.part"
    match.file.rename(part)
    match.load()
    assert match.reads == 2 and part.exists()


def test_two_loads_at_the_same_time_get_the_same_tables_and_leave_a_whole_file(monkeypatch, match):
    match.file.unlink()
    together, got = threading.Barrier(2), []

    def read(provider, paths):
        together.wait(timeout=30)  # both loads found no file
        return match.tables

    monkeypatch.setattr(ts, "_read", read)
    threads = [threading.Thread(target=lambda: got.append(match.load())) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(got) == 2
    for tables in (*got, match.load()):  # the third load reads the file: the reader would wait for a second one
        _assert_same(tables, match.tables)
    assert [file.name for file in match.folder.glob("*typed_tables*")] == [ts.STORE_FILE]


def test_a_folder_that_takes_no_write_gives_the_tables_and_one_warning(monkeypatch, match):
    match.file.unlink()

    def refuse(path, data):
        raise PermissionError(13, "read only")

    monkeypatch.setattr(ts, "_write_bytes_atomically", refuse)
    with pytest.warns(UserWarning, match="the typed tables are not stored .PermissionError") as caught:
        _assert_same(match.load(), match.tables)
    assert len(caught) == 1 and not match.file.exists()


# --------------------------------------------------------------------------------------
# The key has each source file of a reader
# --------------------------------------------------------------------------------------
_PACKAGE = Path(silly_kicks.__file__).parent


def _library_imports(file: Path) -> dict[str, set[str]]:
    """Each module of the library that ``file`` imports when it runs, with the names that it takes."""
    tree = ast.parse(file.read_text(encoding="utf-8"))
    skipped = {
        id(node)
        for block in ast.walk(tree)
        if isinstance(block, ast.If) and ast.unparse(block.test) == "TYPE_CHECKING"
        for node in ast.walk(block)
    }
    here = file.relative_to(_PACKAGE.parent).with_suffix("").parts
    found: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        if isinstance(node, ast.ImportFrom):
            base = [*here[: -node.level], *filter(None, [node.module])] if node.level else [node.module or ""]
            found.setdefault(".".join(base), set()).update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                found.setdefault(alias.name, set())
    return {module: names for module, names in found.items() if module.split(".")[0] == "silly_kicks"}


_DERIVATION = "silly_kicks.providers.sportec._event_derivation"
_DFL_TABLES = "silly_kicks.providers.sportec._dfl_tables"
_OUTSIDE_INGEST = {
    "idsse": {
        _DFL_TABLES: {"_SECTION_TO_PERIOD"},
        _DERIVATION: {"_collect_kickoffs", "_dfl_actor_rule", "_period_outcome"},
    },
    "skillcorner": {"silly_kicks.spadl.skillcorner": {"_PERIOD_START_SECONDS"}},
    "gradientsports": {},
}


@pytest.mark.repo_guard
@pytest.mark.parametrize("provider", sorted(ts._READER_SOURCE))
def test_the_key_has_each_module_that_the_reader_imports(provider):
    """A new import fails here until its module is in ``_READER_SOURCE``."""
    folder, outside = ts._READER_SOURCE[provider]
    others = {
        f"silly_kicks.ingest.{p.name}"
        for p in (_PACKAGE / "ingest").iterdir()
        if (p / "__init__.py").exists() and p.name != folder
    }
    found: dict[str, set[str]] = {}
    for name, file in ts._reader_files(provider).items():
        if name.startswith("ingest/"):
            for module, names in _library_imports(file).items():
                assert not any(module == o or module.startswith(f"{o}.") for o in others), (name, module)
                if module.split(".")[:2] != ["silly_kicks", "ingest"]:
                    found.setdefault(module, set()).update(names)
    assert found == _OUTSIDE_INGEST[provider]
    assert {f"silly_kicks.{path.removesuffix('.py').replace('/', '.')}" for path in outside} == set(found)


@pytest.mark.repo_guard
def test_the_modules_outside_ingest_bring_no_other_module_into_the_tables():
    sportec = _PACKAGE / "providers" / "sportec"
    assert _library_imports(sportec / "_dfl_tables.py") == {}
    assert set(_library_imports(sportec / "_event_derivation.py")) == {_DFL_TABLES}
    tree = ast.parse((_PACKAGE / "spadl" / "skillcorner.py").read_text(encoding="utf-8"))
    (value,) = [
        node.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign | ast.Assign)
        and "_PERIOD_START_SECONDS" in ast.unparse(node).split("=")[0]
        and node.value is not None
    ]
    assert not [node for node in ast.walk(value) if isinstance(node, ast.Name | ast.Call)]  # numbers only


@pytest.mark.parametrize("provider", sorted(_PATHS))
def test_a_hit_gives_the_table_names_and_the_tables_of_a_miss(monkeypatch, tmp_path, provider):
    """No result depends on whether there is a store (the module docstring): a hit gives each table that the reader
    gave, for the actions as for the frames."""
    miss = ts.typed_tables(provider, _PATHS[provider], store=tmp_path)
    monkeypatch.setattr(ts, "_read", lambda *a: pytest.fail("the reader ran although the store has the match"))
    hit = ts.typed_tables(provider, _PATHS[provider], store=tmp_path)
    assert sorted(hit) == sorted(miss)
    assert set(miss) > set(FRAME_TABLES)  # non-vacuity: the reader gives more tables than the frames read
    for name in miss:
        assert hit[name].schema.equals(miss[name].schema, check_metadata=True), name
        assert hit[name].equals(miss[name], check_metadata=True), name
