"""The lines between the containers of the C4 model are the imports of the code (docs/c4/architecture.dsl).

Each import between two containers, at any depth, has a line in the model; a line with no import is a true relation of
another kind, with its reason in ``_NO_IMPORT``. If this fails: add or remove the line and regenerate
``architecture.html`` with the c4 skill.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.repo_guard

_ROOT = Path(__file__).resolve().parents[1]
_DSL = (_ROOT / "docs" / "c4" / "architecture.dsl").read_text(encoding="utf-8")
_CONTAINERS = dict(re.findall(r'(\w+) = container "([^"]+)"', _DSL))
_PACKAGES = {m[1]: cid for cid, name in _CONTAINERS.items() if (m := re.match(r"silly_kicks\.(\w+)", name))}

#: Lines of the model that are no import, each with its reason.
_NO_IMPORT = {
    ("gkdv", "xthreat"): "the fitted xT is an argument",
    ("shot_stopping", "keeper_identity"): "reads the columns that the caller stamps",
    ("vaep", "xsuccess"): "the fitted model is an argument",
}
#: Modules of ``silly_kicks`` that belong to no container: helpers that every package may import.
_NO_CONTAINER = {
    "_flags",
    "_frame_convention",
    "_frame_index",
    "_group_metrics",
    "_hub_revisions",
    "_missing",
    "_nan_safety",
    "_numba_dispatch",
    "_open_figures",
    "_polygon",
    "_version",
    "_visible_area",
    "backends",
    "calibration_metrics",
    "id_compat",
    "reflection",
    "typed_ids",
}


def _container(module: str) -> str | None:
    """The container of a module; scripts/ is the calibration box, except the two HF boxes."""
    part = [*module.split("."), "", ""]
    if part[0] == "silly_kicks":
        return _PACKAGES.get("feature_glossary" if part[1] == "reporting" else part[1])
    if part[1] == "_stages" or part[1:3] == ["hf_jobs", "executor"]:
        return "stageContract"
    return "campaignCtl" if part[1] == "hf_jobs" else "calibration"


def _imports() -> tuple[set[tuple[str, str]], set[str]]:
    """The edges between containers, and the modules of ``silly_kicks`` with no container that the code imports."""
    files = {
        ".".join(p.relative_to(_ROOT).with_suffix("").parts): p
        for folder in ("silly_kicks", "scripts")
        for p in (_ROOT / folder).rglob("*.py")
    }
    known = {name.removesuffix(".__init__") for name in files}
    edges, loose = set(), set()
    for name, path in files.items():
        source = _container(name)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                parts = name.split(".")[: -node.level] if node.level else []
                base = ".".join([*parts, *filter(None, [node.module])])
                targets = [f"{base}.{a.name}" if f"{base}.{a.name}" in known else base for a in node.names]
            elif isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.Call) and ast.unparse(node.func).endswith("import_module") and node.args:
                targets = [str(node.args[0].value)] if isinstance(node.args[0], ast.Constant) else []
            else:
                continue
            for target in targets:
                full = f"scripts.{target}" if f"scripts.{target}" in known else target  # a bare script name
                if full.split(".")[0] not in ("silly_kicks", "scripts"):
                    continue
                to = _container(full)
                if to is None and "." in full:
                    loose.add(full.split(".")[1])
                elif source and to and source != to:
                    edges.add((source, to))
    return edges, loose


def test_the_lines_of_the_model_are_the_imports_of_the_code():
    edges, loose = _imports()
    drawn = {(a, b) for a, b in re.findall(r"^\s+(\w+) -> (\w+) ", _DSL, re.M) if {a, b} <= set(_CONTAINERS)}
    assert len(edges) >= 60, f"the scan of the imports looks broken: {len(edges)} edges"
    assert not edges - drawn, f"imports with no line in the model: {sorted(edges - drawn)}"
    assert drawn - edges == set(_NO_IMPORT), f"lines with no import, against _NO_IMPORT: {sorted(drawn - edges)}"
    assert loose == _NO_CONTAINER, f"modules of no container, against _NO_CONTAINER: {sorted(loose ^ _NO_CONTAINER)}"
