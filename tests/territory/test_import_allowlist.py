"""territory is EVENT-ONLY: never imports silly_kicks.tracking; nothing imports territory.

AST module-level check (mirrors tests/shot_stopping/test_import_allowlist.py). Allowed silly-kicks deps:
silly_kicks.spadl (config), silly_kicks.id_compat, silly_kicks.xthreat (the injected model type). Each
detector carries a planted-violation meta-test.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import silly_kicks
import silly_kicks.territory  # must import cleanly

pytestmark = pytest.mark.repo_guard

ROOT = pathlib.Path(silly_kicks.__file__).resolve().parent
TERRITORY = ROOT / "territory"
_BANNED_PREFIX = "silly_kicks.tracking"


def _imported_modules(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
        elif isinstance(node, ast.Import):
            mods.extend(a.name for a in node.names)
    return mods


def _is_banned(m: str) -> bool:
    return m == _BANNED_PREFIX or m.startswith(_BANNED_PREFIX + ".")


def _imports_territory(path: pathlib.Path) -> bool:
    return any(m == "silly_kicks.territory" or m.startswith("silly_kicks.territory.") for m in _imported_modules(path))


def test_territory_never_imports_tracking():
    offenders = {
        py.relative_to(TERRITORY).as_posix(): [m for m in _imported_modules(py) if _is_banned(m)]
        for py in sorted(TERRITORY.rglob("*.py"))
    }
    offenders = {k: v for k, v in offenders.items() if v}
    assert not offenders, f"{offenders}: territory is event-only -- must NEVER import silly_kicks.tracking."


#: The ONE sanctioned importer of territory: territorial_defense reuses the trimmed defensive hull
#: (``build_trimmed_hull``/``Hull``) as Arm B's membership test -- the single-source of the hull
#: definition (ADR-090 / TF-54b Decision 4). territory stays a leaf otherwise.
_SANCTIONED_TERRITORY_IMPORTERS = ("territorial_defense/",)  # relative to the silly_kicks package dir (ROOT)


def test_only_territorial_defense_imports_territory():
    offenders = []
    for py in sorted(ROOT.rglob("*.py")):
        if py.is_relative_to(TERRITORY) or not _imports_territory(py):
            continue
        rel = py.relative_to(ROOT).as_posix()
        if any(rel.startswith(s) for s in _SANCTIONED_TERRITORY_IMPORTERS):
            continue
        offenders.append(rel)
    assert not offenders, (
        f"{offenders}: only territorial_defense may import territory (the ADR-090 hull single-source); "
        "territory is otherwise a leaf metric."
    )


def test_public_surface_exists():
    from silly_kicks.territory import compute_territorial_dominance  # noqa: F401


def test_banned_detector_fires_on_planted_violation(tmp_path):
    planted = tmp_path / "_p.py"
    planted.write_text("from silly_kicks.tracking import add_das\n", encoding="utf-8")
    assert any(_is_banned(m) for m in _imported_modules(planted))
    planted.write_text("from silly_kicks.xthreat import values_at_points\n", encoding="utf-8")
    assert not any(_is_banned(m) for m in _imported_modules(planted))
