"""The shared shot geometry leaf, `silly_kicks._shot_geometry`: one open-goal implementation that xShot and the library
xG both read, and the import direction around it (the library xG spec,
docs/superpowers/specs/2026-11-23-library-xg-model-design.md, sections 5.1 and 5.2)."""

from __future__ import annotations

import ast
import math
import pathlib

import numpy as np
import pytest

from silly_kicks import _shot_geometry as geo

_SK = pathlib.Path(__file__).resolve().parents[1] / "silly_kicks"


def test_open_goal_fraction_has_one_implementation():
    from silly_kicks.tracking import _xshot_occurrence as xs

    assert xs._open_goal_fraction is geo.open_goal_fraction


def _shadow_bounds(ball: tuple[float, float], defender: tuple[float, float]) -> tuple[float, float]:
    """The goal-line interval a defender circle shades, by the tangent angles (written apart from the library)."""
    bx, by = ball
    dx, dy = defender
    phi = math.atan2(by - dy, bx - dx)  # the bearing from the ball to the defender, measured from the -x axis
    half = math.asin(geo.DEFENDER_RADIUS / math.hypot(bx - dx, by - dy))
    ys = sorted(by - bx * math.tan(a) for a in (phi - half, phi + half))
    return ys[0], ys[1]


def test_open_goal_fraction_values():
    ball = (20.0, 34.0)
    assert geo.open_goal_fraction(ball, np.empty((0, 2))) == 1.0
    # a defender on the line from the ball to the goal centre: its whole shadow is inside the mouth
    lo, hi = _shadow_bounds(ball, (10.0, 34.0))
    assert geo.open_goal_fraction(ball, np.array([[10.0, 34.0]])) == pytest.approx(1.0 - (hi - lo) / 7.32, abs=1e-12)
    # a defender on the line from the ball to the near post: the shadow is cut at the post
    post_y = 34.0 - 7.32 / 2.0
    dy = 34.0 - (34.0 - post_y) * (20.0 - 10.0) / 20.0
    lo, hi = _shadow_bounds(ball, (10.0, dy))
    assert lo < post_y < hi
    covered = hi - post_y
    assert geo.open_goal_fraction(ball, np.array([[10.0, dy]])) == pytest.approx(1.0 - covered / 7.32, abs=1e-12)


def _imports(tree: ast.AST) -> list[tuple[str, int]]:
    """``(module, level)`` of every import in the tree, at any depth."""
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((a.name, 0) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.append((node.module or "", node.level))
    return out


def test_shot_geometry_imports_no_tracking():
    tree = ast.parse((_SK / "_shot_geometry.py").read_text(encoding="utf-8"))
    bad = [m for m, level in _imports(tree) if m.startswith(("silly_kicks.tracking", "silly_kicks.xg")) or level > 0]
    assert not bad, bad


def test_tracking_never_imports_xg():
    bad = []
    for path in sorted((_SK / "tracking").rglob("*.py")):
        for module, level in _imports(ast.parse(path.read_text(encoding="utf-8"))):
            depth = len(path.relative_to(_SK).parts) - 1  # the package depth below silly_kicks
            relative_xg = level > 0 and level == depth + 1 and module.split(".")[0] == "xg"
            if module.startswith("silly_kicks.xg") or relative_xg:
                bad.append(f"{path.relative_to(_SK)}: {module}")
    assert not bad, bad


def test_xg_imports_tracking_only_inside_functions():
    bad = []
    files = sorted((_SK / "xg").glob("*.py"))
    assert len(files) >= 3, files  # non-vacuity: the walk sees the package's modules
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:  # module level only; a function body may import tracking
            for module, level in _imports(node) if isinstance(node, (ast.Import, ast.ImportFrom)) else []:
                if module.startswith("silly_kicks.tracking") or (level == 1 and module.startswith("tracking")):
                    bad.append(f"{path.name}: {module}")
    assert not bad, bad
