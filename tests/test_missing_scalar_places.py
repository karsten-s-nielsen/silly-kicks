"""The scalar reader ``float_value`` is used at named places only (ADR-141).

A batch function reads a period or a time column once, through ``float_values`` or ``float_columns``. The scalar form
is for one frame or one value. A new use of ``float_value`` fails here until it is named with its reason.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import silly_kicks

_ROOT = pathlib.Path(silly_kicks.__file__).resolve().parent

#: (module, enclosing function) -> the reason that the scalar form is right there
_PLACES = {
    ("tracking/_xcross_attempt.py", "_extract_xcross_features"): "a per-frame function: its input is one frame",
    ("tracking/_ghost_gk.py", "extract_ghost_gk_features"): "a per-frame function: its input is one frame",
    ("coordination/_signals.py", "_build_coordination_signals"): "one value per group: the period in its key",
    ("coordination/_windows.py", "_f"): "one value of one window",
    ("coordination/_windows.py", "_i"): "one value of one window",
    ("coordination/_windows.py", "_period_key"): "one value of one period",
    ("causal/opportunities.py", "build_opportunities"): "one value per group: the (game, period) group's period",
    ("tracking/_stoppages.py", "with_stoppage_state"): "one value per group: the (game, period) group's period",
    ("tracking/_stoppages.py", "stoppage_summary"): "one value per group: the period of a group of labels",
    ("tracking/_ball_contact.py", "first_contact_in_window"): "one value: the period that the caller names",
    ("tracking/defensive_credit/_resolution.py", "resolve_responsible_defenders"): (
        "one value: the action's period, on the path with no prebuilt frame groups"
    ),
}


def _uses(path: pathlib.Path) -> list[tuple[str, str]]:
    """Each load of the name ``float_value`` in ``path`` (a call or a reference), with its enclosing function."""
    rel = path.relative_to(_ROOT).as_posix()
    found: list[tuple[str, str]] = []

    def walk(node: ast.AST, owner: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, child.name)
                continue
            name = child.id if isinstance(child, ast.Name) else child.attr if isinstance(child, ast.Attribute) else None
            if name == "float_value" and isinstance(getattr(child, "ctx", None), ast.Load):
                found.append((rel, owner))
            walk(child, owner)

    walk(ast.parse(path.read_text(encoding="utf-8")), "<module>")
    return found


@pytest.mark.repo_guard
def test_the_scalar_reader_is_used_at_the_named_places_only():
    uses = sorted(use for path in sorted(_ROOT.rglob("*.py")) if path.name != "_missing.py" for use in _uses(path))
    assert uses == sorted(_PLACES)
