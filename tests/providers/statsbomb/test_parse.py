"""The StatsBomb 360 parse port -- shape only, never fetch: the caller owns I/O and hands the port already-loaded
payloads. The frames and the areas of a match are tested in ``tests/test_bridge_statsbomb.py``.
"""

from __future__ import annotations

import pytest

from silly_kicks.providers.statsbomb import (
    acting_side_gk_visible,
    defending_gk_visible,
    observed_pitch_fraction,
)

#: Freeze-frame players are ACTOR-relative: `teammate`/`actor`/`keeper`, and no player identity.
_FF = [
    {"teammate": True, "actor": True, "keeper": False, "location": [60.0, 40.0]},
    {"teammate": True, "actor": False, "keeper": True, "location": [6.0, 40.0]},
    {"teammate": False, "actor": False, "keeper": True, "location": [114.0, 40.0]},
]


def test_the_keeper_predicates_answer_different_questions():
    """Which keeper is "the" keeper depends on the action: shots/crosses want the DEFENDING
    keeper, distribution and saves want the ACTING side's -- on a goal kick the keeper IS the
    actor, so the defending predicate excludes them BY CONSTRUCTION."""
    assert defending_gk_visible(_FF) is True
    assert acting_side_gk_visible(_FF) is True
    only_own = [p for p in _FF if p["teammate"]]
    assert defending_gk_visible(only_own) is False
    assert acting_side_gk_visible(only_own) is True


@pytest.mark.repo_guard
def test_the_port_does_not_import_statsbombpy_or_any_fetcher():
    """Shape, never fetch -- the caller owns I/O (providers/sportec/parse.py fetches nothing).

    AST over IMPORTS, not a substring scan of the source: the module docstring MENTIONS
    statsbombpy while explaining why it is absent, and a text scan cannot tell a described
    dependency from a committed one. `test_provenance_wiring.py` already learned this -- its
    rev-parse detector is AST-matched on CALLS for the same reason.
    """
    import ast
    import pathlib

    import silly_kicks.providers.statsbomb.parse as mod

    tree = ast.parse(pathlib.Path(mod.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"statsbombpy", "requests", "urllib", "urllib3", "httpx", "aiohttp"}
    assert not (imported & forbidden), f"the port must not fetch; it imports {sorted(imported & forbidden)}"


@pytest.mark.repo_guard
def test_the_prose_scan_would_have_been_fooled():
    """Non-vacuity for the choice of AST over grep: the docstring DOES contain the token, so a
    substring scan passes only by accident of wording and fails on a correct module."""
    import pathlib

    import silly_kicks.providers.statsbomb.parse as mod

    src = pathlib.Path(mod.__file__).read_text(encoding="utf-8")
    assert "statsbombpy" in src, "docstring no longer explains the absence -- update both tests together"


def test_crc_moves_observed_pitch_fraction_once_the_ratio_is_CLIPPED():
    """ADR-055: the old witness went VACUOUS, and the reason it witnessed is now wrong.

    The retired assertion was ``observed_pitch_fraction(flat) == observed_pitch_fraction(shifted)`` on a
    polygon at x 10-110, y 10-70 -- ENTIRELY INTERIOR to the 120x80 pitch. Under clipping that
    test keeps passing (measured: 0.625 both ways, delta exactly 0.0) while the property it
    witnesses becomes FALSE, because for any polygon crossing the touchline the 0.4375 m
    translation changes the CLIPPED intersection area. A guard that still passes while the
    reasoning under it dissolves is worse than no guard.

    So this asserts BOTH sides. ADR-054 D5's *conclusion* stands -- apply crc -- but its
    supporting argument is no longer "crc is invisible here"; it is **alignment**: players reach
    SPADL through the same ``sb_xy_to_spadl`` WITH crc, so omitting it on the polygon would
    offset the region by 0.4375 m from the players it bounds and put a boundary player outside
    it. That is the reason, and it never depended on the ratio being invariant.
    """
    interior = [10.0, 10.0, 110.0, 10.0, 110.0, 70.0, 10.0, 70.0]
    crossing = [-5.0, 10.0, 110.0, 10.0, 110.0, 70.0, -5.0, 70.0]

    # crc == cell_side(fidelity 1) / 2 == 0.4375, read from the library rather than typed in,
    # so a fidelity change moves the fixture instead of quietly invalidating it.
    from silly_kicks.spadl._sb_coordinates import cell_side

    crc = cell_side(1) / 2

    def shifted(flat):
        return [v - crc for v in flat]

    # Interior: still invariant -- which is exactly why it can no longer carry the argument.
    assert observed_pitch_fraction(interior) == observed_pitch_fraction(shifted(interior))

    # Touchline-crossing: the translation DOES move the clipped ratio. Measured 0.002734375
    # (0.687500000 -> 0.684765625); asserted as a lower bound so float noise cannot satisfy it.
    base = observed_pitch_fraction(crossing)
    moved = observed_pitch_fraction(shifted(crossing))
    assert base != moved
    assert abs(base - moved) > 1e-4, (
        f"crc must measurably move the CLIPPED fraction on a touchline-crossing polygon "
        f"({base} vs {moved}); if it does not, this witness has gone vacuous again"
    )
