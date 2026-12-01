"""One goal predicate for the library (action-time repair spec r15 section 4.12; record plan Task 3).

A goal is a successful shot-class row (``shot``, ``shot_penalty``, ``shot_freekick``); an own goal is any row whose
result is ``owngoal`` (converters emit own goals as ``bad_touch``). The masks read ``type_id``, else ``type_name``.
"""

from __future__ import annotations

import pandas as pd

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import goal_mask, owngoal_mask

_T = spadlconfig.actiontype_id
_R = spadlconfig.result_id

_ROWS = [
    ("shot", "success", True, False),
    ("shot_penalty", "success", True, False),
    ("shot_freekick", "success", True, False),
    ("shot", "fail", False, False),
    ("pass", "success", False, False),
    ("bad_touch", "owngoal", False, True),
    ("pass", "owngoal", False, True),
]


def _table(*, with_ids: bool, with_names: bool) -> pd.DataFrame:
    cols: dict[str, list] = {}
    if with_ids:
        cols["type_id"] = [_T[t] for t, *_ in _ROWS]
        cols["result_id"] = [_R[r] for _, r, *_ in _ROWS]
    if with_names:
        cols["type_name"] = [t for t, *_ in _ROWS]
        cols["result_name"] = [r for _, r, *_ in _ROWS]
    return pd.DataFrame(cols)


def test_goal_mask_shot_types() -> None:
    assert goal_mask(_table(with_ids=True, with_names=False)).tolist() == [g for *_, g, _ in _ROWS]


def test_owngoal_any_type() -> None:
    assert owngoal_mask(_table(with_ids=True, with_names=False)).tolist() == [o for *_, o in _ROWS]


def test_type_id_and_type_name_agree() -> None:
    by_id = _table(with_ids=True, with_names=False)
    by_name = _table(with_ids=False, with_names=True)
    assert goal_mask(by_id).tolist() == goal_mask(by_name).tolist()
    assert owngoal_mask(by_id).tolist() == owngoal_mask(by_name).tolist()


def test_masks_treat_a_missing_result_as_no_goal() -> None:
    table = pd.DataFrame(
        {
            "type_id": pd.array([_T["shot"], _T["bad_touch"], _T["shot"]], dtype="Int64"),
            "result_id": pd.array([pd.NA, pd.NA, _R["success"]], dtype="Int64"),
        }
    )
    assert goal_mask(table).dtype == bool
    assert owngoal_mask(table).dtype == bool
    assert goal_mask(table).tolist() == [False, False, True]
    assert owngoal_mask(table).tolist() == [False, False, False]


def test_masks_keep_the_index() -> None:
    table = _table(with_ids=True, with_names=False)
    table = table.set_axis(pd.RangeIndex(100, 100 + len(table)), axis=0)
    assert goal_mask(table).index.equals(table.index)
    assert owngoal_mask(table).index.equals(table.index)


def _match_rows(rows, *, game_id=1):
    """SPADL rows ``(period, t, team, type_name, result_name, xg)`` of one match (the goal-rule fixtures)."""
    import pandas as pd

    from silly_kicks.spadl import config as spc

    return pd.DataFrame(
        [
            {"game_id": game_id, "action_id": i, "period_id": p, "time_seconds": t, "team_id": team,
             "player_id": 7, "type_id": spc.actiontype_id[ty], "result_id": spc.result_id[res], "bodypart_id": 0,
             "start_x": 80.0, "start_y": 34.0, "end_x": 90.0, "end_y": 34.0, "xg": xg}
            for i, (p, t, team, ty, res, xg) in enumerate(rows)
        ]
    )  # fmt: skip


#: A 1-1 match (a shot goal for team 1, an own goal on a bad touch by team 1 for team 2) decided on penalties.
_SHOOTOUT_MATCH = [
    (1, 100.0, 1, "shot", "success", 0.4),
    (1, 200.0, 2, "shot", "fail", 0.1),
    (2, 300.0, 1, "bad_touch", "owngoal", float("nan")),
    (5, 1.0, 1, "shot_penalty", "success", 0.76),
    (5, 2.0, 2, "shot_penalty", "fail", 0.76),
    (5, 3.0, 1, "shot_penalty", "success", 0.76),
]


def test_in_match_mask_is_a_present_period_that_is_not_the_shootout():
    import pandas as pd

    from silly_kicks.spadl._goals import in_match_mask

    assert in_match_mask(pd.DataFrame({"period_id": [1, 5, None, 4]})).tolist() == [True, False, False, True]
    assert in_match_mask(pd.DataFrame({"x": [1, 2]})).tolist() == [True, True]


def test_match_goal_counts_reads_the_match_rows_and_the_library_rule():
    from silly_kicks.spadl._goals import match_goal_counts

    assert match_goal_counts(_match_rows(_SHOOTOUT_MATCH)) == {1: 1, 2: 1}


def test_match_goal_counts_two_spellings_of_one_team_are_one_team():
    """A team spelled two ways (366 and "366", ADR-019) is one team, under its first spelling in row order: its goals
    add up, and an own goal by its opponent still reaches it (the opponent has exactly one other team)."""
    from silly_kicks.spadl._goals import match_goal_counts

    m = _match_rows(
        [
            (1, 100.0, 366, "shot", "success", 0.4),
            (1, 200.0, "366", "shot", "success", 0.3),
            (2, 300.0, 7, "bad_touch", "owngoal", float("nan")),
            (2, 400.0, 7, "shot", "success", 0.2),
        ]
    )
    m["team_id"] = m["team_id"].astype(object)
    counts = match_goal_counts(m)
    assert counts == {366: 3, 7: 1}
    assert [type(k) for k in counts] == [int, int]


def test_match_goal_counts_one_type_ids_keep_their_raw_keys():
    """A one-type team column (no two spellings possible) keys by its raw ids, a team with no goal included."""
    from silly_kicks.spadl._goals import match_goal_counts

    m = _match_rows([(1, 100.0, "b", "shot", "fail", 0.1), (1, 200.0, "a", "shot", "success", 0.3)])
    assert match_goal_counts(m) == {"b": 0, "a": 1}


#: The shared names of the shoot-out rule (spadl/_goals.py).
_SHOOTOUT_SHARED = {"SHOOTOUT_PERIOD", "in_match_mask"}

#: Readers that keep their own shoot-out period on purpose, each with its reason. Keyed by (path, the whole
#: expression as `ast.unparse` writes it), so an exception covers that one expression only.
_SHOOTOUT_EXCEPTIONS: dict[tuple[str, str], str] = {
    ("silly_kicks/shot_stopping/_compute.py", "actions['period_id'].ne(params.shootout_period_id)"): (
        "main's public, configurable ShotStoppingParams.shootout_period_id; its default reads SHOOTOUT_PERIOD"
    ),
    ("silly_kicks/spadl/opta.py", "events.period_id > 4"): (
        "the Opta clock's offsets per period start, not a test of the match"
    ),
}


def _shootout_copies(root) -> list[tuple[str, int, str, str]]:
    """Each place under ``root`` (outside ``spadl/_goals.py``) that holds its own copy of the shoot-out rule:
    ``(path, line, operand, expression)``. The forms: a constant named like ``SHOOTOUT``/``SHOOT_OUT`` (plain or
    annotated) set to an int; a period compared (any comparison operator, or ``.eq``/``.ne``/``.lt``/``.le``/``.gt``/
    ``.ge``) with the constant 5, the constant 4 under an ordering operator, or a shoot-out name that is not the shared
    one; ``.isin`` of a period with 5 or with exactly the in-match periods 1-4. Not scanned: a tuple such as
    ``in (5,)``, ``np.isin``, query strings."""
    import ast
    import pathlib

    root = pathlib.Path(root)

    def shootout_name(node) -> str | None:
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
        if name is None or name in _SHOOTOUT_SHARED or "SHOOTOUT" not in name.upper().replace("_", ""):
            return None
        return ast.unparse(node)

    def int_value(node) -> int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        return None

    def operand(node, *, ordering: bool) -> str | None:
        if int_value(node) == 5 or (ordering and int_value(node) == 4):
            return ast.unparse(node)
        return shootout_name(node)

    out: list[tuple[str, int, str, str]] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root.parent).as_posix()
        if rel == "silly_kicks/spadl/_goals.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if node.value is not None and int_value(node.value) is not None:
                    for tg in targets:
                        if shootout_name(tg):
                            out.append((rel, node.lineno, ast.unparse(tg), ast.unparse(node)))
            elif isinstance(node, ast.Compare) and "period" in ast.unparse(node).lower():
                ordering = any(isinstance(o, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for o in node.ops)
                for side in (node.left, *node.comparators):
                    hit = operand(side, ordering=ordering)
                    if hit:
                        out.append((rel, node.lineno, hit, ast.unparse(node)))
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and "period" in ast.unparse(node.func.value).lower()
            ):
                attr = node.func.attr
                for arg in node.args:
                    if attr in ("eq", "ne", "lt", "le", "gt", "ge"):
                        hit = operand(arg, ordering=attr not in ("eq", "ne"))
                        if hit:
                            out.append((rel, node.lineno, hit, ast.unparse(node)))
                    elif attr == "isin" and isinstance(arg, (ast.List, ast.Tuple, ast.Set)):
                        values = {int_value(e) for e in arg.elts}
                        if 5 in values or values == {1, 2, 3, 4}:
                            out.append((rel, node.lineno, ast.unparse(arg), ast.unparse(node)))
    return out


def test_the_shootout_rule_has_one_home():
    """A shoot-out row (period 5) is no part of the match in ONE place: `spadl._goals.in_match_mask` and its
    `SHOOTOUT_PERIOD` (ADR-135). A private copy can drift (``!= 5`` keeps a missing period in the match, the mask does
    not). The population is derived from the library and the scripts; each stated exception must still be found."""
    import pathlib

    import silly_kicks

    repo = pathlib.Path(silly_kicks.__file__).parents[1]
    found = _shootout_copies(repo / "silly_kicks") + _shootout_copies(repo / "scripts")
    copies = [c for c in found if (c[0], c[3]) not in _SHOOTOUT_EXCEPTIONS]
    assert copies == [], f"read spadl._goals.in_match_mask / SHOOTOUT_PERIOD, not a copy: {copies}"
    stale = sorted(set(_SHOOTOUT_EXCEPTIONS) - {(c[0], c[3]) for c in found})
    assert stale == [], f"stated exceptions no longer found (drop them): {stale}"


def test_the_shootout_gate_sees_a_copy(tmp_path):
    """Both directions of the gate: each form of a copy is found (lines 1-7), the shared names and other period
    tests are not (lines 8-11)."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text(
        "_SHOOT_OUT_PERIOD = 5\n"
        "shootout_period_id: int = 5\n"
        "a = df[df['period_id'] != 5]\n"
        "b = df['period_id'] != _SHOOT_OUT_PERIOD\n"
        "c = df['period_id'].ne(params.shootout_period_id)\n"
        "d = df['period_id'] < 5\n"
        "e = df['period_id'].isin([1, 2, 3, 4])\n"
        "f = df['period_id'] != SHOOTOUT_PERIOD\n"
        "g = in_match_mask(df)\n"
        "h = df['period_id'].isin([1, 2])\n"
        "i = int(r['period_id']) == 2\n",
        encoding="utf-8",
    )
    assert sorted({line for _, line, _, _ in _shootout_copies(tmp_path / "pkg")}) == [1, 2, 3, 4, 5, 6, 7]
