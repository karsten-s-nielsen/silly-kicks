"""One goal predicate for the library (action-time repair spec r15 section 4.12; record plan Task 3).

A goal is a successful shot-class row (``shot``, ``shot_penalty``, ``shot_freekick``); an own goal is any row whose
result is ``owngoal`` (converters emit own goals as ``bad_touch``). The masks read ``type_id``, else ``type_name``.
"""

from __future__ import annotations

import pandas as pd
import pytest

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


def _probe_ignoring_bad_touch(real):
    """A copy of the written-out rule that differs on an own goal on ``bad_touch``: the readers' mutation probe."""
    from silly_kicks.spadl import config as _c

    def probe(actions):
        return real(actions) & ~actions["type_id"].eq(_c.actiontype_id["bad_touch"])

    return probe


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


def test_match_goal_counts_an_own_goal_needs_exactly_two_teams():
    from silly_kicks.spadl._goals import match_goal_counts

    og = [(1, 100.0, "a", "bad_touch", "owngoal", float("nan"))]
    assert match_goal_counts(_match_rows(og)) == {"a": 0}
    assert match_goal_counts(_match_rows(og + [(1, 9, t, "pass", "fail", 0) for t in "bc"])) == dict.fromkeys("abc", 0)


#: The shared names of the shoot-out rule (spadl/_goals.py).
_SHOOTOUT_SHARED = {"SHOOTOUT_PERIOD", "in_match_mask"}

#: Readers that keep their own shoot-out period on purpose, each with its reason. Keyed by (path, the whole
#: expression as `ast.unparse` writes it), so an exception covers that one expression only.
_SHOOTOUT_EXCEPTIONS: dict[tuple[str, str], str] = {
    ("silly_kicks/shot_stopping/_compute.py", "numeric_key(actions['period_id']).ne(params.shootout_period_id)"): (
        "main's public, configurable ShotStoppingParams.shootout_period_id; its default reads SHOOTOUT_PERIOD"
    ),
    ("silly_kicks/spadl/opta.py", "period > 4"): ("the Opta clock's offsets per period start, not a test of the match"),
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


@pytest.mark.repo_guard
def test_the_shootout_rule_has_one_home():
    """A shoot-out row (period 5) is no part of the match in ONE place: `spadl._goals.in_match_mask` and its
    `SHOOTOUT_PERIOD` (ADR-138). A private copy can drift (``!= 5`` keeps a missing period in the match, the mask does
    not). The population is derived from the library and the scripts; each stated exception must still be found."""
    import pathlib

    import silly_kicks

    repo = pathlib.Path(silly_kicks.__file__).parents[1]
    found = _shootout_copies(repo / "silly_kicks") + _shootout_copies(repo / "scripts")
    copies = [c for c in found if (c[0], c[3]) not in _SHOOTOUT_EXCEPTIONS]
    assert copies == [], f"read spadl._goals.in_match_mask / SHOOTOUT_PERIOD, not a copy: {copies}"
    stale = sorted(set(_SHOOTOUT_EXCEPTIONS) - {(c[0], c[3]) for c in found})
    assert stale == [], f"stated exceptions no longer found (drop them): {stale}"


@pytest.mark.repo_guard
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


# ----------------------------------------------------------------------------------------------------------------------
# Refactor cycle 6: ruling 134 at its reader, and the goal-rule gate (H6).


def test_match_goal_counts_a_scored_row_with_no_team_counts_for_no_team():
    """Ruling 134 ("Drop it, state it, test it"): a goal on a row with no team counts for no team. On main the win
    targets kept it under a missing-team key (``{366: 1, 512: 1, nan: 1}``)."""
    from silly_kicks.spadl._goals import match_goal_counts

    m = _match_rows([(1, 100.0, 366, "shot", "success", 0.4), (1, 200.0, 512, "shot", "success", 0.3)])
    m = pd.concat([m, _match_rows([(2, 300.0, 512, "shot", "success", 0.2)]).assign(team_id=None)], ignore_index=True)
    assert match_goal_counts(m) == {366: 1, 512: 1}
    m2 = _match_rows([(1, 1.0, "a", "pass", "fail", 0.0), (1, 2.0, None, "bad_touch", "owngoal", 0.0)])
    assert match_goal_counts(m2.astype({"team_id": "string"})) == {"a": 0}  # a text column holds pd.NA


_SHOTS = frozenset({"shot", "shot_penalty", "shot_freekick"})
_COMPARE_CALLS = frozenset({"eq", "ne", "isin", "contains", "startswith", "endswith"})

_SK = "silly_kicks/"
_CONVERTER = "a converter makes the own-goal rows from provider data (ADR-001)"
_ATOMIC = "the atomic encoding: it reads the goal and owngoal atoms that atomic/spadl/base.py makes from the home"
_GHOST = "xCross's copy of the old lookup (its confounder #1): it moves to the home with its own refit (ADR-138)"
_V1 = (_SK + "tracking/_ghost_gk.py", "_build_score_lookup_v1")
_ON_TARGET = (
    "a defensive-credit rule holds one shot row and reads that row's result for its on-target state (a scored shot"
    " is on target); it counts no goal, and the check is the same as released"
)

#: Places that keep their own test of a goal or an own goal on purpose, each with its reason. Keyed by (path,
#: function, the whole expression as `ast.unparse` writes it), so an exception covers that one expression only.
_GOAL_EXCEPTIONS: dict[tuple[str, str, str], str] = {
    (
        _SK + "spadl/gradientsports.py",
        "convert_to_actions",
        "actions['result_id'] == spadlconfig.result_id['owngoal']",
    ): _CONVERTER,
    (_SK + "spadl/opta.py", "_fix_owngoals", "actions.result_id == spadlconfig.result_id['owngoal']"): _CONVERTER,
    (_SK + "atomic/vaep/features.py", "goalscore", "actions['type_name'].str.contains('owngoal')"): _ATOMIC,
    (_SK + "atomic/vaep/formula.py", "_offensive_value", "_prev(actions.type_name).isin(['goal', 'owngoal'])"): _ATOMIC,
    (_SK + "atomic/vaep/formula.py", "_defensive_value", "_prev(actions.type_name).isin(['goal', 'owngoal'])"): _ATOMIC,
    (_SK + "atomic/vaep/labels.py", "scores", "actions['type_id'] == atomicspadl.actiontype_id['owngoal']"): _ATOMIC,
    (_SK + "atomic/vaep/labels.py", "concedes", "actions['type_id'] == atomicspadl.actiontype_id['owngoal']"): _ATOMIC,
    (*_V1, "shots['result_name'].isin(['success', 'owngoal'])"): _GHOST,
    (*_V1, "shots['result_id'].isin([success_id, owngoal_id])"): _GHOST,
    (*_V1, "goals['result_name'] == 'owngoal'"): _GHOST,
    (*_V1, "goals['result_id'] == spadlconfig.result_id['owngoal']"): _GHOST,
    (_SK + "tracking/defensive_credit/_rules.py", "_on_target_state", "a['result_id'] == _GOAL_RESULT"): _ON_TARGET,
}


def _goal_copies(root, dirs=("silly_kicks", "scripts")) -> list[tuple[str, str, str, str]]:
    """Each place under ``root/<dirs>`` (outside ``spadl/_goals.py``) that holds its own copy of the goal rule:
    ``(path, form, function, expression)``. An own goal: a compare (``==``, ``!=``, ``.eq``, ``.ne``, ``.isin``,
    ``.str.contains``, ``.startswith``, ``.endswith``) with ``"owngoal"``, ``[...]["owngoal"]`` or a name bound to one
    (module level, function local, imported from a scanned module, or unpacked from a tuple). A goal: a function (or a
    module body) that holds a compare with the success value and a shot-class reference (the shot names in a compare, a
    container or a subscript, or a name bound to them). Not seen: an integer literal for a result or a type, a goal
    decided across two functions, the result alone standing for a goal, a column name built at run time."""
    import ast
    import pathlib

    root = pathlib.Path(root)
    trees = {}
    for d in dirs:
        for path in sorted((root / d).rglob("*.py")):
            parts = path.relative_to(root).with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            trees[module] = (path, ast.parse(path.read_text(encoding="utf-8")))

    def text(node):
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None

    def kind(node, bound):
        s = text(node) or (text(node.slice) if isinstance(node, ast.Subscript) else None)
        if s in ("owngoal", "success"):
            return s
        if s in _SHOTS:
            return "shot"
        if isinstance(node, (ast.Name, ast.Attribute)):
            return bound.get(node.id if isinstance(node, ast.Name) else node.attr)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            inner = node.elts
        elif isinstance(node, ast.Call):
            inner = node.args
        elif isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            inner = [g.iter for g in node.generators]
        else:
            inner = []
        kinds = {kind(e, bound) for e in inner}
        return next((k for k in ("owngoal", "success", "shot") if k in kinds), None)

    def bind(nodes, bound):
        out = dict(bound)
        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                        pairs = zip(target.elts, node.value.elts, strict=False)
                    else:
                        pairs = [(target, node.value)]
                    out |= {t.id: k for t, v in pairs if isinstance(t, ast.Name) and (k := kind(v, out))}
        return out

    module_bound = {module: bind(tree.body, {}) for module, (_, tree) in trees.items()}

    def imported(module, tree):
        bound = dict(module_bound[module])
        package = module.split(".") if trees[module][0].name == "__init__.py" else module.split(".")[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                base = package[: len(package) - node.level + 1] if node.level else []
                source = module_bound.get(".".join([*base, *([node.module] if node.module else [])]), {})
                bound |= {a.asname or a.name: source[a.name] for a in node.names if a.name in source}
        return bound

    def compares(scope, bound):
        """(kind, node) of each compare-like node in the scope; nested functions and classes are their own scopes."""
        nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        stack, out = [scope], []
        while stack:
            n = stack.pop()
            stack += [c for c in ast.iter_child_nodes(n) if not isinstance(c, nested)]
            if isinstance(n, ast.Compare):
                out += [(k, n) for side in (n.left, *n.comparators) if (k := kind(side, bound))]
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in _COMPARE_CALLS:
                out += [(k, n) for arg in n.args if (k := kind(arg, bound))]
            elif isinstance(n, (ast.List, ast.Tuple, ast.Set, ast.Subscript)) and kind(n, bound) == "shot":
                out.append(("shot", n))
        return out

    found = set()
    for module, (path, tree) in trees.items():
        rel = path.relative_to(root).as_posix()
        if rel == "silly_kicks/spadl/_goals.py":
            continue
        bound = imported(module, tree)
        functions = [(f.name, f) for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for name, scope in [("<module>", tree), *functions]:
            hits = compares(scope, bound if name == "<module>" else bind(ast.walk(scope), bound))
            found |= {(rel, "own goal", name, ast.unparse(n)) for k, n in hits if k == "owngoal"}
            if any(k == "shot" for k, _ in hits):
                found |= {(rel, "goal", name, ast.unparse(n)) for k, n in hits if k == "success"}
    return sorted(found)


@pytest.mark.repo_guard
def test_the_goal_rule_has_one_home():
    """A goal and an own goal are decided in ONE place, `spadl._goals` (cycle 6, H6). The population is derived from
    the library and the scripts; each stated exception must still be found."""
    import pathlib

    import silly_kicks

    found = _goal_copies(pathlib.Path(silly_kicks.__file__).parents[1])
    copies = [c for c in found if (c[0], c[2], c[3]) not in _GOAL_EXCEPTIONS]
    assert copies == [], f"read spadl._goals (goal_mask, owngoal_mask, match_goal_counts), not a copy: {copies}"
    stale = sorted(set(_GOAL_EXCEPTIONS) - {(c[0], c[2], c[3]) for c in found})
    assert stale == [], f"stated exceptions no longer found (drop them): {stale}"


@pytest.mark.repo_guard
def test_the_goal_gate_sees_a_copy(tmp_path):
    """Both directions: each form of a copy is found (a string, an imported name, a tuple binding, ``.startswith`` and
    an imported shot tuple); the home's names and the other result tests are not."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "names.py").write_text('OWN = "owngoal"\nSHOTS = ("shot", "shot_penalty")\n', encoding="utf-8")
    (pkg / "m.py").write_text(
        "from pkg.names import OWN, SHOTS\n"
        "def a(df):\n    return df['result_name'] == 'owngoal'\n"
        "def b(df):\n    return df['result_name'].eq(OWN)\n"
        "def c(df):\n    succ, own = 'success', 'owngoal'\n    return df['result_name'].isin([own])\n"
        "def d(df):\n    return (df['result_name'] == 'success') & df['type_name'].str.startswith('shot')\n"
        "def e(df):\n    return df['result_id'].eq(cfg.result_id['success']) & df['type_name'].isin(SHOTS)\n"
        "def f(df):\n    return goal_mask(df) | owngoal_mask(df) | in_match_mask(df) | (df['result_name'] == 'fail')\n"
        "def g(df):\n    return df['result_name'] == 'success'\n",
        encoding="utf-8",
    )
    found = {(name, form) for _, form, name, _ in _goal_copies(tmp_path, dirs=("pkg",))}
    assert found == {("a", "own goal"), ("b", "own goal"), ("c", "own goal"), ("d", "goal"), ("e", "goal")}
