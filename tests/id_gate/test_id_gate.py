"""The id gate (ADR-019): every public callable that takes a table runs under the id variants of ``_variants.py``.

Five rules, each a test:

1. **Enrolment.** Each entry of the population (``_population.py``) runs and is exercised (``test_entry``), is derived
   (a provider-module callable, a record), or stands on ``not_yet_exercised.txt``, which takes no new name.
2. **No new red case.** A (function, variant) case that is not equal fails unless it is on ``still_red.txt``
   (``test_entry``), or unless the callable's contract explains it (:func:`by_contract`).
3. **The lists only shrink.** Red: a listed case that is equal now; a listed function that left the population, is
   derived or runs now; a ``NON_TABLE_NAMES`` name that no unannotated public parameter uses; a list above its ceiling.
4. **Nothing hidden.** A part of a result that the gate cannot read fails (``test_entry``).
5. **A strict package refuses** each case of ``REFUSED`` (ADR-155): an equal answer fails (``test_entry``).

The positive controls and the plants below show that the gate catches what it is for (ADR-051/056).
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import pathlib
import sys
import textwrap

import pandas as pd
import pytest

from tests.id_gate import _inputs as I
from tests.id_gate import _population as P
from tests.id_gate import _variants as V

HERE = pathlib.Path(__file__).parent
#: Rule 3's ceilings: a list longer than its ceiling fails, and raising one shows in the diff of this file.
STILL_RED_CEILING = 28
#: A still_red row with a fourth field holds on that pandas major only (pandas 3's ``astype(str)`` keeps a NaN).
PANDAS_MAJOR = pd.__version__.split(".")[0]
NOT_YET_CEILING = 139
#: What a strict package refuses: an id spelled two ways, and a dtype whose compare gives ``pd.NA`` (ADR-155).
REFUSED = ("2-game", "2-team", "2-player", "pdna-game", "pdna-team", "pdna-player")
NON_TABLE_NAMES_CEILING = 68
#: The entries that take minutes run in the ``slow`` job (ADR-023).
SLOW = frozenset(
    {"silly_kicks.xsuccess._model.XSuccessModel.fit", "silly_kicks.positioning._compute.compute_positioning_gap"}
)
POSITIONING = "silly_kicks.positioning._compute.compute_positioning_gap"
VALIDATORS = ("silly_kicks.tracking.utils.validate_id_dtypes", "silly_kicks.tracking.utils.validate_time_base")
#: The two ``txt`` cases that differ by design (A7), each shown by its own test below.
TXT_BY_DESIGN = {
    POSITIONING: "its optimiser's seed hashes the game id (test_positioning_gap_txt_differs_by_its_seed_only)",
    VALIDATORS[0]: "it reports the id dtypes (test_validate_id_dtypes_txt_differs_in_its_dtypes_only)",
}


def _read(name: str) -> list[list[str]]:
    return [ln.split("\t") for ln in (HERE / name).read_text(encoding="utf-8").splitlines() if ln.strip()]


STILL_RED = {(row[0], row[1]): row[2] for row in _read("still_red.txt") if row[3:] in ([], [PANDAS_MAJOR])}
NOT_YET = {row[0]: row[1] for row in _read("not_yet_exercised.txt")}
POPULATION = P.derive_population()
BY_KEY = {e.key: e for e in POPULATION.entries}
RUNS = [e for e in POPULATION.entries if P.derived_class(e) is None and e.key not in NOT_YET]


def _raised_in(key: str, outcome: str) -> bool:
    """Whether the raise site of ``outcome`` lies in the source lines of the callable ``key`` itself."""
    module, _, name = key.rpartition(".")
    lines, start = inspect.getsourcelines(getattr(importlib.import_module(module), name))
    return int(outcome.rpartition(":")[2]) in range(start, start + len(lines))


def by_contract(key: str, variant: str, outcome: str) -> str | None:
    """Why a case that is not equal is no red case, or None. Each reason is the callable's contract."""
    if key in VALIDATORS and outcome.startswith("R:ValueError@tracking/utils.py:"):
        return "an id validator refuses a mixed, missing or category id (G2)"
    xt_cv = "silly_kicks.calibration._xt_bandwidth_objective.XtBandwidthObjective.__init__"
    if key == xt_cv and variant == "2g1g" and outcome.startswith("R:ValueError@calibration/_cv.py:"):
        return "its cross-validation over games refuses one game"
    if key == "silly_kicks.bridge.to_actions" and variant == "txt" and outcome.startswith("R:ValueError@spadl/skill"):
        return "it refuses the frames of another match, and its typed tables keep their ids in this variant"
    own = key == "silly_kicks.bridge.on_pitch_view"
    if own and variant == "txt" and outcome.startswith("R:ValueError@bridge.py:") and _raised_in(key, outcome):
        return "it refuses the frames of another match, and its typed tables keep their ids in this variant"
    if P.refuses(key) and variant in REFUSED and outcome.startswith("R:TypeError@typed_ids.py:"):
        return "a strict package refuses each form but text (ADR-155)"
    if variant == "txt" and outcome == "D" and key in TXT_BY_DESIGN:
        return TXT_BY_DESIGN[key]
    return None


def case_violations(key: str, cases: dict[str, str], still_red: dict[tuple[str, str], str]) -> list[str]:
    """Rules 2 and 3 for one entry's cases, and that a strict package refuses each case of ``REFUSED``."""
    red = {v for v, o in cases.items() if o != "=" and by_contract(key, v, o) is None}
    listed = {v for k, v in still_red if k == key}
    out = [f"rule 2: a new red case {key} / {v}: {cases[v]}" for v in sorted(red - listed)]
    out += [f"rule 3: {key} / {v} is equal now: remove it from still_red.txt" for v in sorted(listed - red)]
    taken = [v for v in REFUSED if P.refuses(key) and cases.get(v) == "="]
    return out + [f"rule 5: {key} / {v} is equal, and a strict package must refuse it" for v in taken]


def list_violations(
    still_red: dict[tuple[str, str], str],
    not_yet: dict[str, str],
    population: P.Population,
    names: frozenset[str],
    ceilings: tuple[int, int, int],
) -> list[str]:
    """Rule 3 for the two lists and the names."""
    keys = {e.key for e in population.entries}
    red_keys = {k for k, _ in still_red}
    out = [f"still_red.txt names {k}, which left the population" for k in sorted(red_keys - keys)]
    out += [f"not_yet_exercised.txt names {k}, which left the population" for k in sorted(set(not_yet) - keys)]
    out += [f"{k} is on both lists" for k in sorted(red_keys & set(not_yet))]
    by_key = {e.key: e for e in population.entries}
    out += [
        f"{k} is derived ({c}): remove it from not_yet_exercised.txt"
        for k in sorted(set(not_yet) & keys)
        if (c := P.derived_class(by_key[k]))
    ]
    out += [
        f"NON_TABLE_NAMES holds {n!r}, which no unannotated public parameter uses"
        for n in sorted(names - population.unannotated)
    ]
    for name, size, ceiling in zip(
        ("still_red.txt", "not_yet_exercised.txt", "NON_TABLE_NAMES"),
        (len(still_red), len(not_yet), len(names)),
        ceilings,
        strict=True,
    ):
        if size > ceiling:
            out.append(f"{name} holds {size}, above its ceiling {ceiling}")
    return out


# ----------------------------------------------------------------------------------------------------- the rules
@pytest.mark.parametrize(
    "entry", [pytest.param(e, id=e.key, marks=[pytest.mark.slow] if e.key in SLOW else []) for e in RUNS]
)
def test_entry(entry: P.Entry) -> None:
    run = V.run_entry(entry)
    assert run.status == "ran", (
        f"rule 1: {entry.key} takes a table but does not run here ({run.status}: {run.why}). Give it an input in "
        "tests/id_gate/_inputs.py; it cannot join not_yet_exercised.txt, which only shrinks."
    )
    assert not case_violations(entry.key, run.cases, STILL_RED)
    assert not run.hidden, (
        f"rule 4: the gate cannot read the {', '.join(run.hidden)} in {entry.key}'s result, so no case compares it. "
        "Give tests/id_gate/_variants.py norm (and untxt) a rule for that type."
    )


@pytest.mark.parametrize("key", sorted(k for k in NOT_YET if k in BY_KEY))
def test_not_yet_exercised_entry(key: str) -> None:
    run = V.run_entry(BY_KEY[key], only=())
    assert run.status != "ran", f"rule 3: {key} runs and is exercised now: remove it from not_yet_exercised.txt"


def test_lists_only_shrink() -> None:
    ceilings = (STILL_RED_CEILING, NOT_YET_CEILING, NON_TABLE_NAMES_CEILING)
    assert not list_violations(STILL_RED, NOT_YET, POPULATION, P.NON_TABLE_NAMES, ceilings)
    for name in ("still_red.txt", "not_yet_exercised.txt"):
        lines = (HERE / name).read_text(encoding="utf-8").splitlines()
        assert lines == sorted(set(lines)), f"{name}: one entry per line, sorted"


# ------------------------------------------------------------------------------------- the txt cases by design (A7)
@pytest.mark.slow
def test_positioning_gap_txt_differs_by_its_seed_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the seed reading the game id through the inverse map, the txt case is equal: the seed is the only cause."""
    import silly_kicks.positioning._compute as pc

    seed = pc._seed
    monkeypatch.setattr(pc, "_seed", lambda g, p, f: seed(V._untxt1(g), p, f))
    assert V.run_entry(BY_KEY[POSITIONING], only=("txt",)).cases == {"txt": "="}


def test_validate_id_dtypes_txt_differs_in_its_dtypes_only() -> None:
    entry = BY_KEY[VALIDATORS[0]]
    fn, (kw, fam) = I.target(entry), I.resolve(entry)
    ref, got = V.call(fn, kw), V.call(fn, V.variants(kw, fam)["txt"])

    def masked(d):
        return dataclasses.replace(d, per_column={k: ("", "") for k in d.per_column}, message="")

    assert masked(ref) == masked(got)
    assert ref.per_column != got.per_column  # non-vacuous: the report names other dtypes


# ------------------------------------------------------------------------------------- the normalizer reads content
class _Slotted:
    __slots__ = ("v",)


def test_norm_tells_mappings_and_sets_apart_by_content() -> None:
    from types import MappingProxyType

    assert V.norm(MappingProxyType({"a": 1.0})) != V.norm(MappingProxyType({"a": 2.0}))
    assert V.norm(MappingProxyType({"a": 1.0})) == V.norm({"a": 1.0})
    assert V.norm(frozenset({("1", "1", "5")})) != V.norm(frozenset({("1", "1", "6")}))
    assert V.norm({1, 2}) == V.norm({2, 1}) != V.norm({1, 3})
    assert V.hidden(V.norm(MappingProxyType({"a": frozenset({1})}))) == set()
    assert V.hidden(V.norm([_Slotted()])) == {"_Slotted"}  # rule 4's positive control


def test_untxt_maps_a_read_only_mapping_back() -> None:
    from types import MappingProxyType

    key = (V.to_txt(5), V.to_txt(1), V.to_txt(6))
    assert V.untxt(MappingProxyType({key: 0.0})) == V.untxt({key: 0.0}) == {("5", "1", "6"): 0.0}


# ---------------------------------------------------------------------------------------------- positive controls
def control_2g1g(actions: pd.DataFrame) -> pd.DataFrame:
    return actions.assign(dx_mean=actions["start_x"] - actions["start_x"].mean())  # a mean over every game


def control_str(actions: pd.DataFrame) -> pd.DataFrame:
    return actions.assign(home=actions["team_id"] == 772)  # an integer literal


def control_x_game(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    n = frames.groupby("game_id").size().rename("n_frames").reset_index()
    out = actions.merge(n, on="game_id", how="left")  # the raw game id of two tables
    return out.assign(v=out["start_x"] * out["n_frames"])


def control_x_team(actions: pd.DataFrame, team_id: int) -> pd.DataFrame:
    return actions.assign(own=actions["team_id"] == team_id)  # against the raw scalar


def _group_size(col: str):
    def control(actions: pd.DataFrame) -> pd.DataFrame:
        return actions.assign(n=actions.groupby(col)["action_id"].transform("size"))  # a groupby on the raw id

    return control


def _cast(col: str):
    def control(actions: pd.DataFrame) -> pd.DataFrame:
        return actions.assign(v=actions[col].astype("int64"))  # a number cast of the id

    return control


def _raw_compare(col: str):
    def control(actions: pd.DataFrame) -> pd.DataFrame:
        ids = actions[col].to_numpy()
        return actions.assign(first=(ids == ids[0]) & (actions["start_x"] > -1).to_numpy())  # a raw compare of the ids

    return control


def _na_value_read(col: str):
    def control(actions: pd.DataFrame) -> pd.DataFrame:
        s = actions[col]  # na_value on an extension dtype: a categorical of ints has no NaN to take
        ids = s.to_numpy(na_value=float("nan")) if pd.api.types.is_extension_array_dtype(s) else s.to_numpy()
        return actions.assign(first=(ids == ids[0]) & (actions["start_x"] > -1).to_numpy())

    return control


#: variant -> (its control, the full set of variants that turn the control red, measured). A number cast fails on a
#: text id and on a string column's pd.NA too, so the casts are also red under txt and pdna; the merge of two tables and
#: the raw compare also split an id spelled two ways.
CONTROLS = {
    "2g1g": (control_2g1g, {"2g1g"}),
    "str": (control_str, {"str", "txt"}),
    "txt": (_cast("game_id"), {"txt", "nan-game", "pdna-game"}),
    "x-game": (control_x_game, {"x-game", "2-game", "pdna-game"}),
    "x-team": (control_x_team, {"x-team"}),
    "2-game": (_group_size("game_id"), {"2-game"}),
    "2-team": (_group_size("team_id"), {"2-team"}),
    "2-player": (_group_size("player_id"), {"2-player"}),
    "nan-game": (_cast("game_id"), {"nan-game", "txt", "pdna-game"}),
    "nan-team": (_cast("team_id"), {"nan-team", "txt", "pdna-team"}),
    "nan-player": (_cast("player_id"), {"nan-player", "txt", "pdna-player"}),
    "nan-period": (_cast("period_id"), {"nan-period"}),
    "nan-action": (_cast("action_id"), {"nan-action"}),
    "pdna-game": (_raw_compare("game_id"), {"pdna-game", "2-game"}),
    "pdna-team": (_raw_compare("team_id"), {"pdna-team", "2-team"}),
    "pdna-player": (_raw_compare("player_id"), {"pdna-player", "2-player"}),
    "cat-game": (_na_value_read("game_id"), {"cat-game", "2-game"}),
    "cat-team": (_na_value_read("team_id"), {"cat-team", "2-team"}),
    "cat-player": (_na_value_read("player_id"), {"cat-player", "2-player"}),
}


def _control_entry(fn) -> P.Entry:
    entry = P._entry(fn, None, "function", P.library_aliases())
    assert entry is not None, fn
    return entry


@pytest.mark.parametrize("variant", sorted(CONTROLS))
def test_positive_control(variant: str) -> None:
    fn, pinned = CONTROLS[variant]
    run = V.run_entry(_control_entry(fn), fn=fn)
    assert run.status == "ran", run.why
    red = {v for v, o in run.cases.items() if o != "="}
    assert variant in red, f"the gate misses the {variant} control: {run.cases}"
    assert red == pinned, run.cases


# ----------------------------------------------------------------------------------------------------- the plants
_PLANTS = """
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from pandas import DataFrame as Table

KEY = ("game_id",)
if TYPE_CHECKING:
    Rows = pd.DataFrame


def f(samples):
    return samples.groupby(list(KEY)).size()


def g(actions: Table):
    return actions.groupby("defending_team_id").size()


def h(actions: Rows):
    return None
"""


def test_rule_1_catches_the_three_plants(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A parameter with no annotation and a new name, a table through a renamed import of ``DataFrame``, and an alias
    (a name the library does not use) bound under ``if TYPE_CHECKING:`` with deferred annotations: each plant takes a
    table, and none of them runs, so rule 1 fails for each."""
    (tmp_path / "id_gate_plants.py").write_text(textwrap.dedent(_PLANTS), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("id_gate_plants")
    entries, _ = P.module_entries(module, root="id_gate_plants")
    outcomes = {e.name: V.run_entry(e, fn=getattr(module, e.name)).status for e in entries}
    assert outcomes == {"f": "needs-input", "g": "base-raises", "h": "not-exercised"}


def test_rule_3_catches_a_stale_entry_a_stale_name_and_a_raised_ceiling() -> None:
    stale = {**STILL_RED, ("silly_kicks.gone", "str"): "D"}
    got = list_violations(stale, NOT_YET, POPULATION, P.NON_TABLE_NAMES | {"planted"}, (len(STILL_RED), 145, 68))
    assert any("silly_kicks.gone" in v for v in got)
    assert any("'planted'" in v for v in got)
    assert any("above its ceiling" in v for v in got)
    cases = {"str": "=", "2-game": "D"}
    assert case_violations("k", cases, {("k", "str"): "D"}) == [
        "rule 2: a new red case k / 2-game: D",
        "rule 3: k / str is equal now: remove it from still_red.txt",
    ]


STRICT = [e.key for e in RUNS if P.refuses(e.key) and e.key.removeprefix("silly_kicks.") not in P.IDS_ALONE]


def _refuses_nothing(_where, *tables, **_ids):
    """The check without its refusal: the tables come back."""
    return tables[0] if len(tables) == 1 else tables


@pytest.mark.parametrize("key", STRICT)
def test_the_gate_sees_a_strict_function_that_lost_its_check(key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    refused = {v for v, o in V.run_entry(BY_KEY[key], only=REFUSED).cases.items() if by_contract(key, v, o)}
    for name, module in [*sys.modules.items()]:  # one function can call another with a check, also a private one
        if name.startswith("silly_kicks.") and hasattr(module, "require_typed_ids"):
            monkeypatch.setattr(module, "require_typed_ids", _refuses_nothing)
    cases = V.run_entry(BY_KEY[key], only=REFUSED).cases
    assert refused == set(cases) and len(case_violations(key, cases, {})) == len(refused) > 0, cases


def test_a_module_that_does_not_import_fails_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.import_module

    def failing(name: str, *args, **kwargs):
        if name == "silly_kicks.duels":
            raise ImportError("planted")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(P.importlib, "import_module", failing)
    with pytest.raises(P.PopulationImportError, match=r"silly_kicks\.duels: ImportError: planted"):
        P.derive_population()


def test_the_gate_never_hands_out_a_cached_bundled_model() -> None:
    from silly_kicks.win_probability import WinProbabilityModel

    fit = BY_KEY["silly_kicks.win_probability._model.WinProbabilityModel.fit"]
    wp = BY_KEY["silly_kicks.win_probability._compute.compute_win_probability"]
    assert I.target(fit).__self__ is not WinProbabilityModel.bundled()
    assert I.build_value("model", "SP", wp) is not WinProbabilityModel.bundled()
