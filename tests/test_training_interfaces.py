"""The public training interfaces of the four open-data models (cycle 5): each record pickles, carries its pipeline's
name and reads its model class when called; the packages load neither the HPO stack nor ``ruthless``; the names that
tests patch on a trainer are the library fields; and no trainer imports a private library path (acceptance 3)."""

from __future__ import annotations

import ast
import importlib
import pathlib
import pickle
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
#: pipeline name -> (package that exports the record, record name, trainer module)
_RECORDS = {
    "xsuccess": ("silly_kicks.xsuccess", "XSUCCESS_TRAINING", "scripts.train_xsuccess"),
    "pass_completion": ("silly_kicks.expected_passing", "PASS_COMPLETION_TRAINING", "scripts.train_pass_completion"),
    "win_probability": ("silly_kicks.win_probability", "WIN_PROBABILITY_TRAINING", "scripts.train_win_probability"),
    "match_outcome_dependence": (
        "silly_kicks.match_outcome",
        "MATCH_OUTCOME_DEPENDENCE_TRAINING",
        "scripts.train_match_outcome_dependence",
    ),
}


def _record(name: str):
    package, attr, _ = _RECORDS[name]
    return getattr(importlib.import_module(package), attr)


@pytest.mark.parametrize("name", sorted(_RECORDS))
def test_each_record_pickles_and_names_its_pipeline(name):
    record = _record(name)
    assert pickle.loads(pickle.dumps(record)) == record  # noqa: S301 -- our own object, in process
    assert record.name == name == importlib.import_module(_RECORDS[name][2]).PIPELINE.name


@pytest.mark.parametrize(
    ("name", "module", "attr"),
    [
        ("xsuccess", "silly_kicks.xsuccess._model", "XSuccessModel"),
        ("pass_completion", "silly_kicks.expected_passing._model", "PassCompletionModel"),
        ("win_probability", "silly_kicks.win_probability._model", "WinProbabilityModel"),
    ],
)
def test_the_model_class_is_read_when_called(name, module, attr, monkeypatch):
    fake = type("Fake", (), {})
    monkeypatch.setattr(importlib.import_module(module), attr, fake)
    assert _record(name).model_class() is fake


def test_the_packages_load_no_hpo_stack():
    code = (
        "import sys, silly_kicks.xsuccess, silly_kicks.expected_passing, silly_kicks.win_probability, "
        "silly_kicks.match_outcome; print(sorted(m for m in ('ruthless', 'optuna') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=_ROOT)  # noqa: S603
    assert out.stdout.strip() == "[]"


def test_the_trainer_seams_are_the_library_fields():
    names = ("xsuccess", "win_probability", "match_outcome_dependence")
    xs, wp, mo = (importlib.import_module(_RECORDS[n][2]) for n in names)
    xs_rec, wp_rec, mo_rec = (_record(n) for n in names)
    assert xs._oof_metrics is xs_rec.oof_metrics and xs.FIT_UNITS == xs_rec.fit_units
    assert wp.chronological_strength is wp_rec.chronological_strength
    assert wp._attach_strength is wp_rec.attach_strength and wp._games_frame is wp_rec.games_frame
    assert wp._team_final_goals is wp_rec.final_goals
    assert mo.fit_rho is mo_rec.fit_rho and mo._match_tuples is mo_rec.match_scorelines


def test_the_corpus_goal_rate_counts_each_team_once():
    # The id fix: team 366 spelled two ways is one team, and the opponent's own goal counts (3 goals, 2 matches).
    from tests.scripts.test_train_win_probability import _two_spelling_pooled

    assert _record("win_probability").corpus_goals_per_match(_two_spelling_pooled()) == 1.5


_TRAINERS = (
    "scripts/train_xsuccess.py",
    "scripts/train_pass_completion.py",
    "scripts/train_win_probability.py",
    "scripts/train_match_outcome_dependence.py",
    "scripts/train_xshot_occurrence.py",
    "scripts/train_xcross_attempt.py",
    "scripts/_two_arm_trainer.py",
    "scripts/_study_shared.py",
)


def _imported_paths(path: pathlib.Path) -> list[tuple[int, str]]:
    """``(line, dotted path)`` of every import node, function-local ones too; a from-import gives each name's path."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            out += [(node.lineno, node.module)] + [(node.lineno, f"{node.module}.{a.name}") for a in node.names]
        elif isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
    return out


def _is_private_library_path(path: str) -> bool:
    return path.startswith("silly_kicks.") and any(part.startswith("_") for part in path.split(".")[1:])


def test_the_six_record_trainers_import_no_private_library_path():
    found = {rel: {ln for ln, p in _imported_paths(_ROOT / rel) if _is_private_library_path(p)} for rel in _TRAINERS}
    assert {rel: sorted(lines) for rel, lines in found.items() if lines} == {}


@pytest.mark.repo_guard
def test_no_library_module_imports_scripts():
    found = [
        f"{p.relative_to(_ROOT).as_posix()}:{ln}"
        for p in sorted((_ROOT / "silly_kicks").rglob("*.py"))
        for ln, path in _imported_paths(p)
        if path.split(".")[0] == "scripts"
    ]
    assert found == []
