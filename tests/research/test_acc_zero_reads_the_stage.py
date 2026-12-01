"""The acceptance check reads the stage (refit 4.144.0; written with `acc_zero`).

`acc_zero` took 40 s per match rebuilding each SkillCorner match from the raw provider cache through the pining
loader, only to recover the kick mapping. It now reads the staged frames and actions, the events-only (pre-step)
actions and the raw SkillCorner events: it never imports the pining loader and takes no cache path."""

from __future__ import annotations

import ast
import pathlib

from tests.research._atr_fixtures import atr

_SOURCE = pathlib.Path("docs/research/action-time-repair/scripts/acc_zero.py")


def test_acc_zero_never_reaches_the_pining_loader_or_a_cache_path():
    text = _SOURCE.read_text(encoding="utf-8")
    imported = {n.module or "" for n in ast.walk(ast.parse(text)) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Import) for a in n.names
    }
    assert not any("_loader_pining" in m for m in imported), imported
    assert "--cache-dir" not in text and "cache_dir" not in text


def test_acc_zero_declares_the_stage_as_its_main_dataset():
    pipe = atr("acc_zero").PIPELINE
    spans = pipe.stage("spans")
    assert spans.dataset_param == "dataset" and set(spans.extra_datasets) == {"probe_dataset", "pool_dataset"}
