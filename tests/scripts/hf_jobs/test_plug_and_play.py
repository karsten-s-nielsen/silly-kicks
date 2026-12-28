"""The plug-and-play bar of the trainer base (cycle 3a; spec 4.2): a model plugs in through its trainer's ``ADAPTER``.

The HF job modules (``scripts/hf_jobs/``) hold no per-model code. The registry finds each trainer by its file name
(``scripts/train_<name>.py``), with no list of models in a file, and imports a trainer only when a caller asks for
that model. Each trainer declares an ``ADAPTER`` of the type ``TrainerAdapter`` with every field that the HF job
modules read. A scaffolded trainer plugs in with no edit to an HF job module.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import pathlib
import subprocess
import sys

import pytest

from scripts.hf_jobs import campaign, manifest, scaffold
from scripts.hf_jobs import registry as reg
from tests.scripts.hf_jobs.test_scaffold import _copy, _py

REPO = pathlib.Path(__file__).resolve().parents[3]
HF_JOBS = REPO / "scripts" / "hf_jobs"


def _trainer_files() -> set[str]:
    return {p.stem[len("train_") :] for p in (REPO / "scripts").glob("train_*.py")}


def _model(name: str) -> tuple[str, str] | None:
    """The defining module and the class name of a model's class (its adapter's public ``module:Class``)."""
    path = reg.adapter_for(name).model_class
    if path is None:
        return None
    module, _, cls = path.partition(":")
    return getattr(importlib.import_module(module), cls).__module__, cls


# --------------------------------------------------------------------------- spec 4.2, the 4 assertions
@pytest.mark.repo_guard
def test_no_hf_job_module_names_a_model() -> None:
    names = set(reg.trainer_names())
    models = {model for name in names if (model := _model(name)) is not None}
    model_modules, model_classes = {m for m, _ in models}, {c for _, c in models}
    hits: list[str] = []
    for path in sorted(HF_JOBS.rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in names:
                hits.append(f"{rel}:{node.lineno}: the string {node.value!r}")
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                if node.module.startswith("scripts.train_") or node.module in model_modules:
                    hits.append(f"{rel}:{node.lineno}: imports {node.module}")
                hits += [f"{rel}:{node.lineno}: imports {a.name}" for a in node.names if a.name in model_classes]
            elif isinstance(node, ast.Import):
                hits += [
                    f"{rel}:{node.lineno}: imports {a.name}"
                    for a in node.names
                    if a.name.startswith("scripts.train_") or a.name in model_modules
                ]
    assert not hits, "an HF job module names a model; the model's ADAPTER holds it:\n" + "\n".join(hits)


def test_a_model_reads_only_its_own_card_rows() -> None:
    """A mirror card's rows are its model's adapter's; a model with no declared rows gets none (cycle 3a)."""
    man = manifest.load()
    mirrored = {a.mirror_of for a in man.artifacts.values() if a.kind == "hub" and a.mirror_of}
    for w in (man.artifacts[i] for i in sorted(mirrored)):
        assert manifest.table_rows(w) is reg.adapter_for(w.job).card_rows, w.job
    bare = next(n for n, adapter in reg.adapters().items() if adapter.card_rows is None)
    with pytest.raises(ValueError, match="declares no card rows"):
        manifest.table_rows(dataclasses.replace(next(iter(man.artifacts.values())), job=bare))


@pytest.mark.repo_guard
def test_the_registry_finds_every_trainer_and_its_adapter() -> None:
    assert set(reg.trainer_names()) == _trainer_files()
    for name in reg.trainer_names():
        assert isinstance(reg.adapter_for(name), reg.TrainerAdapter), name


@pytest.mark.repo_guard
@pytest.mark.parametrize("name", sorted(_trainer_files()))
def test_each_adapter_declares_every_field(name: str) -> None:
    tree = ast.parse((REPO / "scripts" / f"train_{name}.py").read_text(encoding="utf-8"))
    calls = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "ADAPTER" for t in node.targets)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "TrainerAdapter"
    ]
    assert len(calls) == 1, f"train_{name}.py: one module-level ADAPTER = TrainerAdapter(...)"
    declared = {kw.arg for kw in calls[0].keywords}
    assert declared == {f.name for f in dataclasses.fields(reg.TrainerAdapter)}, name
    path = reg.adapter_for(name).model_class
    if path is not None:
        module, _, cls = path.partition(":")
        assert not any(part.startswith("_") for part in module.split(".")), f"{name}: model_class is a private path"
        assert hasattr(importlib.import_module(module), cls), name


@pytest.mark.parametrize("field", ["time_sources", "estimated_positions"])
def test_an_adapter_that_does_not_name_a_field_of_its_data_is_refused(field: str) -> None:
    """A new trainer must say what it learns from, also when its corpus has no mark and no estimate."""
    adapter = reg.adapter_for("xg")
    fields = {f.name: getattr(adapter, f.name) for f in dataclasses.fields(adapter)}
    assert fields.pop(field) is None
    with pytest.raises(TypeError, match=field):
        reg.TrainerAdapter(**fields)


@pytest.mark.parametrize("name", ["ghost_gk", "ghost_outfield"])
def test_an_adapter_names_its_time_sources_and_its_estimated_positions_or_neither(name: str) -> None:
    for field in ("time_sources", "estimated_positions"):
        with pytest.raises(ValueError, match=f"{name}.*or neither"):
            dataclasses.replace(reg.adapter_for(name), **{field: None})


@pytest.mark.parametrize("change", [{"ball": "seen"}, {"referee": "learned"}, {"ball": None}])
def test_a_word_or_a_key_that_is_not_in_the_list_is_refused(change: dict) -> None:
    """In a form alone and in a form by variant."""
    flat, by_variant = reg.adapter_for("ghost_outfield"), reg.adapter_for("ghost_gk")
    words = {k: v for k, v in {**(flat.estimates_for("default") or {}), **change}.items() if v is not None}
    with pytest.raises(ValueError, match=r"ghost_outfield.*estimated_positions"):
        dataclasses.replace(flat, estimated_positions=words)
    with pytest.raises(ValueError, match=r"ghost_gk.*estimated_positions"):
        dataclasses.replace(by_variant, estimated_positions={**(by_variant.estimated_positions or {}), "full": words})


def test_each_card_says_what_the_fit_does_with_an_estimated_position() -> None:
    """The card of each model whose data hold estimates has the line of its adapter's field, for its variant."""
    checked = set()
    for a in manifest.load().artifacts.values():
        words = reg.adapter_for(a.job).estimates_for(a.variant) if a.job in reg.trainer_names() else None
        card = REPO / (a.card or f"{a.path}/MODEL_CARD.md")
        if words is not None and card.is_file():
            assert reg.estimates_line(words) in " ".join(card.read_text(encoding="utf-8").split()), card
            checked.add(a.job)
    assert checked == {name for name, adapter in reg.adapters().items() if adapter.estimated_positions is not None}


@pytest.mark.repo_guard
def test_a_scaffolded_trainer_plugs_in_with_no_hf_job_module_edit(tmp_path: pathlib.Path) -> None:
    root = _copy(tmp_path)
    before = {p.name: p.read_bytes() for p in sorted((root / "scripts" / "hf_jobs").glob("*.py"))}
    assert scaffold.main(["trainer", "toy_plug_in", "--root", str(root)]) == 0
    after = {p.name: p.read_bytes() for p in sorted((root / "scripts" / "hf_jobs").glob("*.py"))}
    assert after == before, "a trainer scaffold edited an HF job module"
    p = _py(
        root,
        "from scripts.hf_jobs import registry as r; import scripts.train_toy_plug_in as m;"
        " assert 'toy_plug_in' in r.trainer_names(); assert r.adapter_for('toy_plug_in') is m.ADAPTER;"
        " assert isinstance(m.ADAPTER, r.TrainerAdapter); m.PIPELINE.validate()",
    )
    assert p.returncode == 0, p.stderr


# --------------------------------------------------------------------------- the import edge (spec 4.2)
_TRAINERS_LOADED = "\nimport sys; print(sorted(m for m in sys.modules if m.startswith('scripts.train_')))"


def _modules_after(code: str) -> list[str]:
    """The ``scripts.train_*`` modules that a fresh process holds after it runs ``code``."""
    done = subprocess.run(  # noqa: S603 -- fixed argv
        [sys.executable, "-c", code + _TRAINERS_LOADED], cwd=REPO, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    return ast.literal_eval(done.stdout.strip().splitlines()[-1])


def test_listing_the_models_imports_no_trainer() -> None:
    code = "from scripts.hf_jobs import registry as r; r.trainer_names(); r.spec_for('cross_definition')"
    assert _modules_after(code) == []


def test_the_hf_job_modules_import_no_trainer() -> None:
    # The adapters are read inside functions, so a trainer that imports headtohead.py makes no import cycle.
    modules = ("headtohead", "adopt", "campaign", "manifest")
    assert _modules_after("; ".join(f"import scripts.hf_jobs.{m}" for m in modules)) == []


# --------------------------------------------------------------------------- Q9 (a): a blocked job is refused
def test_campaign_refuses_a_blocked_job(monkeypatch: pytest.MonkeyPatch) -> None:
    c = campaign.load_campaign(REPO / "scripts" / "hf_jobs" / "campaigns" / "cycle1.toml")
    template = next(j for j in c.jobs if j.job == "ghost_outfield")
    spec = dataclasses.replace(reg.spec_for("ghost_outfield"), databricks_blocked=True)
    monkeypatch.setattr(reg, "spec_for", lambda name: spec)
    with pytest.raises(ValueError, match=r"ghost_outfield.*databricks_blocked"):
        campaign.instances(dataclasses.replace(c, jobs=(template,)), "0" * 40)
