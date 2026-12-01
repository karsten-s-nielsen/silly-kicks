"""A driver job's own ``args`` (refit 4.144.0, owner ruling 24: the head-to-head job).

A campaign file can give a DRIVER job extra arguments (``args = [...]``): the head-to-head campaign has one job per
public trainer instance and names that instance with ``--trainer``/``--variant``. A trainer job refuses them: its
arguments stay single-sourced in the registry (its builds and base args)."""

from __future__ import annotations

import pathlib

import pytest

from scripts.hf_jobs import campaign as C

SHA = "abcdef1" + "0" * 33
_HEADER = pathlib.Path("scripts/hf_jobs/campaigns/move_b.toml").read_text(encoding="utf-8").split("[[jobs]]", 1)[0]


def _campaign(tmp_path, body: str) -> pathlib.Path:
    p = tmp_path / "c.toml"
    p.write_text(_HEADER + body, encoding="utf-8")
    return p


def test_a_driver_job_passes_its_args_after_the_registry_args(tmp_path):
    from scripts.hf_jobs.registry import spec_for

    p = _campaign(
        tmp_path,
        '[[jobs]]\njob = "validate_cover_shadow_rq1"\ntier = "owner"\nvariants = ["default"]\n'
        'args = ["--expect-commit", "1111111"]\n',
    )
    c = C.load_campaign(p)
    assert c.jobs[0].args == ("--expect-commit", "1111111")
    (inst,) = C.instances(c, SHA)
    assert inst.args == (*spec_for("validate_cover_shadow_rq1").base_args, "--expect-commit", "1111111")


def test_a_job_without_args_is_unchanged(tmp_path):
    from scripts.hf_jobs.registry import spec_for

    p = _campaign(tmp_path, '[[jobs]]\njob = "validate_cover_shadow_rq1"\ntier = "owner"\nvariants = ["default"]\n')
    (inst,) = C.instances(C.load_campaign(p), SHA)
    assert C.load_campaign(p).jobs[0].args == () and inst.args == spec_for("validate_cover_shadow_rq1").base_args


@pytest.mark.parametrize("bad", ['args = "--x"', "args = [1]"])
def test_args_must_be_a_list_of_strings(tmp_path, bad):
    p = _campaign(
        tmp_path, f'[[jobs]]\njob = "validate_cover_shadow_rq1"\ntier = "owner"\nvariants = ["default"]\n{bad}\n'
    )
    with pytest.raises(ValueError, match="args"):
        C.load_campaign(p)


def test_a_trainer_job_refuses_args(tmp_path):
    text = pathlib.Path("scripts/hf_jobs/campaigns/cycle1.toml").read_text(encoding="utf-8")
    p = tmp_path / "c.toml"
    p.write_text(text.rstrip("\n") + '\nargs = ["--x", "1"]\n', encoding="utf-8")  # its last job is a trainer
    with pytest.raises(ValueError, match="args"):
        C.load_campaign(p)


_JOB = '[[jobs]]\njob = "validate_cover_shadow_rq1"\ntier = "owner"\nvariants = ["default"]\n'


def test_a_job_mounts_its_extra_datasets_without_arguments(tmp_path):
    """Owner ruling 72: the data-test job mounts more datasets than its three dataset arguments (``mounts``); a mount
    adds no argument (the tests read the datasets by name under the staged root)."""
    from scripts.hf_jobs.registry import spec_for

    c = C.load_campaign(_campaign(tmp_path, _JOB + 'mounts = ["sb_open"]\n'))
    assert c.jobs[0].mounts == ("sb_open",) and c.jobs[0].datasets == ("sb_open",)
    (inst,) = C.instances(c, SHA)
    assert [m.name for m in inst.datasets] == ["sb_open"]
    assert inst.args == spec_for("validate_cover_shadow_rq1").base_args


@pytest.mark.parametrize("bad", ['mounts = "sb_open"', "mounts = [1]", 'dataset = "sb_open"\nmounts = ["sb_open"]'])
def test_mounts_must_be_new_dataset_names(tmp_path, bad):
    with pytest.raises(ValueError, match="mounts"):
        C.load_campaign(_campaign(tmp_path, _JOB + bad + "\n"))


# ---- the corpus label of a coordination job (ADR-123 Amendment B, owner ruling 74) ----------------------------------
# The launcher computes `--corpus-visibility` from the lock's staged units and the job's own selection; the job only
# stamps it, so no module an HF job reaches carries the public/private taxonomy (the I1 gate).


def _coordination_units(monkeypatch):
    from scripts._corpus import RAW_REDISTRIBUTABLE
    from scripts.hf_jobs import datasets as D

    idsse = sorted(RAW_REDISTRIBUTABLE["idsse"])[0]
    units = [
        {"stem": f"idsse__{idsse}", "game": idsse, "source_provider": "sportec", "visibility": "public"},
        {"stem": "skillcorner__9999", "game": "9999", "source_provider": "skillcorner"},  # licensed
    ]
    monkeypatch.setattr(D, "staged_units", lambda name: units)


def _label(inst: C.Instance) -> str:
    assert inst.args.count("--corpus-visibility") == 1
    return inst.args[inst.args.index("--corpus-visibility") + 1]


_COORDINATION = (
    "validate_coordination_numerics",
    "validate_team_coordination",
    "derive_coordination_params",
    "calibrate_coordination",
)


@pytest.mark.parametrize("job", _COORDINATION)
def test_a_coordination_job_gets_the_label_of_the_units_it_selects(tmp_path, monkeypatch, job):
    _coordination_units(monkeypatch)
    every = _campaign(tmp_path, f'[[jobs]]\njob = "{job}"\ntier = "owner"\ndataset = "tc3"\nvariants = ["default"]\n')
    (inst,) = C.instances(C.load_campaign(every), SHA)
    assert _label(inst) == "sc_extended"  # the TF-58 default selects the licensed SkillCorner unit
    idsse = _campaign(
        tmp_path,
        f'[[jobs]]\njob = "{job}"\ntier = "owner"\ndataset = "tc3"\nvariants = ["default"]\n'
        'args = ["--providers", "idsse"]\n',
    )
    (inst,) = C.instances(C.load_campaign(idsse), SHA)
    assert _label(inst) == "public" and inst.args[-2:] == ("--corpus-visibility", "public")


def test_a_coordination_job_may_not_name_its_own_label(tmp_path, monkeypatch):
    _coordination_units(monkeypatch)
    p = _campaign(
        tmp_path,
        '[[jobs]]\njob = "validate_coordination_numerics"\ntier = "owner"\ndataset = "tc3"\nvariants = ["default"]\n'
        'args = ["--corpus-visibility", "public"]\n',
    )
    with pytest.raises(ValueError, match="the launcher computes"):
        C.instances(C.load_campaign(p), SHA)


def test_only_the_coordination_drivers_get_a_computed_label():
    from scripts.hf_jobs.registry import DRIVERS

    assert {name for name, spec in DRIVERS.items() if spec.corpus_label_from_units} == set(_COORDINATION)
