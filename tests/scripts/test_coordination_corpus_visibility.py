"""Spec 8.3 / ADR-038 / ADR-132: every TF-58 artifact carries the corpus-visibility (provenance) label of the matches
its aggregates came from.

ADR-123 Amendment B (owner ruling 74): the launcher computes the label from the lock's staged units and the run's own
selection (`arm_policy.corpus_label`, tested with the arm policy). The job takes it as the required
``--corpus-visibility`` and stamps it on its artifact; no module an HF job reaches reads a licensing record (the I1
gate, `tests/scripts/hf_jobs/test_visibility_blind_gate.py`).
"""

from __future__ import annotations

import pytest

from scripts import (
    calibrate_coordination,
    derive_coordination_params,
    validate_coordination_numerics,
    validate_team_coordination,
)
from scripts._coordination_corpus import corpus_params

_PIPELINES = [
    m.PIPELINE
    for m in (
        validate_coordination_numerics,
        validate_team_coordination,
        derive_coordination_params,
        calibrate_coordination,
    )
]


def test_the_label_is_a_required_parameter_of_every_coordination_pipeline():
    (label,) = [p for p in corpus_params() if p.name == "corpus_visibility"]
    assert label.required and label.default is None and label.choices == ("public", "sc_extended")
    for pipeline in _PIPELINES:
        assert "corpus_visibility" in {p.name for p in pipeline.params}, pipeline.name


@pytest.mark.parametrize("pipeline", _PIPELINES, ids=lambda p: p.name)
def test_the_output_stage_keys_on_the_label_and_reads_no_licensing_record(pipeline):
    out = next(s for s in pipeline.stages if s.name == pipeline.output)
    assert "corpus_visibility" in out.params  # a changed label re-runs the stage that stamps it
    read = list(out.dataset_files(None)) if out.uses_dataset and out.dataset_files is not None else []
    assert not [f for f in read if f.startswith("_home/")], read


@pytest.mark.parametrize("pipeline", _PIPELINES, ids=lambda p: p.name)
def test_the_toy_label_is_the_launchers_label_of_the_toy_corpus(tmp_path, pipeline):
    """The goldens and the parity tests run each driver with its `TOY_PARAMS`: its label must be the one the launcher
    gives the toy corpus (`arm_policy.corpus_label` over the staged toy units and the toy's own selection)."""
    from scripts._coordination_corpus import selection_from_args
    from scripts._driver_sources import staged_flat_refs
    from scripts._toy_corpora import TOY_BUILDERS, TOY_PARAMS
    from scripts.hf_jobs.arm_policy import corpus_label

    args = TOY_PARAMS[pipeline.module]
    data = TOY_BUILDERS[pipeline.module](tmp_path / "data")
    units = [
        {"stem": r.stem, "game": r.game, "source_provider": r.source_provider}
        for r in staged_flat_refs(data, args[args.index("--dataset") + 1])
    ]
    assert args[args.index("--corpus-visibility") + 1] == corpus_label(units, **selection_from_args(args))
