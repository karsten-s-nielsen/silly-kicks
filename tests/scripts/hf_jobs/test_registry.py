import pathlib

import pytest

from scripts.hf_jobs import registry as reg

REPO = pathlib.Path(__file__).resolve().parents[3]


def _population() -> set[str]:
    # ADR-056: derive the population, assert it exactly. A trainer = scripts/train_<name>.py.
    return {p.stem[len("train_") :] for p in (REPO / "scripts").glob("train_*.py")}


@pytest.mark.repo_guard
def test_registry_covers_population_exactly():
    covered = set(reg.trainer_specs()) | set(reg.trainer_specs(blocked=True))
    assert covered == _population(), covered.symmetric_difference(_population())


def test_blocked_is_exactly_gk_retention_and_nonempty():
    assert set(reg.trainer_specs(blocked=True)) == {"gk_retention"}
    assert reg.get("gk_retention").databricks_blocked is True


def test_every_weights_path_has_a_loadable_committed_model():
    # Head-to-head LOADS the committed model from these dirs (not a metrics.json -- 3 trainers ship none).
    for spec in reg.trainer_specs().values():
        for wp in spec.weights_paths:
            d = REPO / "silly_kicks" / wp
            assert d.is_dir(), f"{spec.name}: missing {d}"
            assert any((d / f).exists() for f in ("model.json", "rfcde_weights.npz", "metadata.json")), (
                f"{spec.name}: no loadable committed model artifact in {wp}"
            )


def test_floor_config_is_sane_and_has_a_scorer():
    from scripts.hf_jobs.headtohead import scorer_for  # one head-to-head scorer per launchable trainer

    for spec in reg.trainer_specs().values():
        assert spec.metric_direction in {"lower_better", "higher_better"}
        assert spec.delta > 0
        assert scorer_for(spec.name) is not None, f"{spec.name}: no head-to-head scorer registered"
