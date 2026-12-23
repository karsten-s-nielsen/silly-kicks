"""Corner bundled-weights gate (receiver pattern): RunZoneModel + CornerRoutineModel ship with full
provenance + a wheel model card, to the standard of the tracking peers.

The corner weights are params-only npz bundled IN the wheel (not HF-published; an xy-snapshot encoder
does not fit the frame-scorer Hub harness -- `validate_hub_variants`). This gate is corner-scoped: the
tracking POLICY / CARD / CONTRACT registries (`test_bundled_weights_corpus_policy`,
`test_model_cards_match_bundles`, `test_feature_contract`) only see `silly_kicks/tracking`, so the
corner bundles get this parallel gate instead. The repo-wide `test_bundled_weights_classification`
(float32 policy) and `test_artifact_provenance_output` DO glob all of `silly_kicks`, so the corner
dirs are registered there too. Complete by enumeration (ADR-056): the discovered bundle set equals the
registry exactly. Per bundle dir:

  - `training_commit` non-null (ADR-011 provenance; the repo-wide `test_artifact_provenance_output`
    also enforces this, pinned here corner-scoped for a close, legible failure);
  - only params-only + the fit record + the model card ship (no raw provider data / reversible ids -- the
    reversibility policy that lets a derived artifact be redistributed), and the fit record holds counts and sums
    alone;
  - a `MODEL_CARD.md` stating a provenance line that cites the bundle's `training_commit`;
  - the model loads fail-closed (RunZoneModel: SHA256 + feature-contract + chirality; CornerRoutineModel:
    SHA256 integrity).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

_ROOT = Path("silly_kicks/corners")
#: bundle dir (relative to _ROOT) -> the public loader class on `silly_kicks.corners`.
_BUNDLES = {
    "_run_zone_weights/default": "RunZoneModel",
    "_routine_weights/default": "CornerRoutineModel",
}
#: The COMPLETE set of files a corner bundle may ship: learned parameters, metadata, the integrity
#: manifest, the record of the fit, and the wheel model card. Anything else (raw frames, reversible ids) is a leak.
_ALLOWED_FILES = {"model.npz", "metadata.json", "metrics.json", "SHA256SUMS", "MODEL_CARD.md"}
#: The only text that a fit record holds outside its input contract (which names columns and classes).
_RECORD_TEXT = {"generation", "run_commit", "run_tree_state"}


def _discover() -> set[str]:
    return {
        p.relative_to(_ROOT).as_posix()
        for base in _ROOT.glob("_*_weights")
        for p in base.glob("*")
        if p.is_dir() and p.name != "__pycache__" and not p.name.startswith(".")
    }


def _meta(rel: str) -> dict:
    return json.loads((_ROOT / rel / "metadata.json").read_text(encoding="utf-8"))


def test_population_is_exact():
    assert _discover() == set(_BUNDLES)


@pytest.mark.parametrize("rel", sorted(_BUNDLES))
def test_bundle_carries_training_commit(rel):
    assert _meta(rel).get("training_commit"), f"{rel} metadata has no training_commit (ADR-011 provenance)"


@pytest.mark.parametrize("rel", sorted(_BUNDLES))
def test_bundle_is_params_only(rel):
    extra = {p.name for p in (_ROOT / rel).iterdir() if p.is_file()} - _ALLOWED_FILES
    assert not extra, f"{rel} ships non-allowlisted files {sorted(extra)} -- bundles are params-only + card"


def _record_violations(record: dict) -> list[str]:
    """The entries of a fit record that are no number, no truth value and no known text: a match id would be one. The
    one list that a record may hold is of part numbers under ``new_numbers``, each below the count of run columns."""
    out: list[str] = []

    def part_numbers(value, n_runs) -> bool:
        return isinstance(value, list) and all(type(k) is int and 0 <= k < n_runs for k in value)

    def walk(value, path: str) -> None:
        if isinstance(value, dict):
            for key, sub in value.items():
                if key == "new_numbers" and isinstance(sub, dict):
                    sub = {k: v for k, v in sub.items() if not part_numbers(v, value.get("n_runs", 0))}
                walk(sub, f"{path}.{key}" if path else key)
        elif isinstance(value, list) or not (value is None or isinstance(value, bool | int | float)):
            out.append(path)

    walk({k: v for k, v in record.items() if k != "input_contract" and k not in _RECORD_TEXT}, "")
    return out


@pytest.mark.parametrize("rel", sorted(_BUNDLES))
def test_fit_record_holds_counts_alone(rel):
    record = json.loads((_ROOT / rel / "metrics.json").read_text(encoding="utf-8"))
    assert record["n_games"] > 0 and not _record_violations(record)


def test_the_record_check_catches_ids():
    """Anti-vacuity: a list of ids and a text id are both reported."""
    assert _record_violations({"n_games": 1, "ids": ["1"], "verdicts": {"match": "1"}}) == ["ids", "verdicts.match"]


@pytest.mark.parametrize(
    ("fit", "reported"),
    [
        ({"n_runs": 78, "new_numbers": {"start_zones": [], "routines": [0, 13]}}, []),
        ({"n_runs": 78, "new_numbers": {"start_zones": [78], "routines": ["3"]}}, ["start_zones", "routines"]),
        ({"n_runs": 78, "new_numbers": {"end_zones": [True], "routines": [-1]}}, ["end_zones", "routines"]),
        ({"new_numbers": {"routines": [3]}}, ["routines"]),  # no count of run columns: nothing says what a number is
    ],
)
def test_the_record_check_reads_the_new_numbers(fit, reported):
    """The trainer lists the numbers that name a new zone or routine. A match id in such a list is reported, and so is
    a list of small numbers under another key."""
    assert _record_violations({"verdicts": fit}) == [f"verdicts.new_numbers.{key}" for key in reported]
    assert _record_violations({"verdicts": {"n_runs": 78, "other": {"routines": [3]}}}) == ["verdicts.other.routines"]


@pytest.mark.parametrize("rel", sorted(_BUNDLES))
def test_bundle_card_cites_its_training_commit(rel):
    card = (_ROOT / rel / "MODEL_CARD.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    commit = _meta(rel)["training_commit"]
    assert "**Provenance" in card, f"{rel} MODEL_CARD.md carries no provenance line"
    assert commit[:7] in card, f"{rel} MODEL_CARD.md must cite its training_commit {commit[:7]}"


@pytest.mark.parametrize("rel", sorted(_BUNDLES))
def test_bundle_loads_fail_closed(rel):
    import silly_kicks.corners as corners

    getattr(corners, _BUNDLES[rel]).load(_ROOT / rel)  # SHA256 + (RunZoneModel) feature-contract + chirality
