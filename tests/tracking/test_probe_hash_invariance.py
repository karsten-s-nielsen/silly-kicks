"""The probe-frame hashes are pandas-major-invariant (ADR-057; ADR-040 chirality; ADR-050 feature contract).

Each trained artifact stores the SHA-256 of the probe frame that its load-time check recomputes. Three sites hash a
probe frame: the feature contract (``feature_contract``), the chirality fingerprint (``chirality_fingerprint``) and
the ghost-outfield blocks. A raw ``json.dumps(frame.to_dict("records"), default=str)`` gives a different digest on
pandas 2 and pandas 3 (numpy scalars and a None that becomes NaN on pandas 3), so a bundled artifact fingerprinted on
one major fails its probe check on the other, and ``load()`` then skips the fingerprint check with an
``UnverifiableFeatureContractWarning``. All three sites hash through one canonical form, so the digest is the same on
both majors and equal to the value that the bundled artifacts store.

This file runs on every CI leg (pandas 2 and pandas 3): no ``slow`` marker and no pandas-major skip.
"""

from __future__ import annotations

import json
import pathlib
import warnings
from collections.abc import Callable

import numpy as np
import pytest

import silly_kicks
from silly_kicks.corners import RunZoneModel
from silly_kicks.tracking import (
    GhostGkModel,
    GhostOutfieldModel,
    ReceiverModel,
    UnverifiableFeatureContractWarning,
    XCrossAttemptModel,
    XShotOccurrenceModel,
)
from silly_kicks.tracking._chirality import chirality_fingerprint
from silly_kicks.tracking._feature_contract import feature_contract
from silly_kicks.tracking._ghost_outfield import _outfield_feature_contract_block

_PACKAGE_ROOT = pathlib.Path(silly_kicks.__file__).resolve().parent

#: The digests that the bundled artifacts store, in full.
_FEATURE_CONTRACT_PROBE_SHA = "9f17a54c10b8237f1f60ac7f84953ac8948b90e92bbc45eabc7bc3378138b398"
_CHIRALITY_FRAME_SHA = "60ac605a31b32c94cd56ab8f4d730b65d37f26b3221ad26e9d75d161d817ee89"
_GHOST_OUTFIELD_PROBE_SHA = "aa21057f7aad69edf97d501dd978e48d2cf494089ce54f64b7c0d68d7a705cab"

#: The probe-hash keys that an artifact's JSON can hold.
_PROBE_KEYS = frozenset({"probe_sha256", "frame_sha256"})

#: The weight folder of each model family -> its public class. A new weight folder that stores a probe hash and is
#: missing here fails the load test (it cannot skip the check).
_LOADERS: dict[str, Callable[..., object]] = {
    "_ghost_gk_weights": GhostGkModel.load,
    "_ghost_outfield_weights": GhostOutfieldModel.load,
    "_receiver_weights": ReceiverModel.load,
    "_xcross_weights": XCrossAttemptModel.load,
    "_xshot_weights": XShotOccurrenceModel.load,
    "_run_zone_weights": RunZoneModel.load,
}

#: The bundled artifacts that store a probe hash today: 4 ghost-GK, 2 ghost-outfield, the receiver, 2 xCross,
#: 2 xShot and the corners run-zone model.
_EXPECTED_PROBE_ARTIFACTS = 12


def _feature_contract_site() -> str:
    return feature_contract(lambda: np.zeros(1), constants={})["probe_sha256"]


def _chirality_site() -> str:
    return chirality_fingerprint(lambda frame: np.zeros(len(frame)))["frame_sha256"]


def _ghost_outfield_site() -> str:
    return _outfield_feature_contract_block()["probe_sha256"]


@pytest.mark.parametrize(
    ("site", "stored"),
    [
        pytest.param(_feature_contract_site, _FEATURE_CONTRACT_PROBE_SHA, id="feature_contract"),
        pytest.param(_chirality_site, _CHIRALITY_FRAME_SHA, id="chirality"),
        pytest.param(_ghost_outfield_site, _GHOST_OUTFIELD_PROBE_SHA, id="ghost_outfield"),
    ],
)
def test_probe_hashes_equal_their_stored_values(site: Callable[[], str], stored: str) -> None:
    assert site() == stored


def _holds_probe_hash(node: object) -> bool:
    if isinstance(node, dict):
        return any(k in _PROBE_KEYS or _holds_probe_hash(v) for k, v in node.items())
    if isinstance(node, list):
        return any(_holds_probe_hash(v) for v in node)
    return False


def _probe_artifact_dirs() -> list[pathlib.Path]:
    """Every bundled artifact folder with a JSON file that holds a probe hash (the receiver keeps its hashes in
    ``model.json``, the others in ``metadata.json``)."""
    dirs: set[pathlib.Path] = set()
    for path in _PACKAGE_ROOT.rglob("*.json"):
        rel = path.relative_to(_PACKAGE_ROOT).parts
        if not any(p.startswith("_") and p.endswith("_weights") for p in rel[:-1]):
            continue
        if _holds_probe_hash(json.loads(path.read_text(encoding="utf-8"))):
            dirs.add(path.parent)
    return sorted(dirs)


def test_every_bundled_probe_artifact_is_counted() -> None:
    assert len(_probe_artifact_dirs()) == _EXPECTED_PROBE_ARTIFACTS


@pytest.mark.parametrize("artifact_dir", _probe_artifact_dirs(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_bundled_probe_artifact_verifies(artifact_dir: pathlib.Path) -> None:
    loader = _LOADERS[artifact_dir.parent.name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loader(artifact_dir)
    unverifiable = [w for w in caught if issubclass(w.category, UnverifiableFeatureContractWarning)]
    assert unverifiable == [], [str(w.message) for w in unverifiable]
