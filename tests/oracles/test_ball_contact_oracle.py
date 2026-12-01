"""Oracle of the contact detection pass (refit spec 5.8b and 9): ``detect_ball_contacts`` with the per-candidate
player lookup from arrays equals the reference (the per-candidate ``RowGroups.get`` slice, after the overhead rule) bit
for bit -- values, dtypes, column order and index -- on the synthetic contact match (every ``z_source`` the overhead
rule reads) and on the committed frames of each provider. Production scale: every staged match
(``scripts/oracles/ball_contact.py``, on the DGX).
"""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.tracking import detect_ball_contacts
from silly_kicks.tracking.schema import z_source_for
from tests.oracles._reference.ball_contact import detect_ball_contacts as detect_ball_contacts_reference
from tests.tracking._provider_inputs import load_provider_frames
from tests.tracking.test_ball_contact import _synthetic_match_frames


def _assert_equal(frames: pd.DataFrame) -> None:
    old = detect_ball_contacts_reference(frames)
    new = detect_ball_contacts(frames)
    assert len(old) > 0, "a vacuous fixture: the reference found no contact"
    assert first_difference(old, new) is None, first_difference(old, new)


@pytest.mark.parametrize("z_source", ["measured", "estimated", "absent", "by_row"])
def test_synthetic_match_equals_the_reference(z_source):
    frames = _synthetic_match_frames()
    if z_source == "by_row":  # the GS rule: measured where detected, estimated where not
        frames["z_source"] = ["measured" if i % 3 else "estimated" for i in range(len(frames))]
    else:
        frames["z_source"] = z_source
    _assert_equal(frames)


@pytest.mark.parametrize("provider", ["sportec", "metrica", "skillcorner", "gradientsports"])
def test_provider_frames_equal_the_reference(provider):
    frames = load_provider_frames(provider)
    if "z" not in frames.columns:
        frames["z"] = 0.5
    if "z_source" not in frames.columns:
        frames["z_source"] = z_source_for(provider, frames) if "visibility" in frames.columns else "measured"
    _assert_equal(frames)
