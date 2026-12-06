"""Oracle of the per-surface player lookup (refit spec 5.8b and 9, the id compares in family loops): on decomposed
Spearman surfaces of the SkillCorner, Gradient Sports and Sportec fixtures, ``player_surface`` and ``player_share``
equal the reference (one ``ids_match`` per call) for every player id, for the same id in other dtype forms, and for
ids that match nothing (the same error), bit for bit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.tracking.pitch_control import compute_pitch_control
from tests.oracles._family_run import PROVIDERS as PROVIDERS_FAMILY
from tests.oracles._family_run import assert_family_equals_reference_run, has_value, provider_inputs
from tests.oracles._reference.player_lookup import player_share_reference, player_surface_reference
from tests.tracking._provider_inputs import load_provider_frames

PROVIDERS = ("skillcorner", "gradientsports", "sportec")


@pytest.fixture(scope="module", params=PROVIDERS)
def surfaces(request):
    from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames

    frames = load_provider_frames(request.param)
    if "vx" not in frames.columns or frames["vx"].isna().all():
        frames = derive_velocities(smooth_frames(frames))
    team = frames.loc[~frames["is_ball"].astype(bool), "team_id"].dropna().iloc[0]
    out = []
    for _key, frame in list(frames.groupby(["game_id", "period_id", "frame_id"], sort=True))[::25]:
        out.append(compute_pitch_control(frame, team, decompose=True))
    return out


def _forms(pid):
    """The id, and the forms a caller from another source holds it in (ADR-019)."""
    forms = [pid, str(pid)]
    if isinstance(pid, (int, np.integer)):
        forms += [float(pid), np.int64(pid)]
    return forms


def _outcome(fn, surface, pid):
    try:
        return ("ok", fn(surface, pid))
    except ValueError as exc:
        return ("error", str(exc))


def test_every_player_and_form_equals_the_reference(surfaces):
    from silly_kicks.tracking.pitch_control._surface import PitchControlSurface

    n = 0
    for surface in surfaces:
        assert surface.player_ids is not None
        ids = [*surface.player_ids.tolist(), "no-such-player", None, pd.NA, -1]
        for pid in ids:
            for form in _forms(pid) if pid is not None and pid is not pd.NA else [pid]:
                for ref, live in (
                    (player_surface_reference, PitchControlSurface.player_surface),
                    (player_share_reference, PitchControlSurface.player_share),
                ):
                    old, new = _outcome(ref, surface, form), _outcome(live, surface, form)
                    assert first_difference(old, new) is None, (form, old[0], new[0])
                    n += 1
    assert n > 500  # non-vacuous


def test_the_oracle_has_teeth(surfaces):
    surface = surfaces[0]
    assert surface.player_ids is not None
    pid = surface.player_ids[0]
    old = player_surface_reference(surface, pid)
    new = surface.player_surface(pid).copy()
    new[0, 0] = np.nextafter(new[0, 0], np.inf)
    assert first_difference(old, new) is not None


@pytest.mark.parametrize("provider", PROVIDERS_FAMILY)
def test_the_player_influence_family_equals_the_reference_run(provider, monkeypatch):
    from silly_kicks.tracking.pitch_control._surface import PitchControlSurface

    out = assert_family_equals_reference_run(
        monkeypatch,
        provider_inputs(provider),
        "add_player_influence",
        [
            (PitchControlSurface, "player_surface", player_surface_reference),
            (PitchControlSurface, "player_share", player_share_reference),
        ],
        value_column="off_ball_xt_diff",
    )
    assert has_value(out, "off_ball_xt_diff")
