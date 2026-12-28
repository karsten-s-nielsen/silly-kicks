"""The cycle's premise: ghost positions on velocity-bearing frames do not move.

Captured on the unmodified tree BEFORE the refusal lands. If this test ever fails, the
degradation cycle has become a retrain trigger and the scope decision must be revisited
rather than absorbed.

**RE-CAPTURED at the ghost box-constant re-fit -- revisited, not absorbed.** The baseline above
guards the DEGRADATION cycle: it asserts that adding the velocity refusal did not move served
positions. What moved them here is a different cause entirely -- a DECLARED re-fit of the bundled
weights onto the canonical penalty-area constant -- which is the one condition under which this
baseline is expected to move, and absorbing it silently would have been the failure the docstring
warns about.

Measured effect of that re-fit on this fixture, recorded so the next reader does not have to
re-derive it -- pre-re-fit versus the SHIPPED weights, 6 rows, all finite: **max |dx| 0.2835 m,
max |dy| 1.5804 m, mean 0.4831 m, median 0.2511 m**. The baseline now pins the POST-re-fit
positions, so the tripwire still does its original job: any future degradation-class change that
moves these numbers fails again.

(The re-fit was performed twice -- once under scikit-learn 1.7.2, then again under 1.9.0 after the
training environment was pinned to Python 3.12 -- and these numbers are against the FINAL 1.9.0
weights. The intermediate capture is not recorded here on purpose: a baseline that pins weights
which were never shipped documents nothing.)

**RE-CAPTURED AGAIN at the ADR-067 native-SkillCorner re-fit (position-only cycle) -- revisited, not
absorbed.** The bundled ghost ``default`` was re-fit onto the NATIVE SkillCorner corpus (removing the
kloppy y-inversion contamination; ``training_commit=a0fc9f9``), which is again a DECLARED re-fit of
the bundled weights -- the one condition under which this baseline is expected to move. Measured
effect on this fixture (``sb360-fixture-2``), the prior box-constant kloppy ``default`` (de8ca604)
versus the SHIPPED native weights, 6 rows, all finite: **max |dx| 0.2029 m, max |dy| 0.8237 m,
mean 0.2218 m, median 0.1608 m**. The baseline now pins the POST-native-re-fit positions, so the
tripwire still fails on any future degradation-class change that moves them.

**RE-CAPTURED AGAIN at the ADR-089 both-axes convention re-fit (TF-60 Layer-3) -- revisited, not
absorbed.** All five bundled ghost-GK variants were re-fit after the goal-relative feature transform
was unified from x-only to the correct both-axes 180-degree point reflection (signed-y features + the
target ``gk_y`` now flip for a defended goal at high x; ADR-089/ADR-051 8b). Because the model's
served ``gr_y`` became goal-relative rather than absolute-frame y, ``add_ghost_gk``'s action-LTR
reprojection changed from a flip-GATED ``y -> 68 - gr_y`` (away only) to a UNIFORM ``y -> 68 - gr_y``:
the keeper's goal-relative flip is the complement of the acting team's action flip, so the per-action
reflection cancels against the model's own and both axes reproject uniformly. (The flip-gated form
double-flipped the flip=False rows once the model's y became goal-relative -- caught by
``test_ghost_gk_mirror_invariant``, which was transient-red on the chirality mismatch during Phase A
and so had not yet exercised its assertion.) This is a DECLARED re-fit + reprojection correction -- the
condition under which this baseline is expected to move. Measured effect on this fixture
(``sb360-fixture-2``), the prior ADR-067 native ``default`` (a0fc9f9) versus the SHIPPED both-axes
weights (``training_commit=4bda048``) with the corrected reprojection, 6 rows, all finite:
**max |dx| 0.5631 m, max |dy| 2.3927 m, mean 0.7452 m, median 0.2735 m** -- the small x delta and the
larger y delta are the both-axes signature. The baseline pins the POST-both-axes positions; the model
``gr_y`` is bit-identical across numpy 2.2.6 (py3.10) and 2.4.2 (py3.12+) (verified) and the uniform
``68 - gr_y`` is a deterministic transform of it, so ``assert_array_equal`` holds on every CI leg.

**RE-CAPTURED AGAIN at the F1b float32-frame re-fit (ADR-106) -- revisited, not absorbed.** The bundled
ghost-GK `default` was re-fit on float32-stored frames (training_commit=3ca609f), the DECLARED re-fit this
baseline is expected to move on. Measured effect on this fixture (``sb360-fixture-2``), the prior
both-axes weights (4bda048) versus the SHIPPED float32-frame weights, 6 rows, all finite:
**max |dx| 1.1511 m, max |dy| 2.1853 m, mean 1.1076 m, median 1.0077 m**.

**RE-CAPTURED AGAIN at the TF-65 velocity-gap re-fit (ADR-120, 4.134.0) -- revisited, not absorbed.** The
bundled ghost-GK `default` was re-fit on the dense-grid-corrected floor velocities
(``training_commit=a34e992``), the DECLARED re-fit this baseline is expected to move on -- the velocity-gap
fix removed fabricated through-gap velocity (500-850 m/s ball speed on broadcast providers) that feeds the
ghost velocity features, so served positions move. Measured effect on this fixture (``sb360-fixture-2``), the
prior F1b float32-frame weights (3ca609f) versus the SHIPPED velocity-corrected weights, 6 rows, all finite:
**max |dx| 1.7440 m, max |dy| 2.5304 m, mean 1.2866 m, median 1.2543 m**.

**RE-CAPTURED AGAIN at the cycle-6 re-fit (ADR-138, 4.150.0) -- revisited, not absorbed.** The bundled ghost-GK
`default` was re-fit on the match-context lookups by the goal rule, which read the score and the phase per period
(``training_commit=6771c1d``), the DECLARED re-fit this baseline is expected to move on. Measured effect on this
fixture's original 6-action scene (``sb360-fixture-3``), the prior launch-7 weights (a1a3b52; their served positions
equal TF-65's, so this baseline did not move at launch 7) versus the SHIPPED cycle-6 weights, 6 rows, all finite:
**max |dx| 0.2969 m, max |dy| 1.6735 m, mean 0.6470 m, median 0.3214 m**.

**RE-CAPTURED AGAIN at the re-fit on the bridge (ADR-146, 4.159.0) -- revisited, not absorbed.** The bundled ghost-GK
`default` was re-fit on the frames and the actions of the bridge, with seen keepers alone as labels
(``training_commit=e3216c1``). This is the DECLARED re-fit that this baseline moves on. Measured effect on the original
6-action scene (``sb360-fixture-3``), the cycle-6 weights (6771c1d) versus the new ones, 6 rows, all finite:
**max |dx| 1.0652 m, max |dy| 1.9646 m, mean 1.0734 m, median 1.0099 m**.

**RE-CAPTURED AGAIN at the re-fit on the repaired frames and actions of the bridge (ADR-147, ADR-148, 4.160.0) --
revisited, not absorbed.** The bundled ghost-GK `default` was re-fit (``training_commit=244e1ba``). This is the DECLARED
re-fit that this baseline moves on. Measured effect on the original 6-action scene (``sb360-fixture-3``), the weights of
4.159.0 (e3216c1) versus the new ones, 6 rows, all finite, equal bits on pandas 2.3.3 and 3.1.2:
**max |dx| 0.4542 m, max |dy| 1.6058 m, mean 0.8782 m, median 0.6698 m**.

**RE-CAPTURED AGAIN at the re-fit with the rule for an action with no time (ADR-141, 4.164.0) -- revisited, not
absorbed.** The bundled ghost-GK `default` was re-fit (``training_commit=e3bc4ea``) without the rows whose score or
phase is open. This is the DECLARED re-fit that this baseline moves on. Measured effect on the original 6-action scene
(``sb360-fixture-3``), the weights of 4.160.0 (244e1ba) versus the new ones, 6 rows, all finite, equal bits on pandas
2.3.3 and 3.1.2: **max |dx| 1.2047 m, max |dy| 1.7221 m, mean 0.9786 m, median 0.8624 m**.

**RE-CAPTURED AGAIN at the re-fit with the exact velocity filter (ADR-153, 4.165.0) -- revisited, not absorbed.** The
bundled ghost-GK `default` was re-fit (``training_commit=d004c73``) on speeds with other last digits, and with the
estimated kicks of free kicks and throw-ins (ADR-146). This is the DECLARED re-fit that this baseline moves on. Measured
effect on the original 6-action scene (``sb360-fixture-3``), the weights of 4.164.0 (e3bc4ea) versus the new ones, 6
rows, all finite, equal bits on pandas 2.3.3 and 3.1.2:
**max |dx| 0.9342 m, max |dy| 1.1843 m, mean 0.8684 m, median 0.9057 m**.

Corollary worth keeping: this is the ONLY committed golden that pins bundled-model OUTPUT.
``ghost_gk_kde_golden.npz`` stores input FEATURES (outputs are computed fresh) and
``ghost_gk_refactor_golden.npz`` uses locally-fit models, so neither moves on a re-fit -- verified
at this one, where exactly one golden failed and the other two were correctly unaffected.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import silly_kicks.tracking as T
from tests.sb360._fixture import build_leg_b

_BASELINE = pathlib.Path(__file__).parent / "data" / "ghost_velocity_path_baseline.npz"

#: The ORIGINAL 6-action scene (action_id 0-5). TF-54b (ADR-090) extended the SHARED SB360 fixture
#: with actions 6-9 (interceptions + an opponent pass) for its boundary-audit entry; those are
#: irrelevant to this bundled-ghost velocity-invariance tripwire, and the existing 6 served positions
#: are byte-identical with vs without them (verified: max|delta| 0.0). Slicing to the original scene
#: keeps the golden valid WITHOUT regenerating a bundled-model-output golden -- honouring this
#: docstring's "revisited, not absorbed" rule (the fixture grew; the model output did not move).
_ORIGINAL_SCENE_IDS = (0, 1, 2, 3, 4, 5)


def _serve():
    # Serve on the FULL fixture (linking needs the actions' real frames), then restrict the OUTPUT to
    # the original scene by action_id. The td actions (6-9) append rows the golden never covered; the
    # original 6 rows are byte-identical with vs without them (verified max|delta| 0.0).
    actions, frames, _links = build_leg_b()
    out = T.add_ghost_gk(actions, frames, home_team_id=1)
    out = out[out["action_id"].isin(_ORIGINAL_SCENE_IDS)]
    return out[["ghost_gk_x", "ghost_gk_y"]].to_numpy(dtype=float)


@pytest.mark.skipif(not _BASELINE.is_file(), reason="baseline not captured yet")
def test_velocity_path_positions_are_unchanged():
    ref = np.load(_BASELINE)["positions"]
    got = _serve()
    assert got.shape == ref.shape, f"row count changed: {got.shape} vs {ref.shape}"
    np.testing.assert_array_equal(got, ref)


def test_the_baseline_is_not_vacuous():
    """A baseline of all-NaN would make the assertion above pass while proving nothing."""
    got = _serve()
    assert len(got) > 0, "fixture produced no ghost rows"
    assert np.isfinite(got).all(), "velocity-bearing leg must produce finite ghosts"
