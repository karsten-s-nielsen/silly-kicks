"""AtomicVAEP integration smoke test with tracking-aware features.

Loop 11 covers: AtomicVAEP(xfns=atomic_xfns_default + atomic_tracking_default_xfns)
.compute_features(...) reaches the tracking branch without errors. No AUC uplift
assertion (atomic synthetic noise floor is too high for a stable assertion).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.typed_ids import to_typed_ids


@pytest.mark.slow
def test_atomic_vaep_with_tracking_compute_features():
    from silly_kicks.atomic.tracking.features import atomic_tracking_default_xfns
    from silly_kicks.atomic.vaep.base import AtomicVAEP, xfns_default

    rng = np.random.default_rng(0)
    n = 50
    actions = pd.DataFrame(
        {
            "game_id": [1] * n,
            "original_event_id": [None] * n,
            "action_id": list(range(1, n + 1)),
            "period_id": [1] * n,
            "time_seconds": [t * 0.5 for t in range(n)],
            "team_id": rng.choice([1, 2], size=n),
            "player_id": rng.choice([11, 12, 21, 22], size=n),
            "x": rng.uniform(0, 105, size=n),
            "y": rng.uniform(0, 68, size=n),
            "dx": rng.uniform(-10, 10, size=n),
            "dy": rng.uniform(-5, 5, size=n),
            "type_id": [0] * n,
            "bodypart_id": [0] * n,
        }
    )
    rows = []
    for _, a in actions.iterrows():
        fid = int(a["time_seconds"] * 10)
        rows.append(
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                time_seconds=a["time_seconds"],
                frame_rate=10.0,
                player_id=a["player_id"],
                team_id=a["team_id"],
                is_ball=False,
                is_goalkeeper=False,
                x=a["x"],
                y=a["y"],
                z=float("nan"),
                speed=2.0,
                speed_source="native",
                ball_state="alive",
                team_attacking_direction="ltr",
                confidence=None,
                visibility=None,
                source_provider="synth",
            )
        )
        rows.append(
            dict(
                game_id=1,
                period_id=1,
                frame_id=fid,
                time_seconds=a["time_seconds"],
                frame_rate=10.0,
                player_id=99,
                team_id=2 if a["team_id"] == 1 else 1,
                is_ball=False,
                is_goalkeeper=False,
                x=a["x"] + 5.0,
                y=a["y"],
                z=float("nan"),
                speed=1.5,
                speed_source="native",
                ball_state="alive",
                team_attacking_direction="ltr",
                confidence=None,
                visibility=None,
                source_provider="synth",
            )
        )
    actions, frames = to_typed_ids(actions), to_typed_ids(pd.DataFrame(rows))
    game = pd.Series({"game_id": "1", "home_team_id": "1", "away_team_id": "2"})

    v = AtomicVAEP(xfns=list(xfns_default) + atomic_tracking_default_xfns)
    X = v.compute_features(game, actions, frames=frames)
    assert any("nearest_defender_distance_a0" in c for c in X.columns)


def test_feature_column_names_accepts_frame_aware_xfns():
    from silly_kicks.atomic.tracking.features import atomic_pitch_control_xfns
    from silly_kicks.atomic.vaep.features import feature_column_names

    assert len(feature_column_names(atomic_pitch_control_xfns(), nb_prev_actions=3)) == 3


@pytest.mark.slow
@pytest.mark.parametrize("which", ["the full list", "the sum of two lists"])
def test_an_atomic_model_fits_and_rates_with_the_mark(which):
    """The twin of ``test_a_model_fits_and_rates_with_the_mark``, on the same made match."""
    from silly_kicks.atomic.tracking import features as tf
    from silly_kicks.atomic.vaep.base import AtomicVAEP, xfns_default
    from tests.vaep.test_hybrid_with_tracking import _fits_and_rates_with_the_mark, _match_with_three_marks

    actions, frames = _match_with_three_marks()
    actions = actions.assign(dx=actions["end_x"] - actions["start_x"], dy=actions["end_y"] - actions["start_y"])
    actions = actions.rename(columns={"start_x": "x", "start_y": "y"}).drop(columns=["end_x", "end_y", "result_id"])
    two = tf.atomic_pre_shot_gk_default_xfns + tf.atomic_pre_shot_gk_angle_default_xfns
    lists = tf.atomic_pre_shot_gk_full_default_xfns if which == "the full list" else two
    _fits_and_rates_with_the_mark(AtomicVAEP(xfns=list(xfns_default) + lists), actions, frames)
