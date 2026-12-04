"""Oracle of the nearest-opponent lookup (refit spec 5.8b and 9, the defensive-credit family's hot callee): the
copy-free ``opponents_within`` equals the reference (a copy of every opponent row) bit for bit, dtypes included, on
frames with every team-id and player-id dtype the library carries, NaN teams, ball and keeper rows, both flips, the
keeper exclusion and thresholds from 0 to infinity; and ``compute_defensive_credits`` gives the same long-form credits
with the reference patched in.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.tracking import _opponent_resolution
from silly_kicks.tracking._opponent_resolution import opponents_within
from silly_kicks.tracking.defensive_credit import _resolution
from tests.oracles._family_run import PROVIDERS, assert_family_equals_reference_run, has_value, provider_inputs
from tests.oracles._reference.opponents_within import opponents_within_reference


def _frame(rng, team_kind: str, n_players: int) -> pd.DataFrame:
    teams = rng.choice([10, 20], n_players)
    nan_team = rng.random(n_players) < 0.08
    pid = np.arange(1, n_players + 1) * 7
    frame = pd.DataFrame(
        {
            "frame_id": 500,
            "player_id": pd.array([*pid.tolist(), pd.NA], dtype="Int64"),
            "x": np.append(rng.uniform(-2.0, 107.0, n_players), 50.0).astype("float32"),
            "y": np.append(rng.uniform(-2.0, 70.0, n_players), 30.0).astype("float32"),
            "is_ball": [False] * n_players + [True],
            "is_goalkeeper": [*(rng.random(n_players) < 0.1).tolist(), False],
        }
    )
    # plain float64 with NaN: `pd.array` of floats is a nullable Float64 array (<NA>), which pandas 2.1 refuses to
    # convert to a numpy float array below
    team = np.array([np.nan if m else float(t) for t, m in zip(teams, nan_team, strict=True)] + [np.nan])
    if team_kind == "Int64":
        frame["team_id"] = pd.array([pd.NA if pd.isna(v) else int(v) for v in team], dtype="Int64")
    elif team_kind == "category":
        frame["team_id"] = pd.Categorical([None if pd.isna(v) else int(v) for v in team])
    elif team_kind == "string":
        frame["team_id"] = [None if pd.isna(v) else f"t{int(v)}" for v in team]
    else:  # float64 with NaN, the frames' pre-ADR-058 shape
        frame["team_id"] = np.asarray(team, dtype="float64")
    frame.index = rng.permutation(np.arange(100, 100 + len(frame)))  # a non-default index, as a frame slice has
    return frame


@pytest.mark.parametrize("team_kind", ["Int64", "category", "string", "float64"])
def test_the_lookup_equals_the_reference(team_kind):
    rng = np.random.default_rng(11)
    for n_players in (0, 1, 3, 22, 30):
        for _ in range(25):
            frame = _frame(rng, team_kind, n_players)
            acting = "t10" if team_kind == "string" else 10
            for flip in (False, True):
                for threshold in (0.0, 3.5, 12.0, np.inf):
                    for exclude_gk in (False, True):
                        kw: dict[str, Any] = dict(
                            anchor_x=float(rng.uniform(0, 105)),
                            anchor_y=float(rng.uniform(0, 68)),
                            acting_team_id=acting,
                            threshold_m=threshold,
                            flip=flip,
                            exclude_goalkeeper=exclude_gk,
                        )
                        old = opponents_within_reference(frame, **kw)
                        new = opponents_within(frame, **kw)
                        assert first_difference(old, new) is None, (team_kind, n_players, kw)
                        assert list(old.dtypes) == list(new.dtypes)


def test_the_family_credits_equal_the_reference(monkeypatch, fitted_xt):
    from silly_kicks.tracking.defensive_credit import compute_defensive_credits
    from tests.tracking._defensive_credit_fixtures import frame_with_defender, one_action

    scenes = []
    cases = (("shot", "fail", 96.0), ("pass", "fail", 96.0), ("pass", "success", 97.0), ("shot", "success", 99.0))
    for tn, rn, dx in cases:
        a = one_action(type_name=tn, result_name=rn, start_x=95.0, start_y=34.0)
        a["shot_blocked"] = pd.array([pd.NA], dtype="boolean")
        a["cross_blocked"] = pd.array([pd.NA], dtype="boolean")
        a["shot_on_target_derived"] = pd.array([pd.NA], dtype="boolean")
        a["xg"] = [0.25 if tn == "shot" else np.nan]
        scenes.append((a, frame_with_defender(defender_x=dx, defender_y=34.0)))
    seen = 0
    for actions, frames in scenes:
        with monkeypatch.context() as m:
            m.setattr(_resolution, "opponents_within", opponents_within_reference)
            old = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
        new = compute_defensive_credits(actions, frames, xg_column="xg", xt=fitted_xt)
        assert first_difference(old, new) is None
        seen += len(new)
    assert seen > 0  # non-vacuous: the scenes produce credit rows


def test_the_oracle_has_teeth():
    rng = np.random.default_rng(5)
    frame = _frame(rng, "Int64", 22)
    kw: dict[str, Any] = dict(anchor_x=50.0, anchor_y=34.0, acting_team_id=10, threshold_m=np.inf, flip=False)
    new = opponents_within(frame, **kw)
    new.loc[0, "distance_m"] = np.nextafter(new.loc[0, "distance_m"], np.inf)
    assert first_difference(opponents_within_reference(frame, **kw), new) is not None
    assert _opponent_resolution.opponents_within is opponents_within


def _credit_scenes():
    from tests.tracking._defensive_credit_fixtures import frame_with_defender, one_action

    cases = (("shot", "fail", 96.0), ("pass", "fail", 96.0), ("pass", "success", 97.0), ("shot", "success", 99.0))
    for tn, rn, dx in cases:
        actions = one_action(type_name=tn, result_name=rn, start_x=95.0, start_y=34.0)
        actions["xg"] = [0.25 if tn == "shot" else np.nan]
        frames = frame_with_defender(defender_x=dx, defender_y=34.0).assign(z=0.0)  # the goalmouth fallback reads z
        yield f"{tn}-{rn}", (actions, frames)


def test_the_defensive_credit_family_equals_the_reference_run_on_credit_scenes(monkeypatch):
    patches = [(_resolution, "opponents_within", opponents_within_reference)]
    outs = [
        assert_family_equals_reference_run(
            monkeypatch, inputs, "add_defensive_credit", patches, value_column="n_defensive_credits"
        )
        for _name, inputs in _credit_scenes()
    ]
    assert any(has_value(out, "n_defensive_credits") for out in outs)  # non-vacuous


@pytest.mark.parametrize("provider", PROVIDERS)
def test_the_defensive_credit_family_equals_the_reference_run_on_providers(provider, monkeypatch):
    assert_family_equals_reference_run(
        monkeypatch,
        provider_inputs(provider),
        "add_defensive_credit",
        [(_resolution, "opponents_within", opponents_within_reference)],
        value_column="n_defensive_credits",
    )
