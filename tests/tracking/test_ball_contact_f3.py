"""The overhead rule (refit spec 5.10): a ball above ``contact_max_z_m`` removes a contact only when its ``z_source`` is
``measured``. An estimated or absent z never removes a contact, and a NaN z never does. The contact mark is the existing
``aerial_source`` (owner ruling 2026-11-21): the provenance of the contact's aerial judgments, ``is_aerial`` and
this overhead rule. No data-profile switch.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from silly_kicks.tracking import _ball_contact as bc

_PLAYER = pd.DataFrame({"player_id": [7], "x": [10.0], "y": [10.0]})


def _attribute(z: float, z_source: str):
    return bc._attribute(
        0, np.array([10.0]), np.array([10.0]), np.array([z]), np.array([z_source], dtype=object), _PLAYER,
        bc.BallContactParams(),
    )  # fmt: skip


def test_f3_measured_z_above_limit_removes_contact():
    pid, _ = _attribute(4.0, "measured")
    assert pd.isna(pid)


@pytest.mark.parametrize("z_source", ["estimated", "absent"])
def test_f3_estimated_z_above_limit_keeps_contact(z_source):
    pid, dist = _attribute(4.0, z_source)
    assert pid == 7 and dist == 0.0


def test_f3_nan_z_measured_keeps_contact():
    pid, _ = _attribute(float("nan"), "measured")
    assert pid == 7


def test_a_measured_ball_at_the_limit_is_still_a_contact():
    pid, _ = _attribute(bc.BallContactParams().contact_max_z_m, "measured")
    assert pid == 7


def _overhead_scene(z_source: str) -> pd.DataFrame:
    from tests.tracking.test_ball_contact import _synthetic_match_frames

    frames = _synthetic_match_frames(gap_period2=False)
    high = frames["is_ball"] & (frames["frame_id"] >= 18)
    frames.loc[high, "z"] = np.float32(3.5)  # contact B is now overhead: above the 2.6 m limit
    return frames.assign(z_source=z_source)


def test_detect_contacts_keeps_the_overhead_contact_only_without_a_measured_z():
    measured = bc.detect_ball_contacts(_overhead_scene("measured"))
    estimated = bc.detect_ball_contacts(_overhead_scene("estimated"))
    near_b = lambda out: out[(out["frame_id"] >= 18) & (out["frame_id"] <= 22)]  # noqa: E731
    assert near_b(measured)["player_id"].isna().all()  # measured overhead: not a contact (unresolved)
    assert (near_b(estimated)["player_id"] == 9).any()  # estimated: the contact stays, attributed to B
    assert set(estimated["aerial_source"].astype(object)) == {"estimated"}  # the mark says why
    assert set(measured["aerial_source"].astype(object)) == {"measured"}


def test_no_data_profile_switch():
    params = inspect.signature(bc._attribute).parameters
    assert "overhead_active" not in params and "zsrc" in params
    assert "overhead_active" not in {f.name for f in bc.BallContactParams.__dataclass_fields__.values()}


def test_the_mark_is_the_contact_frames_z_source():
    from tests.tracking.test_ball_contact import _synthetic_match_frames

    frames = _synthetic_match_frames()
    ball = frames[frames["is_ball"]].set_index(["period_id", "frame_id"])
    mixed = frames.assign(z_source=np.where(frames["frame_id"] % 2 == 0, "measured", "estimated"))
    out = bc.detect_ball_contacts(mixed)
    src = mixed[mixed["is_ball"]].set_index(["period_id", "frame_id"])["z_source"]
    assert len(out) and len(ball)
    for _, row in out.iterrows():
        assert row["aerial_source"] == src.loc[(row["period_id"], row["frame_id"])]
