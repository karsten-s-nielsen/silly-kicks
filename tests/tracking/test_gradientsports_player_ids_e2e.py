"""TF-24 PR-A e2e: real GS data proves carrier accuracy 0.0 -> nonzero (the bug fix).

Sources GS WC2022 (owner-tier / private) from the pining-for-the-data mock provider API, through the
loader of the scripts: the typed reader and ``to_frames`` (ADR-145). Env-gated (skips in CI and whenever
the owner token is absent). NO local paths; commits nothing GS-derived (licence gate)."""

from __future__ import annotations

import os

import pytest

from silly_kicks.spadl import config as spadlconfig

_TOKEN = os.environ.get("PINING_FOR_THE_DATA_TOKEN")  # owner-tier bearer; GS is private


@pytest.mark.e2e
@pytest.mark.skipif(not _TOKEN, reason="PINING_FOR_THE_DATA_TOKEN not set")
def test_real_gs_carrier_accuracy_nonzero():
    from scripts._loader_pining import load_matches
    from silly_kicks.tracking import infer_ball_carrier, link_actions_to_frames

    _, _, actions, frames, _ = next(
        load_matches(providers=["gradientsports"], max_per_provider=1, tracking_limit=3000, token=_TOKEN)
    )
    last = actions["period_id"].map(frames.groupby("period_id")["time_seconds"].max())
    on_ball = actions["type_id"].isin([spadlconfig.actiontype_id[t] for t in ("pass", "dribble", "shot")])
    actions = actions[on_ball & (actions["time_seconds"] <= last)]
    assert len(actions) > 0, "no on-ball events fell inside the loaded tracking window"

    carrier = infer_ball_carrier(frames)[["period_id", "frame_id", "ball_carrier_player_id"]]
    pointers, _ = link_actions_to_frames(actions, frames)
    linked = actions.merge(pointers[["action_id", "frame_id"]].dropna(), on="action_id").astype({"frame_id": "int64"})
    linked = linked.merge(carrier, on=["period_id", "frame_id"]).dropna(subset=["ball_carrier_player_id"])
    accuracy = (linked["player_id"] == linked["ball_carrier_player_id"]).mean()
    assert accuracy > 0.0, f"GS carrier accuracy {accuracy} -- the 0.0 regression is NOT fixed"
