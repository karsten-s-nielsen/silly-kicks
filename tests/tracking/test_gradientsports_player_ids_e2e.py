"""TF-24 PR-A e2e: real GS data proves carrier accuracy 0.0 -> nonzero (the bug fix).

Sources GS WC2022 (owner-tier / private): the staged raw files in the data-test job, else the pining-for-the-data
mock provider API (owner rulings 72, 79). Skips where neither is reachable (CI). NO local paths; commits nothing
GS-derived (licence gate)."""

from __future__ import annotations

import bz2
import json
import os
import urllib.error
import urllib.request

import pandas as pd
import pytest

from tests._staged_source import raw_files, unavailable

# API base is the deployed mock-provider URL (NOT a secret; includes the /v1 stage); the OWNER
# token is read from the env (never hardcoded -- it is the gated secret).
_API = os.environ.get("PINING_API_URL", "https://ozqgk9a3ji.execute-api.us-east-1.amazonaws.com/v1")
_TOKEN = os.environ.get("PINING_FOR_THE_DATA_TOKEN")  # owner-tier bearer; GS is private
_PROVIDER = "gradientsports"


def _get_json(path: str) -> object:
    req = urllib.request.Request(f"{_API}{path}", headers={"Authorization": f"Bearer {_TOKEN}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_artifact(match_id: str, artifact: str) -> bytes:
    """Two-step gated download (mirrors scripts/verify_gradient_load.py): GET the API with the
    bearer -> 302 -> GET the presigned S3 URL WITHOUT the bearer (S3 rejects double-auth)."""
    path = f"/{_PROVIDER}/matches/{match_id}/{artifact}"

    class _NoFollow(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    api_req = urllib.request.Request(f"{_API}{path}", headers={"Authorization": f"Bearer {_TOKEN}"})
    try:
        with urllib.request.build_opener(_NoFollow).open(api_req, timeout=30) as resp:
            return resp.read()  # direct 200 (unlikely for the 302 path)
    except urllib.error.HTTPError as e:
        if e.code != 302:
            raise
        location = e.headers["Location"]
    with urllib.request.urlopen(urllib.request.Request(location), timeout=120) as resp:
        return resp.read()


def _gs_raw_artifacts() -> tuple[str, dict[str, bytes]]:
    """``(match_id, {artifact: bytes})`` of the first match with all four artifacts: the staged raw files in the job,
    else the first match of the pining listing."""
    roles = ("metadata", "roster", "events", "tracking")
    staged = raw_files(_PROVIDER, roles=roles)  # owner rulings 72, 79
    if staged is not None:
        match_id, paths = staged
        return match_id, {r: paths[r].read_bytes() for r in roles}
    match_id = str(_get_json(f"/{_PROVIDER}/matches")["matches"][0]["id"])  # type: ignore[index]
    return match_id, {r: _fetch_artifact(match_id, r) for r in roles}


def _read_jsonl(raw: bytes) -> list[dict]:
    text = bz2.decompress(raw).decode("utf-8") if raw[:2] == b"BZ" else raw.decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


@pytest.mark.e2e
@pytest.mark.skipif(unavailable() is not None, reason=str(unavailable()))
def test_real_gs_carrier_accuracy_nonzero():
    from silly_kicks.tracking import infer_ball_carrier, link_actions_to_frames
    from silly_kicks.tracking.gradientsports import add_gradientsports_player_ids, convert_to_frames

    match_id, raw = _gs_raw_artifacts()

    meta = json.loads(raw["metadata"])[0]  # metadata artifact is a 1-element list
    roster_raw = json.loads(raw["roster"])
    events_raw = json.loads(raw["events"])
    frames_raw = _read_jsonl(raw["tracking"])[:3000]  # slice for runtime

    home_team_id = int(meta["homeTeam"]["id"])
    away_team_id = int(meta["awayTeam"]["id"])
    roster = pd.DataFrame(
        {
            "team_id": [int(r["team"]["id"]) for r in roster_raw],
            "shirt_number": [str(r["shirtNumber"]) for r in roster_raw],
            "player_id": [int(r["player"]["id"]) for r in roster_raw],
            "position_group_type": [r.get("positionGroupType") for r in roster_raw],
        }
    )

    # flatten tracking JSONL -> jersey-keyed long form through the production loader's flattener (one place;
    # period-relative clock, ADR-133; the raw per-object flags ride along, refit 4.144.0)
    from scripts._loader_pining import _gs_frame_rows

    jersey_frames = pd.DataFrame(_gs_frame_rows(frames_raw, int(match_id)))

    resolved, report = add_gradientsports_player_ids(
        jersey_frames, roster, home_team_id=home_team_id, away_team_id=away_team_id
    )
    assert report.n_matched > 0
    frames, _ = convert_to_frames(
        resolved,
        home_team_id=home_team_id,
        home_team_start_left=bool(meta.get("homeTeamStartLeft", True)),
        output_convention="ltr",
    )
    carrier = infer_ball_carrier(frames)
    assert len(carrier.dropna(subset=["ball_carrier_player_id"])) > 0
    # supporting: resolved carrier ids live in the events int player.id space
    assert carrier["ball_carrier_player_id"].dropna().isin(roster["player_id"]).mean() > 0

    # --- LOAD-BEARING proof (C3): real events<->tracking carrier join via RAW on-ball event
    # actor ids (gameEvents.playerId IS the events int player_id space). No SPADL conversion.
    on_ball_types = {"PA", "CR", "SH", "BC"}  # actor == ball carrier for these
    acts = []
    for ev in events_raw:
        ge = ev.get("gameEvents") or {}
        pe = ev.get("possessionEvents") or {}
        pid, tid, per, t = ge.get("playerId"), ge.get("teamId"), ge.get("period"), ge.get("startGameClock")
        if ge.get("gameEventType") != "OTB" or pe.get("possessionEventType") not in on_ball_types:
            continue
        if pid is None or per is None or t is None:
            continue
        acts.append(
            dict(
                action_id=len(acts),
                game_id=int(match_id),
                period_id=int(per),
                time_seconds=float(t),
                team_id=int(tid) if tid is not None else 0,
                player_id=int(pid),
                type_name="pass",
            )
        )
    actions = pd.DataFrame(acts)
    fmax = frames.groupby("period_id")["time_seconds"].max().to_dict()
    actions = actions[actions.apply(lambda r: r["time_seconds"] <= fmax.get(r["period_id"], -1), axis=1)]
    assert len(actions) > 0, "no on-ball events fell inside the loaded tracking window"

    pointers, _ = link_actions_to_frames(actions, frames)
    linked = (
        actions.merge(pointers[["action_id", "frame_id"]], on="action_id")
        .merge(
            carrier[["game_id", "period_id", "frame_id", "ball_carrier_player_id"]],
            on=["game_id", "period_id", "frame_id"],
            how="left",
        )
        .dropna(subset=["ball_carrier_player_id"])
    )
    accuracy = (linked["player_id"] == linked["ball_carrier_player_id"]).mean()
    assert accuracy > 0.0, f"GS carrier accuracy {accuracy} -- the 0.0 regression is NOT fixed"
