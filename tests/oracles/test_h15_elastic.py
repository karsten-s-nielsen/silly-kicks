"""Oracle of the ELASTIC alignment loops (refit spec 9): ``align_events_to_frames`` with the candidate players
canonicalized once per call and the frame lookups built in one pass equals the reference -- the branch's
``_elastic_sync.py`` after the action-time repair and before its canonicalization, kept test-only -- every column,
NaN-equal, bitwise, on the committed idsse fixture (J03WMX's events with its paired tracking), on a period with an own
goal, and on the alignable synthetic scenes. Production scale: every idsse match of the stage of record
(``scripts/oracles/h15_elastic.py``).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking import _elastic_sync
from silly_kicks.tracking._elastic_sync import align_events_to_frames
from tests.oracles._reference import elastic_sync as reference

_REFERENCE_FILE = Path("tests/oracles/_reference/elastic_sync.py")
#: The body sha256 the progress ledger records for the elastic-sync reference.
H15_REFERENCE_SHA256 = "d64b2954070cb1f002be681369406b3f73994b07f7872997ee18f17c87feeede"


def _idsse_paired() -> tuple[pd.DataFrame, pd.DataFrame]:
    from silly_kicks.spadl.sportec import convert_to_actions
    from tests.spadl.test_gk_fallback_integration import (
        _HOME_TEAM_ID,
        _HOME_TEAM_START_LEFT,
        _IDSSE_DIR,
        _load_tracking_frames,
    )

    events = pd.read_parquet(_IDSSE_DIR / "per_period_match.parquet")
    gk = set(events.loc[events["play_goal_keeper_action"].notna(), "player_id"].dropna().astype(str))
    actions, _ = convert_to_actions(
        events, home_team_id=_HOME_TEAM_ID, home_team_start_left=_HOME_TEAM_START_LEFT, goalkeeper_ids=gk
    )
    frames = _load_tracking_frames(game_id=str(actions["game_id"].dropna().unique()[0]))
    # The paired tracking carries the ball as ball_x / ball_y columns on the player rows: ELASTIC reads ball ROWS, so
    # each frame gets its ball row from those columns (the real DFL ball position of that frame).
    keys = ["game_id", "period_id", "frame_id"]
    ball = frames.drop_duplicates(keys)[[*keys, "time_seconds", "frame_rate", "source_provider", "ball_x", "ball_y"]]
    ball = ball.rename(columns={"ball_x": "x", "ball_y": "y"}).assign(is_ball=True, is_goalkeeper=False)
    missing = pd.Series(pd.NA, index=ball.index, dtype="object")
    ball = ball.assign(player_id=missing, team_id=missing).astype({"player_id": frames["player_id"].dtype})
    out = pd.concat([frames.assign(is_ball=False), ball], ignore_index=True)
    return actions, out.sort_values([*keys, "is_ball"], kind="stable").reset_index(drop=True)


def _with_an_own_goal(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """One action inside the tracked first-half window becomes an own goal on a bad touch."""
    tracked = frames.groupby("period_id")["time_seconds"].agg(["min", "max"])
    lo, hi = tracked.loc[1, "min"], tracked.loc[1, "max"]
    inside = actions.index[(actions["period_id"] == 1) & actions["time_seconds"].between(lo, hi)]
    out = actions.copy()
    row = inside[len(inside) // 2]
    out.loc[row, "type_id"] = spadlconfig.actiontype_id["bad_touch"]
    out.loc[row, "result_id"] = spadlconfig.result_id["owngoal"]
    if "type_name" in out.columns:
        out.loc[row, "type_name"] = "bad_touch"
    if "result_name" in out.columns:
        out.loc[row, "result_name"] = "owngoal"
    return out


def _both(actions, frames):
    return reference.align_events_to_frames(actions, frames), align_events_to_frames(actions, frames)


def test_h15_reference_is_the_branch_file_before_h15():
    text = _REFERENCE_FILE.read_text(encoding="utf-8")
    header, body = text.split("# fmt: off\n", 1)
    assert f"body sha256={H15_REFERENCE_SHA256}" in header and "oracle reference" in header
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == H15_REFERENCE_SHA256


def test_h15_oracle_bitwise_on_the_idsse_fixture():
    actions, frames = _idsse_paired()
    old, new = _both(actions, frames)
    assert first_difference(old, new) is None
    assert new["elastic_frame_id"].notna().any()  # non-vacuous: events aligned


def test_h15_oracle_bitwise_on_a_period_with_an_own_goal():
    actions, frames = _idsse_paired()
    owned = _with_an_own_goal(actions, frames)
    old, new = _both(owned, frames)
    assert first_difference(old, new) is None
    # owner ruling 139: an own goal adds no virtual goal event in either file, so no goal-rule branch is left to
    # exercise; the period with the own goal still aligns bitwise, and non-vacuously
    assert new["elastic_frame_id"].notna().any()


@pytest.mark.parametrize(("offset", "period", "rate"), [(0, 1, 25), (7, 2, 25), (0, 1, 10)])
def test_h15_oracle_bitwise_on_the_alignable_scenes(offset, period, rate):
    from tests.tracking.test_elastic_sync import _make_alignable

    frames, actions = _make_alignable(frame_offset=offset, period_id=period, frame_rate=rate)
    old, new = _both(actions, frames)
    assert first_difference(old, new) is None


def test_candidate_frames_canonicalize_ids_once(monkeypatch):
    from tests.tracking.test_elastic_sync import _make_alignable

    calls = {"n": 0}
    real = _elastic_sync.canonical_id_series

    def counting(s):
        calls["n"] += 1
        return real(s)

    monkeypatch.setattr(_elastic_sync, "canonical_id_series", counting)
    per_size = []
    for n_frames in (1, 3):
        frames, actions = _make_alignable()
        if n_frames == 3:  # the same scene three times over (later periods): three times the candidates
            parts = [frames.assign(period_id=p) for p in (1, 2, 3)]
            frames = pd.concat(parts, ignore_index=True)
            actions = pd.concat(
                [actions.assign(period_id=p, action_id=actions["action_id"] + 100 * p) for p in (1, 2, 3)],
                ignore_index=True,
            )
        calls["n"] = 0
        _elastic_sync._detect_candidate_frames(frames, params=_elastic_sync.ElasticSyncParams())
        per_size.append(calls["n"])
    assert per_size[0] == per_size[1] <= 1  # one canonical pass per call, whatever the candidate count


def test_h15_oracle_mutation_fails():
    actions, frames = _idsse_paired()
    old, new = _both(actions, frames)
    values = new["elastic_confidence"].to_numpy(dtype=float).copy()
    first = int(np.flatnonzero(~np.isnan(values))[0])
    values[first] = np.nextafter(values[first], np.inf)
    new["elastic_confidence"] = values
    assert first_difference(old, new) is not None
