"""Event-anchored action<->frame y-identity gate --- the primary Gate-C closer (SkillCorner).

Kloppy-independent: links SkillCorner SPADL actions to the frames of ``to_frames`` via silly-kicks'
link_actions_to_frames, reprojects to action-LTR (ADR-028), asserts the BALL position at
the action instant ~= the action start coordinate. The ball is identity-free (no
player-id bridge) and is the most on-target Gate-C probe (the historical bug was
builder-y vs event-y at the action location).

The match is the open SkillCorner match 1886347: its events, and the part of its tracking that the
repository holds. Metrica is NOT event-anchored here --- its builder y is canonical-correct (validated
dx=dy=0 vs the kloppy gateway in test_builder_kloppy_parity_e2e).
"""

import json
import warnings

import pandas as pd

from silly_kicks.spadl import skillcorner
from silly_kicks.tracking._action_orientation import acting_team_attacks_rtl, reproject_to_action_ltr
from silly_kicks.tracking.utils import link_actions_to_frames
from tests._skillcorner_sample import skillcorner_keepers
from tests._typed_matches import FILES, frames

_TOL_M = 3.0  # action coord is the event tracker point; ~m tolerance
_CENTRE_BAND_M = 5.0  # exclude |y-34|<5: the |68-2y| error vanishes at centre


def _y_identity_residuals(actions: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Per-action |ball_y - action_start_y| in the action-LTR frame, off-centre only.

    Uses the BALL position (identity-free) at the linked frame as the y-identity probe:
    for an on-ball action the ball is at the action start coord, and the ball needs no
    player-id bridge between the actions table and the builder's frames. The ball is
    reprojected into the acting team's LTR frame (ADR-028) before comparison.
    """
    pointers, _ = link_actions_to_frames(actions, frames, tolerance_seconds=0.2)
    linked = actions.merge(pointers[["action_id", "frame_id"]], on="action_id").dropna(subset=["frame_id"])
    linked["frame_id"] = linked["frame_id"].astype(int)  # pointers frame_id is float (NaN-able)
    ball = frames[frames["is_ball"].astype(bool)]
    merged = linked.merge(
        ball[["period_id", "frame_id", "x", "y"]],
        on=["period_id", "frame_id"],
        how="inner",
    ).reset_index(drop=True)
    # IMPORTANT: compute the flip mask on `merged` (post-merge index), NOT on `linked` ---
    # the merge resets the index, so a flip aligned to `linked` would misalign.
    flip = acting_team_attacks_rtl(merged, frames)
    merged = reproject_to_action_ltr(merged, flip, x_cols=["x"], y_cols=["y"])
    merged = merged[(merged["start_y"] - 34.0).abs() > _CENTRE_BAND_M]  # off-centre only
    merged = merged.dropna(subset=["x", "y"])  # ball may be untracked in some frames
    merged["dy"] = (merged["y"] - merged["start_y"]).abs()
    merged["dx"] = (merged["x"] - merged["start_x"]).abs()
    return merged


def test_skillcorner_event_anchored_y_identity_both_teams():
    metadata = json.loads(FILES["skillcorner"]["metadata"].read_text(encoding="utf-8"))
    actions, _ = skillcorner.convert_to_actions(
        pd.read_csv(FILES["skillcorner"]["events"]), metadata, goalkeeper_ids=skillcorner_keepers(metadata)
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="link_actions_to_frames")  # the tracking is a part of the match
        res = _y_identity_residuals(actions, frames("skillcorner"))
    # PER-(team, period) medians --- NOT a global median: a single mis-oriented period
    # would slip under a global median, the exact subtle bug.
    grp = res.groupby(["team_id", "period_id"])[["dy", "dx"]].agg(["median", "size"])
    assert len(grp) == 4 and (grp["dy", "size"] >= 30).all(), "each team needs actions in each period"
    assert (grp["dy", "median"] < _TOL_M).all(), f"skillcorner per-(team,period) y disagreement:\n{grp}"
    assert (grp["dx", "median"] < _TOL_M).all(), f"skillcorner per-(team,period) x disagreement:\n{grp}"
