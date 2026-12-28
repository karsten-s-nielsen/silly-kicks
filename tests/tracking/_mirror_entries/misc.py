"""Misc MirrorEntry registrations (ADR-028 section 6).

Aggregators that share one property: **none of them takes ``home_team_id`` as a frame-
orientation input**, so every entry here declares ``role="unused"`` and Gate B skips. That is a
finding about the group, not an evasion -- ``inspect.signature`` shows most have no such parameter
at all, ``add_gradientsports_player_ids``'s is the OUTPUT TEAM-ID SPACE of a pre-conversion roster
join, and ``add_defending_gk_player_id`` takes no frames at all (its second positional is a
keeper_map).

Two of the entries need a fixture accommodation, both recorded at their call site:

* ``add_defensive_credit`` requires an injected per-shot xG column and a fitted ``ExpectedThreat``
  (silly-kicks ships no fitted xG model), so the callable injects a constant ``xg`` and passes
  ``gate_xt()``.
* ``add_elastic_sync`` needs ``min_confidence=0.0``, because the canonical scene holds ball
  positions CONSTANT across its three frames -- which zeroes ball acceleration, the term carrying
  60% of the ELASTIC score -- so at the 0.1 default every action falls below threshold and all
  three columns come back all-NaN. That is the vacuity the gate's own non-vacuity guard exists to
  reject.
"""

from __future__ import annotations


def register() -> None:
    import numpy as np
    import pandas as pd

    from silly_kicks.tracking import (
        ElasticSyncParams,
        add_defensive_credit,
        add_detection_coverage,
        add_elastic_sync,
        add_gradientsports_player_ids,
        add_sync_score,
        add_visible_area_coverage,
        link_actions_to_frames,
    )
    from tests.tracking._mirror_registry import AWAY, HOME, _entry, gate_xt

    _LINK_PROVENANCE = "linkage provenance, not geometry"

    # ------------------------------------------------------------------
    # add_defensive_credit
    # ------------------------------------------------------------------
    def _call_defensive_credit(actions, frames, _home):
        # xg is an INJECTED per-shot column (ADR-036: silly-kicks ships no fitted xG model). A constant
        # keeps the shot rules' sizing identical on both legs, so any base-vs-mirror difference is
        # geometry, never the injected value.
        acts = actions.copy()
        acts["xg"] = 0.25
        return add_defensive_credit(acts, frames, xg_column="xg", xt=gate_xt())

    _entry(
        "add_defensive_credit",
        _call_defensive_credit,
        {
            "defensive_credit_net": "invariant",
            "defensive_credit_plus": "invariant",
            "defensive_credit_minus": "invariant",
            "n_defensive_credits": "invariant",
            "frame_id": "exempt",
            "time_offset_seconds": "exempt",
            "n_candidate_frames": "exempt",
            "link_quality_score": "exempt",
        },
        tol=1e-9,
        basis=(
            "pure geometry -- proximity-gated defender resolution sized by xG / xT(origin); exact "
            "under a point reflection. Measured 0.0 base-vs-mirror on the canonical scene, and the "
            "gate has TEETH there: an x-ONLY mirror (the ADR-041 incomplete-repair shape) moves "
            "defensive_credit_net/_minus by 0.25 and n_defensive_credits by 1, and shoving the "
            "players +9 m in y drops the credits entirely."
        ),
        role="unused",
        non_vacuity=("defensive_credit_net", "n_defensive_credits"),
        exempt={
            "frame_id": _LINK_PROVENANCE,
            "time_offset_seconds": _LINK_PROVENANCE,
            "n_candidate_frames": _LINK_PROVENANCE,
            "link_quality_score": _LINK_PROVENANCE,
        },
    )

    # ------------------------------------------------------------------
    # add_elastic_sync
    # ------------------------------------------------------------------
    def _call_elastic_sync(actions, frames, _home):
        # min_confidence=0.0 disables ONLY the NW drop threshold; the ELASTIC-NW scoring and frame
        # selection under test are untouched. Kept because the canonical scene is short, so some
        # touches score below the 0.5 default; disabling the threshold keeps the away population
        # (the only rows an ADR-028 defect touches) non-empty.
        return add_elastic_sync(actions, frames, params=ElasticSyncParams(min_confidence=0.0))

    _entry(
        "add_elastic_sync",
        _call_elastic_sync,
        {
            "elastic_frame_id": "invariant",
            "elastic_confidence": "invariant",
            "elastic_error_seconds": "invariant",
            "elastic_receive_frame_id": "invariant",
            "elastic_receive_confidence": "invariant",
            "elastic_receive_error_seconds": "invariant",
        },
        tol=1e-9,
        basis=(
            "the ELASTIC-NW score is built from MAGNITUDES -- ball acceleration and player-ball "
            "distances -- and the alignment is a global order-preserving DP over them; a point "
            "reflection is a rigid isometry, so every distance/acceleration and hence the matched "
            "frames + confidences are preserved exactly (measured 0.0 base-vs-mirror). Discriminating "
            "power is genuine but PARTIAL: an x-ONLY mirror also leaves it at 0.0, because ball and "
            "players reflect TOGETHER and any isometry preserves the distances. This entry proves "
            "the columns (start + reception) are geometry-derived and mirror-stable; it cannot by "
            "itself distinguish a full point reflection from a partial one."
        ),
        role="unused",
        non_vacuity=("elastic_confidence", "elastic_frame_id"),
    )

    # ------------------------------------------------------------------
    # add_sync_score
    # ------------------------------------------------------------------
    def _call_sync_score(actions, frames, _home):
        # Second positional is `links`, NOT frames: build the pointers from whichever frames the
        # gate hands us, so the mirror leg is scored off the mirrored frames' own linkage.
        links = link_actions_to_frames(actions, frames)[0]
        return add_sync_score(actions, links)

    _entry(
        "add_sync_score",
        _call_sync_score,
        {
            "sync_score_min": "invariant",
            "sync_score_mean": "invariant",
            "sync_score_high_quality_frac": "invariant",
        },
        tol=1e-9,
        basis=(
            "exact BY CONSTRUCTION: sync_score consumes only the link pointers' time offsets and "
            "never reads a coordinate, so no spatial transform can move it (verified -- an x-only "
            "mirror AND a +9 m player shove both leave all three columns at delta 0.0). Kept "
            "`invariant` rather than `exempt` deliberately: an exempt column is never compared, so "
            "a future change that made these columns geometry-dependent would pass unnoticed."
        ),
        role="unused",
        non_vacuity=("sync_score_min", "sync_score_mean"),
    )

    # ------------------------------------------------------------------
    # add_gradientsports_player_ids
    # ------------------------------------------------------------------
    # NOT an action-coupled aggregator: it is a roster join over `(jersey_frames, roster)` -- it never sees actions,
    # never sees a coordinate, and returns a `(frames, report)` tuple. Neither gate's premise
    # applies to it, so both are answered honestly rather than simulated:
    #
    #   * Gate A's swap rationale is "after a physical mirror the team attacking +x really is the
    #     other one" -- a statement about ORIENTATION. This function's `home_team_id` is the output
    #     team-id SPACE (which integer to stamp on "home" rows), so swapping it would relabel the
    #     teams for a reason that has nothing to do with mirroring. The callable therefore pins
    #     both team ids as part of the fixture, alongside the roster.
    #   * Gate B's premise is "action-LTR geometry cannot depend on which team is home". This
    #     function emits no geometry, so it has no `invariant` column to hold fixed. Threading the
    #     gate's ids through it changes every emitted column BY DESIGN -- measured on the fixture
    #     below, home rows only, over home_team_id in {HOME, AWAY, 999999}:
    #         team_id        1  -> 2        -> 999999
    #         player_id   1,10  -> 50,<NA>  -> <NA>,<NA>   (re-joins to the other team's shirt,
    #                                                        then misses the roster entirely)
    #         is_goalkeeper True,False -> True,False -> False,False
    #     Every column is therefore `exempt`, which leaves Gate B nothing to compare -- and a Gate B
    #     that compares nothing fails its own vacuity assertion. `role="unused"` records that the
    #     axis is inapplicable, not that the signature lacks the parameter.
    #
    # What is left is a smoke check: the call runs on both legs. That is the honest ceiling here.
    _JERSEY_FRAMES = pd.DataFrame(
        {
            "team_side": ["home", "home", "away", "away", None],
            "jersey_number": ["1", "7", "1", "9", None],
            "is_ball": [False, False, False, False, True],
        }
    )
    _ROSTER = pd.DataFrame(
        {
            "team_id": [HOME, HOME, AWAY, AWAY],
            "shirt_number": ["1", "7", "1", "9"],
            "player_id": [1, 10, 50, 60],
            "position_group_type": ["GK", "MF", "GK", "FW"],
        }
    )

    def _call_gs_player_ids(_actions, _frames, _home):
        frames, _report = add_gradientsports_player_ids(
            _JERSEY_FRAMES.copy(),
            _ROSTER.copy(),
            home_team_id=HOME,
            away_team_id=AWAY,
        )
        return frames

    _ROSTER_JOIN = (
        "pre-conversion roster join output, not geometry: this helper reads only team_side / "
        "jersey_number / is_ball and never a coordinate, so the column is undefined under a frame "
        "mirror rather than invariant under one"
    )
    _entry(
        "add_gradientsports_player_ids",
        _call_gs_player_ids,
        {
            "team_id": "exempt",
            "player_id": "exempt",
            "is_goalkeeper": "exempt",
        },
        tol=1e-9,
        basis=(
            "no tolerance is exercised -- every emitted column is exempt (see the block comment "
            "above). The entry's whole value is the anti-rot registration plus a smoke check that "
            "the call runs on both legs; 1e-9 is recorded only so the field is not a bare number "
            "nobody can revisit."
        ),
        role="unused",
        non_vacuity=(),
        exempt={
            "team_id": _ROSTER_JOIN,
            "player_id": _ROSTER_JOIN,
            "is_goalkeeper": _ROSTER_JOIN,
        },
    )

    # ------------------------------------------------------------------
    # add_detection_coverage: it counts rows and flags, and reads a place only to know that there is one
    # ------------------------------------------------------------------
    def _call_detection_coverage(actions, frames, _home):
        flag = np.arange(len(frames)) % 3 != 0  # the mirror keeps the order of the rows
        return add_detection_coverage(actions, frames.assign(source_provider="skillcorner", visibility=flag))

    _entry(
        "add_detection_coverage",
        _call_detection_coverage,
        {
            "detected_share_own_outfield": "invariant",
            "detected_share_opponent_outfield": "invariant",
            "own_keeper_detected": "invariant",
            "opponent_keeper_detected": "invariant",
            "actor_detected": "invariant",
            "ball_detected": "invariant",
            "detection_coverage_source": "exempt",
        },
        tol=1e-12,
        basis="a count of rows over a count of rows: both legs hold the same rows, so the measured residual is 0.0",
        role="unused",
        non_vacuity=("detected_share_own_outfield", "detected_share_opponent_outfield"),
        exempt={"detection_coverage_source": "a word of a closed list, not geometry"},
    )

    # ------------------------------------------------------------------
    # add_visible_area_coverage (ADR-055)
    # ------------------------------------------------------------------
    # GATE A is STRUCTURAL here, and saying so is the point of this registration. The aggregator
    # takes NO frames at all -- `inspect.signature` is (actions, *, visible_area, links) -- so it
    # cannot mix an action-LTR value with a frame-LTR one, which is the only defect Gate A
    # detects. Gate A passes because the mirrored leg is fed an identical call, not because a
    # reprojection was verified.
    #
    # GATE B skips (`role="unused"`: no `home_team_id`) and GATE C skips (no `call_with_map`: no
    # goal map either). Both skips are RECORDED here rather than left implicit, so this entry is
    # never read as making an assertion it does not make -- the registry's job for this
    # aggregator is anti-rot coverage plus a smoke check that it runs.
    #
    # The polygon is a fixed half-pitch, so `visible_area_fraction` is 0.5 on every action and
    # `non_vacuity` is deliberately empty: a constant column cannot anchor a non-vacuity check,
    # and inventing per-action variation here would test the fixture rather than the aggregator.
    _HALF_PITCH = np.array([[0.0, 0.0], [52.5, 0.0], [52.5, 68.0], [0.0, 68.0]])

    def _call_visible_area(actions, _frames, _home_team_id):
        visible = pd.DataFrame({"action_id": list(actions["action_id"]), "polygon": [_HALF_PITCH] * len(actions)})
        return add_visible_area_coverage(actions, visible_area=visible)

    _entry(
        "add_visible_area_coverage",
        _call_visible_area,
        {
            "visible_area_fraction": "invariant",
            "visible_area_source": "exempt",
        },
        tol=1e-12,
        basis=(
            "no tolerance is exercised in any meaningful sense: the aggregator reads no frame "
            "coordinate, so both legs compute the identical polygon-vs-pitch ratio and the "
            "measured Gate A residual is EXACTLY 0.0 on visible_area_fraction. 1e-12 is recorded "
            "so the field is not a bare number, and is far below the 0.5 the column carries."
        ),
        role="unused",
        non_vacuity=(),
        exempt={
            "visible_area_source": (
                "a closed-vocabulary provenance STRING, not geometry -- undefined under a mirror "
                "rather than invariant under one, and pinned by its own vocabulary post-condition "
                "in _visibility.py plus tests/tracking/test_visibility.py"
            ),
        },
    )

    # NOTE: ``add_defending_gk_player_id`` was registered here until the keeper-identity resolver was
    # promoted to the public ``silly_kicks.keeper_identity`` module (breaking move, no shim). It left
    # ``tracking.__all__``, so it is no longer part of the ADR-051 mirror-registry surface (which is
    # pinned to ``tracking.__all__`` in both directions) and its entry was removed with it. It was a
    # frame-blind id stamp -- its mirror verdict was structural (anti-rot + smoke check), not
    # geometry -- and its purity / id-dtype / NaN-safety coverage is preserved by discovering it at its
    # new home ``silly_kicks.keeper_identity`` (the ``_discover(keeper_identity_pkg)`` /
    # keeper_identity-prefix leg of those gates) and ``tests/tracking/test_keeper_placement_helpers.py``.
