"""SB360 verdicts -- frame-consuming entry points OUTSIDE ``tracking.__all__``.

Observations are TRANSCRIBED FROM EXECUTION; only a human writes an adjudication or rationale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import silly_kicks.spadl as spadl
from silly_kicks.corners._columns import CORNER_GK_COLUMNS, CORNER_IDENTIFY_COLUMNS
from silly_kicks.gkdv import GkdvParams, build_ghost_frames
from silly_kicks.id_compat import canonical_id, ids_equal, same_id
from silly_kicks.restdefense import RD_LAYER1_COLUMNS, RD_LAYER2_COLUMNS
from silly_kicks.typed_ids import to_typed_ids
from silly_kicks.xg import XG_COLUMNS
from silly_kicks.xtgk import DeltaV, PressureLevels, State, compute_xt_gk_v2
from tests.sb360._registry import AxisVerdict, _entry

# TF-54b territorial_defense.compute_territorial_defense was registered here as a boundary entry but
# was DEMOTED to experimental (ADR-090 construct-validity: the removal arm is instrument_void), so it
# is no longer a PUBLIC frame-consuming entry point and carries no SB360 boundary verdict -- mirrors
# the TF-60 Layer-3 arms. The code is retained privately for the redesign.


def _call_restart_coordinates(actions, frames, links, home_team_id):
    """``add_restart_coordinates(actions, *, frames, links)`` -- no ``home_team_id``."""
    return spadl.add_restart_coordinates(actions, frames=frames, links=links)


_WORKS = "works"
_ALL = (
    "enriched_start_x",
    "enriched_start_y",
    "start_coord_source",
    "start_coord_confidence",
    "enriched_end_x",
    "enriched_end_y",
    "end_coord_source",
    "end_coord_confidence",
)

_entry(
    "spadl.add_restart_coordinates",
    _call_restart_coordinates,
    columns=_ALL,
    velocity={c: AxisVerdict("identical", _WORKS) for c in _ALL},
    visibility={
        "gk_absent": {c: AxisVerdict("identical", _WORKS) for c in _ALL},
        "defender_absent": {c: AxisVerdict("identical", _WORKS) for c in _ALL},
        # MEASURED, not assumed by symmetry: all 8 columns observed `identical` on gk_one_end,
        # same as the other two rosters. This entry is hand-maintained -- `_regenerate.py` loops
        # `tracking.__all__` and this is a BOUNDARY_ENTRY_POINT outside it -- so a new roster does
        # NOT reach it automatically, and `test_every_visibility_roster_has_its_own_slot` is what
        # says so (it failed with a KeyError until this block existed).
        "gk_one_end": {c: AxisVerdict("identical", _WORKS) for c in _ALL},
    },
    # ADR-025 imputes restart coordinates from Law-fixed spots and the action's own geometry;
    # nothing here reads another player's position, so both probes correctly move nothing.
    applicability={c: "no_support" for c in _ALL},
    applicability_deltas={c: {"extreme": 0.0, "near": 0.0} for c in _ALL},
    verdict_provenance="structural",
    provenance_rationale=(
        "Reads no velocity-sensitive input -- ADR-025 imputes restart coordinates from the "
        "action's own geometry -- so both legs observe `identical`. A frame-coupling regression "
        "tripwire, not degradation coverage."
    ),
)


def _xt_gk_pressure_levels() -> PressureLevels:
    # Cutpoints (1.0, 2.0) split the synthetic pressure {0.5, 1.5, 2.5} into levels {1, 2, 3}.
    return PressureLevels.from_cutpoints((1.0, 2.0))


class _XtGkPossessionValueDouble:
    """Deterministic, velocity-blind PossessionValue double. Monotone in zone so position/dzv are
    LIVE; reads only (zone, pressure), never a frame, so it cannot mask a velocity dependence."""

    def __init__(self, pressure_levels: PressureLevels) -> None:
        self.pressure_levels = pressure_levels

    def value(self, zone: int, p: int) -> float:
        return 0.001 * (int(zone) + 1) * (1.0 + 0.1 * int(p))

    def surface(self, p: int):  # part of the Protocol; unused by the per-action loop
        return np.zeros((1, 1), dtype=float)

    def delta_v(self, s: State, s_next: State) -> DeltaV:
        pos = self.value(s_next.zone, s.pressure_level) - self.value(s.zone, s.pressure_level)
        return DeltaV(delta=pos, pressure_component=0.0, position_component=pos)  # p'=p -> pev 0


class _XtGkRetentionDouble:
    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        f = features["feat"].to_numpy(dtype=float)
        return 0.35 + 0.30 * (np.sin(f) * 0.5 + 0.5)  # deterministic, in (0.35, 0.65), non-constant


class _XtGkTurnoverDouble:
    def value(self, zone: int, p: int) -> float:
        return 0.0005 * (int(zone) + 1) * (1.0 + 0.05 * int(p))


def _call_xt_gk_v2(actions, frames, links, home_team_id):
    """Frame-blind: `frames`/`links`/`home_team_id` are ignored (compute_xt_gk_v2 reads only
    `actions` + injected ports). Both legs share identical `actions`, so the output is identical
    by construction -- a frame-coupling tripwire (spec Part 1)."""
    a = actions.copy()
    # Positional index, NOT action_id-cast: dtype-agnostic (ADR-019 consistency with the gkdv
    # sibling; immune if the harness ever grows an id_dtype axis).
    idx = np.arange(len(a), dtype=float)
    a["pressure"] = 0.5 + (idx % 3)  # 0.5/1.5/2.5 -> levels 1/2/3
    pl = _xt_gk_pressure_levels()
    rf = pd.DataFrame({"feat": idx}, index=a.index)
    return compute_xt_gk_v2(
        a,
        possession_value=_XtGkPossessionValueDouble(pl),
        retention=_XtGkRetentionDouble(),
        turnover_cost=_XtGkTurnoverDouble(),
        pressure_levels=pl,
        retention_features=rf,
    )


_XTGK_V2_COLS = (
    "xt_gk_v2_position",
    "xt_gk_v2_pev",
    "xt_gk_v2_retention_loss",
    "xt_gk_v2_dzv",
    "xt_gk_v2",
)

_entry(
    "xtgk.compute_xt_gk_v2",
    _call_xt_gk_v2,
    columns=_XTGK_V2_COLS,
    velocity={c: AxisVerdict("identical", "works") for c in _XTGK_V2_COLS},
    visibility={
        r: {c: AxisVerdict("identical", "works") for c in _XTGK_V2_COLS}
        for r in ("gk_absent", "defender_absent", "gk_one_end")
    },
    applicability={c: "no_support" for c in _XTGK_V2_COLS},
    applicability_deltas={c: {"extreme": 0.0, "near": 0.0} for c in _XTGK_V2_COLS},
    verdict_provenance="structural",
    provenance_rationale=(
        "Frame-blind: compute_xt_gk_v2 reads `actions` + injected ports, never a frame, so both "
        "legs observe `identical`. `works` means it fabricates nothing through a frame it never "
        "reads -- NOT that xt_gk_v2 is velocity-robust or SB360-computable (its velocity-dependence "
        "lives in its inputs: pressure/is_gk_distribution/retention_features, computed upstream from "
        "tracking, unavailable on real SB360). A frame-coupling regression tripwire. ADR-053 Part 4."
    ),
)


_GK_FK = ["game_id", "period_id", "frame_id"]


def _gkdv_scored(frames, home_team_id):
    """Run build_ghost_frames with the fixture's OWN possession (no shared-position change) and
    possession_stride=1 (score every eligible frame so anchor frames are never stride-dropped)."""
    players = frames[~frames["is_ball"].astype(bool)]
    carrier = (
        players[[*_GK_FK, "team_in_possession"]]
        .drop_duplicates(subset=_GK_FK)
        .rename(columns={"team_in_possession": "ball_carrier_team_id"})
        .reset_index(drop=True)
    )
    cf, prov, _ = build_ghost_frames(
        frames, home_team_id=home_team_id, carrier=to_typed_ids(carrier), params=GkdvParams(possession_stride=1)
    )
    return cf, prov


def _gkdv_per_action(frames, cf, prov, links, actions, arm_fn):
    """Project a per-frame arm to per-action: the arm value at the action's ANCHOR frame if that
    frame was scored, else NaN. Frame ids matched canonically (ADR-019)."""
    scored = prov[prov["drop_reason"].isna()]
    scored_ids = {canonical_id(f) for f in scored["frame_id"]}
    anchor = {canonical_id(aid): fid for aid, fid in zip(links["action_id"], links["frame_id"], strict=True)}
    team = {canonical_id(aid): tid for aid, tid in zip(actions["action_id"], actions["team_id"], strict=True)}
    vals = []
    for aid in actions["action_id"]:
        key = canonical_id(aid)
        fid = anchor.get(key)
        if fid is None or pd.isna(fid) or canonical_id(fid) not in scored_ids:
            vals.append(np.nan)
            continue
        actual = frames[ids_equal(frames["frame_id"], pd.Series(fid, index=frames.index))]
        ghost = cf[ids_equal(cf["frame_id"], pd.Series(fid, index=cf.index))]
        vals.append(float(arm_fn(actual, ghost, team[key])))
    return pd.Series(vals, index=actions.index)


# The ghost POSITION now serves on the velocity-less freeze-frame leg via the position_only variant
# (ADR-067), so gkdv's arms ARE reached on Leg A -- each with its own honest behaviour below, no
# longer a single inherited refusal.
_GKDV_GK_ABSENT_RATIONALE = (
    "By construction: the gk_absent roster removes both keepers, so a GK-counterfactual arm has no "
    "keeper to substitute in EITHER leg -- no_signal, unexercisable. [measured cause=n/a]"
)
_GKDV_GHOST_UNLOCK_RATIONALE = (
    "SB360 unlock (ADR-067): the freeze-frame leg auto-selects the position_only ghost variant "
    "(velocity-less) and the tracking leg the velocity default, so build_ghost_frames legitimately "
    "returns different ghost positions across legs -- a SUBSTANTIVE counterfactual, not a fabrication "
    "(applicability region_support). [measured cause=velocity]"
)
_GKDV_DELTA_DAS_RATIONALE = (
    "delta_das (accessible space) STRUCTURALLY requires velocity, so on the velocity-less freeze-frame "
    "leg it degrades to honest-NaN -- the ADR-043 consumer-degrade `add_das` uses via das_source "
    "(DasUnscoreableError caught in delta_das) -- while the tracking leg scores. An honest all-NaN, "
    "not a fabricated value. [measured cause=velocity]"
)
_GKDV_DELTA_THREAT_RATIONALE = (
    "delta_threat_suppression computes via pitch control, which has a valid zero-velocity positional "
    "model (ADR-063), so it scores on BOTH legs -- positional-only on the freeze-frame leg, "
    "velocity-informed on the tracking leg -- and they legitimately differ where there is threat to "
    "suppress. A SUBSTANTIVE counterfactual, not a fabrication. [measured cause=velocity]"
)


def _call_gkdv_build_ghost_frames(actions, frames, links, home_team_id):
    actions, frames = to_typed_ids(actions), to_typed_ids(frames)
    cf, prov = _gkdv_scored(frames, str(home_team_id))
    scored = prov[prov["drop_reason"].isna()]
    # `ids_equal` is POSITIONAL (fresh RangeIndex); `scored` carries a non-contiguous index
    # (prov is sorted+concat), so mask via `.to_numpy()` to avoid pandas label alignment --
    # the same idiom the engine's own `_write_back`/`_same_team` uses for this exact filter.
    defending = scored[ids_equal(scored["gk_team_id"], scored["defending_team_id"]).to_numpy()]

    def _arm(actual, ghost, _team):  # arm_fn shape; reads the defending keeper's provenance row
        target = actual["frame_id"].iloc[0]
        row = defending[[bool(same_id(f, target)) for f in defending["frame_id"]]]
        if not len(row):
            return np.nan
        return float(row["displacement_m"].iloc[0])

    disp = _gkdv_per_action(frames, cf, prov, links, actions, _arm)

    # ghost_x/ghost_y follow the same projection.
    def _xy(colname):
        def arm(actual, ghost, _team):
            target = actual["frame_id"].iloc[0]
            row = defending[[bool(same_id(f, target)) for f in defending["frame_id"]]]
            return float(row[colname].iloc[0]) if len(row) else np.nan

        return _gkdv_per_action(frames, cf, prov, links, actions, arm)

    return actions.assign(
        ghost_x=_xy("ghost_x").to_numpy(),
        ghost_y=_xy("ghost_y").to_numpy(),
        displacement_m=disp.to_numpy(),
    )


_GKDV_BGF_COLS = ("ghost_x", "ghost_y", "displacement_m")
_entry(
    "gkdv.build_ghost_frames",
    _call_gkdv_build_ghost_frames,
    columns=_GKDV_BGF_COLS,
    velocity={
        c: AxisVerdict("differs", "differs_by_design", rationale=_GKDV_GHOST_UNLOCK_RATIONALE) for c in _GKDV_BGF_COLS
    },
    visibility={
        "gk_absent": {
            c: AxisVerdict("no_signal", "not_exercised", rationale=_GKDV_GK_ABSENT_RATIONALE) for c in _GKDV_BGF_COLS
        },
        "defender_absent": {
            c: AxisVerdict("differs", "differs_by_design", rationale=_GKDV_GHOST_UNLOCK_RATIONALE)
            for c in _GKDV_BGF_COLS
        },
        "gk_one_end": {
            c: AxisVerdict("differs", "differs_by_design", rationale=_GKDV_GHOST_UNLOCK_RATIONALE)
            for c in _GKDV_BGF_COLS
        },
    },
    applicability={c: "region_support" for c in _GKDV_BGF_COLS},
    applicability_deltas={
        "ghost_x": {"extreme": 0.0, "near": 5.945952494478718},
        "ghost_y": {"extreme": 0.0, "near": 0.8630997327604462},
        "displacement_m": {"extreme": 0.0, "near": 107.98991562762673},
    },
    verdict_provenance="substantive",
    provenance_rationale=_GKDV_GHOST_UNLOCK_RATIONALE,
)


def _call_gkdv_delta_das(actions, frames, links, home_team_id):
    from silly_kicks.gkdv import delta_das

    actions, frames = to_typed_ids(actions), to_typed_ids(frames)
    cf, prov = _gkdv_scored(frames, str(home_team_id))
    vals = _gkdv_per_action(
        frames,
        cf,
        prov,
        links,
        actions,
        lambda actual, ghost, tid: delta_das(actual, ghost, attacking_team_id=tid),
    )
    return actions.assign(delta_das=vals.to_numpy())


def _call_gkdv_delta_threat(actions, frames, links, home_team_id):
    from scripts._sb_battery import audit_xt
    from silly_kicks.gkdv import delta_threat_suppression
    from silly_kicks.tracking import resolve_defended_goals

    actions, frames = to_typed_ids(actions), to_typed_ids(frames)
    cf, prov = _gkdv_scored(frames, str(home_team_id))
    goal_map = resolve_defended_goals(frames)  # byte-identical to the engine's _pin_defended_goal
    xt = audit_xt()
    vals = _gkdv_per_action(
        frames,
        cf,
        prov,
        links,
        actions,
        lambda actual, ghost, tid: delta_threat_suppression(
            actual, ghost, attacking_team_id=tid, xt=xt, goal_map=goal_map
        ),
    )
    return actions.assign(delta_threat_suppression=vals.to_numpy())


# delta_das degrades to honest-NaN on the velocity-less freeze-frame leg (DAS structurally needs
# velocity, ADR-043), so it never MOVES across legs -- structural, all_nan/honest_nan.
_entry(
    "gkdv.delta_das",
    _call_gkdv_delta_das,
    columns=("delta_das",),
    velocity={"delta_das": AxisVerdict("all_nan", "honest_nan")},
    visibility={
        "gk_absent": {"delta_das": AxisVerdict("no_signal", "not_exercised", rationale=_GKDV_GK_ABSENT_RATIONALE)},
        "defender_absent": {"delta_das": AxisVerdict("all_nan", "honest_nan")},
        "gk_one_end": {"delta_das": AxisVerdict("all_nan", "honest_nan")},
    },
    applicability={"delta_das": "no_support"},
    applicability_deltas={"delta_das": {"extreme": 0.0, "near": 0.0}},
    verdict_provenance="structural",
    provenance_rationale=_GKDV_DELTA_DAS_RATIONALE,
)

# delta_threat computes on BOTH legs (pitch control has a valid zero-velocity positional model,
# ADR-063), so the freeze-frame (positional) and tracking (velocity-informed) legs legitimately
# DIFFER where there is threat to suppress -- SUBSTANTIVE. On gk_one_end only the goalkick action
# is scored (a no-threat restart, 0.0 on both legs), a coincidental `identical`/`works` within a
# substantive arm; on gk_absent there is no keeper (no_signal).
_entry(
    "gkdv.delta_threat_suppression",
    _call_gkdv_delta_threat,
    columns=("delta_threat_suppression",),
    velocity={
        "delta_threat_suppression": AxisVerdict("differs", "differs_by_design", rationale=_GKDV_DELTA_THREAT_RATIONALE)
    },
    visibility={
        "gk_absent": {
            "delta_threat_suppression": AxisVerdict("no_signal", "not_exercised", rationale=_GKDV_GK_ABSENT_RATIONALE)
        },
        "defender_absent": {
            "delta_threat_suppression": AxisVerdict(
                "differs", "differs_by_design", rationale=_GKDV_DELTA_THREAT_RATIONALE
            )
        },
        "gk_one_end": {"delta_threat_suppression": AxisVerdict("identical", "works")},
    },
    applicability={"delta_threat_suppression": "no_support"},
    applicability_deltas={"delta_threat_suppression": {"extreme": 0.0, "near": 0.0}},
    verdict_provenance="substantive",
    provenance_rationale=_GKDV_DELTA_THREAT_RATIONALE,
)


# --- TF-60 restdefense (ADR-080): the Layer-1 rest-defense structure sampler ------------------
def _call_rest_defense(actions, frames, links, home_team_id):
    """``compute_rest_defense`` projected to per-ACTION (its samples table is per-scored-sample).

    Left-joins ALL metric columns (Layer 1 + the PR2 Layer 2) back onto ``actions`` so both legs
    align row-for-row; an unscored action lands NaN. A fitted ``xt`` (the shared ``audit_xt``) is
    passed so the Layer-2 danger/threat columns are actually exercised (without one they are all-NaN,
    P2-02). ``home_team_id`` is unused -- restdefense takes direction from the ``GoalMap`` (ADR-055),
    never team identity."""
    from scripts._sb_battery import audit_xt
    from silly_kicks.restdefense import RD_METRIC_COLUMNS, compute_rest_defense

    samples, _ = compute_rest_defense(to_typed_ids(actions), to_typed_ids(frames), links=links, xt=audit_xt())
    cols = ["action_id", *RD_METRIC_COLUMNS, "rd_geometry_source"]
    metrics = samples[cols].drop_duplicates(subset=["action_id"])
    return actions[["action_id"]].merge(metrics, on="action_id", how="left")


# Layer 1 is POSITIONAL (counts, line/GK heights, rearguard shape) -- reads no velocity -> both legs
# `identical` -> `works`. Layer 2 (PR2) READS velocity via the Spearman pitch-control surface, so the
# four pitch-control metrics DIFFER by design across the velocity legs (Leg A the zero-velocity model,
# Leg B velocity-bearing -- ADR-063 Tier-1 lift, a valid positional model, NOT a fabrication) and the
# reachable-area metric is Tier-2 honest-NaN on the velocity-less leg. Those differs_by_design cells
# make the entry verdict_provenance=`substantive` (measured -- see the boundary probe).
_RD_L1 = tuple(RD_LAYER1_COLUMNS)
_RD_L2 = tuple(RD_LAYER2_COLUMNS)
_RD_ALL = (*_RD_L1, *_RD_L2)
_RD_GK_COLS = ("rd_gk_line_height", "rd_gk_to_line_distance")
_RD_L2_PITCH = (
    "rd_attacker_space_control",
    "rd_danger_behind_line",
    "rd_danger_behind_line_gk",
    "rd_gk_coverage_behind_line",
)
_RD_REACHABLE = "rd_gk_reachable_coverage_m2"
_RD_GK_ABSENT_RATIONALE = (
    "The gk_absent roster removes BOTH keepers, so the GK-position metrics have no keeper to read in "
    "EITHER leg -> both all-NaN -> no_signal, unexercisable. The count/line/shape columns still "
    "observe `identical`. [measured cause=n/a]"
)
_RD_L2_DIFFERS_RATIONALE = (
    "Layer-2 pitch-control metric: Leg A uses the zero-velocity positional model (SB360 declared "
    "velocity-less), Leg B the velocity-bearing model at identical positions, so the value DIFFERS "
    "BY DESIGN -- the ADR-063 Tier-1 lift, a valid model, not a fabrication. [measured cause=velocity]"
)
_RD_L2_GK_ABSENT_RATIONALE = (
    "The gk_absent roster removes BOTH keepers: the danger integrals lose GoalMap orientation "
    "(compute_threat_pc's attacked-goal is unresolvable) and the keeper-share/reachable metrics have "
    "no keeper, so BOTH legs are NaN -> no_signal, unexercisable on this roster."
)
_RD_GK_COUNT_ABSENT_RATIONALE = (
    "TF-64 (ADR-109): the keeper-inclusive headcounts (rd_num_superiority_gk via count_goalside "
    "include_gk; rd_zone_occupancy) honest-NaN when A's keeper has no row -- gk_absent "
    "resolves no keeper -> the _gk variant is unavailable -> NaN both legs -> no_signal. The "
    "keeper-free rd_num_superiority is unaffected (still observes `identical`)."
)
_RD_PROVENANCE_RATIONALE = (
    "SUBSTANTIVE: the Layer-2 pitch-control metrics DIFFER by design across the velocity legs (Leg A "
    "zero-velocity, Leg B velocity-bearing -- ADR-063 Tier-1 lift), so the entry substantively handles "
    "the frame kinematics. Layer-1 `works` cells are the velocity-invariant positional metrics; the "
    "reachable-area honest-NaN is the Tier-2 suppression. Keeper identity is resolved+bridged upstream "
    "(ADR-078); `works`/`differs_by_design` are frame-coupling verdicts, not an end-to-end SB360 claim."
)


def _rd_l2_velocity() -> dict:
    """Layer-2 velocity/defender_absent/gk_one_end verdicts: 4 pitch metrics differ-by-design, the
    reachable m^2 is Tier-2 honest-NaN. (Measured identical across those three axes.)"""
    out = {c: AxisVerdict("differs", "differs_by_design", rationale=_RD_L2_DIFFERS_RATIONALE) for c in _RD_L2_PITCH}
    out[_RD_REACHABLE] = AxisVerdict("all_nan", "honest_nan")
    return out


_entry(
    "restdefense.compute_rest_defense",
    _call_rest_defense,
    columns=_RD_ALL,
    velocity={**{c: AxisVerdict("identical", _WORKS) for c in _RD_L1}, **_rd_l2_velocity()},
    visibility={
        "gk_absent": {
            **{
                c: (
                    AxisVerdict("no_signal", "not_exercised", rationale=_RD_GK_ABSENT_RATIONALE)
                    if c in _RD_GK_COLS
                    else AxisVerdict("identical", _WORKS)
                )
                for c in _RD_L1
            },
            # TF-64: the two keeper-inclusive Layer-1 counts honest-NaN on gk_absent (no keeper to
            # include); rd_num_superiority (keeper-free) stays `identical` via the comprehension above.
            "rd_num_superiority_gk": AxisVerdict("no_signal", "not_exercised", rationale=_RD_GK_COUNT_ABSENT_RATIONALE),
            "rd_zone_occupancy": AxisVerdict("no_signal", "not_exercised", rationale=_RD_GK_COUNT_ABSENT_RATIONALE),
            # space control reads each player of the frame, so it has a value with no keeper too
            # (differs by design); the danger
            # integrals + keeper metrics have no orientation/keeper on the gk_absent roster.
            "rd_attacker_space_control": AxisVerdict(
                "differs", "differs_by_design", rationale=_RD_L2_DIFFERS_RATIONALE
            ),
            "rd_danger_behind_line": AxisVerdict("no_signal", "not_exercised", rationale=_RD_L2_GK_ABSENT_RATIONALE),
            "rd_danger_behind_line_gk": AxisVerdict("no_signal", "not_exercised", rationale=_RD_L2_GK_ABSENT_RATIONALE),
            "rd_gk_coverage_behind_line": AxisVerdict(
                "no_signal", "not_exercised", rationale=_RD_L2_GK_ABSENT_RATIONALE
            ),
            _RD_REACHABLE: AxisVerdict("no_signal", "not_exercised", rationale=_RD_L2_GK_ABSENT_RATIONALE),
        },
        "defender_absent": {**{c: AxisVerdict("identical", _WORKS) for c in _RD_L1}, **_rd_l2_velocity()},
        "gk_one_end": {**{c: AxisVerdict("identical", _WORKS) for c in _RD_L1}, **_rd_l2_velocity()},
    },
    # Single-player perturbation (measured): the L1 count/line/shape metrics don't move (no_support);
    # the L1 GK-position metrics and the L2 danger/coverage metrics move via the relocated player.
    applicability={
        **{c: ("support_data_defined" if c in _RD_GK_COLS else "no_support") for c in _RD_L1},
        "rd_attacker_space_control": "support_data_defined",
        "rd_danger_behind_line": "region_support",
        # In the scene the id 20 belongs to a home player and to the away keeper, so the keeper metrics
        # are missing in the frames where the probes move a player (no_support).
        "rd_danger_behind_line_gk": "no_support",
        "rd_gk_coverage_behind_line": "no_support",
        _RD_REACHABLE: "no_support",
    },
    applicability_deltas={
        **{c: {"extreme": 0.0, "near": 0.0} for c in _RD_L1 if c not in _RD_GK_COLS},
        "rd_gk_line_height": {"extreme": 4.1871955840515085, "near": 0.0},
        "rd_gk_to_line_distance": {"extreme": 4.187195584051494, "near": 0.0},
        "rd_attacker_space_control": {"extreme": 0.09693340625715541, "near": 0.1514530228682487},
        "rd_danger_behind_line": {"extreme": 0.0, "near": 51.987413737705765},
        "rd_danger_behind_line_gk": {"extreme": 0.0, "near": 0.0},
        "rd_gk_coverage_behind_line": {"extreme": 0.0, "near": 0.0},
        _RD_REACHABLE: {"extreme": 0.0, "near": 0.0},
    },
    verdict_provenance="substantive",
    provenance_rationale=_RD_PROVENANCE_RATIONALE,
)


# --- TF-46 Arm 1 corners (ADR-053 boundary): add_corner_windows ------------------------------
def _action_as_corner(actions, row):
    """A corner table of one row from the action at ``row``: the SB360 fixture carries no corner action."""
    a0 = actions.iloc[row]
    return pd.DataFrame(
        [
            {
                "game_id": a0["game_id"],
                "corner_id": 0,
                "period_id": int(a0["period_id"]),
                "t_kick": float(a0["time_seconds"]),
                "attacking_team_id": a0["team_id"],
                "kicker_player_id": a0["player_id"],
                "corner_side": "left",
                "kick_x": 104.5,
                "kick_y": 1.0,
                "corner_kind": "direct",
                "corner_source": "spadl_corner",
            }
        ],
        columns=list(CORNER_IDENTIFY_COLUMNS),
    ).astype(CORNER_IDENTIFY_COLUMNS)


def _call_corner_windows(actions, frames, links, home_team_id):
    """``add_corner_windows`` on a corner synthesized from the first action (the SB360 fixture carries
    no corner action, so the anchor is synthesized; the audit measures the FRAME-COUPLING of the window
    columns, not identify_corners' event-only path). Returns the corners table + the 8 window columns."""
    from silly_kicks.corners import add_corner_windows as _acw
    from silly_kicks.tracking._ball_contact import detect_ball_contacts

    frames, corners = to_typed_ids(frames), _action_as_corner(to_typed_ids(actions), 1)
    contacts = detect_ball_contacts(frames)
    token = corners[["game_id", "period_id"]].assign(time_seconds=corners["t_kick"])
    return _acw(corners, frames, contacts, gi=token)


# The corner is the fixture's cross, whose ball meets a player in the tracking leg on each roster. A picture has no ball
# track, so the contact, its winner and the mark of the target time are where the legs part.
_CW_LIVE = ("t_init", "t_target", "t_outcome", "first_possession_time")
_CW_CONTACT = ("first_contact_time", "winner_team_id", "winner_player_id")
_CW_ALL = (*_CW_LIVE, *_CW_CONTACT, "target_snapshot_source")
_CW_SOURCE_RATIONALE = (
    "Tracking shows the first contact and the mark names it. A picture shows none, so the mark names the time 2 s "
    "after the kick. Here the target time is the same on both legs, because 2 s after the kick is its limit. "
    "[measured cause=frame_count]"
)
_CW_PROVENANCE = (
    "The window times come from the action's t_kick and the possession token comes from the events, so both work on a "
    "picture. The first contact and its winner need a ball track and are missing there."
)


def _cw_axis() -> dict:
    return (
        dict.fromkeys(_CW_LIVE, AxisVerdict("identical", _WORKS))
        | dict.fromkeys(_CW_CONTACT, AxisVerdict("all_nan", "honest_nan"))
        | {"target_snapshot_source": AxisVerdict("differs", "differs_by_design", rationale=_CW_SOURCE_RATIONALE)}
    )


_entry(
    "corners.add_corner_windows",
    _call_corner_windows,
    columns=_CW_ALL,
    velocity=_cw_axis(),
    visibility={r: _cw_axis() for r in ("gk_absent", "defender_absent", "gk_one_end")},
    applicability={c: "no_support" for c in _CW_ALL},
    applicability_deltas={c: {"extreme": 0.0, "near": 0.0} for c in _CW_ALL},
    verdict_provenance="substantive",
    provenance_rationale=_CW_PROVENANCE,
)


def _with_directions(frames, home_team_id):
    """The frames with the direction of each team, as ``bridge.to_frames`` states it."""
    home = ids_equal(frames["team_id"], pd.Series(home_team_id, index=frames.index)).to_numpy()
    direction = pd.Series(np.where(home, "ltr", "rtl"), index=frames.index).where(frames["team_id"].notna())
    return frames.assign(team_attacking_direction=direction)


# --- TF-46 Arm 2 (ADR-053 boundary): add_corner_gk ---------------------------------------------
def _call_corner_gk(actions, frames, links, home_team_id):
    """``add_corner_gk`` on a corner of the away team, so the keeper that ``gk_one_end`` keeps defends it, with a
    first touch 1 s after it and a claim of the other team. The frames get the direction of each team, as
    ``bridge.to_frames`` states it."""
    from silly_kicks.corners import add_corner_gk
    from silly_kicks.spadl.config import actiontype_id

    actions, frames = to_typed_ids(actions), to_typed_ids(frames)
    corners = _action_as_corner(actions, 5)
    t_kick, team = float(corners["t_kick"].to_numpy()[0]), corners["attacking_team_id"].iat[0]
    corners = corners.assign(
        t_kick_latest=t_kick + 1.0, touch_x=99.0, touch_y=40.0, t_outcome=t_kick + 6.0, source_provider="statsbomb"
    )
    others = [t for t in frames["team_id"].dropna().unique() if not same_id(t, team)]
    claim = actions.head(1).assign(team_id=others[0], type_id=actiontype_id["keeper_claim"], time_seconds=t_kick + 2.0)
    return add_corner_gk(corners, _with_directions(frames, home_team_id), actions=claim)


_CGK_PLACES = ("gk_setup_depth_m", "gk_setup_lateral_m", "gk_setup_nearest_attacker_m", "gk_setup_to_contact_m")
_CGK_SAME = ("gk_setup_n_attackers_within_2m", "gk_setup_reads_estimate")
_CGK_EVENTS = ("gk_intervention", "gk_intervention_type")
_CGK_TOUCH = tuple(
    c
    for c in CORNER_GK_COLUMNS
    if c not in (*_CGK_PLACES, *_CGK_SAME, *_CGK_EVENTS, "gk_setup_source", "gk_touch_source")
)
_CGK_ONE_PICTURE = (
    "Tracking gives the median place of the frames around the kick. An event has one picture, so the reading is that "
    "picture, and a first touch has none. [measured cause=n/a]"
)
_CGK_NO_KEEPER = (
    "The roster holds no row of a keeper, so neither leg has a reading. The collapse is the finding: the "
    "columns need the keeper in the picture. [measured cause=n/a]"
)


def _cgk_axis(*, keeper: bool) -> dict:
    by_design = AxisVerdict("differs", "differs_by_design", rationale=_CGK_ONE_PICTURE)
    out = {c: AxisVerdict("identical", _WORKS) for c in ("gk_setup_source", *_CGK_EVENTS)}
    out["gk_touch_source"] = by_design
    if keeper:
        out |= dict.fromkeys(_CGK_PLACES, by_design) | dict.fromkeys(_CGK_SAME, AxisVerdict("identical", _WORKS))
        out |= dict.fromkeys(_CGK_TOUCH, AxisVerdict("all_nan", "honest_nan"))
    else:
        dark = AxisVerdict("no_signal", "not_exercised", rationale=_CGK_NO_KEEPER)
        out |= dict.fromkeys((*_CGK_PLACES, *_CGK_SAME, *_CGK_TOUCH), dark)
    return out


_entry(
    "corners.add_corner_gk",
    _call_corner_gk,
    columns=tuple(CORNER_GK_COLUMNS),
    velocity=_cgk_axis(keeper=True),
    visibility={
        "gk_absent": _cgk_axis(keeper=False),
        "defender_absent": _cgk_axis(keeper=True),
        "gk_one_end": _cgk_axis(keeper=True),
    },
    applicability={c: "no_support" for c in CORNER_GK_COLUMNS},
    applicability_deltas={c: {"extreme": 0.0, "near": 0.0} for c in CORNER_GK_COLUMNS},
    verdict_provenance="substantive",
    provenance_rationale=(
        "The function reads places and no velocity: the axes reach it through the number of frames alone. The reading "
        "at the kick works on one picture; the readings at the touch are missing there."
    ),
)


# --- the xG of a shot (ADR-053 boundary): add_xg -----------------------------------------------
def _call_xg(actions, frames, links, home_team_id):
    """``add_xg`` with a model of the players, on frames with the direction of each team."""
    from silly_kicks.xg import add_xg
    from tests.xg.test_xg import fitted_model

    frames = to_typed_ids(_with_directions(frames, home_team_id))
    return add_xg(to_typed_ids(actions), frames, model=fitted_model("players"))


def _xg_axis(*, keeper: bool) -> dict:
    seen = AxisVerdict("identical", _WORKS)
    dark = AxisVerdict("no_signal", "not_exercised", rationale=_XG_NO_KEEPER)
    return dict.fromkeys(XG_COLUMNS, seen if keeper else dark)


_XG_NO_KEEPER = (
    "The roster holds no row of the keeper who defends the one shot, so a model of the players gives it no value. "
    "[measured cause=n/a]"
)
_entry(
    "xg.add_xg",
    _call_xg,
    columns=tuple(XG_COLUMNS),
    velocity=_xg_axis(keeper=True),
    visibility={
        "gk_absent": _xg_axis(keeper=False),
        "defender_absent": _xg_axis(keeper=True),
        "gk_one_end": _xg_axis(keeper=False),
    },
    applicability={c: "no_support" for c in XG_COLUMNS},
    applicability_deltas={c: {"extreme": 0.0, "near": 0.0} for c in XG_COLUMNS},
    verdict_provenance="structural",
    provenance_rationale="It reads the places of the players at the shot and no velocity. One picture is enough.",
)
