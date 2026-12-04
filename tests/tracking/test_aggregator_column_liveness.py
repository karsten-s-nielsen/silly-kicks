"""Repo-wide aggregator column-LIVENESS gate (lakehouse mandate, 4.23.0).

Every tracking enrichment in the public ``add_*`` surface must produce LIVE
values: every column an aggregator ADDS to its input must be non-null for at
least one row on a fixture that genuinely exercises that family's domain
(shots for the pre-shot-GK family, a GK goalkick for the xT-GK/completion
family, attacking-third ball for xS, wide-area ball for xCross, ...).

A documented column that is 100%-null on the fixture FAILS CI. This is the
structural guarantee that a hard-coded-NaN contract column — the TF-41
``*_opponent`` defect that shipped 3.21.0-4.22.1 — can never ship again, for
ANY aggregator. There is deliberately NO exception set: a conditional column
gets a fixture that exercises its condition, never an exclusion.

Meta-assertion: the wired surface == the registered ``tracking.__all__`` and ``xg.__all__``
``add_*`` exports (mirrors the ADR-019 dtype gate's B3 pattern), so a new
aggregator cannot land without a liveness entry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import silly_kicks.tracking as tracking
from tests.tracking._add_star_catalogue import (
    _actions,
    _ball_contact_scene,
    _frames,
    _masked_scene_frames,
    _xg_scene_inputs,
    liveness_entries,
)

# ADR-041 opt-out: auto-enumerating gate: sweeps EVERY registered aggregator on defaults, so the OBSO family's
# synthetic-EPV notice is expected and irrelevant here.
pytestmark = pytest.mark.filterwarnings("ignore::silly_kicks.tracking.SyntheticEPVWarning")

# The wired surface, computed from the catalogue (tests/tracking/_add_star_catalogue.py): name -> runner()
# that returns (reference input, output); liveness = every column ADDED by the aggregator is non-null somewhere.
ENTRIES = liveness_entries()
# NOTE: ``add_defending_gk_player_id`` was wired here until the keeper-identity resolver was promoted
# to the public ``silly_kicks.keeper_identity`` module (breaking move, no shim). It left
# ``tracking.__all__``, so it is no longer part of this gate's surface (``test_meta_surface_complete``
# pins ``ENTRIES`` to ``add_* in tracking.__all__``). It is a frame-blind id stamp; its non-null-column
# liveness is preserved by ``tests/tracking/test_keeper_placement_helpers.py``.

# Documented STRUCTURAL CONSTANTS (lakehouse round-2 amendment: non-NaN alone is not
# enough — `space_destroyed_m2` was 0-everywhere since TF-41). These are columns that
# are constant BY DESIGN, each backed by a dedicated invariant test proving the
# constant and a docstring/CHANGELOG entry. They are NOT exclusions: the liveness
# (non-NaN) check still applies; only the non-constant check defers to the invariant
# test named in the justification.
STRUCTURAL_CONSTANTS: dict[str, dict[str, str]] = {
    # add_space_creation declares none: its structurally-zero columns were RETIRED
    # from the contract entirely (4.24.0 lean contract; resurrection is blocked by
    # test_space_creation.py::TestComputeSpaceCreated::test_retired_columns_never_emitted).
    #
    # add_pitch_control declared none as of ADR-032 (4.31.0): the dead near-ball
    # `pitch_control_at_ball__spearman` (~0.5 everywhere) was RETIRED and replaced by the LIVE
    # `pitch_control_at_target__spearman` (sampled at the action destination, ball-travel-time
    # positive), which passes the standard non-constant liveness check. The off-ball-destination
    # precondition the gate's teeth rest on is asserted by
    # test_pitch_control_at_target_fixture_has_offball_destinations below.
}


def test_pitch_control_at_target_fixture_has_offball_destinations():
    """Hard precondition for the add_pitch_control liveness teeth (ADR-032): the fixture MUST have
    >=2 actions whose destination is off-ball (>R from the frame ball), else at_target is ~0.5
    everywhere and the non-constant check would pass weakly. Fail loudly on a fixture refactor that
    accidentally makes every action in-place, rather than silently neutering the gate."""

    actions, frames = _actions(), _frames()
    offball = 0
    for _, a in actions.iterrows():
        # actions link to frames by time within a period; use the period's ball as the off-ball reference.
        ball = frames[(frames["period_id"] == a["period_id"]) & frames["is_ball"]]
        if ball.empty or np.isnan(a["end_x"]):
            continue
        bx, by = float(ball["x"].iloc[0]), float(ball["y"].iloc[0])
        if np.hypot(a["end_x"] - bx, a["end_y"] - by) > 10.0:
            offball += 1
    assert offball >= 2, f"liveness fixture has only {offball} off-ball-destination actions; gate would lose teeth"


def test_ball_contact_fixture_has_resolvable_contacts():
    """ADR-056 precondition for the add_ball_contacts liveness teeth: the scene must resolve >=2
    contacts to >=2 distinct players, else first_contact_* is all-NA or single-valued and the
    non-constant check passes vacuously. Fails loud on a scene refactor that de-domains it."""
    from silly_kicks.tracking._ball_contact import detect_ball_contacts

    _actions_bc, frames = _ball_contact_scene()
    contacts = detect_ball_contacts(frames)
    resolved = contacts[contacts["contact_source"].astype(object) != "unresolved"]
    assert resolved["player_id"].nunique() >= 2, (
        f"ball-contact liveness scene resolves {resolved['player_id'].nunique()} player(s); need >=2"
    )
    # ADR-125 teeth guard: first_contact_is_aerial is only live when the scene declares measured z AND
    # a resolved contact carries a non-null is_aerial; without this a scene refactor that drops the
    # measured-z lift makes is_aerial all-<NA> and the liveness `dead` check passes vacuously. Pin the
    # both-sided design (one aerial turn, one ground dead-stop) the fixture is built to exercise.
    assert (frames["z_source"] == "measured").any(), "scene must declare measured z (else is_aerial is <NA>)"
    aerials = resolved["is_aerial"].dropna()
    assert not aerials.empty, "no resolved contact carries a non-null is_aerial -- the measured-z teeth are vacuous"
    assert {bool(v) for v in aerials.unique()} == {True, False}, (
        "is_aerial must be exercised both-sided (one aerial contact, one ground)"
    )


def test_masked_scene_precondition():
    """The scene's own precondition (ADR-056): a detection-aware provider, detected AND undetected players, and an
    undetected count that varies across frames."""
    from silly_kicks.tracking._provider_visibility import _DETECTION_AWARE_PROVIDERS

    frames = _masked_scene_frames()
    assert set(frames["source_provider"].dropna()) <= _DETECTION_AWARE_PROVIDERS
    hidden = ~frames["visibility"].astype(bool)
    assert hidden.any() and (~hidden).any()
    per_frame = frames[hidden].groupby("frame_id").size().reindex(frames["frame_id"].unique(), fill_value=0)
    assert per_frame.nunique() > 1


def test_xg_fixture_precondition():
    """The xG fixture's own precondition (ADR-056): a shot with a usable scene, a masked position in it, and a
    penalty -- so no added column is constant or empty by construction of the fixture."""
    import silly_kicks.spadl.config as spadlconfig
    from silly_kicks.xg import shot_scenes_from_frames

    actions, frames, _model = _xg_scene_inputs()
    scenes = shot_scenes_from_frames(actions, frames)
    assert scenes["action_id"].nunique() >= 1
    assert (scenes["n_masked_positions"].dropna() > 0).any()
    assert (actions["type_id"] == spadlconfig.actiontype_id["shot_penalty"]).any()


def test_meta_surface_complete():
    """Every registered add_* export is wired into the liveness gate (B3 pattern)."""
    import silly_kicks.xg as xg

    registered = {n for pkg in (tracking, xg) for n in pkg.__all__ if n.startswith("add_")}
    assert "add_xg" in registered  # non-vacuity: the population spans both packages
    assert set(ENTRIES) == registered, (
        f"liveness gate surface drift: missing={registered - set(ENTRIES)}, stale={set(ENTRIES) - registered}"
    )


def test_meta_structural_constants_are_wired():
    """Every declared structural constant belongs to a wired aggregator."""
    assert set(STRUCTURAL_CONSTANTS) <= set(ENTRIES)


@pytest.mark.parametrize("name", sorted(ENTRIES))
def test_aggregator_columns_live(name):
    runner = ENTRIES[name]
    input_df, out = runner()  # type: ignore[operator]
    added = [c for c in out.columns if c not in set(input_df.columns)]
    assert added, f"{name} added no columns on the liveness fixture"
    dead = [c for c in added if not out[c].notna().any()]
    assert not dead, (
        f"{name}: dead contract column(s) {dead} — 100%-null on a fixture that "
        f"exercises the family's domain (added columns: {added})"
    )
    # Non-constant (lakehouse round-2): a float METRIC column with >= 2 observed
    # values carrying a single distinct value is informationally dead even when
    # non-NaN (the `space_destroyed_m2 ≡ 0` failure mode). Categorical/provenance
    # columns are exempt: object/bool/int by dtype, plus the four documented
    # linkage-provenance floats (legitimately constant when every action links at
    # offset 0 / quality 1; their merge semantics are gated by the provenance-skip
    # guard, not here). The non-null check above still applies. The check targets metrics.
    provenance = {
        "frame_id",
        "time_offset_seconds",
        "link_quality_score",
        "n_candidate_frames",
    }
    declared = STRUCTURAL_CONSTANTS.get(name, {})
    flat = [
        c
        for c in added
        if c not in declared
        and c not in provenance
        and pd.api.types.is_float_dtype(out[c])
        and out[c].notna().sum() >= 2
        and out[c].dropna().nunique() == 1
    ]
    assert not flat, (
        f"{name}: constant metric column(s) {flat} — single distinct value across the "
        f"fixture; either the fixture does not exercise the metric or the column is "
        f"structurally dead (declare + invariant-test it in STRUCTURAL_CONSTANTS if BY DESIGN)"
    )
