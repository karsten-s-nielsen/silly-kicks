"""TF-60 Task 11b: @e2e method gate for the Layer-3 arms (spec section 10).

Owner/fixture-gated: does NOT run in the normal ``-m "not e2e"`` suite. Asserts the METHOD (both arms
non-empty, RestDefenseGhostReport conservation reconciles, the merged table carries both arm columns,
and -- on SB360 -- a FOV companion drops below 1.0 on a cropped advanced-ball frame), NEVER metric
VALUES, so it stays compatible with the reported-not-gated convention.

The real matches come through the data-test source seam (`tests/_staged_source.py`; refit 4.144.0, owner ruling 91):
``real_linked_tracking_match`` is a full-coverage tracking match with native keepers (Gradient Sports), from the
staged tracking corpus in the data-test job, else from pining; ``real_sb360_match`` is a StatsBomb-360 match with its
lineup roster, from pining only, because the staged SB360 corpus holds no roster (in the data-test job it skips, and
the DGX round of the release checks runs it with the pining token). Each fixture skips with its reason when no real
data is reachable (a silent skip hides breakage).
"""

from __future__ import annotations

import pytest

#: The Gradient Sports match of the tracking test (in the staged tracking corpus; the packing e2e reads it too).
_GS_MATCH = "10503"


@pytest.fixture
def fitted_corpus_xt():
    """A fitted ExpectedThreat for the e2e run. Owner may replace with a corpus-fit surface; the shared
    ramp xt is enough to exercise the arm METHOD (the e2e asserts method, not values)."""
    import numpy as np

    from silly_kicks.xthreat import ExpectedThreat

    xt = ExpectedThreat(l=16, w=12)
    xt.xT = np.tile(np.linspace(0.0, 1.0, 16), (12, 1))
    return xt


@pytest.fixture
def real_linked_tracking_match():
    """``(actions, frames, home_team_id)`` for a real full-coverage tracking match with native keepers: Gradient
    Sports match ``_GS_MATCH`` through the seam (the staged tracking corpus in the data-test job, else pining); an
    absent match raises the seam's LookupError, which names it."""
    from tests import _staged_source as seam

    reason = seam.unavailable()
    if reason:
        pytest.skip(reason)
    m = seam.load_match("gradientsports", _GS_MATCH)
    return m.actions, m.frames, m.home_team_id


@pytest.fixture
def real_sb360_match():
    """``(actions, frames, visible_area, roster, home_team_id)`` for a real StatsBomb-360 match, with the
    ``{team_id: gk_id}`` roster of its lineup, from pining through the seam. The staged SB360 corpus holds no roster,
    so in the data-test job this test skips; the DGX round of the release checks runs it with the pining token."""
    from tests import _staged_source as seam

    if seam.staged_root():
        pytest.skip("the staged SB360 corpus holds no roster: the DGX round runs this test with the pining token")
    reason = seam.unavailable()
    if reason:
        pytest.skip(reason)
    from scripts._sb_raw import parse_roster
    from scripts._sb_roster import build_gk_roster_map

    first = next(iter(seam.load_statsbomb_matches(max_matches=1)), None)
    if first is None:
        raise LookupError("pining lists no StatsBomb-360 match")
    _provider, match_id, actions, frames, home, visible_area = first
    roster = build_gk_roster_map(parse_roster(seam.raw_json("statsbomb", match_id, "roster")))
    return actions, frames, visible_area, roster, home


def _conserves(report) -> bool:
    return report.n_frames_scored + sum(report.drop_reasons.values()) == report.n_frames_in


@pytest.mark.e2e
def test_layer3_arms_on_real_linked_tracking(real_linked_tracking_match, fitted_corpus_xt):
    from silly_kicks.restdefense import compute_rest_defense
    from silly_kicks.restdefense._arms import (
        merge_rest_defense,
        rest_defense_gk_deterrent,
        rest_defense_outfield_deterrent,
    )
    from silly_kicks.restdefense._columns import RD_GK_DETER_THREAT, RD_OUTFIELD_DETER_THREAT
    from silly_kicks.tracking import GhostGkModel, GhostOutfieldModel

    actions, frames, home = real_linked_tracking_match
    gk_arm, gk_rep = rest_defense_gk_deterrent(
        actions, frames, xt=fitted_corpus_xt, ghost_gk_model=GhostGkModel.from_variant("sweeper"), home_team_id=home
    )
    of_arm, of_rep = rest_defense_outfield_deterrent(
        actions,
        frames,
        xt=fitted_corpus_xt,
        ghost_outfield_model=GhostOutfieldModel.from_variant("default"),
        home_team_id=home,
    )
    assert len(gk_arm) > 0 and len(of_arm) > 0
    assert _conserves(gk_rep) and _conserves(of_rep)
    samples, _ = compute_rest_defense(actions, frames, xt=fitted_corpus_xt)
    merged = merge_rest_defense(samples, gk_arm, of_arm)
    assert {RD_GK_DETER_THREAT, RD_OUTFIELD_DETER_THREAT} <= set(merged.columns)


@pytest.mark.e2e
def test_layer3_arms_on_real_sb360(real_sb360_match, fitted_corpus_xt):
    from silly_kicks.keeper_identity import apply_keeper_identities_to_frames, resolve_keeper_identities
    from silly_kicks.restdefense import compute_rest_defense
    from silly_kicks.restdefense._arms import rest_defense_outfield_deterrent
    from silly_kicks.tracking import GhostOutfieldModel

    actions, frames, visible_area, roster, home = real_sb360_match
    keeper_map, _ = resolve_keeper_identities(actions, frames, identity="roster", roster=roster)
    frames = apply_keeper_identities_to_frames(frames, keeper_map)
    _of_arm, of_rep = rest_defense_outfield_deterrent(
        actions,
        frames,
        xt=fitted_corpus_xt,
        ghost_outfield_model=GhostOutfieldModel.from_variant("position_only"),
        home_team_id=home,
        visible_area=visible_area,
    )
    assert _conserves(of_rep)
    samples, _ = compute_rest_defense(actions, frames, xt=fitted_corpus_xt, visible_area=visible_area)
    # A genuinely cropped advanced-ball frame yields an observed fraction < 1.0 on a region companion.
    frac_cols = [c for c in samples.columns if c.endswith("_observed_fraction")]
    assert frac_cols, "no FOV observed-fraction companions -- visible_area was not threaded"
    assert any((samples[c] < 1.0).any() for c in frac_cols)
