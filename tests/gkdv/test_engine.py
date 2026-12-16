"""build_ghost_frames: domain, drop accounting, write-back, purity (spec §4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.gkdv import GkdvParams, build_ghost_frames
from silly_kicks.id_compat import canonical_id
from silly_kicks.tracking import infer_ball_carrier
from tests.gkdv._fixtures import in_domain_frames, multi_frame_in_domain
from tests.tracking import _add_star_catalogue as cat
from tests.tracking.test_ghost_gk import _fitted_model


def _build(frames, **kwargs):
    return build_ghost_frames(frames, model=_fitted_model()[0], home_team_id=1, **kwargs)


def _scored(prov: pd.DataFrame) -> pd.DataFrame:
    return prov[prov["drop_reason"].isna()]


# ---------------------------------------------------------------------------
# Non-vacuity anchor
# ---------------------------------------------------------------------------


def test_the_fixture_actually_reaches_the_domain():
    """META: every assertion below is over the SCORED rows, and an empty scored set makes
    them all pass vacuously. The anchor fixture parks the ball 50 m from the attacked goal
    (outside the 35 m domain), which is exactly how that vacuity arises -- so pin it here."""
    _cf, prov, report = _build(in_domain_frames())
    assert report.n_frames_scored == 1, report.drop_reasons
    assert len(_scored(prov)) == 2, "both teams' keepers are expected on a scored frame"


# ---------------------------------------------------------------------------
# Return contract
# ---------------------------------------------------------------------------


def test_returns_counterfactual_provenance_and_report():
    cf, prov, report = _build(in_domain_frames())
    assert isinstance(cf, pd.DataFrame) and isinstance(prov, pd.DataFrame)
    assert report.n_frames_in >= report.n_frames_scored
    assert set(prov.columns) >= {
        "game_id",
        "period_id",
        "frame_id",
        "gk_team_id",
        "player_id",
        "ghost_x",
        "ghost_y",
        "displacement_m",
        "ghost_clamped",
        "ghost_out_of_box",
        "drop_reason",
    }


def test_report_echoes_the_params_actually_used():
    """Registration without traceability is not registration."""
    params = GkdvParams(possession_stride=1, domain_ball_to_goal_m=40.0)
    _cf, _prov, report = _build(in_domain_frames(), params=params)
    assert report.params is params


# ---------------------------------------------------------------------------
# Purity (constraint: never mutate the caller's frames)
# ---------------------------------------------------------------------------


def test_input_frames_are_never_mutated():
    frames = in_domain_frames()
    before = frames.copy(deep=True)
    _build(frames)
    pd.testing.assert_frame_equal(frames, before)


def test_counterfactual_is_a_new_object():
    frames = in_domain_frames()
    cf, _prov, _r = _build(frames)
    assert cf is not frames


# ---------------------------------------------------------------------------
# Drop accounting: dropped-and-COUNTED, never scored as Delta = 0
# ---------------------------------------------------------------------------


def test_drop_reasons_conserve():
    _cf, prov, report = _build(multi_frame_in_domain(6))
    dropped = int(prov["drop_reason"].notna().sum())
    assert dropped > 0, "non-vacuity: the stride must actually drop frames here"
    assert report.n_frames_scored + dropped == report.n_frames_in
    assert sum(report.drop_reasons.values()) == dropped


def test_stride_skips_are_a_COUNTED_drop_reason_not_a_silent_discard():
    """A silently discarded frame is neither scored nor dropped -- the report would not
    conserve and the shortfall would be invisible."""
    _cf, _prov, report = _build(multi_frame_in_domain(6), params=GkdvParams(possession_stride=5))
    assert report.drop_reasons.get("stride_skipped") == 4
    assert report.n_frames_scored == 2


def test_out_of_domain_frame_is_dropped_and_left_UNTOUCHED_in_the_counterfactual():
    """The bias this domain exists to prevent: a frame we cannot score must not surface as
    a legitimate Delta = 0 (which reads as 'this keeper deterred nothing')."""
    frames = in_domain_frames()
    # Move the ball AND its carrier together, so possession still resolves and the ONLY
    # thing that changes is the distance to the attacked goal (x=0).
    frames.loc[frames["is_ball"].astype(bool), "x"] = 60.0
    frames.loc[frames["player_id"] == "a13", "x"] = 60.2
    cf, prov, report = _build(frames)
    assert report.n_frames_scored == 0
    assert report.drop_reasons == {"ball_far_from_attacked_goal": 1}
    assert len(_scored(prov)) == 0
    pd.testing.assert_frame_equal(cf, frames)


def test_missing_defending_gk_is_dropped_not_scored():
    frames = in_domain_frames()
    frames = frames[frames["player_id"] != "p1"].reset_index(drop=True)  # home (defending) GK
    _cf, prov, report = _build(frames)
    assert report.n_frames_scored == 0
    assert set(report.drop_reasons) == {"no_defending_gk"}
    assert len(_scored(prov)) == 0


def test_both_keepers_mapped_to_the_same_end_is_dropped_as_degenerate():
    """A realistic upstream `is_goalkeeper` mis-flag puts both teams' GK-mean-x at one end.
    Scoring such a frame would place the attacked goal behind the attackers."""
    frames = in_domain_frames()
    frames.loc[frames["player_id"] == "a1", "x"] = 10.0  # away "keeper" now at the home end
    _cf, _prov, report = _build(frames)
    assert report.n_frames_scored == 0
    assert report.drop_reasons == {"goal_map_degenerate": 1}


def test_dead_ball_is_dropped():
    frames = in_domain_frames()
    frames["ball_state"] = "dead"
    _cf, _prov, report = _build(frames)
    assert report.drop_reasons == {"ball_not_alive": 1}


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_a_frame_whose_ball_state_is_not_known_stays_and_is_counted(missing):
    """The source gives no state: the frame is scored as the same frame with a live ball."""
    alive, _, counted = _build(in_domain_frames())
    assert counted.n_ball_state_unknown == 0 and counted.n_frames_scored == 1
    frames = in_domain_frames().assign(ball_state=pd.Series([missing] * len(in_domain_frames()), dtype=object))
    cf, _prov, report = _build(frames)
    assert (report.n_frames_scored, report.drop_reasons, report.n_ball_state_unknown) == (1, {}, 1)
    pd.testing.assert_frame_equal(cf.drop(columns="ball_state"), alive.drop(columns="ball_state"))


def test_a_frame_with_no_ball_row_is_dropped_and_has_no_unknown_state():
    frames = in_domain_frames()
    ball = frames["is_ball"].astype(bool)
    _cf, _prov, report = _build(frames[~ball].reset_index(drop=True), carrier=infer_ball_carrier(frames))
    assert (report.drop_reasons, report.n_ball_state_unknown) == ({"ball_row_missing": 1}, 0)


@pytest.mark.parametrize("first", [1, 2])
@pytest.mark.parametrize(("team", "why"), [(None, "no_possession"), (99, "no_defending_team")])
def test_a_frame_with_no_known_defending_team_names_none(first, team, why):
    """Nobody is in possession, or a team that is not on the pitch. The name was the first team in the order of the
    rows (ADR-145)."""
    frames = in_domain_frames()
    frames = pd.concat([frames[frames["team_id"] == first], frames[frames["team_id"] != first]], ignore_index=True)
    carrier = infer_ball_carrier(frames).assign(ball_carrier_team_id=team)
    _cf, prov, report = _build(frames, carrier=carrier)
    assert report.drop_reasons == {why: 1}
    assert prov["defending_team_id"].isna().all()


@pytest.mark.parametrize("only", [1, 2])
def test_with_nobody_in_possession_the_one_team_on_the_pitch_is_not_named(only):
    frames = in_domain_frames()
    frames = frames[frames["is_ball"].astype(bool) | (frames["team_id"] == only)].reset_index(drop=True)
    carrier = infer_ball_carrier(frames).assign(ball_carrier_team_id=None)
    _cf, prov, report = _build(frames, carrier=carrier)
    assert report.drop_reasons == {"no_possession": 1}
    assert prov["defending_team_id"].isna().all()


# ---------------------------------------------------------------------------
# Finite-coordinate guard (pitch control SILENTLY DROPS NaN rows)
# ---------------------------------------------------------------------------


def test_scored_ghost_coordinates_are_finite():
    """A NaN ghost is SILENTLY DROPPED by pitch control -- never emit one."""
    _cf, prov, _r = _build(in_domain_frames())
    scored = _scored(prov)
    assert len(scored) > 0
    assert np.isfinite(scored["ghost_x"]).all()
    assert np.isfinite(scored["ghost_y"]).all()


def test_a_non_finite_ghost_is_a_counted_drop_never_a_made_delta(monkeypatch):
    """ADR-143 point 5: a served ghost with no position is no ghost. The frame is dropped with
    ``no_ghost_served`` and counted; it is never scored with the actual keeper left in the ghost's place
    (a made Delta of 0), never a keeper that vanishes (`_spearman.py` drops NaN rows), and never a raise.
    No real input gave a NaN ghost before the ghost GK read missing as missing, so the ghost is planted."""
    frames = in_domain_frames()
    _cf0, prov0, r0 = _build(frames)
    assert r0.n_frames_scored > 0 and len(_scored(prov0)) > 0  # non-vacuity: scored with a finite ghost
    model = _fitted_model()[0]
    monkeypatch.setattr(
        type(model),
        "predict_mean",
        lambda self, feats: np.column_stack([np.full(len(feats), np.nan), np.full(len(feats), 34.0)]),
    )
    cf, prov, report = build_ghost_frames(frames, model=model, home_team_id=1)
    assert len(_scored(prov)) == 0
    assert report.n_frames_scored == 0
    assert report.drop_reasons.get("no_ghost_served", 0) == r0.n_frames_scored  # one drop per frame
    assert report.n_frames_scored + sum(report.drop_reasons.values()) == report.n_frames_in
    pd.testing.assert_frame_equal(cf, frames)  # no keeper moved, none blanked


def test_a_non_finite_ATTACKING_keeper_ghost_is_not_read_and_does_not_drop_or_raise(monkeypatch):
    """B G-1 (ADR-143): only the DEFENDING keeper's ghost is written back. A served attacking-keeper ghost with no
    position is carried in the provenance as served (NaN), the frame stays scored with the defending ghost, the
    attacking keeper keeps its actual position, and the call does not raise."""
    import silly_kicks.tracking as tracking

    frames = in_domain_frames()
    cf0, prov0, r0 = _build(frames)
    scored0 = _scored(prov0)
    defending_team = scored0["defending_team_id"].iloc[0]
    assert (scored0["gk_team_id"] != defending_team).any()  # non-vacuity: an attacking keeper row is served
    real = tracking.serve_ghost_gk_positions

    def _attacking_nan(*args, **kwargs):
        served = real(*args, **kwargs).copy()
        attacking = (served["gk_team_id"] != defending_team).to_numpy()
        served.loc[attacking, ["ghost_x", "ghost_y"]] = np.nan
        return served

    monkeypatch.setattr(tracking, "serve_ghost_gk_positions", _attacking_nan)
    cf, prov, report = build_ghost_frames(frames, model=_fitted_model()[0], home_team_id=1)
    assert report.n_frames_scored == r0.n_frames_scored
    assert report.drop_reasons == r0.drop_reasons
    scored = _scored(prov)
    att = scored[scored["gk_team_id"] != defending_team]
    assert len(att) and att[["ghost_x", "ghost_y"]].isna().all().all()  # carried as served: no ghost
    pd.testing.assert_frame_equal(cf, cf0)  # same counterfactual: the attacking ghost is not read


# ---------------------------------------------------------------------------
# Write-back
# ---------------------------------------------------------------------------


def test_writeback_moves_the_DEFENDING_keeper_and_ONLY_that_keeper():
    """The plan's in-range assertion passes on UNMODIFIED frames; this asserts the actual
    substitution and its team selection."""
    frames = in_domain_frames()
    cf, prov, _r = _build(frames)
    scored = _scored(prov)
    defending = scored[scored["gk_team_id"] == scored["defending_team_id"]]
    assert len(defending) == 1

    gk = cf["is_goalkeeper"].astype(bool) & ~cf["is_ball"].astype(bool)
    moved = cf.loc[gk & (cf["player_id"] == "p1")]
    kept = cf.loc[gk & (cf["player_id"] == "a1")]
    assert float(moved["x"].iloc[0]) == pytest.approx(float(defending["ghost_x"].iloc[0]))
    assert float(moved["y"].iloc[0]) == pytest.approx(float(defending["ghost_y"].iloc[0]))
    assert float(moved["x"].iloc[0]) != pytest.approx(5.0), "the defending keeper did not move"
    # The attacking team's keeper is served (both appear in provenance) but must NOT be
    # substituted: doing so would contaminate the counterfactual with a second intervention.
    assert float(kept["x"].iloc[0]) == pytest.approx(100.0)
    assert float(kept["y"].iloc[0]) == pytest.approx(34.0)


def test_writeback_keeps_all_positions_on_the_pitch():
    cf, _prov, _r = _build(in_domain_frames())
    gk_rows = cf[cf["is_goalkeeper"].astype(bool) & ~cf["is_ball"].astype(bool)]
    assert len(gk_rows) == 2
    assert gk_rows["x"].between(0.0, 105.0).all()
    assert gk_rows["y"].between(0.0, 68.0).all()


def test_velocity_policy_zeroes_the_ghost_when_disabled():
    """The registered sensitivity variant (spec §4.5) must actually change something."""
    frames = in_domain_frames()
    frames.loc[frames["player_id"] == "p1", ["vx", "vy", "speed"]] = [3.0, 1.0, 3.2]
    keep, _p, _r = _build(frames, params=GkdvParams())
    zeroed, _p2, _r2 = _build(frames, params=GkdvParams(ghost_keeps_actual_velocity=False))
    gk = lambda d: d.loc[d["player_id"] == "p1"].iloc[0]  # noqa: E731
    assert float(gk(keep)["vx"]) == pytest.approx(3.0)
    assert float(gk(zeroed)["vx"]) == 0.0
    assert float(gk(zeroed)["speed"]) == 0.0


def test_out_of_box_flag_keys_on_GOAL_RELATIVE_x_and_survives_writeback(monkeypatch):
    """Plant a ghost 90 m goal-relative -- far outside the 30 m trained label hull.

    The AWAY keeper defends x=105, so write-back puts it at a frame x of 105-90 = 15, which
    is INSIDE 30. That asymmetry is the whole point: a flag recomputed on the post-flip
    frame coordinate would report False for that row, so the surviving True proves the flag
    keys on the goal-relative value. (The plan planted 45 m, whose flip lands at 60 -- still
    >30, so a post-flip recompute produced the same answer and the test could not fail.)
    """
    model = _fitted_model()[0]
    monkeypatch.setattr(
        type(model),
        "predict_mean",
        lambda self, feats: np.column_stack([np.full(len(feats), 90.0), np.full(len(feats), 34.0)]),
    )
    _cf, prov, _r = build_ghost_frames(in_domain_frames(), model=model, home_team_id=1)
    scored = _scored(prov)
    assert len(scored) == 2, "both keepers must be present or the flip leg is untested"
    assert set(np.round(scored["ghost_x"].to_numpy(), 3)) == {90.0, 15.0}
    flipped = scored[scored["ghost_x"] < 30.0]
    assert len(flipped) == 1, "non-vacuity: the discriminating row must exist"
    assert bool(flipped["ghost_out_of_box"].iloc[0]), "flag recomputed post-flip, not preserved"
    assert scored["ghost_out_of_box"].all(), "flag lost across write-back"
    assert (scored["ghost_x"] < 105.0).all() and (scored["ghost_x"] > 0.0).all()


# ---------------------------------------------------------------------------
# ADR-019 id safety
# ---------------------------------------------------------------------------


def test_dtype_mismatched_home_team_id_gives_IDENTICAL_output():
    """`home_team_id` is a caller-supplied scalar of uncontrolled dtype. A raw ==/!= against
    an id column is the most damaging bug shape in this codebase. The repo-wide guard is the
    enumerated registry (tests/invariants/test_public_id_scalar_registry.py), which reaches
    only PUBLIC entry points; `build_ghost_frames` is covered here, at the behavioural level,
    on the engine's own fixture."""
    frames = in_domain_frames()
    cf_int, prov_int, rep_int = build_ghost_frames(frames, model=_fitted_model()[0], home_team_id=1)
    cf_str, prov_str, rep_str = build_ghost_frames(frames, model=_fitted_model()[0], home_team_id="1")
    pd.testing.assert_frame_equal(cf_int, cf_str)
    pd.testing.assert_frame_equal(prov_int, prov_str)
    assert rep_int.n_frames_scored == rep_str.n_frames_scored


def test_object_boxed_carrier_team_id_still_resolves_the_defending_keeper():
    """A carrier frame carrying `ball_carrier_team_id` as an OBJECT column of floats must
    still resolve the defending keeper.

    HISTORY -- this guard's premise deliberately moved. `infer_ball_carrier` USED to emit
    exactly this shape, and `canonical_id_series` USED to render it "2.0" against the frames'
    "2", so `ids_equal` was False for EVERY row: both teams looked like defending candidates
    and the domain emptied. Both root causes are now fixed (the emitter restores its source
    dtype; the canonicalizer probes object CONTENT instead of trusting dtype).

    So this is now a DEFENSIVE guard, not a description of the emitter. `build_ghost_frames`
    accepts a CALLER-SUPPLIED `carrier=`, and nothing stops an external caller handing us a
    boxed-object column, so the tolerance must not regress. The emitter's own dtype contract
    is pinned separately in `tests/test_id_compat.py`.
    """
    frames = in_domain_frames()
    carrier = infer_ball_carrier(frames)

    # Rebuild the legacy boxed-object shape EXPLICITLY, so this tests tolerance of the input
    # rather than the emitter's (now-fixed) output dtype.
    boxed = carrier.copy()
    boxed["ball_carrier_team_id"] = boxed["ball_carrier_team_id"].astype(object)
    assert boxed["ball_carrier_team_id"].dtype == object
    assert isinstance(boxed["ball_carrier_team_id"].iloc[0], float), "fixture must hold boxed FLOATS"

    _cf, prov, report = build_ghost_frames(frames, model=_fitted_model()[0], home_team_id=1, carrier=boxed)
    assert report.n_frames_scored == 1, report.drop_reasons
    assert float(_scored(prov)["defending_team_id"].iloc[0]) == 1.0


@pytest.mark.parametrize("key", ["game_id", "period_id", "frame_id"])
def test_a_carrier_key_spelled_as_text_names_the_same_frame(key):
    """A caller's carrier that spells a frame key as text, while the frames spell it as a number, gives the same
    ghost frames (ADR-019).

    The serve path keyed its carrier map on the raw keys. A text key missed, and the frame got no carrier, with no
    warning: one of the 26 provenance rows of this fixture got another ghost position. On 4.154.0 the game key
    raised earlier, in the domain join; the repair of that join in this release made the miss silent.
    """
    frames = cat.make_frames()
    carrier = infer_ball_carrier(frames)
    assert carrier["ball_carrier_team_id"].notna().any(), "the map must hold teams to find"
    as_text = carrier.assign(**{key: [str(canonical_id(v)) for v in carrier[key]]})
    _cf, expected, _report = build_ghost_frames(frames, home_team_id=cat._HOME, carrier=carrier)
    _cf, got, _report = build_ghost_frames(frames, home_team_id=cat._HOME, carrier=as_text)
    pd.testing.assert_frame_equal(got, expected)


def test_a_complete_object_period_scores_the_frames_of_the_int_period():
    """A complete ``period_id`` column in ``object`` dtype gives, frame by frame, the provenance of an ``int64``
    column: the reader reads it as its numbers (ADR-141). On 4.154.0 no frame found its goal-map entry, so every
    provenance row had the reason ``no_goal_map_entry`` and both arms came back empty, with no warning."""
    frames = cat.make_frames()
    as_object = frames.assign(period_id=frames["period_id"].astype(object))
    keys = ["game_id", "period_id", "frame_id"]

    def reasons(prov: pd.DataFrame) -> pd.DataFrame:  # one row per frame key, in the key's order
        out = prov.assign(
            period_id=prov["period_id"].astype("float64"), drop_reason=prov["drop_reason"].fillna("scored")
        )
        return out[[*keys, "drop_reason"]].sort_values(keys).reset_index(drop=True)

    _cf, want, _report = build_ghost_frames(frames, home_team_id=cat._HOME)
    _cf, got, _report = build_ghost_frames(as_object, home_team_id=cat._HOME)
    assert want["drop_reason"].isna().any()  # non-vacuous: the int64 period scores frames
    pd.testing.assert_frame_equal(reasons(got), reasons(want))
