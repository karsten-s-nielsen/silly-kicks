"""ADR-135: the producer's blank step (action-time repair spec r15 section 5.3).

``run_tracking_features`` takes no frame for a ``"placeholder"`` or ``"order_only"`` row (the dropped pointer) and
blanks every column a family added on such a row: its time is not the action's moment. The keeper identity, stamped
before the families, keeps its value. A direct ``add_*`` call is not covered.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks import tracking
from silly_kicks.tracking import run_tracking_features
from tests.coordination._fixtures import make_coordination_actions, make_coordination_match

_FAMILIES = ["add_action_context", "add_actor_pre_window", "add_off_ball_runs", "add_team_shape"]
_LINK = ["frame_id", "time_offset_seconds", "link_quality_score", "n_candidate_frames"]
#: Stamped by the producer's keeper resolver before the families run: no family column, kept on every row.
_KEEPER = ["defending_gk_player_id", "defending_gk_team_id"]
_MARKED = {2: "placeholder", 3: "order_only"}


def _inputs(marked: bool):
    frames = make_coordination_match(seconds=60.0, hz=5.0, provider="sportec")
    actions = make_coordination_actions(frames, possession_every_s=4.0).assign(time_source="event")
    if marked:
        for pos, source in _MARKED.items():
            actions.loc[pos, "time_source"] = source
    return actions, frames


def _run(marked: bool) -> pd.DataFrame:
    actions, frames = _inputs(marked)
    out, report = run_tracking_features(actions, frames, families=_FAMILIES)
    assert any(s == "ran" for s in report.family_status.values()), report.family_status
    return out


def _family_columns(out: pd.DataFrame) -> list[str]:
    actions, _ = _inputs(False)
    return [c for c in out.columns if c not in actions.columns and c not in _LINK and c not in _KEEPER]


def test_every_family_column_is_blank_on_an_unmeasured_row():
    base, marked = _run(False), _run(True)
    cols = _family_columns(marked)
    rows = list(_MARKED)
    assert base.loc[rows, cols].notna().any(axis=None), "non-vacuity: the families give values on these rows"
    assert marked.loc[rows, cols].isna().all(axis=None)


def test_the_keeper_identity_keeps_its_value_on_an_unmeasured_row():
    base, marked = _run(False), _run(True)
    keeper = [c for c in _KEEPER if c in marked.columns]
    assert keeper, "the producer stamps the keeper identity"
    rows = list(_MARKED)
    pd.testing.assert_frame_equal(base.loc[rows, keeper], marked.loc[rows, keeper])


def test_the_other_rows_are_unchanged():
    base, marked = _run(False), _run(True)
    cols = _family_columns(marked)
    keep = [i for i in base.index if i not in _MARKED]
    pd.testing.assert_frame_equal(base.loc[keep, cols], marked.loc[keep, cols])


def test_the_dropped_pointer_gives_the_link_columns_of_a_row_with_no_frame():
    marked = _run(True)
    rows = list(_MARKED)
    present = [c for c in _LINK if c in marked.columns]
    assert present, "the families merge the link provenance"
    if "frame_id" in present:
        assert marked.loc[rows, "frame_id"].isna().all()
    for c in ("time_offset_seconds", "link_quality_score"):
        if c in present:
            assert marked.loc[rows, c].isna().all()
    if "n_candidate_frames" in present:
        assert (marked.loc[rows, "n_candidate_frames"] == 0).all()
        assert marked["n_candidate_frames"].dtype == np.int64


def test_a_family_column_with_no_missing_value_refuses(monkeypatch):
    def add_fake_int(actions, frames):
        return actions.assign(fake_count=np.zeros(len(actions), dtype=np.int64))

    monkeypatch.setattr(tracking, "add_fake_int", add_fake_int, raising=False)
    actions, frames = _inputs(True)
    with pytest.raises(TypeError, match="fake_count"):
        run_tracking_features(actions, frames, families=["add_fake_int"])


def test_a_table_with_no_unmeasured_row_has_no_refusal(monkeypatch):
    def add_fake_int(actions, frames):
        return actions.assign(fake_count=np.zeros(len(actions), dtype=np.int64))

    monkeypatch.setattr(tracking, "add_fake_int", add_fake_int, raising=False)
    actions, frames = _inputs(False)
    out, _ = run_tracking_features(actions, frames, families=["add_fake_int"])
    assert (out["fake_count"] == 0).all()


# --- every default family, on the SB360 leg-A fixture (the blank step is the producer's, for any family) -------------

_LEG_A_ROWS = {1: "placeholder", 4: "order_only"}  # a cross and a dribble of the fixture, as restart-like rows


def _leg_a_run(mark: bool):
    import warnings

    from silly_kicks.xthreat import ExpectedThreat
    from tests.sb360._fixture import HOME_TEAM_ID, build_leg_a

    actions, frames, links = build_leg_a()
    actions = actions.assign(xg=np.where(actions["type_name"] == "shot", 0.2, np.nan))
    if mark:
        ts = actions["time_source"].to_numpy(dtype=object).copy()
        for pos, src in _LEG_A_ROWS.items():
            ts[pos] = src
        actions = actions.assign(time_source=ts)
    xt = ExpectedThreat()
    xt.xT = np.full((xt.w, xt.l), 0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out, report = run_tracking_features(
            actions, frames, links=links, xt=xt, xg_column="xg", home_team_id=HOME_TEAM_ID
        )
    added = [c for c in out.columns if c not in actions.columns and c not in _LINK and c not in _KEEPER]
    return out, report, added


@pytest.fixture(scope="module")
def leg_a_runs():
    return _leg_a_run(mark=False), _leg_a_run(mark=True)


def test_the_default_families_run_and_give_values_on_the_marked_rows(leg_a_runs):
    (plain, report, added), _ = leg_a_runs
    assert sum(v == "ran" for v in report.family_status.values()) >= 30  # non-vacuity: the default families ran
    assert plain.iloc[list(_LEG_A_ROWS)][added].notna().any(axis=None)


def test_every_default_family_column_is_missing_on_the_marked_rows(leg_a_runs):
    (plain, _r, added), (out, _s, _a) = leg_a_runs
    rows = list(_LEG_A_ROWS)
    still = {c: out[c].iloc[rows].tolist() for c in added if out[c].iloc[rows].notna().any()}
    assert still == {}
    runners = [c for c in added if "run" in c and c.startswith("n_")]
    assert runners and plain[runners].iloc[rows].notna().any(axis=None)  # the counts are missing, never 0


def test_the_default_families_leave_the_other_rows_unchanged(leg_a_runs):
    (plain, _r, added), (out, _s, _a) = leg_a_runs
    others = [i for i in range(len(out)) if i not in _LEG_A_ROWS]
    pd.testing.assert_frame_equal(
        out.iloc[others][added].reset_index(drop=True),
        plain.iloc[others][added].reset_index(drop=True),
        check_dtype=False,  # a blanked family column upcasts to its nullable dtype on the marked rows
    )
