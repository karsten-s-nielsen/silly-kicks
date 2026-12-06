"""`resolve_gk_distribution_geometry`: the GK-distribution geometry the retention cohort reads (refit 4.144.0,
owner rulings 33 and 38; spec docs/superpowers/specs/2026-11-23-gk-distribution-geometry-design.md sections 3-5).

The v1 parity values (``data/gk_geometry_v1.json``) come from RUNNING 2e9e646f (``5c544305^``)'s composition --
``_resolve_single_provider`` + ``native_origin_is_trusted`` + ``_gk_distribution_mask`` + ``resolve_gk_geometry``, as
``compute_xt_gk`` ran them -- on the fixture matches of ``_gk_geometry_fixture``; ``_gen_gk_geometry_v1`` regenerates
them byte for byte.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from silly_kicks.xtgk import NATIVE_ORIGIN_TRUSTED_PROVIDERS, resolve_gk_distribution_geometry
from tests.xtgk._gk_geometry_fixture import distrusted_match, trusted_match

COLUMNS = [
    "is_gk_distribution",
    "xt_gk_origin_x",
    "xt_gk_origin_y",
    "xt_gk_origin_source",
    "xt_gk_dest_x",
    "xt_gk_dest_y",
    "xt_gk_dest_source",
]
_V1 = pathlib.Path(__file__).parent / "data" / "gk_geometry_v1.json"


def _row(out: pd.DataFrame, i: int) -> dict:
    r = out.iloc[i]
    return {c: (None if (isinstance(r[c], float) and np.isnan(r[c])) else r[c]) for c in COLUMNS}


def _origin(out, i):
    r = out.iloc[i]
    return r["xt_gk_origin_source"], r["xt_gk_origin_x"], r["xt_gk_origin_y"]


def test_the_output_is_indexed_like_actions_with_the_domain_flag_and_six_columns():
    a, f = trusted_match()
    a.index = a.index + 100  # a non-range index
    out = resolve_gk_distribution_geometry(a, f)
    assert list(out.columns) == COLUMNS
    assert out.index.equals(a.index)
    assert out["is_gk_distribution"].dtype == bool


def test_the_trusted_providers_are_v1s_six():
    assert frozenset({"gradientsports", "idsse", "metrica", "sportec", "statsbomb", "wyscout"}) == (
        NATIVE_ORIGIN_TRUSTED_PROVIDERS
    )


def test_a_trusted_goal_kick_keeps_its_native_origin_and_a_nan_end_takes_the_next_event():
    a, f = trusted_match()
    out = resolve_gk_distribution_geometry(a, f)
    assert _origin(out, 0) == ("native", 5.0, 30.0)
    r = out.iloc[0]
    assert (r["xt_gk_dest_source"], r["xt_gk_dest_x"], r["xt_gk_dest_y"]) == ("next_event", 8.0, 34.0)


def test_a_distrusted_goal_kick_takes_the_detected_keeper_else_the_rule_point():
    a, f = distrusted_match()
    out = resolve_gk_distribution_geometry(a, f)
    assert _origin(out, 0) == ("tracking_gk", 4.0, 34.0)  # the native origin (20, 34) is the broadcast ball
    assert _origin(out, 2) == ("goalkick_prior", 5.5, 34.0)  # no detected keeper in the window


def test_a_gk_pass_and_a_gk_throw_in_keep_their_native_origins():
    a, f = trusted_match()
    out = resolve_gk_distribution_geometry(a, f)
    assert out["is_gk_distribution"].to_numpy()[[1, 3]].tolist() == [True, True]
    assert _origin(out, 1) == ("native", 8.0, 34.0)
    assert _origin(out, 3) == ("native", 10.0, 40.0)
    # the engine imputes goal kicks only (impute_types=(goalkick,)), so a GK pass's NaN end stays unresolved
    assert out["xt_gk_dest_source"].iloc[1] == "unresolved" and np.isnan(out["xt_gk_dest_x"].iloc[1])


def test_out_of_scope_rows_hold_nan_and_none():
    a, f = trusted_match()
    out = resolve_gk_distribution_geometry(a, f)
    off = out.iloc[[2, 4, 6, 8]]
    assert not off["is_gk_distribution"].any()
    assert off[["xt_gk_origin_x", "xt_gk_origin_y", "xt_gk_dest_x", "xt_gk_dest_y"]].isna().all().all()
    assert off["xt_gk_origin_source"].isna().all() and off["xt_gk_dest_source"].isna().all()


def test_actions_and_frames_are_not_mutated():
    a, f = trusted_match()
    a0, f0 = a.copy(deep=True), f.copy(deep=True)
    resolve_gk_distribution_geometry(a, f)
    pd.testing.assert_frame_equal(a, a0)
    pd.testing.assert_frame_equal(f, f0)


def test_a_two_provider_frame_set_raises():
    a, f = trusted_match()
    f.loc[f.index[:5], "source_provider"] = "skillcorner"
    with pytest.raises(ValueError, match="providers"):
        resolve_gk_distribution_geometry(a, f)


def test_a_snapshot_tag_is_left_out_of_the_provider_rule():
    a, f = trusted_match()
    tagged = f.copy()
    tagged.loc[tagged.index[:5], "source_provider"] = "snapshot"
    pd.testing.assert_frame_equal(resolve_gk_distribution_geometry(a, tagged), resolve_gk_distribution_geometry(a, f))


def test_no_provider_distrusts_the_native_origin():
    a, f = trusted_match()
    out = resolve_gk_distribution_geometry(a, f.assign(source_provider=None))  # the schema column, no tag
    assert _origin(out, 0) == ("tracking_gk", 4.0, 34.0)  # the keeper is detected at the kick


@pytest.mark.parametrize(
    "break_order",
    [
        # positional order != action_id order, with tied times, so only the id check can see it
        lambda a: a.iloc[[0, 2, 1, *range(3, len(a))]].reset_index(drop=True).pipe(_tie_first, 3),
        lambda a: a.assign(time_seconds=a["time_seconds"].where(a["action_id"] != 3, 19.0)),  # time decreases
    ],
    ids=["positional-order", "decreasing-time"],
)
def test_unordered_actions_raise(break_order):
    a, f = trusted_match()
    with pytest.raises(ValueError, match="chronological"):
        resolve_gk_distribution_geometry(break_order(a), f)


def _tie_first(a: pd.DataFrame, n: int) -> pd.DataFrame:
    """The first ``n`` rows at one time: the time check passes, so only the action-id check can raise."""
    out = a.copy()
    out.loc[: n - 1, "time_seconds"] = float(out["time_seconds"].iloc[:n].min())
    return out


def test_a_time_tie_and_a_nan_time_do_not_raise():
    a, f = trusted_match()
    a.loc[a["action_id"] == 4, "time_seconds"] = 30.0  # a tie with action 3
    a.loc[a["action_id"] == 6, "time_seconds"] = np.nan  # excluded from the time check; keeps its place
    out = resolve_gk_distribution_geometry(a, f)
    assert len(out) == len(a)


def test_a_nan_action_id_does_not_raise_and_keeps_its_place():
    """A missing action id is left out of the order check, as a NaN time is (ADR-003: an id NaN is tolerated; the id
    gate's ``nan-action`` case). The rows with an id still must be in order."""
    a, f = trusted_match()
    a["action_id"] = a["action_id"].astype("float64")
    a.loc[a["action_id"] == 2, "action_id"] = np.nan
    out = resolve_gk_distribution_geometry(a, f)
    assert len(out) == len(a) and out.index.equals(a.index)
    # finite ids out of order at one time (the NaN-id row 2 sits between them): only the id check can raise
    misordered = _tie_first(a.iloc[[0, 3, 2, 1, *range(4, len(a))]].reset_index(drop=True), 4)
    with pytest.raises(ValueError, match="action_id order"):
        resolve_gk_distribution_geometry(misordered, f)


def test_a_nan_time_row_is_out_of_the_domain_and_keeps_its_place():
    """A NaN-time row links to no frame (the cohort drops it after the resolver): it is out of the domain, and the
    positional next-event order still sees it."""
    a, f = trusted_match()
    a.loc[a["action_id"] == 1, "time_seconds"] = np.nan  # the GK pass that follows goal kick 0
    out = resolve_gk_distribution_geometry(a, f)
    assert not out["is_gk_distribution"].iloc[1]
    # missing: None in an object column, NaN in the pandas 3 `str` column
    assert np.isnan(out["xt_gk_origin_x"].iloc[1]) and pd.isna(out["xt_gk_origin_source"].iloc[1])
    r = out.iloc[0]
    assert (r["xt_gk_dest_source"], r["xt_gk_dest_x"], r["xt_gk_dest_y"]) == ("next_event", 8.0, 34.0)


def test_caller_links_of_the_timed_rows_equal_the_resolver_s_own_link():
    """With a NaN-time row the linker cannot link the whole frame, so a caller's links are the timed rows' own (the
    retention cohort shares them with its pressure call): the result equals the call that links inside."""
    from silly_kicks.tracking import link_actions_to_frames

    a, f = trusted_match()
    a.loc[a["action_id"] == 1, "time_seconds"] = np.nan
    links = link_actions_to_frames(a[a["time_seconds"].notna()], f)[0]
    own = resolve_gk_distribution_geometry(a, f)
    pd.testing.assert_frame_equal(resolve_gk_distribution_geometry(a, f, links=links), own)
    assert own["xt_gk_dest_source"].iloc[0] == "next_event"  # non-vacuity: the linked rows resolve


def test_caller_links_built_as_documented_bind_with_an_infinite_time():
    """The documented links are those of the finite-time rows: an infinite time is out of them, as in the resolver."""
    from silly_kicks.tracking import link_actions_to_frames

    a, f = trusted_match()
    a.loc[a["action_id"] == 1, "time_seconds"] = np.inf
    links = link_actions_to_frames(a[np.isfinite(a["time_seconds"])], f)[0]
    own = resolve_gk_distribution_geometry(a, f)
    pd.testing.assert_frame_equal(resolve_gk_distribution_geometry(a, f, links=links), own)
    assert not own["is_gk_distribution"].iloc[1]


def test_caller_links_of_another_frame_raise():
    """The links of the frame as it was before a row lost its time bind to other rows: they raise, never misalign."""
    from silly_kicks.tracking import link_actions_to_frames

    a, f = trusted_match()
    links = link_actions_to_frames(a, f)[0]
    a.loc[a["action_id"] == 1, "time_seconds"] = np.nan
    with pytest.raises(ValueError, match="links must be built from exactly this actions frame"):
        resolve_gk_distribution_geometry(a, f, links=links)


def test_without_links_the_frames_are_linked_once_and_the_links_are_passed_on(monkeypatch):
    import silly_kicks.xtgk._resolved_geometry as rg

    a, f = trusted_match()
    calls, passed = [], []
    real_link, real_engine = rg.link_actions_to_frames, rg.resolve_restart_geometry

    def link(*args, **kw):
        calls.append(1)
        return real_link(*args, **kw)

    def engine(*args, **kw):
        passed.append(kw["links"])
        return real_engine(*args, **kw)

    monkeypatch.setattr(rg, "link_actions_to_frames", link)
    monkeypatch.setattr(rg, "resolve_restart_geometry", engine)
    resolve_gk_distribution_geometry(a, f)
    assert len(calls) == 1 and passed[0] is not None
    links = real_link(a, f)[0]
    calls.clear()
    resolve_gk_distribution_geometry(a, f, links=links)
    assert calls == [] and passed[-1] is links


# --------------------------------------------------------------------------------------------- parity with v1
#: The rows the engine changes since 2e9e646f move (spec section 4): (match, row) -> (the cause, v1's origin, the new
#: origin). Every other row equals v1 in all seven columns.
_MOVED = {
    ("trusted", 5): ("GS detection-aware", ("tracking_gk", 4.0, 34.0), ("goalkick_prior", 5.5, 34.0)),
    ("trusted", 7): ("ADR-135 kick", ("native", 6.0, 25.0), ("tracking_ball", 6.0, 25.0)),
    ("distrusted", 4): ("ADR-135 order_only", ("tracking_gk", 4.0, 34.0), ("goalkick_prior", 5.5, 34.0)),
}


@pytest.mark.parametrize("name", ["trusted", "distrusted"])
def test_parity_with_v1_except_the_named_engine_changes(name):
    v1 = json.loads(_V1.read_text(encoding="utf-8"))
    assert v1["commit"] == "2e9e646f539b41074d9eb1e9eb7734258d92dc49"
    a, f = (trusted_match if name == "trusted" else distrusted_match)()
    out = resolve_gk_distribution_geometry(a, f)
    rows = v1["matches"][name]
    assert len(rows) == len(out)
    for i, old in enumerate(rows):
        new = _row(out, i)
        moved = _MOVED.get((name, i))
        if moved is None:
            assert new == old, f"{name} row {i}"
            continue
        _cause, old_origin, new_origin = moved
        assert (old["xt_gk_origin_source"], old["xt_gk_origin_x"], old["xt_gk_origin_y"]) == old_origin
        assert _origin(out, i) == new_origin
        rest = [c for c in COLUMNS if not c.startswith("xt_gk_origin")]
        assert {c: new[c] for c in rest} == {c: old[c] for c in rest}, f"{name} row {i}"


def test_the_skillcorner_rule_point_row_without_a_detected_keeper_is_unchanged_from_v1():
    v1 = json.loads(_V1.read_text(encoding="utf-8"))["matches"]["distrusted"]
    a, f = distrusted_match()
    out = resolve_gk_distribution_geometry(a, f)
    assert _origin(out, 6) == ("goalkick_prior", 5.5, 34.0)
    assert _row(out, 6) == v1[6]
