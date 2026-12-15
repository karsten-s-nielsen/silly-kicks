"""Parity gates for the vectorised collective kernel (TF-58 D12/D13, spec 7.5, 9.2).

compute_defensive_line must stay byte-identical; compute_team_shape must stay byte-identical except
convex_hull_area (<= 1e-9 relative where Qhull succeeds; <= 1e-9 m^2 absolute where Qhull raised on a
precision-flat, not exactly collinear, frame -- owner ruling R3). The oracle is the frozen 05cfa56 copy.

At Task 1 production is unchanged, so new == legacy exactly and this file PASSES (proving the oracle is a
faithful copy). Task 3 makes production delegate to the kernel; this same file is then the regression gate.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import ConvexHull, QhullError

from silly_kicks._flags import _flag
from silly_kicks._missing import in_incomplete_group
from silly_kicks.id_compat import ids_match
from silly_kicks.tracking import compute_defensive_line, compute_team_shape, resolve_defended_goals
from tests.tracking._legacy_collective_oracle import (
    legacy_compute_defensive_line,
    legacy_compute_team_shape,
)

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_FRAME_FIXTURES = (
    "tests/datasets/elastic_sync/j03wmx_slice/frames.parquet",
    "tests/datasets/tracking/action_context_slim/sportec_slim.parquet",
    "tests/datasets/tracking/action_context_slim/metrica_slim.parquet",
    "tests/datasets/tracking/action_context_slim/skillcorner_slim.parquet",
    "tests/datasets/sportec/idsse_slice/idsse_oldpath_harness_golden.parquet",
    "tests/datasets/tracking/synthetic/brief_outfielder.parquet",
    "tests/datasets/tracking/synthetic/gk_substitution.parquet",
    "tests/datasets/tracking/synthetic/sweeper_keeper.parquet",
)
_DL_VARIANTS = [(3, 5), (4, 5), (5, 5), ("adaptive", 3), ("adaptive", 4), ("adaptive", 5)]


def _frames(rel: str) -> pd.DataFrame:
    return pd.read_parquet(_ROOT / rel)


def _outcome(fn, *args, **kwargs):
    """(result, None) or (None, (exception type, message)) -- parity covers the raise path too."""
    try:
        return fn(*args, **kwargs), None
    except Exception as e:
        return None, (type(e), str(e))


def _team_ids(frames: pd.DataFrame) -> list:
    tid = frames.loc[~frames["is_ball"].astype(bool), "team_id"]
    return [t for t in pd.unique(tid) if pd.notna(t)]


def _team_pointsets(frames: pd.DataFrame, team_id) -> dict[tuple, np.ndarray]:
    mask = (
        ids_match(frames["team_id"], team_id)
        & (~frames["is_ball"].astype(bool))
        & (~frames["is_goalkeeper"].astype(bool))
        & frames["x"].notna()
        & frames["y"].notna()
    )
    out: dict[tuple, np.ndarray] = {}
    for key, g in frames[mask].groupby(["game_id", "period_id", "frame_id"], observed=True, dropna=False):
        out[key] = np.column_stack([g["x"].to_numpy(dtype="float64"), g["y"].to_numpy(dtype="float64")])
    return out


def _hull_class(pts: np.ndarray) -> tuple[str, float]:
    """(class, legacy_value): 'nan' (n<3), 'collinear' (exactly collinear -> 0.0), 'flat' (Qhull precision
    failure but not exactly collinear -> 0.0), or 'ok' (the ConvexHull area)."""
    if len(pts) < 3:
        return "nan", float("nan")
    try:
        return "ok", float(ConvexHull(pts).volume)
    except QhullError:
        rel = pts - pts[0]
        far = int(np.argmax(np.hypot(rel[:, 0], rel[:, 1])))
        vx, vy = rel[far]
        det = vx * rel[:, 1] - vy * rel[:, 0]
        return ("collinear", 0.0) if np.all(det == 0.0) else ("flat", 0.0)


def _flags_as_read(frames: pd.DataFrame) -> pd.DataFrame:
    """The flags as the library reads them (ADR-139, owner rulings 2026-12-04). The frozen oracle applies a bare ``~``,
    which raised ``TypeError`` on the slim fixtures' ``object`` flags with None; fed the read flags, it keeps the
    parity proof of the numbers for every flag dtype."""
    return frames.assign(is_ball=_flag(frames["is_ball"]), is_goalkeeper=_flag(frames["is_goalkeeper"]))


def _incomplete_keys(rows: pd.DataFrame, keys: list[str], *columns: str) -> set[tuple]:
    """The group keys (as the production groupby spells them) of the groups of ``rows`` that hold a row with no value
    in one of ``columns``: the incomplete groups of ADR-143 point 7, which the frozen oracle measured from their
    other rows and production leaves NaN."""
    gb = rows.groupby(keys, dropna=False, sort=True, observed=True)
    bad = pd.Series(in_incomplete_group(rows, keys, *columns), index=rows.index)
    flagged = bad.groupby([rows[k] for k in keys], dropna=False, sort=True, observed=True).any()
    return {_key(k) for k, v in zip(gb.size().index.tolist(), flagged.to_numpy(), strict=True) if v}


def _key(values) -> tuple:
    """A group key with each missing value as one token: NaN never equals NaN in a set lookup, and a group keyed by
    a missing frame or team (rows with no frame_id) is a group too."""
    values = values if isinstance(values, tuple) else (values,)
    return tuple("<NA>" if pd.isna(v) else v for v in values)


def _split(result: pd.DataFrame, keys: list[str], incomplete: set[tuple]) -> tuple[pd.DataFrame, pd.DataFrame]:
    inc = np.array([_key(k) in incomplete for k in zip(*(result[c] for c in keys), strict=True)], dtype=bool)
    return result[~inc].reset_index(drop=True), result[inc].reset_index(drop=True)


_DL_KEYS = ["game_id", "period_id", "frame_id", "team_id"]
_DL_GEOMETRY = ["defensive_line_x", "back_line_high_x", "compactness_x", "lateral_width", "max_lateral_gap"]


@pytest.mark.parametrize("rel", _FRAME_FIXTURES)
@pytest.mark.parametrize(("n", "amn"), _DL_VARIANTS)
def test_defensive_line_byte_identical_to_legacy(rel, n, amn):
    """Byte-identical to the frozen oracle on every complete frame and team; an incomplete one (an outfield row with no
    x, ADR-143 point 7) keeps its row with NaN geometry, where the oracle measured it from its other rows."""
    frames = _frames(rel)
    goal_map = resolve_defended_goals(frames)
    new, new_err = _outcome(compute_defensive_line, frames, goal_map=goal_map, n=n, adaptive_max_n=amn)
    old, old_err = _outcome(
        legacy_compute_defensive_line, _flags_as_read(frames), goal_map=goal_map, n=n, adaptive_max_n=amn
    )
    assert new_err is None  # an object flag with None no longer raises (it raised TypeError before ADR-139)
    assert new_err == old_err
    if old is not None:
        assert new is not None  # parity: same (result, err) shape, so new is not None when old is not
        read = _flags_as_read(frames)
        outfield = read[~read["is_ball"] & ~read["is_goalkeeper"] & read["period_id"].notna()]
        incomplete = _incomplete_keys(outfield, _DL_KEYS, "x")
        new_c, new_i = _split(new, _DL_KEYS, incomplete)
        old_c, _old_i = _split(old, _DL_KEYS, incomplete)
        pd.testing.assert_frame_equal(new_c, old_c, check_exact=True, check_dtype=True)
        assert len(new_i) == len(incomplete)  # each incomplete frame and team keeps its row
        assert new_i[_DL_GEOMETRY].isna().all(axis=None)
        assert new_i["back_n_count"].isna().all()


@pytest.mark.parametrize("rel", _FRAME_FIXTURES)
def test_team_shape_matches_legacy(rel):
    frames = _frames(rel)
    checked_ok = checked_zero = 0
    read = _flags_as_read(frames)
    for tid in _team_ids(frames):
        new_all = compute_team_shape(frames, team_id=tid)
        old_all = legacy_compute_team_shape(frames, team_id=tid)
        # ADR-143 point 7: a frame with an outfield row of the team that has no x or no y is incomplete; it keeps
        # a NaN row, where the oracle measured it from its other rows. Parity holds on the complete frames.
        team_rows = read[
            ids_match(read["team_id"], tid) & ~read["is_ball"] & ~read["is_goalkeeper"] & read["period_id"].notna()
        ]
        incomplete = _incomplete_keys(team_rows, ["game_id", "period_id", "frame_id"], "x", "y")
        new, new_i = _split(new_all, ["game_id", "period_id", "frame_id"], incomplete)
        old, _old_i = _split(old_all, ["game_id", "period_id", "frame_id"], incomplete)
        assert len(new_i) == len(incomplete)
        geometry = [c for c in new_i.columns if c not in ("game_id", "period_id", "frame_id", "team_id")]
        assert new_i[geometry].isna().all(axis=None)
        if new.empty and old.empty:
            continue  # every frame of the team is incomplete; the oracle's empty frame carries no column dtypes
        # every column except convex_hull_area is byte-identical
        cols = [c for c in old.columns if c != "convex_hull_area"]
        pd.testing.assert_frame_equal(new[cols], old[cols], check_exact=True, check_dtype=True)
        # convex_hull_area: classify each row by recomputing the hull, then apply the R3 tolerance
        points = _team_pointsets(frames, tid)
        new_h = new["convex_hull_area"].to_numpy(dtype="float64")
        old_h = old["convex_hull_area"].to_numpy(dtype="float64")
        keys = list(zip(old["game_id"], old["period_id"], old["frame_id"], strict=True))
        for i, key in enumerate(keys):
            cls, legacy_val = _hull_class(points[key])
            if cls == "nan":
                assert np.isnan(new_h[i]) and np.isnan(old_h[i])
            elif cls == "collinear":
                assert new_h[i] == 0.0 and old_h[i] == 0.0
                checked_zero += 1
            elif cls == "flat":
                assert abs(new_h[i]) <= 1e-9 and old_h[i] == 0.0
                checked_zero += 1
            else:  # ok
                assert old_h[i] == pytest.approx(legacy_val, rel=1e-9, abs=0.0)
                assert new_h[i] == pytest.approx(old_h[i], rel=1e-9, abs=0.0)
                checked_ok += 1
    assert checked_ok > 0, f"{rel}: no successful-hull row exercised"


def _cut_tie_count(frames: pd.DataFrame) -> int:
    n = 0
    mask = (~frames["is_ball"].astype(bool)) & (~frames["is_goalkeeper"].astype(bool)) & frames["x"].notna()
    for _key, g in frames[mask].groupby(["game_id", "period_id", "frame_id", "team_id"], observed=True, dropna=False):
        xs = g["x"].to_numpy(dtype="float64")
        asc = np.sort(xs)
        desc = -np.sort(-xs)
        for k in (3, 4, 5):
            if len(xs) > k and (asc[k - 1] == asc[k] or desc[k - 1] == desc[k]):
                n += 1
                break
    return n


def test_parity_fixtures_contain_cut_ties():
    """ADR-032 precondition: the back-line tie path (C1, a stable argsort since HFU 7j) is actually exercised."""
    j03 = _frames("tests/datasets/elastic_sync/j03wmx_slice/frames.parquet")
    assert _cut_tie_count(j03) >= 50


def test_parity_fixtures_contain_rtl_and_adaptive_groups():
    """ADR-032 precondition: rtl teams and >=6-outfield groups (the adaptive n=5 cut) appear in the corpus
    fixtures. The sub-3-outfield parity path is covered separately by the synthetic case below, because no
    committed fixture happens to carry a sub-3 frame-team."""
    has_rtl = has_adaptive = False
    for rel in _FRAME_FIXTURES:
        frames = _frames(rel)
        if "team_attacking_direction" in frames.columns:
            has_rtl = has_rtl or "rtl" in set(frames["team_attacking_direction"].dropna().unique())
        mask = (~frames["is_ball"].astype(bool)) & (~frames["is_goalkeeper"].astype(bool)) & frames["x"].notna()
        sizes = (
            frames[mask].groupby(["game_id", "period_id", "frame_id", "team_id"], observed=True, dropna=False).size()
        )
        if (sizes >= 6).any():
            has_adaptive = True
    assert has_rtl, "no rtl team in the fixture union"
    assert has_adaptive, "no >=6-outfield group in the fixture union"


def _sub3_frames() -> pd.DataFrame:
    """One frame: team 1 (ltr, GK + 2 outfielders -> n<3), team 2 (rtl, GK + 4 outfielders)."""
    rows = [
        (1, True, 4.0, 34.0, "ltr"),
        (1, False, 20.0, 30.0, "ltr"),
        (1, False, 30.0, 40.0, "ltr"),
        (2, True, 101.0, 34.0, "rtl"),
        (2, False, 80.0, 20.0, "rtl"),
        (2, False, 70.0, 30.0, "rtl"),
        (2, False, 60.0, 40.0, "rtl"),
        (2, False, 50.0, 50.0, "rtl"),
    ]
    return pd.DataFrame(
        {
            "game_id": 1,
            "period_id": 1,
            "frame_id": 1,
            "player_id": list(range(len(rows))),
            "team_id": [r[0] for r in rows],
            "is_ball": False,
            "is_goalkeeper": [r[1] for r in rows],
            "x": [r[2] for r in rows],
            "y": [r[3] for r in rows],
            "team_attacking_direction": [r[4] for r in rows],
        }
    )


def test_parity_on_synthetic_sub3_group():
    """ADR-032 non-vacuity for the <3-outfield path: both functions match legacy byte-for-byte when a
    frame-team has fewer than 3 outfielders (compute_team_shape -> hull NaN; compute_defensive_line -> NaN row)."""
    frames = _sub3_frames()
    goal_map = resolve_defended_goals(frames)
    for tid in (1, 2):
        pd.testing.assert_frame_equal(
            compute_team_shape(frames, team_id=tid),
            legacy_compute_team_shape(frames, team_id=tid),
            check_exact=True,
            check_dtype=True,
        )
    pd.testing.assert_frame_equal(
        compute_defensive_line(frames, goal_map=goal_map, n=4),
        legacy_compute_defensive_line(frames, goal_map=goal_map, n=4),
        check_exact=True,
        check_dtype=True,
    )
    # the <3 branch is really hit: team 1 has 2 outfielders -> its team-shape hull is NaN
    ts1 = compute_team_shape(frames, team_id=1)
    assert bool(ts1["convex_hull_area"].isna().all())
