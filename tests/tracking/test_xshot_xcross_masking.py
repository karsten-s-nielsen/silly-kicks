"""Masking in the xShot and xCross feature builders (refit 4.144.0, spec 5.10).

For every detection-aware provider the model's recipe masks (Gradient Sports and SkillCorner, unless the model's
``detection_off`` reads it as fully observed), an undetected player's or ball's position is read exactly as an absent
object: a feature that reads one position is NaN, an aggregate is computed over the detected players only. The row
stays; ``*_n_masked_positions`` counts the masked positions (``<NA>`` where the recipe reads the provider as observed).

The feature classes (Step 1 of plan Task 5.6b), xShot:
- one position: ``r``, ``theta``, ``z``, ``speed`` (the ball), ``GK_r``, ``GK_theta`` (the defending keeper);
- aggregate: ``openGoal`` (the ball and the detected outfield defenders), ``DefDist_k`` / ``DefAngle_k`` (the k nearest
  detected outfield defenders), ``OffDist_k`` / ``OffAngle_k`` (the k nearest detected attackers).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts._toy_corpora import xshot_frame_rows
from silly_kicks.tracking import _xshot_occurrence as xs


def _frame(provider: str, *, hidden=(), visibility: bool | None = True) -> pd.DataFrame:
    """One xShot frame (team 1 defends x=0; ball at x=15): every object detected except the ``hidden`` player ids
    (``-1`` is the ball)."""
    f = pd.DataFrame(xshot_frame_rows(1, 1.0, 15.0)).assign(
        game_id=1, period_id=1, z=0.0, frame_rate=10.0, ball_state="alive", vx=1.0, vy=0.0, source_provider=provider
    )
    f["visibility"] = pd.Series([visibility] * len(f), dtype=object)
    f.loc[f["player_id"].isin(list(hidden)), "visibility"] = False
    return f


def _features(frame: pd.DataFrame, **kw) -> pd.DataFrame:
    return xs.extract_xshot_features(frame, gk_team_id=1, goal_x=0.0, **kw)


def _without(frame: pd.DataFrame, ids) -> pd.DataFrame:
    return frame[~frame["player_id"].isin(list(ids))].reset_index(drop=True)


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_xshot_masks_undetected_positions(provider):
    masked = _features(_frame(provider, hidden=(11, 12, 23)))  # two defenders and an attacker
    assert masked.equals(_features(_without(_frame(provider), (11, 12, 23))))  # read as absent
    assert np.isnan(masked["DefDist_3"].iloc[0]) and not np.isnan(masked["DefDist_2"].iloc[0])  # 3 detected left
    assert not masked.equals(_features(_frame(provider)))  # non-vacuity: the mask moved the row


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_xshot_masks_an_undetected_keeper_and_ball(provider):
    keeper = _features(_frame(provider, hidden=(10,)))
    assert np.isnan(keeper["GK_r"].iloc[0]) and np.isnan(keeper["GK_theta"].iloc[0])
    ball = _features(_frame(provider, hidden=(-1,)))
    assert ball[["r", "theta", "z", "speed"]].isna().all(axis=None)
    assert ball.equals(_features(_without(_frame(provider), (-1,))))  # the no-ball frame of main


@pytest.mark.parametrize("provider", ["sportec", "idsse"])
def test_fully_observed_provider_unchanged(provider):
    f = _frame(provider, hidden=(11, 12, -1))
    assert _features(f).equals(_features(f.drop(columns=["visibility"])))  # no flag read


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_detection_off_reads_each_provider_as_on_main(provider):
    f = _frame(provider, hidden=(11, 10, -1))
    off = frozenset({"gradientsports", "skillcorner"})
    assert _features(f, detection_off=off).equals(_features(_frame(provider)))  # the estimates read, as on main
    assert _features(f, detection_off=frozenset({provider})).equals(_features(_frame(provider)))


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_null_visibility_on_single_rows_reads_as_undetected(provider):
    f = _frame(provider)
    f.loc[f["player_id"] == 11, "visibility"] = None
    assert _features(f).equals(_features(_without(_frame(provider), (11,))))


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_all_null_player_flags_raise_with_the_remedy(provider):
    f = _frame(provider, visibility=None)
    remedy = "visibility_native" if provider == "gradientsports" else "is_visible"
    with pytest.raises(ValueError, match=remedy):
        _features(f)


def test_all_null_ball_flag_raises_with_the_remedy():
    f = _frame("skillcorner")
    f.loc[f["is_ball"], "visibility"] = None
    with pytest.raises(ValueError, match="ball_is_detected"):
        _features(f)


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_frame_with_no_ball_row_does_not_raise(provider):
    f = _without(_frame(provider, hidden=(11,)), (-1,))
    row = _features(f)
    assert row[["r", "theta", "z", "speed"]].isna().all(axis=None)


@pytest.mark.parametrize("provider", ["snapshot", None])
def test_snapshot_frames_read_no_flag(provider):
    f = _frame("snapshot", hidden=(11,), visibility=None)
    if provider is None:
        f = f.drop(columns=["source_provider"])
    assert _features(f).equals(_features(f.drop(columns=["visibility"])))


def test_null_visibility_is_fine_for_a_fully_observed_provider():
    f = _frame("sportec", visibility=None)
    assert _features(f).equals(_features(f.drop(columns=["visibility"])))


# --- the public functions: compute / add / xfns read the model's recipe ---------------------------------


def _model(detection_off=frozenset()) -> xs.XShotOccurrenceModel:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 27)), columns=xs.XSHOT_FEATURE_NAMES_FAITHFUL)
    y = pd.Series((X["r"] + rng.normal(scale=0.5, size=60) < 0).astype(int))
    return xs.XShotOccurrenceModel().fit(X, y, detection_off=detection_off)


def _match(provider: str, *, hidden=(), visibility: bool | None = True) -> pd.DataFrame:
    frames = []
    for fid in range(1, 6):
        f = pd.DataFrame(xshot_frame_rows(fid, fid * 0.1, 15.0 + fid))
        frames.append(f)
    out = pd.concat(frames, ignore_index=True).assign(
        game_id=1, period_id=1, z=0.0, frame_rate=10.0, ball_state="alive", vx=1.0, vy=0.0, source_provider=provider
    )
    out["visibility"] = pd.Series([visibility] * len(out), dtype=object)
    out.loc[out["player_id"].isin(list(hidden)), "visibility"] = False
    return out


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_xshot_row_stays_with_its_mark(provider):
    m = _model()
    masked = xs.compute_xshot_occurrence(_match(provider, hidden=(11, 12)), model=m)
    full = xs.compute_xshot_occurrence(_match(provider), model=m)
    assert len(masked) == len(full)  # the row stays
    scored = masked["xshot_occurrence"].notna()
    assert scored.any()
    assert (masked.loc[scored, "xshot_occurrence_n_masked_positions"] == 2).all()
    assert (full.loc[full["xshot_occurrence"].notna(), "xshot_occurrence_n_masked_positions"] == 0).all()
    assert masked["xshot_occurrence_n_masked_positions"].dtype == "Int64"
    assert not np.allclose(masked.loc[scored, "xshot_occurrence"], full.loc[scored, "xshot_occurrence"])


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_count_is_na_when_the_recipe_reads_the_provider_as_observed(provider):
    m = _model(frozenset({"gradientsports", "skillcorner"}))
    out = xs.compute_xshot_occurrence(_match(provider, hidden=(11,)), model=m)
    assert out["xshot_occurrence_n_masked_positions"].isna().all()
    sportec = xs.compute_xshot_occurrence(_match("sportec", hidden=(11,)), model=_model())
    assert sportec["xshot_occurrence_n_masked_positions"].isna().all()


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_all_null_visibility_raises_for_a_detection_aware_provider(provider):
    frames = _match(provider, visibility=None)
    with pytest.raises(ValueError, match="visibility"):
        xs.compute_xshot_occurrence(frames, model=_model())


def test_all_null_rule_runs_only_where_the_recipe_masks():
    frames = _match("skillcorner", visibility=None)  # kloppy-shaped SkillCorner frames
    main = xs.compute_xshot_occurrence(frames, model=_model(xs.MAIN_DETECTION_OFF_XSHOT))
    assert main["xshot_occurrence"].notna().any()  # no record / main's set: no flag read, no raise
    with pytest.raises(ValueError, match="is_visible"):
        xs.compute_xshot_occurrence(frames, model=_model())  # a refit bundle masks: it raises


def test_count_columns_are_outputs_not_features():
    # owner ruling 2026-11-22 (ADR-098 amendment): a per-action column is registered in feature_glossary, never
    # in the mart registry; it is an output of compute_* and add_*, never a model or VAEP feature
    from silly_kicks.feature_glossary import FEATURE_GLOSSARY
    from silly_kicks.metric_contracts import METRIC_CONTRACTS

    name = xs.XSHOT_N_MASKED_COLUMN
    assert name not in xs.XSHOT_FEATURE_NAMES_FAITHFUL and name not in xs.XSHOT_FEATURE_NAMES_POSITION_ONLY
    assert not any(name in c["columns"] for c in METRIC_CONTRACTS.values())
    assert name in FEATURE_GLOSSARY
    states = [_actions_at(_match("gradientsports"))] * 3
    xfn = xs.xshot_occurrence_xfns(model=_model())[0]
    assert list(xfn(states, _match("gradientsports")).columns) == [f"xshot_occurrence_a{i}" for i in range(3)]


def _actions_at(frames: pd.DataFrame) -> pd.DataFrame:
    """One action per frame at the frame's time (the attacking team 2, a pass), for the add / xfns paths."""
    t = frames.groupby("frame_id")["time_seconds"].first()
    n = len(t)
    return pd.DataFrame(
        {
            "game_id": 1,
            "action_id": range(n),
            "period_id": 1,
            "time_seconds": t.to_numpy(),
            "team_id": 2,
            "player_id": 21,
            "start_x": 20.0,
            "start_y": 34.0,
            "end_x": 10.0,
            "end_y": 34.0,
            "type_id": 0,
            "result_id": 1,
            "bodypart_id": 0,
        }
    )


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_add_carries_the_count(provider):
    frames = _match(provider, hidden=(11, 12))
    out = xs.add_xshot_occurrence(_actions_at(frames), frames, model=_model())
    assert out[xs.XSHOT_N_MASKED_COLUMN].dtype == "Int64"
    linked = out["xshot_occurrence"].notna()
    counts = out.loc[linked, xs.XSHOT_N_MASKED_COLUMN]
    # notna first: `<NA> == 2` is <NA> and `.all()` skips it, so an all-<NA> count would pass the equality alone
    assert linked.any() and counts.notna().all() and (counts == 2).all()


def test_record_round_trips_and_a_bundle_without_one_warns(tmp_path):
    m = _model()
    m.save(tmp_path / "g")
    assert xs.XShotOccurrenceModel.load(tmp_path / "g").detection_off == frozenset()
    import json

    meta_path = tmp_path / "g" / "metadata.json"
    meta = json.loads(meta_path.read_text())
    assert meta["detection_off"] == []
    from silly_kicks.tracking._provider_visibility import PredatesDetectionMaskWarning

    old = tmp_path / "old"
    m.save(old)
    meta = json.loads((old / "metadata.json").read_text())
    del meta["detection_off"]
    (old / "metadata.json").write_text(json.dumps(meta, indent=2), newline="\n")
    _reseal(old)
    with pytest.warns(PredatesDetectionMaskWarning, match="gradientsports"):
        loaded = xs.XShotOccurrenceModel.load(old)
    assert loaded.detection_off == xs.MAIN_DETECTION_OFF_XSHOT


def _reseal(path):
    import hashlib

    lines = []
    for fname in ("model.json", "metadata.json"):
        lines.append(f"{hashlib.sha256((path / fname).read_bytes()).hexdigest()}  {fname}")
    (path / "SHA256SUMS").write_text("\n".join(lines) + "\n", newline="\n")


@pytest.mark.parametrize("variant", ["default", "position_only"])
def test_wheel_bundles_load_and_score_as_on_main(variant):
    # the bundles of today carry no record: they load with the warning, read with main's set, and score GS and
    # SkillCorner frames exactly as the same bundle with main's set (no flag read, no raise)
    from silly_kicks.tracking._provider_visibility import PredatesDetectionMaskWarning

    with pytest.warns(PredatesDetectionMaskWarning, match="gradientsports"):
        m = xs.XShotOccurrenceModel.load(xs._XSHOT_WEIGHTS_ROOT / variant)
    assert m.detection_off == xs.MAIN_DETECTION_OFF_XSHOT
    frames = _match("skillcorner", hidden=(11, 12), visibility=True).drop(columns=["visibility"])
    if variant == "position_only":
        frames = frames.drop(columns=["vx", "vy"]).assign(speed_source="unavailable")
    out = xs.compute_xshot_occurrence(frames, model=m)
    assert out["xshot_occurrence"].notna().any() and out[xs.XSHOT_N_MASKED_COLUMN].isna().all()


# --- xCross: the same rules -------------------------------------------------------------------------------

from scripts._toy_corpora import finalize_xcross_frames, xcross_frame_rows  # noqa: E402
from silly_kicks.tracking import _xcross_attempt as xc  # noqa: E402


def _xframe(provider: str, *, hidden=(), visibility=True) -> pd.DataFrame:
    f = finalize_xcross_frames(xcross_frame_rows(1, 1.0, 6.0), 1, provider)
    f["visibility"] = pd.Series([visibility] * len(f), dtype=object)
    f.loc[f["player_id"].isin(list(hidden)), "visibility"] = False
    return f


def _xfeatures(frame: pd.DataFrame, **kw) -> pd.DataFrame:
    return xc.extract_xcross_features(frame, gk_team_id=1, goal_x=0.0, carrier_player_id=21, **kw)


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_xcross_masks_undetected_positions(provider):
    masked = _xfeatures(_xframe(provider, hidden=(11, 22)))
    assert masked.equals(_xfeatures(_without(_xframe(provider), (11, 22))))
    assert not masked.equals(_xfeatures(_xframe(provider)))  # non-vacuity


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_xcross_masks_an_undetected_ball_carrier_and_keeper(provider):
    ball = _xfeatures(_xframe(provider, hidden=(-1,)))
    assert ball[["ball_r", "ball_theta", "ball_speed"]].isna().all(axis=None)
    carrier = _xfeatures(_xframe(provider, hidden=(21,)))
    assert carrier[["dist_endline", "dist_nearest_def", "gk_r", "box_off_def_ratio"]].isna().all(axis=None)
    keeper = _xfeatures(_xframe(provider, hidden=(10,)))
    assert keeper[list(xc.XCROSS_GK_BLOCK)].isna().all(axis=None) and keeper["dist_endline"].notna().all()


@pytest.mark.parametrize("provider", ["sportec", "idsse"])
def test_xcross_fully_observed_provider_unchanged(provider):
    f = _xframe(provider, hidden=(11, 21, -1))
    assert _xfeatures(f).equals(_xfeatures(f.drop(columns=["visibility"])))


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_xcross_detection_off_reads_each_provider_as_on_main(provider):
    f = _xframe(provider, hidden=(11, 21, -1))
    assert _xfeatures(f, detection_off=xc.MAIN_DETECTION_OFF_XCROSS).equals(_xfeatures(_xframe(provider)))


def test_xcross_all_null_ball_flag_raises_with_the_remedy():
    f = _xframe("skillcorner")
    f.loc[f["is_ball"], "visibility"] = None
    with pytest.raises(ValueError, match="ball_is_detected"):
        _xfeatures(f)


def _xmodel(detection_off=frozenset()) -> xc.XCrossAttemptModel:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 16)), columns=xc.XCROSS_FEATURE_NAMES_FAITHFUL)
    y = pd.Series((X["dist_endline"] + rng.normal(scale=0.5, size=60) < 0).astype(int))
    return xc.XCrossAttemptModel().fit(X, y, detection_off=detection_off)


def _xmatch(provider: str, *, hidden=(), visibility=True) -> pd.DataFrame:
    rows = [r for fid in range(1, 6) for r in xcross_frame_rows(fid, fid * 0.1, 6.0 + fid)]
    out = finalize_xcross_frames(rows, 1, provider)
    out["visibility"] = pd.Series([visibility] * len(out), dtype=object)
    out.loc[out["player_id"].isin(list(hidden)), "visibility"] = False
    return out


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_xcross_a_frame_with_nothing_detected_is_a_frame_of_absent_objects(provider):
    """The undetected-object mask on a frame where EVERY object is undetected (real SkillCorner frames whose positions
    are all extrapolated; found by the data-test e2e on the staged corpus, owner ruling 72): each object reads as
    absent, but the frame stays a frame -- its time and period still give `ten_minute_warning`, and nothing raises."""
    frame = _xframe(provider, visibility=False)
    assert not frame["visibility"].astype(bool).any()  # non-vacuous: nothing detected
    row = _xfeatures(frame)
    assert row[["ball_r", "ball_theta", "ball_speed"]].isna().all(axis=None)
    assert row["ten_minute_warning"].iloc[0] == _xfeatures(_xframe(provider))["ten_minute_warning"].iloc[0]


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_xcross_serve_keeps_a_frame_with_nothing_detected(provider):
    """The serve path runs on a match where one frame has nothing detected (it raised)."""
    frames = _xmatch(provider)
    first = frames["frame_id"] == frames["frame_id"].min()
    frames.loc[first, "visibility"] = False
    assert not frames["visibility"][first].astype(bool).any()
    out = xc.compute_xcross_attempt(frames, model=_xmodel())
    assert len(out) == len(xc.compute_xcross_attempt(_xmatch(provider), model=_xmodel()))  # the frame stays scored


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
@pytest.mark.parametrize("meta", [False, True])
def test_xcross_training_keeps_a_frame_with_nothing_detected(provider, meta):
    """The training extract (plain and with the meta frame) on a match whose first frame has nothing detected (it
    raised `IndexError` on the masked frame's time): the frame stays a training row, its objects read as absent."""
    from scripts._toy_corpora import xcross_game

    full, actions = xcross_game(1, episodes=3, provider=provider)
    frames = full.copy()
    first = frames["frame_id"] == frames["frame_id"].min()
    frames.loc[first, "visibility"] = False
    assert not frames["visibility"][first].astype(bool).any()  # non-vacuous: nothing detected in that frame
    got = xc.prepare_xcross_training_data(frames, actions, home_team_id=1, return_meta=meta)
    base = xc.prepare_xcross_training_data(full, actions, home_team_id=1, return_meta=meta)
    assert len(got[0]) == len(base[0]) > 0  # the frame stays a training row
    ball = ["ball_r", "ball_theta", "ball_speed"]
    assert got[0][ball].iloc[0].isna().all() and base[0][ball].iloc[0].notna().all()  # the first row is that frame


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_xcross_row_stays_with_its_mark(provider):
    m = _xmodel()
    masked = xc.compute_xcross_attempt(_xmatch(provider, hidden=(11,)), model=m)
    full = xc.compute_xcross_attempt(_xmatch(provider), model=m)
    assert len(masked) == len(full)
    scored = masked["xcross_attempt"].notna()
    counts = masked.loc[scored, xc.XCROSS_N_MASKED_COLUMN]
    assert scored.any() and counts.notna().all() and (counts == 1).all()  # notna: `<NA> == 1` is skipped by .all()
    assert masked[xc.XCROSS_N_MASKED_COLUMN].dtype == "Int64"
    out = xc.compute_xcross_attempt(_xmatch(provider, hidden=(11,)), model=_xmodel(xc.MAIN_DETECTION_OFF_XCROSS))
    assert out[xc.XCROSS_N_MASKED_COLUMN].isna().all()  # the recipe reads the provider as observed


@pytest.mark.parametrize("provider", ["gradientsports", "skillcorner"])
def test_xcross_add_carries_the_count(provider):
    """The add path attaches the count by action row (main 4.145.0's ``append_columns_by_action_row``): every scored
    action carries the frame's count, never <NA>."""
    frames = _xmatch(provider, hidden=(11,))
    out = xc.add_xcross_attempt(_actions_at(frames), frames, model=_xmodel())
    assert out[xc.XCROSS_N_MASKED_COLUMN].dtype == "Int64"
    linked = out["xcross_attempt"].notna()
    counts = out.loc[linked, xc.XCROSS_N_MASKED_COLUMN]
    assert linked.any() and counts.notna().all() and (counts == 1).all()


def test_xcross_count_is_an_output_not_a_feature():
    from silly_kicks.feature_glossary import FEATURE_GLOSSARY
    from silly_kicks.metric_contracts import METRIC_CONTRACTS

    name = xc.XCROSS_N_MASKED_COLUMN
    assert name not in xc.XCROSS_FEATURE_NAMES_FAITHFUL and name in FEATURE_GLOSSARY
    assert not any(name in c["columns"] for c in METRIC_CONTRACTS.values())


def test_chained_add_functions_keep_both_counts():
    frames = _xmatch("gradientsports", hidden=(11,))
    acts = _actions_at(frames)
    out = xc.add_xcross_attempt(xs.add_xshot_occurrence(acts, frames, model=_model()), frames, model=_xmodel())
    assert {xs.XSHOT_N_MASKED_COLUMN, xc.XCROSS_N_MASKED_COLUMN} <= set(out.columns)
    assert not [c for c in out.columns if c.endswith(("_x", "_y")) and c not in acts.columns]


def test_xcross_record_round_trips_and_wheel_bundles_warn(tmp_path):
    from silly_kicks.tracking._provider_visibility import PredatesDetectionMaskWarning

    _xmodel().save(tmp_path / "g")
    assert xc.XCrossAttemptModel.load(tmp_path / "g").detection_off == frozenset()
    with pytest.warns(PredatesDetectionMaskWarning, match="skillcorner"):
        m = xc.XCrossAttemptModel.load(xc._XCROSS_WEIGHTS_ROOT / "default")
    assert m.detection_off == xc.MAIN_DETECTION_OFF_XCROSS
