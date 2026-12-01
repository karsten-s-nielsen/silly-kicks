"""`compute_xg` and `add_xg`: one variant per call, the penalty constant, the serve domain, the existing-column
refusal and the NaN-id tolerance (the library xG spec, section 5.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import silly_kicks.spadl.config as spadlconfig
from silly_kicks.xg import (
    XG_COLUMNS,
    XG_CONTEXT_FEATURES,
    XG_GEOMETRIC_FEATURES,
    XG_KEYS,
    XG_METRIC_COLUMNS,
    XG_SOURCE_VALUES,
    XG_VARIANTS,
    XGModel,
    add_xg,
    compute_xg,
    shot_scenes_from_frames,
)
from tests.xg.test_scene import _actions, _frame, _frames

SHOT = spadlconfig.actiontype_id["shot"]
PENALTY = spadlconfig.actiontype_id["shot_penalty"]
PASS = spadlconfig.actiontype_id["pass"]
FOOT = spadlconfig.bodypart_id["foot"]


def _model(variant: str) -> XGModel:
    features = XG_GEOMETRIC_FEATURES if variant == "geometric" else XG_CONTEXT_FEATURES
    n = len(features)
    return XGModel(
        variant,
        "logistic",
        params={"coef": [0.1] * n, "intercept": -2.0, "mean": [0.0] * n, "scale": [1.0] * n},
        penalty_rate=0.76,
        feature_names=features,
    )


def _match() -> pd.DataFrame:
    """A pass, an open-play shot, a penalty in period 1 and a shoot-out penalty (period 5)."""
    a = _actions().assign(bodypart_id=FOOT)
    extra = pd.DataFrame(
        {
            "game_id": [1, 1],
            "period_id": [1, 5],
            "action_id": [2, 3],
            "original_event_id": ["pen-1", "pen-5"],
            "time_seconds": [30.0, 5.0],
            "team_id": [100, 100],
            "player_id": [9, 9],
            "type_id": [PENALTY, PENALTY],
            "start_x": [94.0, 94.0],
            "start_y": [34.0, 34.0],
            "bodypart_id": [FOOT, FOOT],
        }
    )
    return pd.concat([a, extra], ignore_index=True)


def test_public_surface():
    import silly_kicks.xg as xg

    assert set(xg.__all__) == {
        "XGModel",
        "XGConfig",
        "compute_xg",
        "add_xg",
        "shot_scenes_from_frames",
        "shot_scenes_from_freeze_frames",
        "XG_COLUMNS",
        "XG_KEYS",
        "XG_METRIC_COLUMNS",
        "XG_SOURCE_VALUES",
        "XG_VARIANTS",
        "XG_GEOMETRIC_FEATURES",
        "XG_CONTEXT_FEATURES",
    }
    assert XG_COLUMNS == {"xg": "float64", "xg_source": "category", "xg_n_masked_positions": "Int64"}
    assert XG_KEYS == ("game_id", "action_id") and XG_METRIC_COLUMNS == ("xg",)
    assert XG_SOURCE_VALUES == ("geometric", "shot_context", "penalty_rate")
    assert XG_VARIANTS == ("geometric", "shot_context")


def test_model_is_required():
    with pytest.raises(TypeError):
        compute_xg(_match())  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        add_xg(_match())  # type: ignore[call-arg]


def test_variant_resolves_from_the_inputs():
    geo = compute_xg(_match(), model=_model("geometric"))
    shots = geo[geo["action_id"] == 1]
    assert shots["xg_source"].tolist() == ["geometric"]
    ctx = compute_xg(_match(), _frames(_frame(100, 10.0)), model=_model("shot_context"))
    assert ctx.loc[ctx["action_id"] == 1, "xg_source"].tolist() == ["shot_context"]
    with pytest.raises(ValueError, match="variant"):
        compute_xg(_match(), _frames(_frame(100, 10.0)), model=_model("geometric"))  # resolves to shot_context


def test_frames_and_scenes_together_are_refused():
    frames = _frames(_frame(100, 10.0))
    scenes = shot_scenes_from_frames(_match(), frames)
    with pytest.raises(ValueError, match="frames"):
        compute_xg(_match(), frames, scenes=scenes, model=_model("shot_context"))


def test_shot_with_no_scene_is_nan_under_shot_context():
    out = compute_xg(_match(), _frames(_frame(200, 20.0)), model=_model("shot_context"))  # no frame before the shot
    row = out[out["action_id"] == 1].iloc[0]
    assert np.isnan(row["xg"]) and pd.isna(row["xg_source"])  # never the geometric value
    geo = compute_xg(_match(), model=_model("geometric"))
    assert geo["xg"][geo["action_id"] == 1].notna().all()


@pytest.mark.parametrize("variant", ["geometric", "shot_context"])
def test_penalty_constant_in_every_period(variant):
    frames = _frames(_frame(100, 10.0)) if variant == "shot_context" else None
    out = compute_xg(_match(), frames, model=_model(variant))
    pens = out[out["action_id"].isin([2, 3])]
    assert pens["xg"].tolist() == [0.76, 0.76] and pens["xg_source"].tolist() == ["penalty_rate"] * 2


def test_period_five_non_penalty_shot_is_scored():
    a = _match()
    a.loc[a["action_id"] == 3, "type_id"] = SHOT  # a shoot-out row the provider did not type a penalty
    out = compute_xg(a, model=_model("geometric"))
    row = out[out["action_id"] == 3].iloc[0]
    assert row["xg_source"] == "geometric" and 0.0 < row["xg"] < 1.0


def test_non_shot_rows_are_nan_and_na():
    out = add_xg(_match(), model=_model("geometric"))
    passes = out[out["type_id"] == PASS]
    assert passes["xg"].isna().all() and passes["xg_source"].isna().all()
    assert passes["xg_n_masked_positions"].isna().all()
    assert list(out.columns[-3:]) == list(XG_COLUMNS)
    assert {c: str(out[c].dtype) for c in XG_COLUMNS} == XG_COLUMNS
    assert list(out["xg_source"].cat.categories) == list(XG_SOURCE_VALUES)


@pytest.mark.parametrize("column", ["xg", "xg_source", "xg_n_masked_positions"])
def test_existing_xg_column_is_refused(column):
    a = _match().assign(**{column: 0.1})
    with pytest.raises(ValueError, match=column):
        add_xg(a, model=_model("geometric"))


def test_shot_with_nan_team_is_nan():
    a = _match()
    a["team_id"] = a["team_id"].astype("float64")
    a.loc[a["action_id"] == 1, "team_id"] = np.nan
    out = compute_xg(a, model=_model("geometric"))
    row = out[out["action_id"] == 1].iloc[0]
    assert np.isnan(row["xg"]) and pd.isna(row["xg_source"])


@pytest.mark.parametrize("variant", ["geometric", "shot_context"])
def test_id_dtype_invariance(variant):
    frames = _frames(_frame(100, 10.0)) if variant == "shot_context" else None
    base = compute_xg(_match(), frames, model=_model(variant))["xg"].to_numpy()
    for cast in (str, "category"):
        a = _match()
        f = None if frames is None else frames.copy()
        for col in ("game_id", "team_id", "player_id"):
            a[col] = a[col].astype(str).astype(cast) if cast == "category" else a[col].astype(cast)
            if f is not None and col != "game_id":
                f[col] = [None if pd.isna(v) else str(int(v)) for v in f[col]]
        np.testing.assert_array_equal(compute_xg(a, f, model=_model(variant))["xg"].to_numpy(), base)


def test_masked_count_is_na_under_geometric():
    out = compute_xg(_match(), model=_model("geometric"))
    assert out["xg_n_masked_positions"].isna().all()
    gs = _frames(_frame(100, 10.0), provider="gradientsports")
    gs["visibility"] = pd.Series([True] * len(gs), dtype=object)
    gs.loc[gs["player_id"] == 201, "visibility"] = False
    ctx = compute_xg(_match(), gs, model=_model("shot_context"))
    assert ctx.loc[ctx["action_id"] == 1, "xg_n_masked_positions"].tolist() == [1]


def test_masked_count_is_kept_for_a_shot_whose_keeper_is_masked():
    """The shot loses its scene (no keeper), so its xG is NaN, but its frame was read and one position masked: the
    count says so (it is not an unmasked shot). A shot with no frame in the window has no count."""
    gs = _frames(_frame(100, 10.0), provider="gradientsports")
    gs["visibility"] = pd.Series([True] * len(gs), dtype=object)
    gs.loc[gs["player_id"] == 299, "visibility"] = False
    scored = compute_xg(_match(), gs, model=_model("shot_context"))
    shot = scored[scored["action_id"] == 1].iloc[0].to_dict()
    assert np.isnan(shot["xg"]) and shot["xg_n_masked_positions"] == 1
    late = compute_xg(_match(), _frames(_frame(200, 20.0)), model=_model("shot_context")).set_index("action_id")
    assert pd.isna(late.loc[1, "xg_n_masked_positions"])
    full = compute_xg(_match(), _frames(_frame(100, 10.0)), model=_model("shot_context")).set_index("action_id")
    assert full.loc[1, "xg_n_masked_positions"] == 0  # a fully observed provider masks nothing
    # through `scenes=` (the freeze-frame path) a shot without a scene row has no count: the scenes do not say whether
    # its frame was read
    passed = compute_xg(_match(), scenes=shot_scenes_from_frames(_match(), gs), model=_model("shot_context"))
    assert pd.isna(passed.loc[passed["action_id"] == 1, "xg_n_masked_positions"].iloc[0])


def test_add_xg_is_pure():
    a = _match()
    before = a.copy(deep=True)
    add_xg(a, model=_model("geometric"))
    pd.testing.assert_frame_equal(a, before)


def test_compute_xg_rows_are_the_shots():
    out = compute_xg(_match(), model=_model("geometric"))
    assert list(out.columns) == [*XG_KEYS, *XG_COLUMNS]
    assert out["action_id"].tolist() == [1, 2, 3]  # the shots, in action order


def test_an_unmeasured_penalty_keeps_the_penalty_rate_and_reads_no_frame():
    """ADR-135: a SkillCorner derived penalty with a "placeholder" time reads no frame -- its masked count is
    <NA> -- and keeps the model's penalty rate; the open-play shot of the same call still reads its frame."""
    actions = _match().assign(time_source=["tracking", "tracking", "placeholder", "event"])
    frames = _frames(_frame(100, 10.0), _frame(300, 30.0))  # a frame at the shot and one at the penalty's time
    out = compute_xg(actions, frames, model=_model("shot_context"))
    pen = out[out["action_id"] == 2].iloc[0]
    assert pen["xg"] == pytest.approx(0.76) and pen["xg_source"] == "penalty_rate"
    assert pd.isna(pen["xg_n_masked_positions"])
    assert out.loc[out["action_id"] == 1, "xg_n_masked_positions"].tolist() == [0]
    measured = compute_xg(_match().assign(time_source=["tracking"] * 4), frames, model=_model("shot_context"))
    assert measured.loc[measured["action_id"] == 2, "xg_n_masked_positions"].tolist() == [0]  # non-vacuity
