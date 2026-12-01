"""`scripts/build_xtgk_cohort.py`: the xT-GK cohort on the library xG (the library xG spec,
docs/superpowers/specs/2026-11-23-library-xg-model-design.md, section 5.6)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import scripts.build_xtgk_cohort as C
from scripts._driver_sources import CAMPAIGN_INPUTS_ENV
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.xg import XG_GEOMETRIC_FEATURES, XGModel
from tests.scripts._stage_harness import strings_as_object
from tests.xtgk._gk_geometry_fixture import _TRUSTED_ROWS, _actions, _frames

#: The contract: the columns the four xT-GK scripts read, under the names they read them (the Databricks select they
#: read before, less the andrienko pressure, the v1 ``xt_gk``, ``ood_flag``, ``xg_ci_low`` and ``xg_ci_high``; plus
#: ``gk_geometry_source`` and the library xG's three columns), each with its dtype. ``None``: the provider's own id
#: dtype, kept as the converter wrote it (ADR-019).
XTGK_COLUMNS = {
    "game_id": None,
    "period_id": "int64",
    "action_id": "int64",
    "time_seconds": "float64",
    "team_id": None,
    "player_id": None,
    "start_x": "float64",
    "start_y": "float64",
    "end_x": "float64",
    "end_y": "float64",
    "action_type": "object",
    "action_result": "object",
    "possession_id": "int64",
    "data_source": "object",
    "pressure_on_actor__bekkers_pi": "float64",
    "is_gk_distribution": "bool",
    "xt_gk_origin_x": "float64",
    "xt_gk_origin_y": "float64",
    "xt_gk_dest_x": "float64",
    "xt_gk_dest_y": "float64",
    "xt_gk_origin_source": "object",
    "xt_gk_dest_source": "object",
    "type_id": "int64",
    "result_id": "int64",
    "gk_geometry_source": "object",
    "frame_present": "bool",
    "player_key": "object",
    "xg": "float64",
    "xg_source": "category",
    "xg_n_masked_positions": "Int64",
}

_SHOT = spadlconfig.actiontype_id["shot"]
#: Two shots of team 5 (it attacks left to right): one from (90, 30), one with no start (its xG is NaN).
_SHOT_ROWS = (
    (9, 60.0, _SHOT, 10, 90.0, 30.0, 105.0, 34.0, None),
    (10, 70.0, _SHOT, 10, np.nan, np.nan, 105.0, 34.0, None),
)


def _match(*, unframed=(), extra=(), pressed_at=None):
    """The trusted Gradient Sports match plus two shots; ``extra`` action rows join before the frames are built,
    ``unframed`` ones after (so no frame lies near them). ``pressed_at``: at that time the opponent outfielder 20
    presses the actor 10 (2 m away at 5 m/s; every toy player stands still otherwise, below the pressing speed)."""
    actions = _actions((*_TRUSTED_ROWS, *_SHOT_ROWS, *extra), game_id=1)
    frames = _frames(actions, "gradientsports")
    if pressed_at is not None:
        at = (frames["player_id"] == 20).fillna(False).to_numpy(dtype=bool) & np.isclose(
            frames["time_seconds"], pressed_at
        )
        frames.loc[at, ["x", "y", "speed"]] = [42.0, 30.5, 5.0]
    if unframed:
        actions = pd.concat([actions, _actions(unframed, game_id=1)], ignore_index=True)
    return actions, frames


def _model() -> XGModel:
    n = len(XG_GEOMETRIC_FEATURES)
    return XGModel(
        "geometric",
        "logistic",
        params={"coef": [0.1] * n, "intercept": -2.0, "mean": [0.0] * n, "scale": [1.0] * n},
        penalty_rate=0.76,
    )


def _cohort(**kw):
    actions, frames = _match(**kw)
    return actions, frames, C.cohort_unit(actions, frames, provider="gradientsports", home_team_id=5, model=_model())


# ---------------------------------------------------------------------------------------------- the cohort
def test_cohort_has_the_columns_the_four_scripts_read():
    actions, _frames, cohort = _cohort()
    assert set(cohort.columns) == set(XTGK_COLUMNS) | {"time_source"}  # `retains` reads it (ADR-135)
    as_object = strings_as_object(cohort), strings_as_object(actions)  # pandas 3 `str` is the `object` string column
    for col, dtype in XTGK_COLUMNS.items():
        assert str(as_object[0][col].dtype) == (dtype or str(as_object[1][col].dtype)), col
    assert tuple(c for c in cohort.columns if c != "time_source") == C.XTGK_COHORT_COLUMNS


def test_no_andrienko_column():
    _a, _f, cohort = _cohort()
    assert not [c for c in cohort.columns if "andrienko" in c]
    assert not {"xt_gk", "ood_flag", "xg_ci_low", "xg_ci_high", "pressure"} & set(cohort.columns)


def test_pressure_column_equals_the_retention_cohort_pressure():
    from scripts._retention_cohort import build_retention_cohort

    actions, frames, cohort = _cohort(pressed_at=60.0)  # the shot 9 is pressed
    retention = build_retention_cohort(actions, frames, provider="gradientsports")
    assert cohort["action_id"].tolist() == retention["action_id"].tolist()
    np.testing.assert_array_equal(cohort["pressure_on_actor__bekkers_pi"].to_numpy(), retention["pressure"].to_numpy())
    # the measure itself, from the library: the Bekkers pressure on the actor, unscaled (one source for both cohorts)
    from silly_kicks.tracking import add_pressure_on_actor

    direct = add_pressure_on_actor(actions, frames, methods=("bekkers_pi",)).set_index("action_id")
    pressure = cohort.set_index("action_id")["pressure_on_actor__bekkers_pi"]
    np.testing.assert_array_equal(pressure.to_numpy(), direct["pressure_on_actor__bekkers_pi"].reindex(pressure.index))
    assert 0.5 < pressure.loc[9] < 1.0  # non-vacuity: a real, non-zero pressure is carried through


def test_frame_present_marks_the_linked_rows():
    unframed = ((11, 95.0, 0, 10, 50.0, 30.0, 60.0, 30.0, None),)  # a pass 25 s after the last frame
    _a, _f, cohort = _cohort(unframed=unframed)
    present = dict(zip(cohort["action_id"], cohort["frame_present"], strict=True))
    assert present[11] is np.False_ or present[11] is False
    assert all(present[a] for a in range(11))


def test_player_key_is_the_resolved_keeper_on_gk_distribution_rows():
    taken_by_10 = ((11, 80.0, spadlconfig.actiontype_id["goalkick"], 10, 20.0, 34.0, 50.0, 34.0, None),)
    _a, _f, cohort = _cohort(extra=taken_by_10)
    gk = cohort[cohort["is_gk_distribution"]]
    assert len(gk) > 0 and set(gk["player_key"]) == {"1"}  # team 5's keeper, from the frames
    row = cohort[cohort["action_id"] == 11].iloc[0].to_dict()  # the actor is the outfielder 10, the key is the keeper
    assert row["is_gk_distribution"] and row["player_id"] == 10 and row["player_key"] == "1"
    outfield = cohort[(cohort["player_id"] == 10).to_numpy() & ~cohort["is_gk_distribution"].to_numpy()]
    assert len(outfield) > 0 and set(outfield["player_key"]) == {"10"}


def test_xg_columns_come_from_add_xg():
    _a, _f, cohort = _cohort()
    shots = cohort[cohort["type_id"] == _SHOT].set_index("action_id")
    assert np.isfinite(shots.loc[9, "xg"]) and shots.loc[9, "xg_source"] == "geometric"
    assert np.isnan(shots.loc[10, "xg"]) and pd.isna(shots.loc[10, "xg_source"])
    assert cohort.loc[cohort["type_id"] != _SHOT, "xg"].isna().all()


def test_shot_counts_are_reported():
    _a, _f, cohort = _cohort()
    assert C.shot_counts(cohort) == {"n_shots": 2, "n_shots_without_xg": 1, "xg_source": {"geometric": 1}}


# ---------------------------------------------------------------------------------------------- the declared model
_FIT_DATA = {"name": "sb_open", "repo": "statsbomb/open-data", "revision": "4b73468f"}


def _write_run(root, run_key="run1", *, variant="geometric", units=("gradientsports__1",)):
    """A train_xg run in a toy bucket: ``<variant>/model.json``, ``SHA256SUMS`` and ``metrics.json``."""
    _model().save(root / run_key / variant)
    metrics = {"tracking_units": list(units), "variants": {variant: {"form": "logistic"}}, "fit_data": _FIT_DATA}
    (root / run_key / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    decl = []
    for rel in (f"{variant}/model.json", f"{variant}/SHA256SUMS", "metrics.json"):
        sha = hashlib.sha256((root / run_key / rel).read_bytes()).hexdigest()
        decl.append({"root": str(root), "run_key": run_key, "path": rel, "sha256": sha})
    return decl


def test_xg_model_is_read_as_a_declared_campaign_artifact(tmp_path, monkeypatch):
    decl = _write_run(tmp_path / "bucket")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    art = C.resolve_xg_artifact("geometric")
    assert art["run_key"] == "run1" and art["tracking_units"] == ["gradientsports__1"]
    assert art["fit_data"] == _FIT_DATA
    assert art["sha256"] == {d["path"]: d["sha256"] for d in decl}
    assert XGModel.load(art["model_dir"]).variant == "geometric"
    monkeypatch.delenv(CAMPAIGN_INPUTS_ENV)
    with pytest.raises(ValueError, match="declared campaign input"):  # no declaration: the model is refused
        C.resolve_xg_artifact("geometric")


def test_a_model_of_another_run_or_variant_is_refused(tmp_path, monkeypatch):
    decl = _write_run(tmp_path / "bucket")
    other = _write_run(tmp_path / "bucket", "run2")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps([*decl[:2], other[2]]))  # the metrics of another run
    with pytest.raises(ValueError, match="ONE train_xg run"):
        C.resolve_xg_artifact("geometric")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    with pytest.raises(ValueError, match="shot_context"):  # the declared run holds no shot-context model
        C.resolve_xg_artifact("shot_context")


def test_a_tampered_declared_model_is_refused(tmp_path, monkeypatch):
    from scripts._driver_sources import ArtifactIntegrityError

    decl = _write_run(tmp_path / "bucket")
    (tmp_path / "bucket" / "run1" / "geometric" / "model.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    with pytest.raises(ArtifactIntegrityError):
        C.resolve_xg_artifact("geometric")


def test_a_unit_without_a_match_date_is_refused():
    """A unit whose `_home` record has no date holds nothing out of the xG fit, so its match could be in-sample:
    the trainer leaves it out of its tracking listing and the cohort refuses it."""
    from scripts.train_xg import hold_out

    ref = {"match_id": "777", "competition_id": 11, "season_id": 90, "home_team_id": 1, "match_date": "2021-05-01",
           "home_team_name": "Alpha FC", "away_team_name": "Beta"}  # fmt: skip
    listing = hold_out([ref], [{"stem": "gradientsports__777"}])
    assert listing["units_without_meta"] == ["gradientsports__777"]
    with pytest.raises(ValueError, match="gradientsports__777"):
        C.check_units(["gradientsports__777"], tracking_units=listing["tracking_units"])


def test_a_unit_outside_the_trainer_holdout_listing_is_refused():
    C.check_units(["gradientsports__1"], tracking_units=["gradientsports__1", "idsse__2"])  # covered: no raise
    with pytest.raises(ValueError, match="skillcorner__9"):
        C.check_units(["gradientsports__1", "skillcorner__9"], tracking_units=["gradientsports__1"])


# ---------------------------------------------------------------------------------------------- the moved resolver
def test_resolve_retention_model_lives_in_the_retention_cohort_module():
    import scripts._retention_cohort as R

    assert R.resolve_retention_model.__module__ == "scripts._retention_cohort"


# ---------------------------------------------------------------------------------------------- the readers of a run
def _write_cohort_run(root, run_key, provider, folder=""):
    """A build_xtgk_cohort run in a toy bucket: its ``cohort.parquet`` and ``manifest.json`` (under ``folder`` of the
    run key, where a pipeline writes its stage output)."""
    import io

    _a, _f, cohort = _cohort()
    cohort = cohort.assign(data_source=provider)
    manifest = {
        "provider": provider,
        "variant": "geometric",
        "xg_model": {"run_key": "xg-run", "sha256": {"geometric/model.json": "ab" * 32}, "fit_data": _FIT_DATA},
        "shots": C.shot_counts(cohort),
    }
    buf = io.BytesIO()
    cohort.to_parquet(buf, index=False)
    where = root / run_key / folder if folder else root / run_key
    where.mkdir(parents=True, exist_ok=True)
    (where / "cohort.parquet").write_bytes(buf.getvalue())
    (where / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return cohort, manifest, [
        {"root": str(root), "run_key": run_key, "path": f"{folder}/{n}" if folder else n,
         "sha256": hashlib.sha256((where / n).read_bytes()).hexdigest()}
        for n in C.COHORT_FILES
    ]  # fmt: skip


def test_read_cohort_run_reads_one_declared_run(tmp_path, monkeypatch):
    cohort, manifest, decl = _write_cohort_run(tmp_path / "bucket", "c1", "gradientsports")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    got, got_manifest = C.read_cohort_run()
    pd.testing.assert_frame_equal(strings_as_object(got), strings_as_object(cohort))
    assert got_manifest == manifest
    _c2, _m2, decl2 = _write_cohort_run(tmp_path / "bucket", "c2", "skillcorner")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl + decl2))
    with pytest.raises(ValueError, match="ONE build_xtgk_cohort run"):
        C.read_cohort_run()
    runs = C.read_cohort_runs()  # the two-cohort reader: one run per provider
    assert set(runs) == {"gradientsports", "skillcorner"} and runs["skillcorner"][1]["provider"] == "skillcorner"


def test_two_cohorts_of_one_run_key_are_two_cohorts(tmp_path, monkeypatch):
    """A per-provider driver run twice in one campaign shares its run key (job and tier); each run writes its own
    stage folder. The gate reads both cohorts, never one in place of the other."""
    rk = "xg_research-0123456-xtgk_cohort-owner"
    _c1, _m1, d1 = _write_cohort_run(tmp_path / "bucket", rk, "gradientsports", folder="cohort/tok-a/_output")
    _c2, _m2, d2 = _write_cohort_run(tmp_path / "bucket", rk, "skillcorner", folder="cohort/tok-b/_output")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(d1 + d2))
    runs = C.read_cohort_runs()
    assert set(runs) == {"gradientsports", "skillcorner"}
    assert {p: m["provider"] for p, (_c, m) in runs.items()} == {
        "gradientsports": "gradientsports",
        "skillcorner": "skillcorner",
    }


def test_two_cohort_runs_of_one_provider_are_refused(tmp_path, monkeypatch):
    _c1, _m1, decl1 = _write_cohort_run(tmp_path / "bucket", "c1", "gradientsports")
    _c2, _m2, decl2 = _write_cohort_run(tmp_path / "bucket", "c2", "gradientsports")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl1 + decl2))
    with pytest.raises(ValueError, match="gradientsports"):
        C.read_cohort_runs()


def test_xg_provenance_names_the_model_and_the_shots():
    _a, _f, cohort = _cohort()
    manifest = {
        "provider": "gradientsports",
        "variant": "geometric",
        "xg_model": {"run_key": "xg-run", "sha256": {"geometric/model.json": "ab" * 32}, "fit_data": _FIT_DATA},
        "shots": C.shot_counts(cohort),
    }
    prov = C.xg_provenance(manifest)
    assert prov == {
        "xg_variant": "geometric",
        "xg_model_run_key": "xg-run",
        "xg_model_sha256": {"geometric/model.json": "ab" * 32},
        "xg_fit_data": _FIT_DATA,
        "n_shots": 2,
        "n_shots_without_xg": 1,
        "xg_source_share": {"geometric": 0.5},
    }


def test_read_cohort_run_refuses_a_cohort_of_another_provider(tmp_path, monkeypatch):
    """A per-provider job names its provider: a declared cohort run of the other provider (one run key holds both
    providers' cohorts) is refused, never read in its place."""
    _c, _m, decl = _write_cohort_run(tmp_path / "bucket", "c1", "gradientsports")
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    assert C.read_cohort_run(provider="gradientsports")[1]["provider"] == "gradientsports"
    with pytest.raises(ValueError, match="skillcorner"):
        C.read_cohort_run(provider="skillcorner")
