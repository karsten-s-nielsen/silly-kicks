"""The TF-48 SB acceptance harness as an ADR-128 pipeline (refit 4.144.0), and its bundle encoder.

One match produces SIX heterogeneous outputs (matched-shot rows, unmatched rows, a per-match report, sweep rows, a
z-compare row, and the nested ``--debug-shots`` kernel capture), so a unit's result is ONE row carrying a JSON BUNDLE.
Its sources: the staged Gradient Sports tracking corpus (frames, actions, and each unit's ``_home`` match date and
team names), the staged StatsBomb open-data snapshot (the WC2022 matches and their shot events) and, for
``--z-compare``, the raw Gradient Sports tracking files. The owner-gated acceptance floors stay in
`tests/tracking/test_shot_goalmouth_sb_e2e.py`."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import scripts.validate_shot_goalmouth_sb as sbmod


def test_sb_shots_frame_flattens_the_shots_as_statsbombpy_did():
    gk = {"teammate": False, "position": {"id": 1, "name": "Goalkeeper"}, "location": [118, 41]}
    events = [
        {"type": {"id": 30, "name": "Pass"}, "period": 1, "minute": 1, "second": 2},
        {
            "type": {"id": 16, "name": "Shot"},
            "period": 2,
            "minute": 55,
            "second": 7,
            "team": {"id": 102, "name": "Netherlands"},
            "shot": {"outcome": {"id": 97, "name": "Goal"}, "end_location": [120.0, 38.5, 0.4], "freeze_frame": [gk]},
        },
    ]
    shots = sbmod.sb_shots_frame(events)
    assert len(shots) == 1
    row = shots.iloc[0]
    assert (row["type"], row["period"], row["minute"], row["second"], row["team"], row["shot_outcome"]) == (
        "Shot",
        2,
        55,
        7,
        "Netherlands",
        "Goal",
    )
    assert row["shot_end_location"] == [120.0, 38.5, 0.4]
    assert sbmod._extract_sb_gk_y(row) == 41.0  # the freeze frame keeps its nested dicts


def test_the_gs_manifest_is_the_staged_home_records(tmp_path):
    from scripts._toy_corpora import GOALMOUTH_TOY_MATCHES, _goalmouth_toy

    _goalmouth_toy(tmp_path)
    manifest = sbmod.gs_manifest(tmp_path, "toygm")
    assert manifest == [
        {"id": mid, "date": d, "home": h, "away": a} for mid, (d, h, a, *_rest) in GOALMOUTH_TOY_MATCHES.items()
    ]
    pilot, holdout = sbmod._pilot_holdout_split(manifest)
    assert sorted(pilot + holdout) == sorted(GOALMOUTH_TOY_MATCHES)


def test_a_staged_unit_without_its_match_meta_is_refused(tmp_path):
    from scripts._toy_corpora import _goalmouth_toy

    _goalmouth_toy(tmp_path)
    rec = tmp_path / "toygm" / "_home" / "gradientsports__9001.json"
    rec.write_text(json.dumps({"home_team_id": "101"}), encoding="utf-8")
    with pytest.raises(ValueError, match="match date and team names"):
        sbmod.gs_manifest(tmp_path, "toygm")


def _run(tmp_path, *extra, store="s"):
    from scripts._toy_corpora import TOY_PARAMS, toy_session
    from tests._statsbombpy_guard import preserved_open_data_paths
    from tests.scripts._stage_harness import export, run_in_process

    pipe = sbmod.PIPELINE
    with preserved_open_data_paths(), toy_session(pipe.module, tmp_path / "data") as (data, env):
        with pytest.MonkeyPatch.context() as mp:
            for k, v in env.items():
                mp.setenv(k, v)
            ctx = run_in_process(pipe, [*TOY_PARAMS[pipe.module], *extra], store=tmp_path / store, data_root=data)
            out = export(ctx, tmp_path / f"out_{store}_{len(extra)}")
    return json.loads((out / "shot_goalmouth_sb_report.json").read_text(encoding="utf-8"))


def test_the_pipeline_matches_every_toy_shot(tmp_path):
    pytest.importorskip("statsbombpy")
    report = _run(tmp_path)
    assert report["n_matched"] == 10 and report["n_unmatched"] == 0
    assert {"Goal", "Saved", "Off T"} <= set(report["sb_vocab_observed"])
    assert report["handedness_sign"] in (1, -1) and report["goals"]["n"] > 0
    assert sorted(report["per_match_reports"]) == ["9001", "9002"]
    assert report["run_commit"]


def test_an_optional_pass_is_part_of_the_unit_identity(tmp_path):
    """``--sweep`` / ``--debug-shots`` / ``--z-compare`` / ``--tracking-limit`` ADD records to the bundle, so each is
    a parameter of the match stage: a ``--sweep`` run over a store built without it re-runs every match and reports
    the sweep, never an empty one."""
    st = next(s for s in sbmod.PIPELINE.stages if s.name == "matches")
    assert {"sweep", "z_compare", "debug_shots", "tracking_limit"} <= set(st.params)
    pytest.importorskip("statsbombpy")
    assert _run(tmp_path)["sweep"] == []
    assert _run(tmp_path, "--sweep")["sweep"], "the sweep run reused the units built without it"


def test_the_shard_encoder_preserves_a_MISSING_on_target_verdict():
    """The bundle's one risky conversion, asserted from both sides.

    `default=str` -- the encoder the final report uses -- renders `pd.NA` as the string `"<NA>"`,
    and the debug block asks `pd.isna(r["on_target_derived"])` about exactly this field: NA means
    the crossing height is unknown, `"<NA>"` is a non-null string, so a shot would come back from a
    shard with a fabricated verdict.
    """
    rec = {
        "on_target_derived": pd.NA,
        "crossing_y_m": np.float64(33.5),
        "n": np.int64(3),
        "ok": np.bool_(True),
        "missing": float("nan"),
    }
    back = json.loads(json.dumps(rec, default=sbmod._json_default))

    assert back["on_target_derived"] is None
    assert pd.isna(back["on_target_derived"])
    assert back["crossing_y_m"] == 33.5
    assert back["n"] == 3
    assert back["ok"] is True
    assert np.isnan(back["missing"]), "a NaN measurement must not become None -- they differ here"

    stringified = json.loads(json.dumps(rec, default=str))
    assert not pd.isna(stringified["on_target_derived"]), "default=str is why this encoder exists"


def test_the_shard_encoder_REFUSES_an_undeclared_type():
    """Fail loud rather than stringify. A silent `str()` is how a value becomes plausible-looking
    and wrong -- the same reason `_settle_votes` records its fallback instead of taking it."""
    with pytest.raises(TypeError, match="no declared shard encoding"):
        json.dumps({"t": pd.Timestamp("2022-01-01")}, default=sbmod._json_default)
