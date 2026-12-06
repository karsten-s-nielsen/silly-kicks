"""TF-58 Task 23 (D3, §8.5): ``validate_team_coordination`` -- pure reduce kernels + driver wiring.

The pipeline (refit 4.144.0: an ADR-128 pipeline over the staged tracking corpus) runs on the coordination toy with
the family tables faked; the report kernels are pinned directly.
Thresholds are referenced from ``_coordination_thresholds`` -- an AST guard proves the driver inlines none.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import validate_team_coordination as d

_CLEAN = {"commit": "0" * 40, "dirty": False, "tree_state": "clean"}


def _args(tmp_path, **over):
    base = dict(
        out=str(tmp_path),
        providers=("sportec",),
        match_ids_json=None,
        max_matches=None,
        cache_dir=None,
        token=None,
        allow_dirty=True,
        list_matches=False,
        corpus_json=None,
        derivation=None,
        calibration=None,
        in_package_params=True,
    )
    base.update(over)
    return SimpleNamespace(**base)


# --------------------------------------------------------------------------- stoppage interval agreement (D20)
def test_stoppage_interval_agreement_precision_recall_iou():
    # ball_state truth: two dead spans; events: one exact hit, one miss (no overlap), so precision 1/2, recall 1/2.
    key = ("g", 1)
    ball_state: dict[tuple[object, object], np.ndarray] = {key: np.array([[10.0, 40.0], [100.0, 140.0]])}
    events: dict[tuple[object, object], np.ndarray] = {key: np.array([[12.0, 38.0], [200.0, 230.0]])}
    ag = d.stoppage_interval_agreement(events, ball_state)
    assert ag["n_event"] == 2 and ag["n_ball_state"] == 2
    assert ag["precision"] == 0.5  # one of two event intervals overlaps a ball-state interval
    assert ag["recall"] == 0.5  # one of two ball-state intervals is recalled
    assert 0.0 < ag["mean_iou"] <= 1.0  # the single matched pair has a real IoU


def test_stoppage_interval_agreement_empty_is_nan_not_crash():
    ag = d.stoppage_interval_agreement({}, {})
    assert np.isnan(ag["precision"]) and np.isnan(ag["recall"]) and ag["n_event"] == 0


# --------------------------------------------------------------------------- liveness (real-data)
def test_liveness_block_reads_a_nullable_integer_column_holding_na():
    """A metric column of the table can be ``Int64`` with ``<NA>``; the read holds at the pandas floor (2.1.1
    raises on ``.to_numpy(dtype=float64)`` without ``na_value``)."""
    rows = [
        {
            "table": "spectral",
            "game_id": "g",
            "period_id": 1,
            "window_kind": "period",
            "window_id": i,
            "team_id": "A",
            "signal": "centroid_x",
            "coord_median_freq_cpm": 0.4,
            "coord_duration_s": 90.0 + i,
        }
        for i in range(3)
    ]
    tables = d.split_tables(pd.DataFrame(rows))
    tables["spectral"]["coord_duration_s"] = pd.array([90, None, 92], dtype="Int64")
    live = d.liveness_block(tables)
    assert live["columns"]["spectral.coord_duration_s"] == {"live": True, "n_finite": 2, "n_unique": 2}


def test_liveness_block_flags_a_dead_column():
    rows = []
    for i in range(4):
        rows.append(
            {
                "table": "spectral",
                "game_id": "g",
                "period_id": 1,
                "window_kind": "period",
                "window_id": i,
                "team_id": "A",
                "signal": "centroid_x",
                "coord_median_freq_cpm": 0.4 + 0.01 * i,  # live: varies
                "coord_duration_s": 90.0,  # dead: constant
            }
        )
    live = d.liveness_block(d.split_tables(pd.DataFrame(rows)))
    assert live["columns"]["spectral.coord_median_freq_cpm"]["live"] is True
    assert live["columns"]["spectral.coord_duration_s"]["live"] is False
    assert live["columns"]["spectral.coord_duration_s"]["reason"] == "constant"
    assert "spectral.coord_duration_s" in live["dead"]
    assert "reason" not in live["columns"]["spectral.coord_median_freq_cpm"]  # a live column carries no finding


# --------------------------------------------------------------------------- hypotheses: recorded, not dropped
def _failing_spectral_metrics_df():
    # median frequency ABOVE the ceiling in every half -> H4 fails (below_share 0 < H4_BELOW_CEIL_SHARE).
    rows = []
    for t in range(3):
        for period in (1, 2):
            rows.append(
                {
                    "provider": "skillcorner",
                    "table": "spectral",
                    "game_id": f"g{t}",
                    "period_id": period,
                    "window_kind": "period",
                    "window_id": 0,
                    "team_id": f"T{t}",
                    "signal": "centroid_x",
                    "coord_median_freq_cpm": 5.0,  # far above the 1 cpm ceiling
                }
            )
    return pd.DataFrame(rows)


def test_failed_hypothesis_recorded_not_dropped():
    report = d.build_report(_failing_spectral_metrics_df(), pd.DataFrame(), pd.DataFrame(), _CLEAN)
    assert set(report["hypotheses"]) == {"H1", "H2", "H3", "H4", "H5", "H6", "H7"}
    assert report["hypotheses"]["H4"]["pass"] is False  # a real failure, present -- not dropped
    assert report["gated_pass"] is False


def test_build_report_emits_the_per_construct_section_not_the_old_per_family_blocks():
    # A-09: reliability/poolability/coverage are now the per-construct `constructs` list + honesty + summary.
    report = d.build_report(_failing_spectral_metrics_df(), pd.DataFrame(), pd.DataFrame(), _CLEAN)
    assert report["schema_version"] == d._METRICS_SCHEMA_VERSION
    assert isinstance(report["constructs"], list)
    assert {c["column"] for c in report["constructs"]} == {"coord_median_freq_cpm"}  # the one scored spectral metric
    for c in report["constructs"]:
        assert set(c) >= {
            "column",
            "construct_key",
            "unit",
            "kind",
            "reliability",
            "diagnostics",
            "split_mode",
            "deciles",
            "poolability",
            "provider",
        }
    assert report["honesty"] and len(report["honesty"]) == 2
    assert "coord_median_freq_cpm" in report["column_summary"]
    assert "run_tree_hash" in report  # A-55
    assert "d2_gate_population" in report  # A-35
    for stale in ("reliability", "poolability", "coverage_stratification"):
        assert stale not in report


# --------------------------------------------------------------------------- stage timing (§7.15 cost model)
def test_stage_timing_summarises_the_combined_passes():
    # `n_attempted` counts work done (a resumed skip did none); `compute` is the R8 per-stage compute counter.
    timings = d._stage_timing({"metrics": {"stage_seconds": {"corpus": 90.0, "compute": 60.0}, "n_attempted": 3}})
    assert timings["metrics"]["n_matches"] == 3
    assert timings["metrics"]["seconds_per_match"] == 30.0  # incl. load/download
    assert timings["metrics"]["compute_seconds_per_match"] == 20.0  # the §7.15 budget comparand
    assert "stoppage" not in timings


# --------------------------------------------------------------------------- params: the artifact handoff (M-5)
def test_params_resolver_requires_the_artifacts_unless_told_otherwise(tmp_path):
    with pytest.raises(SystemExit, match="--derivation"):
        d.params_resolver(_args(tmp_path, in_package_params=False))
    params_for, src = d.params_resolver(_args(tmp_path))  # the dev opt-out says so
    assert src == {"params_source": "in_package"} and params_for("sportec") == d.CoordinationParams.for_provider(
        "sportec"
    )


def test_params_resolver_reads_the_artifact_pair_and_records_their_digests(tmp_path):
    import _coordination_params_codegen as cg

    derivation = {"pooled": {**dict(cg.INTERIM_BASE), "welch_segment_s": 120.0}, "providers": {}}
    calibration = {"confirmation": {"gate_cleared": False}, "moved_multipliers": {}}
    (tmp_path / "derivation.json").write_text(json.dumps(derivation), encoding="utf-8")
    (tmp_path / "calibration.json").write_text(json.dumps(calibration), encoding="utf-8")
    args = _args(
        tmp_path,
        in_package_params=False,
        derivation=str(tmp_path / "derivation.json"),
        calibration=str(tmp_path / "calibration.json"),
    )
    params_for, src = d.params_resolver(args)
    assert params_for("sportec").welch_segment_s == 120.0  # the artifact's value, not the committed module's
    assert src["params_source"] == "artifacts" and len(src["derivation_sha256"]) == 64


# --------------------------------------------------------------------------- reduce: every hypothesis + AST guard
def test_driver_inlines_no_hypothesis_threshold_literal():
    """Plan Task 23: the driver has NO numeric literal equal to a threshold constant -- every threshold is
    referenced via ``thr.<NAME>`` (TF58-IMPL-08: guard ints too, not only floats).

    A FLOAT literal equal to any threshold is flagged. An INT literal is flagged only at a non-trivial magnitude
    (``|v| >= 2``): ``0``/``1`` are universal structural constants (array indices, counts) and the sole threshold
    colliding with them (``1.0``) is still caught in its float form -- so an inlined ``25``/``30``/``95``/``10`` is
    caught while ``interval[1]`` is not a false positive.
    """
    import scripts._coordination_thresholds as thr

    threshold_values = {float(v) for v in vars(thr).values() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    guarded_ints = {v for v in threshold_values if v == int(v) and abs(v) >= 2}
    source = Path(d.__file__).read_text(encoding="utf-8")
    offenders = []
    for node in ast.walk(ast.parse(source)):
        if not (
            isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
        ):
            continue
        val = float(node.value)
        if isinstance(node.value, float) and val in threshold_values:
            offenders.append(node.value)
        elif isinstance(node.value, int) and val in guarded_ints:
            offenders.append(node.value)
    assert offenders == [], f"driver inlines threshold literal(s): {offenders}"


# --------------------------------------------------------------------------- calibrated occlusion width
# --------------------------------------------------------------------------- corpus wiring (resume + dirty + IC)


# --------------------------------------------------------------------------- the pipeline (refit 4.144.0)
def _team_data(tmp_path, monkeypatch, *, derivation=None) -> Path:
    """The coordination toy (``toycoord``) and, unless ``derivation`` is False, D1's derivation.json declared as a
    campaign input (``{"occlusion": {"width_m": 40.0}}`` by default)."""
    import hashlib

    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV
    from scripts._toy_corpora import _coordination_toy

    data = _coordination_toy(tmp_path / "data")
    if derivation is not False:
        run = data / "_campaign" / "d1"
        run.mkdir(parents=True)
        f = run / "derivation.json"
        f.write_text(json.dumps(derivation or {"occlusion": {"width_m": 40.0}}), encoding="utf-8")
        decl = [{"root": str(data / "_campaign"), "run_key": "d1", "path": "derivation.json",
                 "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}]  # fmt: skip
        monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    return data


def _run_team(tmp_path, monkeypatch, data, *extra, occlusion=None):
    """The pipeline with the family tables faked (one spectral table per match) and the occlusion leg faked."""
    from tests.scripts._stage_harness import export, run_in_process

    def tables(loaded, params, **kw):  # the real tables lead with (provider, match_id): LEAD_COLUMNS
        mid = str(loaded.match_id)
        return _failing_spectral_metrics_df().assign(provider=loaded.provider, match_id=mid, game_id=mid)

    monkeypatch.setattr(d, "match_tables", tables)
    monkeypatch.setattr(d, "occlusion_metrics", occlusion or (lambda loaded, width_m, params=None: pd.DataFrame()))
    # the corpus label the launcher computes (owner ruling 74): the job stamps whatever it is given
    args = ["--dataset", "toycoord", "--corpus-visibility", "public", *extra]
    ctx = run_in_process(d.PIPELINE, args, store=tmp_path / "s", data_root=data)
    out = export(ctx, tmp_path / "out")
    return json.loads((out / "metrics.json").read_text(encoding="utf-8")), out


def test_the_pipeline_writes_metrics_and_report(tmp_path, monkeypatch):
    data = _team_data(tmp_path, monkeypatch)
    report, out = _run_team(tmp_path, monkeypatch, data, "--in-package-params")
    assert set(report["hypotheses"]) == {"H1", "H2", "H3", "H4", "H5", "H6", "H7"}
    assert report["corpus_visibility"] == "public"  # ADR-038: the launcher's label, stamped (owner ruling 74)
    assert set(report["stage_timing"]) == {"metrics", "stoppage", "occlusion"}
    assert report["stage_timing"]["metrics"]["n_matches"] == 3  # every TF-58 provider's toy match
    assert report["population"]["stoppage"]["n_attempted"] == 2  # Gradient Sports + IDSSE only
    assert report["population"]["occlusion"]["consistent"]["width_m"] == 40.0
    assert report["input_contract"]["driver"] == "validate_team_coordination"
    assert (out / "report.md").is_file()


def test_the_occlusion_stage_computes_at_the_declared_width_with_the_final_params(tmp_path, monkeypatch):
    data = _team_data(tmp_path, monkeypatch, derivation={"occlusion": {"width_m": 37.5}})
    seen = []

    def occ(loaded, width_m, params=None):
        seen.append((loaded.provider, width_m, params == d.CoordinationParams.for_provider(loaded.provider)))
        return pd.DataFrame()

    _run_team(tmp_path, monkeypatch, data, "--in-package-params", occlusion=occ)
    assert sorted(seen) == [("idsse", 37.5, True)]  # owner ruling 54: the fully observed providers only


def test_a_run_without_the_declared_derivation_is_refused(tmp_path, monkeypatch):
    data = _team_data(tmp_path, monkeypatch, derivation=False)
    with pytest.raises(SystemExit, match=r"derivation\.json"):
        _run_team(tmp_path, monkeypatch, data, "--in-package-params")


def test_a_derivation_without_the_width_is_refused(tmp_path, monkeypatch):
    data = _team_data(tmp_path, monkeypatch, derivation={"pooled": {}})
    with pytest.raises(SystemExit, match=r"occlusion\.width_m"):
        _run_team(tmp_path, monkeypatch, data, "--in-package-params")


def test_the_report_records_the_run_tree_hash(tmp_path, monkeypatch):
    data = _team_data(tmp_path, monkeypatch)
    monkeypatch.setattr("scripts._provenance.git_tree_hash", lambda: "deadbeef" * 5)
    report, _out = _run_team(tmp_path, monkeypatch, data, "--in-package-params")
    assert report["run_tree_hash"] == "deadbeef" * 5


def test_the_report_reads_the_stoppage_leg_alone_and_first(tmp_path, monkeypatch):
    """Spec 4.4: no step holds a grain it does not read. The report reads the stoppage units once, the columns the
    stoppage leg declares, and that frame is gone before the hypotheses read a metric table. (The full-corpus run
    decoded the whole stoppage frame, 71 units, and held it through every later step: 12.6 GB at that read, 17.4 GB
    at the unit's peak, measured.)"""
    import gc
    import weakref

    from scripts import _coordination_projection as cp

    reads, held = [], []
    read_frame, hypotheses = cp.read_frame, d.evaluate_hypotheses

    def spy_read(blobs, columns=None, rows=None):
        out = read_frame(blobs, columns, rows)
        reads.append((None if columns is None else tuple(columns), weakref.ref(out)))
        return out

    def spy_hypotheses(tables):
        gc.collect()
        held.extend(columns for columns, frame in reads if frame() is not None)
        return hypotheses(tables)

    monkeypatch.setattr(cp, "read_frame", spy_read)
    monkeypatch.setattr(d, "evaluate_hypotheses", spy_hypotheses)
    report, _out = _run_team(tmp_path, monkeypatch, _team_data(tmp_path, monkeypatch), "--in-package-params")
    assert report["stoppage_leg"]["metric_by_split_mode"]  # the precondition: the leg read rows
    assert held == []  # no frame a long-frame read gave is alive when the hypotheses start
    assert all(columns is not None for columns, _frame in reads)  # no read of every column
    assert [columns for columns, _frame in reads].count(cp.PROJECTIONS["stoppage_leg"]["stoppage"][1]) == 1


# --------------------------------------------------------------------------- owner ruling 31 (2026-11-23): D3 stoppage
def _stoppage_loaded(provider: str):
    from scripts._toy_coordination import make_coordination_actions, make_coordination_match

    frames = make_coordination_match(seconds=60.0, provider=provider, dead_intervals=((20.0, 26.0),))
    return SimpleNamespace(provider=provider, match_id="m1", frames=frames, actions=make_coordination_actions(frames))


def _one_table(loaded, params, **kw):
    return pd.DataFrame({"provider": [loaded.provider], "match_id": [str(loaded.match_id)], "table": ["spectral"]})


def test_a_provider_without_an_observed_dead_ball_runs_only_the_split_modes(monkeypatch):
    """Gradient Sports has no dead-ball record (ADR-130): its ball_state would be its events in another form, so it
    runs the events and none modes and gets NO agreement row (events against events would agree with itself)."""
    monkeypatch.setattr(d, "match_tables", _one_table)
    out = d.stoppage_match(_stoppage_loaded("gradientsports"))
    assert set(out["stoppage_mode"]) == {"events", "none"}
    assert "stoppage_agreement" not in set(out["table"])


def test_an_observed_dead_ball_provider_runs_every_mode_and_the_agreement(monkeypatch):
    monkeypatch.setattr(d, "match_tables", _one_table)
    out = d.stoppage_match(_stoppage_loaded("idsse"))
    assert set(out["stoppage_mode"]) == {"ball_state", "events", "none", "n/a"}
    assert (out["table"] == "stoppage_agreement").sum() == 1


def test_the_stoppage_leg_says_which_providers_the_agreement_covers():
    rows = pd.DataFrame(
        [
            {"provider": "idsse", "match_id": "m1", "table": "stoppage_agreement", "stoppage_mode": "n/a",
             "precision": 1.0, "recall": 1.0, "iou": 1.0},
            {"provider": "gradientsports", "match_id": "m2", "table": "spectral", "stoppage_mode": "events"},
        ]
    )  # fmt: skip
    scope = d.stoppage_leg(rows)["agreement_scope"]
    assert scope["providers"] == ["idsse"] and scope["without_agreement"] == ["gradientsports"]
    assert "ADR-130" in scope["note"]


def test_the_split_mode_spread_compares_the_modes_on_one_population():
    """Only an observed dead-ball provider runs ball_state, so the spread over the three modes is taken on the
    providers that ran all three: Gradient Sports' events/none values must not move it. Each mode's mean keeps every
    match that ran it, with the match counts beside it."""
    col = "coord_median_freq_cpm"
    rows = pd.DataFrame(
        [
            {"provider": "idsse", "match_id": "1", "table": "spectral", "stoppage_mode": "ball_state", col: 2.0},
            {"provider": "idsse", "match_id": "1", "table": "spectral", "stoppage_mode": "events", col: 3.0},
            {"provider": "idsse", "match_id": "1", "table": "spectral", "stoppage_mode": "none", col: 4.0},
            {"provider": "gradientsports", "match_id": "2", "table": "spectral", "stoppage_mode": "events", col: 9.0},
            {"provider": "gradientsports", "match_id": "2", "table": "spectral", "stoppage_mode": "none", col: 9.0},
        ]
    )
    spectral = d.stoppage_leg(rows)["metric_by_split_mode"]["spectral"]
    assert spectral["ball_state"] == 2.0 and spectral["events"] == 6.0 and spectral["none"] == 6.5
    assert spectral["n_matches_by_mode"] == {"ball_state": 1, "events": 2, "none": 2}
    assert spectral["spread"] == 2.0  # idsse only: 4.0 - 2.0 (with Gradient Sports mixed in it would be 4.5)
    assert spectral["spread_population"] == ["idsse"]
