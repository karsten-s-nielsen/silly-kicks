"""TF-58 Task 23 (D3, §8.5): ``validate_team_coordination`` -- the stages, the stored tables, the report and its files.

The report kernels are pinned directly. Thresholds are referenced from ``_coordination_thresholds`` -- an AST guard
proves that the pipeline and its page inline none. The parity test of the pipeline runs the stages.
"""

from __future__ import annotations

import ast
import builtins
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _fake_corpus import make_loaded

import scripts._coordination_reliability as reliability
import scripts._coordination_report as page
import scripts.validate_team_coordination as d
from scripts._coordination_corpus import (
    StoredTables,
    by_provider,
    concat_categorical,
    match_tables,
    split_tables,
    store_tables,
)
from scripts._coordination_hypotheses import evaluate_hypotheses
from scripts._coordination_params_codegen import INTERIM_BASE
from scripts._driver import for_each, read_shards
from scripts.hf_jobs.identity import artifact_identity, compare
from scripts.hf_jobs.registry import DRIVERS
from silly_kicks.coordination import CoordinationParams
from tests.coordination._fixtures import make_coordination_actions, make_coordination_match

pytestmark = [
    pytest.mark.filterwarnings("ignore::silly_kicks.coordination.CoordinationCoverageWarning"),
    pytest.mark.filterwarnings("ignore:vx/vy columns not found"),
]


def test_the_stages_stand_in_the_order_of_the_spec():
    names = [s.name for s in d.PIPELINE.stages]
    assert names == [
        *("cutoffs", "camera", "gap", "signals", "parameters", "occlusion", "derivation"),
        *("metrics", "stoppage", "numerics", "report"),
    ]


def _runs(match: str, n: int, *, hz: float) -> pd.DataFrame:
    return pd.DataFrame({"provider": "skillcorner", "match_id": match, "cutoff_hz": [hz] * n})


def test_the_cutoff_of_a_provider_comes_from_all_its_matches():
    # each match has the same weight: two of three say 2.0. The middle of all 12 runs would say 1.0
    got = d.reduce_cutoffs(
        {
            "skillcorner__1": _runs("1", 10, hz=1.0),
            "skillcorner__2": _runs("2", 1, hz=2.0),
            "skillcorner__3": _runs("3", 1, hz=2.0),
        }
    )
    assert got["cutoff_hz"] == {"skillcorner": 2.0}
    assert d.reduce_cutoffs({}) == {"cutoff_hz": {}, "seen": {}}  # no match at all: signals takes the interim cutoff


# --------------------------------------------------------------------------- the stored tables and the files
def _match(game: int, provider: str):
    frames = make_coordination_match(seconds=120.0, provider="sportec", periods=1, seed=game).assign(game_id=str(game))
    acts = make_coordination_actions(frames, restarts=[(60.0, "tackle")], goals=(36.0,), possession_every_s=12.0)
    acts = acts.assign(game_id=str(game), period_id=1, action_id=np.arange(len(acts)))
    return make_loaded(provider, str(game), frames=frames, actions=acts)


@pytest.fixture(scope="module")
def matches() -> dict[str, pd.DataFrame]:
    params = CoordinationParams.for_provider("sportec")
    refs = [(2, "sportec"), (1, "sportec"), (10, "gradientsports")]
    return {
        f"{p}__{game}": match_tables(_match(game, p), params, n_surrogates=0, include_switch_events=True)
        for game, p in refs
    }


def _plain(table: pd.DataFrame) -> pd.DataFrame:
    """The values alone: a parquet file gives a missing id as NaN, and the ids beside it as floats."""
    return table.astype(object).where(table.notna(), "missing")


def test_the_tables_of_a_match_come_back_as_they_were(matches):
    first, second, third = sorted(matches)
    units = {k: split_tables(matches[k]) for k in sorted(matches)}
    del units[first]["rsi"], units[second]["rsi"], units[third]["rsi"], units[second]["team_sync"]
    stored = StoredTables({k: store_tables(units[k]) for k in reversed(units)})
    assert set(stored) == set(units[first]) and "rsi" not in stored
    for table in stored:
        want = pd.concat([units[k][table] for k in units if table in units[k]], ignore_index=True)
        pd.testing.assert_frame_equal(_plain(stored[table]), _plain(want))
        text = [c for c in want if pd.api.types.infer_dtype(want[c], skipna=True) == "string"]
        assert text and all(list(stored[table][c].cat.categories) == sorted(want[c].dropna().unique()) for c in text)
    owners = by_provider({k: store_tables(units[k]) for k in units})
    assert {p: set(t["pair"]["match_id"]) for p, t in owners.items()} == {
        "gradientsports": {"10"},
        "sportec": {"1", "2"},
    }


def test_a_unit_of_an_item_stage_can_store_them(matches, tmp_path):
    units = {k: store_tables(split_tables(m)) for k, m in matches.items()}
    res = for_each(list(units), key=lambda k: k, work=units.get, shard_root=tmp_path, token_inputs={"pass": "metrics"})
    back = StoredTables(dict(zip(res.shard_keys, read_shards(res), strict=True)))
    pd.testing.assert_frame_equal(back["pair"], StoredTables(units)["pair"])


def test_the_hypotheses_read_stored_tables_as_frames(matches):
    whole = split_tables(concat_categorical(matches[k] for k in sorted(matches)))
    stored = StoredTables({k: store_tables(split_tables(m)) for k, m in matches.items()})
    for read in (evaluate_hypotheses, d.liveness_block):
        assert json.dumps(read(stored), default=str) == json.dumps(read(whole), default=str)


@pytest.fixture(scope="module")
def results() -> dict[str, dict]:
    """The results of the stages for one match."""
    match, params = _match(1, "sportec"), CoordinationParams.for_provider("sportec")
    return {
        "metrics": {"sportec__1": d.metrics_match(match, params, 0)},
        "stoppage": {"sportec__1": d.stoppage_match(match, params)},
        "occlusion": {
            "sportec__1__skillcorner": d.occlusion_match(match, 15.0, params).assign(camera="skillcorner"),
            "sportec__1__gradientsports": pd.DataFrame(),  # a camera with no width: so the store gives its `None`
        },
        "numerics": {"sportec__1": d.numerics_match(match, params, 0)},
    }


@pytest.fixture
def ctx(results, monkeypatch) -> SimpleNamespace:
    monkeypatch.setattr(d, "done_results", lambda ctx, stage: results[stage])
    camera = {"width": {"width_m": None, "share": None, "why": "no match"}, "bars": {}, "measured": {}}
    base = dict(INTERIM_BASE)
    record = {"pooled": base, "providers": {"sportec": base}, "cameras": {"skillcorner": camera}}
    return SimpleNamespace(
        params={"corpus_visibility": "sc_extended", "n_surrogates": 0, "n_boot": 10, "n_draws": 5},
        upstream={"derivation": record}.__getitem__,
    )


def test_the_report_gives_each_file_by_name(ctx, results, monkeypatch):
    interval, draws = reliability._bootstrap_ci, set()
    monkeypatch.setattr(reliability, "_bootstrap_ci", lambda *args: (draws.add(args[-1]), interval(*args))[1])
    files = d._report("only", ctx).files
    assert draws == {5}  # the 400 of a run take 2 minutes
    tables = {"derivation.json", "metrics.json", "numerics_noflip.json"}
    assert set(files) == {*tables, "report.md", "camera_error.md"}
    derivation, metrics, numerics = (json.loads(files[name]) for name in sorted(tables))
    assert derivation["pooled"] == json.loads(json.dumps(INTERIM_BASE))
    for report in (derivation, metrics, numerics):
        assert report["corpus_visibility"] == "sc_extended"  # ADR-038: the parameter
        assert report["population"] == {name: {"sportec": 1} for name in results}
        assert report["input_contract"] == d.input_contract(0, 10, 5)
        assert (report["input_contract"]["n_boot"], report["input_contract"]["n_draws"]) == (10, 5)
        assert {"run_commit", "run_tree_dirty", "run_tree_state"} <= set(report)
    assert set(metrics["hypotheses"]) == {"H1", "H2", "H3", "H4", "H5", "H6", "H7"}
    assert metrics["stoppage_leg"]["interval_agreement"]["n_matches"] == 1
    assert set(metrics["stoppage_leg"]["metric_by_split_mode"]) and metrics["occlusion"]
    assert numerics["no_flip"] is True and numerics["n_matches"] == 1
    assert "stage_timing" not in metrics  # the store keeps the time of each unit
    assert metrics["halves_with_a_value"] == {"sportec": {"halves": 1, "matches": 1}}
    assert "They rest on 1 halves of 1 matches of sportec." in files["report.md"].decode()
    assert "## skillcorner: no camera test" in files["camera_error.md"].decode()


def test_a_match_counts_only_where_a_unit_gave_rows(tmp_path):
    empty = dict.fromkeys(["idsse__1__skillcorner", "idsse__1__gradientsports", "idsse__2__skillcorner"])
    units = empty | {"idsse__2__gradientsports": pd.DataFrame({"match_id": ["2"]})}
    res = for_each(list(units), key=str, work=units.get, shard_root=tmp_path, token_inputs={"pass": "occlusion"})
    assert d._population(dict(zip(res.shard_keys, read_shards(res), strict=True))) == {"idsse": 1}


def test_a_later_run_with_the_same_numbers_gives_the_same_files(ctx, monkeypatch, tmp_path):
    """``adopt`` compares a run with the committed files (``_rebaseline``). So no file may hold the commit outside
    of the provenance, and none may be made from the files that it replaces."""
    opened, real, real_path = [], io.open, Path.open
    for module in (io, builtins):
        monkeypatch.setattr(module, "open", lambda file, *a, **k: (opened.append(str(file)), real(file, *a, **k))[1])
    # pathlib of Python 3.10 keeps its own reference to io.open
    monkeypatch.setattr(Path, "open", lambda path, *a, **k: (opened.append(str(path)), real_path(path, *a, **k))[1])
    for run, commit in (("first", "a" * 40), ("later", "b" * 40)):
        prov = {"commit": commit, "dirty": False, "tree_state": "clean"}
        monkeypatch.setattr(d, "git_provenance", lambda prov=prov: prov)
        (tmp_path / run).mkdir()
        for name, data in d._report("only", ctx).files.items():
            (tmp_path / run / name).write_bytes(data)
    assert opened and not [f for f in opened if "tf58_team_coordination" in f]
    spec = DRIVERS["validate_team_coordination"]
    reports = tuple(name for name in spec.outputs if name.endswith(".json"))
    old, new = (artifact_identity(tmp_path / run, json_files=reports) for run in ("first", "later"))
    assert {name for part in old.values() for name in part} == set(spec.outputs) and len(spec.outputs) == 5
    assert (tmp_path / "first" / "metrics.json").read_bytes() != (tmp_path / "later" / "metrics.json").read_bytes()
    assert compare(old, new, same_commit=False) == []


def test_the_stages_after_the_derivation_read_its_parameters(monkeypatch):
    """They compute with the parameters of this run, and not with those that the package holds."""
    seen = {}
    record = {"pooled": dict(INTERIM_BASE), "providers": {"sportec": {"butterworth_cutoff_hz": 0.55}}}
    ctx = SimpleNamespace(params={"n_surrogates": 0}, upstream={"derivation": record}.__getitem__)
    for name in ("metrics", "stoppage", "numerics"):
        monkeypatch.setattr(d, f"{name}_match", lambda loaded, params, *_draws, name=name: seen.update({name: params}))
        getattr(d, f"_{name}")(SimpleNamespace(provider="sportec"), ctx)
        assert seen[name].butterworth_cutoff_hz == 0.55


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


def test_each_study_with_a_truth_runs_on_the_providers_that_have_one():
    from scripts._coordination_corpus import TF58_PROVIDERS
    from scripts._coordination_derivation import OCCLUSION_PROVIDERS
    from silly_kicks.coordination._windows import resolve_stoppages
    from silly_kicks.tracking import DETECTION_AWARE_PROVIDERS
    from tests.coordination._fixtures import make_coordination_match

    frames = make_coordination_match(seconds=5.0, hz=10.0, periods=1)
    for provider in TF58_PROVIDERS:
        try:
            resolve_stoppages(frames, actions=None, provider=provider, max_stoppage_s=25.0, mode="ball_state")
        except ValueError:
            assert provider not in d.STOPPAGE_PROVIDERS
        else:
            assert provider in d.STOPPAGE_PROVIDERS
    assert OCCLUSION_PROVIDERS and not set(OCCLUSION_PROVIDERS) & DETECTION_AWARE_PROVIDERS


def test_stoppage_interval_agreement_empty_is_nan_not_crash():
    ag = d.stoppage_interval_agreement({}, {})
    assert np.isnan(ag["precision"]) and np.isnan(ag["recall"]) and ag["n_event"] == 0


# --------------------------------------------------------------------------- liveness (real-data)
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


def _report_of(spectral: pd.DataFrame) -> dict:
    return d.build_report({"spectral": spectral}, {"skillcorner": {"spectral": spectral}}, {}, pd.DataFrame())


def test_failed_hypothesis_recorded_not_dropped():
    report = _report_of(_failing_spectral_metrics_df())
    assert set(report["hypotheses"]) == {"H1", "H2", "H3", "H4", "H5", "H6", "H7"}
    assert report["hypotheses"]["H4"]["pass"] is False  # a real failure, present -- not dropped
    assert report["gated_pass"] is False


def test_build_report_emits_the_per_construct_section_not_the_old_per_family_blocks():
    # A-09: reliability/poolability/coverage are now the per-construct `constructs` list + honesty + summary.
    report = _report_of(_failing_spectral_metrics_df())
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
    assert not [key for key in report if key.startswith("d2_")]  # the old tuning study is gone
    assert report["schema_version"] == "tf58-metrics-3"
    for stale in ("reliability", "poolability", "coverage_stratification"):
        assert stale not in report


@pytest.mark.repo_guard
def test_driver_inlines_no_hypothesis_threshold_literal():
    """Plan Task 23: the pipeline and its page have NO numeric literal equal to a threshold constant -- every threshold
    is referenced via ``thr.<NAME>`` (TF58-IMPL-08: guard ints too, not only floats).

    A FLOAT literal equal to any threshold is flagged. An INT literal is flagged only at a non-trivial magnitude
    (``|v| >= 2``): ``0``/``1`` are universal structural constants (array indices, counts) and the sole threshold
    colliding with them (``1.0``) is still caught in its float form -- so an inlined ``25``/``30``/``95``/``10`` is
    caught while ``interval[1]`` is not a false positive.
    """
    import scripts._coordination_thresholds as thr

    threshold_values = {float(v) for v in vars(thr).values() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    guarded_ints = {v for v in threshold_values if v == int(v) and abs(v) >= 2}
    sources = [Path(str(module.__file__)).read_text(encoding="utf-8") for module in (d, page)]
    offenders = []
    for node in (node for source in sources for node in ast.walk(ast.parse(source))):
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


def test_input_contract_is_declared():
    ic = d.input_contract()
    assert ic["driver"] == "validate_team_coordination" and len(ic["digest"]) == 64
    assert ic["percentile_thresholds"] == [0.025, 0.05, 0.5, 0.95, 0.975]  # the no-flip gate is one of its parts
