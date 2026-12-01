"""ADR-111: ``validate_coordination_numerics`` -- the corpus no-flip gate for the coordination numerics.

``compare_numerics`` is pinned on hand-built frames (every violation class is detected, every clean column reports its
max |delta|); ``numerics_match`` runs BOTH real legs on a synthetic match; the pipeline (refit 4.144.0: an ADR-128
pipeline over the staged tracking corpus) writes the aggregate-only verdict with its input contract.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import validate_coordination_numerics as d

from silly_kicks.coordination._compute import REFERENCE_NUMERICS_ENV
from tests.coordination._fixtures import make_coordination_actions, make_coordination_match

pytestmark = pytest.mark.filterwarnings("ignore:vx/vy columns not found")
_CLEAN = {"commit": "0" * 40, "dirty": False, "tree_state": "clean"}


def _long(values, tokens, percentiles, keys=("a", "b", "c")):
    """A melted two-table frame shaped like ``match_tables``' output (lead columns + the union of table columns)."""
    return pd.DataFrame(
        {
            "provider": "sportec",
            "match_id": "m1",
            "variant": "base",
            "table": ["cluster_team"] * 3 + ["rsi"],
            "team_id": [*keys, pd.NA],
            "coord_rho_group_mean_surrogate_mean": [*values, np.nan],
            "coord_rho_group_mean_percentile": [*percentiles, np.nan],
            "coord_cluster_surrogate_source": [*tokens, pd.NA],
            "coord_rsi_mean_m": [np.nan, np.nan, np.nan, 3.0],
        }
    )


_BASE = ([0.40, 0.50, np.nan], ["computed", "computed", "segment_too_short"], [0.96, 0.30, np.nan])


def _entry(agg, column):
    return agg[agg["column"] == column].iloc[0]


def test_compare_numerics_clean_legs_report_only_deviations():
    agg = d.compare_numerics(_long(*_BASE), _long([0.40 + 1e-15, 0.50, np.nan], _BASE[1], _BASE[2]))
    assert int(agg[["source_flips", "nan_changes", "pct_changed", "crossings"]].to_numpy().sum()) == 0
    assert _entry(agg, "coord_rho_group_mean_surrogate_mean")["max_abs_dev"] == pytest.approx(1e-15, rel=0.2)
    assert set(agg["table"]) == {"cluster_team", "rsi"}  # each table's own columns only
    assert "coord_rsi_mean_m" not in set(agg.loc[agg["table"] == "cluster_team", "column"])
    report = d.reduce_numerics(agg.assign(provider="sportec", match_id="m1"))
    assert report["no_flip"] is True and report["n_matches"] == 1


def test_compare_numerics_excludes_nan_nan_cells_from_n_compared():
    # A-55: n counts every table row; n_compared counts only cells finite in at least one leg, so a NaN-NaN cell of the
    # melted union is not a comparison. The surrogate-mean column has one such row in the cluster_team slice.
    agg = d.compare_numerics(_long(*_BASE), _long(*_BASE))
    e = _entry(agg, "coord_rho_group_mean_surrogate_mean")
    assert e["n"] == 3 and e["n_compared"] == 2  # the NaN-in-both row is not compared
    s = _entry(agg, "coord_cluster_surrogate_source")
    assert s["n"] == s["n_compared"] == 3  # a source/token column compares every row
    report = d.reduce_numerics(agg.assign(provider="sportec", match_id="m1"))
    assert report["n_cells_total"] > report["n_values_compared"]  # the dropped NaN-NaN cells show in the totals


def test_compare_numerics_counts_a_source_token_flip():
    tokens = ["computed", "segment_too_short", "segment_too_short"]
    agg = d.compare_numerics(_long(*_BASE), _long(_BASE[0], tokens, _BASE[2]))
    assert _entry(agg, "coord_cluster_surrogate_source")["source_flips"] == 1
    assert d.reduce_numerics(agg.assign(provider="sportec", match_id="m1"))["no_flip"] is False


def test_compare_numerics_counts_percentile_moves_and_threshold_crossings():
    # 0.96 -> 0.94 crosses 0.95; 0.30 -> 0.31 moves without crossing any threshold.
    agg = d.compare_numerics(_long(*_BASE), _long(_BASE[0], _BASE[1], [0.94, 0.31, np.nan]))
    pct = _entry(agg, "coord_rho_group_mean_percentile")
    assert pct["pct_changed"] == 2 and pct["crossings"] == 1
    report = d.reduce_numerics(agg.assign(provider="sportec", match_id="m1"))
    assert report["no_flip"] is False and report["percentile_threshold_crossings"] == 1


def test_compare_numerics_counts_a_nan_pattern_change():
    agg = d.compare_numerics(_long(*_BASE), _long([0.40, np.nan, np.nan], _BASE[1], _BASE[2]))
    assert _entry(agg, "coord_rho_group_mean_surrogate_mean")["nan_changes"] == 1
    assert d.reduce_numerics(agg.assign(provider="sportec", match_id="m1"))["no_flip"] is False


def test_compare_numerics_refuses_legs_describing_different_rows():
    with pytest.raises(ValueError, match="different rows"):
        d.compare_numerics(_long(*_BASE), _long(*_BASE, keys=("a", "b", "z")))
    with pytest.raises(ValueError, match="reference rows"):
        d.compare_numerics(_long(*_BASE), _long(*_BASE).iloc[1:])


def test_reduce_without_matches_is_not_a_pass():
    empty = pd.DataFrame(columns=["provider", "match_id", *d._AGG_COLUMNS])
    assert d.reduce_numerics(empty)["no_flip"] is False


def test_reference_numerics_context_restores_the_environment(monkeypatch):
    monkeypatch.delenv(REFERENCE_NUMERICS_ENV, raising=False)
    with d.reference_numerics():
        import os

        assert os.environ[REFERENCE_NUMERICS_ENV] == "1"
    assert REFERENCE_NUMERICS_ENV not in __import__("os").environ


def _synthetic_loaded():
    frames = make_coordination_match(seconds=450.0, provider="sportec")
    return SimpleNamespace(provider="sportec", match_id="m1", frames=frames, actions=make_coordination_actions(frames))


def test_numerics_match_runs_both_legs_and_finds_no_flip(monkeypatch):
    # Both REAL legs on a synthetic match: non-vacuous (surrogate percentiles were compared) and clean.
    monkeypatch.setattr(d, "D3_N_SURROGATES", 19)
    timer = d.StageTimer()
    agg = d.numerics_match(_synthetic_loaded(), timer=timer)
    assert {"reference", "production"} <= set(timer.as_dict())
    pct = agg[agg["column"].str.endswith("_percentile")]
    assert int(pct["n"].sum()) > 0
    report = d.reduce_numerics(agg)
    assert report["no_flip"] is True, report
    print("synthetic no-flip max |delta| by column:", agg.groupby("column")["max_abs_dev"].max().to_dict())


def test_input_contract_is_declared():
    ic = d.input_contract()
    assert ic["driver"] == "validate_coordination_numerics" and len(ic["digest"]) == 64
    assert ic["percentile_thresholds"] == list(d.PERCENTILE_THRESHOLDS)


# --------------------------------------------------------------------------- the shipped params
def _artifacts(tmp_path, cutoff=0.55):
    from scripts._coordination_params_codegen import INTERIM_BASE

    derivation = tmp_path / "derivation.json"
    derivation.write_text(
        json.dumps({"pooled": {**INTERIM_BASE, "butterworth_cutoff_hz": cutoff}, "providers": {}}), encoding="utf-8"
    )
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"confirmation": {"gate_cleared": False}}), encoding="utf-8")
    return derivation, calibration


# --------------------------------------------------------------------------- the pipeline (refit 4.144.0)
def _staged(tmp_path, *, matches=("m1",), excluded=()) -> Path:
    """A staged corpus ``tc`` of synthetic coordination matches (Sportec) with the staging's exclusion table."""
    from scripts._toy_coordination import make_coordination_actions, make_coordination_match
    from scripts._toy_corpora import stage_match

    tc = tmp_path / "data" / "tc"
    for i, m in enumerate(matches):
        frames = make_coordination_match(seconds=60.0, provider="sportec").assign(game_id=100 + i)
        stage_match(tc, "sportec", m, frames, make_coordination_actions(frames), 1)
    exclusions = {f"sportec__{m}": {"reason": "S1 geometry gate", "details": {}} for m in excluded}
    (tc / "exclusions.json").write_text(json.dumps(exclusions), encoding="utf-8")
    return tmp_path / "data"


def _run(tmp_path, monkeypatch, *extra, tables=None):
    """The pipeline over the staged corpus (``match_tables`` faked unless ``tables`` is None-overridden); returns the
    verdict."""
    from tests.scripts._stage_harness import export, run_in_process

    monkeypatch.setattr(
        d, "match_tables", tables or (lambda loaded, params, **kw: _long(*_BASE).assign(match_id=loaded.match_id))
    )
    # the corpus label the launcher computes (owner ruling 74): the job stamps whatever it is given
    label = ["--corpus-visibility", "public"]
    params = ["--dataset", "tc", "--providers", "sportec", *label, *extra]
    ctx = run_in_process(d.PIPELINE, params, store=tmp_path / "s", data_root=tmp_path / "data")
    return json.loads((export(ctx, tmp_path / "out") / "numerics_noflip.json").read_text(encoding="utf-8"))


def test_the_pipeline_writes_the_aggregate_verdict(tmp_path, monkeypatch):
    _staged(tmp_path)
    calls = []

    def fake_match_tables(loaded, params, **kw):
        calls.append(__import__("os").environ.get(REFERENCE_NUMERICS_ENV))
        return _long(*_BASE)

    report = _run(tmp_path, monkeypatch, "--in-package-params", tables=fake_match_tables)
    assert calls == ["1", None]  # the reference leg under the switch, production without it
    assert report["no_flip"] is True and report["n_matches"] == 1
    assert report["corpus_visibility"] == "public"  # ADR-038: the launcher's label, stamped (owner ruling 74)
    assert {"reference", "production"} <= set(report["stage_seconds"])
    assert report["input_contract"]["driver"] == "validate_coordination_numerics"
    assert all(set(row) >= {"table", "column", "n"} for row in report["by_column"])  # aggregates only, no match rows


def test_an_undeclared_staged_exclusion_is_refused(tmp_path, monkeypatch):
    # a PASS over a corpus with an UNDECLARED excluded match is a silent subset -> refuse.
    _staged(tmp_path, excluded=("m2",))
    with pytest.raises(SystemExit, match="not DECLARED"):
        _run(tmp_path, monkeypatch, "--in-package-params")


def test_a_declared_staged_exclusion_passes_and_is_recorded(tmp_path, monkeypatch):
    _staged(tmp_path, excluded=("m2",))
    decl = tmp_path / "declared.json"
    decl.write_text(json.dumps({"sportec__m2": "no_tracking"}), encoding="utf-8")
    report = _run(tmp_path, monkeypatch, "--in-package-params", "--declared-excluded", str(decl))
    assert report["n_excluded"] == 1 and report["excluded"] == {"sportec__m2": "no_tracking"}


def test_the_verdict_records_the_run_tree_hash(tmp_path, monkeypatch):
    # A-55: the verdict ties to the exact tree CONTENT (git_tree_hash), not only to a commit + a dirty flag.
    _staged(tmp_path)
    monkeypatch.setattr("scripts._provenance.git_tree_hash", lambda: "deadbeef" * 5)
    assert _run(tmp_path, monkeypatch, "--in-package-params")["run_tree_hash"] == "deadbeef" * 5


def test_the_gate_computes_with_the_declared_artifact_params_and_records_them(tmp_path, monkeypatch):
    # The HARD gate certifies the configuration that SHIPS: D1's derivation.json and D2's calibration.json, declared
    # campaign inputs -- never the interim in-package module. Their digests ride in the verdict.
    import hashlib

    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV

    data = _staged(tmp_path)
    run = data / "_campaign" / "run"
    run.mkdir(parents=True)
    derivation, calibration = _artifacts(run)
    decl = [
        {
            "root": str(data / "_campaign"),
            "run_key": "run",
            "path": f.name,
            "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
        }
        for f in (derivation, calibration)
    ]
    monkeypatch.setenv(CAMPAIGN_INPUTS_ENV, json.dumps(decl))
    seen = []

    def spy(loaded, params, **kw):
        seen.append(params.butterworth_cutoff_hz)
        return _long(*_BASE).assign(match_id=loaded.match_id)

    verdict = _run(tmp_path, monkeypatch, tables=spy)
    assert seen and set(seen) == {0.55}  # both legs computed with the artifact's cutoff
    assert verdict["params"]["params_source"] == "artifacts"
    assert verdict["params"]["derivation_sha256"] == hashlib.sha256(derivation.read_bytes()).hexdigest()
    assert verdict["params"]["calibration_sha256"] == hashlib.sha256(calibration.read_bytes()).hexdigest()


def test_the_gate_refuses_to_run_without_the_artifacts(tmp_path, monkeypatch):
    _staged(tmp_path)
    with pytest.raises(SystemExit, match=r"derivation\.json"):
        _run(tmp_path, monkeypatch)
