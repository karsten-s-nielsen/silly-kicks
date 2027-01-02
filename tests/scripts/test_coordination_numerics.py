"""ADR-111: ``scripts._coordination_numerics`` -- the corpus no-flip gate for the coordination numerics.

``compare_numerics`` is pinned on hand-built frames (every violation class is detected, every clean column reports its
max |delta|); ``numerics_match`` runs BOTH real legs on a synthetic match.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import _coordination_numerics as d
from scripts._coordination_bars import without_bars
from silly_kicks.coordination import CoordinationParams
from silly_kicks.coordination._compute import REFERENCE_NUMERICS_ENV
from tests.coordination._fixtures import make_coordination_actions, make_coordination_match

pytestmark = pytest.mark.filterwarnings("ignore:vx/vy columns not found")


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
        assert os.environ[REFERENCE_NUMERICS_ENV] == "1"
    assert REFERENCE_NUMERICS_ENV not in os.environ


def _synthetic_loaded():
    frames = make_coordination_match(seconds=450.0, provider="sportec")
    return SimpleNamespace(provider="sportec", match_id="m1", frames=frames, actions=make_coordination_actions(frames))


def test_numerics_match_runs_both_legs_and_finds_no_flip():
    # Both REAL legs on a synthetic match: non-vacuous (surrogate percentiles were compared) and clean.
    agg = d.numerics_match(_synthetic_loaded(), CoordinationParams.for_provider("sportec"), 19)
    pct = agg[agg["column"].str.endswith("_percentile")]
    assert int(pct["n"].sum()) > 0
    report = d.reduce_numerics(agg)
    assert report["no_flip"] is True, report
    print("synthetic no-flip max |delta| by column:", agg.groupby("column")["max_abs_dev"].max().to_dict())


def test_each_match_runs_the_reference_leg_then_production_with_no_bar(monkeypatch):
    monkeypatch.delenv(REFERENCE_NUMERICS_ENV, raising=False)
    calls = []

    def spy(loaded, params, *, n_surrogates):
        calls.append((os.environ.get(REFERENCE_NUMERICS_ENV), params, n_surrogates))
        return _long(*_BASE)

    monkeypatch.setattr(d, "match_tables", spy)
    given = CoordinationParams.for_provider("skillcorner")
    assert set(given.min_observed_fraction.values()) != {0.0}
    agg = d.numerics_match(SimpleNamespace(provider="skillcorner", match_id="m1"), given, 7)
    params = without_bars(given)  # a withheld row compares nothing
    assert set(params.min_observed_fraction.values()) == {0.0} and not params.min_observed_fraction_by_construct
    assert calls == [("1", params, 7), (None, params, 7)]
    assert set(agg["provider"]) == {"skillcorner"} and set(agg["match_id"]) == {"m1"}
    assert REFERENCE_NUMERICS_ENV not in os.environ
    report = d.reduce_numerics(agg)
    assert report["no_flip"] is True and report["n_matches"] == 1
    assert all(set(row) >= {"table", "column", "n"} for row in report["by_column"])  # aggregates only, no match rows
