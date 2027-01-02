"""D-5 (D3 leg): the D3 reduce is BYTE-IDENTICAL on an object-dtype match_tables and the same table with
its string columns cast to a sorted ``CategoricalDtype`` -- the exactness gate for the generalized
categorical combine (reduce-memory architecture, rev 3). Categorical group keys flip ``groupby``'s
``observed=`` default (pd2 False -> empty groups / pd3 True) and change ``sort_values``/``merge``/``set_index``
semantics; this gate fails until every reduce op is categorical-safe (``observed=True``, sorted categories).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from _fake_corpus import make_loaded  # noqa: E402

import scripts.validate_team_coordination as d3  # noqa: E402
from scripts._coordination_corpus import match_tables, split_tables  # noqa: E402
from silly_kicks.coordination import CoordinationParams  # noqa: E402
from tests.coordination._fixtures import make_coordination_actions, make_coordination_match  # noqa: E402

pytestmark = [
    pytest.mark.filterwarnings("ignore::silly_kicks.coordination.CoordinationCoverageWarning"),
    pytest.mark.filterwarnings("ignore:vx/vy columns not found"),
]

_SECONDS = 240.0
_SHOTS = (36.0, 84.0, 132.0, 180.0)
_TACKLES = (60.0, 108.0, 156.0, 204.0)

#: CI-speed cap on the reliability bootstrap -- most of this file's runtime. The gate compares the object-dtype leg
#: against the sorted-categorical leg at the SAME seed+draws, so the draw count CANCELS and byte-identity is invariant
#: to it (verified: identical pass at 25 vs the prod 400). Every categorical-sensitive path -- pd.unique / rng.choice /
#: group relabel / icc1 -- still fires each draw, so dtype-safety coverage is unchanged.
_CI_BOOTSTRAP_DRAWS = 25


def _match(game: int, team_ids: tuple[int, int], seed: int):
    frames = make_coordination_match(
        seconds=_SECONDS, provider="sportec", periods=2, team_ids=team_ids, seed=seed, dead_intervals=[(100.0, 130.0)]
    )
    frames["game_id"] = str(game)
    parts = []
    for period, fp in frames.groupby("period_id", sort=True):
        acts = make_coordination_actions(
            fp, restarts=[(t, "tackle") for t in _TACKLES], goals=_SHOTS, possession_every_s=12.0
        )
        acts["game_id"] = str(game)
        acts["period_id"] = period
        parts.append(acts)
    actions = pd.concat(parts, ignore_index=True)
    actions["action_id"] = np.arange(len(actions))
    return make_loaded("sportec", str(game), frames=frames, actions=actions)


@pytest.fixture(scope="module")
def metrics_frame() -> pd.DataFrame:
    params = CoordinationParams.for_provider("sportec")
    matches = [_match(1, (1, 2), 11), _match(2, (1, 2), 12), _match(3, (1, 3), 13)]
    return pd.concat(
        [match_tables(m, params, n_surrogates=0, include_switch_events=True) for m in matches], ignore_index=True
    )


def _to_sorted_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Cast every string/object column to a sorted ``CategoricalDtype`` -- exactly what the generalized
    categorical combine produces (shared sorted categories, NOT append-order ``union_categoricals``)."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or isinstance(out[col].dtype, pd.StringDtype):
            cats = sorted(x for x in out[col].dropna().unique())
            out[col] = out[col].astype(pd.CategoricalDtype(categories=cats, ordered=False))
    return out


def _report(metrics: pd.DataFrame, occ: pd.DataFrame, cast: Callable[[pd.DataFrame], pd.DataFrame]) -> str:
    tables = {name: cast(table) for name, table in split_tables(metrics).items()}
    report = d3.build_report(tables, {"sportec": tables}, {}, cast(occ), draws=_CI_BOOTSTRAP_DRAWS)
    return json.dumps(report, indent=2, default=str, sort_keys=True)


@pytest.fixture(scope="module")
def occ_frame() -> pd.DataFrame:
    # The REAL rows of occlusion_match, so D3's occlusion_curves are byte-identity-tested under categorical.
    # A NARROW FOV (15 m): the share then differs between the rows. Two short matches under three ids each: a decile
    # with fewer than five matches has no curve.
    from scripts._coordination_derivation import _interim_params, occlusion_match

    def _occ(game: int, seed: int) -> pd.DataFrame:
        f = make_coordination_match(seconds=90.0, hz=10.0, provider="sportec", periods=1, seed=seed)
        f["game_id"] = str(game)
        acts = make_coordination_actions(f, restarts=[], goals=(), possession_every_s=12.0)
        acts["game_id"] = str(game)
        acts["period_id"] = 1
        acts["action_id"] = np.arange(len(acts))
        loaded = make_loaded("sportec", str(game), frames=f, actions=acts)
        return occlusion_match(loaded, 15.0, _interim_params()).assign(camera="skillcorner")

    two = [_occ(1, 11), _occ(2, 12)]
    six = [rows.assign(match_id=f"{game}{copy}") for copy in "abc" for game, rows in enumerate(two)]
    return pd.concat(six, ignore_index=True)


def test_fixture_is_discriminating(metrics_frame):
    # ADR-032: the union is mixed + the sparse (level, window_kind) combos that trip the observed= empty-group
    # trap are present, else the identity below passes vacuously.
    assert {"pair", "pair_phase", "cluster_team", "spectral", "rsi"} <= set(metrics_frame["table"])
    assert {"period", "possession"} <= set(metrics_frame["window_kind"].dropna())
    assert {"team_team", "dyad"} <= set(metrics_frame["level"].dropna())
    assert metrics_frame.select_dtypes(include=["object"]).shape[1] >= 5
    # D-5 coverage (Task 5 / RM-SPEC-11): the reduce's order-sensitive categorical ops -- `_window_join` merge,
    # `_paired_axis` set_index, `_team_key` astype(str) -- are keyed on provider/match_id/table/level/window_kind. They
    # must be CATEGORICAL in this harness or D-5 would prove categorical-safety vacuously (structural invariant +
    # load-bearing plant: test_reduce_categorical_safety).
    cat = _to_sorted_categorical(metrics_frame)
    assert {"provider", "match_id"} <= set(cat.columns), "the keys of a match are absent from the metrics melt"
    for key in ("provider", "match_id", "table", "level", "window_kind"):
        assert isinstance(cat[key].dtype, pd.CategoricalDtype), f"{key!r} not categorical -> D-5 vacuous for it"


def test_d3_reduce_byte_identical_object_vs_sorted_categorical(metrics_frame, occ_frame):
    # feed a NON-empty occ_df so build_report's occlusion_curves runs under categorical too (not short-circuited).
    curves = d3.occlusion_curves(occ_frame)["skillcorner"]
    assert sum(len(curve) > 1 for family in curves.values() for curve in family.values()) > 3
    obj = _report(metrics_frame, occ_frame, lambda table: table)
    cat = _report(metrics_frame, occ_frame, _to_sorted_categorical)
    assert cat == obj  # full build_report (hypotheses + reliability + liveness + occlusion) unchanged under categorical
