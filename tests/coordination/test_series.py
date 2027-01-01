"""TF-58 Task 17: raw coordination time-series primitive."""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
import scipy.stats

from silly_kicks.coordination._catalog import PairSpec
from silly_kicks.coordination._compute import compute_relative_phase, rsi_switch_times
from silly_kicks.coordination._config import CoordinationParams
from silly_kicks.coordination._series import compute_coordination_series
from silly_kicks.coordination._signals import build_coordination_signals
from silly_kicks.coordination._windows import period_windows
from silly_kicks.typed_ids import to_typed_ids
from tests.coordination._fixtures import make_coordination_match
from tests.invariants._no_time import actions, places

pytestmark = pytest.mark.filterwarnings("ignore:vx/vy columns not found")
_FAST = dataclasses.replace(CoordinationParams(), n_surrogates=0, welch_segment_s=20.0)


@pytest.fixture(scope="module")
def signals():
    f = make_coordination_match(seconds=300.0, hz=10.0, provider="sportec", phase_offset_deg=40.0)
    return build_coordination_signals(f, windows=period_windows(f), params=_FAST)


def test_relative_phase_series_matches_pair_statistics(signals):
    pair, _phase, _rep = compute_relative_phase(signals)
    row = pair[(pair.level == "team_team") & (pair.signal_a == "centroid_x")].iloc[0]
    series = compute_coordination_series(signals, kind="relative_phase")
    sub = series[(series.level == "team_team") & (series.signal_a == "centroid_x")]
    circ_mean = np.degrees(
        scipy.stats.circmean(np.radians(sub.value.to_numpy()), high=np.pi, low=-np.pi)  # type: ignore[arg-type]
    )
    assert abs(np.degrees(np.angle(np.exp(1j * np.radians(circ_mean - float(row.coord_rp_mean_deg)))))) < 1.0


def test_coupling_angle_series_omits_stationary(signals):
    series = compute_coordination_series(signals, kind="coupling_angle")
    assert len(series)
    assert series.value.between(0.0, 360.0).all()


def test_coupling_angle_series_only_for_vector_coding_eligible_pairs(signals):
    # A-51: coupling angle is vector coding's output, so the series must emit it ONLY for pairs VC would score.
    # dyad has no vector_coding method (METHODS_BY_LEVEL), yet relative phase does -- the old relative-phase filter
    # emitted ~1.1M dyad coupling angles VC never computes.
    series = compute_coordination_series(signals, kind="coupling_angle")
    assert "dyad" not in set(series["level"]), "VC does not run on dyads; the series must not either"


def test_coupling_angle_series_refuses_non_commensurate_pairs(signals):
    # A-51: VC refuses non-commensurate pairs (_compute.py not_commensurate). The series must mirror that -- but
    # relative phase, which has no commensurate requirement, must still emit the pair (the restriction is VC-specific).
    commensurate = PairSpec("team_team", "centroid_x", "centroid_x", "canonical")
    non_commensurate = PairSpec("team_team", "convex_hull_area", "spread", "canonical")  # m^2 vs m
    assert not non_commensurate.commensurate
    pairs = [commensurate, non_commensurate]

    coupling = compute_coordination_series(signals, kind="coupling_angle", pairs=pairs)
    emitted = set(zip(coupling["signal_a"], coupling["signal_b"], strict=True))
    assert ("centroid_x", "centroid_x") in emitted  # non-vacuity: the commensurate pair still scores
    assert ("convex_hull_area", "spread") not in emitted

    rp = compute_coordination_series(signals, kind="relative_phase", pairs=pairs)
    rp_emitted = set(zip(rp["signal_a"], rp["signal_b"], strict=True))
    assert ("convex_hull_area", "spread") in rp_emitted  # relative phase is not commensurate-gated


def test_cluster_amplitude_is_segment_level(signals):
    series = compute_coordination_series(signals, kind="cluster_amplitude")
    assert set(series.columns) == {"game_id", "period_id", "segment_id", "time_s", "kind", "team_id", "axis", "value"}
    assert (series["kind"] == "cluster_amplitude").all()
    assert series["segment_id"].ge(0).all()
    assert series.value.between(0.0, 1.0 + 1e-9).all()


def test_long_table_columns(signals):
    rp = compute_coordination_series(signals, kind="relative_phase")
    assert list(rp.columns) == [
        "game_id",
        "period_id",
        "segment_id",
        "time_s",
        "kind",
        "level",
        "signal_a",
        "signal_b",
        "axis",
        "team_a_id",
        "team_b_id",
        "player_a_id",
        "player_b_id",
        "value",
    ]


_KINDS: tuple[tuple[Literal["relative_phase", "coupling_angle"], str, str], ...] = (
    ("relative_phase", "team_team", "centroid_x"),
    ("relative_phase", "dyad", "player_x"),
    ("coupling_angle", "team_team", "centroid_x"),
)


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(rsi_switch_times, id="rsi_switch_times"),
        *(
            pytest.param(
                partial(
                    compute_coordination_series,
                    kind=kind,
                    pairs=[PairSpec(level, signal, signal, "canonical")],
                ),
                id=f"{kind}, {level}",
            )
            for kind, level, signal in _KINDS
        ),
        pytest.param(partial(compute_coordination_series, kind="cluster_amplitude"), id="cluster_amplitude"),
    ],
)
def test_a_reader_of_the_prepared_signals_leaves_the_open_parts_out(read):
    """The free kick at the end of a stoppage has no time, so a dead-ball interval can end at each second up to the
    next action. A part that it can cut has other values at another place. Fails when the reader gives a value that one
    place does not give, or when it leaves a part out that no place changes."""
    frames = make_coordination_match(
        seconds=120.0, hz=5.0, provider="sportec", phase_offset_deg=40.0, n_outfield=6, with_gk=False
    )
    params = dataclasses.replace(_FAST, max_stoppage_s=5.0)
    windows = period_windows(frames)

    def rows(table) -> tuple[set[tuple[Any, ...]], Any]:
        signals = build_coordination_signals(
            frames, windows=windows, params=params, actions=to_typed_ids(table), stoppage_evidence="events"
        )
        out = read(signals).drop(columns="segment_id", errors="ignore").astype(object)
        return {tuple(None if pd.isna(v) else v for v in row) for row in out.itertuples(index=False)}, signals

    table = actions(
        "1 foul 20", "2 freekick_short 30", "1 foul 50", "2 freekick_short ?", "2 pass 62", "1 foul 80", "2 throw_in 90"
    )
    got, signals = rows(table)
    at_places = [rows(place)[0] for place in places(table, limits=(5.0,))]
    assert not got - set.intersection(*at_places)
    first, last = 30.0, 80.0  # the sure intervals bound the part that the open one can cut
    time = 3 if read is rsi_switch_times else 2
    beside = {row for row in at_places[0] if not first <= row[time] <= last}
    assert beside and beside == got
    assert set.union(*at_places) - set.intersection(*at_places)  # non-vacuity: a place changes a value
    (period,) = signals.periods
    held = np.any(list(period.open_samples.values()), axis=0)
    assert set(period.t[held]) == {t for t in period.t if first <= t < last}  # the docstrings name this mask
