"""TF-58 Task 20 (D1, §8.2): the unit functions and the pure Tier-B reducers of ``scripts._coordination_derivation``.

Every rule tested from BOTH sides (the both-bands convention). The parity test of the pipeline runs the stages.
"""

from __future__ import annotations

import hashlib
import json
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from _fake_corpus import make_loaded

from scripts import _coordination_derivation as d
from scripts import _coordination_params_codegen as cg
from scripts._coordination_corpus import params_token
from scripts._input_contract import declare_inputs
from silly_kicks.tracking import residual_analysis_cutoff
from tests.coordination._fixtures import make_coordination_actions, make_coordination_match


# --------------------------------------------------------------------------- residual cutoff (Pass A)
def test_residual_cutoff_for_run_recovers_signal_band():
    rng = np.random.default_rng(0)
    t = np.arange(4000) / 25.0
    x = np.sin(2 * np.pi * 0.3 * t) + rng.normal(0, 0.05, t.size)
    assert 0.3 < d.residual_cutoff_for_run(x, 25.0) < 1.2


def test_residual_cutoff_for_run_raises_on_noise_free_signal():
    t = np.arange(4000) / 25.0
    with pytest.raises(ValueError, match="noise"):
        d.residual_cutoff_for_run(np.sin(2 * np.pi * 0.3 * t), 25.0)


def test_the_cutoff_and_the_filter_of_the_signals_have_one_design():
    """The signals are filtered with the exact design, so the cutoff is found with it too: at 10 Hz the linear one gives
    a lower cutoff."""
    rng = np.random.default_rng(0)
    f = np.fft.rfftfreq(4000, 0.1)
    size = np.where((f > 0) & (f < 2.0), (0.05 / np.maximum(f, 0.05)) ** 1.5, 0.0)
    x = np.fft.irfft(size * np.exp(2j * np.pi * rng.random(f.size)), 4000)
    x = 5 * x / x.std() + rng.normal(0, 0.03, 4000)
    exact, linear = (residual_analysis_cutoff(x, 10.0, d.RESIDUAL_GRID, prewarp=p) for p in (True, False))
    assert exact > 1.05 * linear
    assert linear == pytest.approx(1.5523424810784408, rel=1e-9)  # the default did not change
    assert d.residual_cutoff_for_run(x, 10.0) == exact


# --------------------------------------------------------------------------- weighting + quantiles
def test_weighted_quantile_equal_weight_parity_with_numpy():
    v = np.array([3.0, 1.0, 4.0, 1.5, 9.0])
    for q in (0.05, 0.5, 0.95):
        assert d.weighted_quantile(v, q, np.ones(v.size)) == float(np.quantile(v, q, method="inverted_cdf"))


def test_weighted_quantile_weights_shift_the_result():
    v = np.array([0.0, 1.0])
    assert d.weighted_quantile(v, 0.5, np.array([9.0, 1.0])) == 0.0  # mass on 0.0
    assert d.weighted_quantile(v, 0.5, np.array([1.0, 9.0])) == 1.0  # mass on 1.0


def _outcome(f, *args, **kwargs):
    try:
        return repr(float(f(*args, **kwargs)))
    except ValueError:
        return "ValueError"


def test_weighted_quantile_is_numpy2_inverted_cdf_with_a_stable_sort():
    # numpy 2's weighted inverted_cdf steps with a stable sort, on every leg: these values (a float32 q included), its
    # NaN, its errors, and tied values in their row order (the sign of a zero shows it). 3,000 seeded cases (NaN values,
    # all-zero weights, ties with the fractional 1/u weights of unit_weights) give ONE digest on every leg; where
    # numpy >= 2.4 is installed, each case without a tie equals np.quantile(weights=) itself. The inputs come from
    # random.random() alone, the one stream Python keeps across versions, so no library release changes them.
    v, w = np.array([3.0, 1.0, 2.0, 4.0, 2.0]), np.array([0.0, 1.0, 1.0, 2.0, 0.5])
    assert [d.weighted_quantile(v, q, w) for q in (0.0, 0.2, 0.5, 0.6, 1.0)] == [1.0, 1.0, 2.0, 4.0, 4.0]
    assert d.weighted_quantile(np.array([1.0, 2.0]), 0.0, np.array([0.0, 1.0])) == 2.0
    assert np.isnan(d.weighted_quantile(np.array([1.0, np.nan, 3.0]), 0.5, np.ones(3)))
    assert d.weighted_quantile(np.array([0.2, 0.3]), np.float32(0.4), np.array([0.4000000001, 0.5999999999])) == 0.2
    zeros = [d.weighted_quantile(np.array(z), 0.5, np.ones(2)) for z in ([0.0, -0.0], [-0.0, 0.0])]
    assert [str(z) for z in zeros] == ["0.0", "-0.0"]  # tied values keep their row order
    for bad, q in (
        (np.zeros(3), 0.5),
        (np.array([1.0, np.nan, 1.0]), 0.5),
        (np.array([1.0, -1.0, 1.0]), 0.5),
        (np.ones(3), 1.2),
    ):
        assert _outcome(d.weighted_quantile, np.array([1.0, 2.0, 3.0]), q, bad) == "ValueError"
    numpy2 = np.lib.NumpyVersion(np.__version__) >= "2.4.0"  # numpy 2.4 added the check of all-zero weights
    rnd, digest = random.Random(0).random, hashlib.sha256()  # noqa: S311 -- seeded test inputs, not a secret
    for i in range(3000):
        n = 1 + int(rnd() * 39)
        v = np.array([int(rnd() * 6) * 0.5 if i % 3 == 0 else round(rnd() * 4 - 2, 1) for _ in range(n)])
        w = (
            np.zeros(n)
            if i % 7 == 0
            else np.array([1 / (1 + int(rnd() * 5)) if i % 2 else int(rnd() * 8) / 7 for _ in range(n)])
        )
        if i % 5 == 0:
            v[int(rnd() * n)] = np.nan
        q = (0.05, 0.5, 0.95)[int(rnd() * 3)]
        got = _outcome(d.weighted_quantile, v, q, w)
        digest.update(got.encode())
        if numpy2 and np.unique(v).size == n:
            assert got == _outcome(np.quantile, v, q, weights=w, method="inverted_cdf"), (v, w, q)
    assert digest.hexdigest() == "4f8a7afcd1fec57647993b25df603f85b70c50e52bc0095c66ab49925051aee3"


def test_unit_weights_sum_to_one_and_each_match_sums_to_its_share():
    p = np.array(["a", "a", "a", "b"])
    m = np.array([1, 1, 2, 9])
    w = d.unit_weights(p, m, provider_neutral=False)
    assert abs(w.sum() - 1.0) < 1e-12
    # match-weighted within one/both providers: 3 matches -> each match total 1/3
    df = pd.DataFrame({"m": [f"{pp}-{mm}" for pp, mm in zip(p, m, strict=True)], "w": w})
    assert np.allclose(sorted(df.groupby("m")["w"].sum()), [1 / 3, 1 / 3, 1 / 3])


def test_unit_weights_provider_neutral_gives_each_provider_equal_total():
    # provider a: 2 matches; provider b: 1 match. provider_neutral -> each provider totals 1/2.
    p = np.array(["a", "a", "a", "b", "b"])
    m = np.array([1, 1, 2, 9, 9])
    w = d.unit_weights(p, m, provider_neutral=True)
    assert abs(w.sum() - 1.0) < 1e-12
    by_p = pd.DataFrame({"p": p, "w": w}).groupby("p")["w"].sum()
    assert abs(by_p["a"] - 0.5) < 1e-12 and abs(by_p["b"] - 0.5) < 1e-12


def test_provider_cutoff_is_weighted_median():
    assert d.provider_cutoff(np.array([0.3, 0.4, 0.5]), np.ones(3)) == 0.4


# --------------------------------------------------------------------------- Pass B reducers
def test_vc_epsilon_for_signal_scales_with_noise():
    rng = np.random.default_rng(1)
    base = np.cumsum(rng.normal(0, 0.01, 500))  # smooth
    filt = base.copy()
    quiet = d.vc_epsilon_for_signal(base + rng.normal(0, 0.01, 500), filt)
    loud = d.vc_epsilon_for_signal(base + rng.normal(0, 0.1, 500), filt)
    assert 0.0 < quiet < loud


def test_first_acf_zero_crossing_is_quarter_period_on_a_sinusoid():
    t = np.arange(4000) / 25.0
    assert abs(d.first_acf_zero_crossing_s(np.sin(2 * np.pi * 0.5 * t), 25.0) - 0.5) < 0.02  # period 2s
    assert abs(d.first_acf_zero_crossing_s(np.sin(2 * np.pi * 1.0 * t), 25.0) - 0.25) < 0.02  # period 1s


def test_acf_zero_over_segments_is_per_segment_not_spliced():
    # A-39: the decorrelation estimate must be computed PER stationary segment, never across a gap/stoppage, so it
    # matches how the coordination families read the signal. Two adjacent segments with different periods: the
    # per-segment estimate is the duration-weighted mean of each segment's crossing; the old spliced ACF over the
    # concatenation gives something else (non-vacuity).
    fs, n1, n2 = 25.0, 2000, 2000
    s1 = np.sin(2 * np.pi * 0.5 * np.arange(n1) / fs)  # period 2 s -> crossing 0.5 s
    s2 = np.sin(2 * np.pi * 2.0 * np.arange(n2) / fs)  # period 0.5 s -> crossing 0.125 s
    values = np.concatenate([s1, s2])
    per_seg = d._acf_zero_over_segments(values, [(0, n1), (n1, n1 + n2)], fs)
    assert per_seg == pytest.approx((0.5 + 0.125) / 2, abs=0.03)
    assert abs(d.first_acf_zero_crossing_s(values, fs) - per_seg) > 0.05  # splicing really changes the estimate


def test_median_freq_over_segments_honours_the_metric_min_length():
    # A-39: a segment shorter than the metric's own minimum (min_spectral_samples) must not contribute a median, or a
    # tiny segment inflates band_high_cpm. A sub-minimum segment is excluded; adding it changes nothing.
    from silly_kicks.coordination._config import CoordinationParams
    from silly_kicks.coordination._kernels._spectral import min_spectral_samples

    fs = 10.0
    min_n = min_spectral_samples(fs, CoordinationParams().band_low_cpm)
    long_n, short_n = min_n + 500, 50
    vals = np.concatenate([np.sin(2 * np.pi * 0.25 * np.arange(long_n) / fs), np.zeros(short_n)])
    only_long = d._median_freq_over_segments(vals, [(0, long_n)], fs, min_n)[0]
    with_short = d._median_freq_over_segments(vals, [(0, long_n), (long_n, long_n + short_n)], fs, min_n)[0]
    assert np.isfinite(only_long) and only_long == with_short  # the sub-minimum segment is excluded
    assert np.isnan(d._median_freq_over_segments(vals, [(long_n, long_n + short_n)], fs, min_n)[0])


def test_min_shift_for_signal_is_weighted_p95():
    v = np.arange(1.0, 21.0)  # 1..20
    assert d.min_shift_for_signal(v, np.ones(v.size)) == float(np.quantile(v, 0.95, method="inverted_cdf"))


def test_band_from_median_frequencies_is_p5_p95():
    v = np.arange(1.0, 101.0)
    lo, hi = d.band_from_median_frequencies(v, np.ones(v.size))
    assert lo == float(np.quantile(v, 0.05, method="inverted_cdf"))
    assert hi == float(np.quantile(v, 0.95, method="inverted_cdf"))


def test_welch_segment_rule_r4_pin():
    assert d.welch_segment_rule(0.22, 0.83, 2700.0) == (400.0, True)  # 393.4 -> 400; 12 segments >= 8


def test_welch_segment_rule_narrow_band_cannot_hold_8_segments():
    seg, both = d.welch_segment_rule(0.50, 0.55, 2700.0)  # width 0.05 -> res needs 4800 s
    assert seg == 4800.0 and both is False  # resolution wins, segment-count shortfall flagged


def test_welch_segment_rule_is_the_shortest_segment_meeting_the_resolution(
    interim_band: tuple[float, float] = (0.22, 0.83),
):
    # A-52 (owner ruling 2026-10-04): the SHORTEST segment giving resolution <= band/4, not the longest. At the
    # interim band resolution needs >= 240/0.61 = 393.4 s, rounded up to the next 10 s = 400; the step below (390)
    # resolves 0.1538 cpm > band/4 = 0.1525, so it would NOT meet the requirement.
    seg, _both = d.welch_segment_rule(*interim_band, 2700.0)
    assert seg == 400.0
    assert 60.0 / 390.0 > (interim_band[1] - interim_band[0]) / 4.0  # 390 s under-resolves the band
    assert 60.0 / 400.0 <= (interim_band[1] - interim_band[0]) / 4.0  # 400 s is the first that meets it


def test_residual_grid_spans_the_spec_interval_inclusive():
    # A-52: spec 8.2 says the residual grid is [0.1, 5.0] Hz in 0.05 steps; it must include BOTH endpoints
    # (it stopped at 4.95). residual_analysis_cutoff clips to the evaluable sub-grid per native rate (C18).
    assert d.RESIDUAL_GRID[0] == pytest.approx(0.1)
    assert d.RESIDUAL_GRID[-1] == pytest.approx(5.0)
    assert np.allclose(np.diff(d.RESIDUAL_GRID), 0.05)


def test_possession_gap_argmax_prefers_max_then_smaller_gap():
    assert d.possession_gap_argmax({0.2: 0.5, 0.4: 0.9, 0.6: 0.7}) == 0.4  # clear max
    assert d.possession_gap_argmax({0.2: 0.5, 0.4: 0.8, 0.6: 0.8}) == 0.4  # tie -> smaller gap


def _gap_rows(best: float, leads: list[float], provider: str = "idsse") -> pd.DataFrame:
    """One match for each lead: the share of its gaps that ``best`` decides right, and 0 for each other candidate."""
    value = np.concatenate([np.where(np.equal(d.POSSESSION_GAP_GRID, best), lead, 0.0) for lead in leads])
    match = np.repeat([str(m) for m in range(len(leads))], len(d.POSSESSION_GAP_GRID))
    gaps = np.tile(d.POSSESSION_GAP_GRID, len(leads))
    return pd.DataFrame({"provider": provider, "match_id": match, "gap_s": gaps, "value": value})


def test_a_possession_gap_with_no_limit_keeps_the_value_that_ships():
    """A limit is a best gap that leads the end of the grid by more than the noise between the matches."""

    def reduce(units: pd.DataFrame, *, neutral: bool = False, **kw: bool) -> tuple[float, dict[str, str]]:
        why: dict[str, str] = {}
        return d._reduce_possession_gap(units, provider_neutral=neutral, why=why, **kw), why

    clear, end = [0.10, 0.12, 0.09, 0.11, 0.10, 0.12, 0.08], d.POSSESSION_GAP_GRID[-1]
    assert reduce(_gap_rows(4.0, clear)) == (4.0, {})
    # the best value at the end, one stretch of one match that decides, a lead of 2.3 standard errors (the best of 125
    # has that by chance in about one of ten cases), and one match alone: no limit
    near = [0.3, 0.1, 0.1, 0.0, 0.2, 0.0, 0.0]
    for best, leads in ((end, clear), (24.8, [0.01, 0, 0, 0, 0, 0, 0]), (4.0, near), (4.0, [0.10])):
        units = _gap_rows(best, leads)
        gap, why = reduce(units)
        assert gap == 3.0 and "no limit" in why["possession_gap_s"]
        assert np.isnan(reduce(units, fallback=False)[0])
    # the base reads the mean curve of the providers with the same test
    flat = _gap_rows(4.0, [0.0] * 7, "skillcorner")
    assert reduce(pd.concat([_gap_rows(4.0, clear), flat]), neutral=True) == (4.0, {})
    rises = _gap_rows(end, [2 * x for x in clear], "skillcorner")
    assert reduce(pd.concat([_gap_rows(4.0, clear), rises]), neutral=True)[0] == 3.0


def test_the_record_gives_the_lead_of_the_gap_in_standard_errors():
    leads = 0.1 + 0.02 * np.sqrt(2.0) * np.arange(-2.0, 3.0)  # their mean is five of their standard errors
    rows = _gap_rows(4.0, list(leads))
    assert d.gap_lead_se(rows, 4.0) == pytest.approx(5.0, rel=1e-9)
    assert d.gap_lead_se(_gap_rows(4.0, [0.1]), 4.0) is None  # one match has no error of a mean
    got = d.possession_gap_record(rows, provider_neutral=False)
    assert got["best_s"] == 4.0 and got["lead_se"] == pytest.approx(5.0, rel=1e-9)
    assert got["curve"]["4.0"] == pytest.approx(0.1) and set(got["curve"]) == {str(g) for g in d.POSSESSION_GAP_GRID}
    none = d.possession_gap_record(rows.iloc[0:0], provider_neutral=False)
    assert none == {"curve": {}, "best_s": None, "lead_se": None}


# --------------------------------------------------------------------------- thin-provider precision (TF58-PLAN-03)
def _match_median_reducer(u: pd.DataFrame) -> float:
    return float(np.median(u.groupby("match")["cutoff"].median()))


def test_provider_bootstrap_se_zero_when_match_medians_agree():
    # every match has median 0.5 (runs vary only WITHIN matches) -> resampling matches cannot move it.
    units = pd.DataFrame(
        {
            "match": [1, 1, 2, 2, 3, 3],
            "cutoff": [0.4, 0.6, 0.3, 0.7, 0.45, 0.55],  # all match medians == 0.5
        }
    )
    se = d.provider_bootstrap_se(units, _match_median_reducer, seed_key=("cutoff", "prov"), n_boot=200)
    assert se == 0.0


def test_a_match_that_is_drawn_twice_counts_twice():
    """The error of a mean over matches is known: their spread divided by the root of their count."""
    value = np.random.default_rng(1).normal(0, 1, 30)
    units = pd.DataFrame({"provider": "p", "match_id": np.arange(30).astype(str), "value": value})

    def mean(u: pd.DataFrame) -> float:
        w = d.unit_weights(u["provider"].to_numpy(), u["match_id"].to_numpy(), provider_neutral=False)
        return float(np.sum(u["value"].to_numpy() * w))

    se = d.provider_bootstrap_se(units.assign(match=units["match_id"]), mean, seed_key=("mean", "p"), n_boot=2000)
    assert se == pytest.approx(value.std() / np.sqrt(30), rel=0.08)


def test_an_estimate_whose_error_has_no_value_is_not_ok():
    flags = d.thin_provider_flags({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": float("nan"), "b": 0.1, "c": 9.0})
    assert flags == {"a": "not_assessable", "b": "ok", "c": "flagged"}


def test_provider_bootstrap_se_is_seeded_and_key_dependent():
    units = pd.DataFrame({"match": [1, 1, 2, 2, 3, 3], "cutoff": [0.3, 0.3, 0.5, 0.5, 0.7, 0.7]})
    a1 = d.provider_bootstrap_se(units, _match_median_reducer, seed_key=("q", "A"), n_boot=200)
    a2 = d.provider_bootstrap_se(units, _match_median_reducer, seed_key=("q", "A"), n_boot=200)
    b = d.provider_bootstrap_se(units, _match_median_reducer, seed_key=("q", "B"), n_boot=200)
    assert a1 == a2 and a1 > 0.0  # same key reproducible, non-trivial between-match variation
    assert a1 != b  # a different key draws a different resample set


def test_thin_provider_flags_both_sides():
    per_provider = {"a": 0.30, "b": 0.34, "c": 0.32}
    sd = float(np.std(list(per_provider.values()), ddof=1))
    se = {"a": sd * 0.1, "b": sd * 0.1, "c": sd * 5.0}  # c noisier than the spread
    flags = d.thin_provider_flags(per_provider, se)
    assert flags["c"] == "flagged" and flags["a"] == "ok" and flags["b"] == "ok"


def test_thin_provider_flags_not_assessable_with_one_provider():
    assert d.thin_provider_flags({"a": 0.3}, {"a": 0.01}) == {"a": "not_assessable"}


# --------------------------------------------------------------------------- input contract
def _digest() -> str:
    return declare_inputs(driver="d", **d.contract_inputs())["digest"]


def test_contract_inputs_name_the_definition_of_the_quantile():
    assert d.contract_inputs()["quantile"] == "weighted inverted_cdf, stable sort"  # a change marks the artifact


@pytest.mark.parametrize("name", ["OCCLUSION_ERROR_LIMIT", "OCCLUSION_MIN_ROWS_PER_MATCH", "OCCLUSION_INTERVAL_SEED"])
def test_each_number_of_the_rule_of_the_bars_stands_in_the_contract(monkeypatch, name):
    before = _digest()
    monkeypatch.setattr(d.thr, name, 1 + getattr(d.thr, name))
    assert _digest() != before


@pytest.mark.repo_guard
def test_d1_computes_from_the_interim_base_and_an_adoption_moves_no_digest(monkeypatch):
    # D1 derives Tier B, so it computes from the pinned R4 interim base, never from CoordinationParams(), which holds
    # Tier B once D1's own output is adopted. An adoption therefore moves no input-contract digest; a true input does.
    import ast
    import dataclasses
    import inspect
    from collections.abc import Mapping

    from silly_kicks.coordination import _provider_params_generated as generated

    def reads(obj) -> int:  # calls whose callee names CoordinationParams, CoordinationParams.for_provider(...) too
        tree = ast.parse(inspect.getsource(obj))
        return sum(isinstance(n, ast.Call) and "CoordinationParams" in ast.unparse(n.func) for n in ast.walk(tree))

    assert reads(d) == 1  # only _interim_params builds params: no D1 pass reads Tier B
    assert reads(d.gaps_decided_right) == 0  # D1's pass-B helper takes pass B's params
    assert set(generated.BASE_COORDINATION_PARAMS) == set(cg.INTERIM_BASE)  # an adoption writes only the pinned keys
    base, digest = d._interim_params(), _digest()
    assert {k: getattr(base, k) for k in cg.INTERIM_BASE} == dict(cg.INTERIM_BASE)
    real = d.CoordinationParams

    def moved(v):
        return {k: moved(x) for k, x in v.items()} if isinstance(v, Mapping) else 0.9 * v + 0.01

    adopted = {k: moved(getattr(real(), k)) for k in cg.INTERIM_BASE}
    monkeypatch.setattr(d, "CoordinationParams", lambda: dataclasses.replace(real(), **adopted))
    assert _digest() == digest  # an adoption that moves every Tier-B value
    monkeypatch.setattr(d, "CoordinationParams", lambda: dataclasses.replace(real(), butterworth_order=4))
    assert _digest() != digest  # a default outside the base: a true input
    monkeypatch.setattr(d, "CoordinationParams", real)
    monkeypatch.setattr(d, "INTERIM_BASE", {**cg.INTERIM_BASE, "possession_gap_s": 2.5})
    assert _digest() != digest  # the interim base itself: a true input


# ============================================================================ the unit functions
def test_cutoffs_match_refuses_discarded_visibility():
    frames = make_coordination_match(seconds=60.0, provider="skillcorner")
    frames["visibility"] = None  # a detection-aware provider with its detection flag discarded (ADR-069 Layer 2)
    loaded = SimpleNamespace(provider="skillcorner", match_id="x", frames=frames, actions=None)
    with pytest.raises(ValueError, match=r"silly_kicks\.bridge"):
        d.cutoffs_match(loaded)


def test_cutoffs_match_splits_a_run_at_a_row_with_no_position(monkeypatch):
    """A player whom the file does not show in one frame has a row with no position (ADR-148). The run ends there, as
    in the signals, and both parts give a cutoff. One such row took the whole half of the player out."""
    frames = make_coordination_match(seconds=60.0, provider="sportec")
    one = frames[frames["player_id"] == frames.loc[~frames["is_ball"], "player_id"].iloc[0]].reset_index(drop=True)
    one.loc[500, ["x", "y"]] = np.nan
    seen: list[np.ndarray] = []
    monkeypatch.setattr(d, "residual_cutoff_for_run", lambda v, hz: (seen.append(np.array(v)), 1.0)[1])
    d.cutoffs_match(make_loaded("sportec", "m1", frames=one, actions=pd.DataFrame()))
    assert [v.size for v in seen] == [500, len(one) - 501] * 2
    assert all(np.isfinite(v).all() for v in seen)


def test_cutoffs_match_keeps_the_row_order_of_one_time_stamp(monkeypatch):
    # Owner ruling 2026-12-03: a run's samples follow the input and its row order alone. Two frames of one player at one
    # time stamp keep their row order (a stable sort, as the noise floor's sort); the default sort reversed about half
    # of 600 such pairs, a count that depended on the machine.
    frames = make_coordination_match(seconds=60.0, provider="sportec")
    one = frames[frames["player_id"] == frames.loc[~frames["is_ball"], "player_id"].iloc[0]]
    copy = one.assign(x=one["x"] + 0.25)
    seen: list[np.ndarray] = []
    real = d.residual_cutoff_for_run
    monkeypatch.setattr(d, "residual_cutoff_for_run", lambda v, hz: (seen.append(np.array(v)), real(v, hz))[1])
    d.cutoffs_match(
        make_loaded("sportec", "m1", frames=pd.concat([one, copy], ignore_index=True), actions=pd.DataFrame())
    )
    assert len(seen) == 2  # one run per axis
    assert np.array_equal(seen[0], np.column_stack([one["x"], copy["x"]]).ravel())  # each row, then its copy


def test_a_match_gives_the_share_of_its_possessions():
    """The real share and the one under a camera of each width. A row with no position takes nothing from the share of
    a camera, because no camera hides it. In a real match the player counts as not seen there."""
    frames = make_coordination_match(seconds=120.0, hz=10.0, provider="sportec", periods=1)
    hole = frames.index[frames["player_id"].notna() & ~frames["is_goalkeeper"]][700]
    empty = frames.copy()
    empty.loc[hole, ["x", "y"]] = np.nan
    actions = make_coordination_actions(frames)
    whole, holed = (make_loaded("sportec", "1", frames=f, actions=actions) for f in (frames, empty))
    curve = d.camera_match(whole)
    assert list(curve["width_m"]) == list(d._WIDTH_GRID) and curve["share"].iloc[-1] == 1.0
    assert curve["share"].is_monotonic_increasing and curve["keeper_share"].iloc[0] < 1.0
    more = d.camera_match(holed)[["share", "keeper_share"]] - curve[["share", "keeper_share"]]
    assert (
        more["share"].between(0.0, 0.001).all() and more["share"].iloc[0] > 0.0 and (more["keeper_share"] == 0.0).all()
    )
    seen = [d.reduce_cutoffs({"u": d.cutoffs_match(m)})["seen"]["sportec"] for m in (whole, holed)]
    assert seen[0] == {"share": 1.0, "keeper_share": 1.0, "n_matches": 1, "n_without_events": 0}
    assert 0.99 < seen[1]["share"] < 1.0 and seen[1]["keeper_share"] == 1.0
    silent = d.reduce_cutoffs(
        {"u": d.cutoffs_match(make_loaded("sportec", "1", frames=frames, actions=pd.DataFrame()))}
    )
    assert silent["seen"]["sportec"] == {"share": None, "keeper_share": None, "n_matches": 1, "n_without_events": 1}


# --------------------------------------------------------------------------- reduce: pooling + codegen round-trip
def _a_row(provider, mid, run, axis, cutoff):
    return {
        "provider": provider,
        "match_id": mid,
        "period_id": 1,
        "team_id": 1,
        "player_id": run,
        "axis": axis,
        "run_index": run,
        "cutoff_hz": cutoff,
    }


def _b_row(provider, mid, period, team, pid, quantity, signal, value, *, gap_s=None, duration_s=None):
    return {
        "provider": provider,
        "match_id": mid,
        "period_id": period,
        "team_id": team,
        "player_id": pid,
        "quantity": quantity,
        "signal": signal,
        "value": value,
        "gap_s": gap_s,
        "duration_s": duration_s,
    }


def _occ_rows(provider, mid, name, family, *, low, offset):
    """One construct of one match: 12 rows in each upper decile, where the camera is right from ``low`` upward."""
    value = np.tile(0.3 + offset + np.linspace(0, 0.3, 12), 4)
    share = np.repeat([0.65, 0.75, 0.85, 0.95], 12)
    camera = value + np.where(share < low, 0.3, 0.001) * np.tile([1, -1], 24)
    rows = pd.DataFrame({"value": value, "share": share, "value_camera": camera, "construct": name, "family": family})
    column = name.split("|")[0].removeprefix("column=")
    about = {"window_kind": "possession", "column": column, "kind": "linear"}
    return rows.assign(provider=provider, match_id=mid, **about)


#: One construct per family for the planted occlusion fixture; the pair and stretch families have a bar of their own.
_FAMILY_FIXTURE_COLUMN = {
    "relative_phase": "coord_rp_resultant_length",
    "cross_correlation": "coord_xc_max_abs_r",
    "vector_coding": "coord_vc_pct_in_phase",
    "coherence": "coord_coh_band_mean",
    "spectral": "coord_median_freq_cpm",
    "cluster": "coord_rho_group_mean",
    "team_sync": "coord_team_sync_pearson_r",
    "rsi": "coord_rsi_mean_m",
}


_PAIR_FAMILIES = ("relative_phase", "cross_correlation", "vector_coding", "coherence")
_PAIR = "level=team_team|signal_a=team_width|signal_b=team_width|axis=y"
_WIDTH_AXIS = "axis=x"


def _complete_planted(providers=("gradientsports", "idsse"), n_matches=3):
    a_rows, b_rows = [], []
    occ: list[pd.DataFrame] = []
    for pi, prov in enumerate(providers):
        for m in range(n_matches):
            mid = f"{prov}-{m}"
            for run in range(2):
                for axis in ("x", "y"):
                    a_rows.append(_a_row(prov, mid, run, axis, 0.35 + 0.05 * pi))
            for period in (1, 2):
                for team in (1, 2):
                    for s in d.TEAM_SIGNALS:
                        b_rows.append(_b_row(prov, mid, period, team, None, "vc_epsilon", s, 0.05 + 0.01 * pi))
                        b_rows.append(_b_row(prov, mid, period, team, None, "acf_zero_s", s, 30.0 + pi))
                        b_rows.append(
                            _b_row(
                                prov, mid, period, team, None, "median_freq_cpm", s, 0.5 + 0.1 * pi, duration_s=400.0
                            )
                        )
                    b_rows.append(_b_row(prov, mid, period, team, None, "acf_zero_s", "cluster_amplitude", 25.0 + pi))
                    for pid in (10, 11):
                        b_rows.append(_b_row(prov, mid, period, team, pid, "acf_zero_s", "player_x", 20.0 + pi))
                        b_rows.append(_b_row(prov, mid, period, team, pid, "acf_zero_s", "player_y", 22.0 + pi))
            for g in d.POSSESSION_GAP_GRID:
                b_rows.append(
                    _b_row(
                        prov,
                        mid,
                        None,
                        None,
                        None,
                        "gap_right",
                        None,
                        0.9 + 0.01 * m if abs(g - 2.0) < 1e-9 else 0.6,
                        gap_s=float(g),
                    )
                )
            for fam in d.COORD_METHOD_FAMILIES:
                name = f"column={_FAMILY_FIXTURE_COLUMN[fam]}|{_PAIR if fam in _PAIR_FAMILIES else _WIDTH_AXIS}"
                occ.append(_occ_rows(prov, mid, name, fam, low=0.8, offset=0.1 * pi + 0.01 * m))
    return pd.DataFrame(a_rows), pd.DataFrame(b_rows), pd.concat(occ, ignore_index=True)


#: The output of the stage ``gap``. Its value is not the interim one.
_GAP = {"max_detection_gap_s": 2.0, "why": "error of 0.30 of the swing", "one_match_out": [2.0, 3.0], "bands": []}


def _parameters(a_df, b_df, *, n_boot=10):
    """The record of the stage ``parameters``, as the store gives it (JSON). The signals have its cutoff and its gap."""
    cutoffs = d.reduce_cutoffs({"all": a_df} if len(a_df) else {})["cutoff_hz"]
    interim = cg.INTERIM_BASE["butterworth_cutoff_hz"]
    b_df = b_df.assign(cutoff_hz=[cutoffs.get(p, interim) for p in b_df["provider"]], max_detection_gap_s=2.0)
    return json.loads(json.dumps(d.parameters_record(a_df, b_df, _GAP, n_boot=n_boot)))


def _tested(occ_df, parameters, camera="skillcorner") -> pd.DataFrame:
    """The rows of the camera test, scored with ``parameters``."""
    token = params_token((camera,), lambda p: cg.params_from_derivation(p, parameters))
    return occ_df.assign(camera=camera, params_token=token)


_WIDTH = {"width_m": 42.5, "share": 0.6, "curve": {}, "why": None, "keeper_share": {"camera": 0.2, "real": 0.15}}


def _derive(a_df, b_df, occ_df, *, n_boot=10, cameras=("skillcorner",)):
    """The two records, as the stages make them: the rows of ``occ_df`` stand under each camera."""
    parameters = _parameters(a_df, b_df, n_boot=n_boot)
    rows = pd.concat([_tested(occ_df, parameters, camera) for camera in cameras], ignore_index=True)
    return d.derivation_record(parameters, rows, cameras=dict.fromkeys(cameras, _WIDTH))


def test_each_provider_gets_the_bars_of_its_own_camera():
    """``for_provider`` gives the lower bar of the one provider and the higher one of the other. IDSSE has the base."""
    a_df, b_df, _occ_df = _complete_planted(providers=("gradientsports", "idsse", "skillcorner"))
    parameters, parts = _parameters(a_df, b_df), []
    for camera, low in (("skillcorner", 0.7), ("gradientsports", 0.9)):
        name = f"column=coord_rsi_mean_m|{_WIDTH_AXIS}"
        rows = [_occ_rows("idsse", str(m), name, "rsi", low=low, offset=0.01 * m) for m in range(6)]
        parts.append(_tested(pd.concat(rows, ignore_index=True), parameters, camera))
    widths = dict.fromkeys(("gradientsports", "skillcorner"), _WIDTH)
    got = d.derivation_record(parameters, pd.concat(parts, ignore_index=True), cameras=widths)
    own = {p: cg.params_from_derivation(p, got) for p in ("skillcorner", "gradientsports", "idsse")}
    assert {p: v.min_observed_fraction_by_construct[name] for p, v in own.items()} == {
        "skillcorner": 0.7,
        "gradientsports": 0.9,
        "idsse": 0.9,
    }
    assert {p: v.min_observed_fraction["rsi"] for p, v in own.items()} == {
        "skillcorner": 0.7,
        "gradientsports": 0.9,
        "idsse": 0.9,
    }
    assert got["cameras"]["skillcorner"]["width"] == _WIDTH
    assert got["cameras"]["skillcorner"]["cutoff_hz"] == own["skillcorner"].butterworth_cutoff_hz


def test_a_camera_with_no_width_has_no_bar_and_the_record_says_why():
    a_df, b_df, occ_df = _complete_planted(providers=("gradientsports", "idsse", "skillcorner"))
    parameters = _parameters(a_df, b_df)
    none = {**_WIDTH, "width_m": None, "why": "no match with events"}
    widths = {"gradientsports": none, "skillcorner": _WIDTH}
    got = d.derivation_record(parameters, _tested(occ_df, parameters), cameras=widths)
    assert got["cameras"]["gradientsports"]["width"]["why"] == "no match with events"
    assert got["cameras"]["gradientsports"]["bars"] == {} and got["cameras"]["skillcorner"]["bars"]
    for block in (got["pooled"], got["providers"]["gradientsports"], got["providers"]["idsse"]):
        assert set(block["min_observed_fraction"].values()) == {1.0}
    assert min(got["providers"]["skillcorner"]["min_observed_fraction"].values()) < 1.0
    assert "gradientsports: no occlusion rows" in got["fallbacks"]["pooled"]["min_observed_fraction.rsi"]


def test_a_camera_test_with_other_parameters_is_refused():
    a_df, b_df, occ_df = _complete_planted(providers=("gradientsports", "idsse", "skillcorner"))
    parameters = _parameters(a_df, b_df)
    rows = _tested(occ_df, parameters)
    assert d.derivation_record(parameters, rows, cameras={"skillcorner": _WIDTH})["pooled"]["min_observed_fraction"]
    parameters["providers"]["skillcorner"]["butterworth_cutoff_hz"] = 0.89
    with pytest.raises(ValueError, match=r"skillcorner.*other parameters"):
        d.derivation_record(parameters, rows, cameras={"skillcorner": _WIDTH})


def test_signals_with_another_cutoff_are_refused():
    a_df, b_df, _occ_df = _complete_planted(providers=("gradientsports", "idsse", "skillcorner"))
    cutoffs = d.reduce_cutoffs({"all": a_df})["cutoff_hz"]
    other = b_df.assign(cutoff_hz=b_df["provider"].map({**cutoffs, "skillcorner": 0.89}))
    with pytest.raises(ValueError, match=r"skillcorner.*another cutoff"):
        d.parameters_record(a_df, other.assign(max_detection_gap_s=2.0), _GAP, n_boot=10)


def test_signals_with_another_gap_are_refused():
    a_df, b_df, _occ_df = _complete_planted(providers=("gradientsports", "idsse", "skillcorner"))
    other = b_df.assign(cutoff_hz=b_df["provider"].map(d.reduce_cutoffs({"all": a_df})["cutoff_hz"]))
    other["max_detection_gap_s"] = other["provider"].map({"gradientsports": 2.0, "idsse": 2.0, "skillcorner": 0.5})
    with pytest.raises(ValueError, match=r"skillcorner.*another max_detection_gap_s"):
        d.parameters_record(a_df, other, _GAP, n_boot=10)


def test_the_gap_of_a_camera_is_measured_with_the_filter_of_its_provider(monkeypatch):
    frames = make_coordination_match(seconds=20.0, hz=10.0, provider="sportec", periods=1)
    asked = []

    def errors(frames, *, params, candidates_s):
        asked.append((params.butterworth_cutoff_hz, candidates_s, float(frames["seen"].mean())))
        return pd.DataFrame({"axis": ["x"], "candidate_s": [0.5]})

    monkeypatch.setattr(d, "detection_gap_errors", errors)
    widths = {"gradientsports": {"width_m": 30.0}, "skillcorner": {"width_m": None}, "other": {"width_m": 105.0}}
    got = d.gap_match(make_loaded("sportec", "1", frames=frames), {"gradientsports": 0.7, "skillcorner": 0.9}, widths)
    assert got is not None and list(got["camera"]) == ["gradientsports", "other"]
    interim = cg.INTERIM_BASE["butterworth_cutoff_hz"]
    assert [a[:2] for a in asked] == [(0.7, d.thr.DETECTION_GAP_CANDIDATES), (interim, d.thr.DETECTION_GAP_CANDIDATES)]
    assert asked[0][2] < asked[1][2] == 1.0
    assert d.gap_match(make_loaded("sportec", "1", frames=frames), {}, {"skillcorner": {"width_m": None}}) is None


def test_the_derivation_holds_each_value_and_the_codegen_reads_it():
    derivation = _derive(*_complete_planted())
    json.dumps(derivation)  # the store takes it: no numpy integer and no numpy bool in it
    assert set(derivation["pooled"]) == set(cg.INTERIM_BASE)  # every base key derived
    bars = {"min_observed_fraction", "min_observed_fraction_by_construct"}
    own = set(cg.INTERIM_BASE) - {"min_observed_fraction_by_construct"}  # no provider here has a camera test
    assert all(set(block) == own for block in derivation["providers"].values())
    # TF58-PLAN-03: the thin-provider block covers every scalar AND every per-signal map entry. The bars and the
    # gap have a test of their own: the worst result with one match left out.
    thin = derivation["thin_providers"]
    assert set(thin) == set(cg.INTERIM_BASE) - bars - {"max_detection_gap_s"}
    assert set(thin["vc_epsilon"]) == set(d.TEAM_SIGNALS)  # one flag block per team signal
    assert all("flags" in thin["vc_epsilon"][s] for s in thin["vc_epsilon"])
    assert 'BASE_SOURCE: str = "derivation"' in cg.render_generated_params(derivation)
    assert derivation["cameras"]["skillcorner"]["width"]["width_m"] == 42.5


# --------------------------------------------------------------------------- provider-neutral vs match-weighted (A3)
def test_pooled_cutoff_is_provider_neutral_not_match_or_run_weighted():
    # Three providers chosen so the three weightings give DISTINCT medians, off the fragile 0.5 boundary
    # (A3 / TF58-PLAN-02): A = 10 matches @0.30 (skews match-weighting low), B = 1 match @0.50, C = 1 match with
    # 100 runs @0.70 (skews run-weighting high). Provider-neutral (each provider 1/3) lands squarely on B = 0.50.
    a_rows = [_a_row("A", f"A-{m}", 0, "x", 0.30) for m in range(10)]
    a_rows += [_a_row("B", "B-0", 0, "x", 0.50)]
    a_rows += [_a_row("C", "C-0", r, "x", 0.70) for r in range(100)]
    a_df = pd.DataFrame(a_rows)
    empty_b = pd.DataFrame(columns=d._PASS_B_COLUMNS)
    empty_occ = pd.DataFrame(columns=d._OCC_COLUMNS)

    deriv = _derive(a_df, empty_b, empty_occ)
    pooled = deriv["pooled"]["butterworth_cutoff_hz"]

    provider_neutral = d.provider_cutoff(
        a_df["cutoff_hz"].to_numpy(float),
        d.unit_weights(a_df["provider"].to_numpy(), a_df["match_id"].to_numpy(), provider_neutral=True),
    )
    match_weighted = d.provider_cutoff(
        a_df["cutoff_hz"].to_numpy(float),
        d.unit_weights(a_df["provider"].to_numpy(), a_df["match_id"].to_numpy(), provider_neutral=False),
    )
    run_weighted = float(np.median(a_df["cutoff_hz"].to_numpy(float)))
    assert pooled == provider_neutral == 0.50
    assert match_weighted == 0.30  # non-vacuity: corpus/match-weighting is pulled low by A's 10 matches
    assert run_weighted == 0.70  # non-vacuity: run-weighting is dominated by C's 100 runs
    assert deriv["providers"]["C"]["butterworth_cutoff_hz"] == 0.70  # per-provider stays match-weighted within C


def test_per_provider_cutoff_is_match_weighted_not_run_weighted():
    # one provider, one heavy match (50 runs @0.7) + nine light matches (2 runs @0.3).
    rows = [_a_row("A", "heavy", r, "x", 0.7) for r in range(50)]
    rows += [_a_row("A", f"light-{m}", r, "x", 0.3) for m in range(9) for r in range(2)]
    a_df = pd.DataFrame(rows)
    deriv = _derive(a_df, pd.DataFrame(columns=d._PASS_B_COLUMNS), pd.DataFrame(columns=d._OCC_COLUMNS))
    assert deriv["providers"]["A"]["butterworth_cutoff_hz"] == 0.3  # 10 matches, the heavy one counts once
    assert float(np.median(a_df["cutoff_hz"].to_numpy(float))) == 0.7  # run-weighted would be 0.7 (rejected)


def test_thin_provider_flag_surfaces_on_a_map_entry():
    # TF58-PLAN-03: a provider too noisy on a per-signal MAP entry must be flagged, not silently shipped in the base.
    # vc_epsilon[centroid_x]: A, B well-sampled and stable (10 matches @0.05); C thin -- 2 matches, widely apart.
    b_rows = [
        _b_row(prov, f"{prov}-{m}", 1, 1, None, "vc_epsilon", "centroid_x", 0.05)
        for prov in ("A", "B")
        for m in range(10)
    ]
    b_rows += [
        _b_row("C", "C-0", 1, 1, None, "vc_epsilon", "centroid_x", 0.02),
        _b_row("C", "C-1", 1, 1, None, "vc_epsilon", "centroid_x", 0.30),
    ]
    b_df = pd.DataFrame(b_rows)
    a_df = pd.DataFrame(columns=d._PASS_A_COLUMNS)
    occ_df = pd.DataFrame(columns=d._OCC_COLUMNS)

    deriv = _derive(a_df, b_df, occ_df, n_boot=200)
    block = deriv["thin_providers"]["vc_epsilon"]["centroid_x"]
    assert block["flags"]["C"] == "flagged"  # C's match-level SE exceeds the between-provider spread
    assert block["flags"]["A"] == "ok" and block["flags"]["B"] == "ok"  # stable providers are not flagged
    assert deriv["pooled"]["vc_epsilon"]["centroid_x"] == deriv["pooled"]["vc_epsilon"]["centroid_x"]  # report-only
    # non-vacuity: the flag NEVER altered the pooled value -- it equals the provider-neutral computation.
    pooled_neutral = d._weighted_by_signal(b_df, 0.5, provider_neutral=True, key="vc_epsilon", why={})["centroid_x"]
    assert deriv["pooled"]["vc_epsilon"]["centroid_x"] == pooled_neutral


# --------------------------------------------------------------------------- round 2: A-05, A-32, A-15
def _three_providers_without_skillcorner_occlusion():
    """GradientSports + IDSSE carry the occlusion leg (spec 8.2: it runs on the fully observed providers);
    SkillCorner -- the detection-aware provider the leg exists for -- has pass-a/b units and NO occlusion units."""
    a_df, b_df, occ_df = _complete_planted(providers=("gradientsports", "idsse", "skillcorner"))
    return a_df, b_df, occ_df[occ_df["provider"] != "skillcorner"].reset_index(drop=True)


def test_each_construct_has_its_bar_and_each_family_the_highest_of_its_own():
    a_df, b_df, occ_df = _complete_planted()
    y = [
        _occ_rows(prov, mid, "column=coord_rsi_mean_m|axis=y", "rsi", low=2.0, offset=0.02 * i)
        for i, (prov, mid) in enumerate(occ_df[["provider", "match_id"]].drop_duplicates().itertuples(index=False))
    ]
    deriv = _derive(a_df, b_df, pd.concat([occ_df, *y], ignore_index=True))
    own = {f"column={_FAMILY_FIXTURE_COLUMN[f]}|{_PAIR}": 0.8 for f in _PAIR_FAMILIES}
    own |= {f"column={_FAMILY_FIXTURE_COLUMN[f]}|axis=x": 0.8 for f in ("rsi", "cluster", "team_sync")}
    assert deriv["pooled"]["min_observed_fraction_by_construct"] == own
    assert deriv["pooled"]["min_observed_fraction"] == {**dict.fromkeys(d.COORD_METHOD_FAMILIES, 0.8), "rsi": 1.0}
    reasons = deriv["fallbacks"]["pooled"]
    assert reasons == {"min_observed_fraction.rsi": "skillcorner: column=coord_rsi_mean_m|axis=y: error of a row"}
    assert all("min_observed_fraction_by_construct" not in block for block in deriv["providers"].values())
    params = cg.params_from_derivation("skillcorner", deriv)
    assert dict(params.min_observed_fraction_by_construct) == own
    assert params.own_bars("rsi", "axis=x") == {"coord_rsi_mean_m": 0.8}  # the one below the bar of its family


def test_a_provider_without_occlusion_units_takes_the_occlusion_derived_values():
    # review A-05: the per-provider block of a provider with no occlusion units fell back to min_observed_fraction =
    # 1.0 for every family and the interim max_detection_gap_s -- overriding, for SkillCorner, exactly the values the
    # occlusion leg exists to derive. The gap is one value for all (spec 8.2), and here no provider has a camera.
    from scripts._coordination_params_codegen import params_from_derivation

    a_df, b_df, occ_df = _three_providers_without_skillcorner_occlusion()
    deriv = _derive(a_df, b_df, occ_df)
    pooled = deriv["pooled"]
    assert any(v < 1.0 for v in pooled["min_observed_fraction"].values())  # non-vacuity: the leg derived something
    for provider in ("gradientsports", "idsse", "skillcorner"):
        block = deriv["providers"][provider]
        assert block["min_observed_fraction"] == pooled["min_observed_fraction"], provider
        assert block["max_detection_gap_s"] == pooled["max_detection_gap_s"] == 2.0, provider
    sc = params_from_derivation("skillcorner", deriv)
    assert dict(sc.min_observed_fraction) == pooled["min_observed_fraction"]
    assert sc.max_detection_gap_s == pooled["max_detection_gap_s"]


def test_derivation_records_the_plan_required_diagnostics():
    # review A-32 / plan Task 20: beside `pooled`, each provider's total weight and match count, the corpus-
    # representative (match-weighted) value of every quantity, and every intermediate distribution summary
    a_df, b_df, occ_df = _three_providers_without_skillcorner_occlusion()
    deriv = _derive(a_df, b_df, occ_df)
    weights = deriv["provider_weights"]
    assert set(weights) == {"gradientsports", "idsse", "skillcorner"}
    for pass_name in ("a", "b", "occlusion"):  # each pass's provider-neutral weights sum to one
        assert sum(w["weight"][pass_name] for w in weights.values()) == pytest.approx(1.0), pass_name
    assert weights["skillcorner"]["weight"]["occlusion"] == 0.0  # no occlusion units -> no weight there
    assert weights["skillcorner"]["n_matches"] == {"a": 3, "b": 3, "occlusion": 0}
    assert set(deriv["representative"]) == set(deriv["pooled"])  # the match-weighted diagnostic of every quantity
    summaries = deriv["summaries"]
    for quantity in ("cutoff_hz", "median_freq_cpm", "vc_epsilon", "acf_zero_s", "gap_right"):
        assert summaries[quantity]["n_units"] > 0, quantity
        assert {"p05", "p25", "p50", "p75", "p95"} <= set(summaries[quantity]), quantity
    assert deriv["detection_gap"] == _GAP  # the reason, the bands and the results with one match left out
    gaps = deriv["possession_gap"]
    assert set(gaps["providers"]) == set(weights) and gaps["false_limits_per_100"] == [1, 4]
    for found in (gaps["pooled"], *gaps["providers"].values()):
        assert found["best_s"] == 2.0 and found["lead_se"] > 3.0 and len(found["curve"]) == len(d.POSSESSION_GAP_GRID)


def test_every_fallback_records_its_reason():
    # review A-32: a value that falls back (no units, a rule with no qualifying bin/gap) says so in derivation.json --
    # never a silent default
    a_df, b_df, occ_df = _complete_planted()
    deriv = _derive(a_df, b_df, occ_df.iloc[0:0])
    reasons = deriv["fallbacks"]["pooled"]
    assert all(f"min_observed_fraction.{fam}" in reasons for fam in d.COORD_METHOD_FAMILIES)
    complete = _derive(*_complete_planted())
    assert complete["fallbacks"]["pooled"] == {}  # the other side: nothing fell back
