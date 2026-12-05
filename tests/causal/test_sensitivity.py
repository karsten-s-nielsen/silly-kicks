"""TF-71 unmeasured-confounding sensitivity: the 11 pre-registered gates.

The ipw.R oracle (gate 2) compares the Python ZSB reimplementation against
tests/causal/fixtures/ipw_oracle.json, produced by an INDEPENDENT pinned-Docker R run
(tools/oracle/ipw/) — never the Python reimplementation itself.
"""

from __future__ import annotations

import json
import pathlib
import warnings
from typing import cast

import numpy as np
import pytest

from silly_kicks.causal import sensitivity as S

_FIX = json.loads((pathlib.Path(__file__).parent / "fixtures" / "ipw_oracle.json").read_text(encoding="utf-8"))


def _case(name):
    return next(c for c in _FIX["cases"] if c["name"] == name)


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    Z = (rng.uniform(size=n) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
    Y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.5 * Z + X[:, 0])))).astype(float)
    return Z, X, Y


_TRUE_LAMBDA = 0.69  # known confounder log-OR -> true Gamma = e^0.69 ~ 2.0; MUST be a gamma grid point


def _planted(seed, *, lam=_TRUE_LAMBDA, n=600):
    """A BINARY unmeasured confounder U (log-OR = lam) drives both Z and Y via X + lam*U; Y has NO Z
    term, so the true unconfounded ATT is 0. U is BINARY so the induced sensitivity Gamma = e^lam is
    DEFINED and finite. The propensity is fit on X only (U omitted) -> confounded."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 1))
    U = (rng.uniform(size=n) < 0.5).astype(float)
    eta = X[:, 0] + lam * U
    p = 1 / (1 + np.exp(-eta))
    Z = (rng.uniform(size=n) < p).astype(int)
    Y = (rng.uniform(size=n) < p).astype(float)
    return Z, X, Y, U


# --- gate 2: ipw.R reference oracle (full ATT path, incl AIPW) ---


def test_get_extrema_matches_ipw_r():
    for name in ("get_extrema_all_g0", "get_extrema_missing_g1"):
        c = _case(name)
        lo, hi = S._get_extrema(
            np.array(c["A"], float),
            np.array(c["Y"], float),
            np.array(c["fitted_prob"], float),
            c["gamma"],
            estimand_all=c["estimand_all"],
        )
        assert (lo, hi) == pytest.approx(tuple(c["expected"]), abs=1e-9)


def test_extrema_os_att_matches_ipw_r_noadjust():
    c = _case("os_att_g1_noadj")
    lo, hi = S._extrema_os_att(
        np.array(c["A"], float),
        np.array(c["X"], float),
        np.array(c["Y"], float),
        c["gamma"],
        reg_adjust=False,
        seed=0,
        fitted_prob=np.array(c["fitted_prob_flip"], float),
    )
    assert (lo, hi) == pytest.approx(tuple(c["expected"]), abs=1e-9)


def test_extrema_os_att_matches_ipw_r_aipw():
    c = _case("os_att_g1_aipw")
    lo, hi = S._extrema_os_att(
        np.array(c["A"], float),
        np.array(c["X"], float),
        np.array(c["Y"], float),
        c["gamma"],
        reg_adjust=True,
        seed=0,
        fitted_prob=np.array(c["fitted_prob_flip"], float),
        y_fitted=np.array(c["y_fitted"], float),
    )
    assert (lo, hi) == pytest.approx(tuple(c["expected"]), abs=1e-9)


# --- gate 3: ZSB percentile bootstrap determinism ---


def test_bootsens_att_deterministic():
    Z, X, Y = _toy()
    a = S._bootsens_att(Z.astype(float), X, Y, gamma=0.5, alpha=0.05, n_boot=50, reg_adjust=False, seed=7)
    b = S._bootsens_att(Z.astype(float), X, Y, gamma=0.5, alpha=0.05, n_boot=50, reg_adjust=False, seed=7)
    assert a == b
    assert a[0] <= a[1]


def _two_treated(n: int = 142):
    """The xShot causal toy's shape on the idsse half (owner ruling 2026-11-26, Part Deux's 78): 2 treated rows of
    142."""
    rng = np.random.default_rng(0)
    Z = np.zeros(n, dtype=int)
    Z[:2] = 1
    return Z, rng.normal(size=(n, 2)), (rng.uniform(size=n) < 0.1).astype(float)


def test_a_one_class_bootstrap_resample_is_refused_by_name():
    """Owner ruling 2026-11-26, Part Deux's 78: with few treated rows a with-replacement resample can hold one class,
    where the propensity
    refit cannot run (sklearn refused it with a bare ValueError). The bootstrap replays its own seeded draws first and
    refuses by name, with the counts, before any fit -- in the MSM band and in the E-value bootstrap alike."""
    Z, X, Y = _two_treated()
    with pytest.raises(S.DegenerateBootstrapError) as exc:
        S.sensitivity_analysis(Z, X, Y, gammas=(0.0, 0.5), n_boot=50, seed=0)
    e = exc.value
    assert isinstance(e, ValueError)  # a caller catching ValueError still catches it
    assert (e.n, e.n_treated, e.n_control, e.missing, e.n_boot, e.seed) == (142, 2, 140, "treated", 50, 0)
    assert 0 <= e.resample < 50 and "2 treated / 140 control" in str(e)
    with pytest.raises(S.DegenerateBootstrapError):
        S.e_value(Z, X, Y, n_boot=50, seed=0)


def test_the_refusal_names_the_resample_where_the_unguarded_bootstrap_breaks(monkeypatch):
    """The refusal replays the bootstrap's OWN seeded draws: with the refusal switched off, each bootstrap's propensity
    refit fails at exactly the resample the refusal names (a replay that drifted, e.g. to ``seed + 1``, would name
    another one). One fit per resample; `e_value` fits the full sample once before its loop."""
    Z, X, Y = _two_treated()
    with pytest.raises(S.DegenerateBootstrapError) as named:
        S.sensitivity_analysis(Z, X, Y, gammas=(0.0,), n_boot=50, seed=0)
    fits: list[int] = []
    real_fit = S.fit_propensity
    monkeypatch.setattr(S, "fit_propensity", lambda *a, **k: fits.append(1) or real_fit(*a, **k))
    monkeypatch.setattr(S, "_require_two_class_resamples", lambda *a, **k: None)  # the refusal switched off
    with pytest.raises(ValueError, match="at least 2 classes"):
        S._bootsens_att(Z.astype(float), X, Y, gamma=0.0, alpha=0.05, n_boot=50, reg_adjust=False, seed=0)
    assert len(fits) - 1 == named.value.resample  # the failing fit is that resample's
    fits.clear()
    with pytest.raises(ValueError, match="at least 2 classes"):
        S.e_value(Z, X, Y, n_boot=50, seed=0)
    assert len(fits) - 2 == named.value.resample  # the full-sample fit, then the resamples up to the failing one


def test_the_refusal_never_fires_where_every_resample_has_both_classes():
    """The other side of the band: a sample whose seeded resamples all hold both classes runs, unchanged."""
    Z, X, Y = _toy()
    r = S.sensitivity_analysis(Z, X, Y, gammas=(0.0, 0.5), n_boot=20, seed=0)
    assert r.msm_lo[0] <= r.msm_hi[0]


def _no_treated_event(n: int = 200):
    """A sample whose treated arm holds no Y = 1 (owner ruling 2026-11-27, Part Deux's 84): every event is a
    control's."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 1))
    Z = (rng.uniform(size=n) < 0.5).astype(int)
    Y = ((rng.uniform(size=n) < 0.3) & (Z == 0)).astype(float)
    assert Z.sum() > 50 and Y[Z == 0].sum() > 0 and Y[Z == 1].sum() == 0  # non-vacuous
    return Z, X, Y


def test_a_treated_arm_without_an_event_has_no_e_value():
    """Owner ruling 2026-11-27, Part Deux's 84: no treated Y = 1 makes the risk ratio 0 from a zero count (it raised
    ZeroDivisionError); the
    E-value is not estimable, refused by name, and `sensitivity_analysis` keeps the MSM band with the reason in the new
    `e_value_note` field (the caveats in `notes` stay as they are)."""
    Z, X, Y = _no_treated_event()
    with pytest.raises(S.EValueNotEstimableError, match="no treated row has Y = 1") as exc:
        S.e_value(Z, X, Y, n_boot=20, seed=0)
    assert isinstance(exc.value, ValueError) and exc.value.n_treated == int(Z.sum())
    assert exc.value.missing == "treated" and exc.value.n_control == int((Z == 0).sum())
    assert int(Z.sum()) != int((Z == 0).sum())  # non-vacuous: the message must print the treated count
    assert f"({int(Z.sum())} treated rows), so the risk ratio is 0 from a zero count" in str(exc.value)
    r = S.sensitivity_analysis(Z, X, Y, gammas=(0.0, 0.5), n_boot=20, seed=0)
    assert r.e_value_point is None and r.e_value_ci is None and r.rr is None and r.rr_ci is None
    assert r.msm_lo[0] <= r.msm_hi[0] and len(r.msm_lo) == 2  # the band stays
    assert r.e_value_note is not None and "no treated row has Y = 1" in r.e_value_note
    assert not any("no treated row" in note for note in r.notes)


def _no_control_event(n: int = 200):
    """A sample whose control arm holds no Y = 1 (owner ruling 2026-11-27, Part Deux's 85): every event is a treated
    row's."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 1))
    Z = (rng.uniform(size=n) < 0.5).astype(int)
    Y = ((rng.uniform(size=n) < 0.3) & (Z == 1)).astype(float)
    assert (Z == 0).sum() > 50 and Y[Z == 1].sum() > 0 and Y[Z == 0].sum() == 0  # non-vacuous
    return Z, X, Y


def test_a_control_arm_without_an_event_has_no_e_value():
    """Owner ruling 2026-11-27, Part Deux's 85, the mirror of its 84: no control Y = 1 makes the IPW control risk 0, so
    the risk ratio
    divides by a zero count (it returned a NaN E-value without a word); refused by name, the MSM band kept, the reason
    in `e_value_note`, and no NaN in the result."""
    Z, X, Y = _no_control_event()
    with pytest.raises(S.EValueNotEstimableError, match="no control row has Y = 1") as exc:
        S.e_value(Z, X, Y, n_boot=20, seed=0)
    assert exc.value.missing == "control" and exc.value.n_control == int((Z == 0).sum())
    assert exc.value.n_treated == int(Z.sum())
    assert int(Z.sum()) != int((Z == 0).sum())  # non-vacuous: the message must print the control count
    assert f"({int((Z == 0).sum())} control rows), so the risk ratio divides by a zero count" in str(exc.value)
    r = S.sensitivity_analysis(Z, X, Y, gammas=(0.0, 0.5), n_boot=20, seed=0)
    assert r.e_value_point is None and r.e_value_ci is None and r.rr is None and r.rr_ci is None
    assert r.msm_lo[0] <= r.msm_hi[0] and len(r.msm_lo) == 2  # the band stays
    assert r.e_value_note is not None and "no control row has Y = 1" in r.e_value_note


def test_an_outcome_without_any_event_names_the_treated_arm():
    """Owner rulings 2026-11-27, Part Deux's 84 and 85: with no event in either arm, the treated arm is checked
    first."""
    Z, X, _ = _no_treated_event()
    with pytest.raises(S.EValueNotEstimableError, match="no treated row has Y = 1") as exc:
        S.e_value(Z, X, np.zeros(len(Z)), n_boot=20, seed=0)
    assert exc.value.missing == "treated"


def _one_control_event(n: int = 200):
    """A sample with one control event (owner ruling 2026-11-27, Part Deux's 86): about 37 % of the resamples hold no
    control event."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 1))
    Z = (rng.uniform(size=n) < 0.5).astype(int)
    Y = ((rng.uniform(size=n) < 0.3) & (Z == 1)).astype(float)
    Y[np.flatnonzero(Z == 0)[0]] = 1.0
    assert Y[Z == 0].sum() == 1 and Y[Z == 1].sum() > 5  # non-vacuous
    return Z, X, Y


def test_a_resample_without_a_control_event_counts_as_infinite():
    """Owner ruling 2026-11-27, Part Deux's 86: a resample with a treated event and no control event has the risk ratio
    +inf, and it counts in
    the percentile bootstrap (as NaN, `np.nanquantile` skipped it, so the upper limit read finite)."""
    Z, X, Y = _one_control_event()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # numpy's inf - inf in the interpolation warns
        _, eci, rr, rr_ci, _ = S.e_value(Z, X, Y, n_boot=100, seed=0)
    assert np.isfinite(rr) and rr_ci[1] == np.inf  # more than 2.5 % of the resamples hold no control event
    assert np.isfinite(rr_ci[0]) and eci == (1.0 if rr_ci[0] <= 1.0 else S._ev(rr_ci[0]))


def test_the_risk_ratio_of_a_zero_control_risk():
    """Owner ruling 2026-11-27, Part Deux's 86: a resample with a treated event and no control event has the risk ratio
    +inf (it counts); one
    with no event in either arm (0/0) has no ratio, NaN, and stays out of the percentiles; no treated event gives 0."""
    assert S._risk_ratio(0.3, 0.1) == pytest.approx(3.0)
    assert S._risk_ratio(0.3, 0.0) == np.inf
    assert np.isnan(S._risk_ratio(0.0, 0.0))
    assert S._risk_ratio(0.0, 0.1) == 0.0


def test_the_bootstrap_calls_the_risk_ratio_rule():
    """Owner ruling 2026-11-27, Part Deux's 86 at the call site: on a 1 + 1 event sample with 20 resamples (seed 36) a
    0/0 resample stays out;
    counted as +inf it would move the lower limit from 0.2150 to 0.2723."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 1))
    Z = (rng.uniform(size=200) < 0.5).astype(int)
    Y = np.zeros(200)
    Y[np.flatnonzero(Z == 1)[0]] = 1.0
    Y[np.flatnonzero(Z == 0)[0]] = 1.0
    rr_ci = S.e_value(Z, X, Y, n_boot=20, seed=36)[3]
    assert rr_ci[0] == pytest.approx(0.2150052, abs=1e-6) and rr_ci[1] == np.inf


def _one_treated_event(n: int = 200):
    """A sample with one treated event (owner ruling 2026-11-28, Part Deux's 88): with few resamples every resample can
    lack it."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 1))
    Z = (rng.uniform(size=n) < 0.5).astype(int)
    Y = ((rng.uniform(size=n) < 0.3) & (Z == 0)).astype(float)
    Y[np.flatnonzero(Z == 1)[0]] = 1.0
    assert Y[Z == 1].sum() == 1 and Y[Z == 0].sum() > 5  # non-vacuous
    return Z, X, Y


def test_a_risk_ratio_limit_of_zero_has_an_infinite_e_value():
    """Owner ruling 2026-11-28, Part Deux's 88: with one treated event and 5 resamples (seed 19) every resample lacks
    it, so rr_ci is (0, 0);
    the E-value of a risk ratio 0 is +inf (RR and 1/RR alike), not a ZeroDivisionError."""
    assert S._ev(0.0) == np.inf
    Z, X, Y = _one_treated_event()
    _, eci, rr, rr_ci, _ = S.e_value(Z, X, Y, n_boot=5, seed=19)
    assert rr_ci == (0.0, 0.0) and np.isfinite(rr) and eci == np.inf


def test_the_bootstrap_quantile_keeps_infinity_as_a_value():
    """Owner ruling 2026-11-27, Part Deux's 86: numpy's linear interpolation gives NaN between two infinite order
    statistics (inf - inf); the
    helper gives +inf there, the lower value at an exact index, and numpy's own value where nothing is infinite."""
    inf, nan = np.inf, np.nan
    assert S._boot_quantile(np.array([1.0, inf, inf]), 0.5) == inf
    assert S._boot_quantile(np.array([1.0, 2.0, inf]), 0.5) == 2.0  # exact index 1: no interpolation toward inf
    assert S._boot_quantile(np.array([1.0, 2.0, inf]), 0.25) == 1.5
    assert S._boot_quantile(np.array([1.0, 2.0, inf, nan]), 0.75) == inf  # a 0/0 resample (NaN) stays out
    finite = np.random.default_rng(0).lognormal(size=999)
    finite[::7] = nan
    for q in (0.025, 0.975):
        assert S._boot_quantile(finite, q) == float(np.nanquantile(finite, q))  # bit for bit without an infinite value


# --- gate 3 (collapse): Gamma=1 -> point ---


def test_msm_gamma1_collapses_to_point():
    Z, X, Y = _toy()
    r = S.marginal_sensitivity(Z, X, Y, gammas=(0.0, 0.5, 1.0), n_boot=20, seed=1)
    assert r.gammas[0] == 0.0
    assert r.msm_lo[0] == r.ipw_att  # ipw_att IS lo[0] (exact, same assignment)
    # gamma=0 collapse: min == max in exact arithmetic; cumsum summation-order gives ~1e-15 float noise
    assert r.msm_lo[0] == pytest.approx(r.msm_hi[0], abs=1e-9)
    assert all(r.msm_lo[i] <= r.msm_hi[i] for i in range(len(r.gammas)))
    assert r.msm_lo[2] <= r.msm_lo[0] and r.msm_hi[2] >= r.msm_hi[0]
    assert r.e_value_point is None


# --- gate 1: E-value worked examples; gate 8: binary guard; gate 6: NO-GO both sides ---


def test_evalue_worked_examples():
    assert S._ev(3.9) == pytest.approx(7.263, abs=1e-3)
    assert S._ev(2.0) == pytest.approx(3.414, abs=1e-3)
    assert S._ev(1.0) == pytest.approx(1.0, abs=1e-12)
    assert S._ev(0.5) == S._ev(2.0)
    assert S._ev_ci_limit((0.8, 1.3)) == 1.0
    # owner ruling 2026-11-28, Part Deux's 89: the limit nearest 1 -- the upper one for a CI below 1 (protective), the
    # lower one above 1
    assert S._ev_ci_limit((0.4, 0.7)) == S._ev(0.7)
    assert S._ev_ci_limit((1.5, 3.0)) == S._ev(1.5)


def test_evalue_requires_binary_outcome():
    Z, X, _ = _toy()
    with pytest.raises(ValueError):
        S.e_value(Z, X, np.linspace(0, 5, len(Z)), target="att", n_boot=10, alpha=0.05, seed=0)


def test_agreement_predicate_both_sides():
    assert S._agreement_ok(0.10, 0.11, 0.05) is True
    assert S._agreement_ok(0.10, 0.30, 0.05) is False


def test_nogo_integration_all_sides():
    Z, X, Y = _toy()
    r = S.marginal_sensitivity(Z, X, Y, gammas=(0.0, 0.5), n_boot=20, seed=0)
    assert r.overlap_ok is True and r.agreement_ok is True and r.msm_go is True
    rng = np.random.default_rng(3)
    Xp = rng.normal(size=(200, 1)) * 6.0
    Zp = (rng.uniform(size=200) < 1 / (1 + np.exp(-Xp[:, 0]))).astype(int)
    Yp = (rng.uniform(size=200) < 0.3).astype(float)
    rp = S.marginal_sensitivity(Zp, Xp, Yp, gammas=(0.0, 0.5), n_boot=20, seed=0)
    assert rp.overlap_ok is False and rp.msm_go is False


# --- gate 5: fixture precondition; gate 4: coverage; gate 7: determinism; gate 9: AIPW; gate 10: purity ---


def test_planted_confounder_fixture_precondition():
    Z, X, Y, U = _planted(0)
    assert set(np.unique(U)) <= {0.0, 1.0}
    assert 0.2 < Z.mean() < 0.8
    ps, _ = S.fit_propensity(X, Z, seed=0)
    naive = S.estimate_att(Y, Z, ps, X).estimate
    assert abs(naive) > 0.02


def _coverage_rep(seed: int) -> int:
    """One planted-confounder replication: does the MSM CI at the true Gamma cover the true ATT (0)?

    Fully determined by ``seed`` (data + bootstrap), so the result is independent of execution order
    and the pooled coverage count is identical serial or parallel. Module-level + picklable so the
    joblib/loky workers in the coverage gate can call it."""
    Z, X, Y, _ = _planted(seed, lam=_TRUE_LAMBDA)
    r = S.sensitivity_analysis(Z, X, Y, gammas=(0.0, _TRUE_LAMBDA), n_boot=200, seed=seed)
    return int(r.msm_ci_lo[-1] <= 0.0 <= r.msm_ci_hi[-1])


@pytest.mark.slow
def test_planted_confounder_coverage():
    # 500 reps x 200-boot is the pre-registered gate (reps>=500, floor>=0.90, n_boot pinned). Each rep
    # is independent and seed-determined, so we fan the loop across cores: loky pins inner BLAS threads
    # (no oversubscription) and the summed coverage count is byte-identical to the serial loop. The
    # single pooled assertion stays in ONE test (pytest-split shards are separate machines; a pooled
    # statistic cannot span them) — parallelism is the only lever that keeps the invariant intact.
    from joblib import Parallel, delayed

    reps = 500
    results = cast("list[int]", Parallel(n_jobs=-1)(delayed(_coverage_rep)(seed) for seed in range(reps)))
    covered = sum(results)
    assert covered / reps >= 0.90


def test_result_determinism_seed():
    Z, X, Y, _ = _planted(0)
    a = S.sensitivity_analysis(Z, X, Y, gammas=(0.0, 0.5), n_boot=50, seed=1)
    b = S.sensitivity_analysis(Z, X, Y, gammas=(0.0, 0.5), n_boot=50, seed=1)
    c = S.sensitivity_analysis(Z, X, Y, gammas=(0.0, 0.5), n_boot=50, seed=2)
    assert a == b
    assert a.msm_lo == c.msm_lo and a.msm_hi == c.msm_hi and a.ipw_att == c.ipw_att
    assert (a.msm_ci_lo, a.msm_ci_hi) != (c.msm_ci_lo, c.msm_ci_hi)


def test_aipw_reduces_to_hajek_when_or_constant():
    Z, X, Y, _ = _planted(0)
    lo_h, hi_h = S._extrema_os_att(Z.astype(float), X, Y, 0.5, reg_adjust=False, seed=0)
    lo_a, hi_a = S._extrema_os_att(Z.astype(float), X, Y, 0.5, reg_adjust=True, seed=0, y_fitted=np.full(len(Z), 0.3))
    assert (lo_a, hi_a) == pytest.approx((lo_h, hi_h), abs=1e-12)


def test_purity_and_binary_fold():
    Z, X, Y, _ = _planted(0)
    Z0, X0, Y0 = Z.copy(), X.copy(), Y.copy()
    r = S.sensitivity_analysis(Z, X, Y, gammas=(0.0, 0.5), n_boot=20, seed=0)
    assert np.array_equal(Z, Z0) and np.array_equal(X, X0) and np.array_equal(Y, Y0)
    assert r.outcome_is_binary and r.e_value_point is not None and r.matched_rr is not None
    # owner ruling 2026-11-27, Part Deux's 84: the note is set only when the E-value is not estimable
    assert r.e_value_note is None
