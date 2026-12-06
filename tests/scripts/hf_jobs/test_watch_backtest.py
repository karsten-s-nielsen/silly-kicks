"""The watch's back-tests on the two saved campaigns (refit spec 8 d).

The fixture (`tests/fixtures/campaign_logs`, written by `scripts/make_campaign_log_fixture.py`) holds the parsed
records of `tf46_refit-d6bb375` (2026-11-20, the slow day) and `tf46_refit-3ec4b79` (2026-11-17, the reference day).
The cost record of the replay is the reference day's own: each unit's central cost is its 2026-11-17 time, and each
stage's profile is the median share of its units' time at each trial (spec 8 c). The numbers are those of
`D:\\Temp\\xshot187\\refit144\\cbt\\backtest_profile.py` (output `profile_1687.out`); a different number is a STOP for C
and the owner.
"""

from __future__ import annotations

import pytest

from scripts.hf_jobs.driver import DEFAULT_TIMEOUT_S
from tests.scripts.hf_jobs import _campaign_replay as R


@pytest.fixture(scope="module")
def reference():
    return R.load("3ec4b79")


@pytest.fixture(scope="module")
def costs(reference):
    return R.reference_costs([r for r in reference if r["rec"] == "ref"])


@pytest.fixture(scope="module")
def slow_day(costs):
    return R.replay(R.load("d6bb375"), costs)


@pytest.fixture(scope="module")
def reference_day(reference, costs):
    return R.replay([r for r in reference if r["rec"] != "ref"], costs)


def test_fixture_is_the_saved_campaigns():
    """Precondition: the two campaigns in full (266 and 407 jobs; 44 and 22 job logs; 12 timeout jobs)."""
    d6, ref = R.load("d6bb375"), R.load("3ec4b79")
    jobs = [r for r in d6 if r["rec"] == "job"]
    assert (len(jobs), sum(j["logged"] for j in jobs), sum(j["timeout"] for j in jobs)) == (266, 44, 12)
    rjobs = [r for r in ref if r["rec"] == "job"]
    assert (len(rjobs), sum(j["logged"] for j in rjobs)) == (407, 22)
    assert sum(r["rec"] == "ref" for r in ref) == 114


def test_backtest_2026_11_20_platform_report_at_minute_45_6(slow_day):
    """With r_break 1.69, the profile reading rule and the platform rule: the first platform decision comes at minute
    45.6, with 16.1 of 86.9 job-hours used, and 6 study and HPO units done (spec 8 d)."""
    stop = slow_day.first("platform")
    assert stop is not None
    assert round(stop.at / 60, 1) == 45.6
    assert (round(slow_day.job_hours(stop.at), 1), round(slow_day.total_job_hours(), 1)) == (16.1, 86.9)
    assert slow_day.units_done(stop.at) == 6
    report = slow_day.first("platform", "report")
    assert report is not None and report.at == stop.at


def test_backtest_2026_11_20_report_before_any_timeout(slow_day):
    """The platform report reaches the owner before any of the 12 timeout jobs hits its limit (minute 134 or later)."""
    report = slow_day.first("platform", "report")
    assert report is not None
    limits = sorted(j["started"] + DEFAULT_TIMEOUT_S for j in slow_day.jobs.values() if j["timeout"])
    assert len(limits) == 12 and round(limits[0] / 60) >= 134
    assert report.at < limits[0]


@pytest.mark.parametrize("day", ["slow_day", "reference_day"])
def test_backtest_failsafe_no_stop_before_first_unit_prints(day, request):
    """On both saved campaigns the fail-safe stops no job before that job's first unit prints."""
    rp = request.getfixturevalue(day)
    assert rp.first_print, "non-vacuous: the logged jobs print"
    early = [
        d
        for d in rp.decisions
        if d.rule == "failsafe" and (int(d.job_id) not in rp.first_print or d.at < rp.first_print[int(d.job_id)])
    ]
    assert early == []


def test_backtest_2026_11_17_no_stop(reference_day):
    """The reference day gives no stop: its platform median never stays above 1.69, and no job falls silent."""
    assert reference_day.units_read >= 100 and reference_day.medians, "non-vacuous: the units are read"
    assert max(m for _t, m in reference_day.medians) < 1.69
    assert [d for d in reference_day.decisions if d.kind == "stop_launching"] == []
