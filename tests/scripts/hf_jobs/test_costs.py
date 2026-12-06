"""The cost record and the job sizes derived from it (refit spec 5.1, 5.4, 8 f).

A job of a stage holds the most units, in sorted key order, whose summed limit costs over the stage's ``packing``,
times the worst ratio of the limits (spec 8 g; 4.87 unless the launcher passes the launch gate's), stay at or below
0.6 x the stage's limit (its ``timeout_s``, else 7,200 s). A unit that alone passes that margin needs a longer
``timeout_s``; the stage is refused, never silently split per unit.
"""

from __future__ import annotations

import math
import pathlib

import pytest

from scripts.hf_jobs.costs import (
    Costs,
    MissingCostError,
    StageCost,
    UnitCost,
    derive_sizing,
    load_costs,
)

_FIXTURE = pathlib.Path("tests/fixtures/costs_fixture.toml")


def _costs(n_units: int, limit_s: float, *, packing: int = 2, stage: str = "study") -> Costs:
    units = {f"u{i:03d}": UnitCost(limit_s=limit_s, central_s=limit_s / 2) for i in range(n_units)}
    sc = StageCost(ratios=(1.0, 1.6, 4.87), units=units, packing=packing)
    return Costs(state="measured", fuse_below_s=300, stages={("xshot_occurrence", stage): sc}, chains={})


def test_units_per_job_fills_the_margin():
    s = derive_sizing(_costs(4, 600), "xshot_occurrence", "study", [f"u{i:03d}" for i in range(4)], limit_s=7200)
    assert s.units_per_job == math.floor(7200 * 0.6 * 2 / (4.87 * 600)) == 2
    assert s.n_jobs == 2


def test_sizing_takes_the_ratio_it_is_given():
    keys = [f"u{i:03d}" for i in range(4)]
    c = _costs(4, 600)
    assert derive_sizing(c, "xshot_occurrence", "study", keys, limit_s=7200, worst_ratio=5.2).units_per_job == 2
    one_wide = _costs(4, 600, packing=1)
    assert derive_sizing(one_wide, "xshot_occurrence", "study", keys, limit_s=7200, worst_ratio=7.0).units_per_job == 1
    with pytest.raises(ValueError, match="timeout_s"):  # 600 s x 9.0 = 5,400 s > 0.6 x 7,200 s (spec 8 f)
        derive_sizing(c, "xshot_occurrence", "study", keys, limit_s=7200, worst_ratio=9.0)


def test_a_unit_alone_is_never_divided_by_packing():
    """Spec 8 f: the longest unit at the ratio of the limits takes at most 0.6 x the limit; packing puts units side
    by side on the box, it does not shorten one: 1,000 s x 4.87 = 4,870 s > 4,320 s even at packing 2."""
    with pytest.raises(ValueError, match="timeout_s"):
        derive_sizing(_costs(1, 1000, packing=2), "xshot_occurrence", "study", ["u000"], limit_s=7200)


def test_a_job_with_more_units_than_packing_is_sized_by_its_makespan():
    """3 units of 600 s at packing 2 run in two waves (1,200 s), not 900 s: at ratio 4.0 that is 4,800 s > 4,320 s,
    so a job holds 2 units (a summed-over-packing size would put 3 in it and overrun the margin)."""
    keys = [f"u{i:03d}" for i in range(4)]
    s = derive_sizing(_costs(4, 600), "xshot_occurrence", "study", keys, limit_s=7200, worst_ratio=4.0)
    assert (s.units_per_job, s.n_jobs) == (2, 2)


def test_job_load_is_the_list_scheduling_bound():
    from scripts.hf_jobs.costs import job_load

    assert job_load([600.0, 600.0], 2) == 600.0  # side by side
    assert job_load([600.0, 600.0, 600.0], 2) == 1200.0  # two waves
    assert job_load([100.0, 1000.0], 2) == 1000.0  # the longest unit bounds a job at or under packing
    assert job_load([600.0, 600.0, 600.0], 1) == 1800.0
    assert job_load([], 2) == 0.0


def test_long_unit_needs_timeout_s():
    c = _costs(1, 2000, packing=1)
    with pytest.raises(ValueError, match="timeout_s"):
        derive_sizing(c, "xshot_occurrence", "study", ["u000"], limit_s=7200)


def test_missing_cost_raises_missing_cost_error():
    with pytest.raises(MissingCostError) as e:
        derive_sizing(_costs(2, 600), "ghost_gk", "extract", ["a"], limit_s=7200)
    assert (e.value.job, e.value.stage) == ("ghost_gk", "extract")
    with pytest.raises(MissingCostError):
        _costs(2, 600).unit("xshot_occurrence", "study", "no_such_unit")


def test_no_one_job_per_unit_to_the_cap():
    """ADR-128 2026-11-03 fix 1: 22 study units of 600 s give 11 jobs (2 per job), not 22."""
    keys = [f"u{i:03d}" for i in range(22)]
    s = derive_sizing(_costs(22, 600), "xshot_occurrence", "study", keys, limit_s=7200)
    assert (s.units_per_job, s.n_jobs) == (2, 11)


def test_the_record_loads_with_every_field():
    c = load_costs(_FIXTURE)
    assert c.state == "measured" and c.fuse_below_s == 300
    st = c.stage("xshot_occurrence", "study")
    assert st.packing == 2 and st.ratios == (1.0, 1.6, 4.87) and st.profile == (0.4, 0.3, 0.3)
    assert st.measured_by.startswith("tf46_refit_measure-") and st.peak_rss_bytes == 4294967296
    assert c.unit("xshot_occurrence", "study", "single") == UnitCost(limit_s=600, central_s=300)
    assert c.chains["xshot_occurrence"] == 5400


def test_the_committed_record_is_the_format_only_state_until_measured():
    """Commit 1 carries the format with no stage; the measurement run writes the entries (commit 2)."""
    c = load_costs(pathlib.Path("scripts/hf_jobs/costs.toml"))
    assert c.state in ("format-only", "measured")
    if c.state == "format-only":
        assert c.stages == {} and c.chains == {}


def test_campaign_with_units_per_job_by_stage_is_refused(tmp_path):
    from scripts.hf_jobs import campaign as C

    text = pathlib.Path("scripts/hf_jobs/campaigns/cycle1.toml").read_text(encoding="utf-8")
    p = tmp_path / "c.toml"
    p.write_text(text + '\n[campaign.units_per_job_by_stage]\n"xsuccess/fit" = 3\n', encoding="utf-8")
    with pytest.raises(ValueError, match="units_per_job_by_stage"):
        C.load_campaign(p)
