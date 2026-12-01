"""Critical-path launch order (refit spec 5.5): the launches of a step go first to the instance with the most
remaining central cost on its chain, by the cost record. The HPO instance's chain is the longest, so it is not left
behind a queue of short jobs; with no cost entry the order is the instance order, as before.
"""

from __future__ import annotations

from scripts import _stages as s
from scripts.hf_jobs.campaign import Instance
from scripts.hf_jobs.costs import Costs, StageCost, UnitCost
from scripts.hf_jobs.driver import decide
from tests.scripts.hf_jobs.test_hf_driver import _ctx, _realplan, _work


def _inst(job: str) -> Instance:
    return Instance(job, "public", "default", "mod", (), (), f"rk-{job}")


def _plan(tmp_path, *stages: tuple[str, list[str]], done: str | None = None) -> dict:
    """A real plan of a chain of stages (each needs the one before); ``done`` is run and reduced first."""
    defs, prev = [], ()
    for name, units in stages:
        defs.append(
            s.Stage(name=name, units=lambda c, u=units: list(u), work=_work(), needs=prev, reduce=lambda r, c: dict(r))
        )
        prev = (name,)
    ctx = _ctx(tmp_path, tuple(defs))
    if done is not None:
        st = ctx.pipeline.stage(done)
        for k in st.units(ctx):
            s.run_unit(ctx, st, k, worker="t")
        s.reduce_stage(ctx, done)
    return _realplan(ctx)


def _costs(entries: dict[tuple[str, str], dict[str, float]]) -> Costs:
    """The central costs given; every unit's limit cost is 60 s (the sizing is not what these tests read)."""
    stages = {
        key: StageCost(
            ratios=(1.0, 1.6, 4.87), units={u: UnitCost(limit_s=60.0, central_s=c) for u, c in units.items()}
        )
        for key, units in entries.items()
    }
    return Costs("measured", 300, stages, {})


def _order(insts, plans, costs) -> list[str]:
    d = decide(instances=insts, plans=plans, live_jobs=[], attempts=3, units_per_job=20, max_shards=12, costs=costs)
    return list(dict.fromkeys(lx.instance_id for lx in d.launches))


def test_hpo_instance_launches_first(tmp_path):
    study, hpo = _inst("study_job"), _inst("hpo_job")
    plans = {
        study.id: _plan(tmp_path / "a", ("study", ["s0", "s1"])),
        hpo.id: _plan(tmp_path / "b", ("extract", ["e0"]), ("hpo", ["h0"])),
    }
    costs = _costs({("study_job", "study"): {"s0": 600, "s1": 600}, ("hpo_job", "extract"): {"e0": 60},
                    ("hpo_job", "hpo"): {"h0": 9000}})  # fmt: skip
    assert _order([study, hpo], plans, costs) == [hpo.id, study.id]


def test_study_instances_before_short_stages(tmp_path):
    short, study = _inst("short_job"), _inst("study_job")
    plans = {
        short.id: _plan(tmp_path / "a", ("fit", ["f0"])),
        study.id: _plan(tmp_path / "b", ("study", ["s0", "s1", "s2"])),
    }
    costs = _costs({("short_job", "fit"): {"f0": 30}, ("study_job", "study"): {"s0": 600, "s1": 600, "s2": 600}})
    assert _order([short, study], plans, costs) == [study.id, short.id]


def test_order_is_by_remaining_chain_cost(tmp_path):
    """After the HPO's extract finishes, its hpo stage still outranks a study job: what counts is what remains."""
    study, hpo = _inst("study_job"), _inst("hpo_job")
    plans = {
        study.id: _plan(tmp_path / "a", ("study", ["s0", "s1"])),
        hpo.id: _plan(tmp_path / "b", ("extract", ["e0"]), ("hpo", ["h0"]), done="extract"),
    }
    costs = _costs({("study_job", "study"): {"s0": 600, "s1": 600}, ("hpo_job", "extract"): {"e0": 5000},
                    ("hpo_job", "hpo"): {"h0": 2000}})  # fmt: skip
    assert _order([study, hpo], plans, costs) == [hpo.id, study.id]  # 2,000 s remains against 1,200 s
    costs_short = _costs({("study_job", "study"): {"s0": 600, "s1": 600}, ("hpo_job", "extract"): {"e0": 5000},
                          ("hpo_job", "hpo"): {"h0": 100}})  # fmt: skip
    assert _order([study, hpo], plans, costs_short) == [study.id, hpo.id]  # the finished extract no longer counts


def test_without_cost_entries_the_order_is_the_instance_order(tmp_path):
    a, b = _inst("a_job"), _inst("b_job")
    plans = {a.id: _plan(tmp_path / "a", ("fit", ["f0"])), b.id: _plan(tmp_path / "b", ("fit", ["f0"]))}
    assert _order([a, b], plans, _costs({})) == [a.id, b.id]


def test_a_stage_the_cost_record_cannot_size_stops_the_run(tmp_path):
    """A unit that alone passes the margin needs a longer timeout_s: the decision is FATAL, never a crashed step."""
    hpo = _inst("hpo_job")
    plans = {hpo.id: _plan(tmp_path, ("hpo", ["h0"]))}
    huge = Costs("measured", 300, {("hpo_job", "hpo"): StageCost((1.0,), {"h0": UnitCost(9000.0, 9000.0)})}, {})
    d = decide(instances=[hpo], plans=plans, live_jobs=[], attempts=3, units_per_job=20, max_shards=12, costs=huge)
    assert d.fatal is not None and "timeout_s" in d.fatal[1] and d.launches == ()
