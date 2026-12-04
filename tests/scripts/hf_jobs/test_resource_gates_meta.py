"""The anti-rot twins of the resource gates: each check, run on a shim that breaks its rule, must fail.

A gate whose check cannot fail guards nothing. Each test here hands the check of ``test_resource_gates.py`` an
implementation (or a population) that breaks the rule the gate pins, and asserts that the check reports it.
"""

from __future__ import annotations

import dataclasses

from scripts import _input_contract as ic
from scripts.hf_jobs.costs import MARGIN, Costs, Sizing, StageCost, UnitCost, derive_sizing
from scripts.hf_jobs.driver import _cached_reader, decide
from tests.scripts.hf_jobs import test_resource_gates as G


def _one_stage(units: dict[str, float], packing: int = 1) -> Costs:
    st = StageCost((1.0, 1.6, 4.87), {k: UnitCost(v, v / 2) for k, v in units.items()}, packing=packing)
    return Costs("measured", 300, {("job", "stage"): st}, {})


def test_meta_few_big_jobs_fails_on_one_unit_per_job():
    record = _one_stage({f"u{i}": 300.0 for i in range(6)}, packing=2)

    def one_per_job(costs, job, stage, keys, **kw):
        return Sizing(units_per_job=1, n_jobs=len(keys))

    assert G.check_few_big_jobs(record, {("job", "stage"): 7200}) == []  # the real sizing fills the jobs
    assert G.check_few_big_jobs(record, {("job", "stage"): 7200}, sizing=one_per_job)


def test_meta_long_unit_fails_without_timeout_s():
    record = _one_stage({"u0": 2000.0})
    assert G.check_long_units_declare_timeout_s(record, {("job", "stage"): 7200})  # no timeout_s: 7,200 s
    assert G.check_long_units_declare_timeout_s(record, {("job", "stage"): 16234}) == []  # the declared limit


def test_meta_inner_parallel_fails_on_a_five_slot_pool():
    stages = {
        ("job", "study"): dataclasses.make_dataclass("S", [("inner_parallel", bool), ("inner_width", int)])(True, 5)
    }
    assert G.check_inner_parallel_fills_the_box(lambda rec, cpus: 5, stages)
    assert G.check_inner_parallel_fills_the_box(G.real_inner_workers, stages) == []


def test_meta_cost_entry_fails_on_a_stage_without_one():
    record = _one_stage({"u0": 300.0})
    assert G.check_every_stage_has_a_cost_entry(record, [("job", "stage"), ("job", "new_stage")])
    assert G.check_every_stage_has_a_cost_entry(record, [("job", "stage")]) == []


def test_meta_cross_commit_fails_on_a_changed_input_with_the_same_identity():
    def blind(module):
        return lambda params: {"code": "fixed", "lock": "fixed"}

    assert G.check_cross_commit_identity(blind, ["scripts.train_xsuccess"])
    assert G.check_cross_commit_identity(ic.code_declaration, ["scripts.train_xsuccess"]) == []


def test_meta_critical_path_fails_when_a_short_stage_launches_before_the_hpo(tmp_path):
    def instance_order(**kw):
        d = decide(**kw)
        order = [i.id for i in kw["instances"]]
        return dataclasses.replace(d, launches=tuple(sorted(d.launches, key=lambda lx: order.index(lx.instance_id))))

    assert G.check_critical_path_first(instance_order, tmp_path / "shim")
    assert G.check_critical_path_first(decide, tmp_path / "real") == []


def test_meta_plan_cache_and_fusing_fail_on_a_stale_cache_and_a_lone_short_stage(tmp_path):
    def forever(read, cache, generation):  # keeps the first plan, whatever the generation
        def cached(inst):
            if inst.id not in cache:
                cache[inst.id] = read(inst)
            return cache[inst.id]

        return cached

    def no_fusing(**kw):
        costs = kw.pop("costs")
        return decide(**kw, costs=dataclasses.replace(costs, fuse_below_s=0))

    stale = G.check_plan_cache_and_fusing(forever, decide, tmp_path / "a")
    lone = G.check_plan_cache_and_fusing(_cached_reader, no_fusing, tmp_path / "b")
    assert any("generation" in v for v in stale) and any("next stage" in v for v in lone)


def test_meta_one_extract_fails_on_two_extracts_with_one_build_key(tmp_path):
    tokens = lambda inst: G.real_tokens(inst, tmp_path)  # noqa: E731
    assert G.check_one_extract_per_job_type(lambda module, stage: False, tokens, G.CAMPAIGNS[0])


def test_meta_image_build_context_fails_on_a_data_path_and_a_secret_mount():
    from tests.test_job_image import DOCKERFILE, IGNORE, check_image_build_context

    ignore, dockerfile = IGNORE.read_text(encoding="utf-8"), DOCKERFILE.read_text(encoding="utf-8")
    assert check_image_build_context(ignore + "!tests/datasets/\n", dockerfile)  # a data path in the context
    secret = dockerfile.replace("RUN if [", "RUN --mount=type=secret,id=hf_token if [", 1)
    assert secret != dockerfile and check_image_build_context(ignore, secret)  # a secret mount
    assert check_image_build_context(ignore, dockerfile) == []


def test_meta_image_digest_fails_on_a_stale_digest():
    from scripts.hf_jobs.preflight import Check, check_lock

    def label_blind(commit, *, run, registry_api):
        return Check("lock", True, "resolves")

    assert G.check_image_digest_equals_the_lock(label_blind)
    assert G.check_image_digest_equals_the_lock(check_lock) == []


def test_meta_one_margin_rule_fails_on_another_margin():
    def wider(costs, job, stage, keys, **kw):
        return derive_sizing(costs, job, stage, keys, **{**kw, "margin": 0.65})

    assert MARGIN == 0.6
    assert G.check_one_margin_rule(wider)
    assert G.check_one_margin_rule() == []
