"""The gates that pin the decided resource fixes (refit spec 7), each over the committed code and campaigns.

Each gate is a check function that returns its violations, run here on the real implementation. Its anti-rot twin in
``test_resource_gates_meta.py`` runs the same check on a shim that breaks the rule and asserts that it fails. While the
committed cost record (``scripts/hf_jobs/costs.toml``) is ``format-only``, the gates read the complete record of
``tests/fixtures/costs_fixture.toml``; once the measurement run writes the committed record, they read that.
"""

from __future__ import annotations

import importlib
import math
import pathlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from scripts import _input_contract as ic
from scripts._stages import DEFAULT_PACKING
from scripts.hf_jobs import campaign as C
from scripts.hf_jobs.costs import MARGIN, WORST_RATIO, Costs, StageCost, UnitCost, derive_sizing, job_load, load_costs
from scripts.hf_jobs.driver import DEFAULT_TIMEOUT_S, Launch, _cached_reader, _job_spec, decide
from scripts.hf_jobs.registry import spec_for

CAMPAIGNS = tuple(
    p
    for p in (pathlib.Path(f"scripts/hf_jobs/campaigns/{n}.toml") for n in ("tf46_refit", "cycle1", "tf46_attribution"))
    if p.exists()
)
FIXTURE = pathlib.Path("tests/fixtures/costs_fixture.toml")
#: The trainers whose compute stages reuse across commits (refit spec 5.9).
CROSS_COMMIT = ("scripts.train_xshot_occurrence", "scripts.train_xcross_attempt", "scripts.train_xsuccess")
#: The job types whose instances share one extract (refit spec 5.2).
SHARED_EXTRACT_JOBS = ("xshot_occurrence", "xcross_attempt")
CPUS = 8  # a cpu-upgrade box

# ---- the population ---------------------------------------------------------------------------------------------


def campaign_stages() -> dict[tuple[str, str], Any]:
    """``{(job, stage): Stage}`` over every job of the committed campaigns."""
    out: dict[tuple[str, str], Any] = {}
    for path in CAMPAIGNS:
        for job in C.load_campaign(path).jobs:
            sp = spec_for(job.job)
            module = getattr(sp, "pipeline", None) or sp.module
            for st in importlib.import_module(module).PIPELINE.stages:
                out.setdefault((job.job, st.name), st)
    return out


def stage_limits(stages: Mapping[tuple[str, str], Any]) -> dict[tuple[str, str], int]:
    """The limit of each stage: its declared ``timeout_s``, else ``DEFAULT_TIMEOUT_S`` (refit spec 5.4)."""
    return {k: int(getattr(st, "timeout_s", None) or DEFAULT_TIMEOUT_S) for k, st in stages.items()}


def cost_record() -> Costs:
    committed = load_costs()
    return committed if committed.state == "measured" else load_costs(FIXTURE)


# ---- the checks -------------------------------------------------------------------------------------------------


def check_few_big_jobs(
    record: Costs, limits: Mapping[tuple[str, str], int], sizing: Callable = derive_sizing, ratio: float = WORST_RATIO
) -> list[str]:
    """Each job holds the most units that fit the margin: no chunk overruns it, and one more unit per job would."""
    out = []
    for (job, stage), st in sorted(record.stages.items()):
        if len(st.units) < 2 or (job, stage) not in limits:
            continue
        keys = sorted(st.units)
        limit = limits[(job, stage)]
        try:
            s = sizing(record, job, stage, keys, limit_s=limit, worst_ratio=ratio)
        except ValueError:
            continue  # a unit alone past the margin: the timeout_s gate's case
        budget, u = MARGIN * limit, s.units_per_job
        unit_s = [st.units[k].limit_s for k in keys]
        if any(job_load(unit_s[i : i + u], st.packing) * ratio > budget for i in range(0, len(unit_s), u)):
            out.append(f"{job}/{stage}: a job of {u} units overruns {MARGIN} x {limit} s")
        if u < len(keys) and all(
            job_load(unit_s[i : i + u + 1], st.packing) * ratio <= budget for i in range(0, len(unit_s), u + 1)
        ):
            out.append(f"{job}/{stage}: {u} units per job, but {u + 1} fit the margin")
        if s.n_jobs != math.ceil(len(keys) / u):
            out.append(f"{job}/{stage}: {s.n_jobs} jobs for {len(keys)} units of {u}")
    return out


def check_long_units_declare_timeout_s(
    record: Costs, limits: Mapping[tuple[str, str], int], ratio: float = WORST_RATIO
) -> list[str]:
    """Spec 8 f: the longest unit at the ratio of the limits takes at most 0.6 x the stage's limit."""
    out = []
    for (job, stage), st in sorted(record.stages.items()):
        if (job, stage) not in limits or not st.units:
            continue
        longest = max(u.limit_s for u in st.units.values())
        if longest * ratio > MARGIN * limits[(job, stage)]:
            need = math.ceil(longest * ratio / MARGIN)
            out.append(
                f"{job}/{stage}: {longest} s x {ratio} > {MARGIN} x {limits[(job, stage)]} s; timeout_s >= {need}"
            )
    return out


def check_inner_parallel_fills_the_box(
    inner_workers: Callable[[Mapping[str, Any], int], int], stages: Mapping[tuple[str, str], Any], cpus: int = CPUS
) -> list[str]:
    """A packed inner_parallel stage's job runs one pool over the whole box (refit spec 5.1)."""
    out = []
    for (job, stage), st in sorted(stages.items()):
        if not getattr(st, "inner_parallel", False):
            continue
        rec = {
            "name": stage,
            "inner_parallel": True,
            "inner_width": getattr(st, "inner_width", 1),
            "packing": DEFAULT_PACKING,
            "timeout_s": getattr(st, "timeout_s", None),
            "token": "t",
        }
        got = inner_workers(rec, cpus)
        if DEFAULT_PACKING > 1 and got != cpus:
            out.append(f"{job}/{stage}: a packed job's pool has {got} slots on {cpus} CPUs")
    return out


def check_every_stage_has_a_cost_entry(record: Costs, population: Iterable[tuple[str, str]]) -> list[str]:
    return [f"{job}/{stage}: no cost record entry" for job, stage in sorted(set(population) - set(record.stages))]


def check_cross_commit_identity(declare_for: Callable[[str], Callable], modules: Sequence[str]) -> list[str]:
    """A changed module of a trainer's closure, with the same version, must move its declared identity."""
    out = []
    real = ic._file_sha
    for mod in modules:
        target = f"{mod.replace('.', '/')}.py"
        ic.clear_digest_cache()
        before = declare_for(mod)({})
        ic._file_sha = lambda rel, target=target: "mutated" if rel == target else real(rel)  # type: ignore[assignment]
        try:
            ic.clear_digest_cache()
            after = declare_for(mod)({})
        finally:
            ic._file_sha = real  # type: ignore[assignment]
            ic.clear_digest_cache()
        if before == after:
            out.append(f"{mod}: a changed {target} keeps the identity")
    return out


def check_critical_path_first(decide_fn: Callable, tmp_path: pathlib.Path) -> list[str]:
    """The HPO instance launches before a short stage that comes first in the instance order (refit spec 5.5)."""
    from tests.scripts.hf_jobs.test_launch_order import _costs, _inst, _plan

    short, hpo = _inst("short_job"), _inst("hpo_job")
    plans = {short.id: _plan(tmp_path / "a", ("fit", ["f0"])), hpo.id: _plan(tmp_path / "b", ("hpo", ["h0"]))}
    costs = _costs({("short_job", "fit"): {"f0": 30}, ("hpo_job", "hpo"): {"h0": 9000}})
    d = decide_fn(
        instances=[short, hpo], plans=plans, live_jobs=[], attempts=3, units_per_job=20, max_shards=12, costs=costs
    )
    first = d.launches[0].instance_id if d.launches else None
    return [] if first == hpo.id else [f"the first launch is {first}, not the HPO instance"]


def check_plan_cache_and_fusing(cached_reader: Callable, decide_fn: Callable, tmp_path: pathlib.Path) -> list[str]:
    """A changed generation reads the plan again; a short stage runs in its next stage's job (refit spec 5.6)."""
    from tests.scripts.hf_jobs.test_driver_steps import _chain_costs, _chain_plan, _open_plan
    from tests.scripts.hf_jobs.test_hf_driver import _inst

    out = []
    inst, plan, reads = _inst(), _open_plan(tmp_path / "p"), []
    gens = iter(["g1", "g2"])
    reader = cached_reader(lambda i: reads.append(i.id) or plan, {}, lambda i: next(gens))
    reader(inst)
    reader(inst)
    if len(reads) != 2:
        out.append("a changed generation kept the cached plan")
    d = decide_fn(
        instances=[inst], plans={inst.id: _chain_plan(tmp_path / "c")}, live_jobs=[], attempts=3, units_per_job=20,
        max_shards=12, costs=_chain_costs(),
    )  # fmt: skip
    if [lx.stages for lx in d.launches] != [("prep", "study")]:
        out.append(f"the short stage launched as {[lx.stages for lx in d.launches]}, not with its next stage")
    return out


def check_one_extract_per_job_type(
    is_shared: Callable[[str, str], bool], tokens_of: Callable[[Any], Mapping[str, str]], campaign: pathlib.Path
) -> list[str]:
    """The instances of a job type with one extract build key run one extract (refit spec 5.2) -- per
    `detection_off` set: a control's extract is its own (refit 4.144.0), so a job type has one extract build key
    for its G fits and one for its controls."""
    out = []
    insts = [i for i in C.instances(C.load_campaign(campaign), "c" * 40) if i.job in SHARED_EXTRACT_JOBS]
    for job in SHARED_EXTRACT_JOBS:
        for off in sorted({i.detection_off for i in insts if i.job == job}):
            mine = [i for i in insts if i.job == job and i.detection_off == off]
            keys = {tokens_of(i)["extract"] for i in mine}
            if len(mine) > 1 and len(keys) == 1 and not is_shared(mine[0].module, "extract"):
                out.append(f"{job}: {len(mine)} instances with one extract build key run {len(mine)} extracts")
            if len(keys) != 1:
                out.append(
                    f"{job} (detection_off {list(off)}): {len(keys)} extract build keys across {len(mine)} instances"
                )
    return out


def check_one_margin_rule(
    sizing: Callable = derive_sizing, limit_s: int = 7200, ratio: float = WORST_RATIO
) -> list[str]:
    """Both sides of the one margin: a unit at 0.61 x the limit at the worst ratio is refused, one at 0.59 is not."""
    out = []
    for share, admitted in ((0.61, False), (0.59, True)):
        unit = share * limit_s / ratio
        rec = Costs("measured", 300, {("j", "s"): StageCost((1.0,), {"u": UnitCost(unit, unit)})}, {})
        try:
            sizing(rec, "j", "s", ["u"], limit_s=limit_s, worst_ratio=ratio)
            ok = True
        except ValueError:
            ok = False
        if ok != admitted:
            out.append(f"a unit at {share} x the limit was {'admitted' if ok else 'refused'}")
    return out


# ---- the real implementations -----------------------------------------------------------------------------------


def real_inner_workers(rec: Mapping[str, Any], cpus: int) -> int:
    from tests.scripts.hf_jobs.test_hf_driver import _COMMIT, _campaign, _FakeStore, _inst

    plan = {"pipeline": "p", "stages": [dict(rec)]}
    launch = Launch("i", (str(rec["name"]),), (0, 1), "run", cpus, ("u0",), keyed=False)
    spec = _job_spec(_campaign(), _COMMIT, _inst(), launch, plan, store=_FakeStore())
    assert spec is not None
    return int(spec.inner_workers)


def real_tokens(inst: Any, root: pathlib.Path) -> Mapping[str, str]:
    from scripts._stages import LocalStore, build_parser, make_context

    pipeline = importlib.import_module(inst.module).PIPELINE
    ns = build_parser(pipeline).parse_args([*inst.args, "--plan", "--store", str(root)])
    params = {p.name: getattr(ns, p.name) for p in pipeline.params}
    prov = {"commit": "c" * 40, "tree_state": "clean", "code_identity": "c" * 40}
    return dict(make_context(pipeline, params, prov, store=LocalStore(root), data_root=None).tokens)


def real_is_shared(module: str, stage: str) -> bool:
    return bool(importlib.import_module(module).PIPELINE.stage(stage).shared)


# ---- the gates --------------------------------------------------------------------------------------------------


def test_gate_few_big_jobs():
    record, limits = cost_record(), stage_limits(campaign_stages())
    assert check_few_big_jobs(record, limits) == []
    sized = [k for k, st in record.stages.items() if len(st.units) >= 2 and k in limits]
    assert sized, "non-vacuous: the record sizes stages of more than one unit"


def test_gate_long_unit_declares_timeout_s():
    stages = campaign_stages()
    assert check_long_units_declare_timeout_s(cost_record(), stage_limits(stages)) == []
    hpo = stages[("xsuccess", "hpo")]
    assert int(hpo.timeout_s) > DEFAULT_TIMEOUT_S  # non-vacuous: the HPO's unit needs, and declares, a longer limit


def test_gate_inner_parallel_fills_the_box():
    stages = campaign_stages()
    assert check_inner_parallel_fills_the_box(real_inner_workers, stages) == []
    assert any(getattr(st, "inner_parallel", False) for st in stages.values())  # non-vacuous


def test_gate_every_heavy_stage_has_a_cost_entry():
    population = campaign_stages()
    assert len(population) >= 51  # the 10 job types of the release campaign
    assert check_every_stage_has_a_cost_entry(cost_record(), population) == []


def test_gate_cross_commit_identity():
    assert check_cross_commit_identity(ic.code_declaration, CROSS_COMMIT) == []


def test_gate_critical_path_first(tmp_path):
    assert check_critical_path_first(decide, tmp_path) == []


def test_gate_plan_cache_and_fusing(tmp_path):
    assert check_plan_cache_and_fusing(_cached_reader, decide, tmp_path) == []


def test_gate_one_extract_per_job_type(tmp_path):
    assert check_one_extract_per_job_type(real_is_shared, lambda i: real_tokens(i, tmp_path), CAMPAIGNS[0]) == []


def test_gate_one_margin_rule():
    assert check_one_margin_rule() == []


def check_image_digest_equals_the_lock(check_lock: Callable[..., Any]) -> list[str]:
    """Preflight admits the image whose lock label is the launched commit's lock, and refuses a stale one."""
    from scripts.hf_jobs import image
    from tests.scripts.hf_jobs.test_preflight import _ImageRegistry, _uv_ok

    lock, out = image.lock_sha256("HEAD"), []
    if not check_lock("HEAD", run=_uv_ok, registry_api=_ImageRegistry(lock)).ok:
        out.append("the image built from this commit's lock was refused")
    if check_lock("HEAD", run=_uv_ok, registry_api=_ImageRegistry("9" * 64)).ok:
        out.append("an image built from another lock (a stale digest) was admitted")
    return out


def test_gate_image_digest_equals_the_lock():
    from scripts.hf_jobs import preflight

    assert check_image_digest_equals_the_lock(preflight.check_lock) == []


def test_gate_image_build_context():
    from tests.test_job_image import DOCKERFILE, IGNORE, check_image_build_context

    ignore, dockerfile = IGNORE.read_text(encoding="utf-8"), DOCKERFILE.read_text(encoding="utf-8")
    assert check_image_build_context(ignore, dockerfile) == []
