"""Cheaper driver steps (refit spec 5.6).

1. The driver keeps an instance's plan with the bucket generation it was read at (a fingerprint of the instance's
   store listing, taken BEFORE the read), and reads the plan again only when the generation changes.
2. A stage whose central cost is under ``fuse_below_s`` runs in the job of the next stage of its instance, on the
   same box: one launch with both stages. The driver reads such a job as in flight for both stages, a FATAL on it
   blocks both, and its units are charged to its first stage.
"""

from __future__ import annotations

import dataclasses

from scripts import _stages as s
from scripts.hf_jobs.costs import Costs, StageCost, UnitCost
from scripts.hf_jobs.driver import _fatal_block, _job_spec, _manifest_for, decide
from tests.scripts import _parity as P
from tests.scripts.hf_jobs.test_hf_driver import (
    _COMMIT,
    _campaign,
    _ctx,
    _FakeStore,
    _fatal_rec,
    _inst,
    _LaunchRecorder,
    _ManifestStore,
    _realplan,
    _running,
    _step,
    _work,
)

# ---- 1. the plan cache, keyed by the bucket generation --------------------------------------------------------


def _open_plan(tmp_path) -> dict:
    return _realplan(_ctx(tmp_path, (s.Stage(name="extract", units=lambda c: ["a", "b"], work=_work()),)))


def _steps(n: int, inst, read, generation, cache: dict) -> None:
    for _ in range(n):
        _step(
            _campaign(),
            instances=[inst],
            read_plan=read,
            live_records=lambda: [],
            launch_fn=_LaunchRecorder(),
            plan_cache=cache,
            bucket_generation=generation,
        )


def test_plan_read_once_per_generation(tmp_path):
    inst, plan, reads = _inst(), _open_plan(tmp_path), []

    def read(i):
        reads.append(i.id)
        return plan

    _steps(3, inst, read, lambda i: "g1", {})
    assert reads == [inst.id]


def test_changed_generation_reads_the_plan_again(tmp_path):
    inst, plan, reads = _inst(), _open_plan(tmp_path), []
    gens = iter(["g1", "g1", "g2", "g2"])

    def read(i):
        reads.append(i.id)
        return plan

    _steps(4, inst, read, lambda i: next(gens), {})
    assert reads == [inst.id, inst.id]  # read at g1, kept at g1, read at g2, kept at g2


def test_the_generation_is_taken_before_the_read(tmp_path):
    """A write that lands DURING the read moves the generation; the next step must read again, never keep a plan
    filed under the generation from before that write."""
    inst, plan, reads = _inst(), _open_plan(tmp_path), []
    state = {"gen": "g1"}

    def read(i):
        reads.append(i.id)
        state["gen"] = "g2"  # a unit result written while the plan subprocess ran
        return plan

    _steps(3, inst, read, lambda i: state["gen"], {})
    assert reads == [inst.id, inst.id]  # g1 read (gen moved to g2), g2 read, g2 kept


def test_without_a_generation_every_step_reads(tmp_path):
    """A listing that fails (or an API without one) gives no generation: the plan is read each step, as before."""
    inst, plan, reads = _inst(), _open_plan(tmp_path), []

    def read(i):
        reads.append(i.id)
        return plan

    _steps(3, inst, read, lambda i: None, {})
    assert reads == [inst.id] * 3


def test_the_default_generation_hashes_the_listing_of_both_stores():
    """The real generation: the recursive listing (path, xet hash) of the run key, and of the shared key when set."""
    from scripts.hf_jobs.driver import _bucket_generation

    class Entry:
        def __init__(self, path, xet, kind="file"):
            self.path, self.xet_hash, self.type = path, xet, kind

    class Api:
        def __init__(self, files):
            self.files, self.prefixes = files, []

        def list_bucket_tree(self, bucket, prefix: str = "", recursive=None):
            self.prefixes.append(prefix)
            return [Entry(p, x) for p, x in self.files if p.startswith(prefix)] + [Entry(prefix + "d", "", "directory")]

    inst = _inst()
    files = [("rk/a.json", "h1"), ("rk/b.json", "h2"), ("other/c.json", "h3")]
    api = Api(files)
    g1 = _bucket_generation(api, "ns/b")(inst)
    assert api.prefixes == ["rk/"]
    assert _bucket_generation(Api(list(reversed(files))), "ns/b")(inst) == g1  # listing order does not matter
    assert _bucket_generation(Api([*files[:1], ("rk/b.json", "h9"), files[2]]), "ns/b")(inst) != g1  # content
    assert _bucket_generation(Api([*files, ("rk/new.json", "h4")]), "ns/b")(inst) != g1  # a new file
    assert _bucket_generation(Api([*files, ("other/new.json", "h4")]), "ns/b")(inst) == g1  # another run key
    shared = dataclasses.replace(inst, shared_key="camp-0123456-shared")
    api2 = Api([*files, ("camp-0123456-shared/x.json", "h5")])
    g_shared = _bucket_generation(api2, "ns/b")(shared)
    assert api2.prefixes == ["rk/", "camp-0123456-shared/"] and g_shared != g1
    assert _bucket_generation(object(), "ns/b")(inst) is None  # an API without a listing: no generation

    class Failing(Api):
        def list_bucket_tree(self, *a, **k):
            raise OSError("429")

    assert _bucket_generation(Failing([]), "ns/b")(inst) is None


# ---- 2. short stages fuse with the next stage ---------------------------------------------------------------


def _chain_plan(tmp_path, n_next: int = 2) -> dict:
    """prep (2 units) -> study (``n_next`` units)."""
    stages = (
        s.Stage(name="prep", units=lambda c: ["p0", "p1"], work=_work(), reduce=lambda r, c: dict(r)),
        s.Stage(
            name="study",
            units=lambda c, n=n_next: [f"s{i}" for i in range(n)],
            work=_work(),
            needs=("prep",),
            reduce=lambda r, c: dict(r),
        ),
    )
    return _realplan(_ctx(tmp_path, stages))


def _chain_costs(prep_central: float = 40.0, study_limit: float = 200.0, n_next: int = 2) -> Costs:
    ratios = (1.0, 1.6, 4.87)
    prep = StageCost(ratios, {u: UnitCost(prep_central * 2, prep_central) for u in ("p0", "p1")})
    study = StageCost(ratios, {f"s{i}": UnitCost(study_limit, study_limit / 2) for i in range(n_next)})
    return Costs("measured", 300, {("job", "prep"): prep, ("job", "study"): study}, {})


def _decide(plan, costs, live=()):
    inst = _inst()
    return inst, decide(
        instances=[inst], plans={inst.id: plan}, live_jobs=list(live), attempts=3, units_per_job=20, max_shards=12,
        costs=costs,
    )  # fmt: skip


def test_short_stage_fuses_with_its_next_stage(tmp_path):
    inst, d = _decide(_chain_plan(tmp_path), _chain_costs())
    assert [(lx.stages, lx.shard, lx.keyed, lx.keys) for lx in d.launches] == [
        (("prep", "study"), (0, 1), False, ("p0", "p1"))
    ]
    spec = _job_spec(_campaign(), _COMMIT, inst, d.launches[0], _chain_plan(tmp_path / "b"), store=_FakeStore())
    assert spec is not None and spec.stages == ("prep", "study") and spec.shard_keys_path is None


def test_a_stage_at_or_over_the_threshold_launches_alone(tmp_path):
    _, d = _decide(_chain_plan(tmp_path), _chain_costs(prep_central=150.0))  # 2 x 150 s = 300 s, not under 300 s
    assert [lx.stages for lx in d.launches] == [("prep",)]


def test_no_fuse_when_the_next_stage_needs_more_than_one_job(tmp_path):
    """A fused job runs its second stage whole; a stage the record sizes into several jobs keeps its own launches."""
    _, d = _decide(_chain_plan(tmp_path, n_next=8), _chain_costs(study_limit=600.0, n_next=8))
    assert [lx.stages for lx in d.launches] == [("prep",)]


def test_no_fuse_without_cost_entries(tmp_path):
    _, d = _decide(_chain_plan(tmp_path), Costs("format-only", 300, {}, {}))
    assert [lx.stages for lx in d.launches] == [("prep",)]


def test_a_fused_job_is_in_flight_for_both_stages(tmp_path):
    """Mid-job the first stage is reduced and the second is ready: the job runs it, so nothing else launches."""
    ctx = _ctx(
        tmp_path,
        (
            s.Stage(name="prep", units=lambda c: ["p0", "p1"], work=_work(), reduce=lambda r, c: dict(r)),
            s.Stage(name="study", units=lambda c: ["s0", "s1"], work=_work(), needs=("prep",),
                    reduce=lambda r, c: dict(r)),
        ),
    )  # fmt: skip
    prep = ctx.pipeline.stage("prep")
    for k in prep.units(ctx):
        s.run_unit(ctx, prep, k, worker="t")
    s.reduce_stage(ctx, "prep")
    inst = _inst()
    fused = _running(inst, "prep-study")
    _, d = _decide(_realplan(ctx), _chain_costs(), live=[fused])
    assert d.launches == ()
    _, d0 = _decide(_chain_plan(tmp_path / "b"), _chain_costs(), live=[fused])
    assert d0.launches == ()  # nor is the first stage launched again while the fused job runs


def test_a_fatal_fused_job_blocks_both_stages(tmp_path):
    inst = _inst()
    plan = _chain_plan(tmp_path)
    assert _fatal_block([inst], {inst.id: plan}, [_fatal_rec(inst, "prep-study")], frozenset()) is not None


def test_a_fused_jobs_units_are_charged_to_its_first_stage(tmp_path):
    inst = _inst()
    plan = _chain_plan(tmp_path)
    token = next(st["token"] for st in plan["stages"] if st["name"] == "prep")
    store = _ManifestStore()
    from scripts.hf_jobs.driver import by_job_rel

    store.files[by_job_rel(plan, "prep", token, "j1")] = b'["p0", "p1"]'
    job = {**_running(inst, "prep-study"), "id": "j1"}
    got = _manifest_for(job, {(inst.run_key, inst.variant): (inst, plan)}, lambda i: store)
    assert got is not None and got[1]["name"] == "prep" and got[2] == ["p0", "p1"]


def test_fused_stages_give_byte_equal_unit_outputs(tmp_path):
    """The toy chain gen -> folds -> final, run as one job (`--stages gen,folds,final`) and as three jobs: every
    unit result and stage output is byte-equal."""
    mod, args = "tests.scripts._toy_pipeline", ("--n-items", "6")
    data = tmp_path / "data"
    data.mkdir()
    fused, apart = tmp_path / "fused", tmp_path / "apart"
    P.cli(mod, fused, data, args, "--stages", "gen,folds,final", "--workers", "2", "--inner-workers", "2")
    for st in ("gen", "folds", "final"):
        P.cli(mod, apart, data, args, "--stages", st, "--workers", "2", "--inner-workers", "2")
    got, want = P.outputs(fused), P.outputs(apart)
    assert got == want
    assert len(got) >= 6 + 3 + 1  # non-vacuous: 6 gen, 3 folds and 1 final result, plus the stage outputs


def test_a_stop_stage_is_never_fused_with_the_next(tmp_path):
    """C GEP-IMPL-109c: a measured instance's stop stage runs alone: the stage after it never runs (spec 8 b)."""
    plan = _chain_plan(tmp_path)
    inst = dataclasses.replace(_inst(), stop_after="prep", measure_units=("p0", "p1"))
    d = decide(
        instances=[inst], plans={inst.id: plan}, live_jobs=[], attempts=3, units_per_job=20, max_shards=12,
        costs=_chain_costs(),
    )  # fmt: skip
    assert d.launches and all(lx.stages == ("prep",) for lx in d.launches)
    _i, fused = _decide(plan, _chain_costs())
    assert any(lx.stages == ("prep", "study") for lx in fused.launches)  # non-vacuous: the same record fuses otherwise
