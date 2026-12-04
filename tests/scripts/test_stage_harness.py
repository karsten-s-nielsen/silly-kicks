"""The stage harness's reader of a stored run (`recorded_context`; refit 4.144.0, owner ruling 55).

A stage's generation name holds the code identity of the tree that ran it, so a later tree cannot address a stored
run through `make_context`. The production oracle reads a full-corpus run again from a tree that has changed since."""

from __future__ import annotations

import pytest

from scripts._stages import Param, Pipeline, Stage, done_results, int_key, make_context
from tests.scripts._stage_harness import PROV, recorded_context, run_in_process

_CHAIN = ("gen", "twice", "final")  # the output stage and every stage it reads


def _only(name, work, needs) -> Stage:
    return Stage(name=name, units=lambda ctx: ["only"], work=work, needs=needs, reduce=lambda r, ctx: r["only"])


PIPELINE = Pipeline(
    name="recorded",
    module=__name__,
    params=(Param("n_items", int, 12),),
    stages=(
        Stage(
            name="gen",
            units=lambda ctx: [int_key(i) for i in range(int(ctx.params["n_items"]))],
            work=lambda key, ctx: {"i": int(key)},
            reduce=lambda r, ctx: {"sum": sum(v["i"] for v in r.values())},
            params=("n_items",),
        ),
        _only("twice", lambda key, ctx: {"v": 2 * ctx.upstream("gen")["sum"]}, ("gen",)),
        _only("final", lambda key, ctx: {"v": ctx.upstream("twice")["v"] + 1}, ("twice",)),
        Stage(name="aside", units=lambda ctx: ["only"], work=lambda key, ctx: {}),  # the output stage does not read it
    ),
    output="final",
)


def test_a_recorded_context_reads_a_finished_run_from_another_tree(tmp_path):
    ran = run_in_process(PIPELINE, ["--n-items", "5"], store=tmp_path / "store", data_root=None)
    other = make_context(PIPELINE, ran.params, {**PROV, "code_identity": "u" * 40}, store=ran.store, data_root=None)
    assert all(other.tokens[s] != ran.tokens[s] for s in _CHAIN)  # non-vacuity: another tree names other generations
    ctx = recorded_context(PIPELINE, tmp_path / "store")
    assert {s: ctx.tokens[s] for s in _CHAIN} == {s: ran.tokens[s] for s in _CHAIN}
    assert ctx.params["n_items"] == 5  # the recorded parameter, not the default (12): the unit list depends on it
    assert ctx.upstream("final") == ran.upstream("final") == {"v": 21} and ctx.summary("gen") == ran.summary("gen")
    assert "aside" not in ctx.tokens
    assert list(done_results(ctx, "gen")) == list(done_results(ran, "gen")) and len(done_results(ctx, "gen")) == 5
    # a generation whose reduce failed (its inputs are recorded, it has no output) is not a finished run
    failed = tmp_path / "store" / PIPELINE.name / "final" / ("0" * 16)
    failed.mkdir()
    (failed / "_inputs.json").write_text("{}", encoding="utf-8")
    assert recorded_context(PIPELINE, tmp_path / "store").tokens == ctx.tokens


def test_a_recorded_context_refuses_a_store_that_holds_no_single_finished_run(tmp_path):
    with pytest.raises(ValueError, match="one finished run"):
        recorded_context(PIPELINE, tmp_path / "store")  # none
    for n in ("5", "6"):
        run_in_process(PIPELINE, ["--n-items", n], store=tmp_path / "store", data_root=None)
    with pytest.raises(ValueError, match="one finished run"):
        recorded_context(PIPELINE, tmp_path / "store")  # two: the reader never picks one
