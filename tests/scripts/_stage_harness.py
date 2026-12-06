"""In-process stage runner for unit tests of migrated pipelines (ADR-128).

``run_in_process`` walks a pipeline's stages in DAG order and runs every unit through the REAL
``_stages.run_unit`` / ``reduce_stage`` (checksummed results, ItemStage via ``for_each``), without the
executor's worker subprocesses -- so a unit test exercises the module's stage functions in milliseconds.
The executor itself, and W1N1-vs-W2N2 parity, are covered by ``tests/scripts/hf_jobs/test_executor.py``
and the ``test_parity_*`` files.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

from scripts._stages import (
    FileSet,
    ItemStage,
    LocalStore,
    RunContext,
    StageIncompleteError,
    build_parser,
    make_context,
    reduce_stage,
    run_unit,
    sorted_units,
)

PROV = {"commit": "t" * 40, "tree_state": "clean", "dirty": False, "code_identity": "t" * 40}


def strings_as_object(df: Any) -> Any:
    """``df`` with each column of pandas 3's default string dtype (``str``: a ``StringDtype`` whose missing value is
    NaN) as ``object``, the pandas 2 form. Under pandas 3 a parquet read and a scalar string assignment give ``str``
    where an in-memory load under pandas 2 keeps ``object``; the content is the same (ADR-057, the declared pandas
    span). The nullable ``string`` dtype (``<NA>``) is a deliberate dtype and stays as it is."""
    import pandas as pd

    def _default_str(dtype: Any) -> bool:
        return isinstance(dtype, pd.StringDtype) and dtype.na_value is not pd.NA

    cols = {c: object for c in df.columns if _default_str(df[c].dtype)}
    return df.astype(cols) if cols else df


def params_from_args(pipeline, args: list[str]) -> dict:
    """The pipeline parameters exactly as the uniform CLI would parse ``args``."""
    ns = build_parser(pipeline).parse_args([*args, "--plan", "--store", "unused"])
    return {p.name: getattr(ns, p.name) for p in pipeline.params}


def run_in_process(pipeline, args: list[str], *, store, data_root, prov=None) -> RunContext:
    """Run every stage; raises ``StageIncompleteError`` at the first stage whose reduce refuses."""
    ctx = make_context(
        pipeline,
        params_from_args(pipeline, args),
        prov or PROV,
        store=LocalStore(pathlib.Path(store)),
        data_root=data_root,
    )
    for st in pipeline.stages:
        refs = st.ref_map(ctx) if isinstance(st, ItemStage) else {}
        for key in sorted_units(ctx, st):
            run_unit(ctx, st, key, worker="test", ref=refs.get(key))
        reduce_stage(ctx, st.name)
    return ctx


def recorded_context(pipeline, store, *, data_root=None, prov=None) -> RunContext:
    """A context over the ONE finished run ``store`` holds, for a tree that is not the one that ran it.

    A generation's name holds the run's code identity, so `make_context` on a later tree names other generations.
    Here each stage's generation is the one its consumer RECORDED (``_inputs.json``), from the output stage back, and
    the parameters are the recorded ones over the pipeline's defaults. A stage the output stage does not read has no
    generation. Raises ``ValueError`` unless the store holds exactly one finished run of the output stage."""
    root = pathlib.Path(store) / pipeline.name
    assert pipeline.output is not None, f"{pipeline.name} declares no output stage"
    finished = sorted(p.parent.name for p in (root / pipeline.output).glob("*/_output.sha256"))
    if len(finished) != 1:
        raise ValueError(f"{pipeline.name}: {store} must hold one finished run of {pipeline.output!r}, not {finished}")
    # the declared defaults (a required parameter has none: the run recorded it)
    defaults = {p.name: (False if p.flag else p.default) for p in pipeline.params}
    tokens, params, todo = {pipeline.output: finished[0]}, defaults, [pipeline.output]
    while todo:
        stage = todo.pop()
        recorded = json.loads((root / stage / tokens[stage] / "_inputs.json").read_text(encoding="utf-8"))
        params.update(recorded["params"])
        if recorded.get("dataset"):
            params[pipeline.stage(stage).dataset_param] = recorded["dataset"]["name"]
        for name, token in recorded["upstream"].items():
            if tokens.setdefault(name, token) != token:
                raise ValueError(f"{pipeline.name}: two stages of the run read different generations of {name!r}")
            todo.append(name)
    return RunContext(pipeline, params, dict(prov or PROV), LocalStore(pathlib.Path(store)), data_root, {}, tokens)


def failure_of(ctx: RunContext, stage: str, key: str = "only") -> str:
    """The recorded error of a failed unit (its ``.failed.json``)."""
    raw = ctx.store.read_bytes(f"{ctx.generation(stage)}/{key}.failed.json")
    return json.loads(raw)["error"] if raw else ""


def export(ctx: RunContext, dest: pathlib.Path) -> pathlib.Path:
    """Write the pipeline output FileSet into ``dest`` and return it."""
    assert ctx.pipeline.output is not None, f"{ctx.pipeline.name} declares no output stage"
    out = ctx.upstream(ctx.pipeline.output)
    assert isinstance(out, FileSet)
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in out.files.items():
        (dest / name).write_bytes(data)
    return dest


def stage_declares(stage, params) -> dict[str, Any]:
    """The constants ``stage`` declares for ``params`` (its unit token's own inputs); a stage with none fails."""
    assert stage.declare is not None, f"stage {stage.name!r} declares no constants"
    return stage.declare(params)


__all__ = [
    "PROV",
    "StageIncompleteError",
    "export",
    "failure_of",
    "params_from_args",
    "recorded_context",
    "run_in_process",
    "stage_declares",
]
