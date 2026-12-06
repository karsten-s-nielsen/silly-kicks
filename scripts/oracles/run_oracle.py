"""The production-scale oracle run (refit spec 9): one unit per unit of the oracle's input (a staged match), the
old and the new implementation run on it and compared bit for bit. The output is one row per unit: equal, or the
first differing column and row; an oracle that is not bitwise means its change does not land (the owner decides).

    python -m scripts.oracles.run_oracle --oracle <name> --dataset <staged dataset> --store <store> --run-all

An oracle whose old side is an old commit (``OracleSpec.entry``) needs ``--old-checkout <that commit>``: the runner
fetches it from ``origin`` (it stops when it cannot: the owner decides), checks it out outside the tree, runs the old
side there in its own process, and compares the two sides' outputs as written to parquet.
"""

from __future__ import annotations

import functools
import json
import pathlib
import tempfile
from typing import Any

import pandas as pd

from scripts._old_checkout import checkout_outside, run_old_side
from scripts._parquet_bytes import read_parquet_file
from scripts._stages import FileSet, ItemStage, Param, Pipeline, main
from scripts.oracles import registry as oracles
from scripts.oracles.compare import first_difference

_PARAMS = (
    Param("oracle", str, None, required=True, help="the oracle's name (scripts/oracles/registry.py ORACLES)"),
    Param("dataset", str, None, required=True, help="the staged dataset the oracle reads"),
    Param("old_checkout", str, None, help="the old commit an oracle runs its old side from"),
)


def _refs(ctx) -> list[Any]:
    return list(oracles.resolve(oracles.spec(ctx.params["oracle"]).refs)(ctx))


def _load(ref, ctx):
    return oracles.resolve(oracles.spec(ctx.params["oracle"]).load)(ref, ctx)


@functools.cache
def _old_checkout_dir(commit: str) -> pathlib.Path:
    """The old commit's checkout outside the tree, made once per process."""
    return checkout_outside(commit)


def _checkout_sides(spec, unit, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The old side from the old commit's checkout, the new side in this process, each on the same parquet inputs;
    both outputs as read back from the parquet each side wrote."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        inputs = []
        for i, arg in enumerate(args):
            arg.to_parquet(folder / f"in{i}.parquet")
            inputs.append(folder / f"in{i}.parquet")
        run_old_side(_old_checkout_dir(spec.old), spec.entry, inputs, folder / "old.parquet")
        same_inputs = [read_parquet_file(p) for p in inputs]
        oracles.resolve(spec.new)(unit, *same_inputs).to_parquet(folder / "new.parquet")
        return read_parquet_file(folder / "old.parquet"), read_parquet_file(folder / "new.parquet")


def _unit_work(item, ctx) -> pd.DataFrame:
    """One unit's row (an item stage's unit result is a table): equal, or the first difference."""
    spec = oracles.spec(ctx.params["oracle"])
    flag = ctx.params.get("old_checkout")
    unit, *args = item
    if spec.entry is not None:
        if flag != spec.old:
            raise ValueError(f"oracle {spec.name!r} runs its old side from {spec.old}: pass --old-checkout {spec.old}")
        old_out, new_out = _checkout_sides(spec, unit, args)
    else:
        if flag is not None:
            raise ValueError(f"oracle {spec.name!r} has no old checkout; drop --old-checkout")
        old_out, new_out = oracles.resolve(spec.old)(unit, *args), oracles.resolve(spec.new)(unit, *args)
    diff = first_difference(old_out, new_out)
    return pd.DataFrame({"unit": [str(unit)], "equal": [diff is None], "first_difference": [diff]})


def _reduce(results, ctx) -> FileSet:
    """``oracle.json``: the unit count, the equal count and every differing unit with its first difference."""
    rows = pd.concat([results[k] for k in sorted(results)], ignore_index=True).to_dict("records")
    summary = {
        "oracle": ctx.params["oracle"],
        "n_units": len(rows),
        "n_equal": sum(bool(r["equal"]) for r in rows),
        "differences": [{**r, "equal": bool(r["equal"])} for r in rows if not r["equal"]],
    }
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    return FileSet({"oracle.json": text.encode("utf-8")})


PIPELINE = Pipeline(
    name="run_oracle",
    module="scripts.oracles.run_oracle",
    params=_PARAMS,
    stages=(
        ItemStage(
            name="compare",
            refs=_refs,
            key=lambda ref: str(ref.stem if hasattr(ref, "stem") else ref),
            load=_load,
            work=_unit_work,
            reduce=_reduce,
            params=("oracle", "old_checkout"),
            uses_dataset=True,
            max_failures=0,
        ),
    ),
    output="compare",
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
