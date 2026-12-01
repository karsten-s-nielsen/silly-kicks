"""The win-probability fit-split oracle (refit spec 5.8b and 9): the one-unit fit (the reference) against the
``folds`` + ``fit`` stages, on each StatsBomb open-data release's pooled match shards (the units and the loading of
:mod:`scripts.oracles.chronological_strength`). Both sides run with the same fixed context, so the bundles' bytes
compare directly; a fold run's completion order is not the key order on the new side.
"""

from __future__ import annotations

from types import SimpleNamespace

from scripts.oracles.chronological_strength import load, refs

#: A completion order other than the key order: the ``folds`` reduce, not the run, orders the folds.
COMPLETION_ORDER = ("3", "5", "1", "4", "2")


class _Context(SimpleNamespace):
    """The parts of a stage context the fit reads: upstream outputs, params, provenance, tokens, a summary."""

    def upstream(self, name):
        return self.outputs[name]

    def summary(self, name):
        return {"n_units": len(self.outputs["refs"]["refs"]), "n_failed": 0, "n_excluded": 0}


def context(pooled) -> _Context:
    """A fixed context over ``pooled``: one release, its matches as the refs, a fixed provenance and token."""
    match_ids = sorted({str(g) for g in pooled["game_id"]})
    return _Context(
        outputs={
            "refs": {"competitions": [[43, 106]], "refs": [{"match_id": m} for m in match_ids]},
            "extract": pooled,
        },
        params={"dataset": "sb_open"},
        prov={"commit": "oracle", "dirty": False, "tree_state": "oracle"},
        tokens={"extract": "oracle-extract"},
    )


def split_files(pooled, order=None) -> dict:
    """The ``folds`` units (in ``order``, default the key order), their reduce, then the ``fit`` unit."""
    from scripts import train_win_probability as twp

    ctx = context(pooled)
    keys = [str(k) for k in range(1, twp._N_FOLD_UNITS + 1)]
    results = {k: twp._fold_work(k, ctx) for k in (order or keys)}
    ctx.outputs["folds"] = twp._folds_reduce(results, ctx)
    return dict(twp._fit_work("only", ctx).files)


def old(unit, pooled) -> dict:
    from tests.oracles._reference.win_probability_fit import fit_work_reference

    return {} if pooled is None else dict(fit_work_reference("only", context(pooled)).files)


def new(unit, pooled) -> dict:
    return {} if pooled is None else split_files(pooled, COMPLETION_ORDER)


__all__ = ["COMPLETION_ORDER", "context", "load", "new", "old", "refs", "split_files"]
