"""Maintainer driver: derive Layer 3's headroom threshold from `openGoal`'s observed range.

TF-19 sign-off package S6. The derivation duty says: "state `openGoal`'s units and observed range
FIRST (a reader cannot currently tell whether 0.02 is generous or unreachable), then set the
threshold as a stated fraction of that range."

Units are settled in code: `_open_goal_fraction` returns the "Unobstructed share of the goal mouth
from the ball" -- a dimensionless fraction in [0, 1], NaN when the ball is on/behind the goal line.
This script supplies the OBSERVED range and multiplies by the pre-committed
`LAYER3_HEADROOM_RANGE_FRACTION`.

BOUNDARY, enforced below rather than merely described: this measures the MARGINAL distribution of
the SHIPPED feature. It does NOT run the ghost substitution and does NOT compute any delta -- that
is Layer 3's probe, which is PR-3b. The distinction is what keeps "derive the constant" from
silently becoming "run the experiment".

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus: one unit per match (the
shipped feature's values), then the report. Usage, on HF or locally:
  python -m scripts.derive_opengoal_range --dataset tracking_corpus \
      [--providers gradientsports] [--max-per-provider N] --run-all --out <DIR>
"""

from __future__ import annotations

import json
import sys

from scripts._stages import ItemStage, Param, Pipeline, Stage, main


def summarise(open_goal_values) -> dict:
    """Pure: the reported distribution + the derived threshold. No I/O, no loader."""
    import numpy as np

    from silly_kicks.gkdv._validate import LAYER3_HEADROOM_RANGE_FRACTION

    v = np.asarray(open_goal_values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError("no finite openGoal values -- refusing to derive a threshold from nothing")
    lo, hi = float(v.min()), float(v.max())
    observed_range = hi - lo
    return {
        "n": int(v.size),
        "units": "dimensionless open-goal-mouth fraction, constructively in [0, 1]",
        "min": lo,
        "p01": float(np.quantile(v, 0.01)),
        "median": float(np.median(v)),
        "p99": float(np.quantile(v, 0.99)),
        "max": hi,
        "observed_range": observed_range,
        "range_fraction": float(LAYER3_HEADROOM_RANGE_FRACTION),
        "layer3_headroom_threshold": observed_range * float(LAYER3_HEADROOM_RANGE_FRACTION),
    }


_ENGINE = "silly_kicks.gkdv._engine"


def _boundary() -> None:
    """The boundary, enforced: this derivation must never import the ghost-substitution engine.

    A property of the JOB's process, checked once at the entry with the extractor imported (as the pining main checked
    at its entry). A unit does not re-check: a shared test process (the read audit, a CI shard) also runs gkdv drivers
    and holds the engine for reasons of its own (`tests/scripts/test_derive_opengoal_range_boundary.py`)."""
    if _ENGINE in sys.modules:
        raise RuntimeError(
            "derivation must not import the ghost-substitution engine -- measuring the marginal "
            "distribution is NOT running Layer 3's probe (spec S6). A raise, not an assert: "
            "asserts vanish under -O, and this boundary must hold in every run."
        )


def _refs(ctx):
    from scripts._driver_sources import staged_source

    providers = [p for p in str(ctx.params["providers"]).split(",") if p]
    return staged_source(
        ctx.data_root, ctx.params["dataset"], providers=providers, max_per_provider=ctx.params["max_per_provider"]
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref)


def _work(item, ctx):
    """One match: the shipped feature's ``openGoal`` values (only the FEATURES of the extractor are read -- this
    measures the marginal distribution of a shipped feature, it does not train or probe anything)."""
    import numpy as np
    import pandas as pd

    from silly_kicks.tracking._xshot_occurrence import prepare_xshot_training_data

    feats, _labels, _groups = prepare_xshot_training_data(
        item.frames,
        item.actions,
        home_team_id=item.home_team_id,  # type: ignore[arg-type]  -- loader yields `object`
    )
    if "openGoal" not in feats.columns:
        return None  # "ran, produced nothing"
    return pd.DataFrame({"open_goal": np.asarray(feats["openGoal"], dtype=float)})


def _reduce(results, ctx):
    import pandas as pd

    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"open_goal": []})


def _report(key, ctx):
    from scripts._stages import FileSet

    out = summarise(ctx.upstream("matches")["open_goal"].tolist())
    out["run_commit"] = ctx.prov["commit"]
    out["run_tree_dirty"] = ctx.prov["dirty"]
    out["run_tree_state"] = ctx.prov.get("tree_state")
    return FileSet({"opengoal_distribution.json": json.dumps(out, indent=2).encode("utf-8")})


PIPELINE = Pipeline(
    name="derive_opengoal_range",
    module="scripts.derive_opengoal_range",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("providers", str, "gradientsports", help="comma-separated providers"),
        Param("max_per_provider", int, None, help="the first N matches per provider (stem order)"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            reduce=_reduce,
            params=("providers", "max_per_provider"),
            uses_dataset=True,
        ),
        Stage(
            name="report", units=lambda ctx: ["only"], work=_report, needs=("matches",), reduce=lambda r, ctx: r["only"]
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    from silly_kicks.tracking._xshot_occurrence import prepare_xshot_training_data  # noqa: F401 -- the closure checked

    _boundary()
    raise SystemExit(main(PIPELINE))
