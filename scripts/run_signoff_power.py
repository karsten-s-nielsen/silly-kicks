"""Maintainer driver: the TF-19 sign-off power curves (ICC + ATT).

Produces the two curves S6.4 needs to become signable:

* the **ICC** power curve at all three ``ICC_ANCHORS`` -- discharging S6.1's registered precondition
  ("the gate is registered only if detection at the anchor ... is >= 0.8"), which shipped in PR-3 as
  a docstring promise no code could keep;
* the **ATT** power curves at all three ``ATT_RELATIVE_ANCHORS`` for BOTH Layer 2 outcomes, from
  which ``N_MIN_MATCHED`` is taken as the MAXIMUM of the two (``Y_close_attempt`` has the lower base
  rate, so an ``N_min`` derived on ``Y_attempt`` alone would be anti-conservative for the outcome
  the decider's row 7 fires on).

FIREWALL (spec S5.1): this script NEVER estimates an ATT on the observed outcome. `att_power_curve`
accepts no outcome vector at all -- only an `InjectionSpec` recipe it draws from itself -- so Layer
2's real contrast stays unread until PR-3b. Do not add an "and also report the observed ATT" flag.

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus: the Layer 2 spells are one unit
per match (sharded and resumable, which is what the separate spells driver bought on the DGX), then the analysis.
The ICC leg reads the per-action arm values of a finished `build_gkdv_arm_values` run, declared by the job as a
campaign input (``[[jobs.campaign_inputs]]``) and named by ``--arm-values``; its provenance is that input's run key,
path and sha256. Usage, on HF or locally:

  python -m scripts.run_signoff_power --dataset tracking_corpus [--providers gradientsports] \
      [--arm-values arm_values_delta_das.parquet] [--seed 0] --run-all --out <DIR>
"""

from __future__ import annotations

import json

from scripts._parquet_bytes import read_parquet_file
from scripts._stages import ItemStage, Param, Pipeline, Stage, main


def build_design_matrix(spells, confounders):
    """Assemble ``X``, failing LOUD on an unusable column rather than inside sklearn.

    MEASURED: ``fit_propensity`` on an X carrying one all-NaN column raises
    ``ValueError: Input X contains NaN. LogisticRegression does not accept missing value`` -- which
    names no column and surfaces deep in a corpus run. Silently DROPPING the column would be worse
    still: it would weaken the registered design with no record.

    The check covers PARTIAL non-finiteness too, not merely all-NaN columns. sklearn rejects a
    single NaN cell, and every row belongs to some cluster, so a resample will eventually include
    it -- meaning a partially-NaN confounder fails the run just as surely as a dead one, only later
    and with a message that names nothing. Dropping the offending ROWS is equally rejected: it would
    silently redefine the estimation sample, which is a design change, not error handling.
    """
    import numpy as np

    missing = [c for c in confounders if c not in spells.columns]
    if missing:
        raise ValueError(f"design matrix: confounders absent from spells: {missing}")
    counts = {
        c: int((~np.isfinite(spells[c].to_numpy(dtype=float))).sum())
        for c in confounders
        if not np.isfinite(spells[c].to_numpy(dtype=float)).all()
    }
    if counts:
        n = len(spells)
        detail = ", ".join(f"{c}: {k}/{n} non-finite" for c, k in sorted(counts.items()))
        raise ValueError(
            f"design matrix: confounders carry non-finite values ({detail}). fit_propensity would "
            "raise 'Input X contains NaN' without naming them, part-way through the run. Fix the "
            "confounder join upstream -- do not drop rows here, that would change the design."
        )
    return spells.loc[:, list(confounders)].to_numpy(dtype=float)


def _refs(ctx):
    from scripts._driver_sources import staged_source

    providers = [p for p in str(ctx.params["providers"]).split(",") if p]
    return staged_source(
        ctx.data_root, ctx.params["dataset"], providers=providers, max_per_provider=ctx.params["max_per_provider"]
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref)


def _spells_work(item, ctx):
    """One match's Layer 2 spells with their confounders (None: "ran, produced no spell")."""
    from silly_kicks.causal import build_opportunities, layer2_config
    from silly_kicks.causal._confounders import join_layer2_confounders

    sp = build_opportunities(
        item.frames, item.actions, home_team_id=item.home_team_id, model_metadata={}, config=layer2_config({})
    )
    if not len(sp):
        return None
    return join_layer2_confounders(sp, frames=item.frames, actions=item.actions, home_team_id=item.home_team_id)


def _spells_reduce(results, ctx):
    import pandas as pd

    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _arm_values(name: str):
    """The declared campaign input whose path ends in ``name`` (its table and its identity)."""

    from scripts._driver_sources import declared_campaign_inputs, read_campaign_artifact

    hits = [d for d in declared_campaign_inputs() if str(d["path"]).endswith(name)]
    if len(hits) != 1:
        raise ValueError(f"--arm-values {name}: the job declares {len(hits)} campaign inputs of that name, not one")
    d = hits[0]
    table = read_parquet_file(read_campaign_artifact(d["run_key"], d["path"], sha256=d["sha256"]))
    return table, {"run_key": d["run_key"], "path": d["path"], "sha256": d["sha256"]}


def _report(key, ctx):
    from scripts._stages import FileSet
    from silly_kicks._group_metrics import icc_power_curve
    from silly_kicks.causal import LAYER2_CONFOUNDERS
    from silly_kicks.causal.power import InjectionSpec, att_power_curve
    from silly_kicks.gkdv._validate import ATT_RELATIVE_ANCHORS, ICC_ANCHORS

    seed = ctx.params["seed"]
    spells = ctx.upstream("spells")
    upstream = {}
    X = build_design_matrix(spells, LAYER2_CONFOUNDERS)
    Z = spells["Z"].to_numpy(dtype=int)
    clusters = spells["game_id"].to_numpy()
    sizes = tuple(int(s) for s in (500, 1000, 2000, 4000, 8000) if s <= len(spells))
    n_treated = int(Z.sum())
    prevalence = float(Z.mean()) if len(Z) else 0.0
    att: dict[str, dict] = {}
    for outcome in ("Y_attempt", "Y_close_attempt"):
        base_rate = float(spells[outcome].mean())
        att[outcome] = {"base_rate": base_rate, "anchors": {}}
        for anchor in ATT_RELATIVE_ANCHORS:
            att[outcome]["anchors"][str(anchor)] = att_power_curve(
                Z=Z,
                injection=InjectionSpec(base_rate=base_rate, relative_effect=float(anchor)),
                X=X,
                clusters=clusters,
                sizes=sizes,
                n_replicates=200,
                rng_seed=seed,
            )

    def _n_min(outcome: str) -> int | None:
        curve = att[outcome]["anchors"]["0.15"]
        ok = [curve["matched_n_by_size"][s] for s in sizes if curve["power_by_size"][s] >= 0.80]
        return min(ok) if ok else None

    per_outcome = {o: _n_min(o) for o in ("Y_attempt", "Y_close_attempt")}
    resolved = [v for v in per_outcome.values() if v is not None]
    n_min = max(resolved) if len(resolved) == len(per_outcome) else None
    icc = None
    if ctx.params["arm_values"]:
        av, upstream["arm_values"] = _arm_values(ctx.params["arm_values"])
        for col in ("arm_value", "keeper_key", "game_id"):
            if col not in av.columns:
                raise ValueError(f"--arm-values table missing required column {col!r}")
        av = av.dropna(subset=["arm_value", "keeper_key", "game_id"])
        icc = icc_power_curve(
            av["arm_value"].to_numpy(dtype=float),
            av["keeper_key"].to_numpy(),
            av["game_id"].to_numpy(),
            anchors=ICC_ANCHORS,
            n_replicates=200,
            rng_seed=seed,
        )
        spanning = av.groupby("keeper_key")["game_id"].nunique()
        icc["n_keepers"] = len(spanning)
        icc["n_single_match_keepers"] = int((spanning <= 1).sum())
    out = {
        "lock_commit": ctx.params["lock_commit"],
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
        "n_spells": len(spells),
        "n_treated": n_treated,
        "treated_prevalence": prevalence,
        "spells_source": "inline corpus pass",
        "upstream_provenance": upstream,
        "sizes": list(sizes),
        "att": att,
        "n_min_per_outcome": per_outcome,
        "N_MIN_MATCHED": n_min,
        "icc": icc,
        "note": (
            "FIREWALL: no observed-outcome ATT is computed here. att_power_curve accepts no outcome "
            "vector -- only an InjectionSpec it draws from."
        ),
    }
    return FileSet({"metrics.json": json.dumps(out, indent=2, default=str).encode("utf-8")})


PIPELINE = Pipeline(
    name="run_signoff_power",
    module="scripts.run_signoff_power",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("providers", str, "gradientsports", help="comma-separated providers"),
        Param("max_per_provider", int, None, help="the first N matches per provider (stem order)"),
        Param("seed", int, 0, help="the power curves' random seed"),
        Param("lock_commit", str, None, help="the commit the run was registered against"),
        Param("arm_values", str, None, help="the declared campaign input (path suffix) of the gkdv arm values"),
    ),
    stages=(
        ItemStage(
            name="spells",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_spells_work,
            reduce=_spells_reduce,
            params=("providers", "max_per_provider"),
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("spells",),
            params=("seed", "lock_commit", "arm_values"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
