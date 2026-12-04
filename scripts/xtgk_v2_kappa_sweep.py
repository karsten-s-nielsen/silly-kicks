"""W6 (4.45.0): secondary faithfulness audit report -- kappa sweep (reported for Jeff, NOT tuned) +
V-reward interpretation (deferred) + PEV dormant note. Writes faithfulness_audit.md.

Per Jeff S3 / the honest-reporting guardrail: kappa=1 is the a-priori HEADLINE; the [1,2] sweep is
evidence for the Jeff kappa/turnover-weighting question -- never used to pick the headline.

An ADR-128 pipeline (refit 4.144.0; the library xG spec, docs/superpowers/specs/2026-11-23-library-xg-model-design.md,
section 5.6): it reads ONE declared cohort run of `scripts/build_xtgk_cohort.py` and writes ``faithfulness_audit.md``,
``stdout.txt`` (the summary it printed) and ``provenance.json`` (the xG model's provenance block).
"""

from __future__ import annotations

import json

from scripts._stages import FileSet, Pipeline, Stage, main
from scripts.validate_xtgk_v2 import COHORT_PROVIDER, RETENTION_WEIGHTS

#: The kappa values of the sweep (kappa=1 is the headline).
KAPPAS = (1.0, 1.5, 2.0)


def audit_markdown(provider: str, sweep: dict) -> str:
    """The faithfulness audit (``faithfulness_audit.md``) from ``{kappa: (v2 AUC, lift)}``."""
    lines = [
        "# xT-GK v2 secondary faithfulness audit (W6)\n",
        "\n## kappa sweep (faithful V_opp, possession-bound; provider "
        f"`{provider}`) -- REPORTED, not tuned (S3: kappa=1 is the a-priori headline)\n",
        "| kappa | xt_gk_v2 AUC | lift |\n|---|---|---|\n"
        + "".join(f"| {k} | {auc:.4f} | {lift:+.4f} |\n" for k, (auc, lift) in sweep.items()),
        "\n> kappa scales the turnover term `dzv = -(1-rho)*kappa*V_opp`. With the faithful (small) V_opp, "
        "raising kappa adds more of a term that (per W4) drags the metric below `rho*dV` alone, so a larger "
        "kappa does not help; **kappa=1 stays the headline** (not chosen to optimise this, it is the default). "
        "The kappa/turnover-weighting is a genuine question for Jeff, given the faithful V_opp shifts the balance.\n",
        "\n## V reward interpretation -- DEFERRED (flagged for owner/Jeff, not re-implemented here)\n",
        '> V uses **`E[first-shot xG]`** (our Singh-spirit reading); Jeff S2.1 says *"expected threat over '
        'the remainder of the possession."* First-shot vs cumulative-remainder is a real interpretation '
        "fork that may relate to V's weak realized-xG out-of-sample correlation (Spearman 0.03-0.06). "
        "**Deferred**: re-implementing V is out of scope for this release (a separate decision if it "
        "matters) -- surfaced for the Jeff conversation, not silently changed.\n",
        "\n## PEV dormant (note)\n",
        "> PEV is 0 (`p'=p`; receiver-pressure `q` deferred per Jeff S8-step-7), so the metric currently "
        "carries no pressure-value-added term -- faithful to his sequencing, noted for completeness.\n",
    ]
    return "".join(lines)


def _sweep_work(key, ctx) -> FileSet:
    """The cohort run through the frame-aware prep and the construct-validity scores at each kappa."""
    from scripts._retention_cohort import resolve_retention_model
    from scripts.build_xtgk_cohort import read_cohort_run, xg_provenance
    from scripts.validate_xtgk_possession_value import (
        _FRAME_PRESENT_COLUMN,
        _PRESSURE_COLUMN,
        _XG_COLUMN,
        prepare_cohort,
    )
    from scripts.validate_xtgk_v2 import construct_validity_scores
    from silly_kicks.xtgk._retention import variant_key_for_provider

    raw, manifest = read_cohort_run(provider=ctx.params.get("provider"))
    provider = manifest["provider"]
    actions = prepare_cohort(raw, pressure_column=_PRESSURE_COLUMN, frame_present_column=_FRAME_PRESENT_COLUMN)
    weights = ctx.params["retention_weights"]
    rho = resolve_retention_model(provider, weights)
    rho_label = weights or f"variant:{variant_key_for_provider(provider)}"
    printed = [f"provider={provider} rho={rho_label}"]
    sweep = {}
    for kappa in KAPPAS:
        s = construct_validity_scores(
            actions, xg_column=_XG_COLUMN, pressure_column=_PRESSURE_COLUMN, retention=rho, kappa=kappa
        )
        sweep[kappa] = (s["xt_gk_v2"]["auc"], s["lift"])
        printed.append(f"  kappa={kappa}: v2_auc={s['xt_gk_v2']['auc']:.4f} lift={s['lift']:+.4f}")
    prov = {"provider": provider, "rho": rho_label, **xg_provenance(manifest)}
    prov |= {"run_commit": ctx.prov["commit"], "run_tree_dirty": ctx.prov["dirty"]}
    return FileSet(
        {
            "faithfulness_audit.md": audit_markdown(provider, sweep).encode("utf-8"),
            "stdout.txt": ("\n".join(printed) + "\n").encode("utf-8"),
            "provenance.json": (json.dumps(prov, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        }
    )


PIPELINE = Pipeline(
    name="xtgk_v2_kappa_sweep",
    module="scripts.xtgk_v2_kappa_sweep",
    params=(RETENTION_WEIGHTS, COHORT_PROVIDER),
    stages=(
        Stage(
            name="sweep",
            units=lambda ctx: ["only"],
            work=_sweep_work,
            reduce=lambda r, ctx: r["only"],
            params=("retention_weights", "provider"),
        ),
    ),
    output="sweep",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
