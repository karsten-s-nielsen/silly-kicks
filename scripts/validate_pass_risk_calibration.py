"""Pass-risk calibration validation artifact from the persisted per-pass scores.

Consumer of ``build_rq_pass_scores``'s ``pass_scores.parquet``. Reported, NEVER gated. Validates
``pitch_control_at_target`` as a pass-success predictor: the completed-pass false-alarm rate leads
(leakage-free); AUC / ECE / slope read failed passes and are OPTIMISTIC (the same end_xy leakage as
Driver A); the low-control COMPLETION band is contaminated and kept distinct from the headline.

Spec: docs/superpowers/specs/2026-08-19-cover-shadow-rq1-and-pass-risk-calibration-design.md

An ADR-128 pipeline (refit 4.144.0, the HF move). Like the cover-shadow consumer it reads no dataset: its input is
ONE ``build_rq_pass_scores`` run (two declared campaign inputs), and the corpus label is a parameter.

    python -m scripts.validate_pass_risk_calibration --corpus-visibility public --run-all --out <dir>
"""

from __future__ import annotations

import pandas as pd

from scripts import _rq_metrics as rqm
from scripts._stages import FileSet, Pipeline, Stage, main

# single-source the upstream read with its ADR-037 refusal, the shared parameters and the artifact form
from scripts.validate_cover_shadow_rq1 import UPSTREAM_PARAMS, artifact_files, upstream_pass_scores

_SCOPE_NOTE = (
    "This measures OVER-PREDICTION (specificity on completed passes), NOT DETECTION (recall) -- recall "
    "needs the failed-pass class, which is both leaked (outcome-selected end_xy target) and confounded, "
    "until the deferred Power-2017 expected-receiver model lands. The clean headline is not a full validation."
)


def compute_pass_risk_metrics(df: pd.DataFrame) -> dict:
    """The leakage-aware pass-risk hierarchy (pure -- no I/O). A completed pass IS a success (result_id)."""
    is_success = df["is_completed"].astype(bool)
    band = rqm.low_control_completion_band(df["control"], is_success)
    return {
        "headline_false_alarm_rate": {  # completed-only, leakage-free (mirror of Driver A's FP rate)
            str(tau): rqm.false_alarm_rate(df["control"], is_success, tau) for tau in (0.1, 0.2, 0.3)
        },
        "optimistic": {
            "leakage_inflated": True,
            "auc": rqm.auc(is_success, df["control"]),
            "ece": rqm.ece(is_success, df["control"]),
            "reliability_slope": rqm.reliability_slope(is_success, df["control"]),
            "reliability_curve": rqm.reliability_curve(is_success, df["control"]),
        },
        "low_control_completion_band": {
            "contaminated": True,
            "by_tau": {str(k): v for k, v in band.items()},
            "note": (
                "P(success | control<tau) over ALL passes -- the 'technically complete, functionally "
                "lost' read. Failed passes cluster at low control via the end_xy selection, so this is "
                "CONTAMINATED and kept distinct from the clean false-alarm headline; never conflated."
            ),
        },
        "scope_note": _SCOPE_NOTE,
        "n_passes": len(df),
        "n_completed": int(is_success.sum()),
    }


def _readme(metrics: dict, corpus_label: str) -> str:
    return (
        "# Pass-risk calibration -- real-data validation\n\n"
        f"Corpus: **{corpus_label}** (owner-tier Gradient Sports WC2022). Raw per-pass positions are NOT "
        "committed (see the gitignored `pass_scores.parquet`); only these aggregate rates are.\n\n"
        f"**{_SCOPE_NOTE}**\n\n"
        "## Headline (leakage-free): completed-pass false-alarm rate `P(control < tau | completed)`\n"
        f"{metrics['headline_false_alarm_rate']}\n\n"
        "## Optimistic (reads failed passes -> leakage-inflated; not the headline)\n"
        f"- AUC(is_success, control): {metrics['optimistic']['auc']}\n"
        f"- ECE: {metrics['optimistic']['ece']}\n- reliability slope: {metrics['optimistic']['reliability_slope']}\n\n"
        "## Low-control COMPLETION band (CONTAMINATED, not the headline)\n"
        f"{metrics['low_control_completion_band']['by_tau']}\n"
        f"{metrics['low_control_completion_band']['note']}\n\n"
        "## Limitations\n"
        "- Selection bias (unfixable): only attempted passes are observed.\n"
        "- Control != completion: pitch control is a positional model; the reliability curve is a mapping.\n"
    )


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _report(key, ctx) -> FileSet:
    df = upstream_pass_scores(ctx.params["expect_commit"])
    return artifact_files(compute_pass_risk_metrics(df), _readme, ctx)


PIPELINE = Pipeline(
    name="validate_pass_risk_calibration",
    module="scripts.validate_pass_risk_calibration",
    params=UPSTREAM_PARAMS,
    stages=(Stage(name="report", units=lambda ctx: ["only"], work=_report, reduce=lambda r, ctx: r["only"]),),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
