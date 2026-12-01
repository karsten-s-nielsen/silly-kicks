"""Cover-shadow RQ1 validation artifact from the persisted per-pass scores.

Consumer of ``build_rq_pass_scores``'s ``pass_scores.parquet`` (+ its ``manifest.json``). Reported,
NEVER gated: it computes the leakage-aware metric hierarchy and writes an auditable research
artifact; it does not pass or fail CI on its numbers.

Metric hierarchy (spec 2): the leakage-free PASS-ONLY completed-pass false-positive rate leads;
AUC / recall / slope read failed passes and are OPTIMISTIC; ECE is the recalibration baseline. This
measures OVER-PREDICTION, not DETECTION (recall needs the failed-pass class, deferred to the
Power-2017 receiver model).

Spec: docs/superpowers/specs/2026-08-19-cover-shadow-rq1-and-pass-risk-calibration-design.md

An ADR-128 pipeline (refit 4.144.0, the HF move). It reads no dataset: its input is ONE ``build_rq_pass_scores``
run, declared as two campaign inputs, that run's ``pass_scores.parquet`` and ``manifest.json``. The corpus
label is a parameter (``--corpus-visibility``): the job cannot see which matches are public, so the launcher gives
the label of the upstream corpus (`scripts/hf_jobs/registry.py`).

    python -m scripts.validate_cover_shadow_rq1 --corpus-visibility public --run-all --out <dir>
"""

from __future__ import annotations

import json
from collections.abc import Mapping

import pandas as pd

from scripts import _rq_metrics as rqm
from scripts._parquet_bytes import read_parquet_file
from scripts._stages import FileSet, Param, Pipeline, Stage, main

_CASCIOLI_MAJORITY_RECALL = 0.369
_CASCIOLI_MAJORITY_PRECISION = 0.220
_SCOPE_NOTE = (
    "This measures OVER-PREDICTION (specificity on completed passes), NOT DETECTION (recall) -- recall "
    "needs the failed-pass class, whose target the Power-2017 expected-receiver model now DE-LEAKS "
    "(opt-in `--receiver-model`); the failed-pass legs stay confounded and an easy-tail upper bound (R1). "
    "The clean headline is not a full validation."
)


def _fp_rates(sub: pd.DataFrame) -> dict:
    out = {"majority": rqm.false_positive_rate(sub["is_blocked_majority"], sub["is_completed"])}
    for agg in ("center", "mean", "max"):
        out[agg] = rqm.false_positive_rate(sub[f"p_blocked_{agg}"] > 0.5, sub["is_completed"])
    return out


def compute_cover_shadow_metrics(df: pd.DataFrame) -> dict:
    """The full leakage-aware hierarchy (pure -- no I/O)."""
    pass_only = df[~df["is_cross"].astype(bool)]
    confusion = rqm.confusion(df["is_blocked_majority"], df["is_fail"])
    recall = confusion["recall"]
    # The model's decision compares p_blocked to p_received PER LANE, so the discriminating
    # continuous score is the margin the majority rule counts (n_blocked) / the mean margin --
    # NOT the absolute p_blocked intensity, whose AUC is ~0.5 (kept below as `abs_p_blocked`).
    p_received_mean = df[["p_received_center", "p_received_left", "p_received_right"]].mean(axis=1)
    margin_mean = df["p_blocked_mean"] - p_received_mean
    return {
        "headline_fp_rate": _fp_rates(pass_only),  # PASS-ONLY, leakage-free -- the trustworthy number
        "pass_plus_cross_secondary": _fp_rates(df),  # paper-comparable cut (crosses are aerial)
        "optimistic": {
            "leakage_inflated": True,
            "auc": {
                # the DISCRIMINATING score: the margin the majority rule thresholds
                "n_blocked": rqm.auc(df["is_fail"], df["n_blocked"]),
                "margin_mean": rqm.auc(df["is_fail"], margin_mean),
                # absolute p_blocked kept to SHOW the magnitude alone does not discriminate (~0.5)
                "abs_p_blocked": {
                    agg: rqm.auc(df["is_fail"], df[f"p_blocked_{agg}"]) for agg in ("center", "mean", "max")
                },
            },
            "confusion": confusion,
            "reliability_slope": rqm.reliability_slope(df["is_fail"], df["p_blocked_mean"]),
        },
        "recalibration_baseline": {
            "ece": rqm.ece(df["is_fail"], df["p_blocked_mean"]),
            "reliability_curve": rqm.reliability_curve(df["is_fail"], df["p_blocked_mean"]),
            "note": (
                "pre-recalibration baseline (p_blocked is P(screened), not P(fail)); the sigma/lambda "
                "cycle drives ECE down. Selection-biased to attempted passes -- see the TF-24 handoff."
            ),
        },
        "paper_reconciliation": {
            "cascioli_majority_recall": _CASCIOLI_MAJORITY_RECALL,
            "cascioli_majority_precision": _CASCIOLI_MAJORITY_PRECISION,
            "required_sentence": (
                f"our majority recall {recall:.3f} vs the paper's {_CASCIOLI_MAJORITY_RECALL} "
                "(recomputed from Cascioli Appendix B, not the handoff table)."
            ),
        },
        "deleaked_recall": _deleaked_recall_block(df, recall),
        "scope_note": _SCOPE_NOTE,
        "n_passes": len(df),
        "n_pass_only": len(pass_only),
        "n_completed": int(df["is_completed"].astype(bool).sum()),
    }


def _deleaked_recall_block(df: pd.DataFrame, recall: float) -> dict:
    """Task 13: recall honesty once the failed-pass target is model-inferred (not the leaked end_xy)."""
    ts = df["target_source"].value_counts().to_dict() if "target_source" in df.columns else {}
    is_deleaked = bool(ts.get("intended_receiver", 0))
    return {
        "is_deleaked": is_deleaked,  # the build ran with a receiver model (failed target != leaked end_xy)
        "target_source_counts": ts,
        "recall": recall,  # confusion recall, computed on the de-leaked p_blocked when is_deleaked
        "failed_pass_validity_note": (
            "the failed-pass validity (receiver top-1 vs the trajectory-weak-labelled set) is an UPPER BOUND "
            "on the easy tail (R1), reported in the receiver model's metrics.json -- not recomputed here."
        ),
        "robustness_band_note": (
            "a trained-model-vs-geometric-proxy recall band is a same-failure-mode ROBUSTNESS check, NOT "
            "evidence the inference is correct (M3) -- both extrapolations can be wrong the same way."
        ),
        "residual_bias_note": (
            "the gates bound the lane-pressure channel (ablation) + the easy-subset transfer (validation); "
            "the hard-subset, non-lane-pressure covariate bias stays UNMEASURED (R3)."
        ),
        "candidate_count_shift_note": (
            "SB360-train vs GS-serve candidate-count gap (M2) is recorded in the receiver training metrics -- "
            "a ranking-distribution shift this recall does not correct for."
        ),
    }


class DirtyUpstreamError(RuntimeError):
    """The upstream pass-scores run is not a clean run of the expected commit (ADR-037)."""


def refuse_dirty_upstream(manifest: Mapping, expect_commit: str | None) -> dict:
    """ADR-037: this artifact derives from build_rq_pass_scores -- refuse a dirty/mismatched upstream (a manifest
    that does not record its tree state counts as dirty)."""
    if manifest.get("run_tree_dirty", True):
        raise DirtyUpstreamError("the upstream pass-scores run was produced on a DIRTY tree (ADR-037)")
    if expect_commit is not None and manifest.get("run_commit") != expect_commit:
        raise DirtyUpstreamError(f"upstream run_commit {manifest.get('run_commit')!r} != expected {expect_commit!r}")
    return dict(manifest)


#: The two files of the upstream run that a consumer declares (a table without its manifest is unprovenanced).
_UPSTREAM_FILES = ("pass_scores.parquet", "manifest.json")

#: The parameters both pass-scores consumers take.
UPSTREAM_PARAMS = (
    Param("expect_commit", str, None),
    # The label of the upstream corpus (ADR-132 vocabulary). No default: the job is visibility-blind, so the launcher
    # gives it (the driver's `base_args` in scripts/hf_jobs/registry.py, guarded against the corpus registry).
    Param("corpus_visibility", str, None, required=True, choices=("public", "sc_extended")),
)


def upstream_pass_scores(expect_commit: str | None) -> pd.DataFrame:
    """The pass scores of the job's upstream ``build_rq_pass_scores`` run: the run's ``pass_scores.parquet`` and
    ``manifest.json`` are the job's TWO declared campaign inputs, each read whole with its sha256 checked;
    the table is returned only after the ADR-037 refusal passes on the manifest."""
    from scripts._driver_sources import declared_run_files

    files = declared_run_files(_UPSTREAM_FILES, producer="build_rq_pass_scores")
    refuse_dirty_upstream(json.loads(files["manifest.json"].read_text(encoding="utf-8")), expect_commit)
    return read_parquet_file(files["pass_scores.parquet"])


def artifact_files(metrics: dict, readme, ctx) -> FileSet:
    """A consumer's artifact: ``metrics`` stamped with the corpus label and the run's provenance, and the README
    that ``readme(metrics, corpus_label)`` gives."""
    corpus_label = ctx.params["corpus_visibility"]
    metrics["corpus_visibility"] = corpus_label
    metrics["run_commit"] = ctx.prov["commit"]
    metrics["run_tree_dirty"] = ctx.prov["dirty"]
    return FileSet(
        {
            "metrics.json": (json.dumps(metrics, indent=2) + "\n").encode("utf-8"),
            "README.md": readme(metrics, corpus_label).encode("utf-8"),
        }
    )


def _readme(metrics: dict, corpus_label: str) -> str:
    h = metrics["headline_fp_rate"]
    return (
        "# Cover-shadow RQ1 -- real-data validation\n\n"
        f"Corpus: **{corpus_label}** (owner-tier Gradient Sports WC2022). Raw per-pass positions are NOT "
        "committed (see the gitignored `pass_scores.parquet`); only these aggregate rates are.\n\n"
        f"**{_SCOPE_NOTE}**\n\n"
        "## Headline (leakage-free): completed-pass false-positive rate, PASS-ONLY\n"
        f"- majority rule: {h['majority']}\n- p_blocked>0.5 (center/mean/max): "
        f"{h['center']} / {h['mean']} / {h['max']}\n\n"
        "The pass-only cut leads because `lane_control` models GROUND-lane screening and crosses are aerial.\n\n"
        "## Optimistic (read failed passes -> leakage-inflated; not the headline)\n"
        f"- AUC, discriminating score (n_blocked / mean margin): {metrics['optimistic']['auc']['n_blocked']} / "
        f"{metrics['optimistic']['auc']['margin_mean']}\n"
        f"- AUC, absolute p_blocked magnitude (center/mean/max, ~0.5 -- the WRONG score): "
        f"{metrics['optimistic']['auc']['abs_p_blocked']}\n"
        "  The model compares `p_blocked` to `p_received` per lane, so the discriminating quantity is the\n"
        "  margin / `n_blocked` count the majority rule thresholds, not the absolute `p_blocked` intensity.\n"
        f"- reliability slope (on P(screened) = p_blocked_mean): {metrics['optimistic']['reliability_slope']}\n"
        f"- confusion (paper-comparable): {metrics['optimistic']['confusion']}\n\n"
        "## Paper reconciliation\n"
        f"{metrics['paper_reconciliation']['required_sentence']}\n\n"
        "## Limitations\n"
        "- Selection bias (unfixable): only attempted passes are observed; precision is a lower bound.\n"
        "- Failed-pass `end_xy` target is outcome-selected -> the failed-pass legs are optimistic bounds.\n"
        "- Screening != failure: `p_blocked` is P(lane screened); the reliability curve is a mapping.\n"
    )


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _report(key, ctx) -> FileSet:
    df = upstream_pass_scores(ctx.params["expect_commit"])
    return artifact_files(compute_cover_shadow_metrics(df), _readme, ctx)


PIPELINE = Pipeline(
    name="validate_cover_shadow_rq1",
    module="scripts.validate_cover_shadow_rq1",
    params=UPSTREAM_PARAMS,
    stages=(Stage(name="report", units=lambda ctx: ["only"], work=_report, reduce=lambda r, ctx: r["only"]),),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
