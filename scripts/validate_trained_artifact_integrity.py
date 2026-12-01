"""Trained-artifact integrity gate (ADR-126).

The non-vacuous replacement for the campaign's reproduction-free floor. For a trained model family
it composes TWO layers into a GO/NO-GO verdict:

1. **Reproduction tripwire** (:func:`reproduces`) -- a fresh extraction+fit on the artifact's declared
   corpus must reproduce its shipped ``metrics.json`` headline (``n_rows``/``n_positive`` exact,
   candidate ``pr_auc``/``positive_rate`` within a relative tolerance). A mismatch is a HARD STOP.
2. **Construct-validity on the ABSOLUTE metrics** -- a physically-DERIVED base-rate plausibility band
   (:func:`silly_kicks.tracking._artifact_integrity.base_rate_plausible`), the forecast-skill gates of ADR-131
   (:func:`silly_kicks.tracking._artifact_integrity.skill_gates`, the same rule as the trainers' acceptance):
   ``lift_ok`` is the PR-AUC lift and its lower bound, ``calibration_ok`` is the Brier and log-loss skill and their
   lower bounds (proper-score skill: calibration and resolution), and enough usable folds. A metrics dict without
   the ADR-131 ``skill`` block fails both (fail-closed).

Why both: the committed xShot defect (22% positive rate) PASSED ``pr_auc > base_rate`` -- only the
base-rate band + the reproduction tripwire catch it. Certifying "matches the committed ``pr_auc``"
alone would re-bless a defective baseline.

CLI (``main``) wires the real audit over campaign families with clean-tree provenance (ADR-037); the
full re-extract+re-fit pass is opt-in/``e2e`` (the DGX/HF run), while the reproduction + verdict logic
below is the CI-safe teeth.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts._stages import FileSet, Param, Pipeline, Stage, main
from silly_kicks.tracking._artifact_integrity import MODEL_INTEGRITY_TOL, base_rate_plausible, skill_gates

_MIN_USABLE_FOLDS = 5


def _shipped_candidate(metrics: Mapping[str, Any]) -> str:
    """The candidate key to compare on: the shipped variant, else the first candidate."""
    sv = metrics.get("shipped_variant")
    if sv and sv in metrics.get("candidates", {}):
        return str(sv)
    return next(iter(metrics["candidates"]))


def reproduces(shipped: Mapping[str, Any], fresh: Mapping[str, Any], *, rel_tol: float = 0.05) -> bool:
    """True iff ``fresh`` reproduces ``shipped``'s headline within tolerance.

    ``n_rows`` and ``n_positive`` must match exactly (same extraction population + label); the shipped
    candidate's ``pr_auc`` and ``positive_rate`` must agree within ``rel_tol`` (relative).
    """
    if shipped.get("n_rows") != fresh.get("n_rows"):
        return False
    if shipped.get("n_positive") != fresh.get("n_positive"):
        return False
    cand = _shipped_candidate(shipped)
    try:
        sm = shipped["candidates"][cand]["metrics"]
        fm = fresh["candidates"][cand]["metrics"]
    except KeyError:
        return False
    for key in ("pr_auc", "positive_rate"):
        a, b = sm.get(key), fm.get(key)
        if a is None or b is None or a != a or b != b:  # missing or NaN
            return False
        if abs(a - b) > rel_tol * max(abs(a), 1e-9):
            return False
    return True


def verdict(
    family: str,
    shipped: Mapping[str, Any],
    fresh: Mapping[str, Any],
    *,
    rel_tol: float = 0.05,
) -> dict:
    """Compose the layered gate into a flag dict (no I/O; provenance attached by ``main``).

    ``fresh`` additionally carries ``n_events`` (shot/cross count), ``fps`` and ``horizon_s`` from its
    own extraction so the base-rate band is derived, not fixed.
    """
    cand = _shipped_candidate(fresh)
    m = fresh["candidates"][cand]["metrics"]
    pr = m.get("pr_auc")
    base = m.get("positive_rate")
    g = skill_gates(m)  # ADR-131: the trainers' own rule, so the two gates cannot disagree
    tol = MODEL_INTEGRITY_TOL.get(family, 1.5)
    base_ok = base is not None and base_rate_plausible(
        base,
        n_events=fresh["n_events"],
        horizon_s=fresh.get("horizon_s", 1.0),
        fps=fresh["fps"],
        n_rows=fresh["n_rows"],
        tol=tol,
    )
    return {
        "family": family,
        "candidate": cand,
        "reproduced": reproduces(shipped, fresh, rel_tol=rel_tol),
        "base_rate_ok": bool(base_ok),
        "lift_ok": g["pr_auc_lift_gt_0"] and g["pr_auc_lift_lb95_gt_0"],
        "calibration_ok": (
            g["brier_skill_gt_0"]
            and g["log_loss_skill_gt_0"]
            and g["brier_gain_lb95_gt_0"]
            and g["log_loss_gain_lb95_gt_0"]
            # ADR-132 (corpus widening spec 5.7): Brier and log-loss skill on EVERY provider's held-out rows
            and g["provider_brier_skill_gt_0"]
            and g["provider_log_loss_skill_gt_0"]
        ),
        "enough_folds": bool(m.get("n_usable_folds", 0) >= _MIN_USABLE_FOLDS),
        "positive_rate": base,
        "pr_auc": pr,
    }


def is_go(v: Mapping[str, Any]) -> bool:
    """GO iff every gate in the verdict passed."""
    return bool(v["reproduced"] and v["base_rate_ok"] and v["lift_ok"] and v["calibration_ok"] and v["enough_folds"])


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------

_REPO = Path(__file__).resolve().parent.parent


def _verdict(key, ctx) -> FileSet:
    """The gate on the fresh re-fit's ``metrics.json`` (the ONE declared campaign input) against the shipped one (a
    file of the checkout, ``--shipped``, absolute or repository-relative)."""
    from scripts._driver_sources import declared_run_files
    from scripts._input_contract import declare_inputs

    fresh_path = declared_run_files(("metrics.json",), producer="fresh re-fit")["metrics.json"]
    shipped_arg = Path(ctx.params["shipped"])
    shipped = json.loads((shipped_arg if shipped_arg.is_absolute() else _REPO / shipped_arg).read_text("utf-8"))
    p = ctx.params
    fresh = dict(
        json.loads(fresh_path.read_text("utf-8")), n_events=p["n_events"], fps=p["fps"], horizon_s=p["horizon_s"]
    )
    v = verdict(p["family"], shipped, fresh, rel_tol=p["rel_tol"])
    out = {
        "verdict": v,
        "go": is_go(v),
        "input_contract": declare_inputs(
            driver="validate_trained_artifact_integrity", family=p["family"], rel_tol=p["rel_tol"]
        ),
        # Canonical research-artifact provenance (ADR-037): the TOP-LEVEL `run_commit` / `run_tree_dirty` shape that
        # `test_artifact_provenance_output.py` enforces across docs/research (never the raw `commit` / `dirty` keys).
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
        "platform": ctx.prov.get("platform"),
        "machine": ctx.prov.get("machine"),
    }
    print(json.dumps({"family": p["family"], "go": out["go"], "verdict": v}, indent=2))
    return FileSet({"metrics.json": json.dumps(out, indent=2, sort_keys=True).encode("utf-8")})


PIPELINE = Pipeline(
    name="validate_trained_artifact_integrity",
    module="scripts.validate_trained_artifact_integrity",
    params=(
        Param("family", str, None, help="model family, e.g. xshot_occurrence"),
        Param("shipped", str, None, help="the SHIPPED metrics.json (a checkout path, absolute or repository-relative)"),
        Param("n_events", int, None, help="shot/cross count in the fresh corpus"),
        Param("fps", float, None, help="frames per second (or n_rows/duration_s)"),
        Param("horizon_s", float, 1.0),
        Param("rel_tol", float, 0.05),
    ),
    stages=(
        Stage(
            name="verdict",
            units=lambda ctx: ["only"],
            work=_verdict,
            reduce=lambda r, ctx: r["only"],
            params=("family", "shipped", "n_events", "fps", "horizon_s", "rel_tol"),
        ),
    ),
    output="verdict",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
