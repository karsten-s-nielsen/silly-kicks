"""The real-data gate for xT-GK v2 -- the make-or-break deep-zone gradient (ADR-036 S8).

GateConfig numbers are owner/Eyestone-LOCKED (Q4). An ADR-128 pipeline (refit 4.144.0; the library xG spec,
docs/superpowers/specs/2026-11-23-library-xg-model-design.md, section 5.6): it reads the declared cohort runs of
`scripts/build_xtgk_cohort.py` (one per provider; the reward is the library xG of the declared train_xg run) and writes
``gate.json``. It no longer reads the Databricks marts.

RESULT (run 2026-07-10, on the lakehouse xG; see docs/research/xtgk_possession_value/GATE_FINDINGS.md): WC2022 STOP,
RM (100% OOD) FAIL-crosscheck -- root cause is a 52% pressure-exactly-0 mass degenerating the tercile
stratification. Per the owner build-ahead directive SP2-5 shipped regardless (the STOP quantifies the
degeneracy); escalated to Eyestone for a pressure-zero-stratum fix.

Cohort scope (owner decision): WC2022 (gradientsports) and RM (skillcorner), each reported. A cohort's
``authorising`` flag rested on the lakehouse certification (``ood_flag = False``), which the library xG does not have;
until the owner sets the library xG's provider bar (the spec's section 7) the flag is reported as "not judged" (owner
ruling 16).
"""

from __future__ import annotations

import json
from dataclasses import asdict

from scripts._stages import FileSet, Param, Pipeline, Stage, main
from silly_kicks.xtgk import (
    GateConfig,
    coalesce_frame_present_null_pressure,
)

# --- LOCKED GATE NUMBERS (Q4, owner-set 2026-07-09; Eyestone to confirm) -----------------------
_GATE_CONFIG_LOCKED = GateConfig(
    effect_floor=0.005,
    relative_effect_floor=0.25,  # primary acceptance criterion (B2, gate-enforced)
    n_min=30,
    min_occupied_cells=2,
    crosscheck_rel_tol=0.5,
    expected_direction="decreasing",
)

_XG_COLUMN = "xg"  # the library xG of the declared train_xg run (`build_xtgk_cohort`)
# Pinned to bekkers_pi (S5 Q3, resolved by the lakehouse 3-method audit 2026-07-10): andrienko_oval
# floors to exactly 0 for ~47% of actions (link_zones ~80%) -- a parameterization artifact that
# degenerates the pressure terciles; bekkers_pi has a non-degenerate tail (~5% zero) and is the
# trustworthy measure. See docs/research/xtgk_possession_value/LAKEHOUSE_HANDOFF.md (F2).
_PRESSURE_COLUMN = "pressure_on_actor__bekkers_pi"
_FRAME_PRESENT_COLUMN = "frame_present"  # frame-derived non-null indicator (e.g. team_shape_* IS NOT NULL)


def _gate_is_locked(cfg: GateConfig) -> bool:
    return cfg.effect_floor > 0.0 and cfg.n_min > 0


def prepare_cohort(actions, *, pressure_column: str, frame_present_column: str):
    """G8 (S5) frame-aware null-pressure data-prep, applied BEFORE fit.

    Coalesces null pressure -> 0 (LOW tercile) for frame-present rows (genuinely unpressured
    restarts), then DROPS the residual frame-absent nulls (genuine tracking gaps -- the S5 backstop;
    ``PressureLevels.apply`` would otherwise fail loud on them). Returns a NEW frame; never mutates input.
    """
    out = actions.copy()
    out[pressure_column] = coalesce_frame_present_null_pressure(out[pressure_column], out[frame_present_column])
    return out[out[pressure_column].notna()].reset_index(drop=True)


#: The gate's two cohorts by the provider of their cohort run.
_COHORTS = {"wc2022": "gradientsports", "rm": "skillcorner"}
#: A cohort's ``authorising`` flag until the owner sets the library xG's provider bar (owner ruling 16).
_NOT_JUDGED = "not judged"


def _gate_work(key, ctx) -> FileSet:
    """Each declared cohort run through the frame-aware prep and the both-orientations gate (`gate.json`)."""
    from scripts.build_xtgk_cohort import read_cohort_runs, xg_provenance
    from silly_kicks.xtgk import run_gate_both_orientations
    from silly_kicks.xtgk._diagnostics import frame_present_null_pressure_count

    if not _gate_is_locked(_GATE_CONFIG_LOCKED) and not ctx.params["force_unlocked"]:
        raise ValueError(
            "BLOCKED: GateConfig numbers are not locked (Q4). This gate is the make-or-break go/no-go for xT-GK v2 "
            "SP2-5 and is meaningless with unpinned thresholds; pass --force-unlocked for a dry structural check."
        )
    runs = read_cohort_runs()
    unknown = sorted(set(runs) - set(_COHORTS.values()))
    if unknown:
        raise ValueError(f"cohort runs of providers the gate has no cohort for: {unknown}")
    missing = sorted(p for p in _COHORTS.values() if p not in runs)
    if missing:  # the gate reports every cohort; a verdict on one alone would read as the whole gate
        raise ValueError(f"the gate needs a cohort run of every cohort; the job declares none for: {missing}")
    report: dict = {}
    for name, provider in _COHORTS.items():
        raw, manifest = runs[provider]
        # count the frame-present unpressured restarts on the RAW frame (prepare_cohort coalesces them
        # to 0, so the count must precede prep); then prep drops the frame-absent tracking gaps.
        unpressured = frame_present_null_pressure_count(
            raw, pressure_col=_PRESSURE_COLUMN, frame_present_col=_FRAME_PRESENT_COLUMN
        )
        actions = prepare_cohort(raw, pressure_column=_PRESSURE_COLUMN, frame_present_column=_FRAME_PRESENT_COLUMN)
        gate = run_gate_both_orientations(
            actions, xg_column=_XG_COLUMN, pressure_column=_PRESSURE_COLUMN, cfg=_GATE_CONFIG_LOCKED
        )
        report[name] = {
            "authorising": _NOT_JUDGED,
            "n_actions_fit": len(actions),
            "n_actions_dropped_gap": len(raw) - len(actions),
            "reward_provenance": xg_provenance(manifest),
            "unpressured_restart_count": unpressured,
            "fit_rung": gate["fit"]["rung"],
            "fit_gate": asdict(gate["fit"]["report"]),
            "mirror_y_gate": asdict(gate["mirror_y"]["report"]),
            "mirror_x_rejected": gate["mirror_x"]["orientation_rejected"],
        }
    report["run_commit"] = ctx.prov["commit"]
    report["run_tree_dirty"] = ctx.prov["dirty"]
    return FileSet({"gate.json": json.dumps(report, indent=2).encode("utf-8")})


PIPELINE = Pipeline(
    name="validate_xtgk_possession_value",
    module="scripts.validate_xtgk_possession_value",
    params=(Param("force_unlocked", flag=True, help="run with placeholder GateConfig (a dry structural check)"),),
    stages=(
        Stage(
            name="gate",
            units=lambda ctx: ["only"],
            work=_gate_work,
            reduce=lambda r, ctx: r["only"],
            params=("force_unlocked",),
        ),
    ),
    output="gate",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
