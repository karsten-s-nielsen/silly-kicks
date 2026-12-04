"""Validation suite for xT-GK v2 (ADR-036 SPart 5).

Construct validity is OUT-OF-SAMPLE (possession-parity split) and reported as LIFT over baselines --
V is (by construction) the expected first-shot xG, so absolute AUC vs a possession->shot target is
partly circular; the informative quantity is v2's margin over raw completion and destination-only V. The v1
composite left the baselines with v1 (ADR-121; the library xG spec, section 5.6, item 4, owner ruling 16). The
synthetic CI smoke uses a constant-rho stub (frames-free); the run passes the REAL calibrated rho with
frames-derived retention_features.

An ADR-128 pipeline (refit 4.144.0): it reads ONE declared cohort run of `scripts/build_xtgk_cohort.py` and writes
``<provider>.md``, ``stdout.txt`` (the summary it printed) and ``provenance.json`` (the xG model's provenance block).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
from scripts._stages import FileSet, Param, Pipeline, Stage, main
from silly_kicks.spadl.utils import add_possessions
from silly_kicks.xtgk import (
    EmpiricalTurnoverValue,
    MarkovPossessionValue,
    MirroredTurnoverCost,
    PressureLevels,
    compute_xt_gk_v2,
)
from silly_kicks.xtgk._possession_value import flat_zones  # NaN-coord-safe (real cohorts carry NaN coords)

_SHOT = spadlconfig.actiontype_id["shot"]


class _ConstRho:
    """Frames-free stub for the CI smoke; the owner-run injects the real GkRetentionModel."""

    def predict_proba(self, features):
        return np.full(len(features), 0.75)


def _possession_reaches_shot(actions: pd.DataFrame) -> np.ndarray:
    a = actions
    out = np.zeros(len(a), dtype=int)
    typ = a["type_id"].to_numpy()
    poss = a["possession_id"].to_numpy()
    for i in range(len(a)):
        for j in range(i, len(a)):
            if poss[j] != poss[i]:
                break
            if typ[j] == _SHOT:
                out[i] = 1
                break
    return out


def _auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    if ok.sum() < 2 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], s[ok]))


def _destination_only_v(
    test: pd.DataFrame, v: MarkovPossessionValue, pl: PressureLevels, pressure_column: str
) -> np.ndarray:
    zd = flat_zones(test["end_x"], test["end_y"])
    zones_arg = flat_zones(test["start_x"], test["start_y"]) if pl.mode == "zone_conditional" else None
    lv = pl.apply(test[pressure_column], zones=zones_arg)
    return np.array([v.value(int(z), int(p)) for z, p in zip(zd, lv, strict=True)])  # type: ignore[arg-type]


def construct_validity_scores(
    actions: pd.DataFrame,
    *,
    xg_column: str,
    pressure_column: str,
    retention=None,
    turnover_cost=None,
    kappa: float = 1.0,
) -> dict:
    a = actions.reset_index(drop=True)
    if "possession_id" not in a.columns:
        a = add_possessions(a)
    train_mask = (a["possession_id"] % 2 == 0).to_numpy()  # out-of-sample by possession parity
    train, test = a[train_mask].copy(), a[~train_mask].copy()
    pl = PressureLevels().fit(train[pressure_column])
    v = MarkovPossessionValue().fit(train, xg_column=xg_column, pressure_column=pressure_column, pressure_levels=pl)
    # FAITHFUL V_opp (Jeff S2.3): observed post-turnover, possession-bound, bin-widened -- fit on TRAIN
    # (no leakage into the AUC). Default production; a caller may inject a different TurnoverCost.
    if turnover_cost is None:
        turnover_cost = EmpiricalTurnoverValue(min_support=30).fit(
            train, xg_column=xg_column, pressure_column=pressure_column, pressure_levels=pl
        )
    tc = turnover_cost

    # target on the FULL test (the forward scan needs the intact possession sequence), then restrict to the
    # GK-distribution domain (where rho / v2 are defined; compute_xt_gk_v2 does not self-gate).
    y_full = _possession_reaches_shot(test)
    if "is_gk_distribution" in test.columns:
        gk = test["is_gk_distribution"].fillna(False).to_numpy(dtype=bool)
    else:
        gk = np.ones(len(test), dtype=bool)  # synthetic CI fixtures: no domain column -> all-test
    test_gk = test[gk].reset_index(drop=True)
    y = y_full[gk]

    if retention is None:
        retention = _ConstRho()
        feats = pd.DataFrame(index=test_gk.index)  # _ConstRho ignores content
    else:
        from silly_kicks.xtgk._retention_features import extract_retention_features

        feats = extract_retention_features(test_gk, pressure_column=pressure_column)

    v2 = compute_xt_gk_v2(
        test_gk,
        possession_value=v,
        retention=retention,
        turnover_cost=tc,
        pressure_column=pressure_column,
        pressure_levels=pl,
        retention_features=feats,
        kappa=kappa,
    )
    raw_completion = (test_gk["result_id"] == spadlconfig.result_id["success"]).astype(int).to_numpy()
    dest = _destination_only_v(test_gk, v, pl, pressure_column)

    v2_arr = v2["xt_gk_v2"].to_numpy()
    v2_auc, raw_auc, dest_auc = _auc(y, v2_arr), _auc(y, raw_completion), _auc(y, dest)
    # the lift over the two baselines (the v1 composite left with v1, ADR-121; owner ruling 16)
    baselines = [b for b in (raw_auc, dest_auc) if np.isfinite(b)]
    lift = float(v2_auc - max(baselines)) if (np.isfinite(v2_auc) and baselines) else float("nan")

    # component decomposition (did the faithful V_opp un-swamp the value-added rho*dV term?)
    pos, pev, ret, dzv = (
        v2[c].to_numpy() for c in ("xt_gk_v2_position", "xt_gk_v2_pev", "xt_gk_v2_retention_loss", "xt_gk_v2_dzv")
    )
    mags = {
        k: float(np.nanmean(np.abs(x)))
        for k, x in (("position", pos), ("pev", pev), ("retention_loss", ret), ("dzv", dzv))
    }
    tot = sum(mags.values()) or 1.0
    decomposition = {
        "share": {k: v / tot for k, v in mags.items()},
        "auc_rho_dv": _auc(y, pos + pev),  # value-added alone
        "auc_partial": _auc(y, pos + pev + ret),  # + retention loss
        "auc_full": v2_auc,
    }

    return {
        "xt_gk_v2": {"auc": v2_auc},
        "raw_completion": {"auc": raw_auc},
        "destination_xt": {"auc": dest_auc},
        "lift": lift,
        "decomposition": decomposition,
        "n_test_gk": len(test_gk),
        # fitted TRAIN artifacts for the owner-run report (R1 disentanglement / R4 resolution map); underscore
        # keys are report-only and skipped by _write_report's table.
        "_v": v,
        "_pl": pl,
        "_train": train,
        "_turnover_cost": tc,
        "_xg_column": xg_column,
        "_pressure_column": pressure_column,
        "_note": (
            "GK-distribution-domain eval (is_gk_distribution); V out-of-sample (possession-parity split), "
            "rho IN-SAMPLE (the production model serves its training population); V is ~expected first-shot "
            "xG so absolute AUC vs possession-reaches-shot is partly circular -- read LIFT over max(baselines). "
            "V_opp = faithful observed-post-turnover (possession-bound), TRAIN-fit."
        ),
    }


def _deep_cell_disentanglement(scores: dict) -> tuple[list[str], dict[int, int]]:
    """R1: per deep cell, mean across terciles of the production possession-bound V_opp, the mirror proxy,
    and the 10s-capped sensitivity, + native n + modal resolution level. Separates 'mirror over-stated'
    (pb << mirror at real support) from 'window shrinks V_opp' (10s << pb). R4: resolution-level census."""
    import numpy as np

    from silly_kicks.xtgk._diagnostics import DEEP_ZONE_CELLS
    from silly_kicks.xtgk._turnover import EmpiricalTurnoverValue

    v, pl, train = scores["_v"], scores["_pl"], scores["_train"]
    emp_pb = scores["_turnover_cost"]  # possession-bound production
    xg_col, p_col = scores["_xg_column"], scores["_pressure_column"]
    emp_10s = EmpiricalTurnoverValue(min_support=30, window_seconds=10.0).fit(
        train, xg_column=xg_col, pressure_column=p_col, pressure_levels=pl
    )
    mirror = MirroredTurnoverCost(v)
    rows = [
        "\n### R1 deep-cell disentanglement (V_opp, train-fit; mean over terciles)\n",
        "| zone | possession-bound (prod) | mirror (proxy) | 10s (sens.) | native n | level |\n"
        "|---|---|---|---|---|---|\n",
    ]
    level_census: dict[int, int] = {0: 0, 1: 0, 2: 0, -1: 0}
    for c in DEEP_ZONE_CELLS:
        pb = np.mean([emp_pb.value(c, p) for p in (1, 2, 3)])
        mi = np.mean([mirror.value(c, p) for p in (1, 2, 3)])
        te = np.mean([emp_10s.value(c, p) for p in (1, 2, 3)])
        nmin = int(min(emp_pb.support(p).ravel()[c] for p in (1, 2, 3)))
        lvl = int(np.bincount([emp_pb.resolution_level(p).ravel()[c] + 1 for p in (1, 2, 3)]).argmax()) - 1
        level_census[lvl] = level_census.get(lvl, 0) + 1
        rows.append(f"| {c} | {pb:.4f} | {mi:.4f} | {te:.4f} | {nmin} | {lvl} |\n")
    rows.append(
        f"\n> Read: **possession-bound << mirror at real support (level 0/1)** = the mirror over-stated deep "
        f"threat (the genuine finding). **10s << possession-bound** = window shrinkage (an artifact -- NOT the "
        f"finding). Level census over {len(DEEP_ZONE_CELLS)} deep cells: "
        f"native {level_census.get(0, 0)} / block {level_census.get(1, 0)} / "
        f"global {level_census.get(-1, 0) + level_census.get(2, 0)} "
        f"(a global-fallback deep cell is NOT a real estimate).\n"
    )
    return rows, level_census


def report_markdown(provider: str, variant: str, scores: dict) -> str:
    """The construct-validity report of one provider (``<provider>.md``)."""
    d = scores["decomposition"]
    disentangle, _ = _deep_cell_disentanglement(scores)
    lines = [
        f"# xT-GK v2 construct-validity -- {provider} (FAITHFUL V_opp)\n",
        f"- rho variant: `{variant}` * GK-distribution test rows: **{scores['n_test_gk']}** * "
        f"V_opp = faithful observed-post-turnover, possession-bound, TRAIN-fit\n",
        "\n| metric | AUC | n |\n|---|---|---|\n",
        f"| **xt_gk_v2** | {scores['xt_gk_v2']['auc']:.4f} | {scores['n_test_gk']} |\n",
        f"| raw_completion | {scores['raw_completion']['auc']:.4f} | {scores['n_test_gk']} |\n",
        f"| destination_xt | {scores['destination_xt']['auc']:.4f} | {scores['n_test_gk']} |\n",
        f"\n**LIFT** (v2 - max baseline, full GK-test): **{scores['lift']:+.4f}**\n",
        "\n### Component decomposition (did the faithful V_opp un-swamp rho*dV?)\n",
        "| term | \\|mean\\| share |\n|---|---|\n" + "".join(f"| {k} | {v:.0%} |\n" for k, v in d["share"].items()),
        f"\nAUC (harness target): **rho*dV alone {d['auc_rho_dv']:.4f}** * +retention {d['auc_partial']:.4f} * "
        f"full {d['auc_full']:.4f}\n",
        *disentangle,
        f"\n> {scores['_note']}\n",
    ]
    return "".join(lines)


def _validate_work(key, ctx) -> FileSet:
    """The cohort run through the frame-aware prep, the construct-validity scores with the provider's rho, the report,
    the summary lines and the xG model's provenance block."""
    from scripts._retention_cohort import resolve_retention_model
    from scripts.build_xtgk_cohort import read_cohort_run, xg_provenance
    from scripts.validate_xtgk_possession_value import (
        _FRAME_PRESENT_COLUMN,
        _PRESSURE_COLUMN,
        _XG_COLUMN,
        prepare_cohort,
    )
    from silly_kicks.xtgk._retention import variant_key_for_provider

    raw, manifest = read_cohort_run(provider=ctx.params.get("provider"))
    provider = manifest["provider"]
    actions = prepare_cohort(raw, pressure_column=_PRESSURE_COLUMN, frame_present_column=_FRAME_PRESENT_COLUMN)
    # ADR-036 two-leg SP5: the report MUST name which rho produced it, else leg 1 (pre-fix rho) and
    # leg 2 (retrained rho) are indistinguishable in their own artifacts.
    weights = ctx.params["retention_weights"]
    variant = weights or f"variant:{variant_key_for_provider(provider)}"
    rho = resolve_retention_model(provider, weights)
    scores = construct_validity_scores(actions, xg_column=_XG_COLUMN, pressure_column=_PRESSURE_COLUMN, retention=rho)
    printed = [f"provider={provider} rho={variant} n_test_gk={scores['n_test_gk']}"]
    printed += [f"  {k}: AUC={scores[k]['auc']:.4f}" for k in ("xt_gk_v2", "raw_completion", "destination_xt")]
    printed.append(f"  LIFT (v2 - max baseline) = {scores['lift']:+.4f}")
    prov = {"provider": provider, "rho": variant, **xg_provenance(manifest)}
    prov |= {"run_commit": ctx.prov["commit"], "run_tree_dirty": ctx.prov["dirty"]}
    return FileSet(
        {
            f"{provider}.md": report_markdown(provider, variant, scores).encode("utf-8"),
            "stdout.txt": ("\n".join(printed) + "\n").encode("utf-8"),
            "provenance.json": (json.dumps(prov, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        }
    )


#: The rho artifact directory that overrides the provider's bundled variant (the ADR-036 two-leg SP5 re-run).
RETENTION_WEIGHTS = Param(
    "retention_weights", str, None, help="a rho artifact dir (model.json + SHA256SUMS) in the job's checkout"
)
#: The provider of the job's one cohort run (a per-provider job names it; the reader then refuses another's run).
COHORT_PROVIDER = Param(
    "provider", str, None, help="the provider of the declared cohort run; a cohort of another provider is refused"
)

PIPELINE = Pipeline(
    name="validate_xtgk_v2",
    module="scripts.validate_xtgk_v2",
    params=(RETENTION_WEIGHTS, COHORT_PROVIDER),
    stages=(
        Stage(
            name="validate",
            units=lambda ctx: ["only"],
            work=_validate_work,
            reduce=lambda r, ctx: r["only"],
            params=("retention_weights", "provider"),
        ),
    ),
    output="validate",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
