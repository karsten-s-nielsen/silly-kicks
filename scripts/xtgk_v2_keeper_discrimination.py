"""W5 (4.45.0): keeper discrimination -- the real SP5 instrument (Jeff's Bravo/Navas reranking mode).

The program exists to fix v1's keeper NON-discrimination (near-constant per-keeper mean). Here we ask,
on the FAITHFUL metric: does xt_gk_v2 separate keepers where v1 was flat? Descriptive (V_opp fit on the
FULL cohort, R4). Discrimination = ICC on the ACTION-level values grouped by player_key (within-keeper
replication), NOT collapsed per-keeper means (that would be degenerate, R2). Per-keeper mean is used only
for the ranking. CV is reported secondary (unstable near zero mean). Honest-reporting: report whatever it
shows (S3) -- if v2 is still keeper-flat, that is the finding.
The stored v1 composite left the report with v1 (ADR-121; the library xG spec, section 5.6, item 4, owner
ruling 16).

An ADR-128 pipeline (refit 4.144.0): it reads ONE declared cohort run of `scripts/build_xtgk_cohort.py` (``player_key``
is the library's resolved keeper identity) and writes ``keeper_discrimination.md`` (this run's block),
``stdout.txt`` (the summary it printed) and ``provenance.json`` (the xG model's provenance block).
"""

from __future__ import annotations

import json

from scripts._stages import FileSet, Pipeline, Stage, main
from scripts.validate_xtgk_v2 import COHORT_PROVIDER, RETENTION_WEIGHTS

# Delete-and-depend (TF-19 PR-3): the two statistics were lifted VERBATIM into the library
# so gkdv/ -- which cannot import from scripts/ -- shares one body. `keeper_spread` was
# renamed `group_spread` at lift time (nothing in it is keeper-specific).
from silly_kicks._group_metrics import DEFAULT_MIN_N, group_spread

_MIN_N = DEFAULT_MIN_N  # a-priori: min distributions per keeper for a stable within-keeper term


def report_markdown(provider: str, variant: str, n_actions: int, v2: dict) -> str:
    """This run's keeper-discrimination block (``keeper_discrimination.md``)."""

    def _rank(rows, top=8):
        return "".join(f"| {i + 1} | `{k}` | {mean:+.4f} | {n} |\n" for i, (k, mean, n) in enumerate(rows[:top]))

    lines = [
        f"# xT-GK v2 keeper discrimination -- {provider} (FAITHFUL V_opp)\n",
        f"- rho variant: `{variant}` * GK-distribution actions: **{n_actions}** * min {_MIN_N} dist/keeper * "
        f"V_opp fit on FULL cohort (descriptive spread)\n",
        "\n| metric | ICC (action-level) | CV (means, unstable) | n keepers |\n|---|---|---|---|\n",
        f"| **xt_gk_v2** | **{v2['icc']:.4f}** | {v2['cv']:.3f} | {v2['n_keepers']} |\n",
        "\n> ICC = between-keeper variance / total (action-level; NOT per-keeper means). Higher = separates "
        "keepers more. CV = std/|mean| of per-keeper means (secondary; unstable when the metric mean ~ 0). "
        "**S3: report whatever it shows** -- if v2's ICC ~ v1's, v2 is still keeper-flat on the faithful metric.\n",
        "\n### xt_gk_v2 top keepers (per-action mean; face validity -- the owner's coaching eye)\n"
        "| # | player_key | v2 mean | n |\n|---|---|---|---|\n" + _rank(v2["ranking"]),
    ]
    return "".join(lines) + "\n---\n"


def _discrimination_work(key, ctx) -> FileSet:
    """The cohort run through the frame-aware prep, V and V_opp fit on the full cohort, xt_gk_v2 on the
    GK-distribution actions, and the action-level spread by keeper."""
    from scripts._retention_cohort import resolve_retention_model
    from scripts.build_xtgk_cohort import read_cohort_run, xg_provenance
    from scripts.validate_xtgk_possession_value import (
        _FRAME_PRESENT_COLUMN,
        _PRESSURE_COLUMN,
        _XG_COLUMN,
        prepare_cohort,
    )
    from silly_kicks.xtgk import (
        EmpiricalTurnoverValue,
        MarkovPossessionValue,
        PressureLevels,
        compute_xt_gk_v2,
        finite_coord_mask,
    )
    from silly_kicks.xtgk._resolved_geometry import GK_GEOMETRY_SOURCE_COLUMN
    from silly_kicks.xtgk._retention import variant_key_for_provider
    from silly_kicks.xtgk._retention_features import extract_retention_features

    raw, manifest = read_cohort_run(provider=ctx.params.get("provider"))
    provider = manifest["provider"]
    full = prepare_cohort(raw, pressure_column=_PRESSURE_COLUMN, frame_present_column=_FRAME_PRESENT_COLUMN)
    pl = PressureLevels().fit(full[_PRESSURE_COLUMN])
    v = MarkovPossessionValue().fit(full, xg_column=_XG_COLUMN, pressure_column=_PRESSURE_COLUMN, pressure_levels=pl)
    tc = EmpiricalTurnoverValue(min_support=30).fit(
        full, xg_column=_XG_COLUMN, pressure_column=_PRESSURE_COLUMN, pressure_levels=pl
    )
    # ADR-036 two-leg SP5: every artifact must state WHICH rho produced it, else leg 1 (pre-fix rho)
    # and leg 2 (retrained rho) are indistinguishable in their own reports.
    weights = ctx.params["retention_weights"]
    variant = weights or f"variant:{variant_key_for_provider(provider)}"
    rho = resolve_retention_model(provider, weights)

    gk = full[full["is_gk_distribution"].fillna(False)].reset_index(drop=True)
    feats = extract_retention_features(gk, pressure_column=_PRESSURE_COLUMN)
    v2 = compute_xt_gk_v2(
        gk,
        possession_value=v,
        retention=rho,
        turnover_cost=tc,
        pressure_column=_PRESSURE_COLUMN,
        pressure_levels=pl,
        retention_features=feats,
    )["xt_gk_v2"].to_numpy()
    keys = gk["player_key"].to_numpy()

    # ADR-036 census (B5): the NaN-out count and the resolution provenance have no other scripted
    # source. NOTE the denominator: this cohort is POST-prepare_cohort (frame-absent null-pressure
    # rows are already dropped), so it is <= the spec's raw-domain figures.
    n_nan = int((~finite_coord_mask(gk)).sum())
    printed = [f"  census: {len(gk)} GK-distribution actions (POST-prepare_cohort); {n_nan} NaN-coord -> xt_gk_v2=NaN"]
    if GK_GEOMETRY_SOURCE_COLUMN in gk.columns:
        printed.append(f"  census: gk_geometry_source = {gk[GK_GEOMETRY_SOURCE_COLUMN].value_counts().to_dict()}")
    sv2 = group_spread(v2, keys)
    printed.append(f"provider={provider} n_actions={len(gk)} keepers(v2)={sv2['n_keepers']}")
    printed.append(f"  v2 ICC={sv2['icc']:.4f} CV={sv2['cv']:.3f}")
    prov = {"provider": provider, "rho": variant, **xg_provenance(manifest)}
    prov |= {"run_commit": ctx.prov["commit"], "run_tree_dirty": ctx.prov["dirty"]}
    return FileSet(
        {
            "keeper_discrimination.md": report_markdown(provider, variant, len(gk), sv2).encode("utf-8"),
            "stdout.txt": ("\n".join(printed) + "\n").encode("utf-8"),
            "provenance.json": (json.dumps(prov, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        }
    )


PIPELINE = Pipeline(
    name="xtgk_v2_keeper_discrimination",
    module="scripts.xtgk_v2_keeper_discrimination",
    params=(RETENTION_WEIGHTS, COHORT_PROVIDER),
    stages=(
        Stage(
            name="discrimination",
            units=lambda ctx: ["only"],
            work=_discrimination_work,
            reduce=lambda r, ctx: r["only"],
            params=("retention_weights", "provider"),
        ),
    ),
    output="discrimination",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
