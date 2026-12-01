"""TF-19 PR-3b: run the xS-arm GK-substitution probe end-to-end on GradientSports matches, for the
v1 (random-outfielder) and/or v2 (model-relevant-defender, ADR-037 amendment) placebo variants.

Reported-not-gated harness (mirrors scripts/validate_xcross_causal.py). Loads GS matches via the
pining loader, and PER MATCH: builds ghost frames + targets via the gkdv engine and computes the
xS substitution deltas ONCE PER VARIANT (each variant's placebo_out population in its own frame so
evaluate_xs_probe never sees both; spec S5). Pools the tidy DELTAS (not raw frames -- memory),
evaluates each variant, computes the spec 3.5 re-gate verdict + a targets->used->band
reconciliation + the v2 non-gating attacker diagnostic, and writes {metrics.json, report.md}.

GS-only by construction (the GS-only GKDV measurement rule); the public xS model is GS-free
(skillcorner+idsse), so every GS match is held-out.

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus: one unit per match (its tidy
deltas, its ghost-engine report and targets as counters), then the report unit. Run (v2 deliverable, records the
blindness lock-commit hash):
  python -m scripts.validate_xs_probe --dataset tracking_corpus --variant both --lock-commit <sha> --run-all \
      --out docs/research/tf19_pr3b_xs_v2
"""

from __future__ import annotations

import json
import pathlib
import warnings
from typing import cast

import numpy as np
import pandas as pd

from scripts._research_models import models_params, models_token
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from silly_kicks.gkdv import build_ghost_frames, provenance_to_targets
from silly_kicks.tracking._ghost_gk import GhostGkModel
from silly_kicks.tracking._model_eval import (
    PROBE_WRAPPERS,
    evaluate_xs_probe,
    regate_verdict,
    substitution_deltas,
)
from silly_kicks.tracking._xshot_occurrence import XShotOccurrenceModel

_PROVIDERS = ["gradientsports"]  # GS-only GKDV measurement rule (NOT a CLI knob)


def re_gate(probe_verdict: str, entanglement: str) -> str:
    """Map the xS probe verdict to the spec 3.5 re-gate outcome (arm='shot')."""
    return regate_verdict(arm="shot", probe_verdict=probe_verdict, entanglement=entanglement)


def _n_unique_gk_frames(deltas: pd.DataFrame) -> int:
    gk = deltas[deltas["actor_role"] == "gk"]
    return len(gk[["game_id", "period_id", "frame_id"]].drop_duplicates())


def _attacker_diag_p95(deltas: pd.DataFrame) -> float:
    """Non-gating attacker-diagnostic p95 (95th pct of per-replicate medians); NaN when absent (v1)."""
    sub = deltas[deltas["actor_role"] == "attacker_diag"]
    rep_med = sub.groupby("replicate")["delta_p"].median()
    return float(np.percentile(rep_med, 95.0)) if len(rep_med) else float("nan")


_VARIANT_PLACEBO = {"v1": "random", "v2": "model_relevant_def"}
_VARIANT_WRAPPER = {"v1": "xs", "v2": "xs_v2"}


def _fmt(v):  # absent prongs on the unmeasurable early-return branch read oddly as "None"
    return "n/a (unmeasurable)" if v is None else v


#: Joins a match id to a drop reason inside a FLAT counter dict. `_driver._merge_counters` sums ints
#: and merges `{str: int}` dicts; it cannot carry a dict OF dicts, so the per-match breakdown is
#: encoded on a composite key and split back out on read.
_BY_MATCH_SEP = "::"


def _flatten_by_match(match_id, reasons) -> dict[str, int]:
    """`{reason: n}` for one match -> `{"<match_id>::<reason>": n}`, refusing an ambiguous component.

    Validated rather than trusted, for the same reason `_driver.join_key` validates its components:
    a component containing the separator makes the split ambiguous, and the resulting mis-attributed
    counts would be silent -- a plausible per-match breakdown assembled from the wrong rows.
    """
    out: dict[str, int] = {}
    for reason, n in dict(reasons).items():
        if _BY_MATCH_SEP in str(match_id) or _BY_MATCH_SEP in str(reason):
            raise ValueError(
                f"{_BY_MATCH_SEP!r} appears in match_id={match_id!r} or reason={reason!r}; the "
                f"per-match counter key would split ambiguously and mis-attribute drop reasons"
            )
        out[f"{match_id}{_BY_MATCH_SEP}{reason}"] = int(n)
    return out


def _per_match_records(counters: dict) -> list[dict]:
    """Rebuild `metrics["per_match"]` from the pass's counters.

    Sourced from the counters rather than from the combined frame because a match that produced NO
    deltas still has a record -- `n_targets == 0` is exactly what `n_contributing` counts -- and an
    empty shard carries no columns to recover it from.
    """
    by_match: dict[str, dict] = {}
    for key, n in counters.get("drop_reasons_by_match", {}).items():
        mid, _, reason = key.partition(_BY_MATCH_SEP)
        by_match.setdefault(mid, {})[reason] = n
    targets = counters.get("n_targets_by_match", {})
    frames_in = counters.get("n_frames_in_by_match", {})
    frames_scored = counters.get("n_frames_scored_by_match", {})
    return [
        {
            "match_id": mid,
            "n_frames_in": frames_in.get(mid),
            "n_frames_scored": frames_scored.get(mid),
            "drop_reasons": by_match.get(mid, {}),
            "n_targets": targets[mid],
        }
        # Sorted so the artifact is stable across a resume, where the shard order is the KEY order
        # rather than the order the loader happened to yield matches in on the first pass.
        for mid in sorted(targets)
    ]


def _variants(variant: str) -> list[str]:
    return ["v1", "v2"] if variant == "both" else [variant]


def _match_deltas(item, *, variants: list[str], seed: int, ghost_model, xs_model) -> tuple[pd.DataFrame | None, dict]:
    """One match: the ghost frames and targets via the gkdv engine, then the xS substitution deltas ONCE PER VARIANT,
    and the per-match metadata the tidy delta frame CANNOT carry (the ghost report, the targets)."""
    htid = cast("int | str", item.home_team_id)  # loader yields `object`; the engine wants int | str
    _cf, prov, report = build_ghost_frames(item.frames, model=ghost_model, home_team_id=htid)
    targets = provenance_to_targets(prov, frames=item.frames, home_team_id=htid)
    # One full substitution_deltas per variant per match: recomputing the pool-independent
    # gk/nearest_def rows is ~13% redundant but keeps each variant's placebo_out population in its OWN
    # frame, so evaluate_xs_probe never sees v1's random AND v2's defender placebo together. Keep only
    # the TIDY deltas -> peak memory is one match.
    parts = [
        substitution_deltas(
            xs_model,
            item.frames,
            arm="xs",
            mode="targets",
            targets=targets,
            seed=seed,
            placebo=_VARIANT_PLACEBO[v],
        ).assign(variant=v)
        for v in variants
    ]
    meta = {
        "n_matches": 1,
        # `_merge_counters` sums ints and merges FLAT {str: int} dicts -- it cannot carry a
        # dict of dicts, so the per-match breakdown is keyed on a composite. Preserved rather
        # than aggregated corpus-wide because `metrics["per_match"]` is a published field of
        # a cited artifact, and quietly coarsening it is a schema break wearing a refactor's
        # clothes.
        "n_frames_in_by_match": {str(item.match_id): report.n_frames_in},
        "n_frames_scored_by_match": {str(item.match_id): report.n_frames_scored},
        "n_targets_by_match": {str(item.match_id): len(targets)},
        "drop_reasons_by_match": _flatten_by_match(item.match_id, report.drop_reasons),
    }
    return (pd.concat(parts, ignore_index=True) if parts else None), meta


def _metrics(
    combined: pd.DataFrame,
    counters: dict,
    *,
    variants: list[str],
    entanglement: str,
    seed: int,
    tracking_limit: int | None,
    lock_commit: str | None,
    prov: dict,
) -> dict:
    """The probe's metrics from the pooled deltas and the per-match counters: each variant evaluated, the spec 3.5
    re-gate verdict, the targets->used->band reconciliation, the corpus record and the run's provenance."""
    per_match = _per_match_records(counters)
    if not per_match:
        raise ValueError("no GS matches in the staged corpus -- check --dataset / --match-ids-json")
    per_variant_deltas = {
        v: [combined[combined["variant"] == v].drop(columns="variant").reset_index(drop=True)] for v in variants
    }

    # Distinct game_id per match is a LOAD-BEARING premise (dose-response groups by game_id + needs
    # MIN_GAMES=8; the evaluator's duplicate-key guard raises on shared (game_id,period_id,frame_id)).
    # GS ids are 1:1 with native_match_id, so this is insurance -- guard the premise, don't assert it.
    n_games = int(pd.concat(per_variant_deltas[variants[0]], ignore_index=True)["game_id"].nunique())
    n_contributing = sum(1 for m in per_match if m["n_targets"] > 0)
    if n_games < n_contributing:
        warnings.warn(
            f"game_id collision: {n_games} distinct games from {n_contributing} contributing matches "
            "-- dose-response will undercount games and the duplicate-key guard may raise",
            stacklevel=2,
        )

    results = {}
    for v in variants:
        pooled = pd.concat(per_variant_deltas[v], ignore_index=True)
        res = evaluate_xs_probe(pooled)  # the exact evaluator the wrappers wrap
        res["n_frames_used"] = _n_unique_gk_frames(pooled)  # re-add what the wrapper computes
        if v == "v2":
            res["rule"] = "xs-dose-banded-v2"
            res["placebo_pool"] = "model_relevant_def"
            res["attacker_diag_p95"] = _attacker_diag_p95(pooled)
        results[v] = {
            "probe": res,
            "regate_verdict": re_gate(res["verdict"], entanglement),
            "rule_constants": PROBE_WRAPPERS[_VARIANT_WRAPPER[v]]["rule_constants"],
        }

    ref = results[variants[0]]["probe"]  # gk stratum is pool-independent -> n_frames_used identical
    total_targets = sum(m["n_targets"] for m in per_match)
    used = ref["n_frames_used"]
    reconciliation = {  # make silent band-shrink visible; name the distinct-game premise
        "total_targets": total_targets,
        "n_frames_used": used,
        "n_distinct_games": n_games,
        "gated_band_n": ref.get("gated_band_n"),
        # NB: a targets->used drop is non-zero BY CONSTRUCTION -- the ghost engine resolves the ball
        # carrier with the GHOST model's carrier_params while the probe's _eligible_groups uses the XS
        # model's, with no passthrough to align them. Read the >0.5 flag as "larger than that baseline."
        "targets_to_used_drop_frac": (1.0 - used / total_targets) if total_targets else None,
    }

    return {
        "arm": "xs",
        "variants": results,
        # NOT inert: this was written expecting a `fail`, and the v2 probe returned `pass` -- at
        # which point regate_verdict consults it and it DECIDES joins vs joins_with_caveat. The
        # default value is a carry-forward from the cross arm's registration, so a run that does not
        # pass --entanglement is reporting an UNMEASURED input for this arm.
        "entanglement": entanglement,
        "reconciliation": reconciliation,
        "corpus": {
            "providers": _PROVIDERS,
            "n_matches": len(per_match),
            "match_ids": [m["match_id"] for m in per_match],
        },
        "per_match": per_match,
        "seed": seed,
        "tracking_limit": tracking_limit,
        "rng_discipline": "per-match placebo streams (substitution_deltas per match+variant, seed pinned)",
        "lock_commit": lock_commit or prov["commit"],
        "run_commit": prov["commit"],
        # The lock commit says what the protocol was REGISTERED against; this says whether the tree
        # that actually ran matched it. Without the flag the two are indistinguishable in the record.
        "run_tree_dirty": prov["dirty"],
        "run_tree_state": prov.get("tree_state"),
    }


def _dose_ladder_line(p: dict) -> str:
    """The dose-response ladder IS the effect -- surface it even when the prongs are omitted."""
    dl = p.get("dose_ladder")
    if not dl:
        return "- dose ladder: n/a (unmeasurable)"
    parts = "   ".join(f"{float(k):.0f} m: {float(v):.4f}" for k, v in dl.items())
    return f"- dose ladder (median |deltaxS| by ghost displacement): {parts}"


def _dose_ratio_line(p: dict) -> str:
    """Effect-vs-control at the 2 m dose -- the number the ratio prong WOULD have used."""
    dl, nd = p.get("dose_ladder"), p.get("nearest_def_median")
    if not dl or not nd:  # `not nd` also guards a zero control (no division)
        return "- effect vs control ratio (2 m / nearest-def): n/a (unmeasurable)"
    d2 = dl.get("2.0") if dl.get("2.0") is not None else next(iter(dl.values()))
    return f"- effect vs control ratio (2 m / nearest-def): {float(d2) / float(nd):.2f}x"


def _variant_block(name: str, entry: dict, rc: dict) -> list[str]:
    p = entry["probe"]
    prongs_omitted = p.get("gated_band_median") is None
    lines = [
        f"### {name}: `{p['verdict']}`   re-gate: `{entry['regate_verdict']}`"
        + (f"   ({p['placebo_pool']} placebo)" if p.get("placebo_pool") else "   (random placebo)"),
        f"- gated_band_n: {p.get('gated_band_n')} (needs >= {rc.get('min_band_n')})   "
        f"frames_used: {p.get('n_frames_used')}",
        _dose_ladder_line(p),
        f"- nearest_def control: {_fmt(p.get('nearest_def_median'))}   "
        f"placebo_p95: {_fmt(p.get('placebo_p95'))}   gated_band_median: {_fmt(p.get('gated_band_median'))}",
        _dose_ratio_line(p),
        f"- dose_response rho / p: {_fmt(p.get('dose_response_rho'))} / {_fmt(p.get('dose_response_p'))}"
        + ("   (prongs omitted -- unmeasurable)" if prongs_omitted else ""),
    ]
    if p.get("attacker_diag_p95") is not None:
        lines.append(f"- attacker diagnostic p95 (non-gating): {_fmt(p.get('attacker_diag_p95'))}")
    return lines


def _render(m: dict) -> str:
    rec = m["reconciliation"]
    variants = m["variants"]
    body = [
        "# TF-19 PR-3b xS-arm probe -- v1 (random) vs v2 (model-relevant defenders)",
        "",
        f"**Entanglement:** {m['entanglement']}   **seed:** {m['seed']}   "
        f"**Matches:** {m['corpus']['n_matches']}   **Games:** {rec.get('n_distinct_games')}",
        f"**Lock commit:** `{m.get('lock_commit')}`   **Run commit:** `{m.get('run_commit')}`   "
        "(blindness: constants locked before the run; verify any intervening diff is inert)",
        "",
    ]
    if "v2" in variants:  # the honest framing is ABOUT v2 -> only print it on a run that has v2
        body += [
            "## The honest framing",
            "- v2 changes EXACTLY ONE thing vs v1: the placebo pool (random outfielder -> ball-nearest "
            "defenders). The defender placebo is a WEAKER control than nearest_def, so it is INERT in the "
            "ratio (`max()` pins to nearest_def); its job is to clear the no_valid_placebo gate with a "
            "principled null, not to move the bar.",
            "- The ratio prong is therefore a 'beat nearest_def by 2x' test, near-certain to pass. v2's REAL "
            "decider is the clustered dose-response permutation, which v1 never reached.",
            "- The attacker diagnostic is reported (non-gating): the nearest attacker is the shooter, so "
            "gating on attackers would answer a model-sensitivity question, not a deterrence one.",
            "",
        ]
    for name in ("v1", "v2"):
        if name in variants:
            body += ["## " + ("v1 (frozen random placebo)" if name == "v1" else "v2 (relevance-matched)"), ""]
            body += _variant_block(name, variants[name], variants[name]["rule_constants"])
            body += [""]
    body += [
        "## Targets -> used -> band reconciliation",
        f"- total targets: {rec['total_targets']}   n_frames_used: {rec['n_frames_used']}   "
        f"distinct games: {rec.get('n_distinct_games')}   gated_band_n: {rec['gated_band_n']}",
        f"- targets->used drop frac: {rec['targets_to_used_drop_frac']} "
        "(a drop is EXPECTED -- ghost vs xs carrier-resolver mismatch; read as 'above that baseline').",
        "",
    ]
    return "\n".join(body) + "\n"


def _files(metrics: dict) -> dict[str, bytes]:
    """The probe's two output files: ``metrics.json`` and the ``report.md`` memo."""
    return {
        "metrics.json": json.dumps(metrics, indent=2, default=str).encode("utf-8"),
        "report.md": _render(metrics).encode("utf-8"),
    }


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------

#: The per-match metadata `_work` hands to `_counters` for the SAME item (the executor calls `work(item)` then
#: `counters(item, frame)` in that order, single-threaded per unit, so the stash is well-defined).
_META: dict = {}


def _pin(params) -> dict | None:
    """The ``--match-ids-json`` pin, ``{provider: [ids]}`` (None: every staged GS match)."""
    pin = params["match_ids_json"]
    return json.loads(pathlib.Path(pin).read_text(encoding="utf-8")) if pin else None


def _refs(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(ctx.data_root, ctx.params["dataset"], providers=_PROVIDERS, match_ids=_pin(ctx.params))[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, tracking_limit=ctx.params["tracking_limit"])


#: The refit models a re-run reads: the manifest wheel artifacts of the ghost-GK and xShot defaults.
_MODELS = ("ghost_default", "xshot_default")


def _models(params) -> tuple:
    """``(ghost-GK model, xShot model, their folders)``: a re-run's declared refit models, else the bundled ones."""
    from scripts._research_models import load_model, model_dirs

    dirs = model_dirs(params, _MODELS)
    # INSTANCES, so build_ghost_frames honors carrier_params; the bundled xShot default is the GS-free public weights
    return (
        load_model(dirs, "ghost_default", GhostGkModel, "default"),
        load_model(dirs, "xshot_default", XShotOccurrenceModel, "default"),
        dirs,
    )


def _models_contract(dirs) -> dict | None:
    from scripts._research_models import models_contract

    return models_contract("validate_xs_probe", dirs)


def _work(item, ctx) -> pd.DataFrame | None:
    ghost_model, xs_model, _dirs = _models(ctx.params)
    frame, meta = _match_deltas(
        item, variants=_variants(ctx.params["variant"]), seed=ctx.params["seed"], ghost_model=ghost_model,
        xs_model=xs_model,
    )  # fmt: skip
    _META.clear()
    _META.update(meta)
    return frame


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["game_id", "variant"])


def _report(key, ctx) -> FileSet:
    from scripts._stages import item_counters

    counters, _unrecorded = item_counters(ctx, "matches")
    metrics = _metrics(
        ctx.upstream("matches"),
        counters,
        variants=_variants(ctx.params["variant"]),
        entanglement=ctx.params["entanglement"],
        seed=ctx.params["seed"],
        tracking_limit=ctx.params["tracking_limit"],
        lock_commit=ctx.params["lock_commit"],
        prov=dict(ctx.prov),
    )
    contract = _models_contract(_models(ctx.params)[2])
    if contract is not None:  # a re-run names the models it read; the default output is unchanged
        metrics["input_contract"] = contract
    return FileSet(_files(metrics))


PIPELINE = Pipeline(
    name="validate_xs_probe",
    module="scripts.validate_xs_probe",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("match_ids_json", str, None, help='JSON {"gradientsports": [ids]} to pin the corpus for reproducibility'),
        Param("tracking_limit", int, None, help="per-match frame cap (dev-smoke only; None=full)"),
        Param(
            "entanglement",
            str,
            "inside_band",
            help=(
                "shot-arm GK-confounder entanglement, from scripts/validate_xshot_causal.py "
                "(docs/research/tf19_causal/xshot/). NOT inert: regate_verdict consults this whenever "
                "the probe verdict is `pass`, which the xS v2 run returned -- so it DECIDES "
                "joins vs joins_with_caveat. The default is a carry-forward from the cross arm's "
                "ADR-037 registration, not a measurement of this arm."
            ),
        ),
        Param("seed", int, 42),
        Param(
            "variant",
            str,
            "both",
            choices=("v1", "v2", "both"),
            help="which placebo variant(s) to run (default: both, side by side)",
        ),
        Param(
            "lock_commit",
            str,
            None,
            help="the commit that froze the v2 pool+constants (auditable blindness; defaults to the run commit). "
            "Record it so the git DAG shows constants-locked-before-run.",
        ),
        *models_params(),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            counters=lambda _item, _frame: dict(_META),
            reduce=_reduce,
            # What determines a shard's CONTENT: the two models whose substitution produces the deltas, the
            # placebo pool each variant draws, the seed pinning those draws, and the frame cap the engine sees.
            # `--entanglement` is consumed downstream by the verdict, not by the deltas. `--match-ids-json` chooses
            # WHICH matches are walked: it joins the token too, since the stage's reduce (the pooled deltas) is
            # reused whenever the token matches.
            params=("variant", "seed", "tracking_limit", "match_ids_json", "models", "models_from", "research_rerun"),
            declare=lambda params: {
                "ghost_model": "default",
                "xs_model": "default",
                "models": models_token(params, _MODELS),  # a re-run's model files
                "placebos": [_VARIANT_PLACEBO[v] for v in _variants(params["variant"])],
                # The pin's CONTENT, not only its path: a rewritten pin file under the same path is a new selection.
                "match_ids": {k: sorted(map(str, v)) for k, v in sorted((_pin(params) or {}).items())},
            },
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            params=(
                "variant",
                "seed",
                "tracking_limit",
                "entanglement",
                "lock_commit",
                "models",
                "models_from",
                "research_rerun",
            ),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
