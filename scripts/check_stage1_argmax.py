#!/usr/bin/env python
"""TF-24 Stage-1 confirmation: does the recorded carrier optimum still hold on corrected geometry?

ADR-028 and its follow-ups moved away-team geometry after every Stage-1 sweep on record, so the
question is whether the recorded optimum survives. Two prongs, answering DIFFERENT questions:

1. INVARIANCE -- score the corpus, score its exact point reflection, compare carrier assignments.
   Carrier inference should be orientation-invariant; the threshold (>= 99.9%) is pre-registered in
   spec D5, fixed before any corrected-geometry data was scored.
2. ARGMAX -- re-score the recorded optimum and its nearest trials and report whether the best point
   moved BY MORE THAN THE NOISE.

**BOTH PRONGS USE THE HARNESS'S OWN MACHINERY, and the first draft of this script did not.** That
draft hand-rolled a corpus loop (which `pd.concat`-ed 727M rows and would have OOM'd a 119 GB box),
hand-rolled disjoint folds, and invented a "sentinel delta vs margin" ratio to decide whether a
difference mattered. All three already exist here and are used now:

* the ADR-128 stage runner (refit 4.144.0; before it `scripts/_driver.py::for_each`, ADR-052) streams the corpus
  BY CONSTRUCTION, one unit per match, and resumes after a crash. The OOM is unreachable through it.
* `calibration._cv.match_cv_splits` gives match-stratified folds -- GroupKFold(5) above 7 matches,
  leave-one-match-out below -- so no match appears in both sides.
* `calibration._cv.cv_standard_error` is the noise floor: `std(ddof=1)/sqrt(n_folds)`.

**THE SHIPPED DEFAULT IS NOT THE STORE'S OPTIMUM.** `_ball_carrier.DEFAULT_CARRIER_PARAMS` ships
`beta=0.0, gamma=0.25`; the store recorded `0.000194, 0.22096` -- the optimum ROUNDED. "Does the
SHIPPED default still win?" and "has the ARGMAX moved?" are different questions, so both points are
scored and labelled separately.

`tolerance_m` is HELD at 3.0 and is out of the recommendation BY CONSTRUCTION, not un-tuned: the
carrier-actor objective has no loose-ball negatives, so it presses the radius to the search upper
bound -- an artifact, not a value to apply (see `_ball_carrier.py` docstring + ADR-060). It is
removed from the Stage-1 search space; this confirmation scores `beta`/`gamma` only.

An ADR-128 pipeline (refit 4.144.0, the HF move): its inputs are the staged ``tracking_corpus`` and, as declared
campaign inputs, ONE `calibrate_tracking_defaults` Stage-1 run's ``carrier_best.json`` (the recorded optimum) and
``stage1_trials.json`` (its completed trials, the neighbours' source). ``invariance`` scores one match per unit
(prong 1); ``report`` runs prong 2 and writes ``metrics.json`` and ``carrier_selected.json``.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable

import numpy as np
import pandas as pd

from scripts._provenance import objective_id
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from silly_kicks.calibration import MIN_EFFECT_SIZE

#: Pre-registered in spec D5 BEFORE any corrected-geometry data was scored. A gate whose threshold
#: is chosen after seeing the result is not a gate.
_INVARIANCE_THRESHOLD = 0.999

_PITCH_LENGTH = 105.0
_PITCH_WIDTH = 68.0

#: Held, not swept -- see the module docstring.
_TOLERANCE_M = 3.0

#: The shipped library default, which is the recorded optimum ROUNDED. Scored as its own point.
_SHIPPED_POINT = {"beta": 0.0, "gamma": 0.25}

_VELOCITY_COLUMNS = ("vx", "vy")

#: Bump when the SHAPE of an invariance shard changes, so a resumed pass cannot combine old rows
#: with new ones (the 4.77.1 defect).
_SHARD_SCHEMA_VERSION = "tf24-invariance-1"


def invariance_verdict(*, same: int, total: int) -> str:
    """`"stands"` iff agreement clears the pre-registered threshold.

    Raises on an empty comparison rather than returning `"stands"`: zero frames compared would read
    as perfect invariance, i.e. a gate reporting success having tested nothing.
    """
    if total <= 0:
        raise ValueError("no frames compared; an empty comparison cannot be a pass")
    return "stands" if (same / total) >= _INVARIANCE_THRESHOLD else "sweep"


def stage1_metric_and_direction(prov: dict | None = None) -> tuple[str, object]:
    """The metric name and optimisation direction, READ FROM the sweep's own config.

    `stage1_config` is the single source for both (`metric="carrier_accuracy"`,
    `direction=Direction.MAXIMIZE`). Hard-coding "higher is better" into a `>` here would leave this
    confirmation silently disagreeing with the sweep the day either changes -- the confirmation would
    keep reporting on a design that no longer exists, which is the exact failure mode the whole
    corrected-geometry re-check exists to catch one level up.
    """
    from scripts._input_contract import declare_inputs
    from silly_kicks.calibration._carrier_objective import CarrierAccuracyObjective
    from silly_kicks.calibration._spaces import stage1_config

    # A throwaway in-memory config built ONLY to read metric/direction (never persisted, never run). It still takes
    # the D21 helper's id (plan Task 21: no StoreConfig site is special -- one identity rule everywhere).
    oid = objective_id(
        CarrierAccuracyObjective,
        declare_inputs(driver="check_stage1_argmax", probe="stage1_metric_and_direction"),
        prov=prov,
    )
    cfg = stage1_config(n_trials=1, store_path=":memory:", objective_id=oid)
    return cfg.metric, cfg.direction


def moved_beyond_noise(*, recorded: float, best_alternative: float, se: float, maximize: bool = True) -> bool:
    """True iff the gain over the recorded point exceeds the between-fold standard error.

    Routes through `calibration.exceeds_noise_floor` -- the SAME floor primitive that backs
    `tf25_gate_fires` (provider-specific defaults) and `select_recommended_point` (the Stage-1
    recommendation), so "a difference counts only when it clears that fold set's own SE" has ONE
    definition across the harness. Kept as a thin wrapper rather than a bare call into
    `tf25_gate_fires` because that gate's parameters are named for a MINIMISED Brier; a maximised
    accuracy is turned into a `gain` here first, so the call site reads in accuracy terms rather
    than as its own opposite.

    A `nan`/`inf`/`None` SE (single fold, or an undefined spread) can never justify "moved" -- the
    floor primitive rejects it, exactly as an unmeasurable spread cannot justify a provider default.
    """
    from silly_kicks.calibration import exceeds_noise_floor

    gain = (best_alternative - recorded) if maximize else (recorded - best_alternative)
    return exceeds_noise_floor(gain, se)


def require_velocity(frames: pd.DataFrame) -> None:
    """Raise unless the frames carry USABLE `vx`/`vy`.

    `_ball_carrier` substitutes `pvx = 0.0` when velocity is absent, which makes `beta` inert so
    every candidate scores identically -- an argmax that "cannot move" for a reason that has nothing
    to do with geometry. Checks CONTENT, not just presence: an all-NaN column passes a
    `in frames.columns` test and is exactly as inert.
    """
    missing = [c for c in _VELOCITY_COLUMNS if c not in frames.columns]
    if missing:
        raise ValueError(
            f"frames lack {missing}; `infer_ball_carrier` would substitute 0.0 and make `beta` "
            f"inert, so the argmax could not move regardless of geometry. Refusing to score."
        )
    empty = [c for c in _VELOCITY_COLUMNS if not np.isfinite(frames[c].to_numpy(dtype=float)).any()]
    if empty:
        raise ValueError(
            f"frames carry {empty} but every value is non-finite; `beta` is inert for the same "
            f"reason as an absent column. Refusing to score."
        )


def reflect_frames(frames: pd.DataFrame) -> pd.DataFrame:
    """An exact 180-degree point reflection: positions mirrored, VELOCITIES NEGATED.

    Mirroring positions while leaving velocities pointing the original way is not a reflection --
    `infer_ball_carrier` scores `cand_dists[ci] - beta * v_toward`, so the velocity term is live.
    Prong 1 is structurally BLIND to getting this wrong (beta ~ 0 kills the term); prong 2 is what
    gets corrupted, its neighbours having `beta != 0` by construction. Hence the dedicated test.

    Returns a NEW frame -- a mutating reflection would make the "factual" leg the reflected one.
    """
    out = frames.copy(deep=True)
    out["x"] = _PITCH_LENGTH - frames["x"]
    out["y"] = _PITCH_WIDTH - frames["y"]
    for col in _VELOCITY_COLUMNS:
        if col in frames.columns:
            out[col] = -frames[col]
    return out


def _carrier_series(frames: pd.DataFrame, *, beta: float, gamma: float) -> pd.Series:
    """Carrier assignment keyed by frame, for one parameter point."""
    from silly_kicks.tracking._ball_carrier import infer_ball_carrier

    out = infer_ball_carrier(frames, tolerance_m=_TOLERANCE_M, beta=beta, gamma=gamma)
    idx = pd.MultiIndex.from_frame(out[["game_id", "period_id", "frame_id"]].astype(str))
    return pd.Series(out["ball_carrier_player_id"].astype(str).to_numpy(), index=idx)


def compare_assignments(factual: pd.Series, reflected: pd.Series, *, count_no_carrier_as_agreement: bool) -> dict:
    """Agreement between two carrier assignments.

    **The no-carrier rule is stated, not implied.** Treating `no-carrier == no-carrier` as agreement
    inflates the fraction by every dead-ball frame; excluding them changes the denominator. Either is
    defensible, silence is not. The default EXCLUDES them: the claim under test is about carrier
    CHOICE, and a frame with no carrier expresses none.
    """
    joined = pd.DataFrame({"a": factual, "b": reflected}).dropna(how="all")
    both_none = joined["a"].isin(["nan", "None", "<NA>"]) & joined["b"].isin(["nan", "None", "<NA>"])
    n_no_carrier = int(both_none.sum())
    scored = joined if count_no_carrier_as_agreement else joined[~both_none]
    return {
        "n_frames": len(scored),
        "n_same": int((scored["a"] == scored["b"]).sum()),
        "n_no_carrier": n_no_carrier,
    }


def invariance_rows(
    frames: pd.DataFrame, *, match: str, points: dict, count_no_carrier_as_agreement: bool
) -> pd.DataFrame:
    """One match's invariance counts, as a tidy frame.

    This is the unit's work: it sees ONE match, so the corpus is streamed by construction and the 727M-row
    concatenation that OOM'd the first draft is unreachable here.
    """
    require_velocity(frames)
    mirrored = reflect_frames(frames)
    rows = []
    for label, point in points.items():
        cmp = compare_assignments(
            _carrier_series(frames, **point),
            _carrier_series(mirrored, **point),
            count_no_carrier_as_agreement=count_no_carrier_as_agreement,
        )
        rows.append({"match": match, "point": label, **cmp})
    return pd.DataFrame.from_records(rows)


def build_fold(loaded: Iterable[tuple], *, max_per_provider: int | None = None) -> dict:
    """`{provider: [(actions, frames, home_team_id)]}` -- the shape `CarrierAccuracyObjective` takes -- from
    ``loaded`` ``(provider, actions, frames, home_team_id)`` units.

    A match missing either actions or a home id is SKIPPED and counted, never defaulted: a
    fabricated `home_team_id` would silently mis-orient one match's geometry inside an objective
    whose whole purpose here is to detect geometry-driven change.

    Capped because `_PreparedMatch` retains `frames` plus a dense pre-index for every match in the
    fold. That is the harness's normal setting rather than a compromise -- Stage 1 scores
    match-stratified CV folds, never the whole corpus at once.
    """
    fold: dict[str, list] = {}
    skipped = {"no_actions": 0, "no_home": 0}
    for provider, actions, frames, home in loaded:
        if max_per_provider is not None and len(fold.get(provider, [])) >= max_per_provider:
            continue
        if actions is None or not len(actions):
            skipped["no_actions"] += 1
            continue
        if home is None:
            skipped["no_home"] += 1
            continue
        fold.setdefault(provider, []).append((actions, frames, home))
    if any(skipped.values()):
        print(f"  fold skips (counted, not defaulted): {skipped}", flush=True)
    return fold


def score_points_by_cv_fold(fold: dict, points: dict) -> dict[str, list[float]]:
    """Per-CV-fold carrier accuracy for each candidate point.

    Uses `match_cv_splits` -- the harness's own match-stratified scheme (GroupKFold(5) above 7
    matches, leave-one-match-out below) -- rather than a hand-partitioned fold set. The per-fold
    metrics are what `cv_standard_error` turns into the noise floor, so the split must be the one
    the rest of the harness uses or the SE describes a different design.

    Test sets are disjoint and cover the corpus, so each match is prepared exactly once across all
    folds -- the caching in `CarrierAccuracyObjective` is not wasted by scoring fold-wise.
    """
    from ruthless.result import Candidate

    from silly_kicks.calibration._carrier_objective import CarrierAccuracyObjective
    from silly_kicks.calibration._cv import match_cv_splits

    flat = [(prov, m) for prov, matches in fold.items() for m in matches]
    match_ids = np.array([f"{prov}__{i}" for i, (prov, _m) in enumerate(flat)])
    out: dict[str, list[float]] = {name: [] for name in points}
    for _train_idx, test_idx in match_cv_splits(match_ids):
        sub: dict[str, list] = {}
        for i in test_idx:
            prov, m = flat[i]
            sub.setdefault(prov, []).append(m)
        obj = CarrierAccuracyObjective(sub)
        for name, p in points.items():
            m = obj.evaluate(Candidate(id=name, params={"tolerance_m": _TOLERANCE_M, **p}))
            out[name].append(float(m["carrier_accuracy"]))
    return out


def load_neighbours(trials: list[dict], *, optimum: dict, k: int) -> list[dict]:
    """The K nearest completed trials to `optimum` in NORMALISED parameter space, from a Stage-1 run's
    ``stage1_trials.json`` (``[{number, beta, gamma, value}]``, its COMPLETE trials).

    Normalised because `beta` and `gamma` have different ranges; a raw euclidean distance would let
    the wider parameter dominate and the probe would see one axis only. `beta` sits ON a boundary at
    ~0, so neighbours exist on one side -- the count FOUND is recorded rather than assumed symmetric.
    """
    if not trials:
        raise ValueError("no COMPLETE trials carrying beta+gamma in the Stage-1 run; wrong run?")
    betas = np.array([t["beta"] for t in trials], dtype=float)
    gammas = np.array([t["gamma"] for t in trials], dtype=float)
    span_b = float(betas.max() - betas.min()) or 1.0
    span_g = float(gammas.max() - gammas.min()) or 1.0
    d = np.hypot((betas - optimum["beta"]) / span_b, (gammas - optimum["gamma"]) / span_g)
    out = []
    for i in np.argsort(d, kind="stable"):
        t = trials[i]
        if abs(t["beta"] - optimum["beta"]) < 1e-12 and abs(t["gamma"] - optimum["gamma"]) < 1e-12:
            continue  # the optimum is not its own neighbour: a guaranteed tie hides real movement
        out.append({"beta": float(t["beta"]), "gamma": float(t["gamma"]), "recorded_value": t["value"]})
        if len(out) == k:
            break
    return out


def _fold_stability(summary: dict, selection) -> dict:
    """Per-fold winners (ranks) + between-fold vs between-point variance ratio + a verdict tied to the
    SAME selection, so the diagnostic and the recommendation cannot disagree (spec 3.4). The huge
    ratio on real data is the finding: fold noise dwarfs point differences."""
    labels = list(summary)
    per_fold = {name: list(summary[name]["per_fold"]) for name in labels}
    n_folds = len(per_fold[labels[0]])
    fold_winners = [max(labels, key=lambda name: per_fold[name][f]) for f in range(n_folds)]
    point_means = [summary[name]["mean"] for name in labels]
    fold_means = [statistics.fmean(per_fold[name][f] for name in labels) for f in range(n_folds)]
    between_point_var = statistics.pvariance(point_means) if len(point_means) > 1 else 0.0
    between_fold_var = statistics.pvariance(fold_means) if n_folds > 1 else 0.0
    return {
        "per_point_mean": {name: summary[name]["mean"] for name in labels},
        "n_folds": n_folds,
        "fold_winners": fold_winners,
        "n_distinct_fold_winners": len(set(fold_winners)),
        "between_fold_var": between_fold_var,
        "between_point_var": between_point_var,
        "fold_to_point_var_ratio": (between_fold_var / between_point_var) if between_point_var > 0 else None,
        "verdict": "moved" if selection.moved else "no_discriminating_evidence",
        "selection_reason": selection.reason,
    }


def augment_metrics(out: dict, *, provenance: dict, min_effect_size: float) -> tuple[dict, dict]:
    """AUGMENT the confirmation `out` dict with the selection + fold-stability blocks, and build the
    carrier_selected.json payload. NEVER replaces `out` -- the Prong-1 invariance result and every run
    metadatum survive (F1). Pure (provenance passed in). Returns (augmented_out, selected)."""
    from silly_kicks.calibration import PointScore, build_selection_artifact, select_recommended_point

    summary = out["points"]
    if "shipped_point" not in summary:
        raise KeyError("augment_metrics expects the shipped incumbent under 'shipped_point'")

    def _score(name: str) -> PointScore:
        s = summary[name]
        return PointScore(label=name, params=s["params"], per_fold=tuple(s["per_fold"]), mean=s["mean"])

    incumbent = _score("shipped_point")
    candidates = [_score(name) for name in summary if name != "shipped_point"]
    selection = select_recommended_point(incumbent=incumbent, candidates=candidates, min_effect_size=min_effect_size)
    selected = build_selection_artifact(selection, provenance=provenance)

    augmented = dict(out)  # shallow copy; ADD keys only, never remove
    augmented["selection"] = {
        "moved": selection.moved,
        "reason": selection.reason,
        "selected": {"beta": selected["beta"], "gamma": selected["gamma"]},
    }
    augmented["fold_stability"] = _fold_stability(summary, selection)
    return augmented, selected


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------

_STAGE1_FILES = ("carrier_best.json", "stage1_trials.json")


def _stage1(key, ctx) -> dict:
    """The ``stage1`` unit: the recorded optimum, the completed trials and where they came from -- the ONE declared
    Stage-1 run, read once (its files are campaign inputs, not dataset files; the dataset stages take this value)."""
    from scripts._driver_sources import declared_campaign_inputs, declared_run_files

    files = declared_run_files(_STAGE1_FILES, producer="calibrate_tracking_defaults Stage-1")
    best = json.loads(files["carrier_best.json"].read_text(encoding="utf-8"))
    trials = json.loads(files["stage1_trials.json"].read_text(encoding="utf-8"))
    src = next(d for d in declared_campaign_inputs() if d["path"].endswith("stage1_trials.json"))
    return {
        "recorded": {"beta": float(best["beta"]), "gamma": float(best["gamma"])},
        "trials": trials,
        "store": f"{src['run_key']}/{src['path']}",
    }


def _points(ctx) -> dict:
    return {"shipped_point": _SHIPPED_POINT, "recorded_optimum": ctx.upstream("stage1")["recorded"]}


def _refs(ctx) -> list:
    from scripts._driver_sources import staged_source

    refs = staged_source(ctx.data_root, ctx.params["dataset"])[0]
    return refs[: ctx.params["max_matches"]] if ctx.params["max_matches"] else refs


def _fold_refs(ctx) -> list:
    """The prong-2 units: per provider, the first ``--objective-matches-per-provider`` refs (listing order)."""
    cap, counts, out = ctx.params["objective_matches_per_provider"], {}, []
    for ref in _refs(ctx):
        if counts.get(ref.provider, 0) < cap:
            counts[ref.provider] = counts.get(ref.provider, 0) + 1
            out.append(ref)
    return out


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref)


def _invariance_work(item, ctx) -> pd.DataFrame:
    return invariance_rows(
        item.frames,
        match=f"{item.provider}__{item.match_id}",
        points=_points(ctx),
        count_no_carrier_as_agreement=ctx.params["count_no_carrier_as_agreement"],
    )


def _invariance_reduce(results, ctx) -> pd.DataFrame:
    return pd.concat([results[k] for k in sorted(results)], ignore_index=True) if results else pd.DataFrame()


def _report(key, ctx) -> FileSet:
    from ruthless import Direction

    from scripts._driver_sources import staged_load
    from silly_kicks.calibration._cv import cv_scheme_for, cv_standard_error

    p, prov = ctx.params, ctx.prov
    s1 = ctx.upstream("stage1")
    recorded, trials, store = s1["recorded"], s1["trials"], s1["store"]
    points = _points(ctx)
    print(f"recorded optimum: {recorded} (tolerance_m held at {_TOLERANCE_M})")
    print(f"shipped point:    {_SHIPPED_POINT}")
    counts = ctx.upstream("invariance")
    invariance = {}
    for label in points:
        sub = counts[counts["point"] == label]
        n_frames, n_same = int(sub["n_frames"].sum()), int(sub["n_same"].sum())
        invariance[label] = {
            "n_frames": n_frames,
            "n_same": n_same,
            "n_no_carrier": int(sub["n_no_carrier"].sum()),
            "no_carrier_convention": ("counted_as_agreement" if p["count_no_carrier_as_agreement"] else "excluded"),
            "point": points[label],
            "invariance_fraction": n_same / n_frames if n_frames else 0.0,
            "verdict": invariance_verdict(same=n_same, total=n_frames),
        }
        print(f"  {label}: {invariance[label]['invariance_fraction']:.6f} -> {invariance[label]['verdict']}")

    # PRONG 2: the harness's CV, and its standard error as the noise floor.
    neighbours = load_neighbours(trials, optimum=recorded, k=p["k_neighbours"])
    loaded = (
        (lm.provider, lm.actions, lm.frames, lm.home_team_id)
        for lm in (staged_load(ctx.data_root, p["dataset"], r) for r in _fold_refs(ctx))
    )
    fold = build_fold(loaded, max_per_provider=p["objective_matches_per_provider"])
    n_scored = sum(len(v) for v in fold.values())
    if not n_scored:
        raise RuntimeError("the objective fold is empty; the argmax prong cannot run")
    candidates = {**points, **{f"nb{i}": {"beta": n["beta"], "gamma": n["gamma"]} for i, n in enumerate(neighbours)}}
    per_fold = score_points_by_cv_fold(fold, candidates)
    metric_name, direction = stage1_metric_and_direction(prov)
    maximize = direction == Direction.MAXIMIZE
    summary = {
        name: {"mean": float(np.mean(v)), "se": cv_standard_error(v), "per_fold": v, "params": candidates[name]}
        for name, v in per_fold.items()
    }
    for name, s in sorted(summary.items(), key=lambda kv: -kv[1]["mean"]):
        print(f"  {s['mean']:.6f} +/- {s['se']:.6f}  {name}")
    rec = summary["recorded_optimum"]
    alts = {k: v for k, v in summary.items() if k.startswith("nb")}
    best_alt = max(alts.values(), key=lambda s: s["mean"]) if alts else None
    argmax_moved = (
        moved_beyond_noise(recorded=rec["mean"], best_alternative=best_alt["mean"], se=rec["se"], maximize=maximize)
        if best_alt
        else False
    )
    out = {
        "invariance": invariance,
        "invariance_threshold": _INVARIANCE_THRESHOLD,
        "n_matches_invariance": len(_refs(ctx)),
        "objective_matches_per_provider_cap": p["objective_matches_per_provider"],
        "n_matches_objective": n_scored,
        "cv_scheme": cv_scheme_for(n_scored),
        "objective": f"CarrierAccuracyObjective.{metric_name}",
        "direction": str(direction),
        "points": summary,
        "k_neighbours_requested": p["k_neighbours"],
        "k_neighbours_found": len(neighbours),
        "argmax_moved": argmax_moved,
        "argmax_rule": "best neighbour mean - recorded mean > recorded CV standard error",
        "store": store,  # the Stage-1 run's completed trials (its declared campaign input)
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
    }
    out, selected = augment_metrics(out, provenance=prov, min_effect_size=MIN_EFFECT_SIZE)
    return FileSet(
        {
            "metrics.json": (json.dumps(out, indent=2) + "\n").encode("utf-8"),
            "carrier_selected.json": (json.dumps(selected, indent=2) + "\n").encode("utf-8"),
        }
    )


PIPELINE = Pipeline(
    name="check_stage1_argmax",
    module="scripts.check_stage1_argmax",
    params=(
        Param("dataset", str, "tracking_corpus", help="the staged tracking corpus"),
        Param("k_neighbours", int, 4),
        Param("objective_matches_per_provider", int, 5),
        Param("max_matches", int, None, help="Dev smoke only; a capped run is not a result."),
        Param("count_no_carrier_as_agreement", flag=True),
    ),
    stages=(
        Stage(name="stage1", units=lambda ctx: ["only"], work=_stage1, reduce=lambda r, ctx: r["only"]),
        ItemStage(
            name="invariance",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_invariance_work,
            needs=("stage1",),
            reduce=_invariance_reduce,
            params=("max_matches", "count_no_carrier_as_agreement"),
            declare=lambda p: {"tolerance_m": _TOLERANCE_M, "schema": _SHARD_SCHEMA_VERSION},
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("stage1", "invariance"),
            reduce=lambda r, ctx: r["only"],
            params=("max_matches", "k_neighbours", "objective_matches_per_provider", "count_no_carrier_as_agreement"),
            uses_dataset=True,
            dataset_files=lambda ctx: [f for r in _fold_refs(ctx) for f in r.files],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
