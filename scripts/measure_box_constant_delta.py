"""Measure what the ghost box-constant unification actually changes, before re-fitting.

Spec D2: the re-fit happens either way (the contract raises on an unaccompanied flip), but the SHIP
CLAIM depends on this count. Zero-versus-nonzero is the whole question, so no threshold is needed --
but the count must be ATTRIBUTABLE to the band vs the depth boundary, or it is a number nobody can
reason about next cycle.

Also counts the behind-the-line population (`gr_x < 0`) while the rows are in hand: ADR-050 parks
"should a behind-the-line point count as in-box", and answering it later would otherwise cost a
second corpus pass over data we are already holding.

An ADR-128 pipeline (refit 4.144.0, the HF move): one unit per match of the staged tracking corpus (frames,
actions and the home team through `_driver_sources.staged_source`), then the corpus report.

    python -m scripts.measure_box_constant_delta --dataset tracking_corpus --run-all --out <dir>
"""

from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pandas as pd

import silly_kicks.spadl.config as spadlconfig
import silly_kicks.tracking._geometry as _geo
from scripts._offpitch import OFF_PITCH_MARGIN_M
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

_LEGACY_BOX_WIDTH = 40.3
_LEGACY_DEPTH = 16.5


_GOAL_Y = 34.0


def _legacy_y_in_band(y: np.ndarray) -> np.ndarray:
    """The MIN/MAX BAND form ghost actually shipped -- NOT the abs form.

    Do not "simplify" this to `np.abs(y - 34.0) <= 40.3/2`. Spec 1.1 item 3 proves the two forms
    equivalent at the CANONICAL constant and explicitly records that they DISAGREE at the LEGACY
    one, at exactly `y = 13.85`: the double sits fractionally below `(68-40.3)/2`, so the band says
    outside while the abs form says inside. Modelling legacy with the abs form makes that row a
    no-flip when it is a real flip -- an undercount at precisely the boundary this driver measures.
    """
    return (y >= (68.0 - _LEGACY_BOX_WIDTH) / 2.0) & (y <= (68.0 + _LEGACY_BOX_WIDTH) / 2.0)


def classify_flips(gr_x: np.ndarray, y: np.ndarray) -> dict[str, int]:
    """Split the legacy-vs-canonical disagreement by CAUSE, three ways.

    A three-way split states a fact; a two-way split forces a convention. A row where both changes
    are individually NECESSARY (y in the 1 cm strip AND x exactly on the depth line) belongs to
    neither pure bucket, and folding it into one makes the other a systematic undercount.
    """
    legacy_y = _legacy_y_in_band(y)
    canon_y = np.abs(y - _GOAL_Y) <= spadlconfig.penalty_area_half_width
    legacy_x = gr_x < _LEGACY_DEPTH
    canon_x = gr_x <= spadlconfig.penalty_area_depth

    flipped = (legacy_x & legacy_y) != (canon_x & canon_y)
    y_agrees = legacy_y == canon_y
    x_agrees = legacy_x == canon_x
    return {
        "n_flipped": int(flipped.sum()),
        "n_flipped_band_only": int((flipped & ~y_agrees & x_agrees).sum()),
        "n_flipped_boundary_only": int((flipped & y_agrees & ~x_agrees).sum()),
        "n_flipped_both": int((flipped & ~y_agrees & ~x_agrees).sum()),
    }


# --------------------------------------------------------------------------------------------
# Phase B (basis A): the training-feature-delta measurement under a `gr_x >= 0` clamp.


@contextlib.contextmanager
def _scoped_gr_x_clamp():
    """Measurement-only: patch the MODULE ATTRIBUTE ``in_penalty_area_goal_relative_array``.

    Both consuming extractors (``_ghost_gk``, ``_xcross_attempt``) call it via attribute access on
    the ``_geometry`` module (``_geo.in_penalty_area_goal_relative_array``), so a patched attribute
    is seen by both (N1). This ships NO clamp -- the real clamp is a declared constant that lands
    only if the decision warrants it (spec 5.4). The bound is ``0.0``, the value
    ``penalty_area_min_gr_x`` would take (N2).
    """
    original = _geo.in_penalty_area_goal_relative_array

    def _clamped(gr_x, y):
        return original(gr_x, y) & (np.asarray(gr_x) >= 0.0)

    _geo.in_penalty_area_goal_relative_array = _clamped
    try:
        yield
    finally:
        _geo.in_penalty_area_goal_relative_array = original


def _ghost_behind_line_grx_per_example(frames: pd.DataFrame, meta: pd.DataFrame) -> list:
    """Behind-line-in-band ATTACKER gr_x per ghost example, aligned row-for-row to ``meta``.

    Mirrors the extractor's selection -- ``attacking = other-team, non-GK`` (``_ghost_gk.py:653``) --
    and its goal-relative transform (defended goal via the ADR-055 map), so the reconstruction
    describes the SAME points as ``attackers_in_box`` and the N-1 coherence holds.
    """
    from silly_kicks.id_compat import ids_match
    from silly_kicks.tracking._geometry import GOAL_Y, to_goal_relative_x
    from silly_kicks.tracking._gk_resolve import resolve_defended_goals

    hw = float(spadlconfig.penalty_area_half_width)
    gmap = resolve_defended_goals(frames)
    is_ball = frames["is_ball"].fillna(False).astype(bool)
    is_gk = frames["is_goalkeeper"].fillna(False).astype(bool)
    outfield = frames[~is_ball & ~is_gk]

    per_example: list = []
    for _, m in meta.iterrows():
        goal_x = gmap.get(m["game_id"], m["period_id"], m["gk_team_id"])
        atk = outfield[(outfield["frame_id"] == m["frame_id"]) & ~ids_match(outfield["team_id"], m["gk_team_id"])]
        if goal_x is None or atk.empty:
            per_example.append(np.array([], dtype=float))
            continue
        xs = atk["x"].to_numpy(dtype=float)
        ys = atk["y"].to_numpy(dtype=float)
        grx = np.array([to_goal_relative_x(float(x), goal_x=float(goal_x)) for x in xs])
        behind = (grx < 0.0) & (np.abs(ys - GOAL_Y) <= hw)
        per_example.append(grx[behind])
    return per_example


def _summarize_flip(base: np.ndarray, clamp: np.ndarray, per_example_grx: list, margin_m: float) -> dict:
    """Combine the seam delta with the reconstruction, asserting the N-1 row-set coherence."""
    base = np.asarray(base, dtype=float)
    clamp = np.asarray(clamp, dtype=float)
    changed = ~np.isclose(base, clamp, equal_nan=True)
    n = len(base)
    n_recon = np.array([len(a) for a in per_example_grx])

    # N-1: every training row whose box feature CHANGED under the clamp must have a reconstructed
    # behind-line point -- the ratio (xCross) or count (ghost) only moves when a behind-line box
    # player is removed. Subset, not equality: a ratio can cancel (equal offsetting removals leave
    # it unchanged), so a behind-line point may exist WITHOUT a change; a change without a point is
    # drift. Fail loud on drift.
    if not (set(np.flatnonzero(changed).tolist()) <= set(np.flatnonzero(n_recon > 0).tolist())):
        raise AssertionError(
            "N-1 coherence: a training row whose box feature changed under the clamp has NO "
            "reconstructed behind-line point -- the reconstruction has drifted from the extractor."
        )

    grx_all = np.concatenate(per_example_grx) if any(len(a) for a in per_example_grx) else np.array([], dtype=float)
    if len(grx_all):
        near_mask = (grx_all >= -margin_m) & (grx_all < 0.0)
        off_mask = grx_all < -margin_m
        hist = np.histogram(np.abs(grx_all), bins=[0.0, 1.0, 2.0, 5.0, 10.0, 105.0])[0].tolist()
        n_real_near, n_off = int(near_mask.sum()), int(off_mask.sum())
        real_near, offpitch = float(near_mask.mean()), float(off_mask.mean())
    else:
        hist, n_real_near, n_off, real_near, offpitch = [0, 0, 0, 0, 0], 0, 0, 0.0, 0.0
    # Counts are returned alongside the fractions so a corpus driver can aggregate across matches
    # (a mean-of-per-match-fractions is wrong when matches have different example/point counts).
    return {
        "changed_fraction": float(changed.mean()) if n else 0.0,
        "train_behind_line_base_rate": float((n_recon > 0).mean()) if n else 0.0,
        "real_near_line_fraction": real_near,
        "offpitch_fraction": offpitch,
        "dist_to_goal_hist": hist,
        "n_examples": int(n),
        "n_changed": int(changed.sum()),
        "n_rows_with_behind_line": int((n_recon > 0).sum()),
        "n_behind_line": int(n_recon.sum()),
        "n_real_near_line": n_real_near,
        "n_offpitch": n_off,
    }


def _ghost_flip(frames: pd.DataFrame, home_team_id, margin_m: float) -> dict:
    from silly_kicks.tracking import prepare_ghost_gk_training_data

    feats_base, _lab, meta = prepare_ghost_gk_training_data(frames, home_team_id=home_team_id, return_meta=True)
    with _scoped_gr_x_clamp():
        feats_clamp, _lab2, _meta2 = prepare_ghost_gk_training_data(frames, home_team_id=home_team_id, return_meta=True)
    per_example = _ghost_behind_line_grx_per_example(frames, meta)
    base = feats_base["attackers_in_box"].to_numpy()
    clamp = feats_clamp["attackers_in_box"].to_numpy()
    # Ghost stronger check: attackers_in_box is a COUNT, so the total delta equals the total number
    # of behind-line attackers removed. (A ratio -- xCross -- has no such identity; row-set only.)
    if int((base - clamp).sum()) != int(sum(len(a) for a in per_example)):
        raise AssertionError("N-1 count incoherence: sum(attackers_in_box delta) != reconstructed behind-line count")
    return _summarize_flip(base, clamp, per_example, margin_m)


def _xcross_flip(frames: pd.DataFrame, actions, home_team_id, margin_m: float) -> dict:
    """xCross: ONE ``return_meta=True`` call sources both decision inputs (owner elevation).

    ``changed_fraction`` = box_off_def_ratio (X) vs box_off_def_ratio_clamped (meta); real-vs-garbage
    = the same rows' ``behind_line_box_gr_x``. The clamped ratio is the extractor's own value with
    behind-line box players removed (proven identical to the scoped clamp), so the two legs are the
    same row-set by construction -- no independent reconstruction to drift.
    """
    from silly_kicks.tracking import prepare_xcross_training_data

    if actions is None:
        raise ValueError("xcross needs `actions` (cross opportunities); pass the match's SPADL actions")
    feats, _y, _g, meta = prepare_xcross_training_data(frames, actions, home_team_id=home_team_id, return_meta=True)
    if not len(feats):
        return _summarize_flip(np.array([]), np.array([]), [], margin_m)
    base = feats["box_off_def_ratio"].to_numpy(dtype=float)
    clamp = meta["box_off_def_ratio_clamped"].to_numpy(dtype=float)
    per_example = [np.asarray(a, dtype=float) for a in meta["behind_line_box_gr_x"]]
    return _summarize_flip(base, clamp, per_example, margin_m)


def measure_training_flip(
    frames: pd.DataFrame, actions, home_team_id, *, model: str, margin_m: float | None = None
) -> dict:
    """The Phase-B (basis A) measurement for one model on one match.

    ``changed_fraction`` is the tau input and comes from the SEAM (recompute the box feature under
    the shipped predicate and under ``_scoped_gr_x_clamp``). The descriptive fields describe the
    behind-line points via a reconstruction aligned to the extractor's examples (N-1).
    """
    if margin_m is None:
        margin_m = OFF_PITCH_MARGIN_M
    if model == "ghost":
        return _ghost_flip(frames, home_team_id, margin_m)
    if model == "xcross":
        return _xcross_flip(frames, actions, home_team_id, margin_m)
    raise ValueError(f"unknown model {model!r}; expected 'ghost' or 'xcross'")


_FLIP_COUNT_KEYS = (
    "n_examples",
    "n_changed",
    "n_rows_with_behind_line",
    "n_behind_line",
    "n_real_near_line",
    "n_offpitch",
)
_GEOM_KEYS = ("n_flipped", "n_flipped_band_only", "n_flipped_boundary_only", "n_flipped_both")
_MODELS = ("ghost", "xcross")
_N_HIST_BINS = 5  # _summarize_flip bins |gr_x| into [0,1,2,5,10,105] -> 5 counts

#: Bumped whenever the per-match shard columns change. Digested into the `for_each` generation token,
#: so a re-run against a stale generation with the OLD schema would be caught -- but the real
#: protection is the run-time assertion in `_measure_one_match`, which fails at the FIRST shard if the
#: built row keys diverge from `_EMITTED_SHARD_COLUMNS` (ADR-052; never `pd.DataFrame(rows, columns=)`,
#: which selects-to-declaration and hides both a dropped and a missing key).
_SHARD_SCHEMA_VERSION = "box-constant-delta-1"


def _emitted_shard_columns() -> tuple[str, ...]:
    cols = ["match_key", "geom_n_rows", "geom_n_behind_line", *(f"geom_{k}" for k in _GEOM_KEYS)]
    for m in _MODELS:
        cols.append(f"{m}__present")
        cols += [f"{m}__{k}" for k in _FLIP_COUNT_KEYS]
        cols += [f"{m}__hist{b}" for b in range(_N_HIST_BINS)]
    return tuple(cols)


_EMITTED_SHARD_COLUMNS = _emitted_shard_columns()


def measure_match(
    match_key: str, frames: pd.DataFrame, actions, home_team_id, margin_m: float = OFF_PITCH_MARGIN_M
) -> pd.DataFrame:
    """One per-match row: the geometry classification plus the per-model training-flip counts.

    Counts, never fractions -- a mean of per-match fractions is wrong when matches differ in
    example/point counts, so the corpus fractions are computed from summed counts in
    `_aggregate_training_flip`. ``actions`` None = the match has no actions: the cross leg is absent.
    """
    gx = frames["x"].to_numpy(dtype=float)
    gy = frames["y"].to_numpy(dtype=float)
    row: dict[str, object] = {
        "match_key": match_key,
        "geom_n_rows": int(gx.size),
        "geom_n_behind_line": int((gx < 0.0).sum()),
    }
    row.update({f"geom_{k}": int(v) for k, v in classify_flips(gx, gy).items()})
    for model in _MODELS:
        present = model == "ghost" or actions is not None  # xcross needs cross opportunities
        if present:
            res = measure_training_flip(frames, actions, home_team_id, model=model, margin_m=margin_m)
        else:
            res = {**{k: 0 for k in _FLIP_COUNT_KEYS}, "dist_to_goal_hist": [0] * _N_HIST_BINS}
        row[f"{model}__present"] = int(present)
        row.update({f"{model}__{k}": int(res[k]) for k in _FLIP_COUNT_KEYS})
        row.update({f"{model}__hist{b}": int(res["dist_to_goal_hist"][b]) for b in range(_N_HIST_BINS)})

    if set(row) != set(_EMITTED_SHARD_COLUMNS):  # keys the row ACTUALLY carries, not a select-to-declared
        raise AssertionError(
            f"shard schema drift: {sorted(set(row) ^ set(_EMITTED_SHARD_COLUMNS))} differ from "
            f"_EMITTED_SHARD_COLUMNS -- bump _SHARD_SCHEMA_VERSION with the change (ADR-052)."
        )
    return pd.DataFrame([row], columns=list(_EMITTED_SHARD_COLUMNS))


def _aggregate_geometry(combined: pd.DataFrame) -> dict:
    """Corpus geometry attribution: sum the per-match `classify_flips` counts (exact -- a per-row
    classification counted is additive across matches)."""
    out: dict[str, int] = {k: int(combined[f"geom_{k}"].sum()) for k in _GEOM_KEYS}
    out["n_rows"] = int(combined["geom_n_rows"].sum())
    out["n_behind_line"] = int(combined["geom_n_behind_line"].sum())
    return out


def _aggregate_training_flip(combined: pd.DataFrame) -> dict:
    """Corpus training-feature-delta, per model, from the summed per-match counts."""
    out: dict[str, dict] = {}
    for model in _MODELS:
        c = {k: int(combined[f"{model}__{k}"].sum()) for k in _FLIP_COUNT_KEYS}
        ne, nb = c["n_examples"], c["n_behind_line"]
        out[model] = {
            **c,
            "n_matches": int(combined[f"{model}__present"].sum()),
            "changed_fraction": c["n_changed"] / ne if ne else 0.0,
            "train_behind_line_base_rate": c["n_rows_with_behind_line"] / ne if ne else 0.0,
            "real_near_line_fraction": c["n_real_near_line"] / nb if nb else 0.0,
            "offpitch_fraction": c["n_offpitch"] / nb if nb else 0.0,
            "dist_to_goal_hist": [int(combined[f"{model}__hist{b}"].sum()) for b in range(_N_HIST_BINS)],
        }
    return out


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _refs(ctx):
    from scripts._driver_sources import staged_source

    return staged_source(ctx.data_root, ctx.params["dataset"])[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref)


def _work(item, ctx) -> pd.DataFrame:
    # The ghost and cross extractors run per match (minutes each on a real match): one stored unit per match.
    return measure_match(f"{item.provider}__{item.match_id}", item.frames, item.actions, item.home_team_id)


def _declare(params) -> dict[str, object]:
    """What determines a row's CONTENT beyond the code: the row schema and the off-pitch margin."""
    return {"schema": _SHARD_SCHEMA_VERSION, "margin_m": OFF_PITCH_MARGIN_M}


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results)]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))


def _report(key, ctx) -> FileSet:
    combined = ctx.upstream("matches")
    if not len(combined):
        raise SystemExit("every unit was empty -- the corpus yielded no measurable frames.")

    out: dict[str, object] = {}
    out.update(_aggregate_geometry(combined))
    # Phase B (basis A): the training-feature-delta decision inputs, per trained model.
    out["training_flip"] = _aggregate_training_flip(combined)
    out["off_pitch_margin_m"] = OFF_PITCH_MARGIN_M
    stage = ctx.summary("matches")
    out.update(
        {
            "generation": ctx.tokens["matches"],
            "n_attempted": stage["n_units"],
            "n_failed": stage["n_failed"],
            "n_counters_unrecorded": 0,  # a pipeline unit's result is stored with its checksum: nothing to replay
            "n_excluded": stage["n_excluded"],
        }
    )
    out["run_commit"] = ctx.prov["commit"]
    out["run_tree_dirty"] = ctx.prov["dirty"]

    buf = io.BytesIO()
    combined.to_parquet(buf)
    return FileSet(
        {
            "metrics.json": (json.dumps(out, indent=2) + "\n").encode("utf-8"),
            "box_constant_delta.parquet": buf.getvalue(),
        }
    )


PIPELINE = Pipeline(
    name="measure_box_constant_delta",
    module="scripts.measure_box_constant_delta",
    params=(Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            reduce=_reduce,
            max_failures=None,  # the legacy for_each recorded a failed match and measured the rest
            declare=_declare,
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
