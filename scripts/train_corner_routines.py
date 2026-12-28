"""Fit the TF-46 Arm 1 corner-offence models on a staged corpus (ADR-128 pipeline).

Extracts, per corner, the attacking players' places at the start and at the end of the window of
``add_corner_windows``, in the canonical corner frame through the library's one snapshot path
(``FrameSnapshots.canonical``). Fits the RunZoneModel GMMs over the pooled places. A run is one player's two places, so
the run vectors, and the CornerRoutineModel NMF basis over them, come from tracked corners only: a StatsBomb record
names no player, so no player is in two of its frames (ADR-146). Writes the two params-only npz artifacts + a
metrics.json fit summary.

It reads only the staged flat dataset ``--dataset`` (frames and actions per unit; ADR-128). The input contract declares
the symbols the fit depends on (ADR-056). Aggregate-only outputs under the reversibility policy -- no reversible ids
committed.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, combine_frames, main
from scripts._time_sources import only_named_times, record_unit, time_source_metrics, unit_counts
from scripts.hf_jobs.registry import TrainerAdapter, TrainerSpec, VariantBuild
from silly_kicks.spadl.config import field_length, field_width

# 5: a place has the mark `detected`; a start frame more than 0.2 s from its time gives no place.
# 4: a row is one place at one moment, so that StatsBomb gives places and no runs (ADR-146).
# 3: a SkillCorner corner comes from its restart marker, and its kick from the ball (ADR-145).
# 2: the positions are in the canonical corner frame (a team that attacks right to left is turned by 180 degrees).
# A shard of version 1 holds such a team's positions as the frames show them, so a run never resumes from one.
_SHARD_SCHEMA_VERSION = "corner-snapshots-5"
_EMITTED_SHARD_COLUMNS = ("game_id", "corner_id", "player_id", "moment", "x", "y", "detected")

_PARAMS = (
    Param("dataset", str, required=True, help="the staged flat dataset (scripts/hf_jobs/datasets.toml)"),
    Param("places", str, "all", choices=("all", "detected"), help="detected: a fit with no estimated place"),
)
_N_FOLDS = 5  # games per held-out fold: GroupKFold over game_id (a corner never splits across folds)


#: The marks of ``time_source`` whose actions this trainer learns from (``scripts/_time_sources.py``). Not
#: ``kick_estimated``: how near these kicks are to the true ones is not measured on SkillCorner.
TIME_SOURCES = ("event", "derived", "kick", "reception", "elastic")


def estimated_positions(places: str) -> dict[str, str]:
    """What a fit of the form ``places`` does with an estimated position (``TrainerAdapter.estimated_positions``).

    The keeper of the attacking team is one of the players. A corner whose kick only the estimated ball shows is left
    out.
    """
    players = "learned" if places == "all" else "left_out"
    return {"keeper": players, "outfield": players, "ball": "left_out"}


def _snapshot_rows(item) -> pd.DataFrame:
    """The place of each attacking player at the start (``init``) and at the end (``target``) of each corner window of
    one match, in the canonical corner frame. A corner whose time source the trainer does not name has no kick time,
    so it gives no place."""
    from silly_kicks.corners import FrameSnapshots, add_corner_windows, identify_corners
    from silly_kicks.tracking import detect_ball_contacts

    actions, by_mark = only_named_times(item.actions, TIME_SOURCES, provider=item.provider)
    frames = item.frames
    record_unit(by_mark, {})
    if frames is None or frames.empty:
        return pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))
    corners = identify_corners(actions, provider=item.provider)
    corners = corners[corners["corner_kind"] == "direct"]
    record_unit(by_mark, {"kick": int(corners["t_kick"].isna().sum())})
    if corners.empty:
        return pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))
    contacts = detect_ball_contacts(frames)
    windowed = add_corner_windows(corners, frames, contacts)

    rows: list[dict] = []
    snapshots = FrameSnapshots(frames)  # one index per match (ADR-068)
    for _, c in windowed.iterrows():
        period, team, side = int(c["period_id"]), c["attacking_team_id"], str(c["corner_side"])
        for moment in ("init", "target"):
            # the encoder's own snapshot path, so that a fit and the encoder read a corner the same way
            places = snapshots.canonical(period, team, side, float(c[f"t_{moment}"]))
            for _, p in places.iterrows() if places is not None else ():
                rows.append(
                    {
                        "game_id": c["game_id"],
                        "corner_id": int(c["corner_id"]),
                        "player_id": p["player_id"],
                        "moment": moment,
                        "x": float(p["x"]),
                        "y": float(p["y"]),
                        "detected": bool(p["detected"]),
                    }
                )
    if rows and tuple(rows[0]) != _EMITTED_SHARD_COLUMNS:
        raise AssertionError(
            f"shard columns drifted from _EMITTED_SHARD_COLUMNS; bump _SHARD_SCHEMA_VERSION "
            f"(currently {_SHARD_SCHEMA_VERSION!r}). emitted={tuple(rows[0])}"
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))


def fit_models(
    snapshots: pd.DataFrame, out_dir: Path, *, training_commit: str | None = None, places: str = "all"
) -> dict:
    """Fit RunZoneModel from the pooled places, and CornerRoutineModel from the runs among them; save both. Pure-ish
    (writes two bundle dirs under ``out_dir``). Returns a JSON-safe fit summary.

    ``training_commit`` stamps both bundles' metadata so a shipped artifact traces back to a commit
    (ADR-011 provenance; mirrors the tracking trainers). The pipeline passes the run's commit. ``places``: see
    :func:`_moments`; the summary counts the places that a form leaves out."""
    import silly_kicks.corners
    from silly_kicks.corners import CornerRoutineModel, RunZoneModel

    init, target, runs = _moments(snapshots, places)
    zone_model = RunZoneModel().fit(init[["x", "y"]].to_numpy(dtype=float), target[["x", "y"]].to_numpy(dtype=float))
    zone_model.training_commit = training_commit
    term_matrix = _term_matrix(runs, zone_model)
    routine_model = CornerRoutineModel().fit(term_matrix)
    routine_model.training_commit = training_commit

    cv = cross_validate(snapshots, zone_model, routine_model, places=places)
    covs = np.concatenate([zone_model.init_covs, zone_model.target_covs])
    cv["narrowest_zone_m"] = float(np.sqrt(np.linalg.eigvalsh(covs).min()))
    bundled = Path(silly_kicks.corners.__file__).parent
    new_numbers = keep_numbers(
        zone_model,
        routine_model,
        RunZoneModel.load(bundled / "_run_zone_weights/default"),
        CornerRoutineModel.load(bundled / "_routine_weights/default"),
    )
    zone_model.save(out_dir / "run_zone")
    routine_model.save(out_dir / "routine")
    return {
        "n_corners": int(snapshots[["game_id", "corner_id"]].drop_duplicates().shape[0]),
        "n_corners_with_runs": int(term_matrix.shape[0]),
        "n_places": len(snapshots),
        "n_places_estimated": int((~snapshots["detected"]).sum()),
        "n_places_left_out": len(snapshots) - len(init) - len(target),
        "fit_on_detected_places_alone": places == "detected",
        "run_zone": zone_model.selected,
        "routine": routine_model.selected,
        "n_runs": len(zone_model.run_column_names()),
        "new_numbers": new_numbers,
        "cv": cv,
        "acceptance": acceptance(cv),  # ADR-130: a refit is adopted on these
    }


def _numbers(cost: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """For each released part (a row of ``cost``) the fitted part (a column) that takes its number, and the numbers that
    name a new part. Two parts correspond when each is the nearest of the other. A fitted part with no partner takes a
    free number. With another count of parts no number is kept: a stored vector has another width then."""
    from scipy.optimize import linear_sum_assignment

    if cost.shape[0] != cost.shape[1]:
        return np.arange(cost.shape[1]), list(range(cost.shape[1]))
    mutual = (cost == cost.min(axis=0)) & (cost == cost.min(axis=1, keepdims=True))
    order = linear_sum_assignment(np.where(mutual, cost - cost.max() - 1.0, cost))[1]
    return order, [int(k) for k in np.flatnonzero(~mutual[np.arange(len(order)), order])]


def keep_numbers(zones, routines, released_zones, released_routines) -> dict[str, list[int]]:
    """Give each fitted zone and routine the number of the released one that it corresponds to, in place. A run column
    and a routine column are numbered by position, so a stored value keeps its meaning over a refit. The fit does not
    change: this puts its parts in another order, and a routine with a partner takes the length of the partner's basis
    row (a row c times longer gives values 1/c times as large). Returns the numbers that name a new zone or routine.
    A row that then equals its partner in each cell within 1e-12 of the value is the partner, bit for bit: a refit on
    equal data gives the released file again. The limit lies between two sizes. The step rounds by less than 2e-14 (the
    length sums 78 cells), and the refit of 4.160.0 on other data moved each row by at least 0.8 % of its length.
    Refuses a pair with an inactive end zone: the run columns skip it, so a column's place is no longer the number of
    its zone."""
    from scipy.spatial.distance import cdist

    for name, model in (("fitted", zones), ("released", released_zones)):
        if len(model.active_target_idx) != len(model.target_means):
            raise ValueError(
                f"the numbers of the released corner pair cannot be kept: {len(model.active_target_idx)} of the "
                f"{len(model.target_means)} end zones are active in the {name} pair (active_target_idx)"
            )
    start, new_start = _numbers(cdist(released_zones.init_means, zones.init_means))
    end, new_end = _numbers(cdist(released_zones.target_means, zones.target_means))
    for side, order in (("init", start), ("target", end)):
        for part in ("means", "covs", "weights"):
            setattr(zones, f"{side}_{part}", getattr(zones, f"{side}_{part}")[order])
    basis = routines.basis.reshape(-1, len(start), len(end))[:, start][:, :, end].reshape(len(routines.basis), -1)
    same_columns = basis.shape[1] == released_routines.basis.shape[1]
    order, new = _numbers(cdist(released_routines.basis if same_columns else basis[:0], basis, "cosine"))
    routines.basis = basis[order]
    kept = np.setdiff1d(np.arange(len(order)), new)  # the length of a basis row is as free as its place
    lengths = np.linalg.norm(released_routines.basis[kept], axis=1) / np.linalg.norm(routines.basis[kept], axis=1)
    routines.basis[kept] *= lengths[:, None]
    for k in kept:
        if np.allclose(routines.basis[k], released_routines.basis[k], rtol=1e-12, atol=0.0):
            routines.basis[k] = released_routines.basis[k]
    return {"start_zones": new_start, "end_zones": new_end, "routines": new}


def acceptance(cv: dict) -> dict[str, bool]:
    """The three acceptance gates of a refit (ADR-130). Two read the out-of-fold scores of :func:`cross_validate` and
    hold when the fit beats its baseline: the zones score a higher held-out log density than one zone, and the routines
    a lower held-out error than rank 1. The third holds when no zone is a point, the mark of one coded place that many
    corners share: each zone spreads at least 0.1 m in each direction (a constant of this script; no published source).
    They are floors that catch a broken fit, not a claim of skill. A score with no value fails its gate (a fold that
    cannot be fit has no score, and a comparison with NaN is false)."""
    return {
        "zones_beat_one_zone": bool(cv["zone_loglik"] > cv["zone_loglik_one"]),
        "routines_beat_rank_one": bool(cv["routine_recon"] < cv["routine_recon_one"]),
        "no_zone_is_a_point": bool(cv["narrowest_zone_m"] >= 0.1),
    }


def _moments(snapshots: pd.DataFrame, places: str = "all") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The places at the start and at the end, and the runs (a player with both places of one corner). ``places``:
    ``"detected"`` takes the detected places alone. StatsBomb gives the corner taker one coded place, 0.06 m from the
    flag. No camera saw it, and a zone there would be a point: a place within 0.1 m of the flag is left out too."""
    rows = snapshots
    if places == "detected":
        from_flag = np.hypot(field_length - rows["x"], field_width - rows["y"])
        rows = rows[rows["detected"] & (from_flag > 0.1)]
    init, target = (rows[rows["moment"] == m].drop(columns=["moment", "detected"]) for m in ("init", "target"))
    return init, target, init.merge(target, on=["game_id", "corner_id", "player_id"], suffixes=("_i", "_t"))


def _term_matrix(runs: pd.DataFrame, zone_model) -> np.ndarray:
    """The per-corner term matrix: each corner's aligned players encoded through the fitted zone model."""
    # Occupancy default (no active_mask): only players whose target is in the danger+approach region
    # contribute to the term matrix -- stay-back/short players are excluded (spec section 6, 2026-10-18).
    rows = [
        zone_model.encode_runs(grp[["x_i", "y_i"]].to_numpy(dtype=float), grp[["x_t", "y_t"]].to_numpy(dtype=float))
        for _, grp in runs.groupby(["game_id", "corner_id"], sort=False)
    ]
    return np.vstack(rows) if rows else np.zeros((0, len(zone_model.run_column_names())))


def _mean_loglik(
    xy: np.ndarray, means: np.ndarray | None, covs: np.ndarray | None, weights: np.ndarray | None
) -> float:
    """The mean log density of the places under one fitted Gaussian mixture (NaN when there is no place).

    Refuses a mixture that is not fitted (``None`` parameters of a ``RunZoneModel``)."""
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal

    if means is None or covs is None or weights is None:
        raise RuntimeError("the zones are not fitted")
    if len(xy) == 0:
        return float("nan")
    parts = [
        np.log(w) + np.atleast_1d(multivariate_normal(m, c).logpdf(xy))
        for m, c, w in zip(means, covs, weights, strict=True)
    ]
    return float(np.asarray(logsumexp(np.column_stack(parts), axis=1)).mean())


def _zone_score(init: pd.DataFrame, target: pd.DataFrame, zones) -> float:
    """The mean log density of the places under the zones, start and end averaged; an end counts in the region alone."""
    xy, end = (s[["x", "y"]].to_numpy(dtype=float) for s in (init, target))
    end = end[zones.in_target_region(end)]
    start = _mean_loglik(xy, zones.init_means, zones.init_covs, zones.init_weights)
    return (start + _mean_loglik(end, zones.target_means, zones.target_covs, zones.target_weights)) / 2


def _relative_error(x: np.ndarray, model) -> float:
    """The relative Frobenius error of the term rows against the fitted basis (NaN when there is no row)."""
    if len(x) == 0 or not np.linalg.norm(x):
        return float("nan")
    return float(np.linalg.norm(x - model.transform(x) @ model.basis) / np.linalg.norm(x))


def cross_validate(snapshots: pd.DataFrame, zone_model, routine_model, *, places: str = "all") -> dict:
    """Out-of-fold scores of the fit, over folds of whole games: the mean log density of the held-out places
    under the zones (start and end averaged), and the relative error of the held-out corners' runs under the
    routines. Each fold refits the zones at the full fit's component counts and at one zone, the baseline of the zone
    gate; and the routines at the full fit's rank and at rank 1, both on the zones of the fold, the baseline of the
    routine gate (rank 1 of a one-zone term matrix, a single column, is exact, so it is no baseline). A fold that
    cannot be fit makes its scores NaN. Both forms of ``places`` share folds and held-out places. A zone score favours
    the form fitted on what it reads (``zone_loglik_detected``: the detected places), so no score names the better form.
    The routine errors of the two forms do not compare: each form counts the runs in zones of its own."""
    from sklearn.model_selection import GroupKFold

    from silly_kicks.corners import CornerRoutineModel, RunZoneModel

    games = snapshots["game_id"].astype(str).to_numpy()
    n_folds = min(_N_FOLDS, len(np.unique(games)))
    if n_folds < 2:
        keys = ("zone_loglik", "zone_loglik_one", "zone_loglik_detected", "routine_recon", "routine_recon_one")
        return {"n_folds": n_folds, **dict.fromkeys(keys, float("nan")), "n_folds_with_value": dict.fromkeys(keys, 0)}
    k_init, k_target = (int(zone_model.selected[s]["selected_k"]) for s in ("init", "target"))
    scores: dict[str, list[float]] = {
        "zone_loglik": [],
        "zone_loglik_one": [],
        "zone_loglik_detected": [],
        "routine_recon": [],
        "routine_recon_one": [],
    }
    for train, test in GroupKFold(n_splits=n_folds).split(snapshots, groups=games):
        fit_i, fit_t, fit_runs = _moments(snapshots.iloc[train], places)
        held_i, held_t, held_runs = _moments(snapshots.iloc[test])
        seen_i, seen_t, _ = _moments(snapshots.iloc[test], "detected")
        fold_zones = None
        for key, ki, kt in (("", k_init, k_target), ("_one", 1, 1)):
            try:
                zones = RunZoneModel().fit(
                    fit_i[["x", "y"]].to_numpy(dtype=float),
                    fit_t[["x", "y"]].to_numpy(dtype=float),
                    init_k=ki,
                    target_k=kt,
                )
            except ValueError:  # too few places in a fold for the pinned counts: the fold has no score
                scores[f"zone_loglik{key}"].append(float("nan"))
                if key == "":
                    scores["zone_loglik_detected"].append(float("nan"))
                continue
            scores[f"zone_loglik{key}"].append(_zone_score(held_i, held_t, zones))
            if key == "":
                scores["zone_loglik_detected"].append(_zone_score(seen_i, seen_t, zones))
                fold_zones = zones
        for key, rank in (("", routine_model.rank), ("_one", 1)):  # one term matrix: both errors in one space
            try:
                if fold_zones is None:
                    raise ValueError("no zones in this fold")
                routines = CornerRoutineModel().fit(_term_matrix(fit_runs, fold_zones), rank=rank)
                scores[f"routine_recon{key}"].append(_relative_error(_term_matrix(held_runs, fold_zones), routines))
            except ValueError:  # no zones, or too few runs for the rank: the fold has no score
                scores[f"routine_recon{key}"].append(float("nan"))
    return {
        "n_folds": n_folds,
        **{k: float(np.mean(v)) for k, v in scores.items()},
        "n_folds_with_value": {k: int(np.isfinite(v).sum()) for k, v in scores.items()},
    }


# ---------------------------------------------------------------------------------------------- stages
def _refs(ctx):
    from scripts._driver_sources import staged_flat_refs

    return staged_flat_refs(ctx.data_root, ctx.params["dataset"])


def _load(ref, ctx):
    from scripts._driver_sources import dataset_dir, read_dataset_parquet

    root = dataset_dir(ctx.data_root, ctx.params["dataset"])
    frames, actions = (read_dataset_parquet(root / f) for f in ref.files[:2])
    return SimpleNamespace(provider=ref.provider, actions=actions, frames=frames)


def _combine(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if len(results[k])]  # sorted-key reduce (ADR-128)
    out = combine_frames(parts, ids=("game_id", "player_id"))
    return out if len(out) else pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))


def _fit_work(key, ctx) -> FileSet:
    from scripts._input_contract import declare_inputs

    snapshots = ctx.upstream("snapshots")
    stage = ctx.summary("snapshots")
    files: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        kwargs = {"training_commit": ctx.prov["commit"], "places": ctx.params["places"]}
        summary = fit_models(snapshots, out, **kwargs) if len(snapshots) else {"n_corners": 0}
        for p in sorted(out.rglob("*")):
            if p.is_file():
                files[p.relative_to(out).as_posix()] = p.read_bytes()
    report = {
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
        "generation": ctx.tokens["snapshots"],
        "n_attempted": stage["n_units"],
        "n_failed": stage["n_failed"],
        "n_counters_unrecorded": 0,
        "n_excluded": stage["n_excluded"],
        "n_games": stage["n_units"] - stage["n_failed"] - stage["n_excluded"],  # the corpus count (HFU 14.3)
        "input_contract": declare_inputs(
            driver="train_corner_routines",
            emitted_shard_columns=list(_EMITTED_SHARD_COLUMNS),
            schema_version=_SHARD_SCHEMA_VERSION,
            models=["RunZoneModel", "CornerRoutineModel"],
        ),
        "verdicts": summary,
        **time_source_metrics(
            ctx,
            "snapshots",
            TIME_SOURCES,
            estimated_positions(ctx.params["places"]),
            left_out_key="n_corners_left_out",
        ),
        "acceptance": summary.get("acceptance", {}),  # ADR-130: adopt reads a refit by these; none fails
    }
    blob = json.dumps(report, indent=2, sort_keys=True, default=float).encode("utf-8")
    for folder in sorted({name.split("/")[0] for name in files}):  # each bundle folder is a whole artifact
        files[f"{folder}/metrics.json"] = blob
    return FileSet(files)


PIPELINE = Pipeline(
    name="corner_routines",
    module="scripts.train_corner_routines",
    params=_PARAMS,
    stages=(
        ItemStage(
            name="snapshots",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=lambda item, ctx: _snapshot_rows(item),
            counters=lambda _item, _frame: unit_counts(),
            declare=lambda _params: {"time_sources": list(TIME_SOURCES)},
            reduce=_combine,
            cross_commit_version=_SHARD_SCHEMA_VERSION,
            uses_dataset=True,
        ),
        Stage(
            name="fit",
            units=lambda ctx: ["only"],
            work=_fit_work,
            needs=("snapshots",),
            params=("places",),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="fit",
)


def _score_corner_routines(committed_dir: Path, fresh_dir: Path, bundle: dict) -> dict[str, float]:
    """The head-to-head (a diagnostic of the owner certification): the mean log density of the same places under the
    committed and the fresh zones (start and end averaged)."""
    from silly_kicks.corners import RunZoneModel

    out = {}
    for side, d in (("committed", committed_dir), ("fresh", fresh_dir)):
        m = RunZoneModel.load(d)
        start = _mean_loglik(bundle["init_xy"], m.init_means, m.init_covs, m.init_weights)
        end = _mean_loglik(bundle["target_xy"], m.target_means, m.target_covs, m.target_weights)
        out[f"{side}_zone_loglik"] = (start + end) / 2
    return out


def _synthetic_bundle_corner_routines(committed_dir: Path) -> dict:
    """A tiny in-shape eval bundle for the head-to-head feasibility test: NOT real data, test only."""
    rng = np.random.default_rng(0)
    return {
        "init_xy": rng.uniform((80.0, 10.0), (100.0, 58.0), (16, 2)),
        "target_xy": rng.uniform((95.0, 25.0), (105.0, 43.0), (16, 2)),
    }


#: What the HF job modules read of this model (spec 4.2); the registry finds it by this file's name. One job gives
#: both bundles: the manifest names each bundle's folder in the output (``output_dir``), and ``bundle_classes`` the
#: class that loads it.
ADAPTER = TrainerAdapter(
    spec=TrainerSpec(
        name="corner_routines",
        module="scripts.train_corner_routines",
        extras=(),
        base_args=(),
        builds=(VariantBuild("default", (), "corners/_run_zone_weights/default", "run_zone"),),
        primary_metric="zone_loglik",
        metric_direction="higher_better",
        # Three fits of one staged revision of `corners` on the HF machines (x86) gave equal numbers, so a lower
        # value is a real change. Not measured: the spread of a fit on another machine (arm64).
        delta=0.0,
        certification="owner",
        cv_metric="verdicts.cv.zone_loglik",
        pipeline="scripts.train_corner_routines",
    ),
    scorer=_score_corner_routines,
    synthetic_bundle=_synthetic_bundle_corner_routines,
    public_eval=None,
    owner_eval=None,
    rows_eval=None,
    feature_set_eval=False,
    model_class="silly_kicks.corners:RunZoneModel",
    integrity_family=False,
    campaign_params=None,
    card_rows=None,
    time_sources=TIME_SOURCES,
    estimated_positions=estimated_positions("all"),
    bundle_classes={
        "run_zone": "silly_kicks.corners:RunZoneModel",
        "routine": "silly_kicks.corners:CornerRoutineModel",
    },
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
