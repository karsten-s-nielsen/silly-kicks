"""Fit the TF-46 Arm 1 corner-offence models on the owner-tier corpus.

Extracts, per corner, the attacking players' reflected initial (t_kick-2s) and target (min(first
contact+1s, t_kick+2s)) positions from tracking frames (TF-79 for first contact), fits the RunZoneModel
GMMs over the pooled snapshots, encodes each corner's run vector, then fits the CornerRoutineModel NMF
basis. Writes the two params-only npz artifacts + a metrics.json fit summary.

An ADR-128 pipeline (refit 4.144.0): it reads ONE staged dataset, the corner dataset that
`scripts/stage_corners.py` builds on the DGX (``--dataset``), never the raw pining cache, so it runs on HF. Stages:
``snapshots`` (one unit per staged match) and ``fit`` (the two models + ``metrics.json``). The input contract declares
the symbols the fit depends on (ADR-056). Aggregate-only outputs under the reversibility policy -- no reversible ids
committed.

    python -m scripts.build_corner_routines --dataset corners --data-root <root> --store <store> --run-all --out <dir>
"""

from __future__ import annotations

import json
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, combine_frames, main

_PARAMS = (Param("dataset", str, required=True, help="the staged corner dataset (scripts/hf_jobs/datasets.toml)"),)

_SHARD_SCHEMA_VERSION = "corner-snapshots-1"
_EMITTED_SHARD_COLUMNS = ("game_id", "corner_id", "player_id", "init_x", "init_y", "target_x", "target_y")


def _snapshot_rows(item, *, contacts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-(corner, attacking player) reflected initial + target positions for one match. ``contacts`` takes the
    match's `detect_ball_contacts` output when the caller already has it (one contact pass per match)."""
    from silly_kicks.corners import add_corner_windows, identify_corners
    from silly_kicks.corners._encode import FrameSnapshots, _nearest_frame_xy, _reflect_y
    from silly_kicks.tracking._ball_contact import detect_ball_contacts

    actions, frames = item.actions, item.frames
    if frames is None or frames.empty:
        return pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))
    corners = identify_corners(actions, provider=item.provider)
    corners = corners[corners["corner_kind"] == "direct"]
    if corners.empty:
        return pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))
    if contacts is None:
        contacts = detect_ball_contacts(frames)
    windowed = add_corner_windows(corners, frames, contacts)

    rows: list[dict] = []
    snapshots = FrameSnapshots(frames)  # one index per match, not a frame scan per lookup
    # SB360 (statsbomb) is freeze-frame only: its initial snapshot is the KICK freeze frame (t_kick),
    # not the -2s continuous snapshot (spec section 7; the -2s-vs-kick divergence is measured in section 12.7).
    for _, c in windowed.iterrows():
        if pd.isna(c["corner_side"]):
            continue  # no measured side (ADR-135, spec 5.2): no snapshot row; a missing kick time has no frame below
        period, team, side = int(c["period_id"]), c["attacking_team_id"], str(c["corner_side"])
        init_t = float(c["t_kick"]) if item.provider == "statsbomb" else float(c["t_init"])
        init = _nearest_frame_xy(frames, period, init_t, team, snapshots=snapshots)
        target = _nearest_frame_xy(frames, period, float(c["t_target"]), team, snapshots=snapshots)
        if init is None or target is None:
            continue
        init, target = _reflect_y(init, side), _reflect_y(target, side)
        merged = init.merge(target, on="player_id", suffixes=("_i", "_t"))
        for _, p in merged.iterrows():
            rows.append(
                {
                    "game_id": c["game_id"],
                    "corner_id": int(c["corner_id"]),
                    "player_id": p["player_id"],
                    "init_x": float(p["x_i"]),
                    "init_y": float(p["y_i"]),
                    "target_x": float(p["x_t"]),
                    "target_y": float(p["y_t"]),
                }
            )
    if rows and tuple(rows[0]) != _EMITTED_SHARD_COLUMNS:
        raise AssertionError(
            f"shard columns drifted from _EMITTED_SHARD_COLUMNS; bump _SHARD_SCHEMA_VERSION "
            f"(currently {_SHARD_SCHEMA_VERSION!r}). emitted={tuple(rows[0])}"
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))


def fit_models(snapshots: pd.DataFrame, out_dir: Path, *, training_commit: str | None = None) -> dict:
    """Fit RunZoneModel + CornerRoutineModel from the pooled per-player snapshots; save both. Pure-ish
    (writes two bundle dirs under ``out_dir``). Returns a JSON-safe fit summary.

    ``training_commit`` stamps both bundles' metadata so a shipped artifact traces back to a commit
    (ADR-011 provenance; mirrors the tracking trainers). The corpus run passes the clean-HEAD commit."""
    from silly_kicks.corners import CornerRoutineModel, RunZoneModel
    from silly_kicks.corners._encode import _run_column_names

    init_xy = snapshots[["init_x", "init_y"]].to_numpy(dtype=float)
    target_xy = snapshots[["target_x", "target_y"]].to_numpy(dtype=float)
    zone_model = RunZoneModel().fit(init_xy, target_xy)
    zone_model.training_commit = training_commit
    zone_model.save(out_dir / "run_zone")

    # per-corner term matrix: encode each corner's aligned players through the fitted zone model
    run_cols = _run_column_names(zone_model)
    term_rows = []
    for (_g, _c), grp in snapshots.groupby(["game_id", "corner_id"], sort=False):
        # Occupancy default (no active_mask): only players whose target is in the danger+approach region
        # contribute to the term matrix -- stay-back/short players are excluded (spec section 6, 2026-10-18).
        vec = zone_model.encode_runs(
            grp[["init_x", "init_y"]].to_numpy(dtype=float),
            grp[["target_x", "target_y"]].to_numpy(dtype=float),
        )
        term_rows.append(vec)
    term_matrix = np.vstack(term_rows) if term_rows else np.zeros((0, len(run_cols)))
    routine_model = CornerRoutineModel().fit(term_matrix)
    routine_model.training_commit = training_commit
    routine_model.save(out_dir / "routine")

    return {
        "n_corners": int(snapshots[["game_id", "corner_id"]].drop_duplicates().shape[0]),
        "n_player_snapshots": len(snapshots),
        "run_zone": zone_model.selected,
        "routine": routine_model.selected,
        "n_runs": len(run_cols),
    }


# ---------------------------------------------------------------------------------------------- pipeline
def _refs(ctx):
    from scripts._driver_sources import staged_flat_refs

    return staged_flat_refs(ctx.data_root, ctx.params["dataset"])  # files: (frames, actions)


def _load(ref, ctx):
    from scripts._driver_sources import dataset_dir, read_dataset_parquet

    root = dataset_dir(ctx.data_root, ctx.params["dataset"])
    return types.SimpleNamespace(
        provider=ref.provider,
        frames=read_dataset_parquet(root / ref.files[0]),
        actions=read_dataset_parquet(root / ref.files[1]),
    )


def _snapshots_work(item, ctx) -> pd.DataFrame:
    return _snapshot_rows(item)


def _concat(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if len(results[k])]  # sorted-key reduce (ADR-128)
    if not parts:
        return pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))
    return combine_frames(parts, ids=("game_id", "player_id"))


def _fit_work(key, ctx) -> FileSet:
    from scripts._input_contract import declare_inputs

    snapshots = ctx.upstream("snapshots")
    files: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        summary = (
            fit_models(snapshots, root, training_commit=ctx.prov["commit"]) if len(snapshots) else {"n_corners": 0}
        )
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    stage = ctx.summary("snapshots")
    report = {
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "input_contract": declare_inputs(
            driver="build_corner_routines",
            emitted_shard_columns=list(_EMITTED_SHARD_COLUMNS),
            schema_version=_SHARD_SCHEMA_VERSION,
            models=["RunZoneModel", "CornerRoutineModel"],
        ),
        "verdicts": summary,
        # ADR-128: the corpus-scoped counters of the per-match stage and its generation.
        "generation": ctx.tokens["snapshots"],
        "n_attempted": stage["n_units"],
        "n_failed": stage["n_failed"],
        "n_excluded": stage["n_excluded"],
    }
    files["metrics.json"] = json.dumps(report, indent=2).encode("utf-8")
    return FileSet(files)


PIPELINE = Pipeline(
    name="build_corner_routines",
    module="scripts.build_corner_routines",
    params=_PARAMS,
    stages=(
        ItemStage(
            name="snapshots",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_snapshots_work,
            reduce=_concat,
            uses_dataset=True,
        ),
        Stage(
            name="fit",
            units=lambda ctx: ["only"],
            work=_fit_work,
            needs=("snapshots",),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="fit",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
