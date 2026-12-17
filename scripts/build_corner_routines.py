"""Fit the TF-46 Arm 1 corner-offence models on the owner-tier corpus.

Extracts, per corner, the attacking players' places at the start and at the end of the window of
``add_corner_windows``, in the canonical corner frame through the library's one snapshot path
(``FrameSnapshots.canonical``). Fits the RunZoneModel GMMs over the pooled places. A run is one player's two places, so
the run vectors, and the CornerRoutineModel NMF basis over them, come from tracked corners only: a StatsBomb record
names no player, so no player is in two of its frames (ADR-146). Writes the two params-only npz artifacts + a
metrics.json fit summary.

Clean-tree guard runs FIRST (ADR-037); the input contract declares the symbols the fit depends on
(ADR-056). Aggregate-only outputs under the reversibility policy -- no reversible ids committed. The
real corpus run is opt-in / e2e (run on the DGX or media-PC); tests/scripts cover the pure kernels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# 4: a row is one place at one moment, so that StatsBomb gives places and no runs (ADR-146).
# 3: a SkillCorner corner comes from its restart marker, and its kick from the ball (ADR-145).
# 2: the positions are in the canonical corner frame (a team that attacks right to left is turned by 180 degrees).
# A shard of version 1 holds such a team's positions as the frames show them, so a run never resumes from one.
_SHARD_SCHEMA_VERSION = "corner-snapshots-4"
_EMITTED_SHARD_COLUMNS = ("game_id", "corner_id", "player_id", "moment", "x", "y")


def _snapshot_rows(item) -> pd.DataFrame:
    """The place of each attacking player at the start (``init``) and at the end (``target``) of each corner window of
    one match, in the canonical corner frame."""
    from silly_kicks.corners import FrameSnapshots, add_corner_windows, identify_corners
    from silly_kicks.tracking._ball_contact import detect_ball_contacts

    actions, frames = item.actions, item.frames
    if frames is None or frames.empty:
        return pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))
    corners = identify_corners(actions, provider=item.provider)
    corners = corners[corners["corner_kind"] == "direct"]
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
                    }
                )
    if rows and tuple(rows[0]) != _EMITTED_SHARD_COLUMNS:
        raise AssertionError(
            f"shard columns drifted from _EMITTED_SHARD_COLUMNS; bump _SHARD_SCHEMA_VERSION "
            f"(currently {_SHARD_SCHEMA_VERSION!r}). emitted={tuple(rows[0])}"
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))


def _combine_shards(res) -> pd.DataFrame:
    from scripts._driver import read_shards

    parts = [f for f in read_shards(res) if not f.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))


def fit_models(snapshots: pd.DataFrame, out_dir: Path, *, training_commit: str | None = None) -> dict:
    """Fit RunZoneModel from the pooled places, and CornerRoutineModel from the runs among them; save both. Pure-ish
    (writes two bundle dirs under ``out_dir``). Returns a JSON-safe fit summary.

    ``training_commit`` stamps both bundles' metadata so a shipped artifact traces back to a commit
    (ADR-011 provenance; mirrors the tracking trainers). The corpus run passes the clean-HEAD commit."""
    from silly_kicks.corners import CornerRoutineModel, RunZoneModel
    from silly_kicks.corners._encode import _run_column_names

    init, target = (snapshots[snapshots["moment"] == m].drop(columns="moment") for m in ("init", "target"))
    runs = init.merge(target, on=["game_id", "corner_id", "player_id"], suffixes=("_i", "_t"))
    zone_model = RunZoneModel().fit(init[["x", "y"]].to_numpy(dtype=float), target[["x", "y"]].to_numpy(dtype=float))
    zone_model.training_commit = training_commit
    zone_model.save(out_dir / "run_zone")

    # per-corner term matrix: encode each corner's aligned players through the fitted zone model
    run_cols = _run_column_names(zone_model)
    term_rows = []
    for (_g, _c), grp in runs.groupby(["game_id", "corner_id"], sort=False):
        # Occupancy default (no active_mask): only players whose target is in the danger+approach region
        # contribute to the term matrix -- stay-back/short players are excluded (spec section 6, 2026-10-18).
        vec = zone_model.encode_runs(
            grp[["x_i", "y_i"]].to_numpy(dtype=float),
            grp[["x_t", "y_t"]].to_numpy(dtype=float),
        )
        term_rows.append(vec)
    term_matrix = np.vstack(term_rows) if term_rows else np.zeros((0, len(run_cols)))
    routine_model = CornerRoutineModel().fit(term_matrix)
    routine_model.training_commit = training_commit
    routine_model.save(out_dir / "routine")

    return {
        "n_corners": int(snapshots[["game_id", "corner_id"]].drop_duplicates().shape[0]),
        "n_corners_with_runs": len(term_rows),
        "n_places": len(snapshots),
        "run_zone": zone_model.selected,
        "routine": routine_model.selected,
        "n_runs": len(run_cols),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--token", default=None)
    ap.add_argument("--cache-dir", default=None)
    # Multi-provider pooled fit (spec D4): continuous tracking (skillcorner + idsse, the DFL/Sportec
    # optical source served under the "idsse" pining key) + SB360 freeze (statsbomb). "sportec" is NOT
    # a separate pining provider -- it is the same data as "idsse" and 404s the listing; Metrica is
    # excluded (3 ancient demo games). The library still accepts any provider passed explicitly.
    ap.add_argument("--providers", nargs="*", default=["skillcorner", "idsse", "statsbomb"])
    ap.add_argument("--match-ids-json", default=None, help='per-provider pins: JSON {"<provider>": ["<id>", ...]}')
    ap.add_argument("--max-matches", type=int, default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    from scripts._driver import for_each
    from scripts._input_contract import declare_inputs
    from scripts._loader_pining import pining_source, read_match_list
    from scripts._provenance import git_provenance, require_clean_tree

    prov = require_clean_tree(git_provenance(), allow_dirty=args.allow_dirty)
    match_ids, match_list_sha256 = read_match_list(args.match_ids_json)
    dest = Path(args.out)

    refs, load = pining_source(
        providers=args.providers,
        match_ids=match_ids,
        max_per_provider=args.max_matches,
        cache_dir=args.cache_dir,
        token=args.token,
        with_velocity=False,  # corners read x/y only; skip the ~32s/match velocity derivation
    )
    res = for_each(
        refs,
        key=lambda r: r.key,
        load=load,
        work=_snapshot_rows,
        shard_root=dest / "shards",
        token_inputs={"metric": "corner_snapshots", "schema": _SHARD_SCHEMA_VERSION, "frames_form": load.frames_form},
        label="match",
    )
    snapshots = _combine_shards(res)
    summary = fit_models(snapshots, dest, training_commit=prov["commit"]) if not snapshots.empty else {"n_corners": 0}

    contract = declare_inputs(
        driver="build_corner_routines",
        emitted_shard_columns=list(_EMITTED_SHARD_COLUMNS),
        schema_version=_SHARD_SCHEMA_VERSION,
        models=["RunZoneModel", "CornerRoutineModel"],
    )
    report = {
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "match_list_sha256": match_list_sha256,
        "input_contract": contract,
        "verdicts": summary,
    }
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
