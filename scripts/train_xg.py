"""Fit the xG models of ``silly_kicks.xg`` on the StatsBomb open data. No fitted xG model ships: the result stays in the
private bucket of the run (docs/context/event-metrics.md).

An ADR-128 pipeline: ``refs`` (the matches of the men's senior releases without the World Cup 2022, with ``--women``
those of the women's senior releases, or those of the one release that the call names) -> ``shots`` (one unit per match:
the features and the goal of each shot) -> ``fit`` (one unit per variant: the model and its out-of-fold metrics).
``python -m scripts.train_xg --run-all --store <STORE> --all-competitions --out <DIR>``.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import scripts._sb_open_data as sbod
from scripts import _open_data_stages as od
from scripts._driver_sources import resolve_cache_dir
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, combine_frames, main
from scripts.hf_jobs.registry import TrainerAdapter, TrainerSpec, VariantBuild
from silly_kicks.bridge import to_actions, to_shot_frames
from silly_kicks.calibration_metrics import ece
from silly_kicks.spadl import goal_mask, in_match_mask
from silly_kicks.xg import XG_FEATURES, XGModel, out_of_fold_xg, xg_features


def _refs_work(key, ctx) -> dict:
    """The whole corpus is senior football of men, or of women. The World Cup 2022 stays out: Gradient Sports tracks its
    matches, so the model has not seen the shots that a user values there."""
    found = od.refs_work(key, ctx)
    if ctx.params["all_competitions"]:
        listed = sbod._open_competitions(resolve_cache_dir(ctx.params["cache_dir"]))
        gender = "female" if ctx.params["women"] else "male"
        senior = [c for c in listed if c["competition_gender"] == gender and not c["competition_youth"]]
        fit = {(c["competition_id"], c["season_id"]) for c in senior} - {sbod.WORLD_CUP_2022}
        found["competitions"] = [c for c in found["competitions"] if tuple(c) in fit]
        found["refs"] = [r for r in found["refs"] if (r["competition_id"], r["season_id"]) in fit]
    return found


def shot_rows(tables) -> pd.DataFrame:
    """The features and the goal of each shot of one match, without the penalty shoot-out."""
    actions = to_actions(tables)
    actions = actions[in_match_mask(actions)]
    rows = xg_features(actions, to_shot_frames(tables)).drop(columns="xg_reads_estimate")
    return rows.assign(game_id=actions["game_id"], goal=goal_mask(actions)).reset_index(drop=True)


def metrics(rows: pd.DataFrame, variant: str) -> dict:
    """The out-of-fold scores, five folds by match. Both variants are scored on the shots whose players are known."""
    rows = rows[~rows["is_penalty"]].dropna(subset=list(XG_FEATURES["players"]))
    goal, p = rows["goal"].to_numpy(dtype=float), out_of_fold_xg(rows, rows["goal"], rows["game_id"], variant=variant)
    rate, after = goal.mean(), rows["after_set_piece"].eq(1).to_numpy()
    out = {
        "n_shots": len(rows),
        "n_goals": int(goal.sum()),
        "base_rate": float(rate),
        "log_loss": float(-np.log(np.where(goal == 1, p, 1 - p)).mean()),
        "log_loss_of_the_goal_rate": float(-(rate * np.log(rate) + (1 - rate) * np.log(1 - rate))),
        "brier": float(((p - goal) ** 2).mean()),
        "ece": ece(goal, p),
        "goals_after_a_set_piece": int(goal[after].sum()),
        "xg_after_a_set_piece": float(p[after].sum()),
    }
    return out | {"acceptance": od.acceptance(out)}


def _fit_work(variant, ctx) -> FileSet:
    from scripts._corpus_identity import open_data_identity

    rows, refs = ctx.upstream("shots"), ctx.upstream("refs")
    with tempfile.TemporaryDirectory() as tmp:
        XGModel(variant).fit(rows, rows["goal"]).save(tmp)
        files = {f"{variant}/{f.name}": f.read_bytes() for f in sorted(Path(tmp).iterdir())}
    report = {
        **metrics(rows, variant),
        "n_penalties": int(rows["is_penalty"].sum()),
        "competitions": refs["competitions"],
        **open_data_identity([r["match_id"] for r in refs["refs"]]),
        **od.pass_fields(ctx, "shots"),
        "training_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
    }
    return FileSet({**files, f"{variant}/metrics.json": json.dumps(report, indent=2).encode()})


PIPELINE = Pipeline(
    name="xg",
    module="scripts.train_xg",
    params=(*od.PARAMS, Param("women", flag=True, help="the women's releases in place of the men's")),
    stages=(
        Stage(
            name="refs",
            units=lambda ctx: ["only"],
            work=_refs_work,
            reduce=lambda r, ctx: r["only"],
            params=(*od.REFS_PARAMS, "women"),
            uses_dataset=True,
            dataset_files=lambda ctx: (),  # open data from the snapshot: no dataset file
        ),
        ItemStage(
            name="shots",
            refs=od.extract_refs,
            key=lambda ref: ref.key,
            load=lambda ref, ctx: sbod.load_open_data_tables(ref, cache_dir=resolve_cache_dir(ctx.params["cache_dir"])),
            work=lambda tables, ctx: shot_rows(tables),
            needs=("refs",),
            reduce=lambda results, ctx: combine_frames(list(results.values()), ids=("game_id",)),
            declare=lambda p: {"features": XG_FEATURES},
            uses_dataset=True,
        ),
        Stage(
            name="fit",
            units=lambda ctx: list(XG_FEATURES),
            work=_fit_work,
            needs=("refs", "shots"),
            reduce=lambda r, ctx: FileSet({name: data for files in r.values() for name, data in files.files.items()}),
        ),
    ),
    output="fit",
)

#: What the HF job modules read of this model; the registry finds it by this file's name. It has no committed model.
ADAPTER = TrainerAdapter(
    spec=TrainerSpec(
        name="xg",
        module="scripts.train_xg",
        extras=("statsbombpy",),
        base_args=("--all-competitions",),
        builds=(VariantBuild("default", (), "", ""), VariantBuild("women", ("--women",), "", "")),
        primary_metric="log_loss",
        cv_metric="log_loss",
        metric_direction="lower_better",
        delta=0.01,
        certification="public",
        pipeline="scripts.train_xg",
    ),
    scorer=None,
    synthetic_bundle=None,
    public_eval=None,
    owner_eval=None,
    rows_eval=None,
    feature_set_eval=False,
    model_class="silly_kicks.xg:XGModel",
    integrity_family=False,
    campaign_params=None,
    card_rows=None,
    time_sources=None,
    estimated_positions=None,
    bundle_classes=dict.fromkeys(XG_FEATURES, "silly_kicks.xg:XGModel"),
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
