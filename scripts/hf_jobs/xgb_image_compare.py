"""The xgboost-cpu compare (refit spec 5.7, audit section 11): every xgboost consumer, fitted on its production
input under the ``xgboost`` job image and under the ``xgboost-cpu`` job image, compared bitwise.

A consumer is every file of the tree that imports xgboost (``CONSUMERS``; a gate holds the list to a scan). Two kinds:

- A trainer consumer: an HF trainer runs the file (xShot, xCross, xsuccess). The compare campaign
  (``scripts/hf_jobs/campaigns/xgb_image_compare.toml``) runs that trainer as one job per image; ``verdict``
  compares the two runs' outputs of the stages that fit xgboost.
- A unit consumer: no HF trainer runs it (the VAEP learners, the calibration objective, the xsuccess feature
  search). This module's ``PIPELINE`` fits it on its staged production input, in one unit, once per image.

The two runs of a consumer take equal arguments, so their stage generations are equal; their run keys (the
campaign row's ``image``) keep their stores apart. The pipeline has no image parameter for that reason.

``verdict`` writes ``scripts/hf_jobs/image_verdict.json`` for the commit's lock: ``bitwise`` only when every output
of every consumer is byte-equal across the two images, else ``keep xgboost`` with each difference named. The
release launches the ``xgboost-cpu`` image only on ``bitwise`` (``scripts.hf_jobs.image.release_image``); a
difference never blocks a launch, it keeps the ``xgboost`` image until the owner rules.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np
import pandas as pd

from scripts import _open_data_stages as od
from scripts._stages import ItemStage, Param, Pipeline, Stage, main

#: The job that runs a unit consumer: this module's pipeline.
UNIT_JOB = "xgb_image_compare"
#: Unit results and records that are not fit outputs (timings, attempts): never compared.
VOLATILE = (".ledger.json", ".failed.json", "_profile.json", ".excluded.json")


@dataclasses.dataclass(frozen=True)
class Consumer:
    files: tuple[str, ...]  # the files of the tree that import xgboost
    job: str  # the campaign job that fits them
    stages: tuple[str, ...]  # the job's stages whose outputs hold the fits


CONSUMERS: dict[str, Consumer] = {
    "xshot_occurrence": Consumer(
        (
            "scripts/_two_arm_trainer.py",  # the two trainers' shared fit and HPO (4.146.0)
            "silly_kicks/tracking/_two_arm_training.py",  # their public training interface (4.148.0)
            "silly_kicks/tracking/_xshot_occurrence.py",
            "silly_kicks/_fold_cache.py",
        ),
        "xshot_occurrence",
        ("study", "cv", "fit"),
    ),
    "xcross_attempt": Consumer(
        (
            "scripts/_two_arm_trainer.py",
            "silly_kicks/tracking/_two_arm_training.py",
            "silly_kicks/tracking/_xcross_attempt.py",
            "silly_kicks/tracking/_xcross_eval.py",
        ),
        "xcross_attempt",
        ("study", "cv", "fit"),
    ),
    "xsuccess": Consumer(("silly_kicks/xsuccess/_model.py",), "xsuccess", ("hpo", "fit")),
    # the library xG's boosted form (ADR-136); its pair runs after the restage that stages its hold-out (owner ruling
    # 131): launch it with `--jobs xg`, and the rest of the campaign before it with `--jobs` naming the others
    "xg": Consumer(("silly_kicks/xg/_model.py",), "xg", ("fit_context",)),
    "vaep_learners": Consumer(("silly_kicks/vaep/learners.py",), UNIT_JOB, ("fit",)),
    "calibration_objective": Consumer(("silly_kicks/calibration/_vaep_brier_objective.py",), UNIT_JOB, ("fit",)),
    "xsuccess_feature_search": Consumer(("scripts/evolve_xsuccess_features.py",), UNIT_JOB, ("fit",)),
}
UNIT_CONSUMERS = tuple(sorted(n for n, c in CONSUMERS.items() if c.job == UNIT_JOB))


# ---- the comparison ----------------------------------------------------------------------------------------------


class Tree(Protocol):
    """A store seen as files: the names in a directory and the bytes of a file."""

    def names(self, rel_dir: str) -> set[str]: ...

    def read_bytes(self, rel: str) -> bytes | None: ...


@dataclasses.dataclass(frozen=True)
class LocalTree:
    root: pathlib.Path

    def names(self, rel_dir: str) -> set[str]:
        d = self.root / rel_dir
        return {p.name for p in d.iterdir() if p.is_file()} if d.is_dir() else set()

    def read_bytes(self, rel: str) -> bytes | None:
        p = self.root / rel
        return p.read_bytes() if p.is_file() else None


def compare_generations(a: Tree, b: Tree, generations: Sequence[str]) -> list[str]:
    """The differences between the ``xgboost`` run ``a`` and the ``xgboost-cpu`` run ``b`` over ``generations``:
    each output file (unit results, FileSet members, stage outputs) must exist in both with equal bytes."""
    out = []
    for gen in generations:
        names_a = {n for n in a.names(gen) if not n.endswith(VOLATILE)}
        names_b = {n for n in b.names(gen) if not n.endswith(VOLATILE)}
        out += [f"{gen}/{n} only in the xgboost run" for n in sorted(names_a - names_b)]
        out += [f"{gen}/{n} only in the xgboost-cpu run" for n in sorted(names_b - names_a)]
        out += [
            f"{gen}/{n} differs"
            for n in sorted(names_a & names_b)
            if a.read_bytes(f"{gen}/{n}") != b.read_bytes(f"{gen}/{n}")
        ]
    return out


VERDICT_PATH = pathlib.Path(__file__).with_name("image_verdict.json")


def write_verdict(differences: Mapping[str, Sequence[str]], lock: str, *, path: pathlib.Path = VERDICT_PATH) -> dict:
    """``image_verdict.json`` for ``lock``: ``bitwise`` iff no consumer has a difference (refit spec 5.7)."""
    rec = {
        "lock_sha256": lock,
        "verdict": "bitwise" if not any(differences.values()) else "keep xgboost",
        "consumers": {k: list(v) for k, v in sorted(differences.items())},
    }
    path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return rec


# ---- the unit consumers' fits ------------------------------------------------------------------------------------


def fit_vaep_learners(table: pd.DataFrame) -> dict:
    """The VAEP xgboost learners on their production path: ``VAEP.fit`` (its default learner and parameters, its
    seeded validation split for early stopping) on the VAEP features and labels, scored by ``VAEP.score``."""
    from silly_kicks.vaep.base import VAEP

    labels = ["scores", "concedes"]
    x = table.drop(columns=[*labels, "game_id"])
    y = table[labels].astype(bool)
    v = VAEP().fit(x, y, learner="xgboost", random_state=0, fit_params={"verbose": False})
    return {"score": _plain(v.score(x, y))}


def fit_xsuccess_feature_search(pooled: pd.DataFrame) -> dict:
    """The feature search's held-out fitness of the production feature set (its own GroupKFold xgboost fits)."""
    from scripts.evolve_xsuccess_features import evaluate_candidate
    from silly_kicks.xsuccess._features import xsuccess_features

    return evaluate_candidate(xsuccess_features, pooled)


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def fit_calibration_objective(fold: Mapping[str, list[tuple]], corpus_actions: pd.DataFrame) -> dict:
    """The calibration objective at its default candidate: its xgboost VAEP fits per provider, on ``fold``, with an
    xT fitted on a disjoint corpus (the production rule of ``fit_frozen_xt``)."""
    from ruthless.result import Candidate

    from silly_kicks.calibration._vaep_brier_objective import _DEFAULT_PARAMS, AugmentedVaepBrierObjective
    from silly_kicks.calibration._xt import fit_frozen_xt
    from silly_kicks.tracking._ball_carrier import DEFAULT_CARRIER_PARAMS

    held = {str(m) for matches in fold.values() for a, _f, _h in matches for m in a["game_id"].dropna().unique()}
    xt = fit_frozen_xt(corpus_actions, exclude_match_ids=held, match_id_col="game_id", source="xgb_image_compare")
    obj = AugmentedVaepBrierObjective(fold=dict(fold), xt=xt, carrier_params=dict(DEFAULT_CARRIER_PARAMS), seed=42)
    metrics = obj.evaluate(Candidate(id="default", params=dict(_DEFAULT_PARAMS)))
    return {"metrics": _plain(metrics), "diagnostics": _plain(obj.diagnostics)}


# ---- the pipeline ------------------------------------------------------------------------------------------------

_PARAMS = (
    *od.PARAMS,
    Param(
        "probe_dataset",
        str,
        None,
        required=True,
        help="the staged tracking dataset of the calibration fold (the campaign row's probe_dataset)",
    ),
    Param("calibration_per_provider", int, 3, help="matches per provider in the calibration fold"),
    Param("xt_corpus_matches", int, 60, help="matches of the tracking dataset (outside the fold) the xT is fitted on"),
)


def _vaep_work(lm, ctx) -> pd.DataFrame:
    """One open-data match: its VAEP features and labels (the learners' input)."""
    from silly_kicks.vaep.base import VAEP

    v = VAEP()
    game = pd.Series({"game_id": lm.match_id, "home_team_id": lm.home_team_id})
    feats = v.compute_features(game, lm.actions)
    labels = v.compute_labels(game, lm.actions)
    vaep = pd.concat([feats.reset_index(drop=True), labels.reset_index(drop=True)], axis=1)
    vaep["game_id"] = str(lm.match_id)
    return vaep


def _onball_work(lm, ctx) -> pd.DataFrame:
    """One open-data match: its on-ball inputs (the feature search's own builder)."""
    from scripts.evolve_xsuccess_features import onball_inputs_for_match

    return onball_inputs_for_match(lm.actions, lm.match_id)


def _concat_reduce(results, ctx) -> pd.DataFrame:
    """A unit table per match, concatenated in key order (an item stage's unit result is one table)."""
    return pd.concat([results[k] for k in sorted(results)], ignore_index=True)


def _tracking_fold(ctx) -> tuple[dict[str, list[tuple]], pd.DataFrame]:
    """The calibration fold (the first matches of each provider of the staged tracking dataset, in key order) and
    the actions corpus the xT is fitted on: the fold's matches (which ``fit_frozen_xt`` excludes, refusing an
    exclusion that would not apply) and the next matches."""
    from scripts._driver_sources import dataset_dir, read_dataset_parquet, staged_flat_refs
    from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames

    name = ctx.params["probe_dataset"]
    root = dataset_dir(ctx.data_root, name)
    refs = sorted(staged_flat_refs(ctx.data_root, name), key=lambda r: r.stem)
    k, n_corpus = int(ctx.params["calibration_per_provider"]), int(ctx.params["xt_corpus_matches"])
    fold: dict[str, list[tuple]] = {}
    corpus: list[pd.DataFrame] = []
    for ref in refs:
        actions_path = root / ref.files[1]
        if not actions_path.exists():
            continue
        actions = read_dataset_parquet(actions_path)
        if len(fold.get(ref.source_provider, [])) < k:
            frames = read_dataset_parquet(root / ref.files[0])
            if "vx" not in frames.columns:  # the calibration loaders derive velocities where none are native
                frames = derive_velocities(smooth_frames(frames))
            home = frames["team_id"].dropna().iloc[0]
            fold.setdefault(ref.source_provider, []).append((actions, frames, home))
            corpus.append(actions)
        elif len(corpus) < n_corpus + sum(len(v) for v in fold.values()):
            corpus.append(actions)
    return fold, pd.concat(corpus, ignore_index=True)


def _fit_work(key: str, ctx) -> Any:
    if key == "vaep_learners":
        return fit_vaep_learners(ctx.upstream("vaep_rows"))
    if key == "xsuccess_feature_search":
        return fit_xsuccess_feature_search(ctx.upstream("onball_rows"))
    if key == "calibration_objective":
        return fit_calibration_objective(*_tracking_fold(ctx))
    raise KeyError(key)


PIPELINE = Pipeline(
    name="xgb_image_compare",
    module="scripts.hf_jobs.xgb_image_compare",
    params=_PARAMS,
    stages=(
        Stage(
            name="refs",
            units=lambda ctx: ["only"],
            work=od.refs_work,
            reduce=lambda r, ctx: r["only"],
            params=od.REFS_PARAMS,
            uses_dataset=True,
            dataset_files=lambda ctx: (),  # open data from the snapshot: no dataset file
        ),
        *(
            ItemStage(
                name=name,
                refs=od.extract_refs,
                key=lambda ref: ref.key,
                load=od.load_open_match,
                work=work,
                needs=("refs",),
                reduce=_concat_reduce,
                uses_dataset=True,
                max_failures=None,
            )
            for name, work in (("vaep_rows", _vaep_work), ("onball_rows", _onball_work))
        ),
        Stage(
            name="fit",
            units=lambda ctx: list(UNIT_CONSUMERS),
            work=_fit_work,
            needs=("vaep_rows", "onball_rows"),
            reduce=lambda r, ctx: dict(r),
            params=("calibration_per_provider", "xt_corpus_matches"),
            uses_dataset=True,
            dataset_param="probe_dataset",
            dataset_files=lambda ctx: ("shards/**", "_actions/**"),
        ),
    ),
    output="fit",
)


# ---- the verdict -------------------------------------------------------------------------------------------------


def campaign_differences(campaign_path: pathlib.Path, commit: str, *, open_tree=None, read_plan=None) -> dict:
    """``{consumer: [differences]}`` between the two image runs of each consumer of the compare campaign."""
    from scripts.hf_jobs import campaign as camp

    c = camp.load_campaign(campaign_path)
    insts = camp.instances(c, commit)
    if open_tree is None:
        from scripts.hf_jobs.store import BucketStore

        bucket = c.bucket
        open_tree = lambda inst: BucketStore(bucket, inst.run_key)  # noqa: E731 -- the default of a seam

    read = read_plan or (lambda inst: camp.read_plan(inst, bucket=c.bucket))
    out: dict[str, list[str]] = {}
    for name, consumer in sorted(CONSUMERS.items()):
        runs = {i.image: i for i in insts if i.job == consumer.job}
        if set(runs) != {"xgboost", "xgboost-cpu"}:
            out[name] = [f"the campaign runs {consumer.job} in {sorted(runs)}, not in both images"]
            continue
        plans = {img: read(inst) for img, inst in runs.items()}
        gens = {img: {s["name"]: s["generation"] for s in p["stages"]} for img, p in plans.items()}
        diffs = []
        for stage in consumer.stages:
            ga, gb = gens["xgboost"].get(stage), gens["xgboost-cpu"].get(stage)
            if ga is None or ga != gb:
                diffs.append(f"{stage}: the two runs have generations {ga} and {gb}")
                continue
            diffs += compare_generations(open_tree(runs["xgboost"]), open_tree(runs["xgboost-cpu"]), [ga])
        out[name] = diffs
    return out


def _cli(argv: Sequence[str] | None = None) -> int:
    from scripts.hf_jobs import image

    ap = argparse.ArgumentParser(prog="python -m scripts.hf_jobs.xgb_image_compare verdict")
    ap.add_argument("campaign", type=pathlib.Path)
    ap.add_argument("--commit", required=True)
    a = ap.parse_args(argv)
    rec = write_verdict(campaign_differences(a.campaign, a.commit), image.lock_sha256(a.commit))
    print(json.dumps({"verdict": rec["verdict"], "lock_sha256": rec["lock_sha256"]}))
    return 0


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "verdict":
        raise SystemExit(_cli(sys.argv[2:]))
    raise SystemExit(main(PIPELINE))
