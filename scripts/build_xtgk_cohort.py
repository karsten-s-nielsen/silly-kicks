"""build_xtgk_cohort: the xT-GK cohort on the library xG (the library xG spec,
docs/superpowers/specs/2026-11-23-library-xg-model-design.md, section 5.6). An ADR-128 pipeline over the staged
tracking corpus (``--dataset``), one provider per run (``--provider``), one xG variant per run (``--variant``):

``model`` (the declared ``train_xg`` run: its model files and ``metrics.json``, each read by its checksum) -> ``cohort``
(one unit per match: the retention cohort builder's columns under the names the four xT-GK scripts read, the linked
frame flag, the resolved keeper key and the library xG) -> ``report`` (``cohort.parquet`` and ``manifest.json``: the
model's run key and checksums, and the shot counts).

A unit outside the trainer run's tracking listing (the units its hold-out read) is refused, so no cohort match can be
in the xG fit. The four xT-GK entry points read ONE cohort run (``declared_run_files``). The output is a check input,
never adopted.

Usage (owner, on HF through a committed campaign that declares the train_xg run's files):
    python -m scripts.build_xtgk_cohort --run-all --store <store> --dataset tracking_corpus --provider gradientsports \\
        --variant geometric --out <dir>
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

#: The cohort's columns, in order: the retention cohort builder's (its ``pressure`` under the pinned measure's name,
#: ``pressure_on_actor__bekkers_pi``), then the linked frame flag, the keeper key and the library xG's three columns.
#: ``time_source`` rides along after them when the actions carry it.
XTGK_COHORT_COLUMNS: tuple[str, ...] = (
    "game_id",
    "period_id",
    "action_id",
    "time_seconds",
    "team_id",
    "player_id",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
    "action_type",
    "action_result",
    "possession_id",
    "data_source",
    "pressure_on_actor__bekkers_pi",
    "is_gk_distribution",
    "xt_gk_origin_x",
    "xt_gk_origin_y",
    "xt_gk_dest_x",
    "xt_gk_dest_y",
    "xt_gk_origin_source",
    "xt_gk_dest_source",
    "type_id",
    "result_id",
    "gk_geometry_source",
    "frame_present",
    "player_key",
    "xg",
    "xg_source",
    "xg_n_masked_positions",
)

#: The cohort's two output files: the table and its manifest (a table without its manifest is unprovenanced).
COHORT_FILES = ("cohort.parquet", "manifest.json")

_XG_VARIANTS = ("geometric", "shot_context")


# ---------------------------------------------------------------------------------------------- the declared model
def resolve_xg_artifact(variant: str) -> dict:
    """The xG model of the job's declared campaign inputs: ONE ``train_xg`` run's ``metrics.json`` and the variant's
    model files (``<variant>/model.json``, ``<variant>/SHA256SUMS``, and ``booster.json`` when declared), each read by
    `read_campaign_artifact` (its sha256 checked). Returns the run key, the declared checksums, the local model
    directory, the run's ``tracking_units`` and its ``fit_data`` (the open-data identity of the fit). Refuses a job
    with no declaration, inputs of more than one run, or a run without the variant's model."""
    from scripts._driver_sources import declared_campaign_inputs, read_campaign_artifact

    declared = declared_campaign_inputs()
    if not declared:
        raise ValueError("the xG model must be a declared campaign input of the job (a train_xg run's files)")
    if len({d["run_key"] for d in declared}) != 1:
        raise ValueError(
            "the declared campaign inputs must be the files of ONE train_xg run; they name "
            f"{sorted({d['run_key'] for d in declared})}"
        )
    by_role: dict[str, dict] = {}
    for d in declared:
        p = PurePosixPath(d["path"])
        if p.name == "metrics.json" and p.parent.name not in _XG_VARIANTS:
            by_role["metrics.json"] = d
        elif p.parent.name == variant:
            by_role[p.name] = d
    missing = [n for n in ("metrics.json", "model.json", "SHA256SUMS") if n not in by_role]
    if missing:
        raise ValueError(f"the declared train_xg run holds no {variant} model: missing {missing}")
    local = {n: read_campaign_artifact(d["run_key"], d["path"], sha256=d["sha256"]) for n, d in by_role.items()}
    metrics = json.loads(Path(local["metrics.json"]).read_text(encoding="utf-8"))
    return {
        "run_key": declared[0]["run_key"],
        "variant": variant,
        "sha256": {d["path"]: d["sha256"] for d in sorted(by_role.values(), key=lambda d: d["path"])},
        "model_dir": str(Path(local["model.json"]).parent),
        "tracking_units": list(metrics["tracking_units"]),
        "fit_data": metrics.get("fit_data"),
    }


def check_units(stems: Sequence[str], *, tracking_units: Sequence[str]) -> None:
    """Refuse a cohort unit that the trainer run's hold-out did not read: its match could be in the xG fit."""
    outside = sorted(set(stems) - set(tracking_units))
    if outside:
        raise ValueError(
            f"{len(outside)} unit(s) outside the train_xg run's tracking listing (its hold-out never read them, so "
            f"their matches could be in the xG fit): {outside}"
        )


# ---------------------------------------------------------------------------------------------- one match
def _player_key(cohort: pd.DataFrame, actions: pd.DataFrame, frames: pd.DataFrame) -> list:
    """The canonical actor key: on a GK-distribution row the acting team's keeper as the library resolves it
    (`resolve_keeper_identities`, native identity from the frames), on every other row the actor's ``player_id``."""
    from silly_kicks.id_compat import canonical_id
    from silly_kicks.keeper_identity import resolve_keeper_identities

    keepers, _report = resolve_keeper_identities(actions, frames, identity="native")
    out = []
    for game, period, team, player, gk_row in zip(
        cohort["game_id"],
        cohort["period_id"],
        cohort["team_id"],
        cohort["player_id"],
        cohort["is_gk_distribution"],
        strict=True,
    ):
        ident = keepers.get((canonical_id(game), period, canonical_id(team))) if gk_row else None
        keeper = canonical_id(ident.gk_id) if ident is not None else pd.NA  # a missing id canonicalizes to pd.NA
        key = keeper if keeper is not pd.NA else canonical_id(player)
        out.append(None if key is pd.NA else key)
    return out


def cohort_unit(actions: pd.DataFrame, frames: pd.DataFrame, *, provider: str, home_team_id, model) -> pd.DataFrame:
    """One match's xT-GK cohort: :data:`XTGK_COHORT_COLUMNS` (plus ``time_source`` when the actions carry it).

    The retention cohort builder gives the rows and its columns (one source of the pressure for both the retention
    trainer and the four scripts); ``frame_present`` marks a row linked to a frame; ``player_key`` is `_player_key`;
    ``xg``, ``xg_source`` and ``xg_n_masked_positions`` come from `silly_kicks.xg.add_xg` with ``model`` (the frames
    are passed for the shot-context variant only)."""
    from scripts._retention_cohort import build_retention_cohort
    from silly_kicks.xg import add_xg

    cohort = build_retention_cohort(actions, frames, provider=provider, with_frame_present=True)
    cohort = cohort.rename(columns={"pressure": "pressure_on_actor__bekkers_pi"})
    cohort["player_key"] = pd.Series(_player_key(cohort, actions, frames), index=cohort.index, dtype=object)
    shot_frames = frames if model.variant == "shot_context" else None
    scored = add_xg(actions, shot_frames, model=model, home_team_id=home_team_id).set_index("action_id")
    for col in ("xg", "xg_source", "xg_n_masked_positions"):
        values = scored[col].reindex(cohort["action_id"].to_numpy())
        cohort[col] = values.to_numpy() if col == "xg" else values.array
    keep = list(XTGK_COHORT_COLUMNS) + (["time_source"] if "time_source" in cohort.columns else [])
    return cohort[keep].reset_index(drop=True)


def shot_counts(cohort: pd.DataFrame) -> dict:
    """The shots of the cohort, the shots without an xG, and the shots per ``xg_source`` (spec 5.6: each of the four
    scripts writes these into its provenance block)."""
    from silly_kicks.spadl import config as spadlconfig

    shot_ids = [spadlconfig.actiontype_id[n] for n in ("shot", "shot_freekick", "shot_penalty")]
    shots = cohort[cohort["type_id"].isin(shot_ids).to_numpy()]
    sources = shots["xg_source"].dropna().astype(str)
    return {
        "n_shots": len(shots),
        "n_shots_without_xg": int(shots["xg"].isna().sum()),
        "xg_source": {k: int(v) for k, v in sorted(sources.value_counts().items())},
    }


# ---------------------------------------------------------------------------------------------- the readers of a run
def _read_files(local: Mapping[str, Path]) -> tuple[pd.DataFrame, dict]:
    from scripts._driver_sources import read_dataset_parquet

    manifest = json.loads(Path(local["manifest.json"]).read_text(encoding="utf-8"))
    return read_dataset_parquet(local["cohort.parquet"]), manifest


def read_cohort_run(*, provider: str | None = None) -> tuple[pd.DataFrame, dict]:
    """The cohort table and its manifest of the job's ONE declared cohort run (`declared_run_files`): what each of
    the four xT-GK entry points reads. With ``provider`` (a per-provider job), a run whose manifest names another
    provider is refused: one run key holds both providers' cohorts, so the declaration alone cannot tell them apart."""
    from scripts._driver_sources import declared_run_files

    try:
        local = declared_run_files(COHORT_FILES, producer="build_xtgk_cohort")
    except ValueError as exc:
        raise ValueError(f"the job must declare ONE build_xtgk_cohort run: {exc}") from exc
    cohort, manifest = _read_files(local)
    if provider is not None and manifest["provider"] != provider:
        raise ValueError(
            f"the declared cohort run is of provider {manifest['provider']!r}; this job reads {provider!r}"
        )
    return cohort, manifest


def read_cohort_runs() -> dict[str, tuple[pd.DataFrame, dict]]:
    """``{provider: (cohort, manifest)}`` of the job's declared cohort runs, one run per provider (the gate reads two
    cohorts). A run is one run key and one folder; each must declare exactly :data:`COHORT_FILES`; a second run of
    one provider is refused."""
    from scripts._driver_sources import declared_campaign_inputs, read_campaign_artifact

    # one run = one run key AND one folder: a per-provider driver run twice in a campaign shares its run key (job and
    # tier), and each run writes its own stage folder (as `declared_run_files` reads a run)
    by_run: dict[tuple[str, str], dict[str, dict]] = {}
    for d in declared_campaign_inputs():
        path = PurePosixPath(d["path"])
        by_run.setdefault((d["run_key"], str(path.parent)), {})[path.name] = d
    out: dict[str, tuple[pd.DataFrame, dict]] = {}
    for (run_key, folder), files in sorted(by_run.items()):
        if set(files) != set(COHORT_FILES):
            raise ValueError(
                f"cohort run {run_key}/{folder} declares {sorted(files)}, not exactly {list(COHORT_FILES)}"
            )
        local = {n: read_campaign_artifact(run_key, d["path"], sha256=d["sha256"]) for n, d in files.items()}
        cohort, manifest = _read_files(local)
        provider = manifest["provider"]
        if provider in out:
            raise ValueError(f"two declared cohort runs of provider {provider!r}; declare one run per provider")
        out[provider] = (cohort, manifest)
    return out


def xg_provenance(manifest: Mapping) -> dict:
    """The provenance block each xT-GK output writes (spec 5.6, item 1): the xG variant, the model's run key and
    artifact checksums, the open-data identity of its fit, the shots, the shots without an xG and the share of the
    shots per ``xg_source``."""
    shots = manifest["shots"]
    n = shots["n_shots"]
    return {
        "xg_variant": manifest["variant"],
        "xg_model_run_key": manifest["xg_model"]["run_key"],
        "xg_model_sha256": dict(manifest["xg_model"]["sha256"]),
        "xg_fit_data": manifest["xg_model"].get("fit_data"),
        "n_shots": n,
        "n_shots_without_xg": shots["n_shots_without_xg"],
        "xg_source_share": {k: (v / n if n else 0.0) for k, v in sorted(shots["xg_source"].items())},
    }


# ---------------------------------------------------------------------------------------------- pipeline
_PARAMS = (
    Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
    Param("provider", str, required=True, help="the one provider whose matches form the cohort"),
    Param("variant", str, "geometric", choices=_XG_VARIANTS, help="the xG variant of the declared train_xg run"),
)


def _model_work(key, ctx) -> dict:
    art = resolve_xg_artifact(ctx.params["variant"])
    return {k: v for k, v in art.items() if k != "model_dir"}  # the local path is per machine: never in a result


def _refs(ctx):
    from scripts._driver_sources import staged_source

    refs = staged_source(ctx.data_root, ctx.params["dataset"], providers=[ctx.params["provider"]])[0]
    check_units([r.stem for r in refs], tracking_units=ctx.upstream("model")["tracking_units"])
    return refs


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref)


def _cohort_work(item, ctx) -> pd.DataFrame:
    from silly_kicks.xg import XGModel

    model = XGModel.load(resolve_xg_artifact(ctx.params["variant"])["model_dir"])
    return cohort_unit(item.actions, item.frames, provider=item.provider, home_team_id=item.home_team_id, model=model)


def _cohort_reduce(results: Mapping[str, pd.DataFrame], ctx) -> pd.DataFrame:
    from scripts._stages import combine_frames

    return combine_frames([results[k] for k in sorted(results)], ids=("game_id", "team_id", "player_id"))


def _report_work(key, ctx) -> FileSet:
    cohort = ctx.upstream("cohort")
    model = ctx.upstream("model")
    buf = io.BytesIO()
    cohort.to_parquet(buf, index=False)
    manifest = {
        "provider": ctx.params["provider"],
        "variant": ctx.params["variant"],
        "xg_model": {"run_key": model["run_key"], "sha256": model["sha256"], "fit_data": model["fit_data"]},
        "n_matches": int(cohort["game_id"].nunique()) if len(cohort) else 0,
        "n_rows": len(cohort),
        "shots": shot_counts(cohort),
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
    }
    body = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return FileSet({"cohort.parquet": buf.getvalue(), "manifest.json": body})


PIPELINE = Pipeline(
    name="xtgk_cohort",
    module="scripts.build_xtgk_cohort",
    params=_PARAMS,
    stages=(
        Stage(
            name="model",
            units=lambda ctx: ["only"],
            work=_model_work,
            reduce=lambda r, ctx: r["only"],
            params=("variant",),
        ),
        ItemStage(
            name="cohort",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_cohort_work,
            needs=("model",),
            reduce=_cohort_reduce,
            params=("provider", "variant"),
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report_work,
            needs=("model", "cohort"),
            reduce=lambda r, ctx: r["only"],
            params=("provider", "variant"),
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
