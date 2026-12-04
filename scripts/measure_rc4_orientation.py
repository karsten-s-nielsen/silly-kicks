"""Measure BOTH sides of the ADR-051 RC4 claim: does the pining loader ship ORIENTED frames?

Produces `docs/research/adr028_rc4_orientation/{prefix,postfix}_measurement.json`. Committed because
an artifact nobody can re-run is an artifact nobody can check -- the first version of this
measurement was an ad-hoc pass, and it shipped a `tracking_limit=3000` cap that it recorded nowhere,
halving a published headline (spec 11.1 / the README beside the artifacts).

WHAT IT MEASURES. For one match per provider: what fraction of player rows carry
`team_attacking_direction`, and what fraction of actions `acting_team_attacks_rtl` flips. RC4 is the
defect where `build_skillcorner_frames` forced `output_convention="absolute_frame"`, leaving the
label NULL on every row so the ADR-028 re-projection silently no-opped.

IDSSE IS THE CONTROL and must come out byte-identical on both sides: `sportec.py` calls
`finalize_orientation` unconditionally, before its own convention branch, so its frames are labelled
regardless. A previous cycle "extended" RC4 to IDSSE on an assumed -- never measured -- premise; this
control is what refutes that, and it is why the script measures a provider it expects not to move.

RUNNING IT. An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged tracking corpus: one unit per
provider's first match, then the report (``<label>_measurement.json``). The **postfix** side is a plain run at a
commit that contains the fix:

    python -m scripts.measure_rc4_orientation --dataset tracking_corpus --label postfix --run-all \
        --out docs/research/adr028_rc4_orientation

The staged frames are the loader's output at staging time, so the measurement reads what the loader shipped then.
The **prefix** side measured the loader at a pre-fix commit (this script does not exist before 4.73.0, so it ran
from a copy in a worktree at the older commit, `--allow-dirty`, recording `run_tree_dirty: true` -- correct: the
code that ran is that commit PLUS an imported file). The two committed artifacts predate this script and were
produced from genuinely clean checkouts (`5a67212` and `4b15365`); see the README beside them.

`--tracking-limit` defaults to None -- FULL frames -- and is recorded in the artifact either way. Do not pass a
cap and then cite the numbers: a truncated frame set leaves `(game_id, period_id, team_id)` keys out of the
orientation lookup, and those actions default to no-flip SILENTLY, so every flip fraction it produces is a lower
bound. A capped run is refused unless `--allow-capped-overwrite`: its output lands where the cited artifacts live.
"""

from __future__ import annotations

import json
import warnings

import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

_PROVIDERS = ("skillcorner", "idsse")


def measure(loaded) -> dict:
    """One LOADED match's orientation state. Takes the `LoadedMatch`, never loads.

    The load happens outside `measure`, in the unit's load (ADR-052 D14; the staged corpus since refit 4.144.0): a
    load failure is a RECORDED unit failure that stops the report -- never a result, never a memoized error unit.
    `measure` used to load itself and catch `Exception`, which made the driver structurally unable to fail: a
    tokenless run wrote the error dict as a healthy shard, no failure was recorded, and the main published a
    non-measurement as the measurement -- into the home of the two cited artifacts. Keeping the load out of
    `measure` and `measure` pure is what makes a failure a failure again.
    """
    from silly_kicks.tracking import OrientationUnresolvedWarning
    from silly_kicks.tracking._action_orientation import acting_team_attacks_rtl

    match_id, actions, frames = loaded.match_id, loaded.actions, loaded.frames
    players = frames[~frames["is_ball"].astype(bool)]
    label = players["team_attacking_direction"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flip = acting_team_attacks_rtl(actions, frames)
    n_warn = sum(1 for w in caught if issubclass(w.category, OrientationUnresolvedWarning))

    return {
        "match_id": str(match_id),
        "n_frames": int(frames["frame_id"].nunique()),
        "player_rows": len(players),
        "unlabelled_fraction": float(label.isna().mean()),
        "distinct_labels": sorted(str(x) for x in label.dropna().unique()),
        "n_actions": len(actions),
        # The COUNT rides beside the fraction on purpose: it is what lets a later reader divide by 22
        # and notice a frame cap, which is how the first version's undisclosed cap was caught.
        "n_flip_true": int(flip.sum()),
        "flip_true_fraction": float(flip.mean()),
        "orientation_warnings": n_warn,
    }


def _row(result: dict, provider: str) -> pd.DataFrame:
    """A unit's ONE-ROW frame: the measurement (``distinct_labels`` json-encoded so the row stays scalar-valued and
    round-trips) and its provider -- the `work -> tidy frame` contract (ADR-052 D7: no per-item metadata rides
    outside the frame)."""
    row = {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in result.items()}
    row["provider"] = provider
    return pd.DataFrame([row])


def record_from_rows(table: pd.DataFrame, *, provenance: dict) -> dict:
    """The artifact: the provenance block, then one block per provider row. A provider with no row is refused --
    IDSSE is the CONTROL, so an artifact without it proves nothing about SkillCorner, and an artifact citing fewer
    providers than it set out to measure still READS as complete."""
    record: dict = {"_provenance": provenance}
    for frame_row in table.to_dict("records"):
        row = {str(k): v for k, v in frame_row.items()}
        provider = str(row.pop("provider"))
        record[provider] = {
            kk: (json.loads(vv) if kk == "distinct_labels" else vv) for kk, vv in row.items() if vv is not None
        }
    missing = sorted(set(_PROVIDERS) - set(record))
    if missing:
        raise RuntimeError(f"artifact is missing {missing}; without them it would read as complete")
    return record


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _refs(ctx):
    from scripts._driver_sources import staged_source

    # ONE match per provider: the key is (provider, match_id), so a reordered staging that changes the "first
    # match" for a provider lands a new unit instead of silently overwriting the old content under the same name.
    return staged_source(ctx.data_root, ctx.params["dataset"], providers=list(_PROVIDERS), max_per_provider=1)[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, tracking_limit=ctx.params["tracking_limit"])


def _work(item, ctx) -> pd.DataFrame:
    return _row(measure(item), str(item.provider))


def _reduce(results, ctx) -> pd.DataFrame:
    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["provider"])


def _declare(params) -> dict:
    """What determines a unit's CONTENT beyond its params: the measurement. It also refuses a CAPPED run unless
    `--allow-capped-overwrite`, at planning, BEFORE any corpus work (the stage token reads it): a refusal that
    arrives after the cost is a worse version of no refusal."""
    if params["tracking_limit"] is not None and not params["allow_capped_overwrite"]:
        raise SystemExit(
            f"refusing a CAPPED measurement (--tracking-limit {params['tracking_limit']}): a cap DEPRESSES "
            "flip_true_fraction, so these numbers would be lower bounds replacing full-frame ones where the cited "
            "artifacts live. Pass --allow-capped-overwrite if that is genuinely what you want."
        )
    return {"measurement": "rc4_orientation"}


def _report(key, ctx) -> FileSet:
    label, tracking_limit = ctx.params["label"], ctx.params["tracking_limit"]
    record = record_from_rows(
        ctx.upstream("matches"),
        provenance={
            "label": label,
            "run_commit": ctx.prov["commit"],
            "run_tree_dirty": ctx.prov["dirty"],
            "run_tree_state": ctx.prov.get("tree_state"),
            "tracking_limit": tracking_limit,
            "max_per_provider": 1,
        },
    )
    return FileSet({f"{label}_measurement.json": json.dumps(record, indent=2).encode("utf-8")})


PIPELINE = Pipeline(
    name="measure_rc4_orientation",
    module="scripts.measure_rc4_orientation",
    params=(
        Param("dataset", str, required=True, help="the staged tracking corpus (scripts/hf_jobs/datasets.toml)"),
        Param("label", str, required=True, choices=("prefix", "postfix"), help="which side of the fix this run is"),
        Param(
            "tracking_limit",
            int,
            None,
            help="frames per match; default None = FULL frames. A cap DEPRESSES flip_true_fraction and is "
            "recorded in the artifact -- do not cap and then cite the numbers.",
        ),
        Param(
            "allow_capped_overwrite",
            flag=True,
            help="permit a CAPPED run (refused by default: an undisclosed cap is the defect this driver was written "
            "after).",
        ),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            reduce=_reduce,
            # What determines a unit's CONTENT: the measurement, the frame cap and the label. The CODE -- this
            # driver's whole subject is that it differs between the two sides -- is in every stage token already
            # (the code identity), so two runs at different commits never share a generation.
            params=("label", "tracking_limit"),
            declare=_declare,
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            params=("label", "tracking_limit", "allow_capped_overwrite"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
