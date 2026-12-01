"""Validate the licensed StatsBomb 360 corpus through the library (SB360 enablement cycle).

For each SB360 match this measures THREE segregated things (round-4 review), kept apart on purpose:

1. **Battery population -- VERDICTS/coverage, never synthetic values.** ``run_add_star_battery``
   runs every registered ``add_*`` with the shared exercise adapters (synthetic xt/xg, and a fixed
   half-pitch for ``add_visible_area_coverage``), so its per-column NUMBERS are synthetic-input
   hybrids. Only the structural fact is recorded: did the aggregator RUN, and what fraction of each
   emitted column is populated on real freeze-frames. A ``~0.5`` half-pitch fraction reported as a
   corpus number would be the ADR-042 coverage-denominator-as-signal trap.
2. **Count-feature companions -- REAL visible_area.** ``add_action_context(..., visible_area=<real>)``
   gives the three count features' ``observed_source``/``observed_fraction`` distributions.
3. **Pitch coverage -- REAL visible_area, explicit and segregated.**
   ``add_visible_area_coverage(..., visible_area=<real>)`` gives the real observed-pitch-fraction
   distribution -- the honest counterpart to (1), which neither (1) nor (2) measures.

Plus frame-existence coverage per GK-domain action type and the roster keeper-resolution rate.

Licensed data is NEVER committed (ADR-009:11; ADR-038 fail-closed default): the per-match units live in the job's
store; only the reconciled aggregate (``coverage.parquet``) and its manifest are the output. An ADR-128 pipeline
(refit 4.144.0, the HF move) over the staged SB360 corpus (resumable units; ``require_clean_tree`` in the uniform
CLI before any corpus work; ``run_commit``/``run_tree_dirty`` stamped into the manifest). Usage:
  python -m scripts.validate_sb360_licensed_corpus --dataset sb360_corpus --run-all \
      --out docs/research/sb360_licensed_coverage
"""

from __future__ import annotations

import functools
import io
import json
from typing import TYPE_CHECKING

from scripts._sb_battery import run_add_star_battery
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

if TYPE_CHECKING:
    import pandas as pd

#: SPADL type names where the DEFENDING keeper is the metric's subject (matches build_sb360_coverage).
_GK_DOMAIN_TYPES = ("shot", "shot_penalty", "shot_freekick", "cross", "goalkick", "keeper_save")

_COMPANION_FEATURES = ("nearest_defender_distance", "receiver_zone_density", "defenders_in_triangle_to_goal")

#: The tidy shard schema and its generation token, pinned TOGETHER (4.77.1): the ``for_each``
#: fingerprint digests ``token_inputs`` only, so changing the emitted columns while leaving the token
#: resolves to the SAME generation directory and silently combines the old schema. A run-time check
#: in ``measure_match`` fails at the first shard if the two drift.
_SHARD_SCHEMA_VERSION = "sb360-licensed-1"
_EMITTED_SHARD_COLUMNS = ("match_id", "kind", "subject", "metric", "value", "denominator", "detail")


@functools.cache
def _type_id_to_name() -> dict[int, str]:
    import silly_kicks.spadl as spadl

    df = spadl.actiontypes_df()
    return {int(i): str(n) for i, n in zip(df["type_id"], df["type_name"], strict=True)}


def _row(match_id, kind, subject, metric, value, denominator=float("nan"), detail=None) -> dict:
    return {
        "match_id": str(match_id),
        "kind": kind,
        "subject": subject,
        "metric": metric,
        "value": None if value is None else float(value),
        "denominator": float(denominator) if denominator is not None else float("nan"),
        "detail": detail,
    }


def measure_match(item) -> pd.DataFrame:
    """One SB360 match -> a tidy long-form coverage/verdict table (one metric per row)."""
    import pandas as pd

    from silly_kicks.id_compat import canonical_id
    from silly_kicks.tracking import (
        REGION_OBSERVATION_SOURCE_VALUES,
        VISIBLE_AREA_SOURCE_VALUES,
        add_visible_area_coverage,
        link_actions_to_frames,
    )
    from silly_kicks.tracking.features import add_action_context

    match_id, actions, frames, visible_area, home = item
    if not isinstance(visible_area, pd.DataFrame):  # narrows for the type checker; always true for statsbomb
        raise TypeError("a statsbomb match must carry a visible_area DataFrame")
    n = len(actions)
    rows: list[dict] = []

    # Pre-link ONCE and thread `links` to every consumer (the AGENTS.md pre-linking pattern). Without
    # it the battery runs with links=None, so a links-dependent aggregator (add_sync_score) can't run
    # and is recorded as `raises` -- a HARNESS artifact, not a library refusal (the ADR-053 mis-call
    # class). `on_low_coverage="ignore"`: freeze-frame link rate is legitimately partial, not an error.
    links = link_actions_to_frames(actions, frames, on_low_coverage="ignore")[0]

    # --- 1. Frame-existence coverage per GK-domain action type -------------------------------
    has_frame = (
        {canonical_id(a) for a in visible_area["action_id"]}
        if visible_area is not None and len(visible_area)
        else set()
    )
    type_name = actions["type_id"].map(_type_id_to_name())
    action_has_frame = actions["action_id"].map(lambda a: canonical_id(a) in has_frame)
    rows.append(_row(match_id, "frame_coverage", "all", "frame_existence_rate", action_has_frame.mean(), n))
    for atype in _GK_DOMAIN_TYPES:
        mask = type_name == atype
        k = int(mask.sum())
        if k:
            rows.append(
                _row(match_id, "frame_coverage", atype, "frame_existence_rate", action_has_frame[mask].mean(), k)
            )

    # --- 2. Battery population: VERDICTS/coverage, never synthetic values ---------------------
    battery = run_add_star_battery(actions, frames, links=links, home_team_id=home)
    for name, result in battery.items():
        if isinstance(result, str):  # a real-data refusal is a recorded result, not a crash
            rows.append(_row(match_id, "battery_raises", name, "raised", 1.0, detail=result))
            continue
        for col in result.columns:
            non_nan = float(result[col].notna().mean()) if len(result) else float("nan")
            rows.append(_row(match_id, "battery_column", f"{name}.{col}", "non_nan_fraction", non_nan, len(result)))

    # --- 3. Count-feature companions under the REAL visible_area ------------------------------
    ctx = add_action_context(actions, frames, links=links, visible_area=visible_area)
    for feat in _COMPANION_FEATURES:
        src_col, frac_col = f"{feat}_observed_source", f"{feat}_observed_fraction"
        counts = ctx[src_col].value_counts()
        for token in (*REGION_OBSERVATION_SOURCE_VALUES, "unlinked"):
            rows.append(_row(match_id, "companion_source", f"{feat}.{token}", "count", int(counts.get(token, 0)), n))
        observed = ctx.loc[ctx[src_col] == "observed", frac_col]
        rows.append(
            _row(
                match_id,
                "companion_fraction",
                feat,
                "mean_observed_fraction",
                float(observed.mean()) if len(observed) else float("nan"),
                len(observed),
            )
        )

    # --- 4. Pitch-level coverage under the REAL visible_area (explicit, segregated) -----------
    cov = add_visible_area_coverage(actions, visible_area=visible_area, links=links)
    obs = cov.loc[cov["visible_area_source"] == "observed", "visible_area_fraction"]
    rows.append(
        _row(
            match_id,
            "pitch_coverage",
            "observed_pitch_fraction",
            "mean",
            float(obs.mean()) if len(obs) else float("nan"),
            len(obs),
        )
    )
    src_counts = cov["visible_area_source"].value_counts()
    for token in VISIBLE_AREA_SOURCE_VALUES:
        rows.append(_row(match_id, "pitch_coverage_source", token, "count", int(src_counts.get(token, 0)), n))

    # --- 5. Roster keeper-resolution rate ----------------------------------------------------
    resolved = float(actions["player_name"].notna().mean()) if "player_name" in actions.columns else 0.0
    rows.append(_row(match_id, "roster", "player_identity", "resolution_rate", resolved, n))

    frame = pd.DataFrame(rows)
    # 4.77.1: check the keys the rows ACTUALLY carry against the declaration -- never build with
    # `columns=_EMITTED_SHARD_COLUMNS`, which SELECTS to it (a dropped key vanishes, a missing one
    # arrives as NaN, and the guard certifies both). A raise, not an assert: this fires at the first
    # shard and must survive `python -O`, which strips asserts (the ADR-037 CompetitionMismatchError rule).
    if set(frame.columns) != set(_EMITTED_SHARD_COLUMNS):
        raise RuntimeError(
            f"shard schema drift: {set(frame.columns) ^ set(_EMITTED_SHARD_COLUMNS)}; bump _SHARD_SCHEMA_VERSION"
        )
    return frame[list(_EMITTED_SHARD_COLUMNS)]


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _pin(params) -> list[str] | None:
    """The ``--match-ids-json`` slice (a JSON list of match ids; None: every staged match)."""
    import pathlib

    pin = params["match_ids_json"]
    return [str(m) for m in json.loads(pathlib.Path(pin).read_text(encoding="utf-8"))] if pin else None


def _refs(ctx):
    from scripts._driver_sources import staged_source

    pin = _pin(ctx.params)
    return staged_source(
        ctx.data_root, ctx.params["dataset"], providers=["statsbomb"], match_ids={"statsbomb": pin} if pin else None
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    lm = staged_load(ctx.data_root, ctx.params["dataset"], ref)
    return (lm.match_id, lm.actions, lm.frames, lm.visible_area, lm.home_team_id)


def _reduce(results, ctx):
    import pandas as pd

    parts = [results[k] for k in sorted(results) if results[k] is not None and len(results[k])]  # sorted-key reduce
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))


def _report(key, ctx) -> FileSet:
    from scripts._partition import pipeline_manifest_fields

    # The CANONICAL research-artifact provenance (ADR-037/ADR-056): `run_commit` + `run_tree_dirty` (+
    # `run_tree_state`) -- the `test_artifact_provenance_output` gate reads them by name.
    manifest = {
        **pipeline_manifest_fields(ctx, "matches"),
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
    }
    files = {f"manifest_{ctx.params['tag']}.json": json.dumps(manifest, indent=2).encode()}
    combined = ctx.upstream("matches")
    if len(combined):  # as before the move (`reconcile`): a corpus that measured nothing writes no table
        buf = io.BytesIO()
        combined.to_parquet(buf, index=False)
        files["coverage.parquet"] = buf.getvalue()
    return FileSet(files)


PIPELINE = Pipeline(
    name="validate_sb360_licensed_corpus",
    module="scripts.validate_sb360_licensed_corpus",
    params=(
        Param("dataset", str, required=True, help="the staged SB360 corpus (scripts/hf_jobs/datasets.toml)"),
        Param("match_ids_json", str, None, help="JSON list of match ids to slice"),
        Param("tag", str, "all", help="the manifest's name tag (manifest_<tag>.json)"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=lambda item, ctx: measure_match(item),
            reduce=_reduce,
            # The slice joins the token (the stage's reduce, the coverage table, is reused whenever it matches); the
            # shard schema moves with `_EMITTED_SHARD_COLUMNS` (the 4.77.1 stale-shard rule).
            params=("match_ids_json",),
            declare=lambda params: {
                "schema": _SHARD_SCHEMA_VERSION,
                "match_ids": sorted(_pin(params) or []),
            },
            uses_dataset=True,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            params=("match_ids_json", "tag"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
