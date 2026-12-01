"""Acceptance: the corner readers on the corners with no kick time (spec r15 sections 5.2 and 8), on a stage.

For each SkillCorner match of the stage: `identify_corners` -> `add_corner_windows` -> the run encoding (the bundled
`RunZoneModel`), the routine features (the bundled `CornerRoutineModel`), the chance quality, and the two corner
drivers' snapshot rows (`build_corner_routines._snapshot_rows`, `validate_corners._divergence_rows`). Counted over
the corners with no kick time: the non-missing run / routine / chance values and the snapshot rows (each must be 0;
the result is PASS when their sum is 0 and at least one corner has no kick time). Also counted: the corners with a
kick time and no ``corner_side``. Contacts are detected once per match and passed to every reader.

Input: the stage (``--dataset``; its SkillCorner matches). Output: ``acc_corner_windows.out`` and
``acc_corner_windows.json``.

    python -m docs.research.action-time-repair.scripts.acc_corner_windows --dataset <stage> --run-all --out <dir>
"""

from __future__ import annotations

import functools
import json
import types
import warnings

import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main
from silly_kicks.corners import (
    add_corner_windows,
    compute_corner_chance_quality,
    compute_corner_routine_features,
    identify_corners,
)
from silly_kicks.corners._encode import compute_corner_run_encoding

from ._common import concat_rows, report, stage_refs
from .elastic_check import load_stage_unit

_KEYS = ("corners", "no_kick", "no_kick_direct", "run_vals", "routine_vals", "dom_not_minus1", "chance_vals",
         "snapshot_rows", "divergence_rows", "kick_no_side")  # fmt: skip
_MUST_BE_ZERO = ("run_vals", "routine_vals", "dom_not_minus1", "chance_vals", "snapshot_rows")


@functools.cache
def bundled_models():
    """The bundled run-zone and routine models of the library that runs."""
    import pathlib

    import silly_kicks.corners
    from silly_kicks.corners._routines import CornerRoutineModel
    from silly_kicks.corners._zones import RunZoneModel

    root = pathlib.Path(silly_kicks.corners.__file__).parent
    return RunZoneModel.load(root / "_run_zone_weights" / "default"), CornerRoutineModel.load(
        root / "_routine_weights" / "default"
    )


def match_counts(frames: pd.DataFrame, actions: pd.DataFrame) -> dict[str, int]:
    """The counts of one SkillCorner match."""
    from scripts.build_corner_routines import _snapshot_rows
    from scripts.validate_corners import _divergence_rows, dominant_routine
    from silly_kicks.tracking import _ball_contact

    zone, routine = bundled_models()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        corners = identify_corners(actions, provider="skillcorner")
        contacts = _ball_contact.detect_ball_contacts(frames)
        windowed = add_corner_windows(corners, frames, contacts)
        no_kick = windowed["t_kick"].isna().to_numpy()
        enc = compute_corner_run_encoding(windowed, frames, model=zone)
        feats = compute_corner_routine_features(enc, model=routine)
        run_cols = [c for c in enc.columns if c.startswith("run_")]
        feat_cols = [c for c in feats.columns if c.startswith("routine_feat_")]
        dom = dominant_routine(feats[feat_cols].to_numpy(dtype=float))
        quality = compute_corner_chance_quality(windowed, actions)
        ids_no_kick = set(windowed.loc[no_kick, "corner_id"].astype(int))
        item = types.SimpleNamespace(actions=actions, frames=frames, provider="skillcorner")
        snaps = _snapshot_rows(item, contacts=contacts)
        div = _divergence_rows(item, zone, contacts=contacts)
    return {
        "corners": len(windowed),
        "no_kick": int(no_kick.sum()),
        "no_kick_direct": int((no_kick & (windowed["corner_kind"].astype(str) == "direct").to_numpy()).sum()),
        "run_vals": int(enc.loc[enc["corner_id"].isin(ids_no_kick), run_cols].notna().to_numpy().sum()),
        "routine_vals": int(feats.loc[feats["corner_id"].isin(ids_no_kick), feat_cols].notna().to_numpy().sum()),
        "dom_not_minus1": int((dom[feats["corner_id"].isin(ids_no_kick).to_numpy()] != -1).sum()),
        "chance_vals": int(
            quality.loc[quality["corner_id"].isin(ids_no_kick), ["n_shots", "n_goals"]].notna().to_numpy().sum()
        ),
        "snapshot_rows": int(snaps["corner_id"].isin(ids_no_kick).sum()) if len(snaps) else 0,
        "divergence_rows": len(div),  # the divergence leg is idsse-only by design; reported for completeness
        "kick_no_side": int((~no_kick & windowed["corner_side"].isna().to_numpy()).sum()),
    }


def summarize(rows: pd.DataFrame) -> tuple[list[str], dict]:
    lines, per_match = [], {}
    for r in rows.sort_values("match").itertuples(index=False):
        m = {k: int(getattr(r, k)) for k in _KEYS}
        per_match[r.match] = m
        lines.append(f"MATCH {r.match} {json.dumps(m)}")
    total = {k: int(rows[k].sum()) if len(rows) else 0 for k in _KEYS}
    bad = sum(total[k] for k in _MUST_BE_ZERO)
    result = "PASS" if bad == 0 and total["no_kick"] > 0 else "STOP"
    lines += [f"TOTAL {json.dumps(total)}", f"RESULT {result} (non-missing values / rows on no-kick corners: {bad} )"]
    return lines, {"matches": per_match, "total": total, "bad": bad, "result": result}


def _work(item, ctx) -> pd.DataFrame:
    (frames, actions), stem = item
    return pd.DataFrame([{"match": f"{stem}.parquet", **match_counts(frames, actions)}])


def _report(key, ctx):
    lines, values = summarize(ctx.upstream("matches"))
    return report("acc_corner_windows", lines, values)


PIPELINE = Pipeline(
    name="acc_corner_windows",
    module="docs.research.action-time-repair.scripts.acc_corner_windows",
    params=(Param("dataset", str, required=True, help="the stage (scripts/hf_jobs/datasets.toml)"),),
    stages=(
        ItemStage(
            name="matches",
            refs=lambda ctx: stage_refs(ctx, providers=("skillcorner",)),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (load_stage_unit(ref, ctx), ref.stem),
            work=_work,
            reduce=concat_rows,
            uses_dataset=True,
        ),
        Stage(
            name="report", units=lambda ctx: ["only"], work=_report, needs=("matches",), reduce=lambda r, ctx: r["only"]
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
