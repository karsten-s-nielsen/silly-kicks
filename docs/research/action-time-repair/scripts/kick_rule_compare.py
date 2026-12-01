"""The library kick rule against the measured rule (spec r15 section 4.4), on the Gradient Sports corners of a stage.

The library rule (`silly_kicks.tracking._action_time._find_kick`, corner, paired: ``first_run_rule=False``, on the
library's own detected ball frames of the period, `_ball_by_period`) against the measured rule of
`corner_kick_check.rest_release` (every ball frame), each in the bracket [t - 2 s, t + 4 s] around the provider corner
time t. Reported: the corners; the share each rule finds a kick; the agreement where both find one (|dt| <= 0.1 s,
<= 0.5 s); each rule's accuracy against the provider time (|kick - t| <= 0.5 s) and its median offset.

Input: the stage (``--dataset``; its Gradient Sports matches). Output: ``kick_rule_compare.out`` and
``kick_rule_compare.json``.

    python -m docs.research.action-time-repair.scripts.kick_rule_compare --dataset <stage> --run-all --out <dir>
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import concat_rows, report, stage_refs
from .corner_kick_check import rest_release
from .elastic_check import load_stage_unit

_CORNER_IDS = (5, 6)


def match_rows(actions: pd.DataFrame, frames: pd.DataFrame, name: str) -> pd.DataFrame:
    """One row per corner of a match: the provider time ``t``, the measured rule's ``t_script``, the library's
    ``t_lib``."""
    from silly_kicks.tracking._action_time import _ball_by_period, _find_kick

    c = actions[actions["type_id"].isin(_CORNER_IDS)]
    ball = frames[frames["is_ball"].astype(bool)].sort_values(["period_id", "time_seconds"])
    lib_ball = {period: arrays for (_game, period), arrays in _ball_by_period(frames).items()}
    out = []
    for r in c.itertuples(index=False):
        per, t = int(r.period_id), float(r.time_seconds)
        bp = ball[ball["period_id"] == per]
        bt, bx, by = bp["time_seconds"].to_numpy(float), bp["x"].to_numpy(float), bp["y"].to_numpy(float)
        fps = 1.0 / float(np.median(np.diff(bt))) if len(bt) > 1 else 25.0
        lo, hi = t - 2.0, t + 4.0
        t_script, _ = rest_release(bt, bx, by, np.ones(len(bt), dtype=bool), lo, hi, fps)
        k = (
            _find_kick(lib_ball[per], lo, hi, "corner", first_run_rule=False, follower_cannot_rest=True)
            if (per in lib_ball)
            else None
        )
        out.append({"match": name, "t": t, "t_script": t_script, "t_lib": np.nan if k is None else k[0]})
    return pd.DataFrame(out, columns=["match", "t", "t_script", "t_lib"]).astype({"match": "string"})


def summarize(d: pd.DataFrame, n_matches: int) -> tuple[list[str], dict]:
    fs, fl = d["t_script"].notna(), d["t_lib"].notna()
    both = d[fs & fl]
    dt = (both["t_lib"] - both["t_script"]).abs()

    def mean(s) -> float:
        return float(s.mean()) if len(s) else float("nan")

    values = {
        "gs_matches": int(n_matches),
        "corners": len(d),
        "found_script": int(fs.sum()),
        "found_library": int(fl.sum()),
        "found_both": len(both),
        "script_only": int((fs & ~fl).sum()),
        "library_only": int((~fs & fl).sum()),
        "agree_0_1s": mean(dt <= 0.1),
        "agree_0_5s": mean(dt <= 0.5),
        "median_abs_dt": float(dt.median()) if len(dt) else float("nan"),
    }
    lines = [
        f"GS matches {n_matches}, corners {len(d)}",
        f"found: script {mean(fs):.3f} ({values['found_script']}), library {mean(fl):.3f} ({values['found_library']}), "
        f"both {len(both)}, script only {values['script_only']}, library only {values['library_only']}",
        f"agreement where both: |dt|<=0.1 s {values['agree_0_1s']:.3f}, <=0.5 s {values['agree_0_5s']:.3f}, "
        f"median |dt| {values['median_abs_dt']:.3f} s",
    ]
    for col, nm in (("t_script", "script"), ("t_lib", "library")):
        off = (d[col] - d["t"]).dropna()
        v = {
            "within": mean(off.abs() <= 0.5),
            "n": len(off),
            "median": float(off.median()) if len(off) else float("nan"),
            "off": mean(off.abs() > 0.5),
        }
        values[f"{nm}_vs_provider"] = v
        lines.append(
            f"{nm:8s} vs provider time: within 0.5 s {v['within']:.3f} of {v['n']}, median {v['median']:+.2f} s, more "
            f"than 0.5 s off {v['off']:.3f}"
        )
    return lines, values


def _report(key, ctx):
    lines, values = summarize(ctx.upstream("matches"), ctx.summary("matches")["n_units"])
    return report("kick_rule_compare", lines, values)


PIPELINE = Pipeline(
    name="kick_rule_compare",
    module="docs.research.action-time-repair.scripts.kick_rule_compare",
    params=(Param("dataset", str, required=True, help="the stage (scripts/hf_jobs/datasets.toml)"),),
    stages=(
        ItemStage(
            name="matches",
            refs=lambda ctx: stage_refs(ctx, providers=("gradientsports",)),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: (load_stage_unit(ref, ctx), ref.stem),
            work=lambda item, ctx: match_rows(item[0][1], item[0][0], f"{item[1]}.parquet"),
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
