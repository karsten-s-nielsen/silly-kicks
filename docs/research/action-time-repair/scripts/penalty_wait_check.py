"""The wait before a SkillCorner penalty kick (spec r15 section 4.17): from the previous possession's end to the kick,
read from the table that `sc_penalty_check` writes (column ``wait_s``; the rows with a kick found).

Input: the ``sc_penalty_check.parquet`` of a finished `sc_penalty_check` run, declared by the job as a campaign input
(``[[jobs.campaign_inputs]]``: bucket, run key, path, sha256) and read under the dataset read gate with its sha256
checked. Output: ``penalty_wait_check.out`` and ``penalty_wait_check.json``.

    python -m docs.research.action-time-repair.scripts.penalty_wait_check --run-all --out <dir>
"""

from __future__ import annotations

import pandas as pd

from scripts._stages import Pipeline, Stage, main

from ._common import report

_TABLE = "sc_penalty_check.parquet"


def declared_table(inputs) -> dict:
    """The one declared campaign input that is a `sc_penalty_check` table; anything else refuses by name."""
    hits = [d for d in inputs if str(d["path"]).endswith(_TABLE)]
    if len(hits) != 1:
        raise ValueError(f"the job declares {len(hits)} campaign inputs named {_TABLE}; it must declare exactly one")
    return hits[0]


def summarize(table: pd.DataFrame) -> tuple[list[str], dict]:
    found = table[table["found"].fillna(False).astype(bool)]
    w = found["wait_s"].astype(float)
    stats = [round(float(v), 1) for v in (w.min(), w.quantile(0.1), w.median(), w.max())] if len(w) else []
    lines = [
        f"penalties with a kick found: {len(found)}",
        "wait_s min / q10 / median / max: " + " ".join(str(v) for v in stats),
        "DONE",
    ]
    return lines, {"n_found": len(found), "wait_s_min_q10_median_max": stats}


def _report(key, ctx):
    from scripts._driver_sources import declared_campaign_inputs, read_campaign_artifact

    d = declared_table(declared_campaign_inputs())
    table = pd.read_parquet(read_campaign_artifact(d["run_key"], d["path"], sha256=d["sha256"]))
    lines, values = summarize(table)
    return report("penalty_wait_check", lines, values)


PIPELINE = Pipeline(
    name="penalty_wait_check",
    module="docs.research.action-time-repair.scripts.penalty_wait_check",
    params=(),
    stages=(Stage(name="report", units=lambda ctx: ["only"], work=_report, reduce=lambda r, ctx: r["only"]),),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
