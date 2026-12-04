"""The idsse penalties of the staged matches (spec r15 section 4.16): their ``shot_penalty`` rows, and the goal rows
by the shared goal rule (`goal_mask` or `owngoal_mask`) per match.

The actions are the events-only build of each idsse match (the ``events_corpus`` dataset holds them); the raw events
XML names the penalty shooters (``Penalty > ShotAtGoal``, attribute ``Player``), printed beside each penalty row.

Input: the ``events_corpus`` dataset (``--dataset``; its idsse matches) and the ``raw_provider`` dataset
(``--probe-dataset``; the idsse events XML of the same match, read as an extra dataset of its unit). Output:
``idsse_penalty_rows_check.out`` and ``idsse_penalty_rows_check.json``.

    python -m docs.research.action-time-repair.scripts.idsse_penalty_rows_check --dataset events_corpus \\
        --probe-dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pandas as pd

from scripts._stages import ItemStage, Param, Pipeline, Stage, main

from ._common import dataset_path, raw_file, raw_index, report, stage_refs


def raw_shooters(events_xml: bytes) -> list[str]:
    """The ``Player`` of every ``ShotAtGoal`` under a ``Penalty`` of a DFL events XML."""
    # The provider's own DFL file from the private raw dataset, parsed as the library's DFL parser parses it
    # (silly_kicks/providers/sportec/parse.py).
    root = ET.fromstring(events_xml)  # noqa: S314  # nosemgrep: use-defused-xml-parse
    return [s.get("Player") for p in root.iter("Penalty") for s in p.findall("ShotAtGoal")]


def match_lines(match: str, actions: pd.DataFrame, shooters: list[str]) -> tuple[list[str], int]:
    """The printed lines of one match and its goal-row count."""
    from silly_kicks.spadl import config as c
    from silly_kicks.spadl._goals import goal_mask, owngoal_mask

    pen = actions[actions["type_id"] == c.actiontype_id["shot_penalty"]]
    n_goal = int((goal_mask(actions) | owngoal_mask(actions)).sum())
    lines = [
        f"{match} shot_penalty {c.results[int(r['result_id'])]} {r['player_id']} {r['team_id']} {r['time_seconds']} "
        f"{r['time_source']} raw_shooters {shooters}"
        for r in pen.to_dict("records")
    ]
    if len(pen) == 0:
        lines.append(f"{match} no shot_penalty; raw Penalty>ShotAtGoal shooters: {shooters}")
    lines.append(f"{match} goal rows (the shared goal rule): {n_goal}")
    return lines, n_goal


def _work(ref, ctx) -> pd.DataFrame:
    import json

    from scripts._driver_sources import read_dataset_bytes, read_dataset_parquet

    actions = read_dataset_parquet(dataset_path(ctx, ref.files[0], param="dataset"))
    raw = raw_index(ctx, param="probe_dataset", provider="idsse").get(ref.game)
    path = raw_file(ctx, raw, "_events.xml", param="probe_dataset") if raw is not None else None
    if path is None:
        raise ValueError(f"{ref.stem}: the raw dataset has no idsse events XML for this match")
    lines, n_goal = match_lines(ref.game, actions, raw_shooters(read_dataset_bytes(path)))
    n_pen = int((actions["type_id"] == _penalty_id()).sum())
    return pd.DataFrame([{"match": ref.game, "lines": json.dumps(lines), "goal_rows": n_goal, "penalty_rows": n_pen}])


def _penalty_id() -> int:
    from silly_kicks.spadl import config as c

    return c.actiontype_id["shot_penalty"]


def _report(key, ctx):
    import json

    rows = ctx.upstream("matches").sort_values("match")
    lines = [line for s in rows["lines"] for line in json.loads(s)]
    total = int(rows["goal_rows"].sum())
    lines.append(f"TOTAL goal rows (the shared goal rule, idsse stage, events-only): {total}")
    values = {
        "goal_rows_by_match": {str(m): int(n) for m, n in zip(rows["match"], rows["goal_rows"], strict=True)},
        "total_goal_rows": total,
        "penalty_rows": int(rows["penalty_rows"].sum()),
    }
    return report("idsse_penalty_rows_check", lines, values)


PIPELINE = Pipeline(
    name="idsse_penalty_rows_check",
    module="docs.research.action-time-repair.scripts.idsse_penalty_rows_check",
    params=(
        Param("dataset", str, required=True, help="the events_corpus dataset (the events-only actions)"),
        Param("probe_dataset", str, required=True, help="the raw_provider dataset (the idsse events XML)"),
    ),
    stages=(
        ItemStage(
            name="matches",
            refs=lambda ctx: stage_refs(ctx, providers=("idsse",)),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: ref,
            work=_work,
            reduce=lambda r, ctx: pd.concat([r[k] for k in sorted(r)], ignore_index=True) if r else pd.DataFrame(),
            uses_dataset=True,
            extra_datasets=("probe_dataset",),
        ),
        Stage(
            name="report", units=lambda ctx: ["only"], work=_report, needs=("matches",), reduce=lambda r, ctx: r["only"]
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
