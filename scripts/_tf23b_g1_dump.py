"""TF-23b G1 dump: convert every staged raw GS + IDSSE match and keep its frames (ADR-035 ship gate).

Run once per library version (the commit of the run selects it: the 4.33.0 baseline vs the 4.34.0 tree). Then
`_tf23b_g1_compare.py` asserts byte-identity per match (strict dtypes) and reports the changed set (the enumerated
retrain scope). The conversion path is exactly production's: the loader's own `_build_match` provider dispatch
(`scripts/_raw_build.py`).

An ADR-128 pipeline (refit 4.144.0, the HF move) over the staged raw provider files (``raw_provider``): one unit
per match, its raw files read whole under the dataset read gate.

    python -m scripts._tf23b_g1_dump --dataset raw_provider --run-all --out <dir>

Each match's frames are the unit's RESULT in the run's store; they are not copied into the output (the frames of
the 71 matches are several GB). The output is ``dump.out`` (one line per match: OK, SKIP for a match without all
its raw files, ERROR for a conversion that raised) and ``dump.json``, which names each OK match's frames file in
the store with its sha256, its rows and its periods -- what the compare reads.

NOT committed long-term tooling -- a one-shot ship-gate harness; kept in scripts/ for reproducibility.
"""

from __future__ import annotations

import json

from scripts._raw_build import _build_match  # provider dispatch -> (actions, frames, home_team_id, ...)
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

_ROLES = {
    "idsse": ("events", "metadata", "tracking"),
    "gradientsports": ("events", "metadata", "roster", "tracking"),
}
#: The reason of a match that lacks one of its raw files (the SKIP line).
_MISSING = "missing cached artifact(s)"


def _providers(params) -> list[str]:
    providers = [p for p in str(params["providers"]).split(",") if p]
    unknown = [p for p in providers if p not in _ROLES]
    if unknown:
        raise SystemExit(f"--providers: no G1 dump for {unknown} (known: {sorted(_ROLES)})")
    return providers


def _refs(ctx):
    from scripts._driver_sources import staged_raw_refs

    refs = []
    for provider in _providers(ctx.params):
        refs += staged_raw_refs(ctx.data_root, ctx.params["dataset"], provider=provider, roles=_ROLES[provider])
    return refs


def _load(ref, ctx):
    """The match's build paths (local copies, each raw file read whole under the read gate). A match without one of
    its raw files is EXCLUDED: its SKIP line, as before the move."""
    from scripts._driver_sources import raw_build_paths
    from scripts._item_outcome import ItemExcluded
    from scripts._raw_build import raw_role_files

    roles = _ROLES[ref.provider]
    if len(raw_role_files(ref.provider, [f.rsplit("/", 1)[1] for f in ref.files], roles)) != len(roles):
        raise ItemExcluded(_MISSING)
    return ref.provider, ref.game, raw_build_paths(ctx.data_root, ctx.params["dataset"], ref, roles=roles)


def _work(item, ctx):
    provider, match_id, paths = item
    _actions, frames, _home, _visible_area, _report = _build_match(
        provider, match_id, paths, ctx.params["tracking_limit"]
    )
    return frames


def _report(key, ctx) -> FileSet:
    """One line per match in the order of the old loop (the providers as given, the matches sorted), and the index
    of the frames files. A frames file is read once, for its row count and its periods; it is never copied."""
    from scripts._parquet_bytes import table_from_parquet_bytes
    from scripts._stages import failed_units, sorted_units, unit_states

    stage = ctx.pipeline.stage("frames")
    gen = ctx.generation("frames")
    states = unit_states(ctx, stage, sorted_units(ctx, stage), verify=False)
    excluded = ctx.summary("frames")["excluded"]
    errors = failed_units(ctx, "frames")
    order = {p: i for i, p in enumerate(_providers(ctx.params))}

    def place(unit: str) -> tuple[int, str]:
        provider, _, match_id = unit.partition("__")
        return order[provider], match_id

    lines: list[str] = []
    matches: list[dict] = []
    for unit in sorted(states, key=place):
        provider, _, match_id = unit.partition("__")
        if states[unit] == "excluded":
            lines.append(f"SKIP {provider}/{match_id}: {excluded.get(unit, _MISSING)}")
        elif states[unit] == "failed":
            lines.append(f"ERROR {provider}/{match_id}: {errors.get(unit, '')}")
        else:
            data = ctx.store.read_bytes(f"{gen}/{unit}.parquet")
            periods = table_from_parquet_bytes(data, columns=["period_id"]).column("period_id").to_pandas()
            rows = len(periods)
            periods = sorted(int(p) for p in periods.dropna().unique())
            name = f"{provider}_{match_id}.parquet"
            lines.append(f"OK {provider}/{match_id}: {rows} rows, periods={periods} -> {name}")
            matches.append(
                {
                    "unit": unit,
                    "file": name,
                    "store_path": f"{gen}/{unit}.parquet",
                    "sha256": ctx.store.read_bytes(f"{gen}/{unit}.sha256").decode("ascii").strip(),
                    "rows": rows,
                    "periods": periods,
                }
            )
    index = {
        "matches": matches,
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
    }
    return FileSet(
        {
            "dump.out": ("\n".join(lines) + "\n").encode("utf-8"),
            "dump.json": (json.dumps(index, indent=2) + "\n").encode("utf-8"),
        }
    )


PIPELINE = Pipeline(
    name="_tf23b_g1_dump",
    module="scripts._tf23b_g1_dump",
    params=(
        Param("dataset", str, required=True, help="the staged raw provider files (scripts/hf_jobs/datasets.toml)"),
        Param("providers", str, "gradientsports,idsse", help="comma-separated providers, in the order of the lines"),
        Param("tracking_limit", int, None, help="per-match frame cap of the loader's builders (None = the full match)"),
    ),
    stages=(
        ItemStage(
            name="frames",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            # No reduce: a match's frames are its unit result, and the report indexes them (`dump.json`).
            params=("providers", "tracking_limit"),
            declare=lambda params: {"dump": "g1-frames-1"},
            uses_dataset=True,
            # A conversion that raises is a LINE of the dump (ERROR), as before the move: the dump goes on.
            max_failures=None,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("frames",),
            params=("providers", "tracking_limit"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
