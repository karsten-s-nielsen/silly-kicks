"""TF-23b G1 compare: assert the backstop is a byte-identical no-op except for wrong-flag ET (ADR-035).

Compares per-match frames dumped by `_tf23b_g1_dump.py` from the 4.33.0 baseline vs the 4.34.0 tree.
Strict `check_dtype=True` (both build `final` identically; in-memory vs in-memory). Reports the
no-op set, the CHANGED set (with which periods differ + max |Δ| — the enumerated retrain scope), and
which matches carry period-5 (PSO) frames (now left un-oriented by the net for all callers).

An ADR-128 pipeline (refit 4.144.0, the HF move). It reads no dataset: its inputs are the TWO dump runs, each
declared by its index (``dump.json``) as a campaign input -- the FIRST declaration is the base, the SECOND
the tree. A match's frames are read from its dump run's store by the path and sha256 that the index gives.

    python -m scripts._tf23b_g1_compare --run-all --out <dir>
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts._parquet_bytes import read_parquet_file
from scripts._stages import FileSet, Pipeline, Stage, main
from silly_kicks.spadl._goals import SHOOTOUT_PERIOD


def compare_match(name: str, b: pd.DataFrame, t: pd.DataFrame) -> dict:
    """One match of both dumps: whether it carries period-5 frames, whether the two are identical (strict dtype),
    and, when they are not, which periods differ and the largest |Δ| on x / y (row-aligned)."""
    record: dict = {"match": name, "period5": SHOOTOUT_PERIOD in set(b["period_id"].dropna().astype(int).unique())}
    identical = False
    if b.shape == t.shape:
        try:
            pd.testing.assert_frame_equal(b.reset_index(drop=True), t.reset_index(drop=True), check_dtype=True)
            identical = True
        except AssertionError:
            identical = False
    record["identical"] = identical
    if identical:
        return record

    # Characterise the change: which periods differ + max |Δ| on x/y (row-aligned).
    detail: dict = {"match": name, "shape_base": list(b.shape), "shape_tree": list(t.shape)}
    if b.shape == t.shape:
        diff_periods = sorted(
            int(p)
            for p in b["period_id"].dropna().unique()
            if not (
                b.loc[b["period_id"] == p, ["x", "y"]]
                .reset_index(drop=True)
                .equals(t.loc[t["period_id"] == p, ["x", "y"]].reset_index(drop=True))
            )
        )
        dx = b["x"].to_numpy() - t["x"].to_numpy()
        dy = b["y"].to_numpy() - t["y"].to_numpy()
        detail["diff_periods"] = diff_periods
        detail["max_abs_dx"] = float(np.nanmax(np.abs(dx)))
        detail["max_abs_dy"] = float(np.nanmax(np.abs(dy)))
    record["detail"] = detail
    return record


def result_lines(records: list[dict], only_base: list[str], only_tree: list[str]) -> list[str]:
    """The printed result, as before the move (``records`` in sorted match order)."""
    lines = []
    if only_base or only_tree:
        lines.append(f"WARNING: file-set mismatch — only_base={only_base} only_tree={only_tree}")
    changed = []
    for r in records:
        if not r["identical"]:
            d = dict(r["detail"])
            d["shape_base"], d["shape_tree"] = tuple(d["shape_base"]), tuple(d["shape_tree"])  # as `DataFrame.shape`
            changed.append(d)
    period5 = [r["match"] for r in records if r["period5"]]
    lines.append(f"=== G1 RESULT: {len(records)} matches compared ===")
    lines.append(f"NO-OP (byte-identical, strict dtype): {sum(r['identical'] for r in records)}")
    lines.append(f"CHANGED (retrain scope): {len(changed)}")
    lines += [f"  - {d}" for d in changed]
    lines.append(f"PERIOD-5 (PSO) matches: {len(period5)} -> {period5}")
    # Machine-readable tail for ADR-035.
    lines.append("CHANGED_MATCH_IDS=" + ",".join(sorted(d["match"] for d in changed)))
    lines.append("PERIOD5_MATCH_IDS=" + ",".join(period5))
    return lines


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------


def _dumps() -> tuple[dict, dict]:
    """The job's two declared campaign inputs: ``(base index declaration, tree index declaration)``."""
    from scripts._driver_sources import declared_campaign_inputs

    declared = declared_campaign_inputs()
    if len(declared) != 2:
        raise ValueError(
            "the job must declare exactly TWO campaign inputs, the base dump's index and the tree dump's index "
            f"(in that order); it declares {len(declared)}"
        )
    return declared[0], declared[1]


def _index_unit(key, ctx) -> dict:
    """Both dumps' indexes: ``{"base": {file: entry}, "tree": {file: entry}}`` (an entry names the frames file in
    its run's store, with its sha256)."""
    from scripts._driver_sources import read_campaign_artifact

    out = {}
    for side, decl in zip(("base", "tree"), _dumps(), strict=True):
        index = json.loads(
            read_campaign_artifact(decl["run_key"], decl["path"], sha256=decl["sha256"]).read_text("utf-8")
        )
        out[side] = {m["file"]: m for m in index["matches"]}
    return out


def _common(ctx) -> list[str]:
    index = ctx.upstream("index")
    return sorted(set(index["base"]) & set(index["tree"]))


def _unit_key(name: str) -> str:
    """A match's unit key: its file name without the extension (letters, digits, '_' and '-' only)."""
    return name.removesuffix(".parquet")


def _compare_unit(key, ctx) -> dict:
    from scripts._driver_sources import read_indexed_campaign_artifact

    index = ctx.upstream("index")
    name = f"{key}.parquet"
    frames = []
    for side, decl in zip(("base", "tree"), _dumps(), strict=True):
        entry = index[side][name]
        frames.append(
            read_parquet_file(read_indexed_campaign_artifact(decl, entry["store_path"], sha256=entry["sha256"]))
        )
    return compare_match(name, *frames)


def _report(key, ctx) -> FileSet:
    index = ctx.upstream("index")
    base, tree = set(index["base"]), set(index["tree"])
    records = ctx.upstream("matches")
    lines = result_lines(records, sorted(base - tree), sorted(tree - base))
    result = {
        "matches": records,
        "only_base": sorted(base - tree),
        "only_tree": sorted(tree - base),
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
    }
    return FileSet(
        {
            "compare.out": ("\n".join(lines) + "\n").encode("utf-8"),
            "compare.json": (json.dumps(result, indent=2) + "\n").encode("utf-8"),
        }
    )


PIPELINE = Pipeline(
    name="_tf23b_g1_compare",
    module="scripts._tf23b_g1_compare",
    params=(),
    stages=(
        Stage(name="index", units=lambda ctx: ["only"], work=_index_unit, reduce=lambda r, ctx: r["only"]),
        Stage(
            name="matches",
            units=lambda ctx: [_unit_key(n) for n in _common(ctx)],
            work=_compare_unit,
            needs=("index",),
            # in the order of the old loop: the sorted FILE names (a key is the name without its extension)
            reduce=lambda results, ctx: sorted(results.values(), key=lambda r: r["match"]),
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("index", "matches"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
