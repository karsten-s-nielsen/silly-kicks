"""Build the event-anchored SkillCorner bronze fixture from the pining cache (refit 4.144.0; owner ruling
2026-11-22).

``tests/datasets/tracking/sk_metrica_builder/{skillcorner_bronze,skillcorner_actions}.parquet`` + ``meta.json`` feed
``tests/tracking/test_builder_event_anchored_gate.py``: SkillCorner SPADL actions linked to the native builder's
frames, the ball at each action instant against the action's start coordinate. The files were first extracted from
the lakehouse bronze (Databricks), which is no longer an approved source, so this generator rebuilds them from the
approved source -- the pining-for-the-data cache of SkillCorner open-data match 2011166 -- with the loader's own
bronze builder (``scripts._loader_pining._skillcorner_bronze``, which keeps the ball's ``is_detected`` as
``ball_is_detected``) and the loader's own SkillCorner events converter. The byte-reproduction step of AGENTS.md
cannot apply to the first run (the original came from another pipeline); every later run reproduces this output.

The slice: per (period 1 / 2, team), the first five completed passes and shots off the pitch centre line
(``|start_y - 34| > 5`` m, the test's band), 20 actions; the bronze rows within 1 s of each action instant.

Run on the DGX (pining cache present; reads only cached files):

    PYTHONPATH=. python scripts/build_skillcorner_bronze_fixture.py \\
        --cache-dir ~/pining_cache --out-dir tests/datasets/tracking/sk_metrica_builder
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

MATCH_ID = "2011166"
_WINDOW_S = 1.0
_CENTRE_BAND_M = 5.0
_PER_GROUP = 5
_ACTION_COLUMNS = ["action_id", "period_id", "time_seconds", "team_id", "start_x", "start_y"]


def _paths(cache_dir: Path) -> dict[str, Path]:
    d = cache_dir / "skillcorner" / MATCH_ID
    return {
        "metadata": d / f"skillcorner_{MATCH_ID}_{MATCH_ID}_match.json",
        "tracking": d / f"skillcorner_{MATCH_ID}_{MATCH_ID}_tracking_extrapolated.jsonl",
        "events": d / f"skillcorner_{MATCH_ID}_{MATCH_ID}_dynamic_events.csv",
    }


def _completed_passes(actions: pd.DataFrame) -> pd.Series:
    """True on a pass with result ``success``."""
    from silly_kicks.spadl import config as spadlconfig

    return (actions["type_id"] == spadlconfig.actiontype_id["pass"]) & (
        actions["result_id"] == spadlconfig.result_id["success"]
    )


def select_actions(actions: pd.DataFrame) -> pd.DataFrame:
    """The first ``_PER_GROUP`` completed, off-centre passes and shots per (period 1 / 2, team), in time order."""
    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.spadl._goals import goal_mask

    # a completed pass, or a shot that is a goal by the library rule (ADR-138)
    goal_shot = goal_mask(actions) & (actions["type_id"] == spadlconfig.actiontype_id["shot"])
    ok = _completed_passes(actions) | goal_shot
    off = (actions["start_y"] - 34.0).abs() > _CENTRE_BAND_M
    pool = actions[ok & off & actions["period_id"].isin([1, 2])].sort_values(["period_id", "time_seconds", "action_id"])
    picked = pool.groupby(["period_id", "team_id"], sort=True, group_keys=False).head(_PER_GROUP)
    return picked.sort_values(["period_id", "time_seconds", "action_id"])[_ACTION_COLUMNS].reset_index(drop=True)


def window_bronze(bronze: pd.DataFrame, picked: pd.DataFrame) -> pd.DataFrame:
    """The bronze rows within ``_WINDOW_S`` of each picked action (the converter's period-relative clock)."""
    from silly_kicks.tracking.skillcorner import _PERIOD_START_SECONDS

    rel = bronze["timestamp"] - bronze["period"].map(_PERIOD_START_SECONDS).fillna(0.0).astype(float)
    keep = pd.Series(False, index=bronze.index)
    for period, t in zip(picked["period_id"], picked["time_seconds"], strict=True):
        keep |= (bronze["period"] == period) & ((rel - t).abs() <= _WINDOW_S)
    return bronze[keep].reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    from scripts._loader_pining import _skillcorner_actions, _skillcorner_bronze

    paths = _paths(args.cache_dir.expanduser())
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    with open(paths["tracking"], encoding="utf-8") as fh:
        raw = [json.loads(line) for line in fh if line.strip()]
    bronze = _skillcorner_bronze(raw, meta, match_id=MATCH_ID)
    actions, home = _skillcorner_actions(paths)
    picked = select_actions(actions)
    sliced = window_bronze(bronze, picked)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    sliced.to_parquet(out / "skillcorner_bronze.parquet", index=False)
    picked.to_parquet(out / "skillcorner_actions.parquet", index=False)
    meta_out = {
        "skillcorner_home_team_id": str(home),
        "skillcorner_match_id_native": MATCH_ID,
        "source": (
            "pining-for-the-data cache, SkillCorner open-data match 2011166 (match.json, tracking_extrapolated.jsonl, "
            "dynamic_events.csv); scripts/build_skillcorner_bronze_fixture.py: the loader's bronze builder "
            "(ball_is_detected kept) and SkillCorner events converter, the first five completed off-centre passes "
            "and shots per (period 1 / 2, team), bronze rows within 1 s of each action"
        ),
        "note": (
            "Metrica is NOT event-anchored here: its builder y is canonical-correct (dx=dy=0 vs the kloppy gateway, "
            "see test_builder_kloppy_parity_e2e). Metrica Gate-C is the kloppy-oracle parity."
        ),
    }
    (out / "meta.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(sliced)} bronze rows, {len(picked)} actions -> {out}")


if __name__ == "__main__":
    main()
