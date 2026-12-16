"""The corners of SkillCorner: the table from the actions against the table from the restart markers (ADR-145).

Usage: python -I -B corners.py TREE RAW_FOLDER OUT_FILE

TREE is a checkout with the bridge. RAW_FOLDER holds the raw files as the pining loader caches them,
``<provider>/<match>/``. It runs the 30 SkillCorner matches of the sample, and it writes counts and times only,
with the commit of TREE.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

TREE, RAW, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(TREE), str(Path(__file__).resolve().parent)]

import numpy as np  # noqa: E402
from match_files import match_files, run_stamp  # noqa: E402
from run import SAMPLE  # noqa: E402

from scripts import _loader_pining as loader  # noqa: E402
from scripts.build_corner_routines import _snapshot_rows  # noqa: E402
from silly_kicks import corners as C  # noqa: E402, N812
from silly_kicks.tracking import detect_ball_contacts  # noqa: E402

MATCHES = [m for m in SAMPLE["skillcorner"].split() if m != "1666921"]  # the 48th match is not in the totals


def counts(item, contacts, zones) -> tuple[dict, object]:
    """What a corner table gives in each later step, and the table."""
    table = C.identify_corners(item.actions, provider="skillcorner", events=item.events, frames=item.frames)
    windowed = C.add_corner_windows(table, item.frames, contacts)
    runs = C.compute_corner_run_encoding(windowed, item.frames, model=zones).drop(columns=["game_id", "corner_id"])
    quality = C.compute_corner_chance_quality(windowed, item.actions)
    fit = _snapshot_rows(item)
    return {
        "corners": len(table),
        "with_a_kick_time": int(table["t_kick"].notna().sum()),
        **{f"kind_{kind}": int((table["corner_kind"] == kind).sum()) for kind in ("direct", "short")},
        "with_a_first_contact": int(windowed["first_contact_time"].notna().sum()),
        "with_a_run_vector": int(runs.notna().all(axis=1).sum()),
        "with_a_run_vector_of_zeros": int(runs.eq(0).all(axis=1).sum()),
        "with_shot_and_goal_counts": int(quality["n_shots"].notna().sum()),
        "with_a_shot": int(quality["n_shots"].gt(0).sum()),
        "goals": int(quality["n_goals"].sum()),
        "corners_for_a_fit": int(fit["corner_id"].nunique()),
        "player_rows_for_a_fit": len(fit),
    }, table


def match(name: str) -> dict:
    files = match_files("skillcorner", RAW / "skillcorner" / name)
    actions, frames, _home, _area, _report, events = loader._build_match(
        "skillcorner", name, files, None, with_velocity=False
    )
    item = SimpleNamespace(provider="skillcorner", actions=actions, frames=frames, events=events)
    contacts, zones = (
        detect_ball_contacts(frames),
        C.RunZoneModel.load(Path(C.__file__).parent / "_run_zone_weights/default"),
    )
    before, old = counts(SimpleNamespace(**{**vars(item), "events": None}), contacts, zones)
    after, new = counts(item, contacts, zones)

    # The corners of the actions, among the markers: the first possession is the taking team's, and it has no shot.
    p = events[events["event_type"] == "player_possession"].dropna(subset=["player_id", "frame_start", "frame_end"])
    p = p.sort_values("frame_start", kind="stable")
    last = p["game_interruption_after"].shift().where(p["period"].eq(p["period"].shift()))
    marks = ["corner_for", "corner_against"]
    rows = p[p["game_interruption_before"].isin(marks) | last.isin(marks)]
    in_both = (rows["game_interruption_before"].isin(["corner_for"]) & rows["end_type"].ne("shot")).to_numpy()
    if len(rows) != len(new) or in_both.sum() != len(old):
        raise ValueError(f"{name}: the markers and the tables do not have the same corners")
    shared = new[in_both].reset_index(drop=True)
    late = (old["t_kick"] - shared["t_kick"]).to_numpy()
    side = (old["corner_side"].astype(object) != shared["corner_side"].astype(object)).to_numpy()
    ball = frames[frames["is_ball"].astype(bool)].set_index("frame_id")["x"].reindex(rows["frame_start"]).to_numpy()
    own = rows["game_interruption_before"].isin(["corner_for"]).to_numpy()
    return {
        "from_the_actions": before,
        "from_the_markers": after,
        "seconds_from_the_kick_to_the_time_of_the_action": [round(float(v), 1) for v in late[~np.isnan(late)]],
        "with_the_other_side": int((side & ~np.isnan(late)).sum()),
        "own_corners_with_no_ball_at_the_reception": int((own & np.isnan(ball.astype(float))).sum()),
    }


def main() -> None:
    with ProcessPoolExecutor(8) as pool:
        found = dict(zip(MATCHES, pool.map(match, MATCHES), strict=True))
    total: dict = {}
    for part in ("from_the_actions", "from_the_markers"):
        total[part] = dict(sum((Counter(m[part]) for m in found.values()), Counter()))
    late = sorted(v for m in found.values() for v in m["seconds_from_the_kick_to_the_time_of_the_action"])
    total["seconds_late"] = {
        "corners": len(late),
        "least": late[0],
        "median": statistics.median(late),
        "most": late[-1],
    }
    for part in ("with_the_other_side", "own_corners_with_no_ball_at_the_reception"):
        total[part] = sum(m[part] for m in found.values())
    OUT.write_text(
        json.dumps({**run_stamp(TREE), "total": total, "matches": found}, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(total, indent=1))


if __name__ == "__main__":
    main()
