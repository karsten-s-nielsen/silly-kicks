"""The corners of SkillCorner: the table from the actions against the table from the restart markers (ADR-145).

Usage: python -I -B corners.py TREE RAW_FOLDER OUT_FILE

TREE is a checkout with the bridge. RAW_FOLDER holds the raw files as the pining loader caches them,
``<provider>/<match>/``. It runs the 30 SkillCorner matches of the sample. It also runs the rule of the kick on Gradient
Sports, whose events give the time of a corner: the 10 matches of the sample, where the limits of the rule were
chosen, and 10 others. It writes counts and times only, with the commit of TREE.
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
from silly_kicks.corners._restarts import _kick  # noqa: E402
from silly_kicks.spadl import config as spadlconfig  # noqa: E402
from silly_kicks.tracking import detect_ball_contacts  # noqa: E402

MATCHES = [m for m in SAMPLE["skillcorner"].split() if m != "1666921"]  # the 48th match is not in the totals
#: The matches outside the sample in the order of their numbers, each fifth one. Chosen before the run.
OTHERS = "3812 3818 3824 3829 3835 3841 3847 3852 3858 10507".split()


def counts(item, contacts, zones) -> tuple[dict, object]:
    """What a corner table gives in each later step, and the table."""
    table = C.identify_corners(item.actions, provider="skillcorner", events=item.events, frames=item.frames)
    windowed = C.add_corner_windows(table, item.frames, contacts)
    runs = C.compute_corner_run_encoding(windowed, item.frames, model=zones).drop(columns=["game_id", "corner_id"])
    quality = C.compute_corner_chance_quality(windowed, item.actions)
    fit = _snapshot_rows(item)
    ball = item.frames[item.frames["is_ball"].astype(bool)]
    whole = 0
    for w in windowed.dropna(subset=["t_kick"]).itertuples():
        inside = ball["period_id"].eq(w.period_id) & ball["time_seconds"].between(w.t_kick, w.t_outcome)
        whole += int(ball.loc[inside, "x"].notna().all())
    return {
        "corners": len(table),
        "with_a_kick_time": int(table["t_kick"].notna().sum()),
        **{f"kind_{kind}": int((table["corner_kind"] == kind).sum()) for kind in ("direct", "short")},
        "with_a_ball_position_in_each_frame_of_the_window": whole,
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
    ball = frames[frames["is_ball"].astype(bool)].set_index("frame_id")[["x", "time_seconds"]]
    received = ball.reindex(rows["frame_start"])
    own = rows["game_interruption_before"].isin(["corner_for"]).to_numpy()
    wait = received["time_seconds"].to_numpy(dtype=float) - new["t_kick"].to_numpy(dtype=float)
    return {
        "from_the_actions": before,
        "from_the_markers": after,
        "seconds_from_the_kick_to_the_time_of_the_action": [round(float(v), 1) for v in late[~np.isnan(late)]],
        "with_the_other_side": int((side & ~np.isnan(late)).sum()),
        "own_corners_with_no_ball_at_the_reception": int((own & received["x"].isna().to_numpy()).sum()),
        "seconds_from_the_kick_to_the_first_possession": [round(float(v), 1) for v in wait[~np.isnan(wait)]],
        "not_in_the_actions_first_possession_has_a_shot": int((own & ~in_both).sum()),
        "not_in_the_actions_first_possession_of_the_other_team": int(
            rows["game_interruption_before"].isin(["corner_against"]).sum()
        ),
        "not_in_the_actions_marker_only_before": int((~rows["game_interruption_before"].isin(marks)).sum()),
    }


def control(name: str) -> dict:
    """The corners of one Gradient Sports match, and the time of each kick that the rule finds minus the coded time.

    One time with each ball position of the file, and one time with the detected ones only, as on SkillCorner.
    """
    files = match_files("gradientsports", RAW / "gradientsports" / name)
    actions, frames, *_ = loader._build_match("gradientsports", name, files, None, with_velocity=False)
    placed = frames[frames["is_ball"].astype(bool) & frames["x"].notna()].sort_values("frame_id", kind="stable")
    detected = placed["visibility"].eq(True).fillna(False).to_numpy(dtype=bool)
    corner = actions["type_id"].isin([spadlconfig.actiontype_id[k] for k in ("corner_crossed", "corner_short")])
    found: dict = {"corners": int(corner.sum()), "share_of_detected_ball_frames": round(float(detected.mean()), 3)}
    for part, ball in (("all_ball_frames", placed), ("detected_ball_frames", placed[detected])):
        off = []
        for a in actions[corner].itertuples():
            times = actions.loc[actions["period_id"].eq(a.period_id), "time_seconds"]
            first, last = times[times < a.time_seconds].max(), times[times > a.time_seconds].min()
            first, last = -1 if np.isnan(first) else first, a.time_seconds + 10 if np.isnan(last) else last
            gap = ball["period_id"].eq(a.period_id) & ball["time_seconds"].between(first, last)
            track = ball.loc[gap, ["time_seconds", "x", "y"]].to_numpy(dtype=float)
            off.append(_kick(track, float(frames["frame_rate"].iloc[0]), last, own_gap=True)[0] - a.time_seconds)
        found[part] = [round(float(v), 2) for v in off if not np.isnan(v)]
    return found


def control_total(found: list[dict], part: str) -> dict:
    off = [v for m in found for v in m[part]]
    return {
        "corners": sum(m["corners"] for m in found),
        "kicks_found": len(off),
        "within_half_a_second": sum(abs(v) <= 0.5 for v in off),
        "within_a_second": sum(abs(v) <= 1.0 for v in off),
        "median_s": round(statistics.median(off), 2),
        "worst_s": max(off, key=abs),
    }


def main() -> None:
    with ProcessPoolExecutor(8) as pool:
        found = dict(zip(MATCHES, pool.map(match, MATCHES), strict=True))
        groups = {"the_sample": SAMPLE["gradientsports"].split(), "ten_other_matches": OTHERS}
        checked = {g: dict(zip(names, pool.map(control, names), strict=True)) for g, names in groups.items()}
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
    wait = [v for m in found.values() for v in m["seconds_from_the_kick_to_the_first_possession"]]
    total["seconds_from_the_kick_to_the_first_possession"] = {
        "corners": len(wait),
        "median": round(statistics.median(wait), 2),
    }
    for part in [k for k, v in found[MATCHES[0]].items() if isinstance(v, int)]:
        total[part] = sum(m[part] for m in found.values())
    total["control_on_gradient_sports"] = {
        g: {part: control_total(list(ms.values()), part) for part in ("all_ball_frames", "detected_ball_frames")}
        for g, ms in checked.items()
    }
    OUT.write_text(
        json.dumps({**run_stamp(TREE), "total": total, "matches": found, "control": checked}, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(total, indent=1))


if __name__ == "__main__":
    main()
