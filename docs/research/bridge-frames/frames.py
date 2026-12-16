"""Stage 1 of the bridge check: the frames and the actions of one match, as one tree of the library loads them.

Usage: python -I -B frames.py TREE SIDE PROVIDER MATCH_FOLDER OUT_FOLDER

SIDE is one of:

* ``released``: TREE is a checkout of the tag v4.157.0. Its converters make the frames.
* ``bridged``: TREE is a checkout with the bridge (ADR-145). The typed tables give the frames.
* ``proof``: the same, with the five truth changes taken out of the raw frames, and the rows in the order of 4.157.0
  (``without_the_truth_changes``).

The result is OUT_FOLDER/SIDE.pkl: the actions, the home team, the raw frames (before the preprocess step), the frames
that a user gets, and the frames with no velocity (the corner drivers load them so).
"""

from __future__ import annotations

import pickle
import sys
import time
import warnings
from pathlib import Path

TREE, SIDE, PROVIDER, FOLDER, OUT = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
sys.path[:0] = [TREE, f"{TREE}/scripts", str(Path(__file__).resolve().parent)]
warnings.simplefilter("ignore")

import numpy as np  # noqa: E402
from match_files import match_files  # noqa: E402

from scripts import _loader_pining as loader  # noqa: E402


def without_the_truth_changes(f):
    """The bridged frames with the rows of 4.157.0.

    Out go: each ball row with no position (T1, T2), and each player with no position in a period in which some player
    has one (T3). A period in which no player has a position (the extra time of two Gradient Sports matches) loses the
    position of the ball and the direction, as the converter had it (T4). A DFL speed goes back to the km/h of the file,
    which has two decimals (T5). And the SkillCorner rows get the order of the converter: in a period, one player after
    the other, and the ball last.
    """
    ball, missing = f["is_ball"].astype(bool), f["x"].isna()
    shown = f.loc[~ball & ~missing, "period_id"].unique()
    blank = ~f["period_id"].isin(shown)
    f = f[~(missing & ball) & ~(missing & ~ball & ~blank)].reset_index(drop=True)
    blank = ~f["period_id"].isin(shown)
    f.loc[blank, ["x", "y"]] = np.nan
    f.loc[blank, "team_attacking_direction"] = None
    if PROVIDER == "idsse":
        f["speed"] = (f["speed"].astype("float64") * 3.6).round(2).astype("float32")
    if PROVIDER == "skillcorner":
        f = f.sort_values(["period_id", "player_id", "frame_id"]).reset_index(drop=True)  # the ball has no player id
    return f


def load(files, *, with_velocity: bool):
    """``(actions, raw frames, frames, home team)`` through the loader's own build function."""
    raw, preprocess = {}, loader._preprocess

    def keep_raw(frames, **kwargs):
        if SIDE == "proof":
            frames = without_the_truth_changes(frames)
        raw["frames"] = frames.copy()
        return preprocess(frames, **kwargs)

    loader._preprocess = keep_raw
    try:
        actions, frames, home = loader._build_match(PROVIDER, FOLDER.name, files, None, with_velocity=with_velocity)[:3]
    finally:
        loader._preprocess = preprocess
    return actions, raw["frames"], frames, home


start = time.time()
files = match_files(PROVIDER, FOLDER)
actions, raw, frames, home = load(files, with_velocity=True)
no_velocity = load(files, with_velocity=False)[2]
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / f"{SIDE}.pkl", "wb") as fh:
    result = {"actions": actions, "home": home, "raw": raw, "frames": frames, "no_velocity": no_velocity}
    pickle.dump(result, fh, protocol=5)
print(SIDE, FOLDER.name, len(raw), "rows", round(time.time() - start), "s", file=sys.stderr)
