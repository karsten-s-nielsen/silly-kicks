"""The corner-snapshot oracle at production scale (refit spec 5.8b and 9): every corner of every game of every
staged unit, both of its lookups (``t_init`` and ``t_target`` for the attacking team) through ``_nearest_frame_xy``
of the reference (a full-table scan per call) and of the library (one ``FrameSnapshots`` index per game), compared
bit for bit.

    python -m scripts.oracles.run_oracle --oracle nearest_frame --dataset <the staged dataset> --data-root <its root> \\
        --store <store> --run-all --workers K --allow-dirty

A unit is one staged unit of the tracking dataset; its corners are the windowed corners of each game, as the corner
jobs build them.
"""

from __future__ import annotations

from typing import Any


def refs(ctx) -> list[Any]:
    from scripts.oracles.tracking_families import refs as staged_refs

    return staged_refs(ctx)


def load(ref, ctx) -> tuple:
    """``(unit, [(corners, frames) of each game])``: ``identify_corners`` for the frames' provider, then
    ``add_corner_windows`` with the game's contacts."""
    from scripts.oracles.tracking_families import games_of
    from silly_kicks.corners import add_corner_windows, identify_corners
    from silly_kicks.tracking import detect_ball_contacts

    games = []
    for actions, frames in games_of(ref, ctx):
        provider = str(frames["source_provider"].iloc[0])
        corners = identify_corners(actions, provider=provider)
        games.append((add_corner_windows(corners, frames, detect_ball_contacts(frames)), frames))
    return ref.stem, games


def _lookups(lookup, corners, frames) -> list:
    out = []
    for _, c in corners.iterrows():
        for t in (float(c["t_init"]), float(c["t_target"])):
            out.append(lookup(frames, int(c["period_id"]), t, c["attacking_team_id"]))
    return out


def old(unit, games) -> list:
    from tests.oracles._reference.nearest_frame import _nearest_frame_xy

    return [snap for corners, frames in games for snap in _lookups(_nearest_frame_xy, corners, frames)]


def new(unit, games) -> list:
    from silly_kicks.corners._encode import FrameSnapshots, _nearest_frame_xy

    out = []
    for corners, frames in games:
        snapshots = FrameSnapshots(frames)

        def lookup(f, period, t, team, s=snapshots):
            return _nearest_frame_xy(f, period, t, team, snapshots=s)

        out += _lookups(lookup, corners, frames)
    return out
