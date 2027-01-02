"""Broadcast-occlusion simulation for the D1 occlusion pass (spec 8.2).

The public IDSSE matches show every player in every frame; the broadcast tracking of SkillCorner and Gradient Sports
does not. To measure how coordination metrics degrade under such partial detection WITHOUT conflating it with the other
quirks of a provider, we take a fully-observed match and blank the players outside a moving broadcast field-of-view
window, then extrapolate them as the provider would -- a labelled APPROXIMATION of the real censoring, not a claim to
reproduce it. Each of the two providers has a camera of its own: the width at which a possession shows as many players
as the possessions of that provider do.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

_PITCH_X = 105.0


def fov_mask(frames: pd.DataFrame, *, width_m: float) -> np.ndarray:
    """Per-row broadcast-visibility mask: a player is visible iff its x is inside the frame's FOV window.

    The window is ``[c - W/2, c + W/2]`` with ``c`` the ball's x that frame, clamped so the window stays on the
    pitch (``c in [W/2, 105 - W/2]``). Ball rows are always ``True``, and so is a player row with no position: the
    file is empty there (ADR-148), and no camera hides it.
    """
    x = frames["x"].to_numpy(dtype=np.float64)
    is_ball = frames["is_ball"].to_numpy(dtype=bool)
    half = width_m / 2.0
    ball_x = _ball_x_per_frame(frames)
    centre = np.clip(ball_x, half, _PITCH_X - half)
    inside = (x >= centre - half) & (x <= centre + half)
    return inside | is_ball | frames[["x", "y"]].isna().any(axis=1).to_numpy()


def _ball_x_per_frame(frames: pd.DataFrame) -> np.ndarray:
    """The ball's x broadcast to every row of its (game, period, frame); NaN where the frame has no ball row."""
    ball = frames.loc[frames["is_ball"], ["game_id", "period_id", "frame_id", "x"]]
    key_cols = ["game_id", "period_id", "frame_id"]
    ball_x = ball.drop_duplicates(key_cols).set_index(key_cols)["x"]
    idx = pd.MultiIndex.from_arrays([frames[c] for c in key_cols])
    return ball_x.reindex(idx).to_numpy(dtype=np.float64)


def simulate_broadcast_occlusion(frames: pd.DataFrame, *, width_m: float) -> pd.DataFrame:
    """Return a copy with ``visibility`` set to the FOV mask and masked player positions extrapolated.

    Masked (out-of-FOV) player rows keep a position, but it is linearly interpolated between that player's
    detected frames (edges held) -- an approximation of SkillCorner's own extrapolation, labelled as one. Ball
    rows are untouched. Detected rows keep their true position.
    """
    out = frames.copy()
    mask = fov_mask(frames, width_m=width_m)
    out["visibility"] = pd.array(np.where(frames["is_ball"].to_numpy(bool), None, mask), dtype="object")
    cols = {axis: (_column_position(out, axis), out[axis].to_numpy().dtype) for axis in ("x", "y")}
    for _key, sub in player_period_row_groups(out):
        det = mask[sub]
        for axis, (col, dtype) in cols.items():
            vals = out[axis].to_numpy(dtype=np.float64)[sub]
            # cast back to the stored dtype: coords are float32 storage (ADR-106), and pandas 3.0
            # refuses a lossy float64 write into a float32 column (mirrors _interpolation.py:101).
            out.iloc[sub, col] = _interp_masked(vals, det).astype(dtype)
    return out


def _column_position(frames: pd.DataFrame, column: str) -> int:
    """The integer position of ``column``; a duplicated label (``get_loc`` -> slice/mask) is refused."""
    loc = frames.columns.get_loc(column)
    if not isinstance(loc, (int, np.integer)):
        raise ValueError(f"column {column!r} is not unique in the frames")
    return int(loc)


def player_period_row_groups(frames: pd.DataFrame):
    """Yield ``((game_id, period_id, player_id), row positions)`` per player WITHIN each period, rows in time order.

    ``time_seconds`` is period-relative (ADR-017): a player's rows ordered by it across periods interleave the two
    halves sample by sample (review A-04). Ball rows and rows without a player id are skipped; a nullable id column
    (``Int64`` with the ball row's ``<NA>``, ADR-058) is grouped, never compared element by element.
    """
    keep = ~frames["is_ball"].to_numpy(dtype=bool) & frames["player_id"].notna().to_numpy(dtype=bool)
    if not keep.any():
        return
    sub = frames.loc[keep, ["game_id", "period_id", "player_id", "time_seconds"]].assign(_pos=np.flatnonzero(keep))
    for key, g in sub.groupby(["game_id", "period_id", "player_id"], sort=True, observed=True):
        yield key, g.sort_values("time_seconds", kind="mergesort")["_pos"].to_numpy()


def _interp_masked(values: np.ndarray, detected: np.ndarray) -> np.ndarray:
    """Linear-interpolate the ``~detected`` entries of ``values`` from the detected ones that have a value (edges
    held)."""
    out = values.astype(np.float64).copy()
    known = detected & np.isfinite(out)
    if detected.all() or not known.any():
        return out
    i = np.arange(len(out))
    out[~detected] = np.interp(i[~detected], i[known], out[known])
    return out


def possession_share(
    frames: pd.DataFrame, windows: pd.DataFrame, seen: np.ndarray, *, keeper: bool = False
) -> float | None:
    """The mean over the possessions of ``windows`` of the seen part of all outfield positions of both teams, or of
    the positions of the goalkeepers. Each possession counts once, long or short, because the bars judge it as one
    row. No possession: ``None``."""
    own = ~frames["is_ball"].to_numpy(dtype=bool) & (frames["is_goalkeeper"].to_numpy(dtype=bool) == keeper)
    rows = frames.loc[own, ["game_id", "period_id", "time_seconds"]].assign(seen=seen[own])
    halves = {key: g.sort_values("time_seconds") for key, g in rows.groupby(["game_id", "period_id"], observed=True)}
    shares: list[float] = []
    possessions = windows[windows["window_kind"] == "possession"]
    for key, spans in possessions.groupby(["game_id", "period_id"], observed=True):
        if key not in halves:
            continue
        held = np.concatenate([[0], np.cumsum(halves[key]["seen"])])
        start, end = (np.searchsorted(halves[key]["time_seconds"], spans[c]) for c in ("start_time_s", "end_time_s"))
        some = end > start
        shares += list((held[end[some]] - held[start[some]]) / (end - start)[some])
    return float(np.mean(shares)) if shares else None


def camera_width(curve: Mapping[float, float], share: float | None) -> tuple[float | None, str | None]:
    """The width where ``curve`` (width -> share of a possession) reaches ``share``, on a straight line between two
    steps, or ``None`` and the reason. A wider camera sees each player that a narrower one sees, so the curve rises."""
    if share is None:
        return None, "no match with events"
    width, seen = np.array(sorted(curve.items())).T
    if not seen[0] <= share <= seen[-1]:
        return None, f"the share {share:.3f} lies outside the curve, {seen[0]:.3f} to {seen[-1]:.3f}"
    return float(np.interp(share, seen, width)), None


def mean_share(shares: Sequence[float | None], keepers: Sequence[float | None]) -> dict[str, object]:
    """``Seen``: the means over the matches of a provider that have events, for the outfield players and for the
    goalkeepers, and the count of the matches that have none."""
    own, keeper = ([float(s) for s in part if s is not None and not np.isnan(s)] for part in (shares, keepers))
    return {
        "share": float(np.mean(own)) if own else None,
        "keeper_share": float(np.mean(keeper)) if keeper else None,
        "n_matches": len(shares),
        "n_without_events": len(shares) - len(own),
    }


def reduce_camera(rows: pd.DataFrame, seen: Mapping[str, Mapping]) -> dict[str, dict]:
    """The width of the camera of each provider of ``seen``, from the shares of the public matches at each width. The
    goalkeeper share of that camera stands beside the real one. It is a check and decides nothing."""
    mean = rows.groupby("width_m", sort=True, observed=True)[["share", "keeper_share"]].mean()
    widths = mean.index.to_numpy(dtype=float)
    curve = dict(zip(widths.tolist(), mean["share"].tolist(), strict=True))
    out = {}
    for provider, own in seen.items():
        width, why = camera_width(curve, own["share"])
        camera = None if width is None else float(np.interp(width, widths, mean["keeper_share"]))
        out[provider] = {"width_m": width, "share": own["share"], "curve": curve, "why": why}
        out[provider]["keeper_share"] = {"camera": camera, "real": own["keeper_share"]}
    return out
