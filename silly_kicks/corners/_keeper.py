"""add_corner_gk -- where the defending keeper stands at the kick of a corner and at the first touch (TF-46 Arm 2).

The places are in the canonical corner frame (the corner's team attacks toward x = 105, the corner is on the left side).
``depth`` is the distance from the goal line; ``lateral`` is the distance from the middle of the goal, positive toward
the near post.

A place is the median over the frames nearest to the moment in which the camera detected the player. A keeper whom the
camera shows in too few of these frames has the median over all of them, with ``gk_*_reads_estimate`` true (ADR-109).
An attacker in too few frames has no place, so the count of the attackers near the keeper is a lower bound. ``..._max``
adds each attacker with no place whom the provider estimates near the keeper, with a margin (``hidden_margin_m``) for
the error of the estimate.

The keeper is the one player of the other team whom the roster names as a keeper and who has rows at the moment. It is
never found by its position (``gk_*_source``).

This does NOT measure the quality of the position, a deterrence or the skill to claim a cross.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._frame_index import group_rows
from silly_kicks._missing import float_values, whole_micros
from silly_kicks._nan_safety import nan_safe_enrichment
from silly_kicks.id_compat import canonical_id, canonical_id_series
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking import detected_mask, detection_aware_provider

from ._columns import CORNER_GK_COLUMNS, CORNER_GK_COVERAGE_COLUMNS
from ._config import CornerKeeperParams
from ._encode import FrameSnapshots

_DEFAULT_KEEPER_PARAMS = CornerKeeperParams()
_LENGTH, _WIDTH = float(spadlconfig.field_length), float(spadlconfig.field_width)
_GS_CLAMP_M = 27.5 - 0.01  # Gradient Sports holds the depth of a keeper at 27.5 m (ADR-083)


#: The providers whose events name each claim and each punch: only there does no such row mean no intervention.
_NAMES_INTERVENTIONS = ("statsbomb", "sb360")
_INTERVENTIONS = {spadlconfig.actiontype_id[f"keeper_{kind}"]: kind for kind in ("claim", "punch", "pick_up")}


def _places(rows: pd.DataFrame, min_frames: int) -> pd.DataFrame:
    """One row for each player: the median place of the frames that show it, NaN for fewer than ``min_frames``."""
    seen = rows[rows["seen"]].groupby("player", sort=False)[["x", "y"]].agg(["median", "size"])
    places = pd.DataFrame({c: seen[c, "median"].where(seen[c, "size"] >= min_frames) for c in ("x", "y")})
    return places.reindex(rows["player"].unique())


def _reading(rows: pd.DataFrame, team: object, params: CornerKeeperParams, clamped: bool) -> dict[str, Any]:
    """The reading of one moment from the player rows of its frames, in the canonical corner frame."""
    keeper = rows[rows["keeper"] & (rows["team"] != team)]
    if keeper["player"].nunique() != 1:
        return {"source": "keeper_absent" if keeper.empty else "keeper_ambiguous"}
    gk_x, gk_y = _places(keeper, params.min_frames).to_numpy(dtype=np.float64)[0]
    reads_estimate = bool(np.isnan(gk_x))
    if reads_estimate:  # too few frames show the keeper: the median over each frame with a place
        gk_x, gk_y = _places(keeper.assign(seen=True), params.min_frames).to_numpy(dtype=np.float64)[0]
    if np.isnan(gk_x):
        return {"source": "keeper_undetected"}
    depth = _LENGTH - gk_x
    if clamped and depth >= _GS_CLAMP_M:
        return {"source": "keeper_clamped"}
    attackers = rows[~rows["keeper"] & (rows["team"] == team)]
    shown, estimated = (_places(r, params.min_frames) for r in (attackers, attackers.assign(seen=True)))
    away, maybe = (np.hypot(p["x"].to_numpy(float) - gk_x, p["y"].to_numpy(float) - gk_y) for p in (shown, estimated))
    near = int((away <= params.near_m).sum())
    hidden = int((maybe[np.isnan(away)] <= params.near_m + params.hidden_margin_m).sum())
    return {
        "source": "computed" if depth <= params.off_line_m else "computed_off_line",
        "depth_m": depth,
        "lateral_m": gk_y - _WIDTH / 2,
        "n_attackers_within_2m": near,
        "n_attackers_within_2m_max": near + hidden,
        "nearest_attacker_m": np.nanmin(away) if not np.isnan(away).all() else np.nan,
        "reads_estimate": reads_estimate,
    }


def _interventions(corners: pd.DataFrame, actions: pd.DataFrame) -> pd.Series:
    """The first claim, punch or pick-up of the other team from the kick of each corner to its ``t_outcome``: its kind,
    ``"none"`` where the provider names each one and there is none, else missing. An action with no period, time or
    team is none (ADR-141)."""
    empty = pd.Series(np.nan, index=corners.index)  # a table with no window columns, or of an earlier release
    acts = actions[actions["type_id"].isin(_INTERVENTIONS)]
    acts = pd.DataFrame(
        {
            "game": canonical_id_series(acts["game_id"]).to_numpy(),
            "period": float_values(acts["period_id"]),
            "team": canonical_id_series(acts["team_id"]).to_numpy(),
            "at": whole_micros(float_values(acts["time_seconds"])),
            "action_id": acts["action_id"].to_numpy(),
            "kind": acts["type_id"].map(_INTERVENTIONS).to_numpy(),
        }
    )
    own = pd.DataFrame(
        {
            "row": np.arange(len(corners)),
            "game": canonical_id_series(corners["game_id"]).to_numpy(),
            "period": float_values(corners["period_id"]),
            "own": canonical_id_series(corners["attacking_team_id"].astype(object)).to_numpy(),
            "t0": whole_micros(float_values(corners["t_kick"])),
            "t1": whole_micros(float_values(corners.get("t_outcome", empty))),
        }
    )
    pairs = own.merge(acts.dropna(), on=["game", "period"])
    pairs = pairs[pairs["at"].between(pairs["t0"], pairs["t1"]) & pairs["own"].notna() & pairs["own"].ne(pairs["team"])]
    first = pairs.sort_values(["at", "action_id"], kind="stable").drop_duplicates("row").set_index("row")["kind"]
    names = (
        corners.get("source_provider", empty).isin(_NAMES_INTERVENTIONS).to_numpy() & own.notna().all(axis=1).to_numpy()
    )
    return first.reindex(own["row"]).where(lambda kind: kind.notna() | ~names, "none")


@nan_safe_enrichment
def add_corner_gk(
    corners: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    actions: pd.DataFrame | None = None,
    params: CornerKeeperParams = _DEFAULT_KEEPER_PARAMS,
) -> pd.DataFrame:
    """Add the place of the defending keeper at the kick (``gk_setup_*``) and at the first touch (``gk_touch_*``).

    The first touch is ``first_contact_time`` of :func:`add_corner_windows` where a provider shows it, else
    ``t_kick_latest`` of :func:`identify_corners` (SkillCorner: the start of the first possession after the kick).
    The kick is ``t_kick_ball`` of :func:`add_corner_windows`, the kick that the ball shows, else ``t_kick``. Only DFL
    has it: there ``t_kick`` is the time of the event, and on 4 of 57 corners the ball leaves more than 1 s from it.
    A StatsBomb 360 picture gives the reading at the kick alone, with no upper bound.
    The touch of a SkillCorner corner with a kick needs the argument ``possessions`` of :func:`identify_corners`;
    without it ``gk_touch_source`` is ``"moment_not_known"``. The window of ``gk_detected_fraction`` then lies around
    the time 2 s after the kick (``no_touch_s`` of :class:`CornerKeeperParams`) in place of the touch.
    ``gk_*_source`` says why a reading is missing. ``gk_*_to_contact_m`` is the distance from the keeper at the moment
    to the place of the first touch. The own keeper of the corner's team is no near attacker and no nearest attacker.
    ``gk_*_reads_estimate`` is true where the reading rests on frames in which the provider placed the keeper and no
    camera saw them. A change or a displacement rests on an estimate where one of the two marks is true.

    ``actions`` gives ``gk_intervention`` and its type: a claim, a punch or a pick-up from the kick to ``t_outcome`` of
    :func:`add_corner_windows`. A save is none. It is False only for a provider whose events name each of them, else
    missing.

    Examples
    --------
    Read the keeper on an identified corner table::

        from silly_kicks.corners import add_corner_gk
        keeper = add_corner_gk(corners, frames)
    """
    out = corners.reset_index(drop=True)
    if "game_id" in frames.columns and len(out):  # a corner reads the frames of its own game
        game, by_game = canonical_id_series(out["game_id"]), group_rows(frames, "game_id")
        if game.nunique(dropna=False) > 1 or len(by_game.positions(game.iat[0])) < len(frames):
            parts = [
                add_corner_gk(own, by_game.get(name), actions=actions, params=params)
                for name, own in out.groupby(game, sort=False, dropna=False)
            ]
            return pd.concat(parts).sort_index().set_axis(corners.index).astype(CORNER_GK_COLUMNS)
    empty = pd.Series(np.nan, index=out.index)
    touch = out.get("first_contact_time", empty).fillna(out.get("t_kick_latest", empty))
    kick = out.get("t_kick_ball", empty).fillna(out["t_kick"])
    moments = {"setup": float_values(kick), "touch": float_values(touch)}
    ends = np.where(np.isnan(moments["touch"]), moments["setup"] + params.no_touch_s, moments["touch"])
    periods = float_values(out["period_id"])
    readings: dict[str, list[dict[str, object]]] = {
        moment: [{"source": "no_tracking" if k else "moment_not_known"} for k in np.isfinite(periods + times)]
        for moment, times in moments.items()
    }
    detected = np.full(len(out), np.nan)
    rate = pd.Series(float_values(frames["frame_rate"])).median() if "frame_rate" in frames.columns else np.nan
    # a row has the time of its frame, so a row with no time stays in its frame (ADR-141)
    frame_at = pd.Series(float_values(frames["time_seconds"])).groupby(
        [float_values(frames["period_id"]), frames["frame_id"].to_numpy()]
    )
    frames = frames.assign(time_seconds=frame_at.transform("median").to_numpy())
    # the place of the first touch: the ball at the contact, else the start of the possession, which has the direction
    # of the corner's team
    ball = frames[_flag(frames["is_ball"]).to_numpy() & frames["x"].notna().to_numpy()]
    ball_at = pd.MultiIndex.from_arrays(
        [float_values(ball["period_id"]), whole_micros(float_values(ball["time_seconds"]))]
    )
    ball = pd.DataFrame({"x": float_values(ball["x"]), "y": float_values(ball["y"])}).set_index(ball_at)
    contact_at = [float_values(out["period_id"]), whole_micros(float_values(out.get("first_contact_time", empty)))]
    contact = ball[~ball.index.duplicated()].reindex(pd.MultiIndex.from_arrays(contact_at)).to_numpy()
    start = np.column_stack([float_values(out.get(f"touch_{c}", empty)) for c in "xy"])

    players = frames[~_flag(frames["is_ball"]).to_numpy() & frames["x"].notna().to_numpy()].reset_index(drop=True)
    provider = detection_aware_provider(players)
    picture = len(players) > 0 and bool(players["source_provider"].eq("snapshot").all())
    if picture:  # an event has one picture: the reading takes the one of the kick, and a touch has none
        params = replace(params, window_frames=1, window_s=0.0, min_frames=1)
        moments["touch"] = ends = np.full(len(out), np.nan)
        readings["touch"] = [{"source": "no_tracking"}] * len(out)
        if "original_event_id" in players.columns:
            players = players[
                players["original_event_id"].isin(out.get("original_event_id", empty).dropna())
            ].reset_index(drop=True)
    rows = pd.DataFrame(
        {
            "period_id": float_values(players["period_id"]),
            "time": float_values(players["time_seconds"]),
            "team": canonical_id_series(players["team_id"].astype(object)),
            "player": canonical_id_series(players["player_id"].astype(object)),
            "keeper": _flag(players["is_goalkeeper"]).to_numpy(),
            "x": float_values(players["x"]),
            "y": float_values(players["y"]),
            "seen": True if provider is None else detected_mask(players["visibility"], provider=provider),
        }
    )
    rows = rows[rows["time"].notna()].sort_values(["period_id", "time"], kind="stable").reset_index(drop=True)
    by_period = group_rows(rows, "period_id")
    snapshots = FrameSnapshots(frames)
    teams, sides = out["attacking_team_id"], out["corner_side"].astype(object)
    for period in np.unique(periods[np.isfinite(periods)]):
        of_period = by_period.positions(period)
        if not len(of_period):
            continue
        # the rows are in time order, so the frames of a window are one slice (ADR-068)
        frame_times, first = np.unique(whole_micros(rows["time"].to_numpy()[of_period]), return_index=True)
        first = np.append(first, len(of_period))
        for moment, times in moments.items():
            for i in np.flatnonzero((periods == period) & np.isfinite(times)).tolist():
                rtl = snapshots._attacks_rtl(period, teams.iat[i])
                if rtl is None:
                    readings[moment][i] = {"source": "direction_unresolved"}
                    continue
                p, n = int(np.searchsorted(frame_times, whole_micros(times[i]))), params.window_frames
                near = np.arange(max(p - n, 0), min(p + n, len(frame_times)))
                away = np.abs(frame_times[near] - whole_micros(times[i]))
                near = near[np.argsort(away, kind="stable")[:n]]
                near = near[np.abs(frame_times[near] - whole_micros(times[i])) <= whole_micros(params.window_s)]
                if not len(near):
                    continue
                shown = rows.iloc[of_period[first[near.min()] : first[near.max() + 1]]]
                x, y = shown["x"], shown["y"]
                touch_x, touch_y = contact[i]
                if rtl:
                    x, y = _LENGTH - x, _WIDTH - y
                    touch_x, touch_y = _LENGTH - touch_x, _WIDTH - touch_y
                if np.isnan(touch_x):
                    touch_x, touch_y = start[i]
                if sides.iat[i] == "right":
                    y, touch_y = _WIDTH - y, _WIDTH - touch_y
                shown = shown.assign(x=x, y=y)
                reading = _reading(shown, canonical_id(teams.iat[i]), params, provider == "gradientsports")
                if "depth_m" in reading:
                    gk_x, gk_y = _LENGTH - reading["depth_m"], reading["lateral_m"] + _WIDTH / 2
                    reading["to_contact_m"] = np.hypot(gk_x - touch_x, gk_y - touch_y)
                if pd.isna(sides.iat[i]):  # no side: the near post is not known
                    reading["lateral_m"] = np.nan
                readings[moment][i] = reading
        for i in np.flatnonzero((periods == period) & np.isfinite(ends)).tolist():
            t = ends[i]
            a = int(np.searchsorted(frame_times, whole_micros(t - params.detected_before_s), side="left"))
            b = int(np.searchsorted(frame_times, whole_micros(t + params.detected_after_s), side="right"))
            shown = rows.iloc[of_period[first[a] : first[b]]]
            keeper = shown[shown["keeper"] & (shown["team"] != canonical_id(teams.iat[i]))]
            if keeper["player"].nunique() == 1:
                # a frame with no player row shows no keeper, so it counts: a window with no gap holds this number of
                # frames or one more. The window ends where the period ends
                opens, closes = frame_times[[0, -1]] / 1e6
                span = min(t + params.detected_after_s, closes) - max(t - params.detected_before_s, opens)
                detected[i] = keeper.loc[keeper["seen"], "time"].nunique() / np.maximum(
                    b - a, np.floor(rate * span + 1e-6)
                )
    for moment, found in readings.items():
        for column in CORNER_GK_COLUMNS:
            if column.startswith(f"gk_{moment}_"):
                values = [reading.get(column.removeprefix(f"gk_{moment}_"), np.nan) for reading in found]
                out[column] = pd.Series(values, index=out.index, dtype=object)
    out["gk_change_depth_m"] = out["gk_touch_depth_m"] - out["gk_setup_depth_m"]
    out["gk_change_lateral_m"] = out["gk_touch_lateral_m"] - out["gk_setup_lateral_m"]
    change = out[["gk_change_depth_m", "gk_change_lateral_m"]].to_numpy(dtype=np.float64)
    out["gk_displacement_m"] = np.hypot(change[:, 0], change[:, 1])
    if picture:  # a picture does not say whom it leaves out, so it gives no upper bound
        out["gk_setup_n_attackers_within_2m_max"] = pd.NA
    out["gk_detected_fraction"] = detected
    kind = _interventions(out, actions) if actions is not None else pd.Series(np.nan, index=out.index, dtype=object)
    out["gk_intervention_type"] = kind.to_numpy()
    out["gk_intervention"] = kind.ne("none").astype("boolean").mask(kind.isna()).to_numpy()
    out = out.astype(CORNER_GK_COLUMNS)
    out.index = corners.index
    return out


def compute_corner_gk_coverage(keeper: pd.DataFrame, *, min_fraction: float = 0.5) -> pd.DataFrame:
    """How well the camera shows the defending keeper at the corners of each match: one row for each ``game_id``.

    ``keeper`` is the table of :func:`add_corner_gk`. The median and the share read the corners that have a
    ``gk_detected_fraction``; ``n_corners_with_fraction`` counts them. A match with none has a missing median and share.

    Examples
    --------
    Find the matches whose keeper readings are too thin to use::

        from silly_kicks.corners import compute_corner_gk_coverage
        coverage = compute_corner_gk_coverage(keeper)
    """
    shown = float_values(keeper["gk_detected_fraction"])
    read = np.isfinite(shown)
    rows = pd.DataFrame(
        {
            "game_id": keeper["game_id"].to_numpy(),
            "game": canonical_id_series(keeper["game_id"]).to_numpy(),  # a game spelled two ways is one game (ADR-019)
            "shown": shown,
            "enough": np.where(read, shown >= min_fraction, np.nan),
        }
    )
    of_match = rows.groupby("game", sort=False, dropna=False)
    out = of_match.agg(
        game_id=("game_id", "first"),
        n_corners=("shown", "size"),
        n_corners_with_fraction=("shown", "count"),
        gk_detected_fraction_median=("shown", "median"),
        gk_detected_corner_share=("enough", "mean"),
    )
    return out.reset_index(drop=True)[list(CORNER_GK_COVERAGE_COLUMNS)].astype(CORNER_GK_COVERAGE_COLUMNS)
