"""add_corner_windows -- per-corner window timing + first-contact winner (TF-46, spec §6.2, ADR-146).

Additive enricher on the identification table. The window of a tracking corner starts ``init_lead_s`` before the kick.
Its target snapshot is ``min(t_firstcontact + target_contact_lead_s, t_kick + target_cap_s)``, with the first contact
(and its winner) from the shipped TF-79 ``first_contact_in_window``. With no contact in the window the target is the
cap ``t_kick + target_cap_s`` (winner ``<NA>`` -- NO GI fallback). ``first_possession_time`` is a GI diagnostic (NaN
unless ``gi`` is given). What each provider shows decides the rest:

- **The kicker's own contact is the kick**, so the first contact is another player's. By the Laws the kicker does not
  play the ball again before another player.
- **DFL:** the event comes before the kick, so the kick is read from the ball, near the event. Where the ball does not
  show it, the window has the time of the event. ``t_outcome`` stays on the event. ``t_kick_ball`` is that kick, and
  missing where no ball is read.
- **A frame in which the ball has no position** hides a contact (``ball_gap_samples``). Where such a frame lies in
  the window at or before the first contact found, or the window holds no contact and such a frame, the first contact
  is not known: ``target_snapshot_source`` is ``"first_contact_not_known"``, and ``t_target``, the first contact and
  the winner are missing. Frames with no ``is_ball`` column hold no ball row, so no such frame.
- **A window that no frame shows** (its period has no frame, or it lies before the first frame of its period or after
  the last one): the first contact is not known, as above (the rule of ``add_ball_contacts``, ADR-124). No frame
  shows the window of a corner with no period (ADR-141).
- **SkillCorner:** who touches the ball first cannot be read from broadcast tracking, so the target is the cap.
- **StatsBomb 360** (``corner_source == "sb360_event"``) has one picture for an event. ``t_init`` is the picture of the
  kick. ``t_target`` is the later picture of the team that is nearest to the cap, at most 1 s from it. Each is NaN where
  there is no such picture. One picture is never both.

The contact row (TF-79) carries no team, so ``winner_team_id`` is resolved from ``frames`` at the
contact frame. PURE (ADR-033); NaN-tolerant (ADR-003); ``frames`` positional-or-keyword, kwargs
keyword-only (ADR-078).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._missing import by_number, float_values, missing_rows, whole_micros
from silly_kicks._nan_safety import nan_safe_enrichment
from silly_kicks.id_compat import canonical_id, canonical_id_series, ids_match
from silly_kicks.spadl._restart_kicks import _FLAG_M, _release, _to_centre, _to_flag
from silly_kicks.tracking._ball_contact import (
    FirstContact,
    _no_frame_shows,
    ball_gap_samples,
    first_contact_in_window,
)

from ._columns import CORNER_WINDOW_COLUMNS
from ._config import CornerWindowParams

_DEFAULT_WINDOW_PARAMS = CornerWindowParams()
_SKILLCORNER = ("skillcorner_gi", "skillcorner_restart_marker")
_AROUND_EVENT_S = 5.0  # the kick of a DFL corner lies -1.4 to 3.6 s from its event (49 corners of 7 matches)
_FROM_CAP_S = 1.0  # the farthest picture from the cap that is the second one of a StatsBomb corner


def _team_of(frames: pd.DataFrame, frame_id, player_id, game_id=None) -> object:
    """Team of ``player_id`` at ``frame_id`` in ``frames`` (``<NA>`` if unresolved), in the game ``game_id`` when it
    is given and the frames hold ``game_id``: two games can share a frame id and a player id."""
    if player_id is None or pd.isna(player_id) or frame_id is None or pd.isna(frame_id):
        return pd.NA
    rows = frames["frame_id"] == frame_id
    if game_id is not None and "game_id" in frames.columns:
        rows = rows & ids_match(frames["game_id"], game_id)
    sub = frames.loc[rows, ["player_id", "team_id"]].reset_index(drop=True)
    if sub.empty:
        return pd.NA
    # NA-safe id compare (ADR-019): the ball row carries a <NA> player_id, so a raw ``==`` yields an
    # NA-bearing mask that crashes under boolean indexing. ids_match maps <NA> -> False.
    match = ids_match(sub["player_id"], player_id).to_numpy()
    team = sub["team_id"][match]
    return team.iloc[0] if len(team) else pd.NA  # the id as the frames spell it: to_numpy() makes 1 into 1.0


def _of(rows: pd.DataFrame, period: float, game: object) -> pd.DataFrame:
    """The rows of one period, and of the game ``game`` when it is given and the rows hold ``game_id``."""
    keep = float_values(rows["period_id"]) == period
    if game is not None and "game_id" in rows.columns:
        keep &= ids_match(rows["game_id"], game).to_numpy(dtype=bool)
    return rows[keep]


def _kick_at_flag(contacts: pd.DataFrame, ball: pd.DataFrame, t_event: float) -> float:
    """The time of the last contact at a corner flag near ``t_event`` that a release toward the centre spot follows,
    or NaN. ``contacts`` and ``ball`` are the rows of the corner's game and period, ``ball`` in time order."""
    at = float_values(contacts["time_seconds"])
    near = _to_flag(float_values(contacts["contact_x"]), float_values(contacts["contact_y"])) <= _FLAG_M
    near &= np.abs(whole_micros(at) - whole_micros(t_event)) <= whole_micros(_AROUND_EVENT_S)
    t, x, y = (float_values(ball.loc[~missing_rows(ball, "x", "y"), c]) for c in ("time_seconds", "x", "y"))
    for kick in np.sort(at[near])[::-1]:
        p = int(np.searchsorted(t, kick))
        if p < len(t) and (_to_centre(x[out := _release(t, x, y, p, p)], y[out]) < _to_centre(x[p], y[p])).any():
            return float(kick)
    return np.nan


def _pictures(frames: pd.DataFrame, t_kick: float, cap: float) -> tuple[float, float]:
    """The times of the two pictures of a StatsBomb corner in the ``frames`` of its team: the kick, and the later one
    that is nearest to the time ``cap``. NaN where there is none."""
    times = np.unique(float_values(frames["time_seconds"]))
    from_kick, from_cap = whole_micros(times) - whole_micros(t_kick), np.abs(whole_micros(times) - whole_micros(cap))
    later = np.flatnonzero((from_kick > 0) & (from_cap <= whole_micros(_FROM_CAP_S)))
    second = float(times[later[from_cap[later].argmin()]]) if len(later) else np.nan
    return t_kick if (from_kick == 0).any() else np.nan, second


@nan_safe_enrichment
def add_corner_windows(
    corners: pd.DataFrame,
    frames: pd.DataFrame,
    contacts: pd.DataFrame,
    *,
    params: CornerWindowParams = _DEFAULT_WINDOW_PARAMS,
    gi: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add the window + winner + timing-diagnostic columns to the corners table (new frame).

    Examples
    --------
    Enrich an identified corner table with TF-79 timing::

        from silly_kicks.corners import add_corner_windows
        windowed = add_corner_windows(corners, frames, contacts)
    """
    out = corners.copy()
    n = len(out)
    t_init = np.full(n, np.nan)
    t_target = np.full(n, np.nan)
    t_outcome = np.full(n, np.nan)
    first_contact_time = np.full(n, np.nan)
    first_possession_time = np.full(n, np.nan)
    t_kick_ball = np.full(n, np.nan)
    winner_team: list[object] = [pd.NA] * n
    winner_player: list[object] = [pd.NA] * n
    source: list[object] = [None] * n

    gi_lookup: dict[tuple, float] = {}
    if gi is not None and len(gi) > 0 and "start_time" not in gi.columns:
        # the tokens' period and time read once: numeric text is its number (ADR-141)
        gi_period, gi_time = float_values(gi["period_id"]), float_values(gi["time_seconds"])
        for pos, (_, g) in enumerate(gi.iterrows()):
            if np.isnan(gi_period[pos]) or np.isnan(gi_time[pos]):
                continue  # a token with no period or time matches no corner (ADR-141)
            # the game compares by canonical value: a game spelled one way here and another in the corners is one game
            key = (canonical_id(g["game_id"]), gi_period[pos], gi_time[pos])  # ADR-019
            gi_lookup[key] = float(gi_time[pos])

    # the ball samples with no position, read once; frames with no is_ball column hold no ball row, so none
    gaps = (
        ball_gap_samples(frames)
        if "is_ball" in frames.columns
        else pd.DataFrame({"period_id": [], "time_seconds": []}, dtype="float64")
    )
    src_col = out["corner_source"].astype(object)
    # a stored table of an earlier release does not name the kicker: no contact is then known to be the kick
    kicker = out["kicker_player_id"] if "kicker_player_id" in out.columns else pd.Series(pd.NA, index=out.index)
    ball = pd.DataFrame(columns=["period_id", "time_seconds", "x", "y"], dtype="float64")
    if {"is_ball", "x", "y"} <= set(frames.columns):
        ball = frames[_flag(frames["is_ball"]).to_numpy()]
    dfl = "source_provider" in frames.columns and bool(frames["source_provider"].eq("sportec").any())
    # the times that the frames show, each once; a missing period or time column shows none
    key = [c for c in frames.columns if c == "game_id"] + ["period_id", "time_seconds"]
    shown = frames.reindex(columns=key).drop_duplicates()
    periods = float_values(out["period_id"])  # a corner with no period stays: no contact and no winner (ADR-141)
    games = canonical_id_series(out["game_id"]).to_numpy()
    for i in range(n):
        t_kick = float(out["t_kick"].iloc[i])
        period = periods[i]
        game = out["game_id"].iloc[i] if "game_id" in out.columns else None  # the corner's own game's rows
        t_outcome[i] = t_kick + params.outcome_window_s
        if gi_lookup:
            key = (games[i], period, t_kick)
            if key in gi_lookup:
                first_possession_time[i] = gi_lookup[key]

        if src_col.iloc[i] == "sb360_event":
            own = _of(frames[ids_match(frames["team_id"], out["attacking_team_id"].iloc[i])], period, game)
            t_init[i], t_target[i] = _pictures(own, t_kick, t_kick + params.target_cap_s)
            source[i] = None if np.isnan(t_target[i]) else "sb360_event"
            continue

        found = FirstContact("no_contact", None)
        if src_col.iloc[i] not in _SKILLCORNER:
            others = contacts
            if contacts is not None and len(contacts):
                if dfl:
                    track = _of(ball, period, game).sort_values("time_seconds", key=by_number)
                    if not np.isnan(at := _kick_at_flag(_of(contacts, period, game), track, t_kick)):
                        t_kick = t_kick_ball[i] = at
                others = contacts[~ids_match(contacts["player_id"], kicker.iloc[i]).to_numpy(dtype=bool)]
            window = (period, t_kick, t_kick + params.outcome_window_s)
            found = first_contact_in_window(others, *window, ball_gaps=gaps, game_id=game)
            seen = whole_micros(float_values(_of(shown, period, game)["time_seconds"]))
            if _no_frame_shows(seen, *whole_micros(np.array(window[1:]))):
                found = FirstContact("not_known", None)
        t_init[i] = t_kick - params.init_lead_s
        if found.state == "not_known":  # no target time, no first contact, no winner
            source[i] = "first_contact_not_known"
        elif (contact := found.contact) is not None:
            t_fc = float(contact["time_seconds"])
            first_contact_time[i] = t_fc
            t_target[i] = min(t_fc + params.target_contact_lead_s, t_kick + params.target_cap_s)
            source[i] = "first_contact"
            winner_player[i] = contact["player_id"]
            winner_team[i] = _team_of(frames, contact["frame_id"], contact["player_id"], game)
        else:
            t_target[i] = t_kick + params.target_cap_s
            source[i] = None if np.isnan(t_kick) else "kick_plus_2s"  # no kick time: no window

    out["t_init"] = t_init
    out["t_target"] = t_target
    out["t_outcome"] = t_outcome
    out["first_contact_time"] = first_contact_time
    out["t_kick_ball"] = t_kick_ball
    out["first_possession_time"] = first_possession_time
    out["winner_team_id"] = pd.array(winner_team, dtype="object")
    out["winner_player_id"] = pd.array(winner_player, dtype="object")
    out["target_snapshot_source"] = pd.Series(source, index=out.index, dtype="object").astype("category")
    return out.astype({c: t for c, t in CORNER_WINDOW_COLUMNS.items() if c in out.columns})
