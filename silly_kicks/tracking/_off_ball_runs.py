"""Off-ball runs + line-break kernels (TF-4).

Novel implementations inspired by the OBSO framework (Spearman 2018).
Off-ball-runs: per-attacking-teammate displacement in the pre-action window.
Line-break: action destination vs opposing team's defensive line geometry.

See NOTICE for full bibliographic citations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._frame_index import group_rows
from silly_kicks._missing import float_values, frame_times, measured_times, numeric_key, time_range, warn_left_out
from silly_kicks.id_compat import (
    align_join_keys,
    canonical_id,
    canonical_id_series,
    ids_differ,
    ids_equal,
)

from ._action_orientation import (
    _acting_team_attacks_rtl,
    _shootout_only_periods,
    acting_team_attacks_rtl,
    validate_ltr_labels,
    validate_period_directions,
)
from ._gk_resolve import GoalMap
from ._link_identity import pointers_with_action_columns

_OFF_BALL_RUNS_COLS = [
    "n_off_ball_runners_pre_window",
    "max_off_ball_run_displacement_pre_window",
    "mean_off_ball_run_speed_pre_window",
    "n_off_ball_runners_toward_goal_pre_window",
]

_LINE_BREAK_COLS = [
    "line_break",
    "n_attackers_behind_line",
]


def _validate_ltr(frames: pd.DataFrame) -> None:
    """Raise ``ValueError`` if the labels of ``frames`` are not period-normalized, or if a team contradicts itself."""
    validate_ltr_labels(frames, caller="_off_ball_runs")
    # ADR-041: reject only a team that CONTRADICTS ITSELF (both directions in one period).
    # A uniform or all-null column is deliberately accepted -- it means unoriented, or a
    # different convention (snapshot frames are already action-LTR), not an error.
    validate_period_directions(frames, caller="_off_ball_runs")


def _prepare_run_candidates(sliced: pd.DataFrame) -> pd.DataFrame:
    """Shared TF-4 / TF-35 off-ball-run CANDIDACY (ADR-042; 3rd-consumer extraction).

    Keeps same-team-as-actor, non-actor, non-goalkeeper rows and drops dead-ball frames. A row with no
    position (no ``x`` or no ``y``) STAYS and is marked ``_blank``: it is a missing sample of the candidate's
    run, never a run of the other samples (ADR-143 point 7). Expects ``sliced`` to already carry
    ``action_team_id`` / ``actor_player_id`` (the actor merge) and to have had ball rows removed.

    Action-level dead-ball tagging and the ``<2 frames`` skip stay loop-local in each
    consumer -- only this leaf predicate is shared, which is what the identity gate
    between the two implementations then has to sentinel.

    Extracted rather than duplicated because ADR-041/042 makes this the THIRD consumer
    (the TF-4 kernel, TF-35's ``detect_off_ball_runs``, and the gate that compares them),
    and the house rule triggers extraction at three.
    """
    teammates = sliced[
        ids_equal(sliced["team_id"], sliced["action_team_id"]).to_numpy()
        & ids_differ(sliced["player_id"], sliced["actor_player_id"]).to_numpy()
        & (~_flag(sliced["is_goalkeeper"])).to_numpy()
    ].copy()
    if "ball_state" in teammates.columns:
        teammates = teammates[teammates["ball_state"] != "dead"]
    teammates["_blank"] = (teammates["x"].isna() | teammates["y"].isna()).to_numpy()
    return teammates


def _off_ball_runs_kernel(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    home_team_id: int | str | None = None,
    pre_seconds: float = 1.5,
    min_displacement_m: float = 3.0,
) -> pd.DataFrame:
    """Per-action off-ball-run metrics for attacking teammates.

    Returns DataFrame aligned with actions.index, columns: _OFF_BALL_RUNS_COLS. An action with no time has the
    values that are the same at each moment of its range (ADR-141).
    """
    from .utils import _slice_periods

    n_actions = len(actions)
    # a frame row whose frame holds no time is no sample of a run (ADR-141): the caller is told how many. A row
    # with no time in a frame whose other rows hold one takes the frame's time.
    frame_keys = [c for c in ("game_id", "period_id", "frame_id") if c in frames.columns]
    seconds = frame_times(frames, frame_keys, float_values(frames["time_seconds"]))
    warn_left_out(
        ~_flag(frames["is_ball"]).to_numpy() & np.isnan(seconds),
        "time_seconds",
        where="the off-ball runs",
    )
    empty = pd.DataFrame(
        {
            "n_off_ball_runners_pre_window": pd.array([pd.NA] * n_actions, dtype="Int64"),
            "max_off_ball_run_displacement_pre_window": np.full(n_actions, np.nan),
            "mean_off_ball_run_speed_pre_window": np.full(n_actions, np.nan),
            "n_off_ball_runners_toward_goal_pre_window": pd.array([pd.NA] * n_actions, dtype="Int64"),
        },
        index=actions.index,
    )

    if n_actions == 0 or len(frames) == 0:
        return empty

    _validate_ltr(frames)

    # Partition by game_id to prevent period_id collisions across games
    # ADR-068: build the per-game lookup ONCE instead of re-filtering `frames` per game (replaces a
    # raw `==` mask -> group_rows canonicalizes the key per ADR-019; byte-identical on aligned dtypes).
    frame_groups = group_rows(frames, "game_id")
    # The period and the time read once for the call (ADR-141): each game takes its rows of them by position, for its
    # window slice (slice_around_event's rows), its rows with no time and its orientation's shoot-out test.
    labels, actions = actions.index, actions.reset_index(drop=True)  # a game gives its rows back by their place
    by_game = actions.groupby("game_id", sort=False)
    game_rows = by_game.indices
    action_ids = actions["action_id"].to_numpy()
    a_periods, a_times = float_values(actions["period_id"]), measured_times(actions).to_numpy()
    f_periods, f_times = float_values(frames["period_id"]), float_values(frames["time_seconds"])
    results = []
    for game_id, game_actions in by_game:
        game_frames = frame_groups.get(game_id)
        if game_frames.empty:
            continue

        rows, f_rows = game_rows[game_id], frame_groups.positions(game_id)
        parts = _slice_periods(
            action_ids[rows],
            a_periods[rows],
            a_times[rows],
            game_frames,
            f_periods[f_rows],
            f_times[f_rows],
            pre_seconds,
            0.0,
            keep_time_read=True,
        )
        sliced = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if sliced.empty:
            continue

        # Extract dead-ball state from sliced BEFORE removing ball rows
        action_end_ball_state: dict = {}
        if "ball_state" in game_frames.columns:
            ball_in_window = sliced[_flag(sliced["is_ball"])]
            if not ball_in_window.empty:
                abs_offset = ball_in_window["time_offset_seconds"].abs()
                closest_idx = abs_offset.groupby(ball_in_window["action_id"]).idxmin()
                closest = ball_in_window.loc[closest_idx]
                dead_actions = closest.loc[closest["ball_state"] == "dead", "action_id"]
                action_end_ball_state = {aid: "dead" for aid in dead_actions}

        # NOW remove ball rows, and each row whose frame holds no time: it is no sample of a run (ADR-141). The
        # other rows keep their frame's time in `_slice_frame_time`, the order of each player's run below.
        sliced = sliced[~_flag(sliced["is_ball"]) & ~np.isnan(sliced["_slice_frame_time"].to_numpy())].copy()

        # Build per-action teammate displacements
        actor_id_per_action = game_actions[["action_id", "player_id", "team_id"]].rename(
            columns={"player_id": "actor_player_id", "team_id": "action_team_id"}
        )
        sliced = sliced.merge(actor_id_per_action, on="action_id", how="left")

        teammates = _prepare_run_candidates(sliced)

        # Compute per (action_id, player_id): first and last position
        # Use positional arrays to avoid .at assignment issues with Int64 dtype
        n_game = len(game_actions)
        n_runners_arr = np.full(n_game, np.nan)
        max_disp_arr = np.full(n_game, np.nan)
        mean_speed_arr = np.full(n_game, np.nan)
        toward_goal_arr = np.full(n_game, np.nan)

        # Build positional lookup: action_id -> positional index in game_actions
        aid_to_pos = {aid: pos for pos, aid in enumerate(game_actions["action_id"].values)}
        # Single orientation authority (ADR-028 / ADR-041), keyed by action_id: the frames'
        # own team_attacking_direction. Safe to rely on now that validate_period_directions
        # rejects mislabelled frames -- before that guard, uniform-"ltr" frames made this
        # silently report "no flip" for the away team.
        flip_by_action = dict(
            zip(
                game_actions["action_id"].to_numpy(),
                _acting_team_attacks_rtl(game_actions, game_frames, quiet=_shootout_only_periods(a_periods[rows])),
                strict=False,
            )
        )

        # Actions that appear in the sliced data are "linked" — if they have no
        # teammates in the groupby they should get 0 runners (not NaN).
        linked_aids = set(sliced["action_id"].unique())
        for aid in linked_aids:
            if action_end_ball_state.get(aid) == "dead":
                continue
            if aid in aid_to_pos:
                pos = aid_to_pos[aid]
                n_runners_arr[pos] = 0
                toward_goal_arr[pos] = 0

        for aid, action_group in teammates.groupby("action_id", sort=False):
            # Check dead-ball at action time
            if action_end_ball_state.get(aid) == "dead":
                continue  # stays NaN

            if aid not in aid_to_pos:
                continue
            pos = aid_to_pos[aid]

            # Toward-goal from the SINGLE orientation authority (ADR-028 / ADR-041): the
            # frames' own team_attacking_direction, not home/away identity.
            #
            # HONEST FRAMING: this buys CONSISTENCY, not correctness. On correctly-labelled
            # frames the two authorities already agree; on UNORIENTED frames (all-null
            # direction) both are arbitrary -- identity-keying flips the away team on a
            # frame that never claimed an orientation, and this returns False. TF-4 was the
            # last module keyed on identity while acting_team_attacks_rtl already had 7
            # production call sites, so aligning it removes a divergence; it does not fix
            # wrong numbers. Behaviour on unoriented frames is pinned by
            # test_off_ball_runs_orientation.py so it is documented, not incidental.
            #
            # PER-COLUMN, not per-row (4.80.0): direction feeds `toward_goal` and NOTHING else --
            # runner count, max displacement and mean speed are displacement MAGNITUDES and are
            # invariant under the flip. So an unresolved direction NaNs that one column and
            # leaves the other three, rather than discarding three valid metrics. The `False`
            # below is never read when unresolved; it only keeps the loop's arithmetic total.
            _flip = flip_by_action.get(aid)
            _direction_resolved = not pd.isna(_flip)
            attacks_rtl = bool(_flip) if _direction_resolved else False

            per_player = action_group.sort_values("_slice_frame_time").groupby("player_id", sort=False)

            runners = 0
            toward_goal = 0
            displacements: list[float] = []
            incomplete = False

            for _pid, player_frames in per_player:
                if len(player_frames) < 2:
                    continue
                blank = player_frames["_blank"].to_numpy()
                if blank[0] or blank[-1]:
                    # a first or last sample with no position: the displacement is unknown, so this teammate can
                    # neither be a runner nor not be one, and the action's four columns are missing (ADR-143
                    # point 7). A middle blank keeps the displacement, which reads the first and last sample only.
                    incomplete = True
                    break
                x_start = float(player_frames["x"].iloc[0])
                y_start = float(player_frames["y"].iloc[0])
                x_end = float(player_frames["x"].iloc[-1])
                y_end = float(player_frames["y"].iloc[-1])
                disp = float(np.sqrt((x_end - x_start) ** 2 + (y_end - y_start) ** 2))
                if disp >= min_displacement_m:
                    runners += 1
                    displacements.append(disp)
                    # dx in the acting team's OWN attacking sense (action-LTR).
                    dx = -(x_end - x_start) if attacks_rtl else (x_end - x_start)
                    if dx > 0:
                        toward_goal += 1

            if incomplete:
                n_runners_arr[pos] = toward_goal_arr[pos] = np.nan  # the pre-set 0 of a linked action goes too
                continue
            n_runners_arr[pos] = runners
            # NaN -> pd.NA in the Int64 pack below: "direction unknown", never a confident 0.
            toward_goal_arr[pos] = toward_goal if _direction_resolved else np.nan
            if displacements:
                max_disp_arr[pos] = max(displacements)
                # Note: this is mean(displacement) / window_duration, not
                # mean(displacement_i / observed_duration_i). For continuous
                # tracking data (all players visible throughout) the two are
                # equivalent. The denominator is the fixed window, making the
                # metric a "displacement rate across the pre-window."
                mean_speed_arr[pos] = float(np.mean(displacements)) / pre_seconds

        game_out = pd.DataFrame(
            {
                "n_off_ball_runners_pre_window": pd.array(
                    [pd.NA if np.isnan(v) else int(v) for v in n_runners_arr], dtype="Int64"
                ),
                "max_off_ball_run_displacement_pre_window": max_disp_arr,
                "mean_off_ball_run_speed_pre_window": mean_speed_arr,
                "n_off_ball_runners_toward_goal_pre_window": pd.array(
                    [pd.NA if np.isnan(v) else int(v) for v in toward_goal_arr], dtype="Int64"
                ),
            },
            index=game_actions.index,
        )
        results.append(game_out)

    if not results:
        return empty

    out = pd.concat(results).reindex(actions.index).set_axis(labels, axis=0)
    first, last = time_range(actions)
    for r in np.flatnonzero(np.isnan(float_values(actions["time_seconds"])) & ~np.isnan(first)):
        near = frame_groups.positions(actions["game_id"].iloc[r])
        near = near[(f_periods[near] == a_periods[r]) & (seconds[near] <= last[r])]
        near = near[seconds[near] >= first[r] - pre_seconds]
        # The window holds other frames only from a moment at which it gains one, or just after it loses one.
        moments = np.unique(np.concatenate([[first[r]], seconds[near], seconds[near] + pre_seconds + 1e-6]))
        moments = moments[(moments >= first[r]) & (moments <= last[r])]
        for at in (moments[::64], moments):  # a few first: most ranges hold two that differ
            there = actions.iloc[np.full(len(at), r)].assign(action_id=np.arange(len(at)), time_seconds=at)
            there = there.reset_index(drop=True)
            runs = _off_ball_runs_kernel(
                there, frames.iloc[near], pre_seconds=pre_seconds, min_displacement_m=min_displacement_m
            )
            same = np.flatnonzero(runs.nunique(dropna=False) == 1)
            if not len(same):
                break
        out.iloc[r, same] = runs.iloc[0, same]
    return out


def _line_break_kernel(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    goal_map: GoalMap,
    n: int = 4,
    links: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per-action line-break detection and attacker count behind defensive line.

    Returns DataFrame aligned with actions.index, columns: _LINE_BREAK_COLS.
    """
    from ._defensive_line import compute_defensive_line
    from ._gk_resolve import GoalEndUnresolvedError
    from .utils import link_actions_to_frames

    n_actions = len(actions)
    empty = pd.DataFrame(
        {
            "line_break": pd.array([pd.NA] * n_actions, dtype="boolean"),
            "n_attackers_behind_line": pd.array([pd.NA] * n_actions, dtype="Int64"),
        },
        index=actions.index,
    )

    if n_actions == 0 or len(frames) == 0:
        return empty

    # Compute defensive line for all frames (ONCE). An unresolvable defended end -- e.g. a
    # NaN-team_id "team" of unassigned/false-positive tracking detections -- raises
    # GoalEndUnresolvedError. Mirror add_defensive_line's edge policy (and this kernel's own
    # `dl.empty`/`linked.empty` guards below) by NaN-degrading to `empty`, not raising uncaught
    # through the three public callers (add_line_break threshold, add_off_ball_context, the
    # off_ball_context_xfns transformer).
    try:
        dl = compute_defensive_line(frames, goal_map=goal_map, n=n)
    except GoalEndUnresolvedError:
        return empty
    # Direction per ACTION from the single orientation authority (ADR-028/041), resolved
    # ONCE here at the edge; the two sites below consume the resolved bool.
    _flip_by_row = acting_team_attacks_rtl(actions, frames).to_numpy(dtype=object)  # by action ROW
    if dl.empty:
        return empty

    # Link actions to frames
    if links is not None:
        pointers = links
    else:
        pointers, _report = link_actions_to_frames(actions, frames)
    linked = pointers[pointers["frame_id"].notna()].copy()
    if linked.empty:
        return empty

    linked["frame_id_int"] = linked["frame_id"].astype("int64")

    # Each pointer reads its action's team_id, end_x, period_id, game_id BY POSITION (action_row;
    # spec 2026-11-08 tracking-batch section 4.9 W9.4), never by action_id
    linked = pointers_with_action_columns(actions, linked, ["team_id", "end_x", "period_id", "game_id"])

    # Join with defensive-line data: match on (game_id, period_id, frame_id)
    # Align id-valued join keys (incl. the frame_id_int<->frame_id pair) so a string-id caller
    # does not raise on the merge (ADR-019).
    linked["period_id"] = float_values(linked["period_id"])
    dl = dl.assign(period_id=float_values(dl["period_id"]))
    linked, dl = align_join_keys(linked, dl, ["game_id", "period_id", ("frame_id_int", "frame_id")])
    merged = linked.merge(
        dl,
        left_on=["game_id", "period_id", "frame_id_int"],
        right_on=["game_id", "period_id", "frame_id"],
        how="left",
        suffixes=("_action", "_dl"),
    )
    # Keep only rows where dl team != action team (opposing team's line)
    opposing = merged[ids_differ(merged["team_id_dl"], merged["team_id_action"])].copy()
    opposing = opposing.drop_duplicates("action_row", keep="first")

    # Use positional arrays to avoid .at assignment issues with nullable dtypes
    n_act = len(actions)
    line_break_arr = np.full(n_act, np.nan)  # will map to boolean
    n_behind_arr = np.full(n_act, np.nan)  # will map to Int64

    # Pre-build grouped dict for O(1) frame-player lookups. Canonicalize the id-valued group
    # keys (game_id, team_id) so the lookup matches the action-side key regardless of caller
    # dtype (ADR-019; replaces the prior game_id-only isinstance/astype workaround).
    non_ball_non_gk = frames[(~_flag(frames["is_ball"])) & (~_flag(frames["is_goalkeeper"]))].copy()
    non_ball_non_gk["_gid_key"] = canonical_id_series(non_ball_non_gk["game_id"])
    non_ball_non_gk["_team_key"] = canonical_id_series(non_ball_non_gk["team_id"])
    non_ball_non_gk["_period_key"] = float_values(non_ball_non_gk["period_id"])  # as the join reads the period
    non_ball_non_gk["_frame_key"] = numeric_key(non_ball_non_gk["frame_id"])  # as the lookup's int frame reads it
    frame_groups: dict = dict(
        iter(non_ball_non_gk.groupby(["_gid_key", "_period_key", "_frame_key", "_team_key"], sort=False))
    )

    for _, row in opposing.iterrows():
        pos = int(row["action_row"])

        def_line_x = row["defensive_line_x"]
        if pd.isna(def_line_x):
            continue  # stays pd.NA

        action_team = row["team_id_action"]
        end_x = row["end_x"]

        # Coordinate-frame resolution, keyed on DIRECTION not identity (ADR-051 D3).
        # ⚠ This un-mirrors the line the PRODUCER emitted, so it must move together with
        # `compute_defensive_line`: re-keying the producer while leaving this identity-keyed
        # would MOVE the bug rather than fix it, with `line_break` and
        # `n_attackers_behind_line` as the affected outputs.
        _flip = _flip_by_row[pos]
        if pd.isna(_flip):
            # Unresolved direction -> stays pd.NA, the same route a NaN defensive line takes
            # above. Unlike the pre-window metrics, BOTH outputs here depend on the flip
            # (`line_break` via the un-mirrored line, `n_attackers_behind_line` via the
            # comparison sense), so there is no column left to emit honestly.
            continue
        _attacks_rtl = bool(_flip)
        spadl_def_line_x = (105.0 - def_line_x) if _attacks_rtl else def_line_x

        # Line-break: end_x > spadl_def_line_x (both in action-team SPADL frame)
        line_break_arr[pos] = 1.0 if end_x > spadl_def_line_x else 0.0

        # Count attackers behind line — O(1) lookup from pre-built dict
        frame_id = int(row["frame_id_int"])
        period_id = row["period_id"]
        game_id_val = row["game_id"]
        key = (canonical_id(game_id_val), period_id, frame_id, canonical_id(action_team))
        frame_players = frame_groups.get(key, pd.DataFrame())

        if frame_players.empty:
            n_behind_arr[pos] = 0
            continue
        if frame_players["x"].isna().any():
            # an attacker with no position is not "not behind": the count is missing (ADR-143 point 7;
            # the zone-density rule); `line_break` reads only the line and the action, so it stays
            continue

        # In tracking coords, keyed on DIRECTION not identity (ADR-051 D3):
        # a team attacking left-to-right has attackers "behind" the line at tracking
        # x > defensive_line_x; one attacking right-to-left, at x < defensive_line_x.
        if _attacks_rtl:
            behind_mask = frame_players["x"] < def_line_x
        else:
            behind_mask = frame_players["x"] > def_line_x

        n_behind_arr[pos] = int(behind_mask.sum())

    return pd.DataFrame(
        {
            "line_break": pd.array([pd.NA if np.isnan(v) else bool(v) for v in line_break_arr], dtype="boolean"),
            "n_attackers_behind_line": pd.array(
                [pd.NA if np.isnan(v) else int(v) for v in n_behind_arr], dtype="Int64"
            ),
        },
        index=actions.index,
    )
