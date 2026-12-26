"""Batch orchestration: actions -> long-form defensive-credit rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from silly_kicks._frame_index import group_rows
from silly_kicks._missing import missing_rows
from silly_kicks.id_compat import ids_differ, ids_isin
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import goal_mask
from silly_kicks.spadl.utils import _chronological_order
from silly_kicks.tracking._action_orientation import acting_team_attacks_rtl
from silly_kicks.tracking._link_identity import (
    assemble_by_game,
    iter_games,
    pointers_by_action_row,
    remap_links,
    require_links_bound,
)
from silly_kicks.tracking.utils import link_actions_to_frames

from ._chaining import possession_tables, with_possessions
from ._line_break_signal import precompute_line_break_between_lines
from ._params import DEFENSIVE_CREDIT_RULES, RULE_FAILED_MARKING_THROUGH_BALL, DefensiveCreditParams
from ._rules import RULE_REGISTRY, CreditRow, RuleContext

#: The long form's declared columns and dtypes, applied in one step to every result (rows or none): the dtypes do not
#: depend on which rules fired, on the number of games or on the input id kinds. Ids are ``object`` (they keep the
#: value and kind of their source row). The last three columns (ADR-077) are the per-credit resolution anchor
#: (action-LTR) and the box-aware search radius the FOV companion rebuilds each credit's region from.
_LONG_COLUMNS: dict[str, str] = {
    "game_id": "object",
    "period_id": "int64",
    "action_id": "object",
    "player_id": "object",
    "team_id": "object",
    "rule": "object",
    "signed_value": "float64",
    "anchor_type": "object",
    "frame_id": "Int64",
    "sizing": "object",
    "resolution": "object",
    "origin_x": "float64",
    "origin_y": "float64",
    "region_radius": "float64",
}

_SHOT_TYPE = spadlconfig.actiontype_id["shot"]


def _ensure_on_target(
    act: pd.DataFrame, frames: pd.DataFrame, pointers: pd.DataFrame, on_target_column: str
) -> pd.DataFrame:
    """Attach a nullable-boolean ``_on_target`` per action (P-1). The rules read it for open-play shots only: the
    narrowing is ``_rules._on_target_state``'s.

    Goal (result success) -> True. Else the injected ``on_target_column`` if present, else the
    frame-based TF-48 ``shot_on_target_derived`` fallback (reuses the ONE link via ``links=pointers``).
    ``pd.NA`` stays NA (unknown) -> the pressure rules do not fire, so a saved shot is never mis-signed.
    """
    act = act.copy()
    if on_target_column in act.columns:
        base = pd.array(act[on_target_column], dtype="boolean")  # type: ignore[reportCallIssue, reportArgumentType]
    else:
        from silly_kicks.tracking.features import add_shot_goalmouth

        gm = add_shot_goalmouth(act, frames, links=pointers)
        col = (
            gm["shot_on_target_derived"]
            if "shot_on_target_derived" in gm.columns
            else pd.Series(pd.NA, index=act.index)
        )
        base = pd.array(col, dtype="boolean")  # type: ignore[reportCallIssue, reportArgumentType]
    is_open_play_shot = act["type_id"].eq(_SHOT_TYPE).to_numpy()
    is_goal = goal_mask(act).to_numpy(dtype=bool) & is_open_play_shot
    base[is_goal] = True  # a scored shot is on-target
    act["_on_target"] = base
    return act


def compute_defensive_credits(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    xg_column: str,
    xt,
    blocked_column: str = "shot_blocked",
    on_target_column: str = "shot_on_target_derived",
    links: pd.DataFrame | None = None,
    params: DefensiveCreditParams | None = None,
) -> pd.DataFrame:
    """Long-form: one row per (triggering action, credited player, rule). Pure. Each column has one declared dtype
    (``_LONG_COLUMNS``; the ids are ``object``), whatever the rows, the number of games or the input id kinds.

    Examples
    --------
    Per-defender signed credit rows (needs a fitted ``ExpectedThreat`` and an injected per-shot xG)::

        credits = compute_defensive_credits(actions, frames, xg_column="xg", xt=xt)
        credits.groupby("player_id")["signed_value"].sum()  # per-player rollup

    The credits are computed one game at a time (``iter_games``; spec 2026-11-08 tracking-batch section
    4.9 W9.4), and the rows are in game order: an ``action_id`` or a ``frame_id`` that two games share
    cannot cross over. ``links`` must be built from exactly this ``actions`` frame, in this row order.
    """
    return _compute_credit_rows(
        actions,
        frames,
        xg_column=xg_column,
        xt=xt,
        blocked_column=blocked_column,
        on_target_column=on_target_column,
        links=links,
        params=params,
    )[0]


def _compute_credit_rows(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    xg_column: str,
    xt,
    blocked_column: str = "shot_blocked",
    on_target_column: str = "shot_on_target_derived",
    links: pd.DataFrame | None = None,
    params: DefensiveCreditParams | None = None,
) -> tuple[pd.DataFrame, list]:
    """``compute_defensive_credits``' long form, and the ids of the actions that a rule could credit and cannot decide
    (an input that it reads after its event gates is missing; ADR-141, line B). The aggregate reads both."""
    require_links_bound(actions, links)  # W9.5: caller links bind to `actions`
    params = params or DefensiveCreditParams()
    parts: list[pd.DataFrame] = []
    undetermined: list = []
    for rows, game_actions, game_frames in iter_games(actions, frames):
        # W9.5: the caller's links follow the game subset, and then the possession re-sort below
        order = _chronological_order(game_actions)
        act = with_possessions(game_actions).reset_index(drop=True)
        game_links = remap_links(remap_links(links, rows, game_actions), order, act)
        pointers = game_links if game_links is not None else link_actions_to_frames(act, game_frames)[0]
        long, game_undetermined = _credit_rows_one_game(
            act,
            game_frames,
            pointers,
            xg_column=xg_column,
            xt=xt,
            blocked_column=blocked_column,
            on_target_column=on_target_column,
            params=params,
        )
        parts.append(long)
        undetermined.extend(game_undetermined)
    return (parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)), undetermined


def _credit_rows_one_game(
    act: pd.DataFrame,
    frames: pd.DataFrame,
    pointers: pd.DataFrame,
    *,
    xg_column: str,
    xt,
    blocked_column: str,
    on_target_column: str,
    params: DefensiveCreditParams,
) -> tuple[pd.DataFrame, list]:
    """The long-form credit rows of ONE game, and the ids of its actions that a rule could credit and cannot decide.
    ``act`` is that game's actions with ``possession_id``, in the possession sort order with a fresh index, and
    ``pointers`` are its pointers, built on ``act``."""
    act = _ensure_on_target(act, frames, pointers, on_target_column)  # P-1: attach _on_target (tri-state)
    fid_by_pos = pointers_by_action_row(act, pointers)["frame_id"].to_numpy()  # by action ROW (W9.4)
    # spec W9.4: a frame is (period_id, frame_id) inside one game; a provider can repeat frame_id across periods
    pid_by_pos = act["period_id"].to_numpy()
    flip_series = acting_team_attacks_rtl(act, frames)  # ONE reprojection decision per action

    enabled = [r for r in DEFENSIVE_CREDIT_RULES if r in params.rules]
    # Item 3: precompute the between_lines line-break signal ONCE (threading the single link via
    # fid_by_pos); skip the Ward-clustering cost entirely when the rule is disabled (Q8).
    if RULE_FAILED_MARKING_THROUGH_BALL in enabled:
        line_break_between_lines = precompute_line_break_between_lines(
            # fillna(False) is safe HERE and only here: an action whose direction is unresolved
            # takes the unlinked route in the loop below (linked=False), and the through-ball rule
            # reads the precomputed entry of a linked action only, so that entry is never read.
            # Passing the nullable array instead would push the NA into a numpy boolean context
            # inside the Ward clustering.
            act,
            frames,
            fid_by_pos=fid_by_pos,
            flip_by_pos=flip_series.fillna(False).to_numpy(dtype=bool),
            period_by_pos=pid_by_pos,
        )
    else:
        line_break_between_lines = pd.array([pd.NA] * len(act), dtype="boolean")
    # ADR-068: build the per-frame lookup ONCE (keyed on (period_id, frame_id), spec W9.4, matching
    # resolve_responsible_defenders' filter exactly) instead of re-scanning `frames` per action x per rule.
    frame_groups = group_rows(frames, ("period_id", "frame_id"))
    chains = possession_tables(act)
    rows: list[CreditRow] = []
    undetermined: list = []
    for idx in range(len(act)):
        fid = fid_by_pos[idx]
        fid = None if pd.isna(fid) else int(fid)
        # An action whose direction does not resolve takes the route of an action with no linked frame. Every
        # geometric rule reads the direction (lane blocking, proximity, between-lines), so no rule reads its frame: a
        # rule that needs the defenders or the between-lines signal cannot decide the action and records it in
        # `undetermined` (ADR-141, line B), and a rule that reads the actions only keeps its rows. The rows keep the
        # frame that the action links to.
        oriented = not pd.isna(flip_series.iloc[idx])
        readable = fid is not None and oriented
        ctx = RuleContext(
            actions=act,
            # an action with no linked frame has no defenders: the frames of the rest of its game are not its own
            frames=frames if readable else frames.iloc[:0],
            idx=idx,
            xg_column=xg_column,
            xt=xt,
            blocked_column=blocked_column,
            params=params,
            frame_id=fid,
            acting_team_id=act.iloc[idx]["team_id"],
            flip=oriented and bool(flip_series.iloc[idx]),
            line_break_between_lines=line_break_between_lines,
            frame_groups=frame_groups,
            period_id=pid_by_pos[idx],
            linked=readable,
            chains=chains,
        )
        for rule_name in enabled:
            rows.extend(RULE_REGISTRY[rule_name](ctx))
        if ctx.undetermined:
            undetermined.append(act["action_id"].iloc[idx])

    return _to_long_form(rows, act), undetermined


def _to_long_form(rows: list[CreditRow], act: pd.DataFrame) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(_LONG_COLUMNS)).astype(_LONG_COLUMNS)
    df = pd.DataFrame([r.__dict__ for r in rows])  # period_id is NOT per-credit -> merge it
    df = df.merge(act[["action_id", "period_id"]].drop_duplicates("action_id"), on="action_id", how="left")
    return df[list(_LONG_COLUMNS)].astype(_LONG_COLUMNS).reset_index(drop=True)  # a missing column raises


def _aggregate_defensive_credit(
    actions,
    frames,
    *,
    xg_column,
    xt,
    blocked_column="shot_blocked",
    on_target_column="shot_on_target_derived",
    links=None,
    params=None,
    visible_area=None,
    credit_rows=_compute_credit_rows,
) -> pd.DataFrame:
    """actions + per-action aggregate columns (defending-team-scoped). Pure -- returns a NEW frame.
    ``credit_rows`` makes the long-form rows of one game and the ids of its undetermined actions; the atomic twin
    passes its own ``_compute_credit_rows_atomic`` and so shares this body, which assembles on the caller's frame
    (ADR-096).

    No ``home_team_id`` (P-2): the defending/attacking split derives from ``team_id != acting-team``
    and reprojection uses ``acting_team_attacks_rtl``, so a home_team_id would be a dead required param.

    When ``visible_area`` (an ``action_id`` -> polygon table) is supplied, TWO additional
    companion columns are appended -- ``defensive_credit_observed_fraction`` /
    ``defensive_credit_observed_source`` -- the mode-aware FOV-observability rollup over the SAME
    defending credit set (ADR-077, Task 6). OPT-IN and additive: net/plus/minus/n are byte-identical.
    """
    params = params or DefensiveCreditParams()  # resolve ONCE (byte-identical) so the rollup below
    # and compute_defensive_credits share the exact lane geometry the FOV corridor is rebuilt from.
    # One game at a time (W9.4): the rollup keys on action_id, which names one action only inside a game.
    parts: list[tuple[np.ndarray, pd.DataFrame]] = []
    for rows, game_actions, game_frames in iter_games(actions, frames):
        game_links = remap_links(links, rows, game_actions)
        long, undetermined = credit_rows(
            game_actions,
            game_frames,
            xg_column=xg_column,
            xt=xt,
            blocked_column=blocked_column,
            on_target_column=on_target_column,
            links=game_links,
            params=params,
        )
        rolled = _rollup_defending_aggregate(
            game_actions, long, params=params, visible_area=visible_area, links=game_links, undetermined=undetermined
        )
        parts.append((rows, rolled))
    return assemble_by_game(parts)


def _rollup_defending_aggregate(
    actions: pd.DataFrame,
    long: pd.DataFrame,
    *,
    params,
    visible_area=None,
    links=None,
    undetermined=(),
) -> pd.DataFrame:
    """Assemble the per-action defending-team aggregate from a PRE-COMPUTED long-form. Pure.

    Splits the caller's OWN ``actions`` frame (never a synthesized/adapted one) into net/plus/minus/n
    over the DEFENDING credits (credited team != acting team), and appends the ADR-077 FOV companions
    when ``visible_area`` is given. Shared verbatim by the standard ``_aggregate_defensive_credit`` and
    the atomic-SPADL mirror (TF-51 Item 4) -- the ONE rollup, so the two representations cannot drift.
    ``params`` is consumed only by the ``visible_area`` companion rollup (unused when it is ``None``).
    ``undetermined`` holds the ids of the actions that a rule could credit and cannot decide: their credit is missing.
    """
    out = actions.copy()
    act_team = actions.set_index("action_id")["team_id"]
    if long.empty:
        defending = long
    else:
        long = long.copy()
        long["_acting_team"] = long["action_id"].map(act_team)
        keep = ids_differ(long["team_id"], long["_acting_team"])  # credited team != acting team -> defender
        defending = long[keep.to_numpy()]

    if defending.empty:
        net = plus = minus = pd.Series(dtype="float64")
        cnt = pd.Series(dtype="int64")
    else:
        net = defending.groupby("action_id")["signed_value"].sum(min_count=0)
        plus = defending[defending["signed_value"] > 0].groupby("action_id")["signed_value"].sum()
        minus = defending[defending["signed_value"] < 0].groupby("action_id")["signed_value"].sum()
        cnt = defending.groupby("action_id").size()

    aid = out["action_id"]
    out["defensive_credit_net"] = aid.map(net).fillna(0.0).astype("float64")
    out["defensive_credit_plus"] = aid.map(plus).fillna(0.0).astype("float64")
    out["defensive_credit_minus"] = aid.map(minus).fillna(0.0).astype("float64")
    out["n_defensive_credits"] = aid.map(cnt).fillna(0).astype("Int64")
    place = [c for c in ("period_id", "time_seconds") if c in out.columns]
    if place:
        # An action with no period or no time has no place in its game: its credit is missing whether or not a
        # rule can credit it, not the 0 of an action that no defender credits (line B, ADR-141).
        unplaced = missing_rows(out, *place)
        if unplaced.any():
            out.loc[unplaced, ["defensive_credit_net", "defensive_credit_plus", "defensive_credit_minus"]] = np.nan
            out.loc[unplaced, "n_defensive_credits"] = pd.NA
    if len(undetermined):
        # A rule could credit the action and an input that it reads after its event gates is missing (the linked
        # frame, or a signal derived from it): the sum over the rules is not known (line B, ADR-141).
        open_rows = ids_isin(aid, list(undetermined)).to_numpy(dtype=bool)
        out.loc[open_rows, ["defensive_credit_net", "defensive_credit_plus", "defensive_credit_minus"]] = np.nan
        out.loc[open_rows, "n_defensive_credits"] = pd.NA

    if visible_area is not None:  # ADR-077/Task 6: the opt-in mode-aware credit-region rollup.
        fractions, sources = _defensive_credit_observation_rollup(
            actions, defending, params=params, visible_area=visible_area, links=links
        )
        out["defensive_credit_observed_fraction"] = fractions
        out["defensive_credit_observed_source"] = sources
    return out


def _defensive_credit_observation_rollup(actions, defending, *, params, visible_area, links):
    """Per-action FOV-observability rollup for the defensive-credit family (ADR-077, Task 6).

    ONE companion ``(fraction, source)`` per action, over the SAME defending credit set the
    net/plus/minus/n aggregate uses. Each defending credit's region is built BY MODE -- a proximity
    DISK (nearest / all_within / all_within_beyond_nearest / nearest_fallback), the shot->goal
    CORRIDOR (lane), or NO region (anchor_actor, event-resolved) -- and scored against the action's
    ``visible_area`` polygon; the per-action fraction is the credit-MAGNITUDE-weighted mean over the
    region-bearing OBSERVED credits (P5). Returns ``(fractions ndarray, sources list)`` aligned to
    ``actions``.
    """
    # Function-local imports keep this seam neutral (the _fov_registry engine imports NEITHER
    # _orchestration nor features, so it may serve this custom path without a cycle).
    from silly_kicks._visible_area import polygons_by_action_row
    from silly_kicks.id_compat import canonical_id
    from silly_kicks.tracking._fov_registry import (
        _NO_REGION,
        _rollup_credit_observed_fraction,
        defensive_credit_region_for_mode,
    )
    from silly_kicks.tracking._visibility import (
        REGION_OBSERVATION_DEGENERATE_REGION,
        VISIBLE_AREA_UNLINKED,
        classify_region_observation,
    )

    # The ONE visible-area join (W9.4): `actions` is one game here (`iter_games`), so its action_id keys this
    # game's polygons; `visible_area` may span every game of the call.
    polygons = dict(
        zip(
            (canonical_id(a) for a in actions["action_id"]),
            polygons_by_action_row(actions, visible_area),
            strict=True,
        )
    )
    linked_ids: set | None = None
    if links is not None and len(links) > 0:
        ok = links[links["frame_id"].notna()] if "frame_id" in links.columns else links
        linked_ids = {canonical_id(a) for a in ok["action_id"]}

    lane_kw = {
        "lane_cone_width_factor": params.shot_lane_cone_width_factor,
        "lane_max_t": params.shot_lane_max_t,
        "lane_min_half_width_m": params.shot_lane_min_half_width_m,
    }
    # ONE pass over the defending credits, grouped by action -- never a per-action rescan.
    per_action: dict = {}
    if defending is not None and not defending.empty:
        cols = ["resolution", "origin_x", "origin_y", "region_radius", "signed_value"]
        for aid, group in defending.groupby("action_id", sort=False):
            ckey = canonical_id(aid)
            polygon = polygons.get(ckey)
            observations = []
            for c in group[cols].itertuples(index=False):
                region = defensive_credit_region_for_mode(
                    c.resolution,
                    origin_x=c.origin_x,
                    origin_y=c.origin_y,
                    region_radius=c.region_radius,
                    **lane_kw,
                )
                if region is _NO_REGION:  # anchor_actor / degenerate -> excluded from BOTH sums (P5)
                    observations.append((c.signed_value, float("nan"), REGION_OBSERVATION_DEGENERATE_REGION, False))
                    continue
                frac, s = classify_region_observation(polygon, region)
                observations.append((c.signed_value, frac, s, True))
            per_action[ckey] = _rollup_credit_observed_fraction(observations)

    n = len(actions)
    fractions = np.full(n, np.nan)
    sources: list[str] = []
    for i, aid in enumerate(actions["action_id"]):
        ckey = canonical_id(aid)
        if linked_ids is not None and ckey not in linked_ids:
            sources.append(VISIBLE_AREA_UNLINKED)  # fraction stays NaN
            continue
        if ckey in per_action:
            frac, s = per_action[ckey]
            fractions[i] = frac
            sources.append(s)
        else:  # no defending credit at all -> no region to observe
            sources.append(REGION_OBSERVATION_DEGENERATE_REGION)
    return fractions, sources
