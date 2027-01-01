"""Utility functions for working with SPADL dataframes."""

import os
import warnings
from collections.abc import Callable
from itertools import product
from types import ModuleType
from typing import Any, Final, TypedDict

import numpy as np
import pandas as pd

from silly_kicks._missing import agreed, by_number, float_values, missing_rows, possession_ends, time_range
from silly_kicks._nan_safety import nan_safe_enrichment
from silly_kicks.id_compat import _id_keys, _nullable_int_ids, _raw_ids, ids_match
from silly_kicks.reflection import SPADL_REFLECTION_KINDS, reflect
from silly_kicks.spadl._goals import goal_mask, in_match_mask, owngoal_mask
from silly_kicks.typed_ids import to_typed_ids

from . import config as spadlconfig
from .schema import SPADL_COLUMNS

_SET_PIECE_RESTART_TYPE_NAMES: Final[frozenset[str]] = frozenset(
    {"freekick_short", "freekick_crossed", "corner_short", "corner_crossed", "throw_in", "goalkick"}
)
"""SPADL action types that represent a stoppage-restart taken by the team
that won possession (or had possession before the stoppage). Recognised by
``add_possessions`` for the set-piece carve-out."""

_PANDAS_EXTENSION_DTYPES: Final[frozenset[str]] = frozenset(
    {
        "Int64",
        "Int32",
        "Int16",
        "Int8",
        "UInt64",
        "UInt32",
        "UInt16",
        "UInt8",
        "Float64",
        "Float32",
        "boolean",
        "string",
    }
)
"""Pandas extension dtypes that must be passed as string names to ``astype``
rather than wrapped in ``np.dtype(...)``. Used by :func:`_finalize_output`
to support nullable / pandas-extension columns in provider output schemas
(e.g. the ``boolean`` block flags)."""

_ADD_POSSESSIONS_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "period_id",
    "action_id",
    "time_seconds",
    "team_id",
    "type_id",
)

_ADD_GK_ROLE_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "period_id",
    "action_id",
    "team_id",
    "player_id",
    "type_id",
    "start_x",
)

_GK_ROLE_CATEGORIES: Final[tuple[str, ...]] = (
    "shot_stopping",
    "cross_collection",
    "sweeping",
    "pick_up",
    "distribution",
)


@nan_safe_enrichment
def add_gk_role(
    actions: pd.DataFrame,
    *,
    penalty_area_x_threshold: float = 16.5,
    distribution_lookback_actions: int = 1,
    goalkeeper_ids: set | None = None,
) -> pd.DataFrame:
    """Tag each action with the goalkeeper's role context.

    Adds a ``gk_role`` categorical column with five categories
    (``shot_stopping`` / ``cross_collection`` / ``sweeping`` / ``pick_up`` /
    ``distribution``) plus null for non-GK actions. Provider-agnostic
    enrichment that mirrors the post-conversion shape of
    :func:`add_possessions` and :func:`add_names`.

    Categorisation rules
    --------------------
    For each row, ``gk_role`` is assigned by precedence (first match wins):

    1. ``sweeping`` — any ``keeper_*`` action with
       ``start_x > penalty_area_x_threshold``. Overrides the type-specific
       role: a ``keeper_save`` taken at ``start_x = 20`` (a sweeper-style
       rush-out save) is tagged ``sweeping``, not ``shot_stopping``.

       .. note::

           ``keeper_claim`` / ``keeper_punch`` / ``keeper_pick_up`` outside
           the penalty area are illegal handball offences in regulation
           football and effectively non-existent in clean event data; if
           one appears, treating it as ``sweeping`` is a pragmatic
           position-based tag rather than a semantically rigorous
           classification.
    2. ``shot_stopping`` — ``keeper_save`` inside the box.
    3. ``cross_collection`` — ``keeper_claim`` or ``keeper_punch`` inside the box.
    4. ``pick_up`` — ``keeper_pick_up`` inside the box.
    5. ``distribution`` — non-keeper action by the same player whose
       previous action (within ``distribution_lookback_actions`` steps in
       the same game) was a keeper action.
    6. ``None`` — everything else.

    GK identity is inferred from ``keeper_*`` action history; canonical SPADL
    has no ``position_group`` flag, so consumers who want to filter by
    registered GK position must do so via their own ``dim_players`` join.

    NaN values in caller-supplied identifier columns (e.g. ``player_id``)
    are treated as "not identifiable" for that row's enrichment lookup;
    downstream rows behave as if no identifier were present. See ADR-003.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL action stream. Must contain ``game_id``, ``period_id``,
        ``action_id``, ``team_id``, ``player_id``, ``type_id``, ``start_x``.
        Other columns are preserved unchanged.
    penalty_area_x_threshold : float, default 16.5
        SPADL x-coordinate (metres from own goal line) above which a
        keeper action is classified as ``sweeping`` rather than the
        type-specific role. Default matches the regulation 16.5m
        penalty-area depth.
    distribution_lookback_actions : int, default 1
        Number of preceding actions to consider when detecting a
        non-keeper action by the same player as ``distribution``. Default
        of 1 (immediately-preceding action only) avoids false positives
        from ball-possession returns; larger values widen the window.
    goalkeeper_ids : set, optional
        When provided, distribution-detection extends beyond strict
        ``same_player`` matching to also tag rows where:

        - The current row's ``player_id`` is in ``goalkeeper_ids`` AND the
          preceding action (within ``distribution_lookback_actions`` steps,
          same ``team_id`` and ``game_id``) was a keeper-type action.
          (Use case: caller knows the GK player_ids; clean-attribution data.)
        - Both the current row's and the preceding action's ``player_id``
          are NaN AND the ``team_id`` matches AND the preceding action was
          keeper-type. (Use case: caller's data has NaN player_id but the
          team/sequence implies the GK distributed the ball.)

        Opting in via this parameter signals that the caller accepts the
        coarser heuristic (the second rule may over-tag if multiple
        NaN-player_id non-keeper actions follow a keeper action by the
        same team within the lookback window).

        When ``None`` (default), only strict ``same_player`` matching applies
        — byte-for-byte compatible with pre-2.5.0 behavior.

    Returns
    -------
    pd.DataFrame
        A copy of ``actions`` sorted by ``(game_id, period_id, action_id)``
        with an additional ``gk_role`` Categorical column.

    Raises
    ------
    ValueError
        If a required column is missing, ``penalty_area_x_threshold`` is
        negative, or ``distribution_lookback_actions < 1``.

    References
    ----------
    Yam, "A Data-Driven Goalkeeper Evaluation Framework"
    (MIT Sloan Sports Analytics Conference). Four-pillar GK taxonomy
    (shot stopping / cross collection / distribution / defensive activity)
    inspires the categories used here.

    Examples
    --------
    Tag GK roles after conversion::

        actions, _ = statsbomb.convert_to_actions(events, home_team_id=100)
        actions = add_gk_role(actions)
        # Filter to distribution-from-the-back passes:
        gk_distribution = actions[actions["gk_role"] == "distribution"]
    """
    missing = [c for c in _ADD_GK_ROLE_REQUIRED_COLUMNS if c not in actions.columns]
    if missing:
        raise ValueError(
            f"add_gk_role: actions missing required columns: {sorted(missing)}. Got: {sorted(actions.columns)}"
        )
    if penalty_area_x_threshold < 0:
        raise ValueError(f"add_gk_role: penalty_area_x_threshold must be >= 0, got {penalty_area_x_threshold}")
    if distribution_lookback_actions < 1:
        raise ValueError(
            f"add_gk_role: distribution_lookback_actions must be >= 1, got {distribution_lookback_actions}"
        )

    sorted_actions, own_spelling = _canonical_game_sort(actions)  # ADR-019: a game spelled two ways is one game

    n = len(sorted_actions)
    if n == 0:
        sorted_actions["gk_role"] = pd.Categorical([], categories=list(_GK_ROLE_CATEGORIES))
        return own_spelling(sorted_actions)

    type_id = sorted_actions["type_id"].to_numpy()
    start_x = sorted_actions["start_x"].to_numpy(dtype=np.float64)
    # A row with no period is not the previous action of another row (ADR-141): the lookback leaves it out.
    placed = ~missing_rows(sorted_actions, "period_id")
    player_id = sorted_actions["player_id"][placed]
    game_id = sorted_actions["game_id"][placed]

    # Resolve keeper action type IDs at fit time (defensive against out-of-spec configs).
    save_id = spadlconfig.actiontype_id["keeper_save"]
    claim_id = spadlconfig.actiontype_id["keeper_claim"]
    punch_id = spadlconfig.actiontype_id["keeper_punch"]
    pickup_id = spadlconfig.actiontype_id["keeper_pick_up"]

    is_save = type_id == save_id
    is_claim = type_id == claim_id
    is_punch = type_id == punch_id
    is_pickup = type_id == pickup_id
    is_keeper = is_save | is_claim | is_punch | is_pickup
    is_outside_box = start_x > penalty_area_x_threshold
    is_sweeping = is_keeper & is_outside_box

    # Distribution detection: vectorised k-step lookback. For each k in
    # [1..distribution_lookback_actions], OR in a (prev_is_keeper & match & same_game) mask
    # where ``match`` is same_player by default, extended via goalkeeper_ids.
    prev_keeper_within_k = np.zeros(len(game_id), dtype=bool)
    is_keeper_series = pd.Series(is_keeper[placed])
    team_id = sorted_actions["team_id"][placed]

    from silly_kicks.id_compat import ids_isin

    # ADR-068: everything derived from the CURRENT (un-shifted) columns is invariant across k, so
    # hoist it out of the lookback loop -- most importantly the ADR-019 `ids_isin` content-probe,
    # which is the loop's dominant cost and was recomputed on every one of the K iterations.
    cur_player_arr = _raw_ids(player_id)
    cur_game_arr = _raw_ids(game_id)
    if goalkeeper_ids is not None:
        cur_team_arr = _raw_ids(team_id)
        # Rule (a) — known-GK match: caller declared a GK player_id set. Routed through the ADR-019
        # seam: a raw `.isin` compares by value, so a caller's {"1"} set against an int64 player_id
        # column (or the reverse) matches NOTHING and the declaration is silently discarded.
        cur_is_known_gk = ids_isin(cur_player_arr, goalkeeper_ids).to_numpy()
        cur_player_na = pd.isna(cur_player_arr)

    # The shifted reads below shift a numpy integer id on its nullable twin: a numpy shift casts to float64, which
    # merges ids above 2**53.
    player_n, game_n, team_n = (_nullable_int_ids(s) for s in (player_id, game_id, team_id))

    for k in range(1, distribution_lookback_actions + 1):
        shifted_keeper = is_keeper_series.shift(k, fill_value=False).to_numpy(dtype=bool)
        shifted_player = _raw_ids(player_n.shift(k))
        shifted_game = _raw_ids(game_n.shift(k))
        same_player = cur_player_arr == shifted_player
        same_game = cur_game_arr == shifted_game

        match = same_player

        if goalkeeper_ids is not None:
            shifted_team = _raw_ids(team_n.shift(k))
            same_team = cur_team_arr == shifted_team

            match = match | (cur_is_known_gk & same_team)

            # Rule (b) — NaN-team fallback: both player_ids unidentifiable
            # but same team + prev was keeper. Coarse heuristic; caller
            # opts in by passing goalkeeper_ids (signals willingness to
            # accept over-counting risk on dense NaN data).
            shifted_player_na = pd.isna(shifted_player)
            match = match | (cur_player_na & shifted_player_na & same_team)

        prev_keeper_within_k |= shifted_keeper & match & same_game

    is_distribution = np.zeros(n, dtype=bool)
    is_distribution[placed] = ~is_keeper[placed] & prev_keeper_within_k

    # Assign roles by precedence — sweeping overrides type-specific role.
    role = np.full(n, None, dtype=object)
    role[is_save & ~is_sweeping] = "shot_stopping"
    role[(is_claim | is_punch) & ~is_sweeping] = "cross_collection"
    role[is_pickup & ~is_sweeping] = "pick_up"
    role[is_sweeping] = "sweeping"
    role[is_distribution] = "distribution"

    sorted_actions["gk_role"] = pd.Categorical(role, categories=list(_GK_ROLE_CATEGORIES))
    return own_spelling(sorted_actions)


_ADD_GK_DISTRIBUTION_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "period_id",
    "action_id",
    "team_id",
    "player_id",
    "type_id",
    "result_id",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
)

_GK_LAUNCH_PASS_TYPE_NAMES: Final[frozenset[str]] = frozenset(
    {"pass", "goalkick", "freekick_short", "freekick_crossed"}
)
"""Action types that qualify as GK launches when the distance exceeds
``long_threshold``. Excludes ``clearance`` (not deliberate distribution per
Lamberts GVM) and ``throw_in`` / ``cross`` (rarely taken by GKs)."""

_GK_PASS_LENGTH_CATEGORIES: Final[tuple[str, ...]] = ("short", "medium", "long")

_PITCH_LENGTH_M: Final[float] = 105.0
_PITCH_WIDTH_M: Final[float] = 68.0


@nan_safe_enrichment
def add_gk_distribution_metrics(
    actions: pd.DataFrame,
    *,
    xt_grid: np.ndarray | None = None,
    short_threshold: float = 32.0,
    long_threshold: float = 60.0,
    require_gk_role: bool = True,
) -> pd.DataFrame:
    """Add length classification + optional xT delta to GK distribution actions.

    Operates only on rows where ``gk_role == "distribution"`` (per
    :func:`add_gk_role`). Adds four columns:

    - ``gk_pass_length_m`` — Euclidean ``(start, end)`` distance in metres
      (NaN on non-distribution rows).
    - ``gk_pass_length_class`` — pandas ``Categorical`` over the fixed
      categories ``{"short", "medium", "long"}`` (NaN on non-distribution
      rows), keyed off ``short_threshold`` / ``long_threshold``. The dtype is
      categorical, not ``object``: a Spark/lakehouse consumer materializing
      this column should map it to ``StringType`` (the category codes are an
      in-memory pandas detail, not part of the contract).
    - ``is_launch`` — bool. True iff length > ``long_threshold`` AND action
      is a deliberate-distribution pass type (``pass``, ``goalkick``,
      ``freekick_short``, ``freekick_crossed``). False everywhere else.
    - ``gk_xt_delta`` — float xT-grid delta ``xT(end_zone) - xT(start_zone)``,
      computed only when ``xt_grid`` is provided AND the pass succeeded
      (``result_id == "success"``). NaN otherwise. Zones are binned on the
      caller-supplied ``(12, 8)`` SPADL-coordinate grid (x→12 bins, y→8 bins);
      the helper NEVER fits its own xT — it consumes the grid you pass, so the
      delta is only as meaningful as that grid's provenance.

    NaN values in caller-supplied identifier columns (e.g. ``player_id``)
    are treated as "not identifiable" for that row's enrichment lookup.
    Rows with NaN coordinates are excluded from xT-delta zone-binning
    (``gk_xt_delta`` is NaN for those rows). See ADR-003.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL action stream. Required columns: ``game_id``, ``period_id``,
        ``action_id``, ``team_id``, ``player_id``, ``type_id``, ``result_id``,
        ``start_x``, ``start_y``, ``end_x``, ``end_y``. ``gk_role`` is
        either present (used directly) or computed via :func:`add_gk_role`.
    xt_grid : np.ndarray, optional
        12x8 Expected Threat grid (SPADL coordinate system, rows = x-bins,
        cols = y-bins). When omitted, ``gk_xt_delta`` is NaN for all rows.
    short_threshold : float, default 32.0
        Pass length (metres) strictly below which a distribution is "short".
    long_threshold : float, default 60.0
        Pass length (metres) strictly above which a distribution is "long".
    require_gk_role : bool, default True
        When True (default) and ``gk_role`` column is absent, calls
        :func:`add_gk_role` internally with default kwargs. When False,
        skips distribution detection if ``gk_role`` is absent (all four
        added columns will be NaN/False).

    Returns
    -------
    pd.DataFrame
        Sorted copy of ``actions`` with the four columns appended. ``gk_role``
        is also present in output (either pre-existing or added internally).

    Raises
    ------
    ValueError
        If a required column is missing, ``short_threshold`` or
        ``long_threshold`` is negative, ``short_threshold >= long_threshold``,
        or ``xt_grid`` shape is not ``(12, 8)``.

    References
    ----------
    Lamberts (2025), "Introducing the Goalkeeper Value Model (GVM)" —
    short / medium / long distribution categorisation and launch-pass
    distinction.

    Examples
    --------
    Compute GK distribution metrics with xT valuation::

        from silly_kicks import xthreat
        actions, _ = statsbomb.convert_to_actions(events, home_team_id=100)
        xt = xthreat.fit(actions)  # produces 12x8 grid
        actions = add_gk_distribution_metrics(actions, xt_grid=xt.value_grid)
        # Filter to launches:
        launches = actions[actions["is_launch"]]
    """
    return _add_gk_distribution_metrics(
        actions,
        xt_grid=xt_grid,
        short_threshold=short_threshold,
        long_threshold=long_threshold,
        require_gk_role=require_gk_role,
        required_columns=_ADD_GK_DISTRIBUTION_REQUIRED_COLUMNS,
        add_role=add_gk_role,
        geometry=_pass_geometry,
        launch_type_ids=frozenset(spadlconfig.actiontype_id[name] for name in _GK_LAUNCH_PASS_TYPE_NAMES),
        succeeded=_pass_succeeded,
    )


def _pass_geometry(out: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """start_x, start_y, end_x, end_y, dx, dy of each standard-SPADL row."""
    start_x, start_y, end_x, end_y = (
        out[c].to_numpy(dtype=np.float64) for c in ("start_x", "start_y", "end_x", "end_y")
    )
    return start_x, start_y, end_x, end_y, end_x - start_x, end_y - start_y


def _pass_succeeded(out: pd.DataFrame) -> np.ndarray:
    """A standard-SPADL pass succeeded when its ``result_id`` says so."""
    return out["result_id"].to_numpy() == spadlconfig.result_id["success"]


def _add_gk_distribution_metrics(
    actions: pd.DataFrame,
    *,
    xt_grid: np.ndarray | None,
    short_threshold: float,
    long_threshold: float,
    require_gk_role: bool,
    required_columns: tuple[str, ...],
    add_role: Callable[[pd.DataFrame], pd.DataFrame],
    geometry: Callable[[pd.DataFrame], tuple[np.ndarray, ...]],
    launch_type_ids: frozenset[int],
    succeeded: Callable[[pd.DataFrame], np.ndarray],
) -> pd.DataFrame:
    """The body of :func:`add_gk_distribution_metrics`, shared with the atomic twin.

    The twins differ in the columns they need, their ``add_gk_role``, the pass geometry (atomic SPADL stores
    ``dx``/``dy``), the launch types, and the success rule (atomic: the next atom is a ``receival``).
    """
    missing = [c for c in required_columns if c not in actions.columns]
    if missing:
        raise ValueError(
            f"add_gk_distribution_metrics: actions missing required columns: {sorted(missing)}. "
            f"Got: {sorted(actions.columns)}"
        )
    if short_threshold < 0:
        raise ValueError(f"add_gk_distribution_metrics: short_threshold must be >= 0, got {short_threshold}")
    if long_threshold < 0:
        raise ValueError(f"add_gk_distribution_metrics: long_threshold must be >= 0, got {long_threshold}")
    if short_threshold >= long_threshold:
        raise ValueError(
            f"add_gk_distribution_metrics: short_threshold ({short_threshold}) must be strictly less "
            f"than long_threshold ({long_threshold})"
        )
    if xt_grid is not None and xt_grid.shape != (12, 8):
        raise ValueError(f"add_gk_distribution_metrics: xt_grid must have shape (12, 8), got {xt_grid.shape}")

    # Operate on a sorted COPY -- never mutate the caller's frame (ADR-033). The sort key matches
    # add_gk_role's internal ordering, so the require_gk_role path is value/order-identical; the
    # gk_role-present path now returns a sorted copy (it previously assigned the four columns straight
    # onto the caller's frame -- the motivating in-place-mutation defect).
    out, own_spelling = _canonical_game_sort(actions)  # ADR-019: a game spelled two ways is one game
    if "gk_role" not in out.columns:
        if require_gk_role:
            out = add_role(out)
        else:
            out["gk_role"] = pd.Categorical([None] * len(out), categories=list(_GK_ROLE_CATEGORIES))

    n = len(out)
    if n == 0:
        out["gk_pass_length_m"] = pd.Series([], dtype=np.float64)
        out["gk_pass_length_class"] = pd.Categorical([], categories=list(_GK_PASS_LENGTH_CATEGORIES))
        out["is_launch"] = pd.Series([], dtype=bool)
        out["gk_xt_delta"] = pd.Series([], dtype=np.float64)
        return own_spelling(out)

    # Identify distribution rows.
    is_distribution = (out["gk_role"] == "distribution").to_numpy()

    # Vectorised length computation (defined for all rows; masked to NaN where not distribution).
    start_x, start_y, end_x, end_y, dx, dy = geometry(out)
    raw_length = np.sqrt(dx * dx + dy * dy)
    length_m = np.where(is_distribution, raw_length, np.nan)

    # Length classification.
    short_mask = is_distribution & (raw_length < short_threshold)
    long_mask = is_distribution & (raw_length > long_threshold)
    medium_mask = is_distribution & ~short_mask & ~long_mask

    length_class = np.full(n, None, dtype=object)
    length_class[short_mask] = "short"
    length_class[medium_mask] = "medium"
    length_class[long_mask] = "long"

    # is_launch — pass-type AND length > long_threshold.
    type_id = out["type_id"].to_numpy()
    is_launch_type = np.isin(type_id, list(launch_type_ids))
    is_launch = is_distribution & is_launch_type & (raw_length > long_threshold)

    # xT delta — only on successful distributions when grid provided.
    xt_delta = np.full(n, np.nan, dtype=np.float64)
    if xt_grid is not None:
        # NaN coordinates would crash the .astype(int) zone-binning below.
        # Filter to rows where all four coords are finite (guards against
        # caller data with sparse spatial information). Non-finite rows
        # leave xt_delta at NaN (default initialization).
        coords_finite = np.isfinite(start_x) & np.isfinite(start_y) & np.isfinite(end_x) & np.isfinite(end_y)
        eligible = is_distribution & succeeded(out) & coords_finite
        if eligible.any():
            zone_x_start = np.clip((start_x[eligible] / (_PITCH_LENGTH_M / 12.0)).astype(int), 0, 11)
            zone_y_start = np.clip((start_y[eligible] / (_PITCH_WIDTH_M / 8.0)).astype(int), 0, 7)
            zone_x_end = np.clip((end_x[eligible] / (_PITCH_LENGTH_M / 12.0)).astype(int), 0, 11)
            zone_y_end = np.clip((end_y[eligible] / (_PITCH_WIDTH_M / 8.0)).astype(int), 0, 7)
            xt_delta[eligible] = xt_grid[zone_x_end, zone_y_end] - xt_grid[zone_x_start, zone_y_start]

    out["gk_pass_length_m"] = length_m
    out["gk_pass_length_class"] = pd.Categorical(length_class, categories=list(_GK_PASS_LENGTH_CATEGORIES))
    out["is_launch"] = is_launch
    out["gk_xt_delta"] = xt_delta
    return own_spelling(out)


_ADD_PRE_SHOT_GK_CONTEXT_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "period_id",
    "action_id",
    "team_id",
    "player_id",
    "type_id",
    "time_seconds",
)

_GK_SHOT_TYPE_NAMES: Final[frozenset[str]] = frozenset({"shot", "shot_freekick", "shot_penalty"})
_GK_KEEPER_TYPE_NAMES: Final[frozenset[str]] = frozenset(
    {"keeper_save", "keeper_claim", "keeper_punch", "keeper_pick_up"}
)


@nan_safe_enrichment
def add_pre_shot_gk_context(
    actions: pd.DataFrame,
    *,
    frames: pd.DataFrame | None = None,
    links: pd.DataFrame | None = None,
    lookback_seconds: float = 10.0,
    lookback_actions: int = 5,
) -> pd.DataFrame:
    """Tag each shot with the defending goalkeeper's recent activity (and optional position).

    For every shot row (``action_type`` in ``{"shot", "shot_freekick",
    "shot_penalty"}``), looks back up to ``lookback_actions`` rows OR up
    to ``lookback_seconds`` seconds in the same ``(game_id, period_id)``
    — whichever is smaller — to identify the defending GK and characterise
    their recent activity.

    Adds four columns:

    - ``gk_was_distributing`` (bool) — True iff the defending GK had a
      non-keeper action in the lookback window.
    - ``gk_was_engaged`` (bool) — True iff the defending GK had a
      ``keeper_*`` action in the lookback window.
    - ``gk_actions_in_possession`` (int) — count of ``keeper_*`` actions
      by the defending GK in the lookback window.
    - ``defending_gk_player_id`` — ``player_id`` of the most recent defending-team ``keeper_*`` action
      in the window: numeric ids are ``float64`` with ``NaN`` when none is identifiable; with ``frames``,
      nullable ``Float64`` with ``pd.NA``, and the keeper whom the frame flags, if it flags one.

    When ``frames`` is supplied, additionally emits 4 GK-position columns
    (``pre_shot_gk_x``, ``pre_shot_gk_y``, ``pre_shot_gk_distance_to_goal``,
    ``pre_shot_gk_distance_to_shot``), 2 GK-angle columns, their mark
    ``pre_shot_gk_reads_estimate`` (true where the provider estimated the place
    of the GK and no camera saw them) and 4 linkage-provenance columns
    (``frame_id``, ``time_offset_seconds``, ``link_quality_score``,
    ``n_candidate_frames``) via the ``silly_kicks.tracking.features``
    canonical compute. When ``frames=None`` (default), behavior is bit-identical
    to silly-kicks 2.8.0 — no frames-related columns appear in the output.

    Non-shot rows receive default values (False / 0 / NaN). The defending
    GK is identified as the ``player_id`` of the most recent ``keeper_*``
    action by a team OTHER than the shooter's team; this is approximate
    but works on canonical SPADL streams without external GK metadata.
    With ``frames``, only the actions of the keeper whom the frame of the shot
    (the one of ``links``, if given) flags count, if it flags one: of two, the
    one with the lowest ``player_id``.
    An action with no ``player_id`` does not count there. If the ``frames`` hold
    a snapshot (``source_provider`` "snapshot", as StatsBomb 360), each keeper
    action counts, because the players of a snapshot have made-up ids. A shot
    with a named keeper has no place there, until ``apply_keeper_identities_to_frames``
    gives the keeper rows their real ids.
    Without ``frames`` the four columns can name an outfield player, if your
    actions hold a ``keeper_save`` of one, as those of Gradient Sports and
    SkillCorner did up to 4.165.0.
    ``add_pre_shot_gk_position`` and ``add_pre_shot_gk_angle`` give them no value
    where the frame flags a keeper.

    .. note::

        This helper is genuinely novel — no published OSS / academic
        equivalent surfaces a goalkeeper's pre-shot activity context as
        explicit per-shot features. It is intended as feature input to
        downstream PSxG / xGOT models that may benefit from knowing the
        defending GK's recent engagement state. Validate empirically
        before drawing causal conclusions.

    NaN values in caller-supplied identifier columns (e.g. ``player_id``)
    are treated as "not identifiable" for that row's enrichment lookup;
    when the most-recent defending-keeper-action's ``player_id`` is NaN,
    the shot's GK-context columns receive their per-row default
    (``gk_was_engaged=False``, ``defending_gk_player_id`` missing). See ADR-003.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL action stream. Required columns: ``game_id``, ``period_id``,
        ``action_id``, ``team_id``, ``player_id``, ``type_id``,
        ``time_seconds``.
    frames : pd.DataFrame | None, default None
        Long-form tracking frames matching ``TRACKING_FRAMES_COLUMNS``.
        When supplied, enables 4 GK-position + 4 linkage-provenance output
        columns. PR-S21 (silly-kicks 2.9.0+).
    lookback_seconds : float, default 10.0
        Time window (seconds) before each shot in which to consider
        defending-GK actions.
    lookback_actions : int, default 5
        Action-count window before each shot. The smaller of the two
        bounds wins.

    Returns
    -------
    pd.DataFrame
        Sorted copy of ``actions`` with the four context columns appended
        (and 4 GK-position + 4 provenance columns if ``frames`` supplied).

    Raises
    ------
    ValueError
        If a required column is missing, ``lookback_seconds`` is negative,
        or ``lookback_actions < 1``.

    References
    ----------
    Related work:

    - Butcher et al. (2025), "An Expected Goals On Target (xGOT) Model"
      (MDPI) — focuses on the shot moment; does not surface pre-shot GK
      engagement state.
    - Anzer, G., & Bauer, P. (2021), "A goal scoring probability model for
      shots based on synchronized positional and event data in football
      and futsal." Frontiers in Sports and Active Living, 3, 624475 —
      defending-GK position as xG feature; basis of the 4 GK-position
      columns when ``frames`` is supplied.

    Examples
    --------
    Tag pre-shot goalkeeper context for downstream PSxG / xGOT modeling
    (events-only path, silly-kicks 2.8.0 backward-compat)::

        actions, _ = statsbomb.convert_to_actions(events, home_team_id=100)
        actions = add_pre_shot_gk_context(actions, lookback_seconds=10.0)
        engaged_shots = actions[actions["gk_was_engaged"]]

    Events + tracking path (silly-kicks 2.9.0+)::

        from silly_kicks.bridge import on_pitch_view, to_frames
        from silly_kicks.ingest.dfl import read_dfl_match
        tables = read_dfl_match("info.xml", "events.xml", "positions.xml").tables
        frames = on_pitch_view(to_frames(tables), tables)
        actions = add_pre_shot_gk_context(actions, frames=frames)
        # Now also has pre_shot_gk_x/_y/_distance_to_{goal,shot} columns.
    """
    from silly_kicks.tracking.features import add_pre_shot_gk_angle, add_pre_shot_gk_position  # ADR-005 s5: call time

    return _add_pre_shot_gk_context(
        actions,
        frames=frames,
        links=links,
        lookback_seconds=lookback_seconds,
        lookback_actions=lookback_actions,
        shot_type_ids=frozenset(spadlconfig.actiontype_id[name] for name in _GK_SHOT_TYPE_NAMES),
        keeper_type_ids=frozenset(spadlconfig.actiontype_id[name] for name in _GK_KEEPER_TYPE_NAMES),
        position=add_pre_shot_gk_position,
        angle=add_pre_shot_gk_angle,
    )


def _add_pre_shot_gk_context(
    actions: pd.DataFrame,
    *,
    frames: pd.DataFrame | None,
    links: pd.DataFrame | None,
    lookback_seconds: float,
    lookback_actions: int,
    shot_type_ids: frozenset[int],
    keeper_type_ids: frozenset[int],
    position: Callable[..., pd.DataFrame],
    angle: Callable[..., pd.DataFrame],
) -> pd.DataFrame:
    """The body of :func:`add_pre_shot_gk_context`, shared with the atomic twin.

    The type ids come from the caller's config; ``position``/``angle`` are the caller's
    ``add_pre_shot_gk_position``/``add_pre_shot_gk_angle``, which run when ``frames`` is given.
    """
    missing = [c for c in _ADD_PRE_SHOT_GK_CONTEXT_REQUIRED_COLUMNS if c not in actions.columns]
    if missing:
        raise ValueError(
            f"add_pre_shot_gk_context: actions missing required columns: {sorted(missing)}. "
            f"Got: {sorted(actions.columns)}"
        )
    if lookback_seconds < 0:
        raise ValueError(f"add_pre_shot_gk_context: lookback_seconds must be >= 0, got {lookback_seconds}")
    if lookback_actions < 1:
        raise ValueError(f"add_pre_shot_gk_context: lookback_actions must be >= 1, got {lookback_actions}")

    order = _chronological_order(actions)
    sorted_actions = actions.iloc[order].reset_index(drop=True)

    n = len(sorted_actions)
    first, last = time_range(sorted_actions)
    # Beside a row with no time each shot gets two answers: with the longest and the shortest time to it (ADR-141).
    answers = 1 if first is last else 2
    gk_was_distributing = np.zeros((answers, n), dtype=bool)
    gk_was_engaged = np.zeros((answers, n), dtype=bool)
    gk_actions_in_possession = np.zeros((answers, n), dtype=np.int64)

    # defending_gk_player_id preserves the input ``player_id`` dtype: numeric input -> float64
    # NaN-coded; object/string input (Sportec / KLOPPY_SPADL_COLUMNS variant) -> object/None.
    # This makes the helper provider-agnostic without breaking the float64-output contract for
    # the canonical SPADL_COLUMNS case (Gradient Sports / StatsBomb / Opta / Wyscout / Metrica).
    _pid = sorted_actions["player_id"]
    player_id_is_object = _pid.dtype == object or pd.api.types.is_string_dtype(_pid)
    if player_id_is_object:
        defending_gk_player_id: np.ndarray = np.full((answers, n), None, dtype=object)
    else:
        defending_gk_player_id = np.full((answers, n), np.nan, dtype=np.float64)

    if n == 0:
        sorted_actions["gk_was_distributing"] = gk_was_distributing[0]
        sorted_actions["gk_was_engaged"] = gk_was_engaged[0]
        sorted_actions["gk_actions_in_possession"] = gk_actions_in_possession[0]
        sorted_actions["defending_gk_player_id"] = defending_gk_player_id[0]
        return sorted_actions

    type_id = sorted_actions["type_id"].to_numpy()
    team_id = _raw_ids(sorted_actions["team_id"])
    player_id = _raw_ids(sorted_actions["player_id"])
    game_id = _raw_ids(sorted_actions["game_id"])
    period_id = float_values(sorted_actions["period_id"])

    is_shot = np.isin(type_id, list(shot_type_ids))
    is_keeper = np.isin(type_id, list(keeper_type_ids))
    # The keeper whom the frame of the shot flags. An outfield player can have a keeper action, and it does not count.
    # A snapshot has made-up ids, so no id says there who the keeper is, and each keeper action counts.
    flagged = known = None
    if frames is not None:
        from silly_kicks.tracking._gk_resolve import defending_gk_from_frames
        from silly_kicks.tracking._link_identity import remap_links

        # W9.5: the caller's links bind to the row order of `actions`: verify them against it, then map them
        # through the re-sort. The frame that names the keeper is the frame that gives their place.
        links = remap_links(links, order, sorted_actions, actions=actions)
        flagged = defending_gk_from_frames(sorted_actions, frames, links=links)
        known = None if frames["source_provider"].eq("snapshot").any() else flagged

    shot_indices = np.where(is_shot)[0]
    for shortest, shot_idx in product(range(answers), shot_indices):
        shooter_team = team_id[shot_idx]
        shot_time, times = (first[shot_idx], last) if shortest else (last[shot_idx], first)
        shot_game = game_id[shot_idx]
        shot_period = period_id[shot_idx]

        # a row with no period stands after each shot of its game that has one, so it is in no window (ADR-141)
        win = np.arange(max(0, shot_idx - lookback_actions), shot_idx)

        same_game_period = (game_id[win] == shot_game) & (period_id[win] == shot_period)
        within_time = (shot_time - times[win]) <= lookback_seconds
        in_window = same_game_period & within_time
        defending_in_window = in_window & (team_id[win] != shooter_team)

        defending_keeper_in_window = defending_in_window & is_keeper[win]
        if known is not None and pd.notna(known[shot_idx]):
            defending_keeper_in_window &= ids_match(pd.Series(player_id[win]), known[shot_idx]).to_numpy()
        if not defending_keeper_in_window.any():
            continue

        # Most recent defending-keeper action's player_id defines the defending GK.
        relative_indices = np.where(defending_keeper_in_window)[0]
        gk_id_raw = player_id[win[relative_indices[-1]]]
        if pd.isna(gk_id_raw):
            # Defending keeper action is identified (in window), but its
            # player_id is NaN — caller's data does not provide enough
            # information to identify the defending GK. Leave defaults
            # (gk_was_engaged stays False, defending_gk_player_id stays NaN).
            continue

        # Preserve native dtype: numeric -> float64 cast for backward-compat with the
        # canonical SPADL_COLUMNS schema; object/string -> pass through verbatim.
        if player_id_is_object:
            gk_id_for_match: object = gk_id_raw
            gk_id_for_assign: object = gk_id_raw
        else:
            gk_id_for_match = int(gk_id_raw)
            gk_id_for_assign = float(gk_id_for_match)

        same_gk_in_window = defending_in_window & (player_id[win] == gk_id_for_match)
        gk_keeper_actions_count = int((same_gk_in_window & is_keeper[win]).sum())
        gk_was_distributing_in_window = bool((same_gk_in_window & ~is_keeper[win]).any())

        gk_was_engaged[shortest, shot_idx] = True
        gk_was_distributing[shortest, shot_idx] = gk_was_distributing_in_window
        gk_actions_in_possession[shortest, shot_idx] = gk_keeper_actions_count
        defending_gk_player_id[shortest, shot_idx] = gk_id_for_assign

    sorted_actions["gk_was_distributing"] = agreed(
        pd.Series(gk_was_distributing[0]), pd.Series(gk_was_distributing[-1])
    )
    sorted_actions["gk_was_engaged"] = agreed(pd.Series(gk_was_engaged[0]), pd.Series(gk_was_engaged[-1]))
    sorted_actions["gk_actions_in_possession"] = agreed(
        pd.Series(gk_actions_in_possession[0]), pd.Series(gk_actions_in_possession[-1])
    )
    sorted_actions["defending_gk_player_id"] = agreed(
        pd.Series(defending_gk_player_id[0]), pd.Series(defending_gk_player_id[-1])
    )

    # Fallback: fill NaN defending_gk_player_id from tracking frames.
    # DFL/Sportec events rarely produce keeper_save actions, so the
    # events-based lookback above leaves most shots with NaN.  The
    # frame-based resolver finds the opposing team's is_goalkeeper=True
    # row in the nearest tracking frame.
    if flagged is not None:
        orig_dtype = sorted_actions["defending_gk_player_id"].dtype
        filled = agreed(*(pd.Series(defending_gk_player_id[i]).fillna(flagged) for i in (0, -1)))
        # pandas >=3.0 no longer silently downcasts an object fill back to the numeric column
        # dtype (the 2.x FutureWarning became the behaviour). `defending_gk_from_frames` returns
        # an object Series, so for the numeric-id contract ("float, NaN-coded int") the fill would
        # leave defending_gk_player_id as object on pandas 3.0 -> the downstream float-vs-object GK
        # id match in _resolve_action_frame_context silently finds zero rows -> NaN GK position.
        # Restore the contractual float64 dtype; string-id providers stay object (orig is object).
        if orig_dtype == np.float64 and filled.dtype == object:
            filled = pd.to_numeric(filled, errors="coerce")
        sorted_actions["defending_gk_player_id"] = filled

    # PR-S21/PR-S24: with frames, merge the GK-position and GK-angle columns (6 in all) from the caller's
    # tracking functions, which the public wrappers import at call time (ADR-005 § 5: no import-time cycle).
    if frames is not None:
        sorted_actions = position(sorted_actions, frames, links=links)
        sorted_actions = angle(sorted_actions, frames=frames, links=links)

    return sorted_actions


_ADD_RESTART_COORDS_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "period_id",
    "action_id",
    "type_id",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
)


@nan_safe_enrichment
def add_restart_coordinates(
    actions: pd.DataFrame, *, frames: pd.DataFrame | None = None, links: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Impute missing restart coordinates as new, provenance-tagged columns (Phase 1, additive).

    Derives origin/destination coordinates for restart actions whose native coordinate is NaN
    (e.g. ~60% of Gradient Sports goal-kicks). Law-fixed-spot restarts (goal-kick, penalty, corner,
    throw-in) get a geometric rule-point tier; all rows also get tracking-ball / next-event tiers.
    Canonical ``start_x``/``start_y``/``end_x``/``end_y`` are **never mutated** -- the imputed values
    land in new ``enriched_*`` columns with per-row ``*_coord_source`` + ``*_coord_confidence``
    provenance.

    When ``frames`` is supplied, the tracking-ball / in-area tracking-GK tiers are enabled (higher
    confidence); with ``frames=None`` (events-only) only native / rule-point / next-event tiers run.
    A geometry tripwire reverts an imputed origin that lands outside its Law region to
    ``tripwire_reverted`` (warns); native out-of-region coords warn only (provider truth). NaN
    identifiers route to the documented per-row default (ADR-003).

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL action stream. Requires ``game_id``, ``period_id``, ``action_id``, ``type_id``,
        ``start_x``, ``start_y``, ``end_x``, ``end_y``.
    frames : pd.DataFrame | None, default None
        Long-form tracking frames (``TRACKING_FRAMES_COLUMNS``). Enables the tracking tiers.
    links : pd.DataFrame | None, default None
        Pre-computed action->frame pointers (skips internal linking).

    Returns
    -------
    pd.DataFrame
        Sorted copy of ``actions`` (by ``game_id``, ``period_id``, ``time_seconds`` when present,
        then ``action_id``) with 8 appended
        columns: ``enriched_start_x``/``_y``, ``start_coord_source``, ``start_coord_confidence``,
        ``enriched_end_x``/``_y``, ``end_coord_source``, ``end_coord_confidence``.

    Raises
    ------
    ValueError
        If a required column is missing.

    Examples
    --------
    Impute goal-kick origins (events-only) and keep only high-confidence positions::

        actions, _ = gradientsports.convert_to_actions(
            events, home_team_id=100, home_team_start_left=True, goalkeeper_ids={1, 12}
        )
        enriched = add_restart_coordinates(actions)
        confident = enriched[enriched["start_coord_confidence"] >= 0.7]
    """
    missing = [c for c in _ADD_RESTART_COORDS_REQUIRED_COLUMNS if c not in actions.columns]
    if missing:
        raise ValueError(
            f"add_restart_coordinates: actions missing required columns: {sorted(missing)}. "
            f"Got: {sorted(actions.columns)}"
        )
    # Establish chronological order for resolve_restart_geometry's positional next-event shift.
    # A persisted mart may carry a non-chronological action_id (the defect the converter fix removes
    # for fresh conversions), so key on time_seconds when present, with action_id as the tiebreak --
    # NOT action_id alone (spec §3d; mirrors retains()'s robust key). On chronological input this is
    # identical to the old action_id sort. time_seconds is not a required column, so fall back.
    order = _chronological_order(actions)
    sorted_actions = actions.iloc[order].reset_index(drop=True)

    from silly_kicks.tracking._gk_geometry import apply_restart_tripwire, resolve_restart_geometry
    from silly_kicks.tracking._link_identity import remap_links

    # W9.5: the caller's links bind to the row order of `actions`: verify them against it, then map them
    # through the re-sort.
    links = remap_links(links, order, sorted_actions, actions=actions)
    geom = resolve_restart_geometry(sorted_actions, frames=frames, links=links)  # PURE: no tripwire
    geom["type_id"] = sorted_actions["type_id"].to_numpy()  # apply_restart_tripwire needs type_id
    apply_restart_tripwire(geom)  # feature-policy step at the EDGE (spec section 6); mutates geom in place
    for col in (
        "enriched_start_x",
        "enriched_start_y",
        "start_coord_source",
        "start_coord_confidence",
        "enriched_end_x",
        "enriched_end_y",
        "end_coord_source",
        "end_coord_confidence",
    ):
        sorted_actions[col] = geom[col].to_numpy()
    return sorted_actions


def _compute_possession_boundaries(
    sorted_actions: pd.DataFrame,
    since: np.ndarray,
    until: np.ndarray,
    *,
    max_gap_seconds: float,
    retain_on_set_pieces: bool,
    type_ids: dict[str, int],
    set_pieces: frozenset[str],
    defensive_transition_types: tuple[str, ...] = (),
    merge_brief_opposing_actions: int = 0,
    brief_window_seconds: float = 0.0,
) -> np.ndarray:
    """Return a boolean mask: ``True`` at rows that start a new possession.

    Operates on a pre-sorted ``(game_id, period_id, action_id)`` DataFrame.
    Vectorized; no row-level Python iteration. Shared logic of the standard
    and the atomic ``add_possessions``.

    Parameters
    ----------
    sorted_actions : pd.DataFrame
        Action stream, already sorted. Must contain ``game_id``,
        ``period_id``, ``team_id``, ``type_id``.
    since, until : np.ndarray
        The time from row ``i`` to a later row ``j`` is ``until[j] - since[i]``:
        the time of each action, twice. For an action with no time, the ends of
        its range (``silly_kicks._missing.time_range``) give the shortest times
        and so the starts that are sure, or the longest times and so the starts
        that are possible.
    type_ids, set_pieces
        The ids of the action types, and the names of the set-piece restarts.
    max_gap_seconds : float
        Time-gap threshold (seconds) above which a new possession starts
        regardless of team.
    retain_on_set_pieces : bool
        Whether to apply the foul-then-set-piece carve-out.

    Returns
    -------
    np.ndarray
        Shape ``(n,)`` boolean array. ``True`` at rows that begin a new
        possession (game change, period change, gap timeout, or team change
        without carve-out).
    """
    from silly_kicks.id_compat import _is_one_type, ids_equal

    n = len(sorted_actions)
    if n == 0:
        return np.zeros(0, dtype=bool)

    game_id = _raw_ids(_id_keys(sorted_actions["game_id"]))  # a game spelled two ways is one game (ADR-019)
    period_id = float_values(sorted_actions["period_id"])
    team_id = _raw_ids(sorted_actions["team_id"])
    type_id = sorted_actions["type_id"].to_numpy()

    prev_period = np.empty(n, dtype=period_id.dtype)
    prev_team = np.empty(n, dtype=team_id.dtype)
    prev_time = np.empty(n, dtype=since.dtype)
    prev_type = np.empty(n, dtype=type_id.dtype)
    prev_period[0] = period_id[0]
    prev_team[0] = team_id[0]
    prev_time[0] = since[0]
    prev_type[0] = type_id[0]
    prev_period[1:] = period_id[:-1]
    prev_team[1:] = team_id[:-1]
    prev_time[1:] = since[:-1]
    prev_type[1:] = type_id[:-1]

    game_change = np.empty(n, dtype=bool)
    game_change[0] = True
    game_change[1:] = game_id[1:] != game_id[:-1]

    period_change_within_game = (~game_change) & (period_id != prev_period)
    in_play = ~(game_change | period_change_within_game)
    # A range that nothing ends is no gap for a caller who sets no limit (inf).
    gap_timeout = in_play & (max_gap_seconds < np.inf) & ((until - prev_time) >= max_gap_seconds)
    # A team spelled two ways (366 and "366") is one team (ADR-019). A missing id reads as NaN and matches no team.
    # A one-type column cannot spell a team two ways, so it keeps the raw compare (the fast path).
    one_type = _is_one_type(sorted_actions["team_id"])
    same_team = np.zeros(n, dtype=bool) if one_type else ids_equal(pd.Series(team_id), pd.Series(prev_team)).to_numpy()
    # The first row of a period starts a possession by itself: the last row before the break is no row before it.
    team_change = in_play & (team_id != prev_team) & ~same_team

    set_piece_ids = {type_ids[name] for name in set_pieces}
    foul_id = type_ids["foul"]
    is_set_piece = np.isin(type_id, list(set_piece_ids))
    prev_is_foul = prev_type == foul_id
    set_piece_carve_out = retain_on_set_pieces & team_change & is_set_piece & prev_is_foul

    boundary = team_change & ~set_piece_carve_out

    # Rule 2 (PR-S12, 2.1.0): defensive_transition_types — listed types do
    # not trigger team-change boundaries on their own.
    if defensive_transition_types:
        defensive_ids = {type_ids[name] for name in defensive_transition_types}
        is_defensive = np.isin(type_id, list(defensive_ids))
        boundary = boundary & ~is_defensive

    # Rule 1 (PR-S12, 2.1.0): brief-opposing-action merge. For each surviving
    # team-change boundary at row i, look ahead k=1..N rows; if any row i+k
    # has team_id == prev_team[i] (the original team has come back) within
    # the time window AND same game_id/period_id, suppress both the boundary
    # at i AND the boundary at i+k (the team-flip-back).
    if merge_brief_opposing_actions > 0 and brief_window_seconds > 0:
        suppress_at_i = np.zeros(n, dtype=bool)
        suppress_at_k = np.zeros(n, dtype=bool)
        for k in range(1, merge_brief_opposing_actions + 1):
            # Aligned look-ahead: index i sees row i+k; sentinels for last k positions.
            team_at_k = np.empty(n, dtype=team_id.dtype)
            time_at_k = np.empty(n, dtype=until.dtype)
            game_at_k = np.empty(n, dtype=game_id.dtype)
            period_at_k = np.empty(n, dtype=period_id.dtype)
            if n > k:
                team_at_k[: n - k] = team_id[k:]
                time_at_k[: n - k] = until[k:]
                game_at_k[: n - k] = game_id[k:]
                period_at_k[: n - k] = period_id[k:]
            # Sentinels for last k positions: time=+inf forces window check to fail;
            # game/period sentinels also fail the same-game-period check.
            team_at_k[n - k :] = team_id[-1]  # arbitrary; never used due to sentinels below
            time_at_k[n - k :] = np.inf
            game_at_k[n - k :] = -1
            period_at_k[n - k :] = -1

            same_game_period = (game_at_k == game_id) & (period_at_k == period_id)
            within_time = (time_at_k - since) <= brief_window_seconds
            team_back = team_at_k == prev_team
            if not one_type:
                team_back |= ids_equal(pd.Series(team_at_k), pd.Series(prev_team)).to_numpy()
            match = boundary & same_game_period & within_time & team_back

            suppress_at_i |= match
            # Shift match by k positions to mark the team-flip-back boundary for suppression.
            shifted = np.zeros(n, dtype=bool)
            if n > k:
                shifted[k:] = match[: n - k]
            suppress_at_k |= shifted

        boundary = boundary & ~suppress_at_i & ~suppress_at_k

    return game_change | period_change_within_game | gap_timeout | boundary


@nan_safe_enrichment
def add_possessions(
    actions: pd.DataFrame,
    *,
    max_gap_seconds: float = 7.0,
    retain_on_set_pieces: bool = True,
    merge_brief_opposing_actions: int = 0,
    brief_window_seconds: float = 0.0,
    defensive_transition_types: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Assign a per-match possession-sequence integer to each SPADL action.

    Provider-agnostic possession reconstruction. Adds a ``possession_id``
    column (int64) to a copy of ``actions`` based on a team-change-with-
    carve-outs heuristic. The counter is per-match: it resets to 0 at each
    new ``game_id`` and is monotonically non-decreasing within a game.

    Algorithm
    ---------
    Actions are sorted by ``(game_id, period_id, time_seconds, action_id)`` (by
    ``action_id`` alone when ``time_seconds`` is absent) -- robust to a mart's
    non-chronological ``action_id`` (spec §3d). A possession boundary is emitted
    when ANY of:

    1. ``game_id`` changes (counter resets to 0).
    2. ``period_id`` changes within the same game (counter increments).
    3. The time gap to the previous action is ``>= max_gap_seconds``.
    4. ``team_id`` changes from the previous action, EXCEPT when
       ``retain_on_set_pieces=True`` AND the current action is a set-piece
       restart (``freekick_short/_crossed``, ``corner_short/_crossed``,
       ``throw_in``, ``goalkick``) AND the previous action was a foul by
       the opposing team. In that case the team-change is NOT a possession
       boundary — the team that won the foul resumes its possession.

    The carve-out is approximate (StatsBomb's proprietary possession rules
    capture additional context like merging brief opposing-team actions
    back into the containing possession). At the default
    ``max_gap_seconds=7.0`` (PR-S12, 2.1.0) and all opt-in rules disabled,
    the heuristic empirically achieves on 64 StatsBomb WorldCup-2018 matches:

        - Boundary recall: ~0.94 (worst-match 0.85).
        - Boundary precision: ~0.44 (worst-match 0.35).
        - Boundary F1: ~0.60.

    Recall is the meaningful metric for downstream consumers — possessions
    detected by the heuristic correspond to real possession changes. The
    precision gap reflects the algorithm class, not a defect. Consumers
    needing strict StatsBomb-equivalent semantics should use the native
    possession_id where available; the heuristic is a possession proxy
    for sources without one (Wyscout, Sportec, Metrica, etc.).

    Opt-in precision-improvement rules (PR-S12, 2.1.0)
    --------------------------------------------------
    Three opt-in keyword-only parameters trade precision for recall on the
    same algorithm class. Measured on 64 WC-2018 matches:

    +--------------------------------------------------+--------+--------+------+--------+
    | Setting                                          | P_mean | R_mean | F1   | R_min  |
    +==================================================+========+========+======+========+
    | (default, all rules off)                         | 0.44   | 0.94   | 0.60 | 0.85   |
    +--------------------------------------------------+--------+--------+------+--------+
    | ``defensive_transition_types=("interception",    | 0.46   | 0.92   | 0.61 | 0.85   |
    |   "clearance")``                                 |        |        |      |        |
    +--------------------------------------------------+--------+--------+------+--------+
    | ``merge_brief_opposing_actions=2,                | 0.48   | 0.91   | 0.63 | 0.84   |
    |   brief_window_seconds=2.0``                     |        |        |      |        |
    +--------------------------------------------------+--------+--------+------+--------+
    | ``merge_brief_opposing_actions=3,                | 0.53   | 0.88   | 0.66 | 0.81   |
    |   brief_window_seconds=3.0`` (R_min < 0.85)      |        |        |      |        |
    +--------------------------------------------------+--------+--------+------+--------+

    The table is older than a repair of the merge rule: it no longer takes away
    the start of the first possession of a period. That is at most one start at
    a break, and the table was not measured again.

    See :func:`boundary_metrics` for downstream measurement.

    NaN values in caller-supplied identifier columns (e.g. ``team_id``)
    are treated as "not identifiable" for that row's enrichment lookup;
    boundaries are determined by team-change / time-gap / set-piece rules
    that are NaN-safe by construction. See ADR-003.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL action stream. Must contain ``game_id``, ``period_id``,
        ``action_id``, ``time_seconds``, ``team_id``, ``type_id``. Other
        columns are preserved unchanged.
    max_gap_seconds : float, default 7.0
        Time-gap threshold (seconds) above which a new possession starts
        even if the team hasn't changed. Set to ``float("inf")`` to disable.

        .. versionchanged:: 2.1.0
            Default changed from 5.0 to 7.0 — empirically Pareto-optimal at
            the per-match recall floor on 64 WC-2018 matches. To restore
            1.x-2.0.x behavior, pass ``max_gap_seconds=5.0`` explicitly.
    retain_on_set_pieces : bool, default True
        Whether to apply the foul-then-set-piece carve-out (see Algorithm).
    merge_brief_opposing_actions : int, default 0
        Maximum number of consecutive opposing-team actions to merge back
        into the containing possession. Both this AND ``brief_window_seconds``
        must be > 0 to enable; both 0 disables. Recommended:
        ``merge_brief_opposing_actions=2, brief_window_seconds=2.0``.

        .. versionadded:: 2.1.0
    brief_window_seconds : float, default 0.0
        Time window (seconds) for the brief-opposing-action merge rule.
        See ``merge_brief_opposing_actions`` for activation pairing.

        .. versionadded:: 2.1.0
    defensive_transition_types : tuple[str, ...], default ()
        Action type names that should NOT trigger team-change boundaries
        on their own. Must be a subset of
        :attr:`silly_kicks.spadl.config.actiontypes`. Empty tuple disables.
        Recommended: ``("interception", "clearance")``.

        .. versionadded:: 2.1.0

    Returns
    -------
    pd.DataFrame
        A copy of ``actions`` with an additional ``possession_id: int64``
        column, in the sort order above; a game spelled two ways sorts by its
        canonical key (ADR-019), so such a frame's games come in that key's order.
        A number is a name: it is equal only within one call, because a time that
        another call lacks can move it. Compare which rows belong together.

        An action with no time has the possession that its place in the order
        gives. Where one time between its neighbours starts a possession and
        another does not, the possession is missing, up to the next start that is
        sure. A row with no period has none, and so has each row of a game with
        no time at all. A missing one is ``<NA>``, and the column is ``Int64``
        for such a table only (ADR-141).

    Raises
    ------
    ValueError
        If any required column is missing or if ``max_gap_seconds`` is
        negative.

    Examples
    --------
    Reconstruct possessions for any provider's SPADL output::

        actions, _ = statsbomb.convert_to_actions(events, home_team_id=100)
        actions = add_possessions(actions)
        # actions["possession_id"] now contains a per-match possession sequence.

    Validate a heuristic against a provider's native possession_id by
    preserving the source field through conversion (silly-kicks 1.1.0+)::

        actions, _ = statsbomb.convert_to_actions(
            events, home_team_id=100, preserve_native=["possession"]
        )
        actions = add_possessions(actions)
        # Compare actions["possession_id"] (heuristic) to actions["possession"] (native).
    """
    return _add_possessions(
        actions,
        max_gap_seconds=max_gap_seconds,
        retain_on_set_pieces=retain_on_set_pieces,
        merge_brief_opposing_actions=merge_brief_opposing_actions,
        brief_window_seconds=brief_window_seconds,
        defensive_transition_types=defensive_transition_types,
        type_ids=spadlconfig.actiontype_id,
        set_pieces=_SET_PIECE_RESTART_TYPE_NAMES,
    )


def _add_possessions(
    actions: pd.DataFrame,
    *,
    max_gap_seconds: float,
    retain_on_set_pieces: bool,
    merge_brief_opposing_actions: int,
    brief_window_seconds: float,
    defensive_transition_types: tuple[str, ...],
    type_ids: dict[str, int],
    set_pieces: frozenset[str],
    transparent: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """The one body of the standard and the atomic ``add_possessions``. A row of a ``transparent`` type starts no
    possession and is no previous row of another one: it has the possession of the row before it."""
    missing = [c for c in _ADD_POSSESSIONS_REQUIRED_COLUMNS if c not in actions.columns]
    if missing:
        raise ValueError(
            f"add_possessions: actions missing required columns: {sorted(missing)}. Got: {sorted(actions.columns)}"
        )
    if max_gap_seconds < 0:
        raise ValueError(f"add_possessions: max_gap_seconds must be >= 0, got {max_gap_seconds}")
    if merge_brief_opposing_actions < 0:
        raise ValueError(
            f"add_possessions: merge_brief_opposing_actions must be >= 0, got {merge_brief_opposing_actions}"
        )
    if brief_window_seconds < 0:
        raise ValueError(f"add_possessions: brief_window_seconds must be >= 0, got {brief_window_seconds}")
    if (merge_brief_opposing_actions > 0) != (brief_window_seconds > 0):
        raise ValueError(
            "add_possessions: merge_brief_opposing_actions and brief_window_seconds must "
            "both be > 0 to enable the brief-opposing-merge rule, or both 0 to disable. "
            f"Got merge_brief_opposing_actions={merge_brief_opposing_actions}, "
            f"brief_window_seconds={brief_window_seconds}."
        )
    invalid_defensive = [t for t in defensive_transition_types if t not in type_ids]
    if invalid_defensive:
        raise ValueError(
            f"add_possessions: defensive_transition_types contains unknown action types: "
            f"{sorted(invalid_defensive)}. Valid types: {sorted(type_ids.keys())}"
        )

    # Sort by canonical SPADL order. Stable sort preserves original-row order on ties. A game spelled two ways is one
    # game (ADR-019): the boundaries and the per-game count below run on its canonical key; each row keeps its spelling.
    sorted_actions, own_spelling = _canonical_game_sort(actions)

    n = len(sorted_actions)
    if n == 0:
        sorted_actions["possession_id"] = pd.Series([], dtype=np.int64)
        return sorted_actions

    first, last = time_range(sorted_actions)
    game = sorted_actions.groupby("game_id", sort=False, dropna=False).ngroup().to_numpy()
    timed = ~missing_rows(sorted_actions, "time_seconds")
    placed = ~missing_rows(sorted_actions, "period_id")
    if not timed.all():  # in a game with no time at all no gap can be read, so none of its rows has a possession
        placed &= pd.Series(timed).groupby(game).transform("any").to_numpy()
    passed_over = np.isin(sorted_actions["type_id"].to_numpy(), [type_ids[name] for name in transparent])
    rows = np.flatnonzero(placed & ~passed_over)

    def starts(since: np.ndarray, until: np.ndarray) -> np.ndarray:
        return _compute_possession_boundaries(
            sorted_actions if len(rows) == n else sorted_actions.iloc[rows],
            since[rows],
            until[rows],
            max_gap_seconds=max_gap_seconds,
            retain_on_set_pieces=retain_on_set_pieces,
            type_ids=type_ids,
            set_pieces=set_pieces,
            defensive_transition_types=defensive_transition_types,
            merge_brief_opposing_actions=merge_brief_opposing_actions,
            brief_window_seconds=brief_window_seconds,
        )

    sure = starts(last, first)
    missing_number = np.zeros(len(rows), dtype=bool)
    if first is not last:
        sure[_with_a_start_between(sure, timed[rows], first[rows], max_gap_seconds)[1]] = True
        missing_number = _in_no_sure_possession(sure, starts(first, last), timed[rows])

    # Per-game cumulative count of new-possession events; subtract 1 so the first row of each
    # game is possession_id=0 (game_change is True there → cumsum starts at 1 → -1 = 0).
    number = np.full(n, np.nan)
    number[rows] = np.where(missing_number, np.nan, pd.Series(sure).groupby(game[rows]).cumsum() - 1)
    if passed_over.any():
        beside = pd.Series(rows, index=rows).reindex(range(n)).groupby(game)
        near = beside.ffill().fillna(beside.bfill()).fillna(n).to_numpy(dtype=np.int64)
        carried = placed & passed_over
        number[carried] = np.append(number, 0.0)[near[carried]]  # 0: a game of such rows alone
    whole = not np.isnan(number).any()
    sorted_actions["possession_id"] = number.astype(np.int64) if whole else pd.array(number, dtype="Int64")
    return own_spelling(sorted_actions)


def _possession_starts(ordered: pd.DataFrame, **rules: Any) -> tuple[np.ndarray, np.ndarray]:
    """Whether each row of ``add_possessions(actions, **rules)`` starts a possession at each place of the actions with
    no time, and whether it starts one at some place. The two are equal where each action has a time."""
    first, last = time_range(ordered)
    given = {**(add_possessions.__kwdefaults__ or {}), **rules}
    given.update(type_ids=spadlconfig.actiontype_id, set_pieces=_SET_PIECE_RESTART_TYPE_NAMES)
    sure = _compute_possession_boundaries(ordered, last, first, **given)
    return sure, sure if first is last else _compute_possession_boundaries(ordered, first, last, **given)


def _with_a_start_between(
    sure: np.ndarray, timed: np.ndarray, seconds: np.ndarray, max_gap_seconds: float
) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of neighbours with a time, by row, that have a start between them at each place of the rows with no
    time, though none of these rows starts a possession at each place: one of the k gaps reaches the limit h for
    certain when their sum reaches k * h."""
    at, block = np.flatnonzero(timed), np.cumsum(sure)
    found = (np.diff(block[at]) == 0) & (np.diff(seconds[at]) >= np.diff(at) * max_gap_seconds)
    return at[:-1][found], at[1:][found]


def _other_possession(ordered: pd.DataFrame, **rules: Any) -> Callable[[int, int], tuple[bool, bool]]:
    """A reader of two rows ``i < j`` of one game and period: can ``j`` be in another possession than ``i``, and is it
    in another one at each place of the rows with no time?

    ``ordered`` stands in the order of :func:`silly_kicks._missing.scan_rows`. Two rows with a number of the table are
    compared by it. Else the answer hangs on the row at which the possession of ``i`` can have ended: by
    :func:`silly_kicks._missing.possession_ends` where the table has numbers, and by the starts of
    ``add_possessions(..., **rules)`` where it has none."""
    n = len(ordered)
    if "possession_id" in ordered.columns:
        number, _ = pd.factorize(ordered["possession_id"])
        first, last = possession_ends(ordered)
    else:
        number, rows = np.full(n, -1), np.arange(n + 1)
        sure, possible = _possession_starts(ordered, **rules)
        timed = ~missing_rows(ordered, "time_seconds")
        limit = {**(add_possessions.__kwdefaults__ or {}), **rules}["max_gap_seconds"]
        before, after = _with_a_start_between(sure, timed, float_values(ordered["time_seconds"]), limit)
        starts = np.where(np.append([possible, sure], [[True], [True]], axis=1), rows, n)
        starts[1, before + 1] = np.minimum(starts[1, before + 1], after)
        first, last = np.minimum.accumulate(starts[:, ::-1], axis=1)[:, ::-1][:, 1:]  # the next start after each row

    def read(i: int, j: int) -> tuple[bool, bool]:
        if number[i] != -1 and number[j] != -1:
            return (number[i] != number[j],) * 2
        return j >= first[i], j >= last[i]

    return read


def _in_no_sure_possession(sure: np.ndarray, possible: np.ndarray, timed: np.ndarray) -> np.ndarray:
    """The rows whose possession is another one at another time of an action with no time.

    Between two sure starts, the first row with a time has the number, or the first row where none has a time. A row
    with a possible start between it and that row can be in another possession."""
    block, opened = np.cumsum(sure), pd.Series(np.cumsum(possible & ~sure))
    held = opened.where(timed).groupby(block).transform("first")
    return opened.ne(held.fillna(opened.groupby(block).transform("first"))).to_numpy()


class BoundaryMetrics(TypedDict):
    """Boundary-detection metrics returned by :func:`boundary_metrics`.

    All three values are floats in ``[0.0, 1.0]``. When a denominator is
    zero (no boundaries in either input, no boundaries in the heuristic,
    or no boundaries in the native), the corresponding metric is reported
    as ``0.0`` rather than raising — callers can compute on degenerate
    sequences (empty, single-row, all-constant) without guarding.
    """

    precision: float
    recall: float
    f1: float


def boundary_metrics(
    *,
    heuristic: pd.Series,
    native: pd.Series,
) -> BoundaryMetrics:
    """Boundary precision / recall / F1 between two possession-id sequences.

    Compares two integer possession-id sequences over identical row order
    (typically: :func:`add_possessions`'s heuristic output and a provider's
    native possession_id, both on the same SPADL action stream). Reports
    where the two sequences emit possession boundaries — invariant under
    counter relabeling, since boundaries are detected as consecutive-row
    inequality regardless of the absolute id values.

    Empirical baselines on StatsBomb open-data for silly-kicks's
    :func:`add_possessions` (3 matches across Women's World Cup,
    Champions League, Premier League):

    - Recall ~0.93 — every real possession boundary is detected.
    - Precision ~0.42 — the heuristic emits ~2x more boundaries than
      StatsBomb's native annotation (the precision gap reflects the
      team-change-with-carve-outs algorithm class, not a defect).
    - F1 ~0.58.

    Recall is the meaningful regression signal. F1 conflates two
    independent signals with very different magnitudes; consumers
    should report F1 alongside but should not treat it as a primary
    metric.

    Parameters
    ----------
    heuristic : pd.Series
        Possession-id sequence from ``add_possessions`` (or any other
        heuristic). Integer-typed.
    native : pd.Series
        Provider-native possession-id sequence (e.g. StatsBomb
        ``possession``). Same length and row order as ``heuristic``.

        A pair of neighbours with a missing id in one of the two sequences
        counts in no figure.

    Returns
    -------
    BoundaryMetrics
        ``{"precision": ..., "recall": ..., "f1": ...}``. Returns ``0.0``
        for any metric whose denominator is zero (empty / single-row /
        constant sequences, or no boundaries on one side).

    Raises
    ------
    ValueError
        If ``len(heuristic) != len(native)``.

    Examples
    --------
    Validate :func:`add_possessions` against StatsBomb native::

        actions, _ = statsbomb.convert_to_actions(
            events, home_team_id=100, preserve_native=["possession"]
        )
        actions = add_possessions(actions)
        m = boundary_metrics(
            heuristic=actions["possession_id"],
            native=actions["possession"].astype("int64"),
        )
        # m["recall"] ~0.93, m["precision"] ~0.42, m["f1"] ~0.58 on
        # typical StatsBomb open-data matches.
    """
    if len(heuristic) != len(native):
        raise ValueError(
            f"boundary_metrics: heuristic and native must have the same length. "
            f"Got len(heuristic)={len(heuristic)} vs len(native)={len(native)}."
        )

    # Degenerate sizes: 0 or 1 → no consecutive pairs → no boundaries.
    n = len(heuristic)
    if n < 2:
        return BoundaryMetrics(precision=0.0, recall=0.0, f1=0.0)

    known = (heuristic.notna().to_numpy() & native.notna().to_numpy()).astype(bool)
    known = known[1:] & known[:-1]
    h_changes = heuristic.ne(heuristic.shift(1)).iloc[1:].fillna(False).to_numpy(dtype=bool) & known
    n_changes = native.ne(native.shift(1)).iloc[1:].fillna(False).to_numpy(dtype=bool) & known

    tp = int((h_changes & n_changes).sum())
    fp = int((h_changes & ~n_changes).sum())
    fn = int((~h_changes & n_changes).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return BoundaryMetrics(precision=precision, recall=recall, f1=f1)


def _resolve_next_touch_positions(actions: pd.DataFrame) -> pd.Series:
    """POSITIONAL index of each action's next same-team touch (or <NA>). Private
    single-source for resolve_next_touch_receiver + packing's reception-anchored
    secured window. Skips non_action AND foul rows (neither is a ball touch: the
    fouler must never resolve as a receiver, and an advantage-played opponent
    foul must not block resolution -- TF-49 execution-review fix); never crosses
    a (game_id, period_id) boundary; opponent-next -> <NA>. Returns Int64
    positions into ``actions``'s positional order, indexed 0..n-1.
    """
    non_touch_ids = [spadlconfig.actiontype_id["non_action"], spadlconfig.actiontype_id["foul"]]
    a = actions.reset_index(drop=True)
    if len(a) == 0:
        return pd.Series(pd.NA, index=a.index, dtype="Int64")

    a = a.assign(game_id=_id_keys(a["game_id"]))  # ADR-019: a game spelled two ways is one game for the sort and groups

    # Chronological order for the positional next-touch .shift (spec §3d); a row with no time keeps its place in it
    # (ADR-141). NO reset_index -- the index mapping back to `a`'s positions below relies on `a`'s 0..n-1 index.
    s = a.iloc[_chronological_order(a)]
    s_touch = s[~np.isin(s["type_id"].to_numpy(), non_touch_ids)]
    grp = [s_touch["game_id"].to_numpy(), s_touch["period_id"].to_numpy()]

    pos = pd.Series(s_touch.index.to_numpy(), index=s_touch.index)  # labels == positions
    next_pos = pos.groupby(grp).shift(-1).astype("Int64")
    next_team = s_touch.groupby(grp)["team_id"].shift(-1)

    from silly_kicks.id_compat import ids_equal

    same = ids_equal(s_touch["team_id"], next_team).to_numpy()  # positional ndarray
    next_pos = next_pos.where(same)  # positional ndarray mask (same order as s_touch)

    out = pd.Series(pd.NA, index=a.index, dtype="Int64")
    out.loc[next_pos.index] = next_pos  # RangeIndex labels == positions, unique
    return out


def resolve_next_touch_receiver(actions: pd.DataFrame, *, positions: pd.Series | None = None) -> pd.Series:
    """Per action, the player_id of the NEXT same-team touch (packing-agnostic).

    ``positions`` optionally supplies a precomputed ``_resolve_next_touch_positions``
    output (one sort/groupby pass per match instead of two -- add_packing does this).

    The next TOUCH strictly after each action within its ``(game_id, period_id)``
    group (ordered by ``action_id``), skipping ``non_action`` AND ``foul`` rows
    (neither is a ball touch: Gradient Sports emits non-touch ``non_action`` rows,
    and an intervening foul -- including an advantage-played opponent foul -- must
    neither become the receiver nor block resolution).
    Opponent-next / period-end / NaN source id -> <NA>.
    Resolution is generic for EVERY action type -- domain masks (e.g. packing's
    dribble exclusion) belong to consumers. Positional implementation (ADR-019 /
    PR-S110 lesson); safe for non-RangeIndex and duplicate-index callers.

    Dtype contract (TF-49 review F5): nullable Int64 and object id columns shift
    natively; a plain int64 source is pre-converted to Int64 (lossless, NA-safe),
    and so is a float64 source (the NaN-coded-int convention, e.g. HDF5 fixtures
    and ``defending_gk_player_id``-style columns -- a non-integral float id raises
    loudly rather than silently rounding); the result NEVER float64-upcasts.

    Examples
    --------
    Resolve the next same-team touch for every SPADL action of a match::

        from silly_kicks.spadl.utils import resolve_next_touch_receiver

        receiver = resolve_next_touch_receiver(actions)
        receiver.head()
    """
    pid = actions["player_id"].reset_index(drop=True)
    if (
        pd.api.types.is_integer_dtype(pid.dtype) and not isinstance(pid.dtype, pd.Int64Dtype)
    ) or pd.api.types.is_float_dtype(pid.dtype):
        pid = pid.astype("Int64")

    next_pos = positions.reset_index(drop=True) if positions is not None else _resolve_next_touch_positions(actions)
    out = pd.Series(pd.NA, index=next_pos.index, dtype=pid.dtype, name="receiver_player_id")
    resolved = next_pos.notna()
    out.loc[resolved] = pid.iloc[next_pos[resolved].astype("int64")].to_numpy()
    out.index = actions.index  # positional reattach; duplicate-safe
    return out


class CoverageMetrics(TypedDict):
    """Per-action-type coverage statistics for a SPADL action stream.

    Returned by :func:`coverage_metrics` for downstream coverage validation
    and silly-kicks's own cross-provider parity regression gate.

    Attributes
    ----------
    counts : dict[str, int]
        Maps action-type name to row count. Action-type names are resolved
        from ``type_id`` via :func:`silly_kicks.spadl.config.actiontypes_df`.
        ``type_id`` values not found in the canonical spadlconfig vocabulary
        are reported under the name ``"unknown"`` (no exception raised).
    missing : list[str]
        Action types that the caller passed via ``expected_action_types`` but
        which produced zero rows in ``actions``. Returned sorted (so test
        assertions are stable). Empty list when ``expected_action_types`` is
        ``None`` or every expected type was present.
    total_actions : int
        Row count of the input ``actions`` DataFrame.
    """

    counts: dict[str, int]
    missing: list[str]
    total_actions: int


def coverage_metrics(
    *,
    actions: pd.DataFrame,
    expected_action_types: set[str] | None = None,
) -> CoverageMetrics:
    """Compute SPADL action-type coverage for an action DataFrame.

    Resolves ``type_id`` to action-type name via
    :func:`silly_kicks.spadl.config.actiontypes_df` and counts each action
    type present. When ``expected_action_types`` is provided, returns any
    of those types with zero rows under ``missing``.

    Use cases:

    1. Test discipline — assert converter X emits action types Y on a
       fixture (used by silly-kicks 1.10.0's cross-provider parity
       regression gate).
    2. Downstream validation — consumers calling silly-kicks-converted
       bronze data can verify expected coverage before downstream
       aggregation.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL action stream. Must contain ``type_id``.
    expected_action_types : set[str] or None, default ``None``
        Action type names expected to be present. Returned (sorted) as
        ``missing`` if absent. ``None`` skips the expectation check; an
        empty list is then returned for ``missing``.

    Returns
    -------
    CoverageMetrics
        ``{"counts": {...}, "missing": [...], "total_actions": N}``.

    Raises
    ------
    ValueError
        If the ``type_id`` column is missing.

    Examples
    --------
    Validate IDSSE bronze→SPADL output covers all expected action types::

        from silly_kicks.spadl import sportec, coverage_metrics
        actions, _ = sportec.convert_to_actions(
            events, home_team_id="HOME", goalkeeper_ids={"DFL-OBJ-..."}
        )
        m = coverage_metrics(
            actions=actions,
            expected_action_types={"pass", "shot", "tackle", "keeper_pick_up"},
        )
        assert not m["missing"], f"Missing action types: {m['missing']}"
    """
    return _coverage_metrics(actions, expected_action_types, actiontypes=spadlconfig.actiontypes)


def _coverage_metrics(
    actions: pd.DataFrame, expected_action_types: set[str] | None, *, actiontypes: list[str]
) -> CoverageMetrics:
    """The body of :func:`coverage_metrics`, shared with the atomic twin, which passes its own action types."""
    if "type_id" not in actions.columns:
        raise ValueError(f"coverage_metrics: actions missing required 'type_id' column. Got: {sorted(actions.columns)}")

    n = len(actions)
    counts: dict[str, int] = {}
    if n > 0:
        # Reverse map: id -> name. Built from the caller's config
        # (single source of truth). Out-of-vocab ids report as "unknown".
        id_to_name = {i: name for i, name in enumerate(actiontypes)}
        type_id_arr = actions["type_id"].to_numpy()
        # Tally with deterministic insertion order (numpy iteration order on
        # the input array). Equivalent to pd.value_counts but preserves
        # first-seen ordering for stable user-facing output.
        for tid in type_id_arr:
            if pd.isna(tid):
                name = "unknown"
            else:
                name = id_to_name.get(int(tid), "unknown")
            counts[name] = counts.get(name, 0) + 1

    expected = set(expected_action_types) if expected_action_types else set()
    missing = sorted(expected - set(counts.keys())) if expected else []

    return CoverageMetrics(counts=counts, missing=missing, total_actions=n)


@nan_safe_enrichment
def add_names(actions: pd.DataFrame) -> pd.DataFrame:
    """Add the type name, result name and bodypart name to a SPADL dataframe.

    All columns not in the SPADL schema are preserved unchanged.

    NaN values in caller-supplied identifier columns (e.g. ``type_id``)
    are treated as "not identifiable" for that row's enrichment lookup;
    NaN type/result/bodypart ids produce NaN name outputs via the
    underlying merge. See ADR-003.

    Parameters
    ----------
    actions : pd.DataFrame
        A SPADL dataframe.

    Returns
    -------
    pd.DataFrame
        The original dataframe with 'type_name', 'result_name' and
        'bodypart_name' appended.

    .. note::
        All caller-added columns (e.g. ``match_id``, ``competition_id``,
        ``data_source``) are preserved in the returned DataFrame alongside
        the three appended name columns.

    Examples
    --------
    Append name columns for human-readable diagnostics::

        actions, _ = statsbomb.convert_to_actions(events, home_team_id=100)
        actions = add_names(actions)
        # actions now has type_name / result_name / bodypart_name string columns:
        actions[["type_name", "result_name", "bodypart_name"]].head()
    """
    return _add_names(actions, config=spadlconfig, results=True)


def _add_names(actions: pd.DataFrame, *, config: ModuleType, results: bool) -> pd.DataFrame:
    """The body of :func:`add_names`, shared with the atomic twin: atomic SPADL has no results."""
    names = ["type_name", "result_name", "bodypart_name"] if results else ["type_name", "bodypart_name"]
    out = actions.drop(columns=names, errors="ignore").merge(config.actiontypes_df(), how="left")
    if results:
        out = out.merge(config.results_df(), how="left")
    return out.merge(config.bodyparts_df(), how="left").set_index(actions.index)


def play_left_to_right(actions: pd.DataFrame, home_team_id: int | str) -> pd.DataFrame:
    """Mirror away-team rows from absolute-frame to SPADL LTR convention.

    Public boundary helper for callers who hold actions in
    absolute-frame-home-right convention (home team plays LTR, away team plays
    RTL in absolute coordinates) and want to convert them to canonical SPADL
    "all teams attack left-to-right" convention. Mirrors
    ``(start_x, start_y) / (end_x, end_y)`` of every row whose
    ``team_id != home_team_id``.

    .. versionchanged:: 3.0.0
        ADR-006 / PR-S22: every silly-kicks SPADL converter now outputs
        canonical SPADL LTR directly via :func:`to_spadl_ltr` -- you should NOT
        call this function on output from ``statsbomb.convert_to_actions`` etc.
        The function is retained as a public utility for callers who load
        actions from outside silly-kicks (e.g. raw socceraction output).

    Parameters
    ----------
    actions : pd.DataFrame
        Actions in absolute-frame-home-right convention.
    home_team_id : int | str
        ID of the home team. Must be comparable to the ``actions["team_id"]``
        id domain: ``team_id`` dtype is provider-dependent (``int64`` for
        StatsBomb / Opta / Wyscout, object-string for the kloppy-family and
        Sportec, nullable ``Int64`` for Gradient Sports). Comparison is
        dtype-safe (ADR-019), so a value-equal scalar of either dtype resolves
        identically -- but the VALUE must identify the home team.

    Returns
    -------
    pd.DataFrame
        Actions with all rows oriented left-to-right.

    See Also
    --------
    silly_kicks.spadl.to_spadl_ltr : Canonical normalizer used inside converters
        (supports possession-perspective, absolute-frame, and per-period inputs).
    silly_kicks.vaep.features.play_left_to_right : Equivalent for gamestates.

    Examples
    --------
    Convert externally-loaded absolute-frame actions to SPADL LTR::

        from silly_kicks.spadl import play_left_to_right

        ltr = play_left_to_right(absolute_frame_actions, home_team_id=100)
        # All away-team actions now have flipped (start_x, start_y) / (end_x, end_y).
    """
    from silly_kicks.id_compat import ids_match

    # ADR-045: reflect by declared kind so enrichment coordinate columns (ADR-025
    # enriched_start_x/_y, enriched_end_x/_y) mirror alongside the canonical four.
    #
    # NO .fillna(False) HERE. ids_match ends in _as_bool (id_compat.py:272-274) =
    # .fillna(False).astype(bool), so it returns non-nullable np.bool_ (a fillna would be
    # dead); and because NA resolves to False INSIDE ids_match, `~` sends it to the away
    # branch -- an NA team_id IS mirrored, matching orientation.py:210-218, which warns
    # explicitly against "hardening" it. Do not add a .notna() guard.
    away_idx = ~ids_match(actions.team_id, home_team_id)
    return reflect(actions, away_idx, kinds=SPADL_REFLECTION_KINDS)


def _blocked_flag(
    n: int,
    *,
    applicable: "np.ndarray | pd.Series | None" = None,
    blocked: "np.ndarray | pd.Series | pd.api.extensions.ExtensionArray | None" = None,
) -> "pd.arrays.BooleanArray":
    """Build a length-``n`` nullable-boolean ``"boolean"`` block-flag column.

    - ``applicable=None`` -> every row ``pd.NA`` (the provider cannot encode the signal).
    - otherwise -> ``blocked`` (True/False) on the rows where ``applicable`` is True,
      ``pd.NA`` everywhere else. A non-shot / non-cross row is *not applicable* -> ``pd.NA``,
      never ``False`` (block-detection spec §3: ``pd.NA`` = "not a shot/cross OR unknown provider").

    ``applicable`` must be a clean boolean mask; ``blocked`` may carry NA -> it is coerced to
    ``False`` (a bare ``np.asarray(blocked, dtype=bool)`` would turn NA -> True, the repo's
    documented ``astype(bool)`` string/NaN trap).
    """
    values = np.full(n, None, dtype=object)
    if applicable is not None:
        mask = np.asarray(applicable, dtype=bool)
        # pandas-stubs's `array` overloads reject the `np.ndarray | Series` input type; the runtime
        # accepts it and coerces NA -> False (NOT True, the `astype(bool)` trap).
        blocked_clean = (
            pd.array(blocked, dtype="boolean")  # type: ignore[reportCallIssue, reportArgumentType]
            .fillna(False)
            .to_numpy(dtype=bool)
        )
        values[mask] = blocked_clean[mask]
    return pd.array(values, dtype="boolean")


def _sort_actions_chronological_or_action_id(actions: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted copy of ``actions`` for an order-sensitive consumer.

    Keyed on ``(game_id, period_id, time_seconds, action_id)`` when ``time_seconds`` is present,
    else ``(game_id, period_id, action_id)``. A persisted mart may carry a non-chronological
    ``action_id`` (the defect the converter fix removes only for FRESH conversions -- consumers that
    read marts bypass the ``_finalize_output`` guard), so any consumer doing neighbour / ``.shift`` /
    window lookups must establish order by ``time_seconds`` with ``action_id`` as the tiebreak, NOT
    ``action_id`` alone (spec 2026-08-20 §3d; mirrors ``retains()``'s robust key). A no-op on
    chronological input. ``time_seconds`` is not universally required by every consumer, hence the
    fallback. Resets the index (drop) like the action_id-alone sorts it replaces. ``mergesort`` is
    stable, so co-timestamped rows keep their native adjacency.
    """
    return actions.iloc[_chronological_order(actions)].reset_index(drop=True)


def _canonical_game_sort(actions: pd.DataFrame) -> tuple[pd.DataFrame, Callable[[pd.DataFrame], pd.DataFrame]]:
    """`_sort_actions_chronological_or_action_id` for a consumer that groups by game, and the function that gives each
    row of its result its own ``game_id`` spelling back. A game spelled two ways (7 and ``"7"``) is one game (ADR-019):
    the sorted frame then carries the canonical key, so the caller's game boundaries and counts run on it, and the games
    come in canonical-key order. Otherwise this is today's sort. A one-type column skips the canonical keys (speed)."""
    from silly_kicks.id_compat import _is_one_type, canonical_id_series

    raw = actions["game_id"]
    cg = None if _is_one_type(raw) else canonical_id_series(raw)
    if cg is None or cg.nunique() == raw.nunique():
        return _sort_actions_chronological_or_action_id(actions), lambda frame: frame
    keyed = actions.assign(game_id=cg.to_numpy(dtype=object, na_value=np.nan))  # NaN: a missing game as today
    order = _chronological_order(keyed)
    spelling = raw.iloc[order].reset_index(drop=True)
    return keyed.iloc[order].reset_index(drop=True), lambda frame: frame.assign(game_id=spelling)


def _chronological_order(actions: pd.DataFrame) -> np.ndarray:
    """The row positions of ``actions`` in the order of :func:`_sort_actions_chronological_or_action_id`.

    ``actions.iloc[order]`` is the sorted frame. A function that re-sorts ``actions`` and then passes caller
    ``links`` on maps them through this permutation with ``remap_links`` (spec 2026-11-08 tracking-batch
    section 4.9 W9.5): pointers bind to the row order of the frame they were built on.

    A row with no time keeps its place in action_id order: the sort reads the time of the row before it there, or of
    the row after it when no row before it has one. A column with no time at all is not filled.
    """
    cols = [c for c in ("game_id", "period_id", "time_seconds", "action_id") if c in actions.columns]
    keyed = actions[cols].reset_index(drop=True)  # the sort keys only: no copy of the rows
    no_time = keyed["time_seconds"].isna() if "time_seconds" in cols else pd.Series(dtype=bool)
    if "action_id" in cols and no_time.any() and not no_time.all():
        keyed["time_seconds"] = float_values(keyed["time_seconds"])
        by_id = keyed.sort_values(["game_id", "period_id", "action_id"], kind="mergesort", key=by_number)
        times = by_id.groupby(["game_id", "period_id"], sort=False, dropna=False)["time_seconds"]
        keyed["time_seconds"] = keyed["time_seconds"].fillna(times.ffill().fillna(times.bfill()))
    return keyed.sort_values(cols, kind="mergesort", key=by_number).index.to_numpy()


def _chronological_rows(actions: pd.DataFrame) -> pd.DataFrame:
    """``actions`` sorted by :func:`_chronological_order` (game, period, time, action_id; stable), the game on its
    ADR-019 key (``id_compat._id_keys``), so a game spelled two ways sorts as one game. The rows keep their own
    spellings; the index is reset. A missing id does not move a row (ADR-003): a row with no action_id takes its place
    in time, and a row with no time or no period its place in action_id order (the sort reads the time, and the period,
    of the row before it there, or of the row after it when no row before it has one).
    A caller that needs the action_id order checks it first (``_assert_chronological_action_id``)."""
    sort_cols = [c for c in ("game_id", "period_id", "time_seconds", "action_id") if c in actions.columns]
    keyed = actions[sort_cols].reset_index(drop=True)  # the sort keys only: no copy of the rows
    keyed["game_id"] = _id_keys(keyed["game_id"])
    if "period_id" in keyed.columns and "action_id" in keyed.columns and keyed["period_id"].isna().any():
        # a row with no period takes the period and time of the last row before it (action_id order) that has one,
        # or of the first row after it when no row before it has one
        no_period = keyed["period_id"].isna().to_numpy()
        by_id = keyed.sort_values(["game_id", "action_id"], kind="mergesort")
        keys = by_id["game_id"]
        fill_cols = ["period_id"] + (["time_seconds"] if "time_seconds" in keyed.columns else [])
        known = by_id[fill_cols].where(by_id["period_id"].notna(), np.nan)
        grouped = known.groupby(keys, sort=False, dropna=False)
        filled = grouped.ffill().fillna(grouped.bfill()).reindex(keyed.index)
        for col in fill_cols:
            keyed.loc[no_period, col] = filled.loc[no_period, col].to_numpy()
    order = _chronological_order(keyed)
    if (order == np.arange(len(order))).all():  # already in order: no gather
        return actions.reset_index(drop=True)
    return actions.iloc[order].reset_index(drop=True)


def _assert_chronological_action_id(actions: pd.DataFrame) -> None:
    """Assert ``action_id`` order is chronological within each ``(game_id, period_id)``.

    The chronological-``action_id`` invariant (spec 2026-08-20): within a ``(game_id, period_id)``
    group, sorting by ``action_id`` must give non-decreasing ``time_seconds`` (finite rows only).
    Called from :func:`_finalize_output` -- the converter choke point -- and **raises by default**,
    a deliberate deviation from the warn-default ``SILLY_KICKS_ASSERT_INVARIANTS`` convention
    (spec §3c): a non-chronological ``action_id`` is a hard downstream crash *or* silent
    corruption (``add_restart_coordinates`` / VAEP labels / ``secured_reception`` all assume it),
    so failing fast at the converter boundary is correct.

    A row with a NaN ``time_seconds``, or with no ``period_id`` (its time is relative to a period it
    does not name), cannot be ordered and is excluded (not a violation): ``convert_to_atomic`` keeps a
    period-less row in its place (ADR-003). Empty frames, and frames lacking any of
    ``{game_id, period_id, action_id, time_seconds}``, are out of scope and pass (a non-action
    schema is not a converter output).
    """
    required = ("game_id", "period_id", "action_id", "time_seconds")
    if len(actions) == 0 or any(c not in actions.columns for c in required):
        return
    ts = float_values(actions["time_seconds"])
    # a row with no time, or no period (its time is relative to a period it does not name), cannot be ordered
    finite = np.isfinite(ts) & actions["period_id"].notna().to_numpy()
    if not finite.any():
        return
    sub = actions.loc[finite, list(required)].sort_values(["game_id", "period_id", "action_id"], kind="mergesort")
    for (gid, pid), grp in sub.groupby(["game_id", "period_id"], dropna=False, sort=False):
        t = grp["time_seconds"].to_numpy(dtype="float64")
        if (np.diff(t) < -1e-9).any():
            raise ValueError(
                f"non-chronological action_id within (game_id={gid!r}, period_id={pid!r}): "
                f"action_id-sorted time_seconds is not non-decreasing ({t.tolist()}). Converters must "
                f"sort chronologically at the top of the frame (chronological-action_id invariant, "
                f"spec 2026-08-20; use spadl.base.sort_actions_chronologically)."
            )


def _event_periods(values: pd.Series) -> np.ndarray | pd.api.extensions.ExtensionArray:
    """The converted events' periods: ``int64``, or nullable ``Int64`` when an event has no period (ADR-141)."""
    periods = float_values(values)
    return pd.array(periods, dtype="Int64") if np.isnan(periods).any() else periods.astype(np.int64)


def _finalize_output(
    df: pd.DataFrame,
    schema: dict[str, str] | None = None,
    *,
    extra_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Project to declared columns and enforce dtypes, optionally preserving extras.

    Parameters
    ----------
    df : pd.DataFrame
        The raw converter output DataFrame.
    schema : dict[str, str], optional
        Column name to dtype mapping. Defaults to SPADL_COLUMNS.
    extra_columns : list[str], optional
        Additional columns to preserve in the output, appended after the
        schema columns in the order specified. Each must be present in
        *df* and must NOT overlap with *schema*. Their existing dtypes
        are preserved, but an id column is text (ADR-155).

        Powers the public ``preserve_native`` parameter on each provider's
        ``convert_to_actions`` for surfacing provider-native fields (e.g.
        StatsBomb ``possession``) alongside the canonical SPADL columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with exactly the declared schema columns (with enforced
        dtypes) plus any *extra_columns* (with their input dtypes), in
        ``[*schema, *extra_columns]`` order.

    Raises
    ------
    ValueError
        If any *extra_columns* entry is missing from *df* or overlaps with
        *schema*.

    The returned DataFrame is guaranteed to contain exactly the columns
    in *schema* with the specified dtypes plus *extra_columns* with their
    input dtypes. Callers do not need defensive column-existence checks
    after calling a converter.
    """
    if schema is None:
        schema = SPADL_COLUMNS
    extras = list(extra_columns) if extra_columns else []

    if extras:
        missing = [c for c in extras if c not in df.columns]
        if missing:
            raise ValueError(
                f"_finalize_output: extra_columns missing from df: {sorted(missing)}. Available: {sorted(df.columns)}"
            )
        overlap = [c for c in extras if c in schema]
        if overlap:
            raise ValueError(
                f"_finalize_output: extra_columns overlap with schema: {sorted(overlap)}. "
                f"These names are already part of the canonical schema; remove them from extra_columns."
            )

    cols = [*schema.keys(), *extras]
    result = to_typed_ids(df[cols])
    for col, dtype in schema.items():
        if dtype in _PANDAS_EXTENSION_DTYPES:
            # pandas-stubs's ``astype`` overload set rejects bare extension-dtype
            # strings (e.g. ``"Int64"``); the runtime accepts them via dispatch
            # to ``ExtensionDtype.construct_from_string``.
            result[col] = result[col].astype(dtype)  # type: ignore[reportCallIssue]
        elif col == "time_seconds":
            result[col] = float_values(result[col])
        elif col == "period_id":
            result[col] = _event_periods(result[col])
        else:
            result[col] = result[col].astype(np.dtype(dtype))

    # Direction-of-play invariant assertion (PR-S22 / ADR-006). Off by default
    # for runtime cost; enabled in CI via SILLY_KICKS_ASSERT_INVARIANTS=1. Asserts
    # SPADL canonical convention -- both teams' shots cluster at high-x. Defers
    # silently on fixtures with fewer than 10 shots per team to avoid noise from
    # small synthetic event sets and from the documented kloppy metrica
    # fixture pairing issue (events from a different match than the metadata,
    # per tests/datasets/kloppy/README.md). Realistic match data has 10-25
    # shots per team per match. Atomic-SPADL output uses `x`/`y` not
    # `start_x`/`start_y`; the assertion is skipped for that schema -- atomic
    # actions inherit orientation from the SPADL convert_to_atomic input, which
    # was already validated upstream.
    if (
        os.environ.get("SILLY_KICKS_ASSERT_INVARIANTS") == "1"
        and "type_id" in result.columns
        and "start_x" in result.columns
    ):
        shots = result[result["type_id"] == spadlconfig.actiontype_id["shot"]]
        if len(shots) > 0 and shots["team_id"].nunique() >= 2:
            by_team = shots.groupby("team_id")["start_x"].agg(["count", "mean"])
            reliable = by_team[by_team["count"] >= 10]
            if len(reliable) >= 2 and not (reliable["mean"] > spadlconfig.field_length / 2).all():
                raise AssertionError(
                    f"Direction-of-play invariant violated: not all teams attacking high-x. "
                    f"Per-team shot stats (count, mean_x): {reliable.to_dict('index')}. "
                    f"Expected all mean_x > {spadlconfig.field_length / 2:.1f}. See ADR-006."
                )

    # Chronological-action_id invariant (spec 2026-08-20, §3c): RAISE by default at the
    # converter choke point. Runs on the finalized (projected, dtype-enforced) frame; a
    # non-action schema without the required columns is a silent no-op.
    _assert_chronological_action_id(result)
    return result


def _validate_preserve_native(
    df: pd.DataFrame,
    preserve_native: list[str] | None,
    provider: str,
    *,
    schema: dict[str, str] | None = None,
) -> None:
    """Validate that ``preserve_native`` fields are present in the input df
    AND do not overlap with the canonical output schema.

    Powers the public ``preserve_native`` parameter on each provider's
    ``convert_to_actions``. Raises early — before the conversion pipeline
    starts — so callers see a clear error rather than a deep-stack
    duplicate-column failure later in the pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        The input event DataFrame.
    preserve_native : list[str] or None
        Provider-native fields the caller wants to preserve through
        conversion. ``None`` or empty list is a no-op.
    provider : str
        Provider name for error messages.
    schema : dict[str, str], optional
        Output schema to check against for overlap. Defaults to
        ``SPADL_COLUMNS``. Pass a different schema (e.g.
        ``KLOPPY_SPADL_COLUMNS``) when relevant.

    Raises
    ------
    ValueError
        If any field in ``preserve_native`` is missing from ``df``, OR
        if any field overlaps with ``schema``'s column names.
    """
    if not preserve_native:
        return
    if schema is None:
        schema = SPADL_COLUMNS
    missing = [c for c in preserve_native if c not in df.columns]
    if missing:
        raise ValueError(
            f"{provider} convert_to_actions: preserve_native fields missing from events: "
            f"{sorted(missing)}. Available columns: {sorted(df.columns)}"
        )
    overlap = [c for c in preserve_native if c in schema]
    if overlap:
        raise ValueError(
            f"{provider} convert_to_actions: preserve_native fields overlap with the SPADL schema: "
            f"{sorted(overlap)}. These are already canonical SPADL columns; remove them from preserve_native."
        )


def _validate_input_columns(
    df: pd.DataFrame,
    expected: set[str],
    provider: str,
) -> None:
    """Validate that a DataFrame has all expected columns.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame to validate.
    expected : set[str]
        Set of required column names.
    provider : str
        Provider name for error messages.

    Raises
    ------
    ValueError
        If any expected columns are missing.
    """
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(
            f"{provider} convert_to_actions: missing required columns: {sorted(missing)}. Got: {sorted(df.columns)}"
        )


def validate_spadl(
    df: pd.DataFrame,
    schema: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Validate that a DataFrame conforms to the SPADL schema.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to validate.
    schema : dict[str, str], optional
        Column name to dtype mapping. Defaults to SPADL_COLUMNS.

    Returns
    -------
    pd.DataFrame
        The input DataFrame unchanged (for chaining).

    Raises
    ------
    ValueError
        If required columns are missing.

    Examples
    --------
    Validate a converter's output conforms to the SPADL schema::

        actions, _ = statsbomb.convert_to_actions(events, home_team_id=100)
        validate_spadl(actions)  # raises ValueError on missing columns;
                                 # warns on dtype mismatches.
    """
    if schema is None:
        schema = SPADL_COLUMNS
    missing = set(schema.keys()) - set(df.columns)
    if missing:
        raise ValueError(f"Missing SPADL columns: {sorted(missing)}")
    for col, expected_dtype in schema.items():
        actual_dtype = str(df[col].dtype)
        if actual_dtype != expected_dtype:
            warnings.warn(
                f"Column '{col}' has dtype '{actual_dtype}', expected '{expected_dtype}'",
                stacklevel=2,
            )
    return df


@nan_safe_enrichment
def add_game_state(actions: pd.DataFrame) -> pd.DataFrame:
    """Add ``game_state`` column to SPADL actions.

    Derives the running scoreline from successful shots within the match,
    then classifies each action as ``"winning"``, ``"losing"``, or
    ``"drawing"`` from the perspective of the team performing the action.

    Parameters
    ----------
    actions : pd.DataFrame
        SPADL actions for a single match. Must contain columns:
        ``game_id``, ``team_id``, ``period_id``, ``time_seconds``,
        and either (``type_name``, ``result_name``) or
        (``type_id``, ``result_id``).

    Returns
    -------
    pd.DataFrame
        Input actions with an additional ``game_state`` column containing
        one of ``"winning"``, ``"losing"``, or ``"drawing"``. A row with no
        team has no side: its ``game_state`` is missing (ruling 143; ADR-003).
        A row with no period has no place in the score: its ``game_state``
        is missing. A row with no time has the state at its place (ADR-141).

    Notes
    -----
    - Operates on a single match (all rows must share the same ``game_id``).
    - Goals follow the library rule (``goal_mask`` / ``owngoal_mask``): a
      successful shot, penalty or direct free kick, and an own goal of any
      type, which counts for the other team. A shoot-out row (period 5)
      changes no state. Team ids match by canonical id (ADR-019).
    - Actions occurring at the exact same ``(period_id, time_seconds)`` as a
      goal see the score AFTER that goal (inclusive boundary).

    Examples
    --------
    Add game state context to actions::

        from silly_kicks.spadl.utils import add_game_state
        enriched = add_game_state(actions)
        enriched["game_state"].value_counts()
    """
    df = actions.copy()

    # The two teams, by id key (ADR-019): 363, 363.0 and "363" are one team.
    team_key = _id_keys(df["team_id"])
    teams = team_key.dropna().unique()
    if len(teams) < 2:
        df["game_state"] = "drawing"
        df.loc[team_key.isna().to_numpy(), "game_state"] = None  # no team, no side (owner ruling 143)
        return df
    team_a, team_b = teams[0], teams[1]

    df = df.iloc[_chronological_order(df.assign(game_id=0))].reset_index(drop=True)  # one match, in any spelling

    # The library goal rule (spadl/_goals.py): a successful shot, penalty or direct free kick, and an own goal of
    # any type, counted for the other team. A shoot-out row (period 5) changes no state.
    key = _id_keys(df["team_id"])
    is_a = key.eq(team_a).fillna(False).to_numpy(dtype=bool)  # NA-safe: a NaN team is neither side
    is_b = key.eq(team_b).fillna(False).to_numpy(dtype=bool)
    own = owngoal_mask(df).to_numpy(dtype=bool)
    scored = (goal_mask(df).to_numpy(dtype=bool) | own) & in_match_mask(df)
    goals_a = np.cumsum(scored & ((is_a & ~own) | (is_b & own)))  # inclusive: the goal action sees its own goal
    goals_b = np.cumsum(scored & ((is_b & ~own) | (is_a & own)))

    # For each action, the score differential from the acting team's perspective.
    # A row with no team has no side: its state is missing (owner ruling 143; ADR-003).
    diff = np.where(is_a, goals_a - goals_b, goals_b - goals_a)
    known_team = is_a | is_b
    df["game_state"] = "drawing"
    df.loc[(diff > 0) & known_team, "game_state"] = "winning"
    df.loc[(diff < 0) & known_team, "game_state"] = "losing"
    if (missing := key.isna().to_numpy()).any():
        df.loc[missing, "game_state"] = None
    # The state is the score at the row's place: a row with no period has no place (ADR-141).
    if (unplaced := missing_rows(df, "period_id")).any():
        df.loc[unplaced, "game_state"] = None

    return df
