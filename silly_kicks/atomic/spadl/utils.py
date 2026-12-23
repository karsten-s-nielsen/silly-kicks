"""Utility functions for working with Atomic-SPADL dataframes."""

import warnings
from typing import Final

import numpy as np
import pandas as pd

from silly_kicks._missing import float_values, missing_rows
from silly_kicks._nan_safety import nan_safe_enrichment
from silly_kicks.id_compat import _raw_ids
from silly_kicks.reflection import ATOMIC_SPADL_REFLECTION_KINDS, reflect
from silly_kicks.spadl import utils as _spadl_utils  # a module, so its decorated helpers stay out of this namespace
from silly_kicks.spadl.utils import (
    CoverageMetrics,
    _add_gk_distribution_metrics,
    _add_names,
    _add_pre_shot_gk_context,
    _canonical_game_sort,
    _coverage_metrics,
    _no_possession_without_place,
)

from . import config as spadlconfig
from .schema import ATOMIC_SPADL_COLUMNS

_STANDARD_ENDPOINTS: Final[tuple[str, ...]] = ("start_x", "start_y", "end_x", "end_y")
_CALLER: Final[str] = "_caller_"  # prefix of a caller's own endpoint column while a standard implementation runs


def _as_standard(actions: pd.DataFrame, *, end: bool = True) -> pd.DataFrame:
    """Atomic actions plus the standard-SPADL end points that a standard implementation reads.

    Start is ``(x, y)`` and end is ``(x + dx, y + dy)``. A feature that reads only the start passes
    ``end=False``, so it needs no ``dx``/``dy``. A caller's own column of the same name moves to a prefixed
    name, so it travels with its row through any copy or sort. This is the one place in the atomic package
    that builds these columns; :func:`_strip_standard` takes them out of the result again.
    """
    x, y = actions["x"], actions["y"]
    out = actions.rename(columns={c: _CALLER + c for c in _STANDARD_ENDPOINTS}).assign(start_x=x, start_y=y)
    return out.assign(end_x=x + actions["dx"], end_y=y + actions["dy"]) if end else out


def _strip_standard(out: pd.DataFrame) -> pd.DataFrame:
    """``out`` without the end points that :func:`_as_standard` added; a caller's own columns come back unchanged."""
    out = out.drop(columns=[c for c in _STANDARD_ENDPOINTS if c in out.columns])
    return out.rename(columns={_CALLER + c: c for c in _STANDARD_ENDPOINTS})


_ADD_POSSESSIONS_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "period_id",
    "action_id",
    "time_seconds",
    "team_id",
    "type_id",
)

_ATOMIC_SET_PIECE_RESTART_TYPE_NAMES: Final[frozenset[str]] = frozenset({"freekick", "corner", "throw_in", "goalkick"})
"""Atomic-SPADL action types that represent a stoppage-restart taken by the
team that won possession (or had possession before the stoppage). Note the
collapsed names: standard SPADL ``corner_short`` / ``corner_crossed`` →
``corner`` and ``freekick_short`` / ``freekick_crossed`` / ``shot_freekick`` →
``freekick`` (per the ``_simplify`` step in ``convert_to_atomic``)."""

_TRANSPARENT_TYPE_NAMES: Final[frozenset[str]] = frozenset({"yellow_card", "red_card"})
"""Atomic-only synthetic action types that are emitted as follow-ups to fouls
and do NOT represent the team in possession. They inherit the surrounding
possession state and never trigger a possession boundary by themselves."""

_ADD_GK_ROLE_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "period_id",
    "action_id",
    "team_id",
    "player_id",
    "type_id",
    "x",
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
    """Tag each Atomic-SPADL action with the goalkeeper's role context.

    Atomic-SPADL counterpart to :func:`silly_kicks.spadl.utils.add_gk_role`,
    with one atomic-specific adaptation: reads ``x`` (NOT ``start_x``) for the
    penalty-area threshold check. Same five role categories.

    Categorisation rules
    --------------------
    For each row, ``gk_role`` is assigned by precedence (first match wins):

    1. ``sweeping`` — any ``keeper_*`` action with
       ``x > penalty_area_x_threshold``.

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

    NaN values in caller-supplied identifier columns (e.g. ``player_id``)
    are treated as "not identifiable" for that row's enrichment lookup;
    downstream rows behave as if no identifier were present. See ADR-003.

    Parameters
    ----------
    actions : pd.DataFrame
        Atomic-SPADL action stream. Must contain ``game_id``, ``period_id``,
        ``action_id``, ``team_id``, ``player_id``, ``type_id``, ``x``.
        Other columns are preserved unchanged.
    penalty_area_x_threshold : float, default 16.5
        Atomic-SPADL x-coordinate (metres from own goal line) above which a
        keeper action is classified as ``sweeping`` rather than the
        type-specific role.
    distribution_lookback_actions : int, default 1
        Number of preceding actions to consider when detecting a
        non-keeper action by the same player as ``distribution``.
    goalkeeper_ids : set, optional
        When provided, distribution-detection extends beyond strict
        ``same_player`` matching to also tag rows where:

        - The current row's ``player_id`` is in ``goalkeeper_ids`` AND the
          preceding action (within ``distribution_lookback_actions`` steps,
          same ``team_id`` and ``game_id``) was a keeper-type action.
        - Both the current row's and the preceding action's ``player_id``
          are NaN AND the ``team_id`` matches AND the preceding action was
          keeper-type.

        Opting in via this parameter signals that the caller accepts the
        coarser heuristic. When ``None`` (default), only strict
        ``same_player`` matching applies — byte-for-byte compatible with
        pre-2.5.0 behavior. See standard-SPADL ``add_gk_role`` docstring
        and ADR-003 for the full semantics.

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

    Examples
    --------
    Tag GK roles after atomic conversion::

        from silly_kicks.atomic.spadl import convert_to_atomic
        from silly_kicks.atomic.spadl.utils import add_gk_role

        atomic = convert_to_atomic(actions)
        atomic = add_gk_role(atomic)
        # atomic["gk_role"] is now a Categorical with 5 categories + None.
    """
    missing = [c for c in _ADD_GK_ROLE_REQUIRED_COLUMNS if c not in actions.columns]
    if missing:
        raise ValueError(
            f"add_gk_role: actions missing required columns: {sorted(missing)}. Got: {sorted(actions.columns)}"
        )
    out = _spadl_utils.add_gk_role(
        _as_standard(actions, end=False),
        penalty_area_x_threshold=penalty_area_x_threshold,
        distribution_lookback_actions=distribution_lookback_actions,
        goalkeeper_ids=goalkeeper_ids,
    )
    return _strip_standard(out)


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
    """Assign a per-match possession-sequence integer to each Atomic-SPADL action.

    Atomic-SPADL counterpart to :func:`silly_kicks.spadl.utils.add_possessions`,
    with two atomic-specific adaptations:

    1. Set-piece restart names match the post-collapse atomic types: ``corner``
       (NOT ``corner_short`` / ``corner_crossed``) and ``freekick`` (NOT
       ``freekick_short`` / ``freekick_crossed`` / ``shot_freekick``).
       ``throw_in`` and ``goalkick`` are not collapsed.
    2. ``yellow_card`` and ``red_card`` synthetic atomic rows are
       "transparent" to boundary detection — they never trigger a possession
       boundary on their own, and the carve-out for set-piece-after-foul fires
       across them (chain ``foul → yellow_card → freekick`` retains).

    Algorithm
    ---------
    Actions are sorted by ``(game_id, period_id, action_id)``. A possession
    boundary is emitted (on non-card actions) when ANY of:

    1. ``game_id`` changes (counter resets to 0).
    2. ``period_id`` changes within the same game (counter increments).
    3. The time gap to the previous non-card action is ``>= max_gap_seconds``.
    4. ``team_id`` changes from the previous non-card action, EXCEPT when
       ``retain_on_set_pieces=True`` AND the current action is a set-piece
       restart (``corner``, ``freekick``, ``throw_in``, ``goalkick``) AND
       the previous non-card action was a foul. In that case the team-change
       is NOT a possession boundary — the team that won the foul resumes its
       possession.

    Card rows (yellow_card / red_card) inherit their possession_id from the
    surrounding non-card context via forward-fill within ``game_id``.

    Empirical baselines on 64 StatsBomb WorldCup-2018 matches at default
    ``max_gap_seconds=7.0`` (rules off): boundary recall ~0.94, precision
    ~0.44, F1 ~0.60. Same algorithm class as the standard counterpart;
    expected behavior parity (atomic card transparency aside).

    Opt-in precision-improvement rules (PR-S12, 2.1.0) follow the same
    semantics as the standard counterpart's. Recommended settings carry
    over: ``defensive_transition_types=("interception", "clearance")`` for
    the +5pp-precision conservative case;
    ``merge_brief_opposing_actions=2, brief_window_seconds=2.0`` for the
    +7pp-precision moderate case (see standard ``add_possessions``
    docstring's tradeoff table).

    NaN values in caller-supplied identifier columns (e.g. ``team_id``)
    are treated as "not identifiable" for that row's enrichment lookup;
    boundaries are NaN-safe by construction. See ADR-003.

    Parameters
    ----------
    actions : pd.DataFrame
        Atomic-SPADL action stream. Must contain ``game_id``, ``period_id``,
        ``action_id``, ``time_seconds``, ``team_id``, ``type_id``. Other
        columns are preserved unchanged.
    max_gap_seconds : float, default 7.0
        Time-gap threshold (seconds) above which a new possession starts
        even if the team hasn't changed. Set to ``float("inf")`` to disable.

        .. versionchanged:: 2.1.0
            Default changed from 5.0 to 7.0 — mirrors the standard
            ``add_possessions`` change. To restore 1.x-2.0.x behavior,
            pass ``max_gap_seconds=5.0`` explicitly.
    retain_on_set_pieces : bool, default True
        Whether to apply the foul-then-set-piece carve-out (see Algorithm).
    merge_brief_opposing_actions : int, default 0
        Maximum number of consecutive opposing-team actions to merge back
        into the containing possession. Both this AND ``brief_window_seconds``
        must be > 0 to enable; both 0 disables. Atomic action vocabulary
        is used for type checks. Card rows (yellow/red) are transparent
        to the look-ahead — they inherit possession context.

        .. versionadded:: 2.1.0
    brief_window_seconds : float, default 0.0
        Time window (seconds) for the brief-opposing-action merge rule.
        See ``merge_brief_opposing_actions`` for activation pairing.

        .. versionadded:: 2.1.0
    defensive_transition_types : tuple[str, ...], default ()
        Action type names that should NOT trigger team-change boundaries
        on their own. Must be a subset of
        :attr:`silly_kicks.atomic.spadl.config.actiontypes` (atomic
        vocabulary; differs from standard SPADL on collapsed set-piece
        names but retains ``interception`` / ``clearance`` / ``tackle`` /
        ``bad_touch``).

        .. versionadded:: 2.1.0

    Returns
    -------
    pd.DataFrame
        A copy of ``actions`` with an additional ``possession_id: int64``
        column, in the sort order above; a game spelled two ways sorts by its
        canonical key (ADR-019), so such a frame's games come in that key's order.
        A row with no period or no time has no possession: its ``possession_id``
        is ``<NA>``, and the column is ``Int64`` for such a table only (ADR-141).

    Raises
    ------
    ValueError
        If any required column is missing or if ``max_gap_seconds`` is
        negative.

    Examples
    --------
    Reconstruct possessions for any provider's atomic-SPADL output::

        from silly_kicks.atomic.spadl import convert_to_atomic
        from silly_kicks.atomic.spadl.utils import add_possessions

        actions, _ = statsbomb.convert_to_actions(events, home_team_id=100)
        atomic = convert_to_atomic(actions)
        atomic = add_possessions(atomic)
        # atomic["possession_id"] now contains a per-match possession sequence.
    """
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
    invalid_defensive = [t for t in defensive_transition_types if t not in spadlconfig.actiontype_id]
    if invalid_defensive:
        raise ValueError(
            f"add_possessions: defensive_transition_types contains unknown action types: "
            f"{sorted(invalid_defensive)}. Valid types: {sorted(spadlconfig.actiontype_id.keys())}"
        )

    sorted_actions, own_spelling = _canonical_game_sort(actions)  # ADR-019: as the standard add_possessions

    n = len(sorted_actions)
    if n == 0:
        sorted_actions["possession_id"] = pd.Series([], dtype=np.int64)
        return sorted_actions

    type_id_arr = sorted_actions["type_id"].to_numpy()
    transparent_ids = {spadlconfig.actiontype_id[name] for name in _TRANSPARENT_TYPE_NAMES}
    # ADR-141: a row with no period or no time is not the previous action of another row: left out like a card
    is_card = np.isin(type_id_arr, list(transparent_ids)) | missing_rows(sorted_actions, "period_id", "time_seconds")

    if not is_card.any():
        # Fast path: no cards → identical algorithm to standard SPADL.
        sorted_actions = _compute_possessions(
            sorted_actions,
            max_gap_seconds,
            retain_on_set_pieces,
            merge_brief_opposing_actions=merge_brief_opposing_actions,
            brief_window_seconds=brief_window_seconds,
            defensive_transition_types=defensive_transition_types,
        )
        return own_spelling(_no_possession_without_place(sorted_actions))

    # Slow path: drop cards, compute boundaries on the reduced subset,
    # then forward-fill card rows within game.
    non_card_idx = np.where(~is_card)[0]
    non_card_subset = sorted_actions.iloc[non_card_idx].reset_index(drop=True)
    non_card_with_pids = _compute_possessions(
        non_card_subset,
        max_gap_seconds,
        retain_on_set_pieces,
        merge_brief_opposing_actions=merge_brief_opposing_actions,
        brief_window_seconds=brief_window_seconds,
        defensive_transition_types=defensive_transition_types,
    )

    pids_full = pd.array([pd.NA] * n, dtype="Int64")
    pids_full[non_card_idx] = non_card_with_pids["possession_id"].to_numpy()
    pids_series = pd.Series(pids_full, index=sorted_actions.index)
    pids_series = pids_series.groupby(sorted_actions["game_id"], sort=False, dropna=False).ffill()
    pids_series = pids_series.groupby(sorted_actions["game_id"], sort=False, dropna=False).bfill()
    pids_series = pids_series.fillna(0).astype(np.int64)

    sorted_actions["possession_id"] = pids_series.to_numpy()
    return own_spelling(_no_possession_without_place(sorted_actions))


def _compute_possessions(
    sorted_actions: pd.DataFrame,
    max_gap_seconds: float,
    retain_on_set_pieces: bool,
    *,
    merge_brief_opposing_actions: int = 0,
    brief_window_seconds: float = 0.0,
    defensive_transition_types: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Compute possession_id on a card-free, pre-sorted Atomic-SPADL frame.

    Mirrors the boundary logic of :func:`silly_kicks.spadl.utils.add_possessions`,
    using atomic-collapsed set-piece names + atomic action vocabulary for the
    PR-S12 opt-in rules. Mutates and returns *sorted_actions*.
    """
    from silly_kicks.id_compat import _is_one_type, ids_equal

    n = len(sorted_actions)
    if n == 0:  # a table of cards, or with no time at all
        return sorted_actions.assign(possession_id=np.zeros(0, dtype=np.int64))
    game_id = _raw_ids(sorted_actions["game_id"])
    period_id = float_values(sorted_actions["period_id"])
    team_id = _raw_ids(sorted_actions["team_id"])
    time_seconds = float_values(sorted_actions["time_seconds"])
    type_id = sorted_actions["type_id"].to_numpy()

    prev_period = np.empty(n, dtype=period_id.dtype)
    prev_team = np.empty(n, dtype=team_id.dtype)
    prev_time = np.empty(n, dtype=time_seconds.dtype)
    prev_type = np.empty(n, dtype=type_id.dtype)
    prev_period[0] = period_id[0]
    prev_team[0] = team_id[0]
    prev_time[0] = time_seconds[0]
    prev_type[0] = type_id[0]
    prev_period[1:] = period_id[:-1]
    prev_team[1:] = team_id[:-1]
    prev_time[1:] = time_seconds[:-1]
    prev_type[1:] = type_id[:-1]

    game_change = np.empty(n, dtype=bool)
    game_change[0] = True
    game_change[1:] = game_id[1:] != game_id[:-1]

    period_change_within_game = (~game_change) & (period_id != prev_period)
    gap_timeout = (~game_change) & (~period_change_within_game) & ((time_seconds - prev_time) >= max_gap_seconds)
    # A team spelled two ways (366 and "366") is one team (ADR-019). A missing id reads as NaN and matches no team.
    # A one-type column cannot spell a team two ways, so it keeps the raw compare (the fast path).
    one_type = _is_one_type(sorted_actions["team_id"])
    same_team = np.zeros(n, dtype=bool) if one_type else ids_equal(pd.Series(team_id), pd.Series(prev_team)).to_numpy()
    team_change = (~game_change) & (team_id != prev_team) & ~same_team

    set_piece_ids = {spadlconfig.actiontype_id[name] for name in _ATOMIC_SET_PIECE_RESTART_TYPE_NAMES}
    foul_id = spadlconfig.actiontype_id["foul"]
    is_set_piece = np.isin(type_id, list(set_piece_ids))
    prev_is_foul = prev_type == foul_id
    set_piece_carve_out = retain_on_set_pieces & team_change & is_set_piece & prev_is_foul

    boundary = team_change & ~set_piece_carve_out

    # Rule 2 (PR-S12, 2.1.0): defensive_transition_types — listed types do
    # not trigger team-change boundaries on their own.
    if defensive_transition_types:
        defensive_ids = {spadlconfig.actiontype_id[name] for name in defensive_transition_types}
        is_defensive = np.isin(type_id, list(defensive_ids))
        boundary = boundary & ~is_defensive

    # Rule 1 (PR-S12, 2.1.0): brief-opposing-action merge. Vectorized look-ahead.
    if merge_brief_opposing_actions > 0 and brief_window_seconds > 0:
        suppress_at_i = np.zeros(n, dtype=bool)
        suppress_at_k = np.zeros(n, dtype=bool)
        for k in range(1, merge_brief_opposing_actions + 1):
            team_at_k = np.empty(n, dtype=team_id.dtype)
            time_at_k = np.empty(n, dtype=time_seconds.dtype)
            game_at_k = np.empty(n, dtype=game_id.dtype)
            period_at_k = np.empty(n, dtype=period_id.dtype)
            if n > k:
                team_at_k[: n - k] = team_id[k:]
                time_at_k[: n - k] = time_seconds[k:]
                game_at_k[: n - k] = game_id[k:]
                period_at_k[: n - k] = period_id[k:]
            team_at_k[n - k :] = team_id[-1]
            time_at_k[n - k :] = np.inf
            game_at_k[n - k :] = -1
            period_at_k[n - k :] = -1

            same_game_period = (game_at_k == game_id) & (period_at_k == period_id)
            within_time = (time_at_k - time_seconds) <= brief_window_seconds
            team_back = team_at_k == prev_team
            if not one_type:
                team_back |= ids_equal(pd.Series(team_at_k), pd.Series(prev_team)).to_numpy()
            match = boundary & same_game_period & within_time & team_back

            suppress_at_i |= match
            shifted = np.zeros(n, dtype=bool)
            if n > k:
                shifted[k:] = match[: n - k]
            suppress_at_k |= shifted

        boundary = boundary & ~suppress_at_i & ~suppress_at_k

    new_possession_mask = game_change | period_change_within_game | gap_timeout | boundary

    sorted_actions["_new_possession"] = new_possession_mask.astype(np.int64)
    sorted_actions["possession_id"] = (
        sorted_actions.groupby("game_id", sort=False, dropna=False)["_new_possession"].cumsum() - 1
    ).astype(np.int64)
    sorted_actions = sorted_actions.drop(columns=["_new_possession"])
    return sorted_actions


_ADD_GK_DISTRIBUTION_REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "game_id",
    "period_id",
    "action_id",
    "team_id",
    "player_id",
    "type_id",
    "x",
    "y",
    "dx",
    "dy",
)

_ATOMIC_GK_LAUNCH_PASS_TYPE_NAMES: Final[frozenset[str]] = frozenset({"pass", "goalkick", "freekick"})
"""Atomic action types that qualify as GK launches when the distance exceeds
``long_threshold``. Standard SPADL's ``freekick_short`` / ``freekick_crossed``
collapse to ``freekick`` in atomic — the helper treats the collapsed type as
a launch candidate. Excludes ``clearance``, ``throw_in``, ``cross``."""

_ATOMIC_PASS_FAIL_TYPE_NAMES: Final[frozenset[str]] = frozenset({"interception", "out", "offside"})
"""Atomic-only follow-up action types that mark a preceding pass as failed."""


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

    Atomic-SPADL counterpart to
    :func:`silly_kicks.spadl.utils.add_gk_distribution_metrics`. Three
    atomic-specific adaptations:

    - Length is ``sqrt(dx² + dy²)`` from atomic's ``(dx, dy)`` columns.
    - xT delta is from ``(x, y)`` (start) to ``(x + dx, y + dy)`` (end).
    - Pass success is detected from the FOLLOWING atomic action by row
      index: ``receival`` → success; ``interception`` / ``out`` /
      ``offside`` → failure; no following action (last row of
      game/period) → conservative failure (xT delta = NaN).

    Operates only on rows where ``gk_role == "distribution"`` (per
    :func:`add_gk_role`). Adds four columns:

    - ``gk_pass_length_m`` — Euclidean distance in metres
      (NaN on non-distribution rows).
    - ``gk_pass_length_class`` — pandas ``Categorical`` over the fixed
      categories ``{"short", "medium", "long"}`` (NaN on non-distribution
      rows), keyed off ``short_threshold`` / ``long_threshold``. A
      Spark/lakehouse consumer should materialize it as ``StringType`` (the
      categorical dtype is an in-memory pandas detail, not the contract).
    - ``is_launch`` — bool. True iff length > ``long_threshold`` AND action
      is a deliberate-distribution pass type (``pass``, ``goalkick``,
      ``freekick``). False everywhere else.
    - ``gk_xt_delta`` — float xT-grid delta ``xT(end_zone) - xT(start_zone)``,
      computed only when ``xt_grid`` is provided AND the pass succeeded.
      NaN otherwise. Zones are binned on the caller-supplied ``(12, 8)``
      SPADL-coordinate grid; the helper NEVER fits its own xT — it consumes
      the grid you pass.

    NaN values in caller-supplied identifier columns (e.g. ``player_id``)
    are treated as "not identifiable" for that row's enrichment lookup.
    Rows with NaN coordinates are excluded from xT-delta zone-binning
    (``gk_xt_delta`` is NaN for those rows). See ADR-003.

    Parameters
    ----------
    actions : pd.DataFrame
        Atomic-SPADL action stream. Required columns: ``game_id``,
        ``period_id``, ``action_id``, ``team_id``, ``player_id``,
        ``type_id``, ``x``, ``y``, ``dx``, ``dy``. ``gk_role`` is either
        present (used directly) or computed via :func:`add_gk_role`.
    xt_grid : np.ndarray, optional
        12x8 Expected Threat grid (atomic coordinate system, rows = x-bins,
        cols = y-bins). When omitted, ``gk_xt_delta`` is NaN for all rows.
    short_threshold : float, default 32.0
    long_threshold : float, default 60.0
    require_gk_role : bool, default True

    Returns
    -------
    pd.DataFrame
        Sorted copy of ``actions`` with the four columns appended.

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
    Compute GK distribution metrics on an atomic-SPADL stream::

        from silly_kicks.atomic.spadl.utils import add_gk_distribution_metrics

        atomic = add_gk_distribution_metrics(atomic, long_threshold=60.0)
        # Filter to launches:
        launches = atomic[atomic["is_launch"]]
    """
    return _add_gk_distribution_metrics(
        actions,
        xt_grid=xt_grid,
        short_threshold=short_threshold,
        long_threshold=long_threshold,
        require_gk_role=require_gk_role,
        required_columns=_ADD_GK_DISTRIBUTION_REQUIRED_COLUMNS,
        add_role=add_gk_role,
        geometry=_atomic_pass_geometry,
        launch_type_ids=frozenset(spadlconfig.actiontype_id[name] for name in _ATOMIC_GK_LAUNCH_PASS_TYPE_NAMES),
        succeeded=_atomic_pass_succeeded,
    )


def _atomic_pass_geometry(out: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """x, y, x + dx, y + dy, dx, dy of each atomic-SPADL row (the stored dx/dy, not end - start)."""
    x, y, dx, dy = (out[c].to_numpy(dtype=np.float64) for c in ("x", "y", "dx", "dy"))
    return x, y, x + dx, y + dy, dx, dy


def _atomic_pass_succeeded(out: pd.DataFrame) -> np.ndarray:
    """Pass-success detection: success iff the next row is a ``receival`` in the same (game, period).

    Anything else -- explicit failure follow-ups (``_ATOMIC_PASS_FAIL_TYPE_NAMES``: interception / out /
    offside), no following row (last row of game/period), or a cross-period boundary -- is treated as
    failure for xT purposes (``gk_xt_delta = NaN``).
    """
    n = len(out)
    type_id = out["type_id"].to_numpy()
    next_type = np.full(n, -1, dtype=type_id.dtype)
    next_type[:-1] = type_id[1:]

    game_id = _raw_ids(out["game_id"])
    period_id = out["period_id"].to_numpy()
    next_game = np.full(n, -1, dtype=game_id.dtype)
    next_game[:-1] = game_id[1:]
    next_period = np.full(n, -1, dtype=period_id.dtype)
    next_period[:-1] = period_id[1:]
    same_game_period = (next_game == game_id) & (next_period == period_id)

    return same_game_period & (next_type == spadlconfig.actiontype_id["receival"])


_ATOMIC_SHOT_TYPE_NAMES: Final[frozenset[str]] = frozenset({"shot", "shot_penalty"})
"""Atomic-SPADL shot types. Note: ``shot_freekick`` is collapsed into
``freekick`` (which also includes pass-class freekicks) in atomic, so the
shot/pass distinction on free kicks is lost. Atomic users opt in to that
lossy collapse — the helper treats ``freekick`` as a non-shot row."""

_ATOMIC_KEEPER_TYPE_NAMES: Final[frozenset[str]] = frozenset(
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

    Atomic-SPADL counterpart to
    :func:`silly_kicks.spadl.utils.add_pre_shot_gk_context`. Same algorithm;
    atomic recognises only ``shot`` and ``shot_penalty`` as shot rows
    (``shot_freekick`` is collapsed into ``freekick`` in atomic, mixing
    pass-class and shot-class freekicks — the helper does not attempt to
    disambiguate).

    For every shot row, looks back up to ``lookback_actions`` rows OR up to
    ``lookback_seconds`` seconds in the same ``(game_id, period_id)`` —
    whichever is smaller — to identify the defending GK and characterise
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
      nullable ``Float64`` with ``pd.NA``, filled from the frames where the events leave it empty.

    When ``frames`` is supplied, additionally emits 4 GK-position columns
    (``pre_shot_gk_x``, ``pre_shot_gk_y``, ``pre_shot_gk_distance_to_goal``,
    ``pre_shot_gk_distance_to_shot``) plus 4 linkage-provenance columns
    via the ``silly_kicks.atomic.tracking.features`` canonical compute.
    When ``frames=None`` (default), behavior is bit-identical to silly-kicks 2.8.0.

    Non-shot rows receive default values (False / 0 / NaN).

    .. note::

        This helper is genuinely novel — no published OSS / academic
        equivalent surfaces a goalkeeper's pre-shot activity context as
        explicit per-shot features.

    NaN values in caller-supplied identifier columns (e.g. ``player_id``)
    are treated as "not identifiable" for that row's enrichment lookup;
    when the most-recent defending-keeper-action's ``player_id`` is NaN,
    the shot's GK-context columns receive their per-row default
    (``gk_was_engaged=False``, ``defending_gk_player_id`` missing). See ADR-003.

    Parameters
    ----------
    actions : pd.DataFrame
        Atomic-SPADL action stream. Required columns: ``game_id``,
        ``period_id``, ``action_id``, ``team_id``, ``player_id``,
        ``type_id``, ``time_seconds``.
    frames : pd.DataFrame | None, default None
        Long-form tracking frames matching ``TRACKING_FRAMES_COLUMNS``.
        When supplied, enables 4 GK-position + 4 linkage-provenance output
        columns. PR-S21 (silly-kicks 2.9.0+).
    lookback_seconds : float, default 10.0
    lookback_actions : int, default 5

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

    - Anzer, G., & Bauer, P. (2021), "A goal scoring probability model for
      shots based on synchronized positional and event data in football
      and futsal." Frontiers in Sports and Active Living, 3, 624475 —
      defending-GK position as xG feature; basis of the 4 GK-position
      columns when ``frames`` is supplied.

    Examples
    --------
    Tag pre-shot defending-GK context on an atomic-SPADL stream
    (events-only, silly-kicks 2.8.0 backward-compat)::

        from silly_kicks.atomic.spadl.utils import add_pre_shot_gk_context
        atomic = add_pre_shot_gk_context(atomic, lookback_seconds=10.0)
        engaged_shots = atomic[atomic["gk_was_engaged"]]

    Events + tracking path (silly-kicks 2.9.0+)::

        from silly_kicks.bridge import on_pitch_view, to_frames
        from silly_kicks.ingest.dfl import read_dfl_match
        tables = read_dfl_match("info.xml", "events.xml", "positions.xml").tables
        frames = on_pitch_view(to_frames(tables), tables)
        atomic = add_pre_shot_gk_context(atomic, frames=frames)
    """
    from silly_kicks.atomic.tracking.features import add_pre_shot_gk_angle, add_pre_shot_gk_position  # ADR-005 s5

    return _add_pre_shot_gk_context(
        actions,
        frames=frames,
        links=links,
        lookback_seconds=lookback_seconds,
        lookback_actions=lookback_actions,
        shot_type_ids=frozenset(spadlconfig.actiontype_id[name] for name in _ATOMIC_SHOT_TYPE_NAMES),
        keeper_type_ids=frozenset(spadlconfig.actiontype_id[name] for name in _ATOMIC_KEEPER_TYPE_NAMES),
        position=add_pre_shot_gk_position,
        angle=add_pre_shot_gk_angle,
    )


@nan_safe_enrichment
def add_names(actions: pd.DataFrame) -> pd.DataFrame:
    """Add the type name and bodypart name to an Atomic-SPADL dataframe.

    All columns not in the Atomic-SPADL schema are preserved unchanged.

    NaN values in caller-supplied identifier columns (e.g. ``type_id``)
    are treated as "not identifiable" for that row's enrichment lookup;
    NaN type/bodypart ids produce NaN name outputs via the underlying
    merge. See ADR-003.

    Parameters
    ----------
    actions : pd.DataFrame
        An Atomic-SPADL dataframe.

    Returns
    -------
    pd.DataFrame
        The original dataframe with 'type_name' and 'bodypart_name' appended.

    Examples
    --------
    Append name columns for human-readable diagnostics on atomic-SPADL::

        from silly_kicks.atomic.spadl.utils import add_names

        atomic = add_names(atomic)
        atomic[["type_name", "bodypart_name"]].head()
    """
    return _add_names(actions, config=spadlconfig, results=False)


def validate_atomic_spadl(
    df: pd.DataFrame,
    schema: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Validate that a DataFrame conforms to the Atomic-SPADL schema.

    Atomic-SPADL counterpart to :func:`silly_kicks.spadl.utils.validate_spadl`.
    Returns the input unchanged for chaining; emits a warning for any column
    whose dtype does not match the declared schema.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to validate.
    schema : dict[str, str], optional
        Column name to dtype mapping. Defaults to ``ATOMIC_SPADL_COLUMNS``.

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
    Validate an atomic converter's output conforms to the Atomic-SPADL schema::

        from silly_kicks.atomic.spadl.utils import validate_atomic_spadl

        validate_atomic_spadl(atomic)  # raises ValueError on missing columns
    """
    if schema is None:
        schema = ATOMIC_SPADL_COLUMNS
    missing = set(schema.keys()) - set(df.columns)
    if missing:
        raise ValueError(f"Missing Atomic-SPADL columns: {sorted(missing)}")
    for col, expected_dtype in schema.items():
        actual_dtype = str(df[col].dtype)
        if actual_dtype != expected_dtype:
            warnings.warn(
                f"Column '{col}' has dtype '{actual_dtype}', expected '{expected_dtype}'",
                stacklevel=2,
            )
    return df


def play_left_to_right(actions: pd.DataFrame, home_team_id: int | str) -> pd.DataFrame:
    """Mirror away-team atomic rows from absolute-frame to SPADL LTR convention.

    Public boundary helper for callers who hold atomic actions in
    absolute-frame-home-right convention and want to convert them to canonical
    SPADL LTR convention. Mirrors ``(x, y)`` and negates ``(dx, dy)`` of every
    row whose ``team_id != home_team_id``.

    .. versionchanged:: 3.0.0
        ADR-006 / PR-S22: regular SPADL converters now produce canonical SPADL
        LTR by default, and the atomic conversion preserves orientation. You
        should NOT call this function on output from
        :func:`silly_kicks.atomic.spadl.convert_to_atomic` chained off a
        silly-kicks 3.0.0+ converter. Retained as a public utility for callers
        who load atomic actions from outside silly-kicks.

    Parameters
    ----------
    actions : pd.DataFrame
        Atomic actions in absolute-frame-home-right convention.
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
        Atomic actions with all rows oriented left-to-right.

    See Also
    --------
    silly_kicks.spadl.to_spadl_ltr : Canonical normalizer used inside SPADL converters.
    silly_kicks.atomic.vaep.features.play_left_to_right : Equivalent for atomic gamestates.

    Examples
    --------
    Convert externally-loaded absolute-frame atomic actions to SPADL LTR::

        from silly_kicks.atomic.spadl.utils import play_left_to_right

        ltr = play_left_to_right(absolute_frame_atomic, home_team_id=100)
        # All away-team actions now have flipped (x, y) and negated (dx, dy).
    """
    from silly_kicks.id_compat import ids_match

    # ADR-045: one seam. This site was already CORRECT -- it is migrated, not fixed, so the
    # point/vector contract lives in the registry rather than in hand-written copies.
    # No .fillna(False): ids_match already returns non-nullable bool (see spadl play_left_to_right).
    away_idx = ~ids_match(actions.team_id, home_team_id)
    return reflect(actions, away_idx, kinds=ATOMIC_SPADL_REFLECTION_KINDS)


def coverage_metrics(
    *,
    actions: pd.DataFrame,
    expected_action_types: set[str] | None = None,
) -> CoverageMetrics:
    """Compute Atomic-SPADL action-type coverage for an atomic action DataFrame.

    Atomic-SPADL counterpart to :func:`silly_kicks.spadl.utils.coverage_metrics`.
    Resolves ``type_id`` to action-type name via the **atomic** vocabulary
    (:func:`silly_kicks.atomic.spadl.config.actiontypes_df` — 33 types) and
    counts each action type present. When ``expected_action_types`` is
    provided, returns any of those types with zero rows under ``missing``.

    The return type is the standard :class:`silly_kicks.spadl.utils.CoverageMetrics`
    TypedDict — single source of truth across standard and atomic.

    Use cases:

    1. Test discipline — assert atomic converter X emits action types Y on a
       fixture (parity with standard's cross-provider coverage gate).
    2. Downstream validation — consumers calling silly-kicks-converted bronze
       atomic data can verify expected coverage before downstream aggregation.

    Parameters
    ----------
    actions : pd.DataFrame
        Atomic-SPADL action stream. Must contain ``type_id``.
    expected_action_types : set[str] or None, default ``None``
        Action type names expected to be present. Returned (sorted) as
        ``missing`` if absent. ``None`` skips the expectation check; an empty
        list is then returned for ``missing``. Atomic vocabulary differs from
        standard on collapsed names — pass ``"corner"`` (not ``"corner_short"``)
        and ``"freekick"`` (not ``"freekick_short"``).

    Returns
    -------
    CoverageMetrics
        ``{"counts": {...}, "missing": [...], "total_actions": N}`` — the
        standard TypedDict from ``silly_kicks.spadl.utils``.

    Raises
    ------
    ValueError
        If the ``type_id`` column is missing.

    Examples
    --------
    Validate an atomic converter's output covers all expected action types::

        from silly_kicks.atomic.spadl import convert_to_atomic, coverage_metrics

        atomic = convert_to_atomic(actions)
        m = coverage_metrics(
            actions=atomic,
            expected_action_types={"pass", "shot", "receival", "interception"},
        )
        assert not m["missing"], f"Missing atomic action types: {m['missing']}"
    """
    return _coverage_metrics(actions, expected_action_types, actiontypes=spadlconfig.actiontypes)
