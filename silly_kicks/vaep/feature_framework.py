"""Shared VAEP feature framework primitives.

Both ``silly_kicks.vaep.features`` (standard VAEP) and
``silly_kicks.atomic.vaep.features`` (atomic VAEP) build on this module's
type aliases and helpers. Extracted in 2.4.0 to give the cross-package
boundary a named home and to close TODO A9. See ADR-002.

Public surface:

- Type aliases: ``Actions``, ``Features``, ``FeatureTransfomer``, ``GameStates``
- Gamestate construction: ``gamestates``
- Decorator: ``simple``
- SPADL-config-parameterized helper: ``actiontype_categorical``
"""

from collections.abc import Callable, Mapping
from functools import wraps
from typing import Any, no_type_check

import numpy as np
import pandas as pd  # type: ignore

from silly_kicks._missing import float_columns, missing_rows
from silly_kicks.id_compat import _id_keys
from silly_kicks.reflection import ReflectionKind, reflect

__all__ = [
    "Actions",
    "FeatureTransfomer",
    "Features",
    "FrameAwareTransformer",
    "Frames",
    "GameStates",
    "actiontype_categorical",
    "frame_aware",
    "gamestates",
    "is_frame_aware",
    "simple",
]

Actions = pd.DataFrame
GameStates = list[pd.DataFrame]
Features = pd.DataFrame
FeatureTransfomer = Callable[[GameStates], Features]

Frames = pd.DataFrame
"""Type alias for tracking frames DataFrame (long-form, TRACKING_FRAMES_COLUMNS-shaped)."""

FrameAwareTransformer = Callable[[Any, Frames], Features]
"""Tracking-aware feature transformer signature: (states, frames) -> Features.

The first argument is GameStates; using Any here to avoid circular type-import
constraints. Marked at runtime via the frame_aware decorator and dispatched in
VAEP.compute_features."""


def frame_aware(fn: Callable) -> Callable:
    """Marker decorator: this xfn requires frames as a second argument.

    Sets fn._frame_aware = True. VAEP.compute_features uses is_frame_aware to
    dispatch (states, frames) calls vs (states) calls.

    Examples
    --------
    Wrap a custom xfn so HybridVAEP routes frames to it::

        from silly_kicks.vaep.feature_framework import frame_aware

        @frame_aware
        def my_tracking_feature(states, frames):
            return some_dataframe
    """
    fn._frame_aware = True  # type: ignore[attr-defined]
    return fn


def is_frame_aware(fn: Callable) -> bool:
    """Check if an xfn is marked as frame-aware (was decorated with @frame_aware).

    Examples
    --------
    Inspect at runtime which xfns require tracking frames::

        from silly_kicks.vaep.feature_framework import is_frame_aware
        marked = is_frame_aware(my_xfn)
    """
    return getattr(fn, "_frame_aware", False)


def gamestates(actions: Actions, nb_prev_actions: int = 3) -> GameStates:
    r"""Convert a dataframe of actions to gamestates.

    Each gamestate is represented as the <nb_prev_actions> previous actions.

    The list of gamestates is internally represented as a list of actions
    dataframes :math:`[a_0,a_1,\ldots]` where each row in the a_i dataframe contains the
    previous action of the action in the same row in the :math:`a_{i-1}` dataframe.

    Parameters
    ----------
    actions : Actions
        A DataFrame with the actions of a game.
    nb_prev_actions : int, default=3  # noqa: DAR103
        The number of previous actions included in the game state.

    Raises
    ------
    ValueError
        If the number of actions is smaller 1.

    Returns
    -------
    GameStates
         The <nb_prev_actions> previous actions for each action.

    Examples
    --------
    Build a 3-step gamestate stream from a SPADL action DataFrame::

        from silly_kicks.vaep.feature_framework import gamestates

        states = gamestates(actions, nb_prev_actions=3)
        # ``states`` is a list of 3 DataFrames — states[0] is the current action,
        # states[1] is the previous action aligned by row, states[2] is the one before.
    """
    if nb_prev_actions < 1:
        raise ValueError("The game state should include at least one preceding action.")
    actions = float_columns(actions, "period_id", "time_seconds")  # a missing value is read once, here (ADR-141)
    states = [actions]
    group_keys = ["game_id", "period_id"]
    # One game per canonical id (ADR-019): a one-type game column keeps its raw ids.
    game = actions["game_id"]
    game_key = _id_keys(game)
    # Precompute group-first values once for boundary filling (excludes groupby keys)
    if not actions["period_id"].notna().any():  # no row has a period: no row has a group-first value (ADR-141)
        first_in_group = actions.drop(columns=group_keys).iloc[:0].reindex(actions.index)
    elif game_key is game:  # one type: the raw groups, whose frame layout keeps the fills below fast
        first_in_group = actions.groupby(group_keys, sort=False).transform("first")
    else:
        first_in_group = (
            actions.drop(columns=group_keys)
            .groupby([game_key.to_numpy(), actions["period_id"].to_numpy()], sort=False)
            .transform("first")
        )
    for i in range(1, nb_prev_actions):
        prev = actions.shift(i)
        # Detect period/game boundaries: where shifted row crosses a group
        boundary = (game_key != game_key.shift(i)) | (actions["period_id"] != actions["period_id"].shift(i))
        # At boundaries, fill groupby-key columns with current row values
        for col in group_keys:
            prev.loc[boundary, col] = actions.loc[boundary, col]
        # At boundaries, fill remaining columns with the first row of the current group
        for col in first_in_group.columns:
            prev.loc[boundary, col] = first_in_group.loc[boundary, col]
        prev.index = actions.index.copy()
        states.append(prev)
    return states


def _without_previous_state(features: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """``features`` of a previous state, missing at each row whose action holds no period.

    An action with no period has no previous action (ADR-141, 3a), so each feature of its previous states is
    missing, not the value that a missing input gives (a one-hot 0, an angle 0.0). A row after it keeps the
    features of its own previous states. ``actions`` is state 0. A bool or integer column is ``float64`` (1.0 and
    0.0, NaN where the action has no period) in every table, with or without such a row: the dtype of a column
    does not depend on the rows, so the features of two games join (``pd.concat``) with one dtype in either order.
    """
    numeric = pd.api.types.is_bool_dtype, pd.api.types.is_integer_dtype
    out = features.astype({c: "float64" for c in features.columns if any(f(features[c].dtype) for f in numeric)})
    if "period_id" not in actions.columns:
        return out
    rows = missing_rows(actions, "period_id")
    if rows.any():
        for c in out.columns:
            out[c] = out[c].mask(rows)
    return out


@no_type_check
def simple(actionfn: Callable) -> FeatureTransfomer:
    """Make a function decorator to apply actionfeatures to game states.

    Parameters
    ----------
    actionfn : Callable
        A feature transformer that operates on actions.

    Returns
    -------
    FeatureTransfomer
        A feature transformer that operates on game states.

    Examples
    --------
    Lift an action-level feature function to a gamestate-level transformer::

        from silly_kicks.vaep.feature_framework import simple

        @simple
        def my_action_feature(actions):
            return actions[['x']]

        feats = my_action_feature(states)
    """

    @wraps(actionfn)
    def _wrapper(gamestates: list[Actions]) -> pd.DataFrame:
        if not isinstance(gamestates, (list,)):
            gamestates = [gamestates]
        X = []
        for i, a in enumerate(gamestates):
            Xi = actionfn(a)
            Xi.columns = [c + "_a" + str(i) for c in Xi.columns]
            X.append(Xi if i == 0 else _without_previous_state(Xi, gamestates[0]))
        return pd.concat(X, axis=1)  # type: ignore[reportReturnType]

    return _wrapper


def actiontype_categorical(actions: Actions, spadl_cfg: Any) -> Features:
    """SPADL-config-parameterized categorical actiontype helper.

    Both standard-VAEP and atomic-VAEP wrap this with ``@simple`` to
    produce their respective ``actiontype`` feature transformers.

    Parameters
    ----------
    actions : Actions
        The actions of a game.
    spadl_cfg : module
        A SPADL config module exposing ``actiontypes`` (list of type names)
        and ``actiontypes_df()`` (DataFrame with ``type_id`` / ``type_name``).
        Pass ``silly_kicks.spadl.config`` for standard SPADL or
        ``silly_kicks.atomic.spadl.config`` for atomic SPADL.

    Returns
    -------
    Features
        A single-column DataFrame with column ``actiontype`` of dtype
        ``pd.Categorical`` whose categories are the SPADL config's
        action-type names in original order.

    Examples
    --------
    Build a per-action categorical actiontype feature for standard SPADL::

        from silly_kicks.vaep.feature_framework import actiontype_categorical
        import silly_kicks.spadl.config as spadlcfg

        feats = actiontype_categorical(actions, spadlcfg)
        # feats has one column 'actiontype' of dtype Categorical.
    """
    X = pd.DataFrame(index=actions.index)
    categories = list(dict.fromkeys(spadl_cfg.actiontypes))  # dedupe, preserve order
    X["actiontype"] = pd.Categorical(
        actions["type_id"].replace(spadl_cfg.actiontypes_df().type_name.to_dict()),
        categories=categories,
        ordered=False,
    )
    return X


def _onehot_types(actions: Actions, *, actiontypes: list[str]) -> Features:
    """One boolean ``actiontype_<name>`` column per action type of a config; shared by both ``actiontype_onehot``."""
    X = {}
    for type_id, type_name in enumerate(actiontypes):
        col = "actiontype_" + type_name
        X[col] = actions["type_id"] == type_id
    return pd.DataFrame(X, index=actions.index)


def _play_left_to_right(
    gamestates: GameStates, home_team_id: int | str, *, kinds: Mapping[str, ReflectionKind]
) -> GameStates:
    """The body of both ``play_left_to_right`` functions; each passes the reflection kinds of its SPADL flavour."""
    from silly_kicks.id_compat import ids_match

    a0 = gamestates[0]
    away_idx = ~ids_match(a0.team_id, home_team_id)
    # ADR-045: single seam for the transform, but the IN-PLACE contract is preserved --
    # reflect() is pure, so assign its result back into the caller's own frame. Converting
    # this to pure would silently break any caller relying on the mutation.
    for actions in gamestates:
        reflected = reflect(actions, away_idx, kinds=kinds)
        # Assign back ONLY the columns whose kind can change. Writing every column would
        # upcast untouched integer columns to float (reflect_columns computes in float64) and
        # would replace every underlying array, which is a Hyrum surface on a function whose
        # entire contract is that it mutates in place.
        for col in reflected.columns:
            if kinds.get(col) not in ("invariant", "magnitude"):
                actions[col] = reflected[col]
    return gamestates


def _empty_tracking_frames() -> pd.DataFrame:
    """Build an empty long-form tracking frames DataFrame for column-name probing.

    Used by ``feature_column_names`` to call frame-aware xfns at column-discovery
    time without requiring real frames. Frame-aware xfns generated by
    ``lift_to_states`` write their output column names without inspecting frames'
    contents (they iterate per gamestate slot), so an empty DataFrame is sufficient.
    """
    cols = [
        "game_id",
        "period_id",
        "frame_id",
        "time_seconds",
        "frame_rate",
        "player_id",
        "team_id",
        "is_ball",
        "is_goalkeeper",
        "x",
        "y",
        "z",
        "speed",
        "speed_source",
        "ball_state",
        "team_attacking_direction",
        "visibility",
        "source_provider",
    ]
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})


def _feature_column_names(fs: list[FeatureTransfomer], nb_prev_actions: int, *, columns: list[str]) -> list[str]:
    """The body of both ``feature_column_names`` functions; ``columns`` are the dummy action columns of each flavour."""
    dummy_actions = pd.DataFrame(np.zeros((10, len(columns))), columns=columns)
    for c in columns:
        if "name" in c:
            dummy_actions[c] = dummy_actions[c].astype(str)
    gs = gamestates(dummy_actions, nb_prev_actions)  # type: ignore
    empty_frames = _empty_tracking_frames()

    # This is a NAME probe: every transformer below is called purely so its output COLUMNS can be
    # read at the return, and the values are discarded. Frame-aware transformers therefore run
    # against deliberately empty frames, which makes `acting_team_attacks_rtl` emit
    # OrientationUnresolvedWarning (ADR-028 D2) -- ~12 of them per `VAEP.fit` on a frame-aware
    # xfn list. That warning is a real signal about VALUES, and this call reads none, so it is
    # noise HERE and only here. Scoped to this loop, never package-wide: a consumer escalating the
    # category must still hear it from every path that actually computes geometry.
    #
    # Function-local import, matching vaep/base.py:177 -- keeps vaep -> tracking off the
    # import-time graph.
    import warnings as _warnings

    from silly_kicks.tracking import OrientationUnresolvedWarning as _OrientWarn

    parts = []
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", _OrientWarn)
        for f in fs:
            if is_frame_aware(f):
                parts.append(f(gs, empty_frames))  # type: ignore[call-arg]  # frame-aware xfn has wider signature than FeatureTransfomer alias
            else:
                parts.append(f(gs))
    return list(pd.concat(parts, axis=1).columns.values)
