"""Action-type feature transformers.

Two transformers: integer-typed and one-hot-encoded action-type per gamestate
slot. Both delegate to SPADL-config-parameterized helpers in
:mod:`silly_kicks.vaep.feature_framework` (``actiontype_categorical``, ``_onehot_types``)
so standard and atomic VAEP share them.
"""

import silly_kicks.spadl.config as spadlcfg
from silly_kicks.vaep.feature_framework import (
    Actions,
    Features,
    _onehot_types,
    actiontype_categorical,
    simple,
)

__all__ = ["actiontype", "actiontype_onehot"]


@simple
def actiontype(actions: Actions) -> Features:
    """Get the type of each action.

    Parameters
    ----------
    actions : Actions
        The actions of a game.

    Returns
    -------
    Features
        The 'type_id' of each action.

    Examples
    --------
    Extract action-type integer codes per gamestate slot::

        from silly_kicks.vaep.features import actiontype

        feats = actiontype(states)
    """
    return actiontype_categorical(actions, spadlcfg)


@simple
def actiontype_onehot(actions: Actions) -> Features:
    """Get the one-hot-encoded type of each action.

    Parameters
    ----------
    actions : Actions
        The actions of a game.

    Returns
    -------
    Features
        A one-hot encoding of each action's type.

    Examples
    --------
    Extract action-type one-hot features per gamestate slot::

        from silly_kicks.vaep.features import actiontype_onehot

        feats = actiontype_onehot(states)
    """
    return _onehot_types(actions, actiontypes=spadlcfg.actiontypes)
