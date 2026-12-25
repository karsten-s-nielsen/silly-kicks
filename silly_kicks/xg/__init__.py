"""Expected goals (xG): the probability that a shot is a goal, from its place or also from the players around it.

The library ships the logic and no fitted model. See ``docs/context/event-metrics.md``.
"""

from silly_kicks.xg._compute import XG_COLUMNS, add_xg
from silly_kicks.xg._features import XG_FEATURES, xg_features
from silly_kicks.xg._model import XGModel, out_of_fold_xg

__all__ = ["XG_COLUMNS", "XG_FEATURES", "XGModel", "add_xg", "out_of_fold_xg", "xg_features"]
