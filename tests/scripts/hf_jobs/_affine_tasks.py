"""Module-level task functions for the UnitAffinePool tests (spawn children import them by reference)."""

from __future__ import annotations

import math
import os
import time


def fold_loss(unit: int, trial: int, fold: int) -> float:
    """A deterministic per-fold loss; the sleep varies by fold so completion order is shuffled."""
    time.sleep(0.02 * ((fold * 7 + trial) % 3))
    return math.sin(unit * 1.7 + trial * 0.31 + fold * 0.05) ** 2 + 1e-3 * fold


def child_pid(_key: str) -> int:
    """The pid of the child that ran the task."""
    return os.getpid()
