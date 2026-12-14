"""The state "a row a call needs has no position or no velocity" as one public error (ADR-143 point 7)."""

from __future__ import annotations


class IncompleteFrameError(ValueError):
    """A public call has no result because a row it needs has no position or no velocity (ADR-143 point 7).

    The state is the one the source token ``"incomplete_frame"`` names. A function raises this error when its result
    type cannot hold a missing value (a bool, or a graph object); a batch function gives a NaN row for the same state
    instead. It subclasses ``ValueError``, so a caller that catches ``ValueError`` keeps working. A caller that
    degrades the state to NaN catches this error only, never ``ValueError``: ``GoalEndUnresolvedError`` is a
    ``ValueError`` too, and it must stop the run.

    Examples
    --------
    >>> from silly_kicks.tracking import IncompleteFrameError
    >>> issubclass(IncompleteFrameError, ValueError)
    True
    """
