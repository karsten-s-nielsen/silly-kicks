"""An independent forward recursion over the score-difference states (refactor cycle 6, A3): explicit loops, with no
``step_matrix`` and no chain function. Each interval the home team scores with probability ``ph`` and the away team with
``pa``: the difference moves +1 with ``ph * (1 - pa)``, -1 with ``pa * (1 - ph)``, and stays otherwise; the edges at
``±pad`` absorb. An interval's expected goals are ``ph + pa``."""

from __future__ import annotations

from collections.abc import Callable

Hazard = Callable[[int, float], float]


def expected_goals(
    hazard_home: Hazard, hazard_away: Hazard, *, n_intervals: int, pad: int, start_diff: int = 0
) -> float:
    """``hazard_*(d, m)``: the scoring probability at score difference ``d`` (home minus away) with ``m`` intervals
    left; ``m`` runs from ``n_intervals`` down to 1, as in the chain."""
    dist = dict.fromkeys(range(-pad, pad + 1), 0.0)
    dist[start_diff] = 1.0
    total = 0.0
    for m in range(n_intervals, 0, -1):
        after = dict.fromkeys(dist, 0.0)
        for d, p in dist.items():
            ph, pa = hazard_home(d, float(m)), hazard_away(d, float(m))
            total += p * (ph + pa)
            up, down = ph * (1.0 - pa), pa * (1.0 - ph)
            after[min(d + 1, pad)] += p * up
            after[max(d - 1, -pad)] += p * down
            after[d] += p * (1.0 - up - down)
        dist = after
    return total
