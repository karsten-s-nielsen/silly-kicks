"""Oracle reference (refit spec 5.8b, the elastic-sync alignment kernel): the extended Needleman-Wunsch alignment as it
stood before that change (pure Python loops). Source: silly_kicks/tracking/_elastic_sync.py at main 6eee84ce, copied
verbatim; only the name differs. Test-only: tests/oracles/test_needleman_wunsch_oracle.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import numpy as np

from silly_kicks.tracking._elastic_sync import ElasticSyncParams


def needleman_wunsch_reference(score_matrix: np.ndarray, *, params: ElasticSyncParams) -> list[int | None]:
    """Extended Needleman-Wunsch alignment (spec 3.1 Eq. 14) of ``m`` events to ``n`` candidates.

    ``score_matrix[i, j]`` is ``s(e_i, c_j) in [0, 1]``. Returns a length-``m`` list mapping each
    event to a candidate column index, or ``None`` where the event is gapped (unmatched). Moves:
    diag-match, candidate-gap (g_c), event-gap (g_e), and the down-match (a candidate serving two
    consecutive events at cost ``repeat_penalty``). Order-preserving by construction. Ties prefer
    gaps over matches, so a zero-information (s<=0) match is left unmatched rather than fabricated.
    """
    sm = np.asarray(score_matrix, dtype=float)
    m, n = sm.shape
    if m == 0:
        return []
    ge = params.event_gap_penalty
    gc = params.candidate_gap_penalty
    r = params.repeat_penalty
    neg = float("-inf")
    dp = np.full((m + 1, n + 1), neg, dtype=float)  # DP table F in Eq. 14
    # move codes: 0 none, 1 diag-match, 2 candidate-gap, 3 event-gap, 4 down-match
    bp = np.zeros((m + 1, n + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(m + 1):
        for j in range(n + 1):
            if i == 0 and j == 0:
                continue
            best = neg
            move = 0
            # gaps first so a tie prefers NOT matching (the s<=0 case stays unmatched)
            if j > 0:
                v = dp[i, j - 1] + gc
                if v > best:
                    best, move = v, 2
            if i > 0:
                v = dp[i - 1, j] + ge
                if v > best:
                    best, move = v, 3
            if i > 0 and j > 0:
                v = dp[i - 1, j - 1] + sm[i - 1, j - 1]
                if v > best:
                    best, move = v, 1
                v = dp[i - 1, j] + sm[i - 1, j - 1] + r  # down-match: c_j serves e_{i-1} and e_i
                if v > best:
                    best, move = v, 4
            dp[i, j] = best
            bp[i, j] = move
    assign: list[int | None] = [None] * m
    i, j = m, n
    while i > 0 or j > 0:
        move = int(bp[i, j])
        if move == 1:  # diag-match: e_i <-> c_j
            assign[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif move == 2:  # candidate-gap
            j -= 1
        elif move == 3:  # event-gap
            i -= 1
        elif move == 4:  # down-match: e_i <-> c_j (j unchanged; c_j reused)
            assign[i - 1] = j - 1
            i -= 1
        elif i > 0:  # move == 0 only at an edge; step toward the origin
            i -= 1
        else:
            j -= 1
    return assign
