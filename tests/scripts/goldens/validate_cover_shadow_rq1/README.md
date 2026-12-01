# Cover-shadow RQ1 -- real-data validation

Corpus: **public** (owner-tier Gradient Sports WC2022). Raw per-pass positions are NOT committed (see the gitignored `pass_scores.parquet`); only these aggregate rates are.

**This measures OVER-PREDICTION (specificity on completed passes), NOT DETECTION (recall) -- recall needs the failed-pass class, whose target the Power-2017 expected-receiver model now DE-LEAKS (opt-in `--receiver-model`); the failed-pass legs stay confounded and an easy-tail upper bound (R1). The clean headline is not a full validation.**

## Headline (leakage-free): completed-pass false-positive rate, PASS-ONLY
- majority rule: 0.3930131004366812
- p_blocked>0.5 (center/mean/max): 0.44541484716157204 / 0.43231441048034935 / 0.5676855895196506

The pass-only cut leads because `lane_control` models GROUND-lane screening and crosses are aerial.

## Optimistic (read failed passes -> leakage-inflated; not the headline)
- AUC, discriminating score (n_blocked / mean margin): 0.8352713178294574 / 0.9466484268125855
- AUC, absolute p_blocked magnitude (center/mean/max, ~0.5 -- the WRONG score): {'center': 0.8034275725794193, 'mean': 0.8525611795105639, 'max': 0.8283173734610123}
  The model compares `p_blocked` to `p_received` per lane, so the discriminating quantity is the
  margin / `n_blocked` count the majority rule thresholds, not the absolute `p_blocked` intensity.
- reliability slope (on P(screened) = p_blocked_mean): 1.1013906806293434
- confusion (paper-comparable): {'tp': 102, 'fp': 102, 'tn': 156, 'fn': 0, 'precision': 0.5, 'recall': 1.0, 'specificity': 0.6046511627906976, 'balanced_accuracy': 0.8023255813953488}

## Paper reconciliation
our majority recall 1.000 vs the paper's 0.369 (recomputed from Cascioli Appendix B, not the handoff table).

## Limitations
- Selection bias (unfixable): only attempted passes are observed; precision is a lower bound.
- Failed-pass `end_xy` target is outcome-selected -> the failed-pass legs are optimistic bounds.
- Screening != failure: `p_blocked` is P(lane screened); the reliability curve is a mapping.
