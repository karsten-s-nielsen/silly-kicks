# Pass-risk calibration -- real-data validation

Corpus: **public** (owner-tier Gradient Sports WC2022). Raw per-pass positions are NOT committed (see the gitignored `pass_scores.parquet`); only these aggregate rates are.

**This measures OVER-PREDICTION (specificity on completed passes), NOT DETECTION (recall) -- recall needs the failed-pass class, which is both leaked (outcome-selected end_xy target) and confounded, until the deferred Power-2017 expected-receiver model lands. The clean headline is not a full validation.**

## Headline (leakage-free): completed-pass false-alarm rate `P(control < tau | completed)`
{'0.1': 0.050387596899224806, '0.2': 0.1434108527131783, '0.3': 0.2713178294573643}

## Optimistic (reads failed passes -> leakage-inflated; not the headline)
- AUC(is_success, control): 0.8622511019911839
- ECE: 0.36302386363636363
- reliability slope: 1.142857553069015

## Low-control COMPLETION band (CONTAMINATED, not the headline)
{'0.1': 0.22807017543859648, '0.2': 0.37373737373737376, '0.3': 0.45454545454545453}
P(success | control<tau) over ALL passes -- the 'technically complete, functionally lost' read. Failed passes cluster at low control via the end_xy selection, so this is CONTAMINATED and kept distinct from the clean false-alarm headline; never conflated.

## Limitations
- Selection bias (unfixable): only attempted passes are observed.
- Control != completion: pitch control is a positional model; the reliability curve is a mapping.
