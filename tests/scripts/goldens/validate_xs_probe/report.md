# TF-19 PR-3b xS-arm probe -- v1 (random) vs v2 (model-relevant defenders)

**Entanglement:** inside_band   **seed:** 42   **Matches:** 2   **Games:** 2
**Lock commit:** `6eee84cedaa55b086173c3ca72f8e9bdc129847d`   **Run commit:** `6eee84cedaa55b086173c3ca72f8e9bdc129847d`   (blindness: constants locked before the run; verify any intervening diff is inert)

## The honest framing
- v2 changes EXACTLY ONE thing vs v1: the placebo pool (random outfielder -> ball-nearest defenders). The defender placebo is a WEAKER control than nearest_def, so it is INERT in the ratio (`max()` pins to nearest_def); its job is to clear the no_valid_placebo gate with a principled null, not to move the bar.
- The ratio prong is therefore a 'beat nearest_def by 2x' test, near-certain to pass. v2's REAL decider is the clustered dose-response permutation, which v1 never reached.
- The attacker diagnostic is reported (non-gating): the nearest attacker is the shooter, so gating on attackers would answer a model-sensitivity question, not a deterrence one.

## v1 (frozen random placebo)

### v1: `unmeasurable_at_dose`   re-gate: `unmeasurable_at_dose`   (random placebo)
- gated_band_n: 0 (needs >= 100)   frames_used: 39
- dose ladder (median |deltaxS| by ghost displacement): 2 m: nan   3 m: nan   4 m: nan
- nearest_def control: n/a (unmeasurable)   placebo_p95: n/a (unmeasurable)   gated_band_median: n/a (unmeasurable)
- effect vs control ratio (2 m / nearest-def): n/a (unmeasurable)
- dose_response rho / p: n/a (unmeasurable) / n/a (unmeasurable)   (prongs omitted -- unmeasurable)

## v2 (relevance-matched)

### v2: `unmeasurable_at_dose`   re-gate: `unmeasurable_at_dose`   (model_relevant_def placebo)
- gated_band_n: 0 (needs >= 100)   frames_used: 39
- dose ladder (median |deltaxS| by ghost displacement): 2 m: nan   3 m: nan   4 m: nan
- nearest_def control: n/a (unmeasurable)   placebo_p95: n/a (unmeasurable)   gated_band_median: n/a (unmeasurable)
- effect vs control ratio (2 m / nearest-def): n/a (unmeasurable)
- dose_response rho / p: n/a (unmeasurable) / n/a (unmeasurable)   (prongs omitted -- unmeasurable)
- attacker diagnostic p95 (non-gating): 0.0005584971979260447

## Targets -> used -> band reconciliation
- total targets: 39   n_frames_used: 39   distinct games: 2   gated_band_n: 0
- targets->used drop frac: 0.0 (a drop is EXPECTED -- ghost vs xs carrier-resolver mismatch; read as 'above that baseline').

