# In-game win-probability model -- `default` variant (TF-63, ADR-101)

**What it is.** A per-action in-game win-probability model: an interval-hazard logistic on
`(score_diff, minutes_remaining, base_strength, home, man_advantage)` feeds a forward Markov chain on
the score difference. `goal_leverage` reads the exact per-state dP(win | goal); `VAEP.rate_ximpact`
weights `VAEP_adjusted` by it. Logistic at fit, pure-numpy at serve (no runtime sklearn; the isotonic
recalibration layer is reserved and unused in this base-model v1).
Loaded via `silly_kicks.win_probability.WinProbabilityModel.bundled()`.

**Strength.** `base_strength(match, team)` = mean xG-supremacy over the team's STRICTLY-EARLIER matches
(leakage-free by date). At serve it is an injected pre-match prior (odds-derived supremacy); optional,
default even. The xG of the fit is StatsBomb's own pre-shot xG (`statsbomb_xg`); another xG passed as
`xg_column` gives the outputs under another xG distribution.

**Corpus + metrics.** 3961 public StatsBomb open-data matches (80 (competition, season)
releases). GroupKFold-by-match out-of-fold: ECE 0.015, reliability slope 0.988. Corpus
goals/match 2.896 (the library goal rule); model expected goals per match 2.875; model expected
goals of a 90-minute match of two strength-0 teams 2.618. See `metrics.json`.

**Gates.** `certify_coherence` (leverage>=0, monotone in score_diff) passes on these weights; the
expected-goals gate compares the model's expected goals per match, over each training match's own length
and its two teams' strengths, against the corpus goals per match by the goal rule (tolerance 0.1);
calibration `ece<=0.10` and `|slope-1|<=0.25`. A refit passes on its own `acceptance` gates.

**Provenance.** `metrics.json` records `training_commit` (6771c1d1ab01b0d8155d0d274a9f09959ae57e58) + tree state (clean). Pickle-free
JSON + SHA256 + feature-contract probe; `load()` is fail-closed (chirality N/A -- no geometric
features). Every bundled model carries a card (ADR-088). Attribution: Paul, Klemp & Memmert (2025);
Dixon & Robinson (1998); Robberechts, Van Haaren & Davis (2019) -- see NOTICE.

<!-- generated:data_credit -->**Data source: StatsBomb.** Fit on StatsBomb Open Data (https://github.com/statsbomb/open-data), used under the StatsBomb Public Data User Agreement (non-commercial). ![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)<!-- /generated:data_credit -->
