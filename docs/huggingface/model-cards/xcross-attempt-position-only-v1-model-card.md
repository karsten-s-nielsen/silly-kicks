---
license: mit
language: en
tags:
  - sports-analytics
  - soccer
  - goalkeeper
  - cross-attempt
  - tracking-data
  - causal-inference
pipeline_tag: tabular-classification
library_name: silly-kicks
---

# xCrossAttempt v1 (`sc_extended_position_only`) &mdash; Cross Propensity for Velocity-less Frames

> **Read this first.** This repo serves the **`sc_extended_position_only`** model: the xCross model with **velocity
> features dropped**, for **velocity-less** snapshots such as StatsBomb-360 freeze-frames. Since silly-kicks 4.159.0 the
> wheel bundles the same model as `position_only`, and the library selects it by itself for such frames (ADR-067,
> ADR-146). It learned from 115 matches (7 IDSSE and 108 SkillCorner), and 98 of the SkillCorner matches
> cannot be redistributed. Only the learned parameters are published, and nobody can turn them back into match data
> (ADR-116). So nobody can fit this model again from public matches alone.

## Model Description

`XCrossAttemptModel` (position-only) estimates **P(the in-possession team attempts a cross within
~1 s of a tracking frame)** using **position-only** features — the velocity-derived features are
**dropped** (not NaN-filled), so the model scores frames that carry no per-player velocity at all.

It carries the STATE-anchored cross-propensity framing (Cao et al., arXiv:2505.11841) plus the
isolatable GK-position confounder block, minus the velocity terms.

- **15 features** (`position_only`), goal-relative coordinates via the shared `_geometry` helper
- Domain filter: alive-ball, **wide-area**; base rate 4.2% positive
- Fit on IDSSE + SkillCorner, with 98 matches that cannot be redistributed

## Which variant should I use?

| Variant | Corpus | Where it lives | Use it? |
|---|---|---|---|
| `position_only` | IDSSE + SkillCorner, 115 matches | **bundled in the wheel**, and as `sc_extended_position_only` in **this repo** | **Default** for velocity-less frames |
| `default` | the same 115 matches, with speed | **bundled in the wheel**, and as `sc_extended` in `silly-kicks/xcross-attempt-v1` | **Default** for frames with speed |

## What is published

Only learned parameters — **no raw provider tracking data**. `metrics.json` holds the sha256 of the list of matches and says
`restricted` under `reproducibility`.

## Held-out CV (5 folds, out-of-fold)

| Metric | Value | Baseline |
|---|---|---|
| PR-AUC | 0.1206 (± 0.0139) | base rate 0.0419 |
| Brier | 0.0385 | base-rate Brier 0.0401 |
| Log loss | 0.1557 | 0.1738 (the rate of the training folds) |

All ten acceptance gates pass. The Brier skill is +0.044 on SkillCorner and +0.012 on IDSSE, which has 7 matches. Estimates
are **CV, not the shipped fit**. Dropping velocity costs little here (PR-AUC 0.125 → 0.121).

**Do not compare the PR-AUC with the 0.133 of the last fit** (4.140.0). Its rows had other labels: since 4.144.0 one
geometric rule says what a cross is (ADR-133), and the positive rate went from 5.0% to 4.2%. On the rows of this fit the last
file of this repo has a PR-AUC of 0.036, which is no better than the base rate.

## TF-19 GK-substitution probe

The frozen **GK-substitution probe** (`gk_substitution_probe` in `metrics.json`; 200 frames; ADR-037's
two-prong gate — ratio ≥ 2.0 × the nearest-defender control **and** an absolute floor ≥ 0.01):

| Metric | Value |
|---|---|
| `gk_median_abs_delta` | 0.00215 |
| `nearest_def_median_abs_delta` | 0.00190 |
| ratio (gk / control) | 1.14× — **misses** (needs ≥ 2.0) |
| absolute floor | 0.00215 < 0.01 — **misses** |
| **`tf19_ready`** | **false** |

**The last fit cleared this gate, and this one does not.** Without the GK block the held-out PR-AUC drops by 0.0010, so the
keeper adds little here. Do not build a TF-19 consumer on this surface. See ADR-037 for the gate definition.

## Usage

```python
from silly_kicks.tracking import XCrossAttemptModel

model = XCrossAttemptModel.from_variant("position_only")              # recommended, bundled, offline
model = XCrossAttemptModel.from_variant("sc_extended_position_only")  # this repo, downloads from the Hub
```

Requires `pip install silly-kicks[xcross]` and **silly-kicks >= 4.159.0**. These weights learned the score per period
(ADR-138). An older release loads them with a warning and gives them another score. A release that pins this repo
(`silly_kicks._hub_revisions`, ADR-149) reads the commit that it was tested with, so a later upload does not change the
weights of an installed release; `from_hub(revision=...)` reads another commit, branch or tag. Releases up to 4.159.0
read `main`.

## Integrity and load-time guards

`load()` is **fail-closed** on **SHA256SUMS** and the **chirality fingerprint** (ADR-040), plus a
`base_score` guard for xgboost 3.x serialization. The position-only feature contract raises on a
non-finite (NaN-filled) velocity feature — this model expects those columns **absent**, not imputed.

## Limitations

- **Nobody can fit this model again from public matches alone.**
- **The test that a larger model must pass before it takes the place of the public one was not run** (ADR-038, ADR-132). On the
  17 public matches it has a mean Brier of 0.0387, and the small positions-only model 0.0389. The fits had other folds, so
  this describes and does not test (ADR-146).
- **Weaker than the faithful `sc_extended`** by construction (velocity dropped) — use only when frames
  lack velocity.
- `tf19_ready = false` (see the TF-19 section).
- Trained on an owner-tier corpus that is **heavily one-club**; club/style confounding is real and
  unquantified.
- Estimates are cross-validated, not a held-out test of the shipped fit.

## References

See the `NOTICE` file in the silly-kicks repository for full bibliographic citations.

- Cao et al. "Framing Causal Questions in Sports Analytics: A Case Study of Crossing in Soccer."
  arXiv:2505.11841 (2025).
- Decisions: ADR-011 (trained-model lifecycle), ADR-015 (causal-validation port), ADR-038 (corpus +
  visibility), ADR-040 (chirality enforcement), ADR-063 (velocity-less lift), ADR-067 (position-only
  variants + velocity auto-select), ADR-070 (position-only Hub variant), ADR-071 (owner-tier archive), ADR-146 (both bundled
  models are the `sc_extended` arm).

## Model Files

| File | Purpose |
|---|---|
| `model.json` | XGBoost booster (pickle-free) |
| `metadata.json` | features, hyperparameters, chirality fingerprint, provenance |
| `metrics.json` | CV metrics, GK-substitution probe, ablation, permutation importance |
| `SHA256SUMS` | integrity manifest, verified by `load()` |

## More Information

https://github.com/karsten-s-nielsen/silly-kicks

## Wheel sibling (4.159.0)

<!-- generated:hub_note -->In silly-kicks 4.159.0 the wheel's bundled `position_only` was re-fit on the frames and the actions of the bridge (ADR-146, `training_commit=e3216c1`).<!-- /generated:hub_note --> <!-- generated:hub_refit -->This Hub artifact was last re-fit in silly-kicks 4.159.0 (ADR-146, `training_commit=e3216c1`).<!-- /generated:hub_refit --> The wheel bundles the model of this repo, with the same `model.json`. The frames and the actions come from the typed tables
of the bridge, and the score counts the goals of one period and not of the other half (ADR-146).
