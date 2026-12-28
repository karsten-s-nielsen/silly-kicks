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
- Domain filter: alive-ball, **wide-area**; base rate 4.4% positive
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
| PR-AUC | 0.1261 (± 0.0133) | base rate 0.0440 |
| Brier | 0.0403 | base-rate Brier 0.0421 |
| Log loss | 0.1606 | 0.1805 (the rate of the training folds) |

All ten acceptance gates pass. The Brier skill is +0.043 on SkillCorner and +0.045 on IDSSE, which has 7 matches.
Estimates are **CV, not the shipped fit**. Dropping velocity costs little here
(PR-AUC 0.132 → 0.126).

**The fit of 4.160.0 had a PR-AUC of 0.1256 (± 0.0137)** and a Brier skill of +0.044; this one has +0.044. Both learned
from the same 407,058 rows, and the same 17,918 of them are positive. 1,825 rows have another score, because the DFL
score now holds the 3 goals from a penalty (ADR-137). Do not compare either PR-AUC with the 0.121 of 4.159.0: the labels
of the 7 DFL matches changed with 4.160.0 (ADR-147).

## TF-19 GK-substitution probe

The frozen **GK-substitution probe** (`gk_substitution_probe` in `metrics.json`; 200 frames; ADR-037's
two-prong gate — ratio ≥ 2.0 × the nearest-defender control **and** an absolute floor ≥ 0.01):

| Metric | Value |
|---|---|
| `gk_median_abs_delta` | 0.00203 |
| `nearest_def_median_abs_delta` | 0.00254 |
| ratio (gk / control) | 0.80× — **misses** (needs ≥ 2.0) |
| absolute floor | 0.00203 < 0.01 — **misses** |
| **`tf19_ready`** | **false** |

**The fit of 4.140.0 cleared this gate. The fits of 4.159.0, 4.160.0 and 4.164.0 do not.** Without the GK block the held-out PR-AUC
drops by 0.0006, so the keeper adds little here. Do not build a TF-19 consumer on this surface. See ADR-037 for the gate definition.

## Usage

```python
from silly_kicks.tracking import XCrossAttemptModel

model = XCrossAttemptModel.from_variant("position_only")              # recommended, bundled, offline
model = XCrossAttemptModel.from_variant("sc_extended_position_only")  # this repo, downloads from the Hub
```

Requires `pip install silly-kicks[xcross]` and **silly-kicks >= 4.164.0**, which builds the inputs of this fit (see the end
of this page). These weights learned the score per period (ADR-138). A release before 4.159.0 loads them with a warning and
gives them another score. A release that pins this repo
(`silly_kicks._hub_revisions`, ADR-149) reads the commit that it was tested with, so a later upload does not change the
weights of an installed release; `from_hub(revision=...)` reads another commit, branch or tag. Releases up to 4.159.0
read `main`.

## Integrity and load-time guards

`load()` is **fail-closed** on **SHA256SUMS** and the **chirality fingerprint** (ADR-040), plus a
`base_score` guard for xgboost 3.x serialization. The position-only feature contract raises on a
non-finite (NaN-filled) velocity feature — this model expects those columns **absent**, not imputed.

## Limitations

- **Positions that the provider estimated.** Keeper: read as the provider gives it, estimate or not. Outfield players: read as the provider gives it, estimate or not. Ball: read as the provider gives it, estimate or not.
- **Nobody can fit this model again from public matches alone.**
- **The test that a larger model must pass before it takes the place of the public one was not run** (ADR-038, ADR-132). On the
  17 public matches the fit of 4.159.0 had a mean Brier of 0.0387, and the small positions-only model 0.0389. The fits had
  other folds, so this describes and does not test (ADR-146). The fit of this repo was not scored there.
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

## Wheel sibling (4.164.0)

<!-- generated:hub_note -->In silly-kicks 4.164.0 the wheel's bundled `position_only` was re-fit with the rule for an action with no time (ADR-137, ADR-141, `training_commit=e3bc4ea`).<!-- /generated:hub_note --> <!-- generated:hub_refit -->This Hub artifact was last re-fit in silly-kicks 4.164.0 (ADR-141, `training_commit=e3bc4ea`).<!-- /generated:hub_refit --> The wheel bundles the model of this repo, with the same `model.json`. The frames and the actions come from the typed tables
of the bridge, and the score counts the goals of one period and not of the other half (ADR-146).

**Build the inputs as the fit did.** Read the match with silly-kicks 4.164.0 or later. Take the frames from
`on_pitch_view(to_frames(tables), tables)`, and the actions from `to_actions(tables, frames)`. 4.160.0 to 4.163.0 load
these weights too, but they build the score by other rules. It lacks a goal from a DFL penalty or a DFL direct free kick,
and beside a goal with no time it can be wrong, where 4.164.0 gives no probability. 4.159.0 and older differ more: they
keep the players who are not on the pitch, they keep the positions that the Gradient Sports feed only copied, and their
DFL action times come from the event clock.

**How far a served probability moves (exploratory).** On 47 matches (10 Gradient Sports, 7 DFL, 30 SkillCorner), with
the inputs that 4.164.0 builds, the step from the file of 4.160.0 to this one moves the probability of a cross by 0.0001
(median), 0.0023 (95th percentile) and 0.0464 (largest). The mean goes from 0.0135 to 0.0135. The count reads 26,344
served frames, the first of each 5 seconds. The held-out Brier score of this model is 0.0403 (lower is better; the
average rate alone gives 0.0421). Some of the matches are in the training data, so this is no held-out score. No limit
was set for this step, so it is a fact and not a verdict.

**The data.** The training data set is `xshot115` (115 matches, revision `6b8a5b1`). It is private, and only the learned
parameters are published.
