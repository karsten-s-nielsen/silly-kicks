---
license: mit
language: en
tags:
  - sports-analytics
  - soccer
  - goalkeeper
  - shot-prediction
  - tracking-data
pipeline_tag: tabular-classification
library_name: silly-kicks
---

# xShotOccurrence v1 (`sc_extended`) &mdash; Shot-Occurrence Propensity from Tracking State

> **Retired in silly-kicks 4.159.0 (ADR-131, ADR-146). Use the bundled `default`.** A new fit of this model is worse than the
> base rate on Sportec (Brier skill -0.086, 7 matches). And this file is no better than the bundled `default` on 98
> SkillCorner matches that it learned from and the bundled model never saw: PR-AUC above the base rate 0.187 against
> 0.207, Brier skill 0.089 against 0.123. It learned from older shot labels, which lowers its Brier skill there. The file stays
> for older releases, which load it by the name `sc_extended`. From 4.159.0 on, only `from_hub` loads it.

> **Read this first.** This repo serves the **`sc_extended`** (owner-tier) variant. It is **NOT
> bundled with the `silly-kicks` wheel** because it is trained on **restricted owner-tier data that
> cannot be redistributed** inside a PyPI package — a **licensing** constraint. Only the learned
> parameters are published here. Use the bundled `default`
> variant instead — see [Which variant should I use?](#which-variant-should-i-use).

## Model Description

`XShotOccurrenceModel` is a deterministic-XGBoost classifier estimating **P(a shot is attempted by
the in-possession team within ~1 s of a tracking frame)** &mdash; the xS surface of the GKDV research
arc (TF-16).

Paper-faithful **27-feature** extractor in goal-relative coordinates via the shared `_geometry`
helper: ball r/θ/z/speed, an `openGoal` goal-mouth obstruction term, GK distance/bearing, and the 5
nearest defenders + 5 nearest attackers.

- Domain filter: alive-ball, **attacking third**
- Feature set: **`faithful`** (velocity-bearing, 27 features)
- Trained on **964,264** rows / **12,884** positives (**1.34%** positive rate)

> **Re-fit 2026-10-18 (ADR-126 + ADR-120).** The prior artifact (`training_commit 1ce63ef`, 18.9% positive
> rate, PR-AUC 0.585) was **defective**: a `type_name`-presence guard was bypassed on the pining full-actions
> table, so the label counted **any** action within 1 s, not just shots (18.9% is ~7× the physical maximum).
> This artifact re-fits on the corrected `type_id` label (1.34%, the honest shot-occurrence base rate) and on
> the corrected floor velocities (ADR-120). The headline PR-AUC drops 0.585 → 0.124 **because the old figure
> measured the wrong label, not a quality regression** — 0.124 is a ~9× lift over the 1.34% base.

## Which variant should I use?

| Variant | Corpus | Where it lives | Use it? |
|---|---|---|---|
| `default` (`public`) | 17 matches &mdash; SkillCorner + IDSSE, redistributable | **bundled in the wheel** | **Default choice** &mdash; offline, fully reproducible, no restricted data |
| `sc_extended` | **115 matches** &mdash; 7 IDSSE + 108 SkillCorner (incl. **98 owner-tier**) | **this repo** (HF-only) | No, retired |
| `sc_extended_position_only` | same 115-match corpus, **velocity features dropped** (26-feature) | **separate repo** `silly-kicks/xshot-occurrence-position-only-v1` (HF-only) | No, retired. Use the bundled `position_only` for **velocity-less** frames (StatsBomb-360 freeze frames) |

## Why this variant is HF-only

`sc_extended` is HF-only for **licensing**, not quality: it is trained on **restricted owner-tier
SkillCorner data** that cannot be redistributed inside the PyPI wheel (ADR-038). Only learned
parameters are published here &mdash; **no raw provider tracking data** (only split thresholds, feature indices and leaf values are stored — no per-sample training data).

This artifact was produced by a **two-provider (IDSSE + SkillCorner) single-candidate** run: the
corpus **is** the owner-tier `sc_extended` tier, so there is no paired comparison against `public`
(that comparison governs the *wheel bundle* selection, not this archive; ADR-071). The bundled
`default`/`public` model remains the reproducible offline choice.

## Held-out CV (5 folds, out-of-fold)

| Metric | Value | Baseline |
|---|---|---|
| PR-AUC | 0.1242 (± 0.0033) | base rate 0.0134 |
| Brier | 0.01232 | base-rate Brier 0.01318 |
| Log loss | 0.0541 | &mdash; |

All four acceptance gates pass (`enough_usable_folds`, `pr_auc_gt_base_rate`,
`brier_lt_base_rate_brier`, `log_loss_lt_uniform`). Estimates are **CV, not the shipped fit**.
`training_commit`: `4095251`.

## TF-19 status: the shot arm has never been measured

Unlike its xCross sibling, this model carries **no GK-substitution probe** in `metrics.json`. That is
**blocked, not missing**: `xs_substitution_probe` consumes ghost-substituted targets from the GKDV
engine, and the registered xS probe has not been run against this arm. **A TF-19 spec must not assume
the shot arm is healthy** — it is *unmeasured*, not validated.

## Usage

```python
from silly_kicks.tracking import XShotOccurrenceModel

model = XShotOccurrenceModel.from_variant("default")       # recommended, bundled, offline
model = XShotOccurrenceModel.from_hub("silly-kicks/xshot-occurrence-v1")   # this repo, downloads from the Hub
```

Requires `pip install silly-kicks[xshot]` and **silly-kicks >= 4.74.0** (the `sc_extended_position_only`
sibling repo requires **>= 4.94.0**, which introduced its variant key — ADR-070).

> **The `>= 4.74.0` floor is a hard requirement.** These weights are on the corrected goal-relative
> transform (`geometry_version: goal-relative-2`); ADR-051 found the previous transform was **chiral**
> (an x-only mirror at one goal end, identity at the other), so one physical scene scored differently
> depending which end the attacking team attacked. `load()`'s feature-contract prong is **fail-closed**,
> so an older silly-kicks refuses these weights with `IntegrityError` rather than serve them against the
> geometry they were not fit on. The library pins no commit of this retired repo (ADR-149), so
> `from_hub()` reads `main`; `from_hub(revision=...)` reads a commit of this repo's git history by its SHA.

## Integrity and load-time guards

`load()` is **fail-closed** on two independent checks: (1) **SHA256SUMS** verified before anything is
parsed; (2) **chirality fingerprint** (ADR-040) — the model re-runs its own outputs on a fixed
y-asymmetric probe frame and compares to the recorded fingerprint, raising on a mismatch **and on a
missing one**. A `base_score` guard handles the xgboost 3.x bracketed-string serialization that 2.x
silently drops to `0.5`.

## Limitations

- **Not the bundled model** (restricted corpus). This is a redistribution limit, not a performance one.
- **No GK measurement exists for this arm at all** — see the TF-19 section.
- Trained on **115 matches, heavily one-club** — the 98 owner-tier additions are a single club, so
  club/style confounding is real and unquantified here.
- SkillCorner keepers are detected in only **~19.6%** of frames (~80% interpolated), which is why GKDV
  *measurement* is registered to Gradient Sports frames only (ADR-038 §5).
- Estimates are cross-validated, not a held-out test of the shipped fit.

## References

See the `NOTICE` file in the silly-kicks repository for full bibliographic citations.

- Attribution: arXiv:2512.00203.
- Decisions: ADR-011 (trained-model lifecycle), ADR-037 (TF-19 re-gate), ADR-038 (corpus + visibility),
  ADR-040 (chirality enforcement), ADR-070 (position-only Hub variant), ADR-071 (owner-tier archive).

## Model Files

| File | Purpose |
|---|---|
| `model.json` | XGBoost booster (pickle-free) |
| `metadata.json` | features, hyperparameters, chirality fingerprint, provenance |
| `metrics.json` | CV metrics and acceptance record |
| `SHA256SUMS` | integrity manifest, verified by `load()` |

## More Information

https://github.com/karsten-s-nielsen/silly-kicks

## Wheel sibling (4.159.0)

<!-- generated:hub_note -->In silly-kicks 4.159.0 the wheel's bundled `default` was re-fit on the frames and the actions of the bridge (ADR-146, `training_commit=e3216c1`).<!-- /generated:hub_note --> <!-- generated:hub_refit -->This Hub artifact was last re-fit in silly-kicks 4.140.0 (ADR-128, `training_commit=a1a3b52`).<!-- /generated:hub_refit --> On matches that it did not see, the new bundled `default` has less Brier skill on Sportec (0.015 against 0.028 for the recipe of 4.158.0) and more on SkillCorner (0.109 against 0.062; ADR-146). A new fit of this model for 4.159.0 stopped at its gate, because on Sportec it is worse than the base rate (Brier skill -0.086, 7 matches). So this model is retired (ADR-146). This Hub owner-tier `sc_extended` artifact is re-fit in silly-kicks 4.140.0 (ADR-128 launch 7) with the `type_id` label fix (18.9% → 1.34% positive rate; 4.138.0) and the TF-65 / ADR-120 floor-velocity correction (4.134.0, first applied to this artifact at 4.138.0). The re-fit weights are pushed by the ADR-088 model-publish step; that re-publish is the point at which the Hub artifact state changes.
