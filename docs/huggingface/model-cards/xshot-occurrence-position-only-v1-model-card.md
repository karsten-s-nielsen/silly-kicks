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

# xShotOccurrence v1 (`sc_extended_position_only`) &mdash; Shot Propensity for Velocity-less Frames

> **Retired in silly-kicks 4.159.0 (ADR-131, ADR-146). Use the bundled `position_only`.** A new fit of this model is worse than the
> base rate on Sportec (Brier skill -0.068, 7 matches). And this file is no better than the bundled `position_only` on 98
> SkillCorner matches that it learned from and the bundled model never saw: PR-AUC above the base rate 0.199 against
> 0.198, Brier skill 0.090 against 0.115. It learned from older shot labels, which lowers its Brier skill there. The file stays
> for older releases, which load it by the name `sc_extended_position_only`. From 4.159.0 on, only `from_hub` loads it.

> **Read this first.** This repo serves the **`sc_extended_position_only`** (owner-tier,
> **position-only**) variant — the owner-tier xShot model with **velocity features dropped**, for
> scoring **velocity-less** snapshots such as StatsBomb-360 freeze-frames. It is **NOT bundled** with
> the wheel (restricted owner-tier training data — a **licensing** constraint). Use the bundled
> `position_only` variant.

## Model Description

`XShotOccurrenceModel` (position-only) estimates **P(a shot is attempted by the in-possession team
within ~1 s of a tracking frame)** using **position-only** features — the 5 velocity-derived features
are **dropped** (not NaN-filled), so the model scores frames that carry no per-player velocity at all
(e.g. a single freeze-frame).

- **26 features** (`position_only`), goal-relative coordinates via the shared `_geometry` helper
- Domain filter: alive-ball, **attacking third**
- Trained on **964,264** rows / **12,884** positives (**1.34%** positive rate) — same owner-tier corpus
  as the faithful `sc_extended` variant

> **Re-fit 2026-10-18 (ADR-126 + ADR-120).** The prior artifact (`1ce63ef`, 18.9%, PR-AUC 0.528) was
> defective — a bypassed `type_name` guard counted any action as a shot. Re-fit on the corrected `type_id`
> label (1.34%) + corrected velocities; PR-AUC 0.528 → 0.115 because the old number measured the wrong label.

## When to use this vs the bundled `position_only`

| Variant | Corpus | Where it lives | Use it? |
|---|---|---|---|
| `position_only` (bundled) | public corpus | **bundled in the wheel** | **Default** for velocity-less frames |
| `sc_extended_position_only` | **115 matches** — 7 IDSSE + 108 SkillCorner (incl. **98 owner-tier**) | **this repo** (HF-only) | No, retired |

Use a position-only model when your frames genuinely lack velocity. For velocity-bearing tracking, prefer the bundled
`default` model — velocity features carry real signal.

## Why this variant is HF-only

HF-only for **licensing**, not quality: trained on **restricted owner-tier SkillCorner data** that
cannot be redistributed in the wheel (ADR-038). Only learned parameters are published — **no raw
provider tracking data**. Produced by a two-provider (IDSSE + SkillCorner) single-candidate run; the corpus **is** the
owner-tier tier. `training_commit`: `4095251`.

## Held-out CV (5 folds, out-of-fold)

| Metric | Value | Baseline |
|---|---|---|
| PR-AUC | 0.1146 (± 0.0063) | base rate 0.0134 |
| Brier | 0.01240 | base-rate Brier 0.01318 |
| Log loss | 0.0555 | &mdash; |

All four acceptance gates pass. Estimates are **CV, not the shipped fit**. As expected, dropping
velocity costs some discrimination vs the faithful model (PR-AUC 0.124 → 0.115) — the trade is that
this model *runs at all* on velocity-less frames.

## Usage

```python
from silly_kicks.tracking import XShotOccurrenceModel

model = XShotOccurrenceModel.from_hub("silly-kicks/xshot-occurrence-position-only-v1")  # this repo, Hub download
```

Requires `pip install silly-kicks[xshot]` and **silly-kicks >= 4.94.0** (the release that introduced
this variant key — ADR-070). The `>= 4.74.0` geometry floor (`goal-relative-2`) also applies; `load()`
is fail-closed on the feature contract + chirality fingerprint (ADR-040). The library pins no commit
of this retired repo (ADR-149), so `from_hub()` reads `main`; `from_hub(revision=...)` reads a commit by its SHA.

## Integrity and load-time guards

`load()` is **fail-closed** on **SHA256SUMS** and the **chirality fingerprint** (ADR-040), plus a
`base_score` guard for xgboost 3.x serialization. The position-only feature contract raises on a
non-finite (NaN-filled) velocity feature — this model expects those columns **absent**, not imputed.

## Limitations

- **Not the bundled model** (restricted corpus). Redistribution limit, not a performance one.
- **Weaker than the faithful `sc_extended`** by construction (velocity dropped) — use only when frames
  lack velocity.
- No GK measurement exists for the xS arm (the TF-19 xS probe is blocked; unmeasured, not validated).
- Trained on **115 matches, heavily one-club**; club/style confounding is real and unquantified.
- Estimates are cross-validated, not a held-out test of the shipped fit.

## References

See the `NOTICE` file in the silly-kicks repository for full bibliographic citations.

- Attribution: arXiv:2512.00203.
- Decisions: ADR-011 (trained-model lifecycle), ADR-038 (corpus + visibility), ADR-040 (chirality
  enforcement), ADR-063 (velocity-less lift), ADR-067 (position-only variants + velocity auto-select),
  ADR-070 (position-only Hub variant), ADR-071 (owner-tier archive).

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

<!-- generated:hub_note -->In silly-kicks 4.159.0 the wheel's bundled `position_only` was re-fit on the frames and the actions of the bridge (ADR-146, `training_commit=e3216c1`).<!-- /generated:hub_note --> <!-- generated:hub_refit -->This Hub artifact was last re-fit in silly-kicks 4.140.0 (ADR-128, `training_commit=a1a3b52`).<!-- /generated:hub_refit --> On matches that it did not see, the new bundled `position_only` has less Brier skill on Sportec (0.021 against 0.029 for the recipe of 4.158.0) and more on SkillCorner (0.107 against 0.059; ADR-146). A new fit of this model for 4.159.0 stopped at its gate, because on Sportec it is worse than the base rate (Brier skill -0.068, 7 matches). So this model is retired (ADR-146). This Hub owner-tier `sc_extended_position_only` artifact is re-fit in silly-kicks 4.140.0 (ADR-128 launch 7) with the `type_id` label fix (18.9% → 1.34% positive rate; 4.138.0) and the ADR-120 floor-velocity correction (4.134.0, first applied to this artifact at 4.138.0). The re-fit weights are pushed by the ADR-088 model-publish step; that re-publish is the point at which the Hub artifact state changes.
