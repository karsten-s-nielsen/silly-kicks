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

> **Back in silly-kicks 4.160.0 (ADR-146).** `from_variant("sc_extended_position_only")` loads this repo again. 4.159.0 retired the model,
> because its fit of that release was worse than the base rate on Sportec. The fit of 4.160.0 passes each gate.
>
> **Exploratory test of the file of this repo**, against the bundled `position_only` of 4.160.0, on 100 SkillCorner matches. They are
> a random draw from 779 matches that neither model learned from and that do not have the one club of the earlier test.
> Brier skill 0.196 against 0.153, difference +0.043 (95% range +0.035 to +0.051). On the 71 of them where this model saw neither
> team in its SkillCorner training matches, the difference is +0.041 (+0.031 to +0.049). Limits: SkillCorner alone; the test does not say
> whether the number or the choice of the training matches makes the difference. Record, off-repo with the author: `xs100.json`
> `244bd913d7c12028`, plan `674e5ea6d63ea266`, script `0923a79c96932865`.
>
> **An earlier exploratory test** on 98 SkillCorner matches gave +0.055 (+0.047 to +0.063), but those matches are all of one club,
> and this model had learned from other matches of that club. On 7 DFL matches: 0.181 against 0.168, difference +0.013 (+0.002 to +0.026).
> Limits: this model is scored there by its five held-out fits, not by the file of this repo; 7 DFL matches are few. Two
> checks of that test's own script failed first and were corrected before a score was read. Record, off-repo with the author:
> `xs98.json` `636a0be2b0ac9c3f`, plan `60326dd1190fa6d1`, script `883d4ae87d846cbd`. No test says why the earlier fit failed.
>
> **The file of before.** A silly-kicks of 4.158.0 or older that names this variant reads the newest commit of this repo, so
> it gets this file. That load is not tested. The file of 4.140.0 is commit `7aa47a1b4e02d95b44f1fe2cd08adf1f014dc0e7`:
> `snapshot_download("silly-kicks/xshot-occurrence-position-only-v1", revision=...)` of `huggingface_hub`, then `XShotOccurrenceModel.load(folder)`.

> **Read this first.** This repo serves the **`sc_extended_position_only`** (owner-tier,
> **position-only**) variant — the owner-tier xShot model with **velocity features dropped**, for
> scoring **velocity-less** snapshots such as StatsBomb-360 freeze-frames. It is **NOT bundled** with
> the wheel (restricted owner-tier training data — a **licensing** constraint). The bundled
> `position_only` needs no download and no restricted data.

## Model Description

`XShotOccurrenceModel` (position-only) estimates **P(a shot is attempted by the in-possession team
within ~1 s of a tracking frame)** using **position-only** features — the 5 velocity-derived features
are **dropped** (not NaN-filled), so the model scores frames that carry no per-player velocity at all
(e.g. a single freeze-frame).

- **26 features** (`position_only`), goal-relative coordinates via the shared `_geometry` helper
- Domain filter: alive-ball, **attacking third**
- Trained on **711,265** rows / **19,765** positives (**2.78%** positive rate) — same owner-tier corpus
  as the faithful `sc_extended` variant

> **The files before this one.** Do not compare their PR-AUC with the one of this file: each learned from other labels.
> The first file (`1ce63ef`, positive rate 18.9%, PR-AUC 0.528) was defective: its label counted any action as a shot
> (ADR-126). The files of 4.138.0 and 4.140.0 had the corrected label (1.34%, PR-AUC 0.115). In this file the shots of the
> 7 DFL matches have the time of the tracking (ADR-147), and the frames and actions come from the bridge (ADR-148).

## When to use this vs the bundled `position_only`

| Variant | Corpus | Where it lives | Use it? |
|---|---|---|---|
| `position_only` (bundled) | public corpus | **bundled in the wheel** | **Default** for velocity-less frames |
| `sc_extended_position_only` | **115 matches** — 7 IDSSE + 108 SkillCorner (incl. **98 owner-tier**) | **this repo** (HF-only) | Yes, where a download is possible; it had the higher Brier skill in the test above |

Use a position-only model when your frames genuinely lack velocity. For velocity-bearing tracking, prefer the bundled
`default` model — velocity features carry real signal.

## Why this variant is HF-only

HF-only for **licensing**, not quality: trained on **restricted owner-tier SkillCorner data** that
cannot be redistributed in the wheel (ADR-038). Only learned parameters are published — **no raw
provider tracking data**. Produced by a two-provider (IDSSE + SkillCorner) single-candidate run; the corpus **is** the
owner-tier tier. The `training_commit` is in `metadata.json`.

## Held-out CV (5 folds, out-of-fold)

| Metric | Value | Baseline |
|---|---|---|
| PR-AUC | 0.3100 (± 0.0062) | positive rate 0.0278 |
| Brier | 0.0220 | base-rate Brier 0.0270 |
| Brier skill | +0.186 | 0 |

All ten acceptance gates pass (ADR-131, ADR-132). Estimates are **CV, not the shipped fit**. As expected, dropping
velocity costs some discrimination vs the faithful model (PR-AUC 0.330 → 0.310) — the trade is that
this model *runs at all* on velocity-less frames.

## Usage

```python
from silly_kicks.tracking import XShotOccurrenceModel

model = XShotOccurrenceModel.from_variant("sc_extended_position_only")  # this repo, Hub download
```

Requires `pip install silly-kicks[xshot]` and **silly-kicks >= 4.94.0** (the release that introduced
this variant key — ADR-070), and not 4.159.0, which refuses the name. The `>= 4.74.0` geometry floor (`goal-relative-2`) also applies; `load()`
is fail-closed on the feature contract + chirality fingerprint (ADR-040). A release reads the
commit of this repo that it was tested with (ADR-149); `from_hub(revision=...)` reads another commit by its SHA.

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
- The estimates under "Held-out CV" are cross-validated, not a held-out test of the shipped fit. Only the exploratory test on 100
  matches at the top of this card scores the shipped file on matches that it did not learn from.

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

## Wheel sibling (4.160.0)

<!-- generated:hub_note -->In silly-kicks 4.160.0 the wheel's bundled `position_only` was re-fit on the repaired frames and actions of the bridge (ADR-147, ADR-148, `training_commit=244e1ba`).<!-- /generated:hub_note --> <!-- generated:hub_refit -->This Hub artifact was last re-fit in silly-kicks 4.160.0 (ADR-148, `training_commit=244e1ba`).<!-- /generated:hub_refit --> The two models are
different fits: this one learned from 115 matches, and the bundled one from 17.

**Build the inputs as the fit did.** Read the match with silly-kicks 4.160.0 or later. Take the frames from
`on_pitch_view(to_frames(tables), tables)`, and the DFL actions from `to_actions(tables, frames)`. 4.159.0 builds other
inputs: it keeps the players who are not on the pitch, it keeps the positions that the Gradient Sports feed only copied, and
its DFL action times come from the event clock. On 48 matches, 20 % of the 54,691 served rows have such an
input: 99 % for DFL, 77 % for Gradient Sports and none for SkillCorner. On the inputs of 4.159.0, the step from
the file of 4.140.0 to this one moves the served value by 0.0007 (median), 0.0158 (95th percentile) and 0.6534 (largest).
The mean probability goes from 0.0046 to 0.0073; the held-out Brier score of this model is 0.0220 (lower is
better; the average rate alone gives 0.0270). No limit was set for
this step, so it is a fact and not a verdict. The file of 4.140.0 also learned from other labels and other rows. Of the rows,
809 move by more than 0.1, and 782 of these go up. On the 699 rows with a shot within 1 second the mean goes from 0.087 to 0.205,
and on all others from 0.0036 to 0.0047. Some of these matches are in the training data, so this is no held-out score. The cause
of the large steps is not measured.

**The data.** The training data set is `xshot115` (115 matches, revision `eba11bb`). It is private, and only the learned
parameters are published.
