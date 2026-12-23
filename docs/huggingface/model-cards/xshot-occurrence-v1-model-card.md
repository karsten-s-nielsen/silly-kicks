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

> **Back in silly-kicks 4.160.0 (ADR-146).** `from_variant("sc_extended")` loads this repo again. 4.159.0 retired the model,
> because its fit of that release was worse than the base rate on Sportec. The fit of 4.160.0 passes each gate.
>
> **Exploratory test of the file of this repo**, against the bundled `default` of 4.160.0, on 100 SkillCorner matches. They are
> a random draw from 779 matches that neither model learned from and that do not have the one club of the earlier test.
> Brier skill 0.212 against 0.164, difference +0.047 (95% range +0.040 to +0.054). On the 71 of them where this model saw neither
> team in its SkillCorner training matches, the difference is +0.047 (+0.038 to +0.056). Limits: SkillCorner alone; the test does not say
> whether the number or the choice of the training matches makes the difference. Record, off-repo with the author: `xs100.json`
> `244bd913d7c12028`, plan `674e5ea6d63ea266`, script `0923a79c96932865`.
>
> **An earlier exploratory test** on 98 SkillCorner matches gave +0.054 (+0.047 to +0.061), but those matches are all of one club,
> and this model had learned from other matches of that club. On 7 DFL matches: 0.192 against 0.175, difference +0.017 (+0.002 to +0.032).
> Limits: this model is scored there by its five held-out fits, not by the file of this repo; 7 DFL matches are few. Two
> checks of that test's own script failed first and were corrected before a score was read. Record, off-repo with the author:
> `xs98.json` `636a0be2b0ac9c3f`, plan `60326dd1190fa6d1`, script `883d4ae87d846cbd`. No test says why the earlier fit failed.
>
> **The file of before.** A silly-kicks of 4.158.0 or older that names this variant reads the newest commit of this repo, so
> it gets this file. That load is not tested. The file of 4.140.0 is commit `cadd963b759eb70f551bdac27b2af93ba40a66c3`:
> `snapshot_download("silly-kicks/xshot-occurrence-v1", revision=...)` of `huggingface_hub`, then `XShotOccurrenceModel.load(folder)`.

> **Read this first.** This repo serves the **`sc_extended`** (owner-tier) variant. It is **NOT
> bundled with the `silly-kicks` wheel** because it is trained on **restricted owner-tier data that
> cannot be redistributed** inside a PyPI package — a **licensing** constraint. Only the learned
> parameters are published here. The bundled `default` needs no download and no
> restricted data — see [Which variant should I use?](#which-variant-should-i-use).

## Model Description

`XShotOccurrenceModel` is a deterministic-XGBoost classifier estimating **P(a shot is attempted by
the in-possession team within ~1 s of a tracking frame)** &mdash; the xS surface of the GKDV research
arc (TF-16).

Paper-faithful **27-feature** extractor in goal-relative coordinates via the shared `_geometry`
helper: ball r/θ/z/speed, an `openGoal` goal-mouth obstruction term, GK distance/bearing, and the 5
nearest defenders + 5 nearest attackers.

- Domain filter: alive-ball, **attacking third**
- Feature set: **`faithful`** (velocity-bearing, 27 features)
- Trained on **711,265** rows / **19,765** positives (**2.78%** positive rate)

> **The files before this one.** Do not compare their PR-AUC with the one of this file: each learned from other labels.
> The first file (`training_commit 1ce63ef`, positive rate 18.9%, PR-AUC 0.585) was **defective**: its label counted **any**
> action within 1 s, not only shots (ADR-126). The files of 4.138.0 and 4.140.0 had the corrected label (1.34%, PR-AUC 0.124).
> In this file the shots of the 7 DFL matches have the time of the tracking (ADR-147), and the frames and actions come from
> the bridge (ADR-148).

## Which variant should I use?

| Variant | Corpus | Where it lives | Use it? |
|---|---|---|---|
| `default` (`public`) | 17 matches &mdash; SkillCorner + IDSSE, redistributable | **bundled in the wheel** | **Default choice** &mdash; offline, fully reproducible, no restricted data |
| `sc_extended` | **115 matches** &mdash; 7 IDSSE + 108 SkillCorner (incl. **98 owner-tier**) | **this repo** (HF-only) | Yes, where a download is possible; it had the higher Brier skill in the test above |
| `sc_extended_position_only` | same 115-match corpus, **velocity features dropped** (26-feature) | **separate repo** `silly-kicks/xshot-occurrence-position-only-v1` (HF-only) | For **velocity-less** frames (StatsBomb-360 freeze frames); the bundled `position_only` needs no download |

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
| PR-AUC | 0.3303 (± 0.0090) | positive rate 0.0278 |
| Brier | 0.0216 | base-rate Brier 0.0270 |
| Brier skill | +0.201 | 0 |

All ten acceptance gates pass (ADR-131, ADR-132). Estimates are **CV, not the shipped fit**. The numbers of the fit of
4.140.0 (PR-AUC 0.124 at a positive rate of 0.0134) are of other labels and other rows.

## TF-19 status: the shot arm has never been measured

Unlike its xCross sibling, this model carries **no GK-substitution probe** in `metrics.json`. That is
**blocked, not missing**: `xs_substitution_probe` consumes ghost-substituted targets from the GKDV
engine, and the registered xS probe has not been run against this arm. **A TF-19 spec must not assume
the shot arm is healthy** — it is *unmeasured*, not validated.

## Usage

```python
from silly_kicks.tracking import XShotOccurrenceModel

model = XShotOccurrenceModel.from_variant("default")       # the default choice, bundled, offline
model = XShotOccurrenceModel.from_variant("sc_extended")   # this repo, downloads from the Hub
```

Requires `pip install silly-kicks[xshot]` and **silly-kicks >= 4.74.0**, and not 4.159.0, which refuses the name (the `sc_extended_position_only`
sibling repo requires **>= 4.94.0**, which introduced its variant key — ADR-070).

> **The `>= 4.74.0` floor is a hard requirement.** These weights are on the corrected goal-relative
> transform (`geometry_version: goal-relative-2`); ADR-051 found the previous transform was **chiral**
> (an x-only mirror at one goal end, identity at the other), so one physical scene scored differently
> depending which end the attacking team attacked. `load()`'s feature-contract prong is **fail-closed**,
> so an older silly-kicks refuses these weights with `IntegrityError` rather than serve them against the
> geometry they were not fit on. A release reads the commit of this repo that it was tested with (ADR-149);
> `from_hub(revision=...)` reads another commit by its SHA.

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
- The estimates under "Held-out CV" are cross-validated, not a held-out test of the shipped fit. Only the exploratory test on 100
  matches at the top of this card scores the shipped file on matches that it did not learn from.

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

## Wheel sibling (4.160.0)

<!-- generated:hub_note -->In silly-kicks 4.160.0 the wheel's bundled `default` was re-fit on the repaired frames and actions of the bridge (ADR-147, ADR-148, `training_commit=244e1ba`).<!-- /generated:hub_note --> <!-- generated:hub_refit -->This Hub artifact was last re-fit in silly-kicks 4.160.0 (ADR-148, `training_commit=244e1ba`).<!-- /generated:hub_refit --> The two models are
different fits: this one learned from 115 matches, and the bundled one from 17.

**Build the inputs as the fit did.** Read the match with silly-kicks 4.160.0 or later. Take the frames from
`on_pitch_view(to_frames(tables), tables)`, and the DFL actions from `to_actions(tables, frames)`. 4.159.0 builds other
inputs: it keeps the players who are not on the pitch, it keeps the positions that the Gradient Sports feed only copied, and
its DFL action times come from the event clock. On 48 matches, 20 % of the 54,680 served rows have such an
input: 99 % for DFL, 77 % for Gradient Sports and none for SkillCorner. On the inputs of 4.159.0, the step from
the file of 4.140.0 to this one moves the served value by 0.0011 (median), 0.0171 (95th percentile) and 0.6739 (largest).
The mean probability goes from 0.0058 to 0.0073; the held-out Brier score of this model is 0.0216 (lower is
better; the average rate alone gives 0.0270). No limit was set for
this step, so it is a fact and not a verdict. The file of 4.140.0 also learned from other labels and other rows. Of the rows,
757 move by more than 0.1, and 700 of these go up. On the 699 rows with a shot within 1 second the mean goes from 0.106 to 0.200,
and on all others from 0.0045 to 0.0048. Some of these matches are in the training data, so this is no held-out score. The cause
of the large steps is not measured.

**The data.** The training data set is `xshot115` (115 matches, revision `eba11bb`). It is private, and only the learned
parameters are published.
