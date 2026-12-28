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
> because its fit of that release was worse than the base rate on Sportec. The fits of 4.160.0 and 4.164.0 pass each gate.
>
> **Exploratory test of the file of 4.160.0** (commit `660e4435` of this repo). The file of this repo now was not
> scored there. It learned from the same 115 matches as that file, and from none of the 100 test matches.
> The test is against the bundled `position_only` of 4.160.0, on 100 SkillCorner matches. They are a random draw
> from 779 matches that neither model learned from and that do not have the one club of the earlier test.
> Brier skill 0.196 against 0.153, difference +0.043 (95% range +0.035 to +0.051). On the 71 of them where that model saw neither
> team in its SkillCorner training matches, the difference is +0.041 (+0.031 to +0.049). Limits: SkillCorner alone; the test does not say
> whether the number or the choice of the training matches makes the difference. Record, off-repo with the author: `xs100.json`
> `244bd913d7c12028`, plan `674e5ea6d63ea266`, script `0923a79c96932865`.
>
> **An earlier exploratory test** on 98 SkillCorner matches gave +0.055 (+0.047 to +0.063), but those matches are all of one club,
> and the model of 4.160.0 had learned from other matches of that club. On 7 DFL matches: 0.181 against 0.168, difference +0.013 (+0.002 to +0.026).
> Limits: that model is scored there by its five held-out fits, not by its file; 7 DFL matches are few. Two
> checks of that test's own script failed first and were corrected before a score was read. Record, off-repo with the author:
> `xs98.json` `636a0be2b0ac9c3f`, plan `60326dd1190fa6d1`, script `883d4ae87d846cbd`. No test says why the earlier fit failed.
>
> **The files of before.** A silly-kicks of 4.158.0 or older that names this variant reads the newest commit of this repo, so
> it gets this file. 4.158.0 loads it; an older release is not tested. The file of 4.160.0 to 4.163.0 is commit
> `660e4435c2de18d4e94f498cfb939fe27599d98f`, and the file of 4.140.0 is commit `7aa47a1b4e02d95b44f1fe2cd08adf1f014dc0e7`:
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
- Trained on **711,059** rows / **19,773** positives (**2.78%** positive rate) — same owner-tier corpus
  as the faithful `sc_extended` variant

> **The files before this one.** Do not compare the PR-AUC of a file up to 4.140.0 with the one of this file: those
> files learned from other labels.
> The first file (`1ce63ef`, positive rate 18.9%, PR-AUC 0.528) was defective: its label counted any action as a shot
> (ADR-126). The files of 4.138.0 and 4.140.0 had the corrected label (1.34%, PR-AUC 0.115). Since 4.160.0 the shots
> of the 7 DFL matches have the time of the tracking (ADR-147), and the frames and actions come from the bridge (ADR-148).
> The file of 4.160.0 learned from 711,265 rows. 206 of them are gone, because a SkillCorner shot with no time can lie
> in their second (ADR-141). 8 more rows are positive, because a DFL penalty and a direct free kick at goal are shots now
> (ADR-137).

## When to use this vs the bundled `position_only`

| Variant | Corpus | Where it lives | Use it? |
|---|---|---|---|
| `position_only` (bundled) | public corpus | **bundled in the wheel** | **Default** for velocity-less frames |
| `sc_extended_position_only` | **115 matches** — 7 IDSSE + 108 SkillCorner (incl. **98 owner-tier**) | **this repo** (HF-only) | Yes, where a download is possible; the file of 4.160.0 had the higher Brier skill in the test above |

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
| PR-AUC | 0.3204 (± 0.0129) | positive rate 0.0278 |
| Brier | 0.0219 | base-rate Brier 0.0270 |
| Brier skill | +0.190 | 0 |

All ten acceptance gates pass (ADR-131, ADR-132). Estimates are **CV, not the shipped fit**. The fit of 4.160.0 had a PR-AUC of
0.3100 (± 0.0062) and a Brier skill of +0.186. The gain in PR-AUC is smaller than the spread between the folds of this fit (0.0129).

As expected, dropping
velocity costs some discrimination vs the faithful model (PR-AUC 0.343 → 0.320) — the trade is that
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

- **Positions that the provider estimated.** Keeper: read as the provider gives it, estimate or not. Outfield players: read as the provider gives it, estimate or not. Ball: read as the provider gives it, estimate or not.
- **Not the bundled model** (restricted corpus). Redistribution limit, not a performance one.
- **Weaker than the faithful `sc_extended`** by construction (velocity dropped) — use only when frames
  lack velocity.
- No GK measurement exists for the xS arm (the TF-19 xS probe is blocked; unmeasured, not validated).
- Trained on **115 matches, heavily one-club**; club/style confounding is real and unquantified.
- The estimates under "Held-out CV" are cross-validated, not a held-out test of the shipped fit. The exploratory test on 100
  matches at the top of this card scores the file of 4.160.0 on matches that it did not learn from. The file of this repo was
  not scored there.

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

## Wheel sibling (4.164.0)

<!-- generated:hub_note -->In silly-kicks 4.164.0 the wheel's bundled `position_only` was re-fit with the rule for an action with no time (ADR-137, ADR-141, `training_commit=e3bc4ea`).<!-- /generated:hub_note --> <!-- generated:hub_refit -->This Hub artifact was last re-fit in silly-kicks 4.164.0 (ADR-141, `training_commit=e3bc4ea`).<!-- /generated:hub_refit --> The two models are
different fits: this one learned from 115 matches, and the bundled one from 17.

**Build the inputs as the fit did.** Read the match with silly-kicks 4.160.0 or later, and take the frames from
`on_pitch_view(to_frames(tables), tables)`. The features read the frames alone, and 4.160.0 to 4.164.0 build the same
frames. 4.159.0 and older build others: they keep the players who are not on the pitch, and the positions that the
Gradient Sports feed only copied.

**How far a served probability moves (exploratory).** On 47 matches (10 Gradient Sports, 7 DFL, 30 SkillCorner), with
the inputs that 4.164.0 builds, the step from the file of 4.160.0 to this one moves the probability of a shot by less
than 0.0001 (median), 0.0029 (95th percentile) and 0.2046 (largest). The mean goes from 0.0071 to 0.0071. The count
reads 26,373 served frames, the first of each 5 seconds. The held-out Brier score of this model is 0.0219 (lower is
better; the average rate alone gives 0.0270). Some of the matches are in the training data, so this is no held-out
score. No limit was set for this step, so it is a fact and not a verdict.

**The data.** The training data set is `xshot115` (115 matches, revision `6b8a5b1`). It is private, and only the learned
parameters are published.
