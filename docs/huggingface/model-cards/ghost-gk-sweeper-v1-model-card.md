---
license: mit
language: en
tags:
  - sports-analytics
  - soccer
  - goalkeeper
  - tracking-data
  - ghosting
  - rest-defense
pipeline_tag: tabular-regression
library_name: silly-kicks
---

# Ghost-GK Sweeper v1 &mdash; Extended-Grid Goalkeeper Positioning (Rest-Defense)

Predicts where a league-average goalkeeper would position themselves, **including the in-possession
high-sweeper regime** that the standard [Ghost-GK v1](https://huggingface.co/silly-kicks/ghost-gk-v1)
model cannot represent. Point-estimate (`ghost_gk_x/y`) served as the exact pickle-free boosted
`HistGradientBoostingRegressor` mean.

Part of the [silly-kicks](https://github.com/karsten-s-nielsen/silly-kicks) soccer analytics library
(TF-60 rest-defense; ADR-083).

## Why a separate model

The bundled Ghost-GK `default`/`full` variants train on a fixed goal-relative box **x &isin; [0, 30] m**
from the defended goal: a keeper who has swept far upfield falls outside it and is dropped as a
"sweeper rush". That is correct for normal in-goal positioning, but it makes the model **hard-saturate
at 30 m** &mdash; it cannot place an *in-possession* keeper who has pushed up to 30&ndash;45 m to blunt
a counter-attack (the rest-defense regime). This `sweeper` variant **lifts the label ceiling to
x_max = 52.5 m** so it represents the high-sweeper regime, for TF-60 rest-defense / TF-19 GKDV
counterfactual arms.

The frozen `default`/`position_only`/`full` variants are **unchanged** &mdash; this is an additive
variant; consumers opt in via `from_variant("sweeper")`.

## Variants

| Variant | Repo | Features | Use |
|---|---|---|---|
| `sweeper` (this repo) | `silly-kicks/ghost-gk-sweeper-v1` | 26 (velocity-bearing) | Continuous tracking (Sportec, SkillCorner, Gradient Sports) |
| `sweeper_position_only` | [`silly-kicks/ghost-gk-sweeper-position-only-v1`](https://huggingface.co/silly-kicks/ghost-gk-sweeper-position-only-v1) | 21 (5 velocity features dropped) | Velocity-less StatsBomb-360 freeze-frames |

## Model description

- **Point estimate only.** `ghost_gk_x/y` serve the exact boosted HGBR mean, reconstructed pickle-free
  (`baseline + &Sigma;_trees leaf_value`; no sklearn at inference). The KDE **density** read-out
  (`predict_density`) is **not supported on this extended grid** and raises &mdash; the density path
  stays on the default 30 m grid (ADR-083). Use `compute_ghost_gk` / `serve_ghost_gk_positions`.
- **Grid:** first-class per-model `GhostGridSpec` &mdash; x &isin; [0, **52.5**] m, y &isin; [18, 50] m,
  0.5 m resolution (105 &times; 64 cells).
- **Parameters-only, pickle-free:** npz (tree ensembles + baselines) + JSON metadata + SHA-256
  checksums. No per-sample training data, no raw provider tracking data (ADR-044).
- **Hyperparameters:** `HistGradientBoostingRegressor`, 500 trees, max depth 8, 5-fold CV.

## Metrics

| Metric | Value |
|---|---|
| Held-out CV euclidean MAE | <!-- generated:row:cv-mae -->**1.330 m** (per-provider: Gradient Sports 1.374 / SkillCorner 1.163 / Sportec 1.693)<!-- /generated:row:cv-mae --> |
| Boosted-reconstruction parity vs sklearn | at most 1e-6 m over 20,000 rows; a larger difference stops the fit |
| **> 30 m high-sweeper stratum MAE** | <!-- generated:row:high-sweeper-mae -->**1.91 m** (the sweeper *places* high keepers where the default is blind)<!-- /generated:row:high-sweeper-mae --> |
| Training corpus | <!-- generated:row:corpus -->179 games / 1554964 frames<!-- /generated:row:corpus --> |
| Training rows with an estimated keeper | <!-- generated:row:unseen-rows -->1217013 frames (the errors of this fit read the other rows alone)<!-- /generated:row:unseen-rows --> |

Rows above 30 m in the training corpus: **Sportec 11.5 %**, SkillCorner 3.7 % (0.24 % of the rows with a seen
keeper) and **Gradient Sports 0.0 %** &mdash; see the data caveat below.

> **Both-axes goal-relative re-fit (silly-kicks 4.111.0 / ADR-089; `training_commit=4bda048`).** These
> weights were re-fit after the ghost-GK feature extractor was corrected to apply the full **180°
> goal-relative point reflection (both axes)** — the previous convention flipped only x, leaving the
> signed-y features and the target `gk_y` in absolute frame coordinates, mislocating away-team keepers
> in y. The served `ghost_gk_x/y` change (chiefly for away-team keepers) and the feature-contract +
> chirality fingerprints change, so **pre-4.111.0 artifacts fail closed on load**. The aggregate MAE is
> essentially unchanged (the correction affects the away-team subset).

## Training data

179 matches of licensed professional tracking (7 Sportec/DFL Bundesliga, 108 SkillCorner, 64 Gradient Sports FIFA
World Cup 2022), 1,554,964 rows: one for each keeper and second. Only the learned parameters are
published; **no raw provider tracking data is redistributed** (parameters-only artifact). Trained from a clean, CI-green
commit.

> **&#9888; Gradient Sports goalkeeper clamp.** Gradient Sports' tracking clamps the goalkeeper's
> position to a hard **27.5 m from goal** (a source-data limitation, verified on the raw provider data;
> silly-kicks passes it through faithfully). Consequently GS contributes **no** high-sweeper training
> signal, and **any GS goalkeeper-depth analysis is invalid past 27.5 m**. This model learns the high-sweeper
> regime from Sportec and from the keeper positions that SkillCorner estimated. silly-kicks flags this at conversion time via
> `validate_gk_position_clamp` / `GoalkeeperClampWarning`. See `docs/research/gs_keeper_clamp/`.

## Usage

```python
import silly_kicks.tracking as tracking

# The extended-grid sweeper (velocity-keyed within its family on velocity-less frames)
model = tracking.GhostGkModel.from_variant("sweeper")
out = tracking.compute_ghost_gk(frames, model=model, home_team_id=1)  # ghost_gk_x / ghost_gk_y

# predict_density is NOT supported on the extended grid (raises); use the mean/serve path above.
```

Input frames must be LTR-normalized (home attacks right). All coordinates are goal-relative.

## Limitations

- League-average positioning, not a specific keeper's style; no shot-stopping ability.
- **No KDE density** on the extended grid (mean/serve path only).
- Inherits tracking-system noise; **Gradient Sports keeper positions are unusable past 27.5 m** (above).
- LTR normalization required; static per-frame estimate.

## References

Le et al. 2017 (Data-Driven Ghosting, MIT Sloan); Dutta et al. 2024 (NFL Ghosts, arXiv:2406.17220);
Pospisil &amp; Lee 2018 (RFCDE, arXiv:1804.05753). See the silly-kicks `NOTICE` for full citations.

## More information

- **License:** [MIT](https://opensource.org/licenses/MIT) &middot; **Library:**
  [silly-kicks](https://pypi.org/project/silly-kicks/) (**v4.160.0+** builds the inputs of this fit; a release before 4.150.0 also gives it the score input of the old rule, with a warning) &middot;
  [GitHub](https://github.com/karsten-s-nielsen/silly-kicks) &middot; ADR-083 / ADR-089.

## Latest re-fit (4.160.0)

<!-- generated:refit_head -->**Re-fit on the repaired frames and actions of the bridge (silly-kicks 4.160.0 / ADR-148; `training_commit=244e1ba`).**<!-- /generated:refit_head --> The frames and the actions come from the typed tables of the bridge. The last published fit is that of 4.150.0.

**It learned from estimated keepers too.** 337,951 training rows have a keeper whom the provider saw. 1,217,013 rows have a
keeper position that the provider estimated: 446,450 of Gradient Sports and 770,563 of SkillCorner. Each error of this
fit reads seen keepers alone.

**The test of the estimated keepers** (2026-12-22, ADR-069; its limits were written before the fits). Three arms had the
same held-out rows, seen keepers alone, in three splits by match. Mean held-out error:

| Learned from | Above 30 m, Sportec (8,840 rows, 7 matches) | SkillCorner, all distances (184,519 rows, 108 matches) |
|---|---|---|
| Seen keepers alone | 2.46 m | 1.131 m |
| Seen, and estimated Gradient Sports keepers | 1.99 m | 1.160 m |
| Seen, and estimated keepers of both (**this model**) | **1.87 m** | 1.164 m |

Above 30 m the last arm is better than the second by 0.12 m (95 % range 0.08 to 0.18 m). The 1.91 m of
the metrics table is over the rows of all providers, in one split. Limits: seven matches carry these numbers, and a true
gain under 0.10 m is possible. About half of the training rows are positions that SkillCorner
estimated. No arm has a score where the camera did not see the keeper, because no measured position exists there.

**The error of 4.150.0 and of this fit count different rows.** From the two `metrics.json`:

| | 4.150.0: error (scored rows) | 4.160.0: error (scored rows) |
|---|---|---|
| All | 1.135 m (1,048,834) | 1.330 m (337,951) |
| Gradient Sports | 1.071 m (about 787,000, derived) | 1.374 m (76,460) |
| SkillCorner | 1.166 m (184,717) | 1.163 m (184,519) |
| Sportec | 1.716 m (about 77,000, derived) | 1.693 m (76,972) |

4.150.0 scored each Gradient Sports keeper, and most of those positions are estimates. This fit scores the seen ones
alone, so the overall number and the Gradient Sports number do not compare.

**Build the inputs as the fit did.** Read the match with silly-kicks 4.160.0 or later. Take the frames from
`on_pitch_view(to_frames(tables), tables)`, and the DFL actions from `to_actions(tables, frames)`. 4.159.0 loads these
weights too, but it builds other inputs: it keeps the players who are not on the pitch, it keeps the positions that the
Gradient Sports feed only copied, and its DFL action times come from the event clock. On 48 matches, 26 % of the 69,812
rows that 4.159.0 serves have such an input: 99 % for DFL, 77 % for Gradient Sports and none for SkillCorner. On the
inputs of 4.159.0, the step from its weights to these moves the served value by 0.28 m (median), 0.75 m (95th
percentile) and 4.26 m (largest). The held-out error of this model is 1.33 m. No limit was set for this step, so it is a
fact and not a verdict.

**The data.** The training data set is `tc3` (179 matches, revision `93b4428`). It is private, and only the learned
parameters are published.
