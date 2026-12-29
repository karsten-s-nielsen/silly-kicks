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
| Held-out CV euclidean MAE | <!-- generated:row:cv-mae -->**1.329 m** (per-provider: Gradient Sports 1.378 / SkillCorner 1.159 / Sportec 1.687)<!-- /generated:row:cv-mae --> |
| Boosted-reconstruction parity vs sklearn | at most 1e-6 m over 20,000 rows; a larger difference stops the fit |
| **> 30 m high-sweeper stratum MAE** | <!-- generated:row:high-sweeper-mae -->**1.89 m** (the sweeper *places* high keepers where the default is blind)<!-- /generated:row:high-sweeper-mae --> |
| Training corpus | <!-- generated:row:corpus -->179 games / 1527192 frames<!-- /generated:row:corpus --> |
| Training rows with an estimated keeper | <!-- generated:row:unseen-rows -->1195261 frames (the errors of this fit read the other rows alone)<!-- /generated:row:unseen-rows --> |
| Rows left out because an action has no time | <!-- generated:row:left-out -->25299 with an open phase of play, 2473 with an open score<!-- /generated:row:left-out --> |

Rows above 30 m in the training corpus: **Sportec 11.5 %**, SkillCorner 3.5 % (0.24 % of the rows with a seen
keeper, counted for the fit of 4.160.0) and **Gradient Sports 0.0 %** &mdash; see the data caveat below.

> **Both-axes goal-relative re-fit (silly-kicks 4.111.0 / ADR-089; `training_commit=4bda048`).** These
> weights were re-fit after the ghost-GK feature extractor was corrected to apply the full **180°
> goal-relative point reflection (both axes)** — the previous convention flipped only x, leaving the
> signed-y features and the target `gk_y` in absolute frame coordinates, mislocating away-team keepers
> in y. The served `ghost_gk_x/y` change (chiefly for away-team keepers) and the feature-contract +
> chirality fingerprints change, so **pre-4.111.0 artifacts fail closed on load**. The aggregate MAE is
> essentially unchanged (the correction affects the away-team subset).

## Training data

179 matches of licensed professional tracking (7 Sportec/DFL Bundesliga, 108 SkillCorner, 64 Gradient Sports FIFA
World Cup 2022), 1,527,192 rows: one for each keeper and second. Only the learned parameters are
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

- **Positions that the provider estimated.** Keeper: read as the provider gives it, estimate or not. Outfield players: read as the provider gives it, estimate or not. Ball: read as the provider gives it, estimate or not.
- League-average positioning, not a specific keeper's style; no shot-stopping ability.
- **No KDE density** on the extended grid (mean/serve path only).
- Inherits tracking-system noise; **Gradient Sports keeper positions are unusable past 27.5 m** (above).
- LTR normalization required; static per-frame estimate.

## References

Le et al. 2017 (Data-Driven Ghosting, MIT Sloan); Dutta et al. 2024 (NFL Ghosts, arXiv:2406.17220);
Pospisil &amp; Lee 2018 (RFCDE, arXiv:1804.05753). See the silly-kicks `NOTICE` for full citations.

## More information

- **License:** [MIT](https://opensource.org/licenses/MIT) &middot; **Library:**
  [silly-kicks](https://pypi.org/project/silly-kicks/) (**v4.166.0+** builds the inputs of this fit; a release before 4.150.0 also gives it the score input of the old rule, with a warning) &middot;
  [GitHub](https://github.com/karsten-s-nielsen/silly-kicks) &middot; ADR-083 / ADR-089.

## Latest re-fit (4.166.0)

<!-- generated:refit_head -->**Re-fit with the rule that a save belongs to a keeper (silly-kicks 4.166.0 / ADR-154; `training_commit=2458e9d`).**<!-- /generated:refit_head --> The frames and the actions come from the typed tables of the bridge.

**It learned from estimated keepers too.** 331,931 training rows have a keeper whom the provider saw. 1,195,261 rows
have a keeper position that the provider estimated: 446,450 of Gradient Sports and 748,811 of SkillCorner. Each error of
this fit reads seen keepers alone.

**This fit has 10 rows fewer, all of one SkillCorner match.** In that match a release before 4.166.0 gave a SkillCorner
player who is no keeper a save, directly after a corner with no time. The save gave the latest possible time of that
corner. 4.166.0 gives no such save (ADR-154), and the next action with a time is 5.71 s later. So the phase of play is
unknown for 5.71 s more, and the fit leaves such a row out. Each other row is equal. The 10 rows have an estimated keeper,
so the errors read the same rows as before.

The fit of 4.165.0 had 48 rows more than that of 4.164.0, because 138 free kicks and 135 throw-ins with an estimated kick
got the time of that kick (ADR-146). The fit of 4.164.0 had 27,810 rows fewer than that of 4.160.0, because beside an
action with no time the score or the phase is open (ADR-141).

**The test of the estimated keepers** (2026-12-22, ADR-069; its limits were written before the fits). It is
a test of the recipe, on the data of 4.160.0: the file of this repo has the recipe of the last arm, and it was not scored
there. Three arms had the same held-out rows, seen keepers alone, in three splits by match. Mean held-out error:

| Learned from | Above 30 m, Sportec (8,840 rows, 7 matches) | SkillCorner, all distances (184,519 rows, 108 matches) |
|---|---|---|
| Seen keepers alone | 2.46 m | 1.131 m |
| Seen, and estimated Gradient Sports keepers | 1.99 m | 1.160 m |
| Seen, and estimated keepers of both (**the recipe of this model**) | **1.87 m** | 1.164 m |

Above 30 m the last arm is better than the second by 0.12 m (95 % range 0.08 to 0.18 m). The 1.89 m of
the metrics table is over the rows of all providers, in one split. Limits: seven matches carry these numbers, and a true
gain under 0.10 m is possible. About half of the training rows of this model are positions that SkillCorner
estimated. No arm has a score where the camera did not see the keeper, because no measured position exists there.

| Held-out error (scored rows, seen keepers alone) | 4.165.0 | 4.166.0 |
|---|---|---|
| All | 1.327 m (331,931) | 1.329 m (331,931) |
| Gradient Sports | 1.377 m (76,460) | 1.378 m (76,460) |
| SkillCorner | 1.155 m (178,499) | 1.159 m (178,499) |
| Sportec | 1.685 m (76,972) | 1.687 m (76,972) |

**Do not compare these errors with the 1.135 m of 4.150.0** (1,048,834 scored rows). 4.150.0 scored each Gradient Sports
keeper, and most of those positions are estimates.

**Build the inputs as the fit did.** Read the match with silly-kicks 4.166.0 or later. Take the frames from
`on_pitch_view(to_frames(tables), tables)`, and the actions from `to_actions(tables, frames)`. 4.160.0 to 4.165.0 read the
commit of their own fit by themselves (ADR-149). They load this file too, where `from_hub(revision=...)` names its commit,
but they build other inputs. In 4.165.0 the difference is at the save above: beside a SkillCorner corner with no time it
can give a phase of play where 4.166.0 gives none. The older ones have the same difference, and more. In 4.164.0 the
speeds have other last digits, at most 0.00012 m/s on the training rows. Also, a SkillCorner free kick or throw-in whose
kick is estimated has the time of its first touch, or none. So the phase of play beside it can differ, or 4.164.0 gives no
position. 4.160.0 to 4.163.0 build the score and the phase of play by other rules too. Their score lacks a goal from a DFL
penalty or a DFL direct free kick. Their set-piece phase starts at the first touch of a SkillCorner corner whose kick is
estimated, and it holds the 10 s after a DFL direct free kick at goal. Beside an action with no time they give a score and
a phase that can be wrong. 4.159.0 and older differ more: they keep the players who are not on the pitch, they keep the
positions that the Gradient Sports feed only copied, and their DFL action times come from the event clock.

**How far a served position moves (exploratory).** On 47 matches (10 Gradient Sports, 7 DFL, 30 SkillCorner), with the
inputs that 4.166.0 builds, the step from the weights of 4.165.0 to these moves a served position by 0.20 m (median),
0.68 m (95th percentile) and 4.73 m (largest). The count reads 82,582 served places: each keeper on the first frame of
each 5 seconds. The held-out error of this model is 1.33 m. Some of the matches are in the training data. No limit was
set for this step, so it is a fact and not a verdict.

**The data.** The training data set is `tc3` (179 matches, revision `556d0e5`). It is private, and only the learned
parameters are published.
