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

# Ghost-GK Sweeper (position-only) v1 &mdash; Extended-Grid GK Positioning for Velocity-less Frames

The **velocity-less** companion to
[`silly-kicks/ghost-gk-sweeper-v1`](https://huggingface.co/silly-kicks/ghost-gk-sweeper-v1): the same
extended-grid (x_max = 52.5 m) high-sweeper model, but with the **5 velocity features dropped** (21
features instead of 26) so it scores on **StatsBomb-360 freeze-frames**, which carry no per-player
temporal history.

Part of the [silly-kicks](https://github.com/karsten-s-nielsen/silly-kicks) soccer analytics library
(TF-60 rest-defense; ADR-067 velocity-keyed variants; ADR-083).

## Why a separate model

The bundled Ghost-GK variants train on a fixed **x &isin; [0, 30] m** goal-relative box and
**hard-saturate at 30 m**, so they cannot place an in-possession high sweeper (30&ndash;45 m). This
`sweeper_position_only` variant lifts the ceiling to **x_max = 52.5 m** AND drops the velocity features
so the model is valid on velocity-less freeze-frames (velocity features are **dropped, not NaN-filled**
&mdash; the feature contract raises on a non-finite input rather than imputing). It is auto-selected at
the serve seam for a `sweeper` request on declared velocity-less frames.

The frozen `default`/`position_only`/`full` variants are **unchanged** &mdash; additive; opt in via
`from_variant("sweeper")` (which resolves to this variant on velocity-less frames).

## Model description

- **Point estimate only** (`ghost_gk_x/y`, exact pickle-free boosted HGBR mean); `predict_density` is
  **not supported on the extended grid** and raises (ADR-083).
- **21 features** (the 5 velocity features &mdash; `ball_vx`, `ball_vy`, `ball_speed`,
  `defensive_line_speed`, `defending_centroid_vx` &mdash; are dropped, not imputed).
- **Grid:** x &isin; [0, **52.5**] m, y &isin; [18, 50] m, 0.5 m resolution.
- **Parameters-only, pickle-free** (npz + JSON + SHA-256); no per-sample or raw provider data (ADR-044).
- **Hyperparameters:** `HistGradientBoostingRegressor`, 500 trees, max depth 8, 5-fold CV.

## Metrics

| Metric | Value |
|---|---|
| Held-out CV euclidean MAE | <!-- generated:row:cv-mae -->**1.371 m** (per-provider: Gradient Sports 1.424 / SkillCorner 1.205 / Sportec 1.711)<!-- /generated:row:cv-mae --> |
| Boosted-reconstruction parity vs sklearn | at most 1e-6 m over 20,000 rows; a larger difference stops the fit |
| **> 30 m high-sweeper stratum MAE** | <!-- generated:row:high-sweeper-mae -->**~1.92 m**<!-- /generated:row:high-sweeper-mae --> |
| Training corpus | <!-- generated:row:corpus -->179 games / 1529443 frames<!-- /generated:row:corpus --> |
| Training rows with an estimated keeper | <!-- generated:row:unseen-rows -->1197123 frames (the errors of this fit read the other rows alone)<!-- /generated:row:unseen-rows --> |
| Rows left out because an action has no time | <!-- generated:row:left-out -->25299 with an open phase of play, 2475 with an open score<!-- /generated:row:left-out --> |

Rows above 30 m in the training corpus: **Sportec 11.5 %**, SkillCorner 3.5 % (0.24 % of the rows with a seen
keeper, counted for the fit of 4.160.0) and **Gradient Sports 0.0 %** &mdash; see the data caveat below.

> **Both-axes goal-relative re-fit (silly-kicks 4.111.0 / ADR-089; `training_commit=4bda048`).** These
> weights were re-fit after the ghost-GK feature extractor was corrected to apply the full **180°
> goal-relative point reflection (both axes)** — the previous convention flipped only x, leaving the
> signed-y features (the velocity-less variant keeps `ball_y`, `ball_to_goal_angle`,
> `attacker_centroid_y`) and the target `gk_y` in absolute frame coordinates, mislocating away-team
> keepers in y. The served `ghost_gk_x/y` change (chiefly for away-team keepers) and the
> feature-contract + chirality fingerprints change, so **pre-4.111.0 artifacts fail closed on load**.
> The aggregate MAE is essentially unchanged (the correction affects the away-team subset).

## Training data

Same 179-match licensed corpus as the faithful sweeper (Sportec/DFL, SkillCorner, Gradient Sports
WC2022), 1,529,443 rows: one for each keeper and second. Parameters-only, no raw tracking data redistributed;
clean CI-green training commit.

> **&#9888; Gradient Sports goalkeeper clamp.** Gradient Sports clamps the goalkeeper's tracked
> position to a hard **27.5 m from goal** (source-data limitation, verified on the raw provider data).
> GS contributes no high-sweeper signal and **any GS goalkeeper-depth analysis is invalid past 27.5 m**;
> silly-kicks flags it via `validate_gk_position_clamp` / `GoalkeeperClampWarning`. See
> `docs/research/gs_keeper_clamp/`.

## Usage

```python
import silly_kicks.tracking as tracking

# from_variant("sweeper") auto-selects THIS variant on declared velocity-less (freeze-frame) input.
model = tracking.GhostGkModel.from_variant("sweeper_position_only")
out = tracking.compute_ghost_gk(frames, model=model, home_team_id=1)  # ghost_gk_x / ghost_gk_y
```

Input frames must be LTR-normalized; coordinates are goal-relative. `predict_density` raises on the
extended grid &mdash; use the mean/serve path.

## Limitations

- **Positions that the provider estimated.** Keeper: read as the provider gives it, estimate or not. Outfield players: read as the provider gives it, estimate or not. Ball: read as the provider gives it, estimate or not.
- League-average positioning, not a specific keeper's style; no shot-stopping ability.
- Velocity-less by design (21 features) &mdash; use the 26-feature `ghost-gk-sweeper-v1` on
  velocity-bearing continuous tracking.
- **No KDE density** on the extended grid; **Gradient Sports keeper positions unusable past 27.5 m**.
- LTR normalization required; static per-frame estimate.

## References

Le et al. 2017 (MIT Sloan); Dutta et al. 2024 (arXiv:2406.17220); Pospisil &amp; Lee 2018
(arXiv:1804.05753). See the silly-kicks `NOTICE` for full citations.

## More information

- **License:** [MIT](https://opensource.org/licenses/MIT) &middot; **Library:**
  [silly-kicks](https://pypi.org/project/silly-kicks/) (**v4.166.0+** builds the inputs of this fit; a release before 4.150.0 also gives it the score input of the old rule, with a warning) &middot;
  [GitHub](https://github.com/karsten-s-nielsen/silly-kicks) &middot; ADR-067 / ADR-083 / ADR-089.

## Latest re-fit (4.166.0)

<!-- generated:refit_head -->**Re-fit with the rule that a save belongs to a keeper (silly-kicks 4.166.0 / ADR-154; `training_commit=2458e9d`).**<!-- /generated:refit_head --> The frames and the actions come from the typed tables of the bridge.

**It learned from estimated keepers too.** 332,320 training rows have a keeper whom the provider saw. 1,197,123 rows
have a keeper position that the provider estimated: 448,218 of Gradient Sports and 748,905 of SkillCorner. Each error of
this fit reads seen keepers alone.

**This fit has 10 rows fewer, all of one SkillCorner match.** In that match a release before 4.166.0 gave a SkillCorner
player who is no keeper a save, directly after a corner with no time. The save gave the latest possible time of that
corner. 4.166.0 gives no such save (ADR-154), and the next action with a time is 5.71 s later. So the phase of play is
unknown for 5.71 s more, and the fit leaves such a row out. Each other row is equal. The 10 rows have an estimated keeper,
so the errors read the same rows as before.

The fit of 4.165.0 had 48 rows more than that of 4.164.0, because 138 free kicks and 135 throw-ins with an estimated kick
got the time of that kick (ADR-146). The fit of 4.164.0 had 27,812 rows fewer than that of 4.160.0, because beside an
action with no time the score or the phase is open (ADR-141).

**The test of the estimated keepers** (2026-12-22, ADR-069; its limits were written before the fits). It is
a test of the recipe, on the data of 4.160.0: the file of this repo has the recipe of the last arm, and it was not scored
there. Three arms had the same held-out rows, seen keepers alone, in three splits by match. Mean held-out error:

| Learned from | Above 30 m, Sportec (8,857 rows, 7 matches) | SkillCorner, all distances (184,531 rows, 108 matches) |
|---|---|---|
| Seen keepers alone | 2.48 m | 1.182 m |
| Seen, and estimated Gradient Sports keepers | 1.99 m | 1.201 m |
| Seen, and estimated keepers of both (**the recipe of this model**) | **1.85 m** | 1.208 m |

Above 30 m the last arm is better than the second by 0.14 m (95 % range 0.07 to 0.23 m). The 1.92 m of
the metrics table is over the rows of all providers, in one split. Limits: seven matches carry these numbers, and a true
gain under 0.10 m is possible. About half of the training rows of this model are positions that SkillCorner
estimated. No arm has a score where the camera did not see the keeper, because no measured position exists there.

| Held-out error (scored rows, seen keepers alone) | 4.165.0 | 4.166.0 |
|---|---|---|
| All | 1.370 m (332,320) | 1.371 m (332,320) |
| Gradient Sports | 1.424 m (76,688) | 1.424 m (76,688) |
| SkillCorner | 1.204 m (178,511) | 1.205 m (178,511) |
| Sportec | 1.711 m (77,121) | 1.711 m (77,121) |

**Do not compare these errors with the 1.157 m of 4.150.0** (1,048,834 scored rows). 4.150.0 scored each Gradient Sports
keeper, and most of those positions are estimates.

**Build the inputs as the fit did.** Read the match with silly-kicks 4.166.0 or later. Take the frames from
`on_pitch_view(to_frames(tables), tables)`, and the actions from `to_actions(tables, frames)`. 4.160.0 to 4.165.0 read the
commit of their own fit by themselves (ADR-149). They load this file too, where `from_hub(revision=...)` names its commit,
but they build other inputs. In 4.165.0 the difference is at the save above: beside a SkillCorner corner with no time it
can give a phase of play where 4.166.0 gives none. The older ones have the same difference, and more. In 4.164.0 a
SkillCorner free kick or throw-in whose kick is estimated has the time of its first touch, or none. So the phase of play
beside it can differ, or 4.164.0 gives no position. 4.160.0 to 4.163.0 build the score and the phase of play by other
rules too. Their score lacks a goal from a DFL penalty or a DFL direct free kick. Their set-piece phase starts at the
first touch of a SkillCorner corner whose kick is estimated, and it holds the 10 s after a DFL direct free kick at goal.
Beside an action with no time they give a score and a phase that can be wrong. 4.159.0 and older differ more: they keep
the players who are not on the pitch, they keep the positions that the Gradient Sports feed only copied, and their DFL
action times come from the event clock.

**How far a served position moves (exploratory).** On 47 matches (10 Gradient Sports, 7 DFL, 30 SkillCorner), with the
inputs that 4.166.0 builds, the step from the weights of 4.165.0 to these moves a served position by 0.18 m (median),
0.65 m (95th percentile) and 7.57 m (largest). The count reads 82,672 served places: each keeper on the first frame of
each 5 seconds. The held-out error of this model is 1.37 m. Some of the matches are in the training data. No limit was
set for this step, so it is a fact and not a verdict.

**The data.** The training data set is `tc3` (179 matches, revision `556d0e5`). It is private, and only the learned
parameters are published.
