---
license: mit
language: en
tags:
  - sports-analytics
  - soccer
  - tracking-data
  - ghosting
  - rest-defense
pipeline_tag: tabular-regression
library_name: silly-kicks
---

# Ghost-Outfield v1 &mdash; League-Average Rearguard Positioning (Rest-Defense)

Predicts where a league-average outfield **rearguard** defender would position themselves, per
tracking frame, team, and lateral slot. The outfield sibling of
[Ghost-GK v1](https://huggingface.co/silly-kicks/ghost-gk-v1): a point estimate (`ghost_gr_x/y`,
goal-relative) served as the exact pickle-free boosted `HistGradientBoostingRegressor` mean.

Part of the [silly-kicks](https://github.com/karsten-s-nielsen/silly-kicks) soccer analytics library
(TF-60 rest-defense; ADR-087). It is the league-average baseline the rest-defense outfield
counterfactual arm differences against ("how far does the actual rest-defense shape sit from average?").

## What it models

For an in-possession team's **rest defense** (the rearguard it keeps while attacking, to blunt the
counter after a loss), the model predicts the league-average position of each of the deepest-`n`
rearguard defenders, ranked left-to-right by a lateral `slot_index`. It is **possession-conditioned**:
one model serves both regimes via a live `team_in_possession` feature &mdash; the ball-carrier's
rest-defense rearguard *and* the defending line facing an attack.

The feature vector is **leakage-safe by construction**: no input encodes the modeled team's own
rearguard coordinates (the prediction target). It is ball state + opponent counter-threat geometry +
game context + the lateral slot rank.

## Variants

| Variant | Repo | Features | Use |
|---|---|---|---|
| `default` (this repo) | `silly-kicks/ghost-outfield-v1` | 20 (velocity-bearing) | Continuous tracking (Sportec, SkillCorner, Gradient Sports) |
| `position_only` | [`silly-kicks/ghost-outfield-position-only-v1`](https://huggingface.co/silly-kicks/ghost-outfield-position-only-v1) | 16 (4 velocity features dropped) | Velocity-less StatsBomb-360 freeze-frames |

The serve seam auto-selects the variant from the frames' declared velocity availability; a
velocity-less freeze-frame with no bundled `position_only` yields honest-NaN, never the (invalid)
velocity model.

## Model description

- **Point estimate only.** `ghost_gr_x/y` serve the exact boosted HGBR mean, reconstructed
  pickle-free (`baseline + &Sigma;_trees leaf_value`; no sklearn at inference). There is **no** KDE /
  density read-out (a point estimate is what the counterfactual arm differences).
- **Parameters-only, pickle-free:** npz (two boosted x/y ensembles + baselines) + JSON metadata +
  SHA-256 checksums. No per-sample training data, no raw provider tracking data (ADR-011/044).
- **Fail-closed load:** SHA-256 + a behavioural **chirality** fingerprint (a y-mirrored model is
  rejected) + a **feature-contract** fingerprint. The chirality frame hash is pandas-major-invariant
  (loads identically under pandas 2 and 3).
- **FOV honest-NaN (StatsBomb-360):** a served frame whose rearguard region is not sufficiently
  observed is returned NaN (`ghost_outfield_source="fov_cropped"`), never a fabricated ghost from the
  deepest-`n` *visible* players.
- **Hyperparameters:** `HistGradientBoostingRegressor`, 500 trees, max depth 8, 5-fold CV; trained at
  1 frame/second (25 fps tracking is highly autocorrelated &mdash; 1 fps is ~25&times; fewer,
  near-duplicate rows with no meaningful signal loss for a mean-positioning model).

## Metrics

| Metric | Value |
|---|---|
| Held-out CV euclidean MAE | <!-- generated:row:cv-mae -->**5.71 m** (per-provider: Gradient Sports 5.94 / SkillCorner 5.53 / Sportec 6.56)<!-- /generated:row:cv-mae --> |
| Per-possession CV MAE | <!-- generated:row:possession-mae -->in-possession 6.63 m / out-of-possession 4.70 m<!-- /generated:row:possession-mae --> |
| Per-slot CV MAE (slots 1&ndash;4) | <!-- generated:row:slot-mae -->5.64 / 5.78 / 5.75 / 5.66 m<!-- /generated:row:slot-mae --> |
| Training corpus | <!-- generated:row:corpus -->179 games / 2526124 rows<!-- /generated:row:corpus --> |
| Rows left out because an action has no time | <!-- generated:row:left-out -->31321 with an open phase of play, 2699 with an open score<!-- /generated:row:left-out --> |
| Rearguard coherence (slot ordering) | `ordering_fraction = 0.999999` (the independently-predicted slots order as a line in all but 1 of 699,933 groups) |
| Boosted-reconstruction parity vs sklearn | exact (round-trip verified &mdash; safe to publish) |

## Training data

179 matches / ~2.53M per-(frame, team, slot) rows (at 1 fps) of licensed professional tracking
(Sportec/DFL Bundesliga, SkillCorner, Gradient Sports FIFA World Cup 2022). Only the learned
parameters are published; **no raw provider tracking data is redistributed** (parameters-only
artifact). Trained from a clean, CI-green commit.

## Usage

```python
import silly_kicks.tracking as tracking

model = tracking.GhostOutfieldModel.from_variant("default")
# One row per (frame, team, slot) with goal-relative ghost_gr_x / ghost_gr_y + a provenance token.
served = tracking.serve_ghost_outfield_positions(frames, model=model, home_team_id=1)
```

Input frames must be LTR-normalized (home attacks right). All coordinates are goal-relative to the
modeled team's defended goal.

## Limitations

- **Positions that the provider estimated.** Keeper: not read. Outfield players: read as a feature, and a row whose target is an estimate is left out. Ball: read as the provider gives it, estimate or not.
- League-average positioning, not a specific player's or team's tactical style.
- Static per-frame estimate; inherits tracking-system noise.
- LTR normalization required.
- Unlike the goalkeeper model, this model is **not** affected by the Gradient Sports keeper clamp
  (outfielders are tracked over the full pitch).

## References

Le et al. 2017 (Data-Driven Ghosting, MIT Sloan). This model is the boosted-**mean** point-estimate
variant of the ghosting concept (no density estimation). See the silly-kicks `NOTICE` for the full
citation.

## More information

- **License:** [MIT](https://opensource.org/licenses/MIT) &middot; **Library:**
  [silly-kicks](https://pypi.org/project/silly-kicks/) (**v4.166.0+** builds the inputs of this fit; a release before 4.150.0 also gives it the score input of the old rule, with a warning) &middot;
  [GitHub](https://github.com/karsten-s-nielsen/silly-kicks) &middot; ADR-087.

## Latest re-fit (4.166.0)

<!-- generated:refit_head -->**Re-fit with the rule that a save belongs to a keeper (silly-kicks 4.166.0 / ADR-154; `training_commit=2458e9d`).**<!-- /generated:refit_head --> The frames and the actions come from the typed tables
of the bridge. An outfield position is a label only where the provider saw the player.

| Held-out error | 4.165.0 | 4.166.0 |
|---|---|---|
| All | 5.709 m | 5.707 m |
| Gradient Sports | 5.940 m | 5.938 m |
| SkillCorner | 5.536 m | 5.534 m |
| Sportec | 6.569 m | 6.565 m |

**This fit has 19 rows fewer, all of one SkillCorner match.** In that match a release before 4.166.0 gave a SkillCorner
player who is no keeper a save, directly after a corner with no time. The save gave the latest possible time of that
corner. 4.166.0 gives no such save (ADR-154), and the next action with a time is 5.71 s later. So the phase of play is
unknown for 5.71 s more, and the fit leaves such a row out. Each other row is equal.

The fit of 4.165.0 had 141 rows more than that of 4.164.0, because 138 free kicks and 135 throw-ins with an estimated kick
got the time of that kick (ADR-146). The fit of 4.164.0 had 34,142 rows fewer than that of 4.160.0, because beside an
action with no time the score or the phase is open (ADR-141).

**Do not compare these errors with the 6.00 m of 4.150.0** (4,170,920 rows). Until 4.158.0 an estimated position was a label
too, so the two errors count different rows. A test on the same folds, with the fit of 4.159.0, gives the price of the seen labels:
0.24 m more error on Sportec, 0.20 m less on SkillCorner and 0.19 m less on Gradient Sports (ADR-146).

The mirror is the file of the wheel.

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
inputs that 4.166.0 builds, the step from the weights of 4.165.0 to these moves a served position by 0.48 m (median),
1.28 m (95th percentile) and 6.21 m (largest). The count reads 104,000 served places: each modelled defender on the first frame of
each 5 seconds. The held-out error of this model is 5.71 m. Some of the matches are in the training data. No limit was
set for this step, so it is a fact and not a verdict.

**The data.** The training data set is `tc3` (179 matches, revision `556d0e5`). It is private, and only the learned
parameters are published.
