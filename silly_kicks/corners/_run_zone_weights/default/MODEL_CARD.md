---
license: mit
language: en
tags:
  - sports-analytics
  - soccer
  - corner-kicks
  - tracking-data
library_name: silly-kicks
---

# Corner Run-Zone Model v1 &mdash; TF-46 Arm 1

`RunZoneModel` is a Gaussian-mixture zone encoder for corner-kick routines (Shaw & Gopaladesikan
playbook, TF-46 Arm 1). It is **bundled in the `silly-kicks` wheel** (params-only, redistributable);
there is no Hub repo.

## Model Description

Two fitted Gaussian mixtures over reflected attacking-player positions at a corner:

- **Initial zones** from the `t_kick - 2 s` snapshot (6 components).
- **Target zones** over the goal-centre-radius region (`goal_radius_m = 25.0`, box + top-of-box +
  second-ball edge), BIC-selected to 7 components.

`encode_runs` turns each corner into the `6 x 7 = 42`-column probabilistic run vector (initial zone
to target zone), the term matrix the `CornerRoutineModel` factors. sklearn `GaussianMixture` at **fit
only**; the serve path is pure numpy.

## Training corpus

Pooled multi-provider: SkillCorner + IDSSE/Sportec + StatsBomb SB360. 2702 direct corners, 26732
per-player snapshots. Only learned parameters (means, covariances, weights, `goal_radius_m`) are
stored &mdash; no raw provider tracking data.

## Provenance

**Provenance.** `training_commit=6ee7e62`. Fit on a clean tree, enforced by the fit driver's
`require_clean_tree` (ADR-037).

## Construct validity

The construct-validity memo is `docs/research/corner_routines/` (README + metrics.json). Headline:
corner shot generation (`n_shots`) separates teams beyond a permutation null and survives netting out
the opponent faced and the routine mix. This is an **instrument of corner shot creation, not a
team-quality ranking**; `n_goals`/`sum_xg` are underpowered and season-to-season transfer is not
established.

## Integrity and load-time guards

`load()` is fail-closed: (1) **SHA256SUMS** verified before parsing; (2) **chirality fingerprint** on a
fixed y-asymmetric probe; (3) **feature contract** (`goal_radius_m`) &mdash; a mismatch raises
`IntegrityError` rather than serving against geometry the model was not fit on.

## Usage

```python
from silly_kicks.corners import RunZoneModel

model = RunZoneModel.load("silly_kicks/corners/_run_zone_weights/default")
run_vectors = model.encode_runs(init_xy, target_xy)
```

## Limitations

- Descriptive / unsupervised: the zones are a mechanism encoding, carrying no accuracy claim.
- Reflected to the canonical corner side; serve on the same reflection convention.
- **Fitted before the direction repair.** This bundle is the fit of 2026-10-18. That fit read each team's positions
  as the frames showed them, so the corners of a team that attacked toward x = 0 entered it unturned (about 47% of
  the 2702 corners, by the stored snapshots). Three of the six initial zones are images of the other three under a
  turn by 180 degrees (means at x = 6.6, 23.2 and 7.7; 0.47 of the initial weight). Since the direction repair,
  `compute_corner_run_encoding` reads a corner of tracking frames with its team attacking toward x = 105. The 21
  columns of the image zones (`run_2*`, `run_5*` and `run_6*`) then hold at most 0.0001 of a corner's vector
  (measured on 178 direct corners of 47 Gradient Sports, Sportec and SkillCorner matches). The other 21 columns
  are live. This bundle was not fitted again after the repair.
- **StatsBomb corners are in the fit but get no run vector now.** 787 of the 2702 corners are StatsBomb freeze-frame
  corners, and 438 of these entered from the wrong end. A freeze frame does not say where the corner's team attacks,
  so `compute_corner_run_encoding` now gives a NaN vector and a warning for each StatsBomb corner.
- **SkillCorner corners entered at a late time.** The fit took the time of a SkillCorner corner from its action, which is
  the end of the first possession after the corner: a median of 4.0 s after the kick on the 45 corners of 30 matches
  where both are known. `identify_corners` now reads the kick from the ball (ADR-145), and this bundle was not fitted
  again. Do not read routines of SkillCorner corners from it.
- **The end of a run can be too early.** The first contact of a corner window can be the kick itself: the window leaves
  no player out. This fit was made with that window. On 47 matches the first contact is the taker's on 48 of 57 Sportec
  corners. The run then ends up to 1.0 s early, a quarter of the window. SkillCorner corners have the fault too, in the
  new table with the kick from the ball: 37 of 115. This fit did not read them at that time (the point above). The
  repair comes before the next fit.

## Model Files

| File | Purpose |
|---|---|
| `model.npz` | GMM means / covariances / weights (pickle-free) |
| `metadata.json` | zone counts, `goal_radius_m`, chirality fingerprint, feature contract, provenance |
| `SHA256SUMS` | integrity manifest, verified by `load()` |
| `MODEL_CARD.md` | this card |

## References

See the `NOTICE` file in the silly-kicks repository. Attribution: Shaw & Gopaladesikan, "Routine
Inspection" (42 Analytics). Decisions: ADR-011 (trained-model lifecycle), ADR-110 (raw primitives).

## More Information

https://github.com/karsten-s-nielsen/silly-kicks
