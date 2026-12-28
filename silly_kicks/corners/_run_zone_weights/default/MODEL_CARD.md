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
  second-ball edge), BIC-selected to 13 components.

`encode_runs` turns each corner into the `6 x 13 = 78`-column probabilistic run vector (initial zone
to target zone), the term matrix the `CornerRoutineModel` factors. sklearn `GaussianMixture` at **fit
only**; the serve path is pure numpy.

## Training corpus

Pooled multi-provider: SkillCorner (895 matches), StatsBomb SB360 (327) and IDSSE/Sportec (7). 8,220 direct corners:
5,837, 2,330 and 53. They give 131,201 places of attackers, at the start and at the end of a run. For 41,352 of them, all of
SkillCorner, no camera saw the player, and the place is the provider's estimate. Only learned parameters (means,
covariances, weights, `goal_radius_m`) are stored &mdash; no raw provider tracking data.
Of the 327 StatsBomb matches, 291 are open data.

**Data source: StatsBomb.** The fit uses [StatsBomb Open Data](https://github.com/statsbomb/open-data).

![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)

## Provenance

**Provenance.** `training_commit=519ef0b`. The trainer refuses a tree with changes (ADR-037). The file
`scripts/hf_jobs/datasets.lock.json` holds the revision of the data set, and `metrics.json` is the record of the fit.

## The fit and its three gates

One job fits both corner bundles (`scripts/train_corner_routines.py`, ADR-128) on the private data set `corners` (1,229
matches, revision `6a37b75`), with the default form `--places all`. Three gates judge the fit. The first two score five
parts by match, each part by a fit of the other four:

| Gate | This fit | Its floor |
|---|---:|---:|
| Mean log-likelihood of a place under the zones (higher is better); floor: one start zone and one end zone | -6.36 | -7.28 |
| Relative error of a corner's runs under the 14 routines (lower is better); floor: one routine | 0.283 | 0.694 |
| Narrowest spread of a zone in one direction, in metres (higher is better); floor: a zone is no point | 0.82 | 0.10 |

The gates are floors that catch a broken fit. No skill claim rests on them. The parity tolerance of this job is zero:
a run that makes the bundle again for a comparison stops when its value is worse than that of this fit.

## Construct validity

The construct-validity memo is `docs/research/corner_routines/` (README + metrics.json). Headline: it is not shown that
teams differ in the shots after their corners (`n_shots`) net of the opponent faced (p = 0.166). The card of 4.162.0 said
that the signal survives the opponent; its test also finds an effect on made data with none. The table describes corners. It
is **no team ranking**, and season-to-season transfer is not established.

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

- **Positions that the provider estimated.** Keeper: read as the provider gives it, estimate or not. Outfield players: read as the provider gives it, estimate or not. Ball: a row that rests on an estimate is left out.
- Descriptive / unsupervised: the zones are a mechanism encoding, carrying no accuracy claim.
- Reflected to the canonical corner side; serve on the same reflection convention.
- **Compute stored run vectors again.** The 13 end zones are equal to those of 4.161.0. Each of the 6 start zones has the
  number of the zone of 4.161.0 that it corresponds to, and its middle moves by 0.3 m to 3.7 m. So a run column names the
  same zones, and its values are others. On 191 corners with a run vector, of 47 matches, no vector is equal to the one of
  4.161.0. The median cosine between the two is 0.935. An entry moves by 0.036 in the mean, and the mean entry is 0.096
  (exploratory; off-repo record `vec/vec_sum_digits.json`, sha256 `38205ff971982fc1`). `new_numbers` in the record of the
  fit lists each number that names a new zone; here the lists are empty.
- **A run column of 4.158.0 or earlier means something else.** Those zones learned from corners of both directions; since
  4.159.0 each corner is read with its team attacking toward x = 105.
- **StatsBomb corners give places, and no run vector.** A 360 picture names no player (ADR-146). Their start place comes
  from the picture of the kick, and not from 2 s before it. On 577 players of 7 Sportec matches that moves a start place by
  1.9 m on average, and it changes the most likely start zone of 7%.
- **A SkillCorner corner enters only when its kick is seen:** 5,837 of 7,794 direct corners. Its start places enter only when
  a frame shows them within 0.2 s of the start: 3,314 corners. Its end place is at the fixed cap of 2 s after the kick,
  because its first contact is not known.

## Model Files

| File | Purpose |
|---|---|
| `model.npz` | GMM means / covariances / weights (pickle-free) |
| `metrics.json` | the record of the fit: counts, scores, gates |
| `metadata.json` | zone counts, `goal_radius_m`, chirality fingerprint, feature contract, provenance |
| `SHA256SUMS` | integrity manifest, verified by `load()` |
| `MODEL_CARD.md` | this card |

## References

See the `NOTICE` file in the silly-kicks repository. Attribution: Shaw & Gopaladesikan, "Routine
Inspection" (42 Analytics). Decisions: ADR-011 (trained-model lifecycle), ADR-110 (raw primitives).

## More Information

https://github.com/karsten-s-nielsen/silly-kicks
