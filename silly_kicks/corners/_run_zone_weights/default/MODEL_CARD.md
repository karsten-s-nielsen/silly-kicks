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
5,837, 2,330 and 53. They give 78,119 start places and 60,615 end places in the goal region. Only learned parameters
(means, covariances, weights, `goal_radius_m`) are stored &mdash; no raw provider tracking data.

## Provenance

**Provenance.** `training_commit=124b3c4`. Fit on a clean tree, enforced by the fit driver's
`require_clean_tree` (ADR-037). The list of matches is a file, and the fit report holds its sha256 (ADR-146).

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
- **These zones are not those of 4.158.0 or earlier**, so a run column means something else. Compute stored run vectors
  again. The released zones learned from corners of both directions; here each corner is read with its team attacking
  toward x = 105. Over five parts by match, each scored by a fit of the four others, the mean log-likelihood of a start
  place is -6.73 (the released zones: -7.67), and of an end place -6.05 (-6.29).
- **StatsBomb corners give places, and no run vector.** A 360 picture names no player (ADR-146). Their start place comes
  from the picture of the kick, and not from 2 s before it. On 577 players of 7 Sportec matches that moves a start place by
  1.8 m on average, and it changes the most likely start zone of 14%.
- **A SkillCorner corner enters only when its kick is seen:** 5,837 of 7,757 direct corners. Its end place is at the fixed
  cap of 2 s after the kick, because its first contact is not known.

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
