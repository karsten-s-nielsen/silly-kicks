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

# Corner Routine Model v1 &mdash; TF-46 Arm 1

`CornerRoutineModel` is a non-negative matrix factorization (NMF) of corner-kick run vectors into a
basis of co-occurring run combinations (Shaw & Gopaladesikan playbook, TF-46 Arm 1). It is **bundled in
the `silly-kicks` wheel** (params-only, redistributable); there is no Hub repo.

## Model Description

Factors the per-corner `78`-column run vectors (from `RunZoneModel`) into a rank-**14** basis
(reconstruction-elbow selected over ranks 2&ndash;30) with `alpha = 0.0`. `transform` projects a
corner's run vector onto the frozen basis via a pure-numpy non-negative multiplicative-update solve, so
`load()` imports no sklearn. sklearn `NMF` at **fit only**.

Unlike `RunZoneModel`, this model carries **no chirality fingerprint**: it factors
orientation-neutral run vectors (the reflection / y-handedness is already resolved upstream in
`RunZoneModel`), so the ADR-037 y-mirror class does not apply.

## Training corpus

The run vectors of 3,367 direct corners: 3,314 of SkillCorner (895 matches) and 53 of IDSSE/Sportec (7 matches). Only the
learned basis is stored &mdash; no raw provider tracking data. The reconstruction error decreases from 88.2 to 39.6
across ranks 2&ndash;14 (the elbow).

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

The construct-validity memo is `docs/research/corner_routines/` (README + metrics.json). It is not shown that teams differ
in the shots after their corners net of the opponent faced (p = 0.166). The leg that takes the routine out describes and
gets no word. This is an **instrument
of corner routine structure, not a which-routine-wins ranking** (that is Arm 3).

## Integrity and load-time guards

`load()` is fail-closed on **SHA256SUMS**, verified before the basis is parsed; a tamper raises
`IntegrityError`.

## Usage

```python
from silly_kicks.corners import CornerRoutineModel

model = CornerRoutineModel.load("silly_kicks/corners/_routine_weights/default")
coeffs = model.transform(term_matrix)   # (n_corners, rank), non-negative
```

## Limitations

- **Positions that the provider estimated.** Keeper: read as the provider gives it, estimate or not. Outfield players: read as the provider gives it, estimate or not. Ball: a row that rests on an estimate is left out.
- Descriptive / unsupervised: the basis is a mechanism decomposition, carrying no accuracy claim.
- Archetype naming / which-routine-beats-which ranking stay consumer-side (ADR-110).
- **Compute stored routine features again.** Routines 2, 11 and 13 are new: a stored value of one of them means something
  else. `new_numbers` in the record of the fit lists them. The other 11 have the number of the routine of 4.161.0 that they
  correspond to, and the length of its basis row. Nine of them are almost the same routine (cosine of the two basis rows
  0.965 to 0.999). Routines 5 and 12 are the nearest ones, but not the same (0.77 and 0.71).
- **How far a stored feature is off (exploratory).** On 191 corners with a run vector, of 47 matches, no feature row is equal
  to the one of 4.161.0. The median cosine between the two is 0.852. An entry moves by 0.020 in the mean, and the mean
  entry is 0.039. The largest routine of a corner is the same on 48% of the corners (off-repo record
  `vec/vec_sum_digits.json`, sha256 `38205ff971982fc1`).
- **The groups of `cluster_corner_routines` are others.** On the same 191 corners, the adjusted Rand index between the groups
  of 4.161.0 and those of this fit is -0.10 at the default parameters, and 0.07 to 0.12 at 6 to 14 groups (1 is the same
  groups, 0 is chance). How much the groups change by a small change of the data is not measured.
- **A routine number of 4.158.0 or earlier means something else.** The zones were others (42 run columns, 78 now).
- **No check shows that one division into routines is better than another.** The team signal
  that the card of 4.162.0 gave here is from a test that also finds an effect on made data with none. It is no evidence
  (`docs/research/corner_routines/`).
- **98% of the corners are SkillCorner corners.** A corner enters only when its kick is seen, and when a frame shows the start
  of the run within 0.2 s: 3,314 of 7,794 direct corners. Their run ends at the fixed cap of 2 s after the kick, not at the
  first contact.
- **A StatsBomb corner has no run vector**, so `transform` has no input for it (ADR-146).

## Model Files

| File | Purpose |
|---|---|
| `model.npz` | NMF basis H (pickle-free) |
| `metrics.json` | the record of the fit: counts, scores, gates |
| `metadata.json` | rank, run count, alpha, selection curve, provenance |
| `SHA256SUMS` | integrity manifest, verified by `load()` |
| `MODEL_CARD.md` | this card |

## References

See the `NOTICE` file in the silly-kicks repository. Attribution: Shaw & Gopaladesikan, "Routine
Inspection" (42 Analytics). Decisions: ADR-011 (trained-model lifecycle), ADR-110 (raw primitives).

## More Information

https://github.com/karsten-s-nielsen/silly-kicks
