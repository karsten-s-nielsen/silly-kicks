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

The run vectors of 5,890 direct corners: 5,837 of SkillCorner (895 matches) and 53 of IDSSE/Sportec (7 matches). Only the
learned basis is stored &mdash; no raw provider tracking data. The reconstruction error decreases from 115.1 to 42.2
across ranks 2&ndash;14 (the elbow).

## Provenance

**Provenance.** `training_commit=244e1ba`. The trainer refuses a tree with changes (ADR-037). The file
`scripts/hf_jobs/datasets.lock.json` holds the revision of the data set, and `metrics.json` is the record of the fit.

## The fit and its two gates

One job fits both corner bundles (`scripts/train_corner_routines.py`, ADR-128) on the private data set `corners` (1,229
matches, revision `139f1d2`). Two gates judge the fit, each on five parts by match, with each part scored by a fit of the
other four:

| Gate | This fit | Its floor |
|---|---:|---:|
| Mean log-likelihood of a place under the zones (higher is better); floor: one start zone and one end zone | -6.39 | -7.29 |
| Relative error of a corner's runs under the 14 routines (lower is better); floor: one routine | 0.229 | 0.662 |

The gates are floors that catch a broken fit. No skill claim rests on them. The parity tolerance of this job is not
measured, so a run that makes the bundle again for a comparison stops with "delta not measured" until the owner gives the number.

## Construct validity

The construct-validity memo is `docs/research/corner_routines/` (README + metrics.json). The routine
features participate in the net-of-team discrimination check (routine fixed-effect leg). This is an
**instrument of corner routine structure, not a which-routine-wins ranking** (that is Arm 3).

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

- Descriptive / unsupervised: the basis is a mechanism decomposition, carrying no accuracy claim.
- Archetype naming / which-routine-beats-which ranking stay consumer-side (ADR-110).
- **Compute stored routine features again for exact work.** Each of the 14 routines has the number of the routine of
  4.159.0 that it corresponds to, and the length of that routine's basis row. Its values are others: on 305 corners of 48
  matches no feature row is equal to the one of 4.159.0. The median cosine between the two is 0.995. An entry moves by
  0.0040 in the mean, and the mean entry is 0.039. For a corner that is exactly one routine of 4.159.0, the value in its
  own column was 1.0 and is now between 0.97 and 1.00. The largest routine of a corner is the same on 89.5% of the
  corners. The other 10.5% come from the refit itself. With the numbers alone, and the lengths that the fit gives, these
  numbers are 0.988, 0.0057, 0.68 to 1.43, and 74.1% (off-repo record `formA/len.json`, sha256 `3595232bf85a4e1b`).
  `new_numbers` in the record of the fit lists each number that names a new routine; here the list is empty.
- **The groups of `cluster_corner_routines` change much with a refit.** On the same 305 corners, the adjusted Rand index
  between the groups of 4.159.0 and those of this fit is 0.39 at the default parameters, and 0.36 to 0.46 at 6 to 14
  groups (1 is the same groups, 0 is chance). With the numbers alone it is 0.53, and 0.42 to 0.51 (off-repo record
  `formA/clus.out`, sha256 `b6fbaccab64dd897`). How much the groups change by a small change of the data is not measured.
- **A routine number of 4.158.0 or earlier means something else.** The zones were others (42 run columns, 78 now).
- **No check shows that one division into routines is better than another.** With the routine mix taken out, the team
  signal of the shots (ICC) is 0.031 with this fit and with the one of 4.159.0 (`docs/research/corner_routines/`).
- **99% of the corners are SkillCorner corners.** A corner enters only when its kick is seen: 5,837 of 7,757 direct
  corners. Their run ends at the fixed cap of 2 s after the kick, not at the first contact.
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
