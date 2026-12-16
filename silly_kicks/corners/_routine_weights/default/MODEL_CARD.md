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

Factors the per-corner `42`-column run vectors (from `RunZoneModel`) into a rank-**15** basis
(reconstruction-elbow selected over ranks 2&ndash;30) with `alpha = 0.0`. `transform` projects a
corner's run vector onto the frozen basis via a pure-numpy non-negative multiplicative-update solve, so
`load()` imports no sklearn. sklearn `NMF` at **fit only**.

Unlike `RunZoneModel`, this model carries **no chirality fingerprint**: it factors
orientation-neutral run vectors (the reflection / y-handedness is already resolved upstream in
`RunZoneModel`), so the ADR-037 y-mirror class does not apply.

## Training corpus

Pooled multi-provider: SkillCorner + IDSSE/Sportec + StatsBomb SB360. 2702 direct corners. Only the
learned basis is stored &mdash; no raw provider tracking data. Reconstruction error decreases 52.9 to
1.86 across ranks 2&ndash;15 (the elbow), confirming a non-degenerate basis.

## Provenance

**Provenance.** `training_commit=6ee7e62`. Fit on a clean tree, enforced by the fit driver's
`require_clean_tree` (ADR-037).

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
- **Fitted before the direction repair.** This basis is the fit of 2026-10-18, over run vectors that the encoder of
  that time gave. That encoder gave a corner of a team that attacked toward x = 0 in the frames a vector that was all
  0 (81 of 83 such corners of 47 Gradient Sports, Sportec and SkillCorner matches), so the basis rests on the corners
  of the other direction. The 21 run columns of the three image zones of the bundled `RunZoneModel` are near 0 in
  each vector that the repaired encoder gives for these matches (at most 0.0001 of the vector). This bundle was not
  fitted again after the repair.
- **StatsBomb corners are in the fit but get no run vector now.** 787 of the 2702 corners are StatsBomb freeze-frame
  corners, and 438 of these entered from the wrong end. A freeze frame does not say where the corner's team attacks,
  so the encoder now gives a NaN vector and a warning for each StatsBomb corner, and `transform` has no input for it.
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
| `model.npz` | NMF basis H (pickle-free) |
| `metadata.json` | rank, run count, alpha, selection curve, provenance |
| `SHA256SUMS` | integrity manifest, verified by `load()` |
| `MODEL_CARD.md` | this card |

## References

See the `NOTICE` file in the silly-kicks repository. Attribution: Shaw & Gopaladesikan, "Routine
Inspection" (42 Analytics). Decisions: ADR-011 (trained-model lifecycle), ADR-110 (raw primitives).

## More Information

https://github.com/karsten-s-nielsen/silly-kicks
