# ADR-153: The velocity filter gives the same bits on every machine

| Field | Value |
|---|---|
| **Date** | 2026-12-27 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner): the repair of the velocities, with the fits that read them, goes into this cycle (2026-12-27) |
| **Amends** | ADR-120, in one sentence: the default smoother stays Savitzky-Golay, and its weights are the library's own |

## Context

`smooth_frames` and `derive_velocities` used `scipy.signal.savgol_filter`. It solves for its weights with LAPACK, so their last bits hang on the processor and on the version of the numerical libraries. The same frames then had other velocities on an x86 machine and on an ARM machine.

- On the sample of 47 matches a stored `vx` or `vy` differed between the two machines at 1,066,434 of 93,387,341 rows. At 26,684 of them the difference was above 1e-9 m/s.
- At nearly all of the rows that differ, the value was a residue in a direction in which nothing moves. The formula gives 0 there.
- A tree model compares a feature with a threshold. A difference in the last bit can take the other branch, so a fit can come out otherwise on another machine.

## Decision

1. **`silly_kicks/tracking/preprocess/_savgol.py` holds the filter.** Each weight is a rational number (`fractions.Fraction`) that is rounded once to float64. No solver and no matrix product is part of it.
2. **The centre of a segment runs through `scipy.ndimage.convolve1d`.** The first and the last half window get the exact one-sided weights, summed with `math.fsum`. The output is that of scipy's `mode="interp"` up to rounding.
3. **The promise is equal bits** for the smoothed positions, `vx`, `vy`, the speed and the acceleration of the default method, for the same input on every machine.
4. **A test holds the promise.** `tests/tracking/preprocess/test_savgol_exact.py` compares the hash of the output bytes for 10, 25 and 29.97 Hz, with gaps and with a track at rest. Its input is written with exact numbers.

## The limit of the promise

- **The Kalman columns are not part of it.** `pos_var`, `vel_var`, `accel_var` and the method `kalman` are products of matrices in BLAS. They are equal within 1e-10.
- **The methods `butterworth` and `ema` do not change,** and this record says nothing on their bits.
- **The machines on which the bit test ran** before the release: Windows on x86-64 and Linux on ARM (aarch64), both with numpy 2.4.4 and scipy 1.17.1. CI runs it on Linux x86-64. No other machine or version has run it.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Round the velocities before they are stored | one line | a value near a rounding limit still falls on two sides, and each user gets fewer digits | it moves the fault and does not remove it |
| B. Pin the machine on which frames and fits are made | no code | a user of the library has another machine | the library cannot pin it |
| C. A fixed table of weights for the windows in use | fast | a window is an argument, so another one would have no weights | the exact weights cost one calculation for each window, and they are kept |
| D. Leave it, and compare fits within a tolerance | no change of a stored value | a tree that takes another branch is not near | it was the state of 4.164.0 |

## Consequences

### Positive

- A stored frame table, and a fit from it, can be made again on another machine and compared by hash.
- A player or a ball at rest has the speed 0. The old filter left a residue there: 15 rows of the sample had the speed 0, and 550,892 have it now.

### Negative

- **Stored velocities change.** 1,095,587 of 93,598,220 rows of the sample (1.2 %) have another `vx` or `vy`. At 59,288 rows the change is above 1e-9 m/s. The largest change of a component is 0.000114 m/s. A table that holds frames of two versions holds two filters, so derive the velocities again.
- **Each shipped model whose features read a velocity is fit again** on frames of this filter. The effect of the change on a fit is not measured apart.
- The library holds a filter of its own, 67 lines with its text.

### Neutral

- In the first and the last half window of a segment a residue can stay for a player at rest, because the fit there is one-sided (171 rows of the sample).
- Each function that divides by a stored speed holds the speed 0, and a test shows it for each.

## Related

- **Spec:** `docs/superpowers/specs/2026-12-27-estimates-with-a-mark-design.md`. **Plan:** `docs/superpowers/plans/2026-12-27-estimates-with-a-mark.md`.
- **ADRs:** ADR-120 (the smoother and the gap grid), ADR-143 (`velocity_source`, the one-sided edge), ADR-106 (float32 storage, float64 compute), ADR-128 (byte-identical fits).
- **Method:** Savitzky and Golay (1964), see `NOTICE`.

All counts are exploratory. They come from the standing sample of 47 matches (7 DFL, 10 Gradient Sports, 30 SkillCorner).
