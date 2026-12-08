# ADR-141: One reading of a missing period or time value

| Field | Value |
|---|---|
| **Date** | 2026-12-07 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner rulings 2026-12-07: the full form of the corner lookup, the flag read at build, the refusal of a corner with no period, and the split of the data repairs into L1a and L1b; 2026-12-08: the ghost-GK coordinates and velocities read through this reader, and the corner index built only when a corner needs it); Supervisor C; reviewers A and B |

## Context

A period or time column can spell a missing value five ways: NaN in a `float64` column, None or NaN in an `object`
column, `pd.NA` in an extension dtype (`Int64`, `Float64`, `string`), and `pd.NA` in an `object` column. The library
read these columns with `float(...)`, `int(...)`, `.astype(...)` and comparisons, so each spelling gave its own answer.

Measured at the corner lookup on 4.153.0 (the corner run encoder's nearest-frame search):
- a frame whose rows all miss their time was picked as the nearest frame for float NaN and `Float64` `NA`, and the
  search raised for `object` `pd.NA`;
- a row that misses its time changed the answer by its position in the frame;
- a row with a missing period raised for `Int64` `NA` and was left out for the other spellings;
- a missing query time gave the team's first frame for float NaN and `object` NaN, and raised at `float()` for the
  other three spellings;
- a corner with a missing period raised in every spelling, with three exception classes in `identify_corners` and two
  in `compute_corner_run_encoding`.

## Decision

A missing period or time value has one meaning in every spelling. One reader holds it:
`silly_kicks._missing.float_values(values: pd.Series) -> np.ndarray`. It reads a period or time column as `float64`,
with each missing spelling as NaN. Numeric text (`"1"`, `"98.0"`) reads as its number, as `pd.to_numeric` reads it.
A present value that is not numeric raises `ValueError`. A `float64` column comes back as its values, so the clean
path pays one dtype check. This follows the one flag reader (ADR-139).

**Scope.** In data-repairs L1a the rule holds at the corner lookup's places (`FrameSnapshots`, its build and `nearest`;
`compute_corner_run_encoding`; the refusal in `identify_corners`) and at the ghost-GK build's reads of `x`, `y`, `vx`
and `vy` (`extract_ghost_gk_features` and its batch build, the keeper's meta row included; the owner's ruling,
2026-12-08). The build reads each of those columns once, so a missing coordinate gives NaN features in every spelling,
numeric text reads as its number, and a text with no number in it is refused, also in a row that the build does not
use. Every other function keeps its 4.153.0 behaviour for a missing value. The ghost-GK build holds two rules until
L1b: its time read keeps 4.153.0's outcome for each spelling (a `Float64` `NA` raises `TypeError`), because a NaN time
would enter the score and phase lookups as if it were present, and L1b puts that place to the owner. From L1b on, the
rule holds across the library, and L1b amends this ADR.

The corner lookup's answers, the same for all five spellings:
- a row with a missing period is in no snapshot;
- a row with a missing time stays in its frame's snapshot, but the search by time never uses it;
- a frame whose rows all miss their time is never the nearest frame;
- a missing query time gives no snapshot (`nearest` returns None), so the corner's encoding row is NaN;
- a frame row with a missing `frame_id` is in no frame, and a nearest row without one gives no snapshot (as on
  4.153.0);
- a corner with a missing period is refused: `identify_corners` raises
  `ValueError("identify_corners: a corner action has no period_id")` before its sort, and
  `compute_corner_run_encoding` raises `ValueError("compute_corner_run_encoding: a corner row has no period_id")`.

Read once per column, for every corner row: `compute_corner_run_encoding` reads `period_id`, `t_init` and `t_target`
of every corner row, short and unclear corners included. So such a row with a missing period raises the named
`ValueError`, and such a row with a non-numeric time raises `ValueError`; 4.153.0 gave it a NaN row without a read.
A table with no `t_target` column raises `KeyError`. A table with no `t_init` column raises `KeyError('t_init')` for
a corner that is not from SB360, as 4.153.0 did; an absent column is not a missing value. Frames with numeric text in
`period_id` or `time_seconds` now encode (4.153.0 gave a NaN row or raised `TypeError`).

Read once per column, for every frame row: `FrameSnapshots` reads the period and the time of every player row at its
build. So a text with no number in it is refused with `ValueError`, also in a row that the encoding never uses (the
other team's rows, a far frame), where 4.153.0 encoded the corner; such a text in the rows that it uses raised
`TypeError` on 4.153.0 and raises `ValueError` now. The encoding builds the index only when a corner needs the lookup
(one that is neither short nor unclear; the owner's ruling, 2026-12-08): with short or unclear corners only, it reads
no frames and gives their NaN rows, as 4.153.0 did.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Keep each place's own cast | No change | Five spellings, up to five answers at one place | The owner ruled one meaning (2026-12-07) |
| B. Read each scalar time through a scalar reader | About +8 / −6 library lines | Wraps each scalar in a Series, against the rule of reading a column once | The owner took the column form at its measured price |
| C. One column reader, the corner lookup's answers as above | One rule; each place reads its column once | +13 / −10 library lines at the corner lookup | Chosen |

## Consequences

### Positive

- The corner run encoding gives one answer for every spelling of a missing frame time, frame period or corner time.
- A corner with no period fails with one exception class and a message that names the column.

### Negative

- A caller whose corner table holds a missing period now gets a named `ValueError` where it got another exception
  class before.
- A caller who relied on the first-frame answer for a NaN query time now gets a NaN encoding row.

### Neutral

- Data with no missing period or time gives the same values as before (the two-tree proof of L1a, row 7, on 179
  staged matches).

## The gates

- `tests/test_missing.py`: the reader on the five spellings, present values, a non-numeric value, a `float64` column,
  a `float32` column (the tracking storage) and an empty column.
- `tests/tracking/test_ghost_gk_array_form.py`: the four missing spellings at the ball's `x` and `vx` (both entries)
  and at a keeper's `x` in the batch's meta row give the float-NaN outcome; numeric text reads as its number and a text
  with no number raises `ValueError`; the time read keeps 4.153.0's `TypeError`
  (`test_a_masked_missing_time_raises_as_on_4_153_0`). On the tree before the ruling, 9 of the 20 spelling cases are red.
- `tests/corners/test_nan_safe_frames.py`: the corner lookup's answers through `compute_corner_run_encoding`, the
  direct calls of `nearest` with a missing query time, and the two refusals. On 4.153.0: of the 36 missing-value cases
  (with the flag case of `tests/corners/test_encode_flags.py`), 28 are red and 8 green (the spellings that already
  answered right); the 3 direct calls and the 10 refusals are red; the 5 cases of a missing `frame_id` and the 3 of an
  absent `t_init` column hold 4.153.0's answers and are green there.

## Related

- ADR-139 (one reading of a flag column), ADR-003 (a missing value is no raise), ADR-019 (one id, two spellings),
  ADR-068 (index once, no rescan in a loop).
- `docs/context/conventions-core.md` (the reader), `docs/context/corners.md` (`FrameSnapshots`).
