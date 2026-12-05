# ADR-139: One reading of a flag column

| Field | Value |
|---|---|
| **Date** | 2026-12-04 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner rulings 2026-12-04); Supervisor C; reviewers A and B |

## Context

The tracking frames carry three flag columns: `is_ball`, `is_goalkeeper` and `visibility` (a player was detected). The
library read them in more than 250 places, with seven different casts. A flag that a caller's table holds as anything
but `bool` gave different answers at different places:

- `object` columns of Python bools with missing values (the test fixtures' slim loaders give them): a bare `~` on a
  Python bool gives -2 or -1, so `compute_defensive_line` put the keepers into the back line and returned 1.5 times the
  rows, with no error;
- the text `"False"`: `.astype(bool)` reads every non-empty text as true, so `main` read `"False"` as true at 200 sites;
- other text (`"Y"`, `"detected"`): read as true at 201 sites, as false at 18, and raised at 34;
- a nullable `boolean` column with `NA`: raised at 135 of the 161 functions the id gate runs with a flag.

Measured on the 161 id-gate entries whose input holds a flag column (both pandas): each input class gave a raise or a
wrong value at between 17 and 135 entries.

## Decision

Every read of a flag column goes through one function, `silly_kicks._flags._flag(s) -> bool Series` (same index). A
group or sort key on `is_ball` reads it through `tracking.preprocess._densify.entity_order`, which uses the same
function. Text that is no true word and no false word is refused with a `ValueError` that names the value (owner
ruling 2026-12-04: "Gold standard: refuse. An error that names the value."; confirmed on the corrected counts: "gold
standard approved").

The semantics, every value once:

| Value in a flag column | Reading |
|---|---|
| `True`, or the text `"true"`, `"1"`, `"yes"` (any case, outer spaces ignored) | true |
| `False`, or the text `"false"`, `"0"`, `"no"`, `""` | false |
| a missing value (None, NaN, `pd.NA`) | false |
| a number | true when nonzero |
| other text, or a value that is no number and no text | `ValueError`, naming the value |

This holds for `bool`, nullable `boolean`, `bool[pyarrow]`, numeric, `object`, string and categorical columns, and
for an `object` column that mixes them (each value is read by its own kind). `visibility` is a flag column too (owner
ruling 2026-12-04, "(I)"): `detected_mask` and the two keeper-visibility reads of `tracking/_gk_geometry.py` read it
through the same function. `_truthy_bool` (`tracking/_gk_geometry.py`) and `bool_flag` (`restdefense/_counting.py`)
stay as thin wrappers.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Repair the 4 lines that apply a bare `~` to a caller's frames | 4 lines | The other casts keep their own readings; `"False"` stays true at 200 sites | The owner ruled the seam at every read (owner ruling 2026-12-04) |
| B. One seam that reads other text as false | No call that returns a value today starts to raise | A flag spelled another way is read silently; 109 entries returned a wrong value with `"Y"`/`"N"` | The owner ruled the refusal (owner ruling 2026-12-04) |
| C. One seam, other text refused by name | One rule; a caller sees the value that the library cannot read | 121 calls that return a value with `"Y"`/`"N"` flags raise after (12 of them right by chance of the test input) | — |

## Consequences

### Positive

- One reading for every input class: on the 161 entries, the bool-flag output for `object` with None, `object` with
  NaN, nullable `boolean` with NA, float with NaN, `object` text, and a column that spells each value two ways.
- Two spellings of the ball flag key one ball entity in `resample_frames`, `interpolate_frames`, `smooth_frames` and
  `derive_velocities` (before: `resample_frames` gave 1,770 rows for 1,890).

### Negative

- A caller whose flag column holds other text now gets a `ValueError` where a value came back before.
- A plain `bool` column takes no extra time (the preprocess functions sort it as before; `interpolate_frames` and
  `resample_frames` are faster on 621,000 rows); other input classes take one read through the seam.

### Neutral

- The trained models read `bool` frames: no committed artifact moves (the no-flip compares: 0 of 267 gate entries,
  0 of 190 converter outputs).

## The gates

- `tests/id_gate/test_flag_gate.py`: the 161 picked entries × 6 input classes give their bool-flag output; with
  `"Y"`/`"N"` flags each entry outside `NOT_READ` raises the named `ValueError` (148 entries); each of the 13 entries
  of `NOT_READ` runs with the flag columns dropped; the population is exactly 161 (ADR-056).
- `tests/test_flags.py` (the seam), `tests/tracking/preprocess/test_flag_keys.py` (the entity keys),
  `tests/corners/test_encode_flags.py` and `tests/tracking/test_visibility_flags.py` (the reads the gate cannot run).

## The leftover search

Every library file (`silly_kicks/**/*.py`), every code literal `"is_ball"` or `"is_goalkeeper"` (the tokenizer leaves
out comments and docstrings), classed by what its line does: through the seam, written, a presence check, named in a
literal (each read by hand), or a subscript read outside the seam. At this ADR: 347 literals in 373 files, 6 subscript
reads outside the seam, each with a reason; `visibility`: 23 literals, its 6 reads all through the seam. A read through a
variable name shows as a name in a literal.

Left, with the reason for each: `tracking/utils._derive_speed` keys on `is_ball`, but only the kloppy, metrica and
SkillCorner adapters call it, on the `bool` flag each one builds; the sportec parser sorts on the column it builds
(`providers/sportec/parse.py`); the ghost-GK serving copies the keeper row's raw `visibility` into its
`gk_visibility` field, as the snapshot copies a flag, and reads no truth from it.

## Related

- ADR-019 (one id, two spellings), ADR-003 (a missing value is no raise), ADR-056 (a gate asserts its population).
- `docs/context/tracking-features.md` (the flag seam and the entity keys).
