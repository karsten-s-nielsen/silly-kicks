# ADR-155: A calculation reads one id form

| Field | Value |
|---|---|
| **Date** | 2026-12-30 |
| **Status** | Accepted. Amended on 2026-12-31 by cycle 2, and on 2027-01-01 by cycle 3 |
| **Deciders** | Karsten Nielsen (owner): the direction (2026-12-10, W3 in ADR-142), the full form in nine cycles (2026-12-29), the text dtype for a column with no id (2026-12-30), five cycles in the place of the eight that were left, so the full form comes in six cycles and not in nine (2026-12-30), the form of cycle 2 (2026-12-31), and five answers on cycle 3 (2027-01-01): its form, `atomic/tracking/features.py` in cycle 4, the order of the matches with `match_order=`, the row labels of nine enrichers, and no value for an action with no team |
| **Amends** | ADR-019: a strict package refuses another spelling, where that record tolerates it. ADR-142: the id form of the typed tables now also holds for the event id of `bridge.to_actions` and for the made player ids of a snapshot. ADR-027 and ADR-058: the ids of the Gradient Sports converter and of the frames are text. ADR-146 and ADR-150: a converter called directly gives text ids too |

## Context

ADR-019 chose tolerance: each comparison of two ids accepts `366`, `366.0` and `"366"`. ADR-142 then gave the typed tables one text form for each id. The calculations did not follow. Each of them still made its ids equal in its own lines, and each new reader could forget one. `corners` is the first package that reads the one form alone. It had 26 such lines. Since cycle 2 the converters give the form, and the seven packages that read frames read it alone. Since cycle 3 the packages that read events do so too.

## Decision

1. **An id is text, or it is missing.** `action_id`, `frame_id` and `period_id` are numbers and stay numbers.
2. **The bridge gives the form.** The event id of Gradient Sports and Wyscout is now text too. `snapshot_to_tracking_frames` numbers its players with text. A real id that goes over a made one is written as text where the column holds text.
3. **One public adapter makes the form** from each other spelling: `silly_kicks.typed_ids.to_typed_ids(table)`. A caller uses it one time for each table, at the edge.
4. **A strict package refuses another form.** Each public function that takes an id calls `require_typed_ids` first. The `TypeError` names the function, the column and the adapter. **The check gives its tables back, and the function works on those.** In them a missing id is `nan`, and numeric text in `period_id`, `frame_id` or `action_id` is its number. The caller's own tables do not change. A test is red for a call that drops the tables. A function that reads no id, or that gives its table to one that checks it, has no line of its own. The guard holds both lists, and a test shows for each name that the list is right. After the check, ids are compared with plain `==` on a Series. `"7"` and `"7.0"` stay two ids, as in ADR-019.
5. **The staged tables come in the form.** `_driver_sources.read_dataset_parquet` gives each table to the adapter, so the stored bytes of an earlier release stay as they are.
6. **A strict package stays in the id gate** (`tests/id_gate`). The gate gives it typed tables. An id with two spellings in one call, and a nullable `string` column, must be refused there. An equal answer is red, because it says that the check is gone.
7. **An edge takes each spelling and gives text.** A converter, a reader of `providers/` and a frame builder call the adapter first. So no converter gives a number for an id, also when a caller calls it directly.
8. **The way out.** A function that builds a table from rows gives it through `to_typed_ids`. pandas makes `float64` of a column of `nan` alone, and the check would then refuse a table of the library itself.
9. **A strict package takes a row by its place, never by its label.** Two rows may share a label, for example after a plain `pd.concat`. The answer is the one of a table with a label for each row, and the labels of the caller stay. `tests/id_gate/test_row_labels.py` holds it for each function that a caller reaches in a strict package, also when a package becomes strict later. Since cycle 3 the enrichers of `tracking` and the VAEP formula do so too: `tests/tracking/test_row_labels_of_enrichers.py`, and `test_a_probability_belongs_to_the_action_in_its_place`.

### Which column is an id column

A column is an id column if its name ends with `game_id`, `team_id`, `player_id` or `original_event_id`. Cycle 2 added three endings that a caller gives. `parse_passing_options` gives `possessor_id` to `gk_decision`. An option set of the caller gives `keeper_id` to `compute_gk_decision_value`. A script gives `possessing_team`, in the spells of `build_opportunities`, to `join_layer2_confounders`. A test reads the source of each strict package. Each other name there that ends with `_id` must stand on a written list, so a cycle cannot forget one. The list holds the numbers, and the ids that a package makes from checked ids (`team_a_id`, `defender_id`, `gk_id`).

**The limit:** the test sees names with `_id` alone. An id can stand in a column with another name, for example `keeper` in the output of `gk_decision`, or `tackle_winner`. The spec of each cycle names these for its packages. The packages of cycle 3 have none.

### The dtype

An id column has a text dtype: `object`, the `str` of pandas 3, or a category of texts. **That also holds for a column with no id, and for a table with no rows.** pandas does not merge a number dtype or a time dtype with text. `Int64` and the nullable `string` are refused, because their compare gives `pd.NA` and no bool. **`NaT` is a time, and no mark of a missing id.** The adapter makes `nan` of it. **The check gives a category of texts back as plain text.** A group over a category has a row for an id that no row holds. The team of a table of frames stays a category (ADR-106).

### A missing id

`nan`, `None` and `pd.NA` all mark a missing id, and a strict function gives each mark the same answer. A table that the check gives back has one mark, `nan`. So the table below speaks of single ids, and of a table that did not go through the check. The mark in an output is no promise. Read a missing id there with `isna()`. The table was measured on pandas 2.3.3 and 3.1.2, on `object` columns, with a missing id on both sides:

| What the code does | `nan` | `None` | `pd.NA` | The rule |
|---|---|---|---|---|
| `==` or `!=` on a Series | equals nothing | equals nothing | equals nothing | use this |
| `isin` on a Series, with a missing id in the list | finds the same mark | finds the same mark | finds the same mark | drop the missing ids of the list first; a category or a `str` column finds each mark |
| `Series.eq(Series)`, `Series.ne(Series)` | equals nothing | equals another `None` | `TypeError` | not for ids |
| numpy array `==` numpy array | equals nothing | equals another `None` | `TypeError` | not for ids |
| `mark == "7"` in an `if` | false | false | `TypeError` | not for ids |
| a key of a dictionary | finds the same mark alone | finds the same mark alone | finds the same mark alone | `row_keys` gives the keys, with one mark |
| `is None` | false | true | false | `pd.isna` |
| `merge` on the id | joins another missing id | joins another missing id | joins another missing id | only where the spec of the package names the place |

## The cycles

1. The adapter, the bridge, the snapshot and `corners` (this record).
2. The converters, the readers of `providers/`, the three schemas, and the seven packages that read frames: `causal`, `coordination`, `gk_decision`, `gkdv`, `positioning`, `restdefense` and `territorial_defense`.
3. Done. The packages that read events (`duels`, `expected_passing`, `match_outcome`, `shot_stopping`, `team_metrics`, `territory`, `win_probability`, `xg`, `xsuccess`, `xtgk`), with `vaep`, `atomic.vaep`, `xthreat`, `calibration` and `mcp`.
4. The enrichers of `tracking`, with the 35 functions of `atomic/tracking/features.py`.
5. The models and engines of `tracking`.
6. `keeper_identity`, the core of `spadl` and the low modules of `tracking`. With them `add_gk_role`, `add_possessions`, `add_pre_shot_gk_context`, `add_names` and `coverage_metrics` of `atomic/spadl/utils.py`, and the new row labels that `add_pre_shot_gk_context` of `spadl` gives. Then `id_compat`, the two spelling gates and `still_red.txt` go.

**For cycles 4 to 6:** the first round of each spec sets each row of its table of changed behaviours beside a test that names it. In cycle 2 two rows had no test, and only a planted fault showed it.

Until a package moves, ADR-019 holds for it. Each cycle has its own spec.

## Alternatives considered

| Option | Why rejected |
|---|---|
| The two functions in `id_compat` | that module goes in cycle 6, and each caller would change its import again |
| The two functions in `bridge` | `corners` would import pyarrow and five converters to read a table |
| One mark for a missing id in each output, or in the whole format | the mark does not live through a stored file: the same column has `None` on pandas 2 and `nan` on pandas 3 |
| Each player id of a snapshot becomes text now | in cycle 1 the function would contradict the declared schema of the frames. Cycle 2 changed the schema and did it |
| The marks of a missing id repaired place by place in each package | the same fault came back at the next place. One place in the check holds it for each package |

## Consequences

- **A caller with number ids gets a `TypeError` from each strict package.** One call of `to_typed_ids` for each table repairs it. The ids that come back are text then too, so own ids beside them must be text. A user of the bridge changes nothing. Since cycle 3 `VAEP` is such a caller's first stop; a fitted model keeps its value.
- **The order of the matches is a part of the duel ratings.** Whole-number ids go by their number, and each other set of ids by the text. `match_order=` takes the order of the dates.
- **A compare of an id of a converter with a number finds no row, and it raises no error.** StatsBomb, Opta, Wyscout and Gradient Sports gave numbers before cycle 2. One call of `to_typed_ids` repairs an own table.
- **No value of a corner changes for a user of the bridge.** The change log names the answers for a missing id that change.
- **`corners` does not get shorter.** With cycle 2 the library is 385 lines shorter, and with cycle 3 174 more. The gain is one form, and a wrong form is an error in place of a wrong value. The tolerance for a missing id (ADR-003) stays for good.

## Related

- **Spec:** `docs/superpowers/specs/2026-12-29-one-id-form-corners-design.md`. **Plan:** `docs/superpowers/plans/2026-12-29-one-id-form-corners.md`.
- **Cycle 2.** **Spec:** `docs/superpowers/specs/2026-12-30-one-id-form-converters-design.md`. **Plan:** `docs/superpowers/plans/2026-12-31-one-id-form-converters.md`.
- **Cycle 3.** **Spec:** `docs/superpowers/specs/2027-01-01-one-id-form-event-packages-design.md`. **Plan:** `docs/superpowers/plans/2027-01-01-one-id-form-event-packages.md`.
- **ADRs:** ADR-003 (missing ids), ADR-019 (the tolerant contract), ADR-027 and ADR-058 (the older dtypes), ADR-128 (the staged tables), ADR-142 (the typed format).
