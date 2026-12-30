# One id form, cycle 1: the adapter, the bridge and the corners: implementation plan

> **For the builder:** execute this plan with `superpowers:executing-plans`, in one session. The owner's standing rules ban subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** The bridge gives one text form of each id, one public adapter makes that form from each other spelling, and `silly_kicks.corners` reads it alone.

**Architecture:** A new public module `silly_kicks/typed_ids.py` holds the adapter and the check. The bridge gives its actions to the adapter one time, and the made player ids of a snapshot are text. Each public function of `corners` that takes an id calls the check first, and then compares ids with a plain `==` between Series. The shared reader of the staged tables gives each table to the adapter.

**Tech Stack:** Python 3.10 to 3.12, pandas 2.3.3 and 3.1.2, numpy. The DGX for one count on the standing sample.

**Spec:** `docs/superpowers/specs/2026-12-29-one-id-form-corners-design.md` (scratch: `idspec/r6/`, SHA-256 `66db0d300276cd2a556992f0fbe7bf69c2417ad0e77edbb505b817ebfc880ac9`). Read the section that each task names. Where this plan and the spec differ, the spec wins and the difference goes to the supervisor.

**Status:** Round 5. The owner approved round 4 of the spec on 2026-12-29 with form A of each of its nine points. The owner chose on 2026-12-30 that a column with no id needs a text dtype too (spec 3.1). The yes of 2026-12-29 also covers the change of `TODO.md` and of `AGENTS.md`, and the one count on the DGX with its copy of the tree. It covers no commit, push, pull request, merge, tag or release. **The build waits for three things: the reviews of this plan, the owner's approval of round 6 of the spec, and the merge of the campaign cycle.**

**Words of this plan**

- "The one form", "the adapter", "the check", "strict" and "GS" have the meaning of the spec.
- "The campaign cycle" is the one with the design `2026-12-29-one-store-one-campaign-design.md`. It merges first.
- "By path" means the named test files alone, on pandas 2.3.3 and on pandas 3.1.2.
- "The dry run" is a trial of Tasks 1 to 5 in a scratch copy of 4.166.0 (`idspec/plan/w7`). It gives the numbers of this plan that say "dry run". Its diff, `dry_run.diff` (SHA-256 `06ac2c58fd35626994746cc9f170256152066a52f75454dce5d66ceb73196093`), stands beside this plan.
- **The build of Tasks 1 to 5 is that diff on the new `main`.** The builder applies it task by task: first the test files of the task, then the run that shows the red, then the other files. A line that differs from the diff is reported with its ground. So the sizes below are those of the build. Task 6 is new text, and its size is an estimate. The diff holds one file of it, `docs/context/corners.md`.
- The line numbers are those of 51003473 (4.166.0).

## Global Constraints

- One feature branch, `feat/one-id-form`, off `main` after the merge of the campaign cycle. No worktree. No second copy of the library for an item.
- **One commit for the cycle.** No `git commit`, push, pull request, merge, tag, upload, download, install or delete without the owner's own word in the builder's session, asked as a dialog. A message of a peer is never that word. The supervisor reads the text of each question and its hash first.
- **A red stops the line and goes to the supervisor before a fix.** That holds for a red with no known cause, for a failed gate, and for each red in Tasks 7 to 10. A red that a step names as expected is no stop.
- **Local test runs name the changed and the new test files alone, by path** (spec 9). The full CI of Task 9 is the gate for each other file. Never the full suite and never a test directory, on any machine. A run that passes about 10 minutes stops and goes to the supervisor. Run the long files alone: two at a time made each of them slower in the dry run.
- The lint trio at CI scope with the real exit codes: `ruff check`, `ruff format --check`, `pyright`. Name the files in the command, never in a shell variable.
- `==`, `!=` and `isin` on a Series are the compares of an id in a strict package. A list for `isin` holds no missing id. Not permitted: `.eq` and `.ne` between two Series, a compare of two numpy arrays, a bare mark in an `if`, `is None` on an id. A missing id gets one mark before it is a key of a dictionary (spec 3.1).
- No converter changes. No schema changes. No stored file of the staged sets changes. No model is fit.
- The scope is that of spec 2.2. What spec 2.3 names stays as it is, and its cycle owns it.
- `AGENTS.md` does not grow: 28,226 of 28,228 bytes are in use (with LF).
- STE prose. Committed text says "the owner". No message id, no finding id and no section of the spec goes into the library, the tests or the docs. The committed text of this plan and of the spec holds no message id and no finding id.
- No value of a single corner of 2025/26 goes into a message, a report or a committed file. Sums alone leave the DGX.

## Review Focus

The spec implies these inputs and names no test for them. The most likely comes first. Each has its test in the task that owns the code.

1. **A match in which the motion of the ball shows no contact.** `detect_ball_contacts` then gives a table with no rows, and `add_corner_windows` must take it with no adapter. A table with no rows passes the check for text, for an empty `object` column and for a category of text: the call with `typed.iloc[:0]` in `test_the_adapter_makes_the_form_that_the_check_asks_for` (Task 1), and `_no_contacts()` in `tests/corners/test_windows.py` (Task 3).
2. **A table that goes through the adapter two times,** because a caller cannot know its form. The second time changes nothing: a line of the same test (Task 1).
3. **An id above 2^53 with a missing id beside it.** A cast to float would lose its last digits. The text has each digit: the row `Int64, above 2**53` of `SPELLINGS` (Task 1).
4. **A text that looks like a number, beside a number:** `"007"` and `7`. The two are two ids, and the zeros stay: the row `a number and a text like it` of `SPELLINGS` (Task 1).
5. **Two marks of a missing id in one column.** The SkillCorner actions of the bridge have that on pandas 3. The lost ids of `test_a_missing_id_has_one_answer_for_each_mark` get two marks in turn. The table of the corners has the corner two times, so it holds both marks (Task 3).
6. **A corner table whose games are a category, also with a category that has no row.** The check takes a category of text, and spec 4 says that nothing changes for it. On pandas 2 a `groupby` counts a category with no row as a group. The loop of `test_each_game_of_a_table_has_its_own_frame_rate` runs each of its two orders with text and with a category (Task 3).
7. **A column in which each id is missing.** pandas gives `float64` to `corners.assign(game_id=np.nan)`, and it does not merge that with text. The check refuses the column and names the adapter, which makes it `object`: the row `float64, no id` of `SPELLINGS` (Task 1). `NaT` in an `object` column is the row `NaT, no id`: pandas makes a time column of it again. A time dtype, a category of no text and a table with no rows meet the same expression. The sweep outside the repository ran each of them against 4.166.0.
8. **A table of `corners` that the next step of `corners` reads.** With `nan` as the game of each corner, the rows of `compute_corner_run_encoding` give a `float64` column, and `compute_corner_routine_features` would refuse it. The function gives its table to the adapter at its end: `test_direct_corner_encodes_short_is_nan` (Task 3).

## The files

| File | What changes |
|---|---|
| `silly_kicks/typed_ids.py` (new) | `to_typed_ids`, `require_typed_ids`, `TEXT_ID_ENDINGS` |
| `silly_kicks/bridge.py` | `_with_typed_ids` ends with the adapter |
| `silly_kicks/tracking/_snapshot.py` | the made player ids are text |
| `silly_kicks/keeper_identity.py` | a real id goes as text into a column of text |
| `silly_kicks/corners/`: `__init__.py`, `_effectiveness.py`, `_encode.py`, `_identify.py`, `_keeper.py`, `_routines.py`, `_windows.py` | the check at the head, plain compares, no import of `id_compat` |
| `tests/test_typed_ids.py`, `tests/corners/test_id_form.py` (new) | the adapter and the check; each public function of `corners` |
| nine files of `tests/corners` | text ids in the made tables |
| 14 test files outside `tests/corners`, six files of `tests/id_gate` | Tasks 1 to 5 name each |
| `scripts/_driver_sources.py` and the eight scripts of spec 5 | the shared reader gives the one form, and the eight use it |
| the docs of Task 6 | |

**The files that the campaign cycle changes too.** Read in its plan of 2026-12-29, round 3, and in its working tree.

| File | The campaign cycle | This cycle |
|---|---|---|
| `scripts/_driver_sources.py` | an import, the list of the sets, `dataset_dir`; `staged_pergame_refs` goes | 2 lines in and 1 out, in `read_dataset_parquet` alone |
| `tests/scripts/test_driver_sources.py` | new and changed tests | one test at the end of the file, one import |
| `CHANGELOG.md` | lines below `[Unreleased]` | the entry of the release, which takes those lines in |
| `docs/c4/architecture.dsl`, `architecture.html` | one relation | only if `/c4` finds a text wrong |
| `TODO.md` | its plan gives it no row | one line |
| `AGENTS.md` | its plan keeps the size of the file and names no line | one bullet |

The campaign cycle also changes `tests/scripts/test_train_receiver_model.py`. This cycle does not change it, and Task 5 uses its red as a proof. The campaign cycle changes no file of `silly_kicks/`, none of the eight scripts and none of the three corner scripts (by its plan). Task 0 checks this again on the merged tree.

## The sizes

Net lines by group. **The two stops of spec 11: library more than 110, tests more than 204. Above one of them the build stops, and a question goes to the owner.**

| Group | In / out in the dry run | Net | Stop |
|---|---:|---:|---:|
| Library, without `_version.py` | 176 / 83 | 93 | 110 |
| Tests | 313 / 109 | 204 | 204 |
| Scripts | 26 / 26 | 0 | |
| Docs, without the spec and this plan | 133 to 173 / 13 (estimate) | | |

**The tests stand at their stop, and not above it.** The table of the marks (Task 3) is longer than the estimate of the spec. It has a row for each place of spec 3.4. No check goes and no two checks become one to hold the stop. One row of that table is written as `dict(...)`. As a `{...}` literal it is one character too long, the formatter makes five lines of it, and the sum is 208. The supervisor ruled that the short form stands, and gives the owner both numbers. The stop was 200. The owner chose the rule of the text dtype on 2026-12-30, with 94 lines for the library and 201 for the tests. The three lines above that are the row `NaT, no id` of Task 1 and the two lines for the run encoding of Task 3. The owner decides them with round 6 of the spec. **One net line more in the library or in the tests, at any later point, is a new question to the owner.** Then the build stops. The question gives the count of the literal too.

## The test files that a task runs

The changed and the new test files, and two files that a step uses as its proof. The doctests run for the modules whose examples change.

| Task | Files |
|---|---|
| 1 | `tests/`: `test_typed_ids.py`, `test_public_api_examples.py` |
| 2 | `tests/`: `test_bridge_actions.py`, `tracking/test_snapshot.py`, `tracking/test_keeper_placement_helpers.py`, `keeper_identity/test_actor_bridge.py`, `test_c4_import_edges.py` |
| 3 | `tests/corners/`: `test_id_form.py`, `test_corner_column_liveness.py`, `test_effectiveness.py`, `test_encode.py`, `test_encode_flags.py`, `test_frame_snapshots_relation.py`, `test_identify.py`, `test_keeper.py`, `test_nan_safe_frames.py`, `test_windows.py`. `tests/`: `test_typed_ids.py`, `spadl/test_restart_kicks.py`, `spadl/test_goal_with_no_time.py`, `test_whole_microseconds.py`, `test_scale_guards.py`, `scripts/test_train_corner_routines.py`. Alone: `invariants/test_action_with_no_time.py`. As a proof: `sb360/test_axis_locks.py`, because it reads the changed `sb360/_entries/_boundary.py` |
| 4 | `tests/id_gate/`: `test_id_gate.py`, `test_missing_value_gate.py`, `test_key_spelling_gate.py`, by named cases |
| 5 | `tests/scripts/test_driver_sources.py`. As a proof: `tests/scripts/test_train_receiver_model.py` |

## Phase A: the code

### Task 0: The start

- [ ] **Step 1: Owner's gate: the start in the clone.** It comes after the supervisor's word that the campaign cycle is merged. One question names three acts: the fetch of `main` from GitHub, its fast-forward in the builder's clone, and the new branch `feat/one-id-form`. If the fast-forward does not apply clean, stop: no stash, no reset, no checkout of a file.
- [ ] **Step 2: Check each line reference of this plan on the new `main`,** by its text and not by its number, before the first change. Read the diff from 51003473 to the new `main`. Only the files of the table above may have a line of both cycles. There must be no line in `silly_kicks/`, in the eight scripts and in the three corner scripts. A line there, or in another test file that this cycle changes, goes to the supervisor.
- [ ] **Step 3: Search again for each call of `read_parquet_file` in `scripts/`.** The campaign cycle changes readers. The calls on a staged table at 51003473 are the 17 of the eight scripts (Task 5), and `repackage.py`, which goes. A new call on a staged table goes to the supervisor with its line.
- [ ] **Step 4: The answers of the release.** Run `r2_chain2.py`, `r2_places.py` and `r3_places_sb.py` of the scratch folder on the clone at the new `main`, on both pandas, with `base`. They store the tables outside the repository. Task 7 compares with them. Their numbers must be those of the spec: 42 corners, 1,542 cases.
- [ ] **Step 5:** Make the branch `feat/one-id-form` (the yes of step 1). Copy the spec to `docs/superpowers/specs/2026-12-29-one-id-form-corners-design.md` and this plan to `docs/superpowers/plans/2026-12-29-one-id-form-corners.md`, each with its approved hash in the record.

### Task 1: The adapter and the check (spec 3.1, points 1 and 2)

**Files:** Create `silly_kicks/typed_ids.py`, `tests/test_typed_ids.py`. Modify `tests/test_public_api_examples.py:271` (`_PUBLIC_MODULE_FILES`): one name.

**Interfaces:** Produces:

```python
TEXT_ID_ENDINGS = ("game_id", "team_id", "player_id", "original_event_id")
def to_typed_ids(table: pd.DataFrame) -> pd.DataFrame: ...
def require_typed_ids(where: str, *tables: pd.DataFrame | None, **ids: object) -> None: ...
```

- [ ] **Step 1:** Write the test.

```python
SPELLINGS = {
    "int64": (pd.Series([7, 8]), ["7", "8"]),
    "Int64, above 2**53": (pd.Series([2**60 + 1, pd.NA], dtype="Int64"), ["1152921504606846977", None]),
    "float64": (pd.Series([7.0, np.nan]), ["7", None]),
    "float64, no id": (pd.Series([np.nan, np.nan]), [None, None]),
    "NaT, no id": (pd.Series([pd.NaT, pd.NaT], dtype=object), [None, None]),
    "string": (pd.Series(["7", pd.NA], dtype="string"), ["7", None]),
    "a number and a text like it": (pd.Series([7, "007"], dtype=object), ["7", "007"]),
    "two spellings": (pd.Series([7, "7"], dtype=object), ["7", "7"]),
    "category of ints": (pd.Series([7, None], dtype="category"), ["7", None]),
}

@pytest.mark.parametrize(("ids", "expected"), SPELLINGS.values(), ids=SPELLINGS)
def test_the_adapter_makes_the_form_that_the_check_asks_for(ids, expected):
    table = pd.DataFrame({"team_id": ids, "action_id": [0, 1]})
    before = table.copy(deep=True)
    with pytest.raises(TypeError, match="f: team_id is not in the one text form"):
        require_typed_ids("f", table)
    typed = to_typed_ids(table)
    require_typed_ids("f", typed, typed.iloc[:0], pd.DataFrame({"player_id": [None, None]}), None)
    assert [None if pd.isna(v) else v for v in typed["team_id"]] == expected
    assert typed["action_id"].tolist() == [0, 1]
    pd.testing.assert_frame_equal(to_typed_ids(typed), typed)
    pd.testing.assert_frame_equal(table, before)
```

- [ ] **Step 2:** Run it by path. Expected: red, `ModuleNotFoundError: No module named 'silly_kicks.typed_ids'`.
- [ ] **Step 3:** Implement the module. An id column is a column whose name ends with one of `TEXT_ID_ENDINGS`. A column is in the form if each value is a `str` or missing, and its dtype is `object` or the default text dtype of pandas 3. That holds for a column with no id and for a table with no rows too: `float64` and a time dtype are not in the form. `NaT` in an `object` column is not either. One question gives all of that: `infer_dtype(ids, skipna=True)` is `"string"`, or `"empty"` for an `object` column with no id. The nullable `string` is not in the form either, because it compares to `pd.NA`. For a category the categories are read. The adapter takes the text from `canonical_id_series` and gives `nan` for a missing id. A category stays a category, and a column in the form stays as it is. Both functions have an example that the doctest runs. The two messages, exact:

```text
{where}: {column} is not in the one text form of an id. Give each table to silly_kicks.typed_ids.to_typed_ids first.
{where}: {name} is not text. Give the text that silly_kicks.typed_ids.to_typed_ids makes of the id.
```

- [ ] **Step 4:** Put the module into `_PUBLIC_MODULE_FILES`. Run by path: `tests/test_typed_ids.py`, `tests/test_public_api_examples.py`, and the doctest of the module. Expected: all pass.

### Task 2: The event id, the made player ids and the stamps (spec 3.2, 3.3, points 4 and 5)

**Files:** Modify `silly_kicks/bridge.py:760-765` (`_with_typed_ids`), `silly_kicks/tracking/_snapshot.py:111-114`, `silly_kicks/keeper_identity.py:646`, `:702-715`, `:770-778`. Test `tests/test_bridge_actions.py:363-376`, `tests/tracking/test_snapshot.py:206-209`, `tests/tracking/test_keeper_placement_helpers.py:63-91`, `tests/keeper_identity/test_actor_bridge.py`, and one name in `tests/test_c4_import_edges.py:45` (`_NO_CONTAINER`): that list holds the root modules that a package imports, and `bridge.py` is the first one.

**Interfaces:** Consumes `to_typed_ids`. Produces `original_event_id` of `bridge.to_actions` as text for each provider, `player_id` of `snapshot_to_tracking_frames` as text where the snapshots have none, and `keeper_identity._holds_text(ids: pd.Series) -> bool`.

- [ ] **Step 1:** Write the tests.
  - `_assert_equal_but_the_id_form` of `test_bridge_actions.py` reads `(*_ID_KIND, "original_event_id")`, and it asks each id column for text: `assert {type(value) for value in actions[column].dropna()} <= {str}, column`.
  - `test_synthetic_player_id` asks for `["0", "1", "2", "3"]`.
  - `test_frame_bridge_stamps_real_id_onto_the_synthetic_keeper_row_and_is_pure` asks for `"902"`. `test_bridge_tolerates_a_dtype_incompatible_roster_id` makes the column `Int64` first, because a snapshot has no such column any more.
  - In `test_actor_bridge.py`:

```python
@pytest.mark.parametrize("real", [5551, "5551", 5551.0])
def test_a_real_id_goes_into_a_column_of_text_as_text(real):
    """A column that holds text ids keeps one form (ADR-155), for each spelling of the real id."""
    frames = _frames(["0", "1", "2"], [False, True, False])
    actions = pd.DataFrame({"action_id": [1], "player_id": [real], "team_id": [100]})
    assert apply_actor_identities_to_frames(frames, actions)["player_id"].tolist() == ["0", "5551", "2"]
```

- [ ] **Step 2:** Run the four files by path. Expected: red, 9 cases (dry run). 5 in `test_bridge_actions.py` (4 for Wyscout, 1 for GS), `test_synthetic_player_id`, the test of the stamped keeper, and the cases `5551` and `5551.0` of the new test. Its case `"5551"` passes, because the text goes in as it is.
- [ ] **Step 3:** Implement. `_with_typed_ids` returns `to_typed_ids(actions)`: that is the one place where GS and Wyscout get their other ids. The made ids are the text of 0, 1, 2 …, in an `object` column. Two functions of `keeper_identity` write a real id over a made one. They write `canonical_id(id)` where the column holds text, and else the id as it is. Two texts name the old type and change with it: the docstring at `_snapshot.py:34-35` ("synthetic sequential text") and the comment at `keeper_identity.py:718` ("where ids are text"). A column holds text if `infer_dtype(ids, skipna=True)` is `"string"`.
- [ ] **Step 4:** Run by path the files of this task in "The test files that a task runs". Expected: all pass.

### Task 3: `corners` reads the one form alone (spec 3.4, 3.5, 4)

**Files:** Modify the seven files of `silly_kicks/corners/`. Create `tests/corners/test_id_form.py`. Modify `tests/id_gate/_population.py` (`STRICT_PACKAGES`), `tests/test_typed_ids.py` (the names), nine files of `tests/corners`: `test_corner_column_liveness.py`, `test_effectiveness.py`, `test_encode.py`, `test_encode_flags.py`, `test_frame_snapshots_relation.py`, `test_identify.py`, `test_keeper.py`, `test_nan_safe_frames.py`, `test_windows.py`. Outside: `tests/spadl/test_restart_kicks.py`, `tests/invariants/test_action_with_no_time.py`, `tests/scripts/test_train_corner_routines.py`, `tests/test_whole_microseconds.py`, `tests/spadl/test_goal_with_no_time.py`, `tests/test_scale_guards.py`, `tests/sb360/_entries/_boundary.py`.

**Interfaces:** Consumes `to_typed_ids` and `require_typed_ids`. Produces, in `tests/id_gate/_population.py`:

```python
#: The packages that read the one text form of an id and refuse another (ADR-155).
STRICT_PACKAGES = ("silly_kicks.corners",)
def is_strict(key: str) -> bool: ...  # an entry of the population is of a strict package
```

- [ ] **Step 1: The refusals.** `tests/corners/test_id_form.py` has one dictionary `TABLES` of made tables in the one form: `corners`, `frames`, `contacts`, `gi`, `actions`, `features`, `chance_quality`, `keeper`, `events`, `possessions`. The frames and the corner come from `tests/corners/test_keeper.py`, the SkillCorner tables from `tests/spadl/test_restart_kicks.py`. `CALLS` gives each public function of `corners` with an id a call whose arguments are names of `TABLES`. `_tables(call)` picks them by the signature.

```python
@pytest.mark.parametrize(("call", "name"), [(call, name) for call in CALLS for name in _tables(CALLS[call])])
def test_a_whole_number_id_is_refused_and_the_adapter_is_named(call, name):
    tables = _tables(CALLS[call])
    with pytest.raises(TypeError, match=r"game_id is not in the one text form .* silly_kicks\.typed_ids\.to_typed_ids"):
        CALLS[call](**tables | {name: tables[name].assign(game_id=7)})

def test_no_public_function_is_left_out():
    entries = [e for e in derive_population().entries if e.module.startswith("silly_kicks.corners.")]
    reads_no_id = {"reflect_corners_to_canonical_side"}
    assert {e.owner[1] if e.owner else e.name for e in entries} - reads_no_id == {c.partition(":")[0] for c in CALLS}
```

  The cases: `identify_corners` with `events`, `possessions` and `gi`; `add_corner_windows` with 4 tables; `add_corner_gk` with 3; `compute_corner_chance_quality` and `aggregate_chance_quality_by_feature` with 2 each; `compute_corner_gk_coverage`, `cluster_corner_routines`, `compute_corner_routine_features`, `compute_corner_run_encoding` and `FrameSnapshots` with 1 each. The refusal of a number as the team argument stands in `test_the_frames_hold_text_ids` of `test_frame_snapshots_relation.py`, with the five dtypes of the frames.
- [ ] **Step 2: The marks of a missing id.** One or more rows for each place of spec 3.4. The two places of `identify_corners` that a corner with no game reaches are not here, because the function raises before (see below). A row has the call, the ids that get lost, and values of the last row of the answer. The table of the corners has the corner two times. The lost ids get the two marks in turn, so two tables hold two marks, and the two corners of one table too. Each row runs for the 9 pairs of `nan`, `None` and `pd.NA`.

| Call | The ids that get lost | The answer |
|---|---|---|
| `add_corner_windows` | the game of the corner and of the token | `first_possession_time` 10.0, `first_contact_time` missing |
| `add_corner_windows` | the kicker | `first_contact_time` 11.5 |
| `add_corner_windows` | the player of the contacts and of the frames | `winner_team_id` missing |
| the picture of a StatsBomb corner, and a team at two times | the team of the corner and of the frames | `t_init` missing, no snapshot |
| the same | the event of the corner and of the picture | `gk_setup_source` `no_tracking` |
| the same | the player `a1` in the frames | 4 players at the two times, as with the id |
| `identify_corners`, SkillCorner | the game of the possession before the corner | `t_kick_earliest` missing |
| `identify_corners`, SkillCorner | the event of the actions and of the possessions | `t_kick_latest` missing |
| `compute_corner_chance_quality` | the game of the corner and of the actions | `n_shots` 0, `n_goals` 0 |
| `compute_corner_chance_quality` | the game of one of two shots; the corner and the other shot have theirs | `n_shots` 1, `n_goals` 1 |
| `aggregate_chance_quality_by_feature` | the game of both tables | `weighted_mean_n_shots` 3.0 |
| `compute_corner_gk_coverage` | each game | `n_corners` 2 in one row |
| `add_corner_gk` | the game of the corner and of the actions | `gk_setup_source` `no_tracking`, `gk_intervention` missing |
| `add_corner_gk` | the team of the corner | `gk_setup_source` `direction_unresolved`, `gk_intervention` missing |
| `add_corner_gk` | the game of the actions; the team of the actions (2 rows) | `gk_intervention_type` `none` |
| `add_corner_gk` | the team of the other keeper | `gk_setup_source` `keeper_ambiguous` |
| `add_corner_gk` | the player of the keeper | `gk_setup_source` `keeper_ambiguous`, `gk_detected_fraction` missing |
| `add_corner_gk` | the team of the attacker `a1`; the player of `a1` (2 rows) | `gk_setup_n_attackers_within_2m` 0 |

  The values are those of 4.166.0, but for two answers that ADR-155 changes: the contacts of a corner whose game is `None`, and a corner with no team on pandas 2. The dry run gave the table to both libraries: 3 of the 180 cases differ for the game `None`, and 9 more on pandas 2 for the corner's team. No other case differs. With no id lost each row has another answer. Three rows are the exception: the kicker, the join of the chances and the second player of a pair. There a missing id must change nothing. The rows with a lost team in the frames of `add_corner_gk` also hold the directions of a period: the team of the corner keeps its direction beside a player row with no team. A corner with no game raises `IntCastingNaNError` in `identify_corners`, as in 4.166.0: `r2_places.py` holds that (Task 7).
- [ ] **Step 3: The names.** In `tests/test_typed_ids.py`:

```python
#: The names with ``_id`` in a strict package that are numbers. A column of ids with another ending joins the rule.
NUMBERS = {"action_id", "actiontype_id", "cluster_id", "corner_id", "frame_id", "period_id", "type_id"}

@pytest.mark.repo_guard
@pytest.mark.parametrize("package", STRICT_PACKAGES)
def test_each_id_name_of_a_strict_package_is_read_or_is_a_number(package):
    folder = pathlib.Path(str(importlib.import_module(package).__file__)).parent
    names = {n for path in folder.rglob("*.py") for n in re.findall(r"\b\w*_id\b", path.read_text(encoding="utf-8"))}
    assert {n for n in names if not n.endswith(TEXT_ID_ENDINGS)} == NUMBERS
```

  The spec names six of the seven. `actiontype_id` is the number table of the SPADL configuration, and the test reads each word of the source, so it stands there too.
- [ ] **Step 4:** Run `tests/corners/test_id_form.py`, `tests/test_typed_ids.py` and `tests/corners/test_frame_snapshots_relation.py` by path. Expected: red. The dry run had 38 cases on pandas 2.3.3 and 29 on 3.1.2:
  - the 20 cases of step 1 and the 5 of `test_the_frames_hold_text_ids`, because nothing is refused;
  - the names test, because the package still names the functions of `id_compat`;
  - of the marks, the 3 cases of the lost game in which the second mark is `None`, and on pandas 2 the 9 cases of the corner's team. These two answers are the change of ADR-155. **The other cases of the marks pass before the change and after it: they hold the answers of the release.** Step 2 says why each can fail, and step 9 shows it for seven of the places.

  Then add the two lines on a corner table with no game to `test_direct_corner_encodes_short_is_nan` in `test_encode.py`, and run that file by path. Expected: red, 1 case, because the output has `game_id` as `float64`.
- [ ] **Step 5: The check.** `require_typed_ids(<name>, <each table>)` is the first statement of `identify_corners`, `add_corner_windows`, `FrameSnapshots.__init__`, `compute_corner_run_encoding` (the corners; `FrameSnapshots` reads the frames), `add_corner_gk`, `compute_corner_gk_coverage`, `compute_corner_chance_quality`, `aggregate_chance_quality_by_feature`, `cluster_corner_routines` and `compute_corner_routine_features`. The team argument of `FrameSnapshots` is checked in the one method that `nearest`, `shown`, `canonical` and `canonical_pair` go through. **`compute_corner_run_encoding` also gives its table to `to_typed_ids` at its end** (spec 3.4). It is the one function of the package that builds an id column from rows without a dtype.
- [ ] **Step 6: The compares.** Each `canonical_id`, `canonical_id_series` and `ids_match` of the package goes, with the imports of `id_compat`. In their place stands the operator on a Series. Five places need care:
  - `_windows.py`: a helper `_mark(game)` gives `pd.NA` for each missing game, before the key of the token dictionary and before the test `is None`.
  - `_keeper.py:112-113`: a corner with no team leaves before the merge (`own.dropna(subset=["own"])`), so its answer stays missing and never `none`. Then `pairs["own"] != pairs["team"]` stands in the place of `.ne`, which raises for `pd.NA` on pandas 2.
  - `_keeper.py:207-208`: the team and the player of the frames stay `object` columns (`astype(object)`), so a category in the frames gives the same compares.
  - `_keeper.py:158-163`: the split of a corner table into its games counts the groups of its own `groupby(game, dropna=False, observed=True)` (`ngroups`). Two other forms count too many games, and the function then calls itself with the same table without an end: `nunique(dropna=False)` counts two marks of a missing game as two games, and without `observed=True` pandas 2 counts each category, also one with no row.
  - `_identify.py:170`: the line that makes `original_event_id` canonical goes. The output keeps the mark of the actions (spec 4).
  - The seven functions outside `corners` that read an id stay as they are, and `corners` calls them as today (spec 3.4).
- [ ] **Step 7: The made tables of the tests.** The nine files of `tests/corners` and the seven files outside get text ids, or the adapter where a table comes from a shared builder: `_corners` and `_corner_chances` of `test_action_with_no_time.py`, the two calls of `_boundary.py`. One present test also gets a new input: `test_each_game_of_a_table_has_its_own_frame_rate` runs each of its two orders of the frames with the games as text and as a category. It passes on 4.166.0 and holds that answer. No asserted value of a corner changes in this task. If one does, stop. **These checks of 4.166.0 go, and each has a holder.** No other check goes:

  | Check that goes | What it held | Its holder |
  |---|---|---|
  | `test_effectiveness.py`: `test_a_missing_game_id_matches_no_game` | a corner with no game has no shot; a shot with no game counts for no corner, and the other shot counts | the two rows of `compute_corner_chance_quality` in step 2, for each mark |
  | `test_effectiveness.py`: the second half of `test_a_shot_of_another_game_counts_for_no_corner` | the game 7 and the game `"7"` are one | the refusal of step 1, for the corners and for the actions |
  | `test_encode.py`: the case `team_id` of `test_an_id_spelled_two_ways_in_the_frames_gives_the_same_run_vector` | a team with two spellings is one | the refusal in `test_the_frames_hold_text_ids`, and the row "two spellings" of Task 1. The case `period_id` stays |
  | `test_frame_snapshots_relation.py`: `test_a_team_spelled_two_ways_is_one_team` (8 cases) | four dtypes and two spellings of the argument give one answer | `test_the_frames_hold_text_ids`: text and a category give the answer, and each other dtype and a number as the argument are refused |
  | `test_restart_kicks.py`: the case "number ids" of `test_the_corner_table_does_not_depend_on_the_form_of_its_inputs` | possessions with a number game give the same table | the refusal of step 1, `identify_corners` with `possessions` |
- [ ] **Step 8:** Run by path the files of this task in "The test files that a task runs", and the doctests of `silly_kicks/corners` and of `silly_kicks/typed_ids.py`. The CI runs no doctest of a file `_*.py`, so this step alone runs the examples of `corners`. A table with text ids prints one space narrower than one with numbers, and three examples of `_encode.py` change for that. `test_action_with_no_time.py` runs alone (4 minutes and 34 seconds on pandas 2.3.3 and 6 minutes and 10 seconds on 3.1.2 in the dry run). Expected: all pass, and the lock file of SB360 has no changed row.
- [ ] **Step 9: Show each guard with one fault, one at a time, and take it back.** The dry run had these reds on pandas 2.3.3. It also showed the first two rows, the fourth row, the fifth row and the last four on 3.1.2, with the same numbers. If the fifth fault is no `observed` at all, as before the repair, its case is red on 2.3.3 alone, because pandas 3 leaves such a category out by default:

  | Fault | Red |
  |---|---|
  | the check takes each column with no id (`or pd.isna(read).all()`) | the cases `float64, no id` and `NaT, no id` of Task 1, and `test_direct_corner_encodes_short_is_nan` |
  | the run encoding gives its table as pandas makes it | `test_direct_corner_encodes_short_is_nan` |
  | `own` keeps its rows with no team before the merge at `_keeper.py:112`, with `!=` or with `.ne` | the 9 cases of the corner's team |
  | the split of a corner table counts its games with `nunique(dropna=False)` | the 6 cases of the lost game of `add_corner_gk` with two different marks, each with a `RecursionError` |
  | the split of a corner table counts a category with no row (`observed=False`) | `test_each_game_of_a_table_has_its_own_frame_rate`, with a `RecursionError` |
  | no `_mark` in the two keys of the token | the 6 cases of the lost game with two different marks |
  | no check in `cluster_corner_routines` | its case of step 1 |
  | a name `keeper_id` in a file of the package | the names test |
  | `_attacks_rtl` gives a missing team a direction | the 9 cases of the corner's team |
  | the second count of the keepers, for `gk_detected_fraction`, counts a missing player as one | the 3 cases of the keeper's player with one mark |
  | an action with no game takes the game of the next row in `compute_corner_chance_quality` | the 9 cases of the one shot with no game |
  | a player row with no team ends the directions of its period in `_read_directions` | the 18 cases of `add_corner_gk` with a lost team in the frames |

### Task 4: The id gate (spec 7, point 9)

**Files:** Modify `tests/id_gate/_inputs.py:23`, `:418`, `:473`, `test_id_gate.py:34`, `:69-93` and one new test, `still_red.txt` (the row `identify_corners` / `2-game` goes), `test_missing_value_gate.py:75`, `test_key_spelling_gate.py:42`.

**Interfaces:** Consumes `STRICT_PACKAGES`, `is_strict`. Produces `REFUSED = ("2-game", "2-team", "2-player", "pdna-game", "pdna-team", "pdna-player")` in `test_id_gate.py`.

**The runs of this task name cases, not whole files.** The whole gate is too long for the 10 minutes of a local run. In the dry run four of the six files in one run reached 11% in 580 seconds, with other work on the machine. The CI runs all six whole. A local run has these cases:

| File | `-k` |
|---|---|
| `test_id_gate.py` | `corners or typed_ids or lists_only_shrink or lost_its_check or rule_1 or rule_3` |
| `test_missing_value_gate.py` | `corners or typed_ids or count_of_cases or names_a_case` |
| `test_key_spelling_gate.py` | `corners or typed_ids or count_of_cases` |

- [ ] **Step 1:** Run each row on the branch, before a change of the gate. Expected: red, on both pandas 6, 31 and 7 cases (dry run). In the second and in the third file one case is the pinned count. The others have two causes. The first call of the five functions of `corners` that the gate can call is refused. The gate has no value for the parameter `table` of the adapter.
- [ ] **Step 2:** Write the test of the planted fault.

```python
@pytest.mark.parametrize("key", [e.key for e in RUNS if P.is_strict(e.key)])
def test_the_gate_sees_a_strict_function_that_lost_its_check(key, monkeypatch):
    refused = {v for v, o in V.run_entry(BY_KEY[key], only=REFUSED).cases.items() if by_contract(key, v, o)}
    monkeypatch.setattr(importlib.import_module(BY_KEY[key].module), "require_typed_ids", lambda *_, **__: None)
    cases = V.run_entry(BY_KEY[key], only=REFUSED).cases
    assert refused == set(cases) and len(case_violations(key, cases, {})) == len(refused) > 0, cases
```

  Run it with the name `REFUSED` in the file and with no other change of the gate. Expected: red, 5 cases on both pandas (dry run), because no case counts as a refusal.

- [ ] **Step 3:** Change the gate.
  - `_inputs.resolve` gives each table of a strict entry to the adapter, and the builder of `corners` in `build_value` gives its actions to it. The parameter `table` of the adapter gets `fixture("SP")`.
  - `by_contract` takes an outcome that starts with `R:TypeError@typed_ids.py:` for a case of `REFUSED`, for an entry of a strict package alone.
  - `case_violations` adds a rule: a case of `REFUSED` of a strict package that is equal is a violation, "rule 5: {key} / {v} is equal, and a strict package must refuse it".
  - `STILL_RED_CEILING` goes from 59 to 58. The pinned counts go from 944 / 14 to 946 / 14 and from 665 / 12 to 659 / 15. If a count of the branch is another one, stop: the numbers are those of the trial.
- [ ] **Step 4:** Run each row of the table, one at a time, on both pandas. Expected: all pass. In the dry run each row took less than 10 minutes, and the four pinned numbers of step 3 stood on both pandas.

### Task 5: The shared reader gives the one form (spec 5, point 7)

**Files:** Modify `scripts/_driver_sources.py:99-104` (`read_dataset_parquet`), and the calls of `read_parquet_file` on a staged table in: `_two_arm_trainer.py:698-709` (2), `check_stage1_argmax.py:201`, `:243`, `:249` (3), `measure_box_constant_delta.py:299`, `:302` (2), `measure_f1b_feature_delta.py:380`, `:384` (2), `train_ghost_gk.py:1053`, `:1059` (2), `train_ghost_outfield.py:601`, `:607` (2), `train_gk_retention.py:287` (2), `train_receiver_model.py:626` (2). Test `tests/scripts/test_driver_sources.py`.

**Interfaces:** Consumes `to_typed_ids`. `read_dataset_parquet(path: str | os.PathLike) -> pd.DataFrame` keeps its signature. Its import of `silly_kicks` stands inside the function, as the other imports of the library in that module do.

- [ ] **Step 1:** Write the test.

```python
def test_a_staged_table_comes_in_the_one_id_form(tmp_path):
    """A store of an earlier release holds the event id of Gradient Sports as a number."""
    path = tmp_path / "gradientsports__1.parquet"
    pd.DataFrame({"game_id": ["1", "1"], "original_event_id": [71, 72], "action_id": [0, 1]}).to_parquet(path)
    table = S.read_dataset_parquet(path)
    assert table.to_dict("list") == {"game_id": ["1", "1"], "original_event_id": ["71", "72"], "action_id": [0, 1]}
```

- [ ] **Step 2:** Run the file by path. Expected: red, 1 case: the event ids come back as the numbers 71 and 72.
- [ ] **Step 3:** Change the reader alone. Run `tests/scripts/test_train_receiver_model.py` by path. Expected: red, 2 cases, because the trainer reads text and its comparison tool still reads the number. This is the proof that the eight scripts must move too.
- [ ] **Step 4:** Change the calls of the eight scripts. The 4th call of `check_stage1_argmax.py` (line 427) reads a shard of the script itself, and it stays. An import of `read_parquet_file` with no other use goes.
- [ ] **Step 5:** Run by path the two files of this task in "The test files that a task runs". Expected: all pass. The CI runs the test files of the eight scripts.

### Task 6: The records and the documents (spec 2.2, point 6, section 11)

**Files:** Create `docs/superpowers/adrs/ADR-155-a-calculation-reads-one-id-form.md`. Modify ADR-019, ADR-142, `docs/context/corners.md`, `ingest.md`, `id-compat.md`, the three how-to files, `docs/PRIVATE_CONSUMERS.md`, `CHANGELOG.md`, `TODO.md:61`, `AGENTS.md:97`.

- [ ] **Step 1: ADR-155,** 60 to 80 lines, in the format of ADR-153. The decision: a calculation reads one id form, text or missing; the bridge gives it, one adapter makes it, a strict package refuses another. It also holds:
  - the rule by name, with its limit;
  - the rule for a missing id, with the table of the compares;
  - the rule of the text dtype, also for a column with no id and for a table with no rows, with its ground: pandas does not merge another dtype with text. `NaT` is no mark of an id;
  - the refusal in the id gate;
  - the order of the nine cycles;
  - the other ways of the points 1, 3 and 4 of the spec, each with its ground;
  - the consequence for a caller with number ids.

  It amends ADR-019 and ADR-142, and each of them gets a line in its table that names it.
- [ ] **Step 2: The three how-to files.** Each keeps its rule for the packages that did not move, and gets the one of a strict package:
  - `corpus-drivers-runbook.md:131`: "5. Read a staged table with `_driver_sources.read_dataset_parquet`: its ids are text. Give any other table to `typed_ids.to_typed_ids` before a strict package (`corners`) reads it (ADR-155). Route the ids for each other package through `id_compat`. Add a `tests/scripts/test_*` guard."
  - `construct-validity.md:74`: "routing all ids through `id_compat` (never raw `str()`/`==`); a strict package (`corners`) takes tables of `typed_ids.to_typed_ids` (ADR-155)."
  - `mcp.md:66`: the same clause at the end of the sentence.
- [ ] **Step 3: The context files.** `corners.md`: each id is text or missing, a public function refuses another form, and the adapter goes before the first call (4 lines). `ingest.md`: the event id of GS and Wyscout is the text of the converter's number. `id-compat.md`: the strict packages stand outside this contract, and the cycles that follow. `PRIVATE_CONSUMERS.md`: two rows in its table "Public output value changes". One is for the event id of GS and Wyscout in `bridge.to_actions`. The other is for the made player ids of a snapshot, with the stamp of a real id.
- [ ] **Step 4: `AGENTS.md:97`.** The bullet becomes (the dry run measured the file with it: 28,224 of 28,228 bytes):

```text
- **Dtype-safe ids** — `corners` is STRICT: text or missing (`typed_ids.to_typed_ids`), plain `==` on a Series (ADR-155). Elsewhere never raw `==`/`!=` on ids, an unaligned merge, or `astype(str)` on a key. Use `silly_kicks.id_compat` (`ids_equal`/`ids_differ`/`ids_match`/`same_id`/`align_join_keys`/`restore_id_dtype`/`canonical_id[_series]`); guard `validate_id_dtypes`; gated by `PUBLIC_ID_SCALAR_ENTRIES` and the id gate. AST lint DELETED. (ADR-019/043; `docs/context/id-compat.md`)
```

- [ ] **Step 5: `TODO.md:61`.** The row "The game-key class" becomes one row: "**Id cycles 2 to 9: each package reads the one text form of an id**", Monstah, `silly-kicks` (ADR-155). It names the order of the cut: 2 the converters, the readers and the three schemas; 3 the packages that read frames; 4 the packages that read events; 5 `atomic`, `vaep`, `win_probability`, `xthreat`, `calibration`; 6 the enrichers of `tracking`; 7 its models and engines; 8 its low modules, `keeper_identity` and the core of `spadl`; 9 `id_compat`, the two spelling gates and `still_red.txt` go. It keeps the owner's ruling on the rows of `still_red.txt` (41 are left), and it says that each cycle has its own spec.
- [ ] **Step 6: `CHANGELOG.md`.** An entry under `### Changed (behaviour notice)`. It says for each row of the table in spec 4 what a caller must do:
  - the event id of GS and Wyscout;
  - the made ids of a snapshot, with the tie by the lowest id;
  - the stamped ids;
  - the `TypeError` of `corners`, with the one call that repairs it, also for a column with no id and a number dtype, and for `NaT`;
  - the row order for whole-number games;
  - the three answers for a missing id;
  - the mark in `original_event_id`.

  Then `### Added`: the module. The number of the release is claimed in Task 9, step 1.
- [ ] **Step 7:** Count the bytes of `AGENTS.md` with LF: at most 28,228. The bullet has at most 600 characters. The guards of Task 9 read these files.

## Phase B: the proof

### Task 7: The chain on the committed matches (spec 9.3, 9.4, 9.6)

The scripts stand outside the repository (`idspec/`), and they ran for the spec: `r2_chain2.py` `f9b49551e151ba53` (it reads `r2_chain.py` `63123d66d0d52dd5`), `r2_places.py` `8372b3ba5054b18f`, `r3_places_sb.py` `6191d50aa512d2a1`, `r2_store.py` `257efbfca4e1852a`. **A red here stops the line.**

- [ ] **Step 1:** `r2_chain2.py` with `new`, on the branch, on both pandas, against the tables of Task 0. DFL, SkillCorner, GS and StatsBomb, with planted corners, claims and shots. The bridge tables go in with no adapter. Bars:
  - each of the 24 tables is equal, but for the marks of `original_event_id` in the output of `identify_corners` and the type of the GS event id;
  - each provider has corners: 4, 22, 12 and 4;
  - the columns with a value are not fewer than these: `identify_corners` 20 of 20, windows 27 of 29, keeper 45 of 51, coverage 5 of 5, chance quality 4 of 6, run encoding 5 of 83.
- [ ] **Step 2:** `r2_places.py` and `r3_places_sb.py` with `new`. Bar: of the 1,542 cases with a missing id, 15 change on both pandas, for the game `None`. On pandas 2, 18 more change, for a corner with no team. No other answer changes. The 24 cases of `identify_corners` with no game raise in both.
- [ ] **Step 3: Wyscout.** The check takes the actions of the made match of the tests, as the bridge gives them.
- [ ] **Step 4: The stored form.** `r2_store.py`: the committed match of each provider through the writer and the shared reader, on both pandas. Bar: the check takes each table, and the one column that differs from the release is the GS event id.
- [ ] **Step 5:** The record: each command, its output file and its hash.

### Task 8: The count on the standing sample (spec 9.5)

The owner's yes to the spec covers this one run, with its copy of the tree. It is the only act on the DGX.

- [ ] **Step 1:** Write `count_corners.py` outside the repository, on the frame of `step_t10.py`: `run --tree T --out O --workers W [--only k]` and `compare --base O1 --new O2`. For a match it reads the typed tables one time, and it runs the chain of Task 7 with no planted row and with no adapter. It stores the tables under `~/sk-extra/`. `compare` reads ids as text and gives sums alone. The supervisor reads the script and its hash before the run.
- [ ] **Step 2:** The matches: the 47 of `sample_items.txt` (`a57b3b140acd47d7`: 30 SkillCorner, 7 DFL, 10 GS) and the 10 StatsBomb matches of `sample_events.json` (`a80552ee7e3b0442`). No other match, and no run over the whole corpus.
- [ ] **Step 3:** The tree of `main` (Task 0) and the tree of the branch go as two archives over `ssh` into `~/sk-extra/idform/`. No push. The interpreter is the one of the first builder with `-B`, at `nice -n 19`. The cache of numba and the temporary files stand in `~/sk-extra/`. No file goes into another folder.
- [ ] **Step 4:** One match of each provider with `--only`, in both trees. The command, the matches and the time of a first match go to the supervisor. The full count waits for the supervisor's word.
- [ ] **Step 5:** The count. Bars, written before the run:
  - 0 refusals, and 0 different values when ids are read as text;
  - each provider has corners. The report gives their count, and for each table the columns that hold a value;
  - over the three providers with tracking, at least one corner has a winner, a keeper place at the kick and a run that is not zero.

  If one of these is absent, the count is no proof, and the supervisor hears it. No second run with a changed bar.
- [ ] **Step 6:** The record gives sums alone, with the word "exploratory" and the version of pandas on the DGX. If a file of `silly_kicks/` changes after the count, the supervisor hears it before the commit gate, with what the change can move.

### Task 9: The guards, the reviews and the CI (spec 10, steps 6 to 9)

- [ ] **Step 1: The number of the release.** The commit is prepared from here on. The number is a minor one, 4.167.0 and PR-S233 if they are free then. It goes into `silly_kicks/_version.py`, the CHANGELOG, the summary of `TODO.md`, and `uv.lock` by its tool. The title is `feat!`, and the CHANGELOG says that the release breaks. The step comes first. So each check of this task reads these four files: the lint, the guards, the frozen diff of the reviews, `/final-review`, `/c4` and the CI. If another cycle takes the number before the commit, the four files change, and step 7 holds.
- [ ] **Step 2:** The lint trio at CI scope. The lines by group with `git diff --numstat` against `main`, set beside the stops.
- [ ] **Step 3:** The guards of the repository, once, by path, on both pandas. The last build had 149 files and took 9 minutes and 30 seconds. The list comes from the command in `docs/context/ci.md` on the finished tree. The list and its output go into the record.
- [ ] **Step 4:** The reviews of A, B and the supervisor. Each reads a frozen diff with its hash. One answers file for each reviewer. The builder answers each finding with a fix or with its ground. A disagreement of A and B goes to the owner.
- [ ] **Step 5:** `/final-review` and `/c4`, each with a written record that the supervisor reads. The description of `corners` in `docs/c4/architecture.dsl` names no id form today, so the text changes only if the skill finds it wrong.
- [ ] **Step 6: Owner's gate: commit, push and draft for the CI.** One full CI run of the finished tree on a throwaway branch with a draft pull request. A failed test or check stops the line. A failure of a runner with no test result may start again one time, and it is reported.
- [ ] **Step 7:** If a file changes after step 6, the full CI runs again on the new tree. That is a new question to the owner. The commit never holds a tree that had no full CI run.

## Phase C: the release

### Task 10: The gates (spec 10, steps 10 to 13, point 8)

- [ ] **Step 1: Owner's gate: the commit** of the tree that the CI ran on. The question names the lines by group, and that the spec and this plan are in it.
- [ ] **Step 2: Owner's gate: the push and the pull request** to `main`.
- [ ] **Step 3: Owner's gate: the merge,** when the CI is green. The draft closes and the throwaway branch goes with its own word.
- [ ] **Step 4: Owner's gate: the tag,** and with it the release on PyPI, after a green CI of `main`.
- [ ] **Step 5:** The memory records and the notice to the lakehouse: nothing to do there in this cycle (spec 4).

An answer is used up by its act.

## Self-check of this plan against the spec

| Spec | Task |
|---|---|
| 1, 2.2 | 1 to 6 |
| 2.3 | Global Constraints; the seven functions: 3 step 6 |
| 3.1, points 1, 2 and 3 | 1, 3 steps 2, 3 and 6 |
| 3.2, 3.3, points 4 and 5 | 2 |
| 3.4 | 3: the check in step 5, each place in step 2 |
| 3.5 | 3 step 7, 2 step 1 (`test_keeper_placement_helpers.py`), 4 |
| 4 | 1 to 3, and 6 step 6 for the words |
| 5, point 7 | 5, 7 step 4 |
| 7, point 9 | 4 |
| 8 | "The files", 0 steps 2 and 3 |
| 9 | 1 to 5 (the tests), 7, 8. No fit: Global Constraints |
| 10 | 0, 9, 10 |
| 11 | "The sizes", 9 step 2 |
| 12 | 3 step 9 for the forbidden compares; 0 step 2 for the base that moves |
| points 6 and 8 | 6, 9 step 1 |
