# A keeper save belongs to a keeper: implementation plan

> **For the builder:** execute this plan with `superpowers:executing-plans`, in one session. The owner's standing rules ban subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** In the Gradient Sports and the SkillCorner actions a save, a claim and a pick-up belong to a keeper of the match. The saves that the Gradient Sports converter leaves out come, and the false ones go.

**Architecture:** Both converters get the keepers of the match as a required keyword, and the bridge hands them over from the typed table `players`. In the Gradient Sports converter one function, `_touch_actions`, reads the events before the exclusion filter and says what each rebound and each receipt is. In the SkillCorner converter the rule stays in `infer_keeper_saves`.

**Tech Stack:** Python 3.10 to 3.12, pandas 2.3.3 and 3.1.2, numpy; the DGX for the count on the sample and for the staging; HF Jobs (`scripts/hf_jobs`) for a fit.

**Spec:** `docs/superpowers/specs/2026-12-28-keeper-saves-of-a-keeper-design.md` (scratch: `SPEC_SAVES_r3.md`, 144d9128bc6981f7). Read the section that each task names. Where this plan and the spec differ, the spec wins and the difference goes to the supervisor.

**Status:** Round 3, after two rounds of reviews and the owner's answer on points 3 and 4. The owner approved the spec on 2026-12-28 with the first form of each part and the seven smaller choices, and this plan is for these forms. That word approves no commit, push, upload, job or delete. No build before L3 is merged.

**Words of this plan**

- "GS", "SC", "the sample", "rebound", "`IT` event" and "outfield player" have the meaning of the spec.
- A "possession event" is a row with a `possession_event_type`. "Voided" is a row with `nonEvent` true.
- "By path" means the named test files alone, on both pandas.
- A "guard" is a test whose result is the one of today. Its task names the fault that shows that it works.
- The line numbers are those of the open tree of L3 on 2026-12-28. The builder reads them again after the merge.

## Global Constraints

- One feature branch, `fix/keeper-saves-of-a-keeper`, off `main` after the merge of L3. No worktree. No second base.
- **No `git commit`, push, pull request, merge, tag, job, upload, download, install or delete without the owner's own word in the builder's session**, asked as a dialog. A message of a peer is never that word.
- The supervisor reads the text of each question and its hash first. A question holds at most 2,000 characters.
- A red with no known cause, and each failed gate, goes to the supervisor before a fix.
- Never the full suite and never a test directory, on any machine. CI runs the whole files.
- The lint trio at CI scope with the real exit codes: `ruff check`, `ruff format --check`, `pyright`. Never hold a file list for ruff in a shell variable.
- Counts on the standing sample alone. No value of a single match of 2025/26 goes into a message, a report or a committed file. Each number says "exploratory".
- Each comparison of ids goes through `silly_kicks.id_compat` (ADR-019). No converter changes a `player_id` or a `team_id` (ADR-001).
- `TODO.md` gets no new row. `AGENTS.md` has 2 bytes left under its limit, so it gets no new text.
- STE prose. Committed text says "the owner". No message id, no finding id and no section of the spec goes into the library, the tests or the docs.

## Review Focus

The spec implies these cases and has no test row for them. The most likely comes first. Each has its test in the task that owns the code.

1. **Events in another order than the one of the match.** The rule reads the event before and the event after, and it runs before the sort of today. The same events in any order give the same actions: `test_the_order_of_the_input_does_not_matter` (Task 3).
2. **An `IT` event of a keeper that holds a foul.** The receipt becomes an action, and the foul on it becomes its own row, as at each other action: `test_a_foul_on_a_receipt_that_becomes_an_action` (Task 3). Today both are missing. The sample has none.
3. **A saved shot that names an outfield player** (1 on the sample). The receipt of that player is no save. A rebound of a keeper directly after it is a save with `success`: a case of `test_a_receipt_after_a_saved_shot` and one of `test_the_result_of_a_rebound_of_a_keeper` (Task 3).
4. **An event with no player or no team.** It is no keeper and no own side, and it raises nothing: a case of `test_a_rebound_of_an_outfield_player` (Task 2) and one of `test_a_receipt_after_a_saved_shot` (Task 3).
5. **One id in the place of a set:** `goalkeeper_ids="1001"` would read as four ids of one digit. It raises, as `None` does: a case of `test_the_keepers_are_asked_for` (Task 1).

## What the spec does not hold

Six points. The supervisor ruled on 1, 2, 5 and 6 on 2026-12-28 and told the owner, who can overrule each ruling. Points 3 and 4 decide what a user of the library gets, so the owner decided them.

1. **One more direct caller.** `docs/examples/gradientsports_wc2022_walkthrough.py` calls the GS converter and makes its input by itself. With the required keyword this script stops, and `tests/test_examples_run.py` runs it. Task 1 repairs it: about 5 lines by estimate. The approved text of the spec stays. Its copy in the tree gets this as one clause, and a file of changes beside the scratch copy names that line.
2. **The two ranges in the text of that script,** recall 0.80 to 0.91 and precision 0.46 to 0.64, over all 64 matches. The new rows can move them. No run reads the 64 matches. Task 7 gives the two values for the 10 matches of the sample, on `main` and on the build.
3. **A set of keepers that names nobody of the match** gives no save, no claim and no pick-up. The converter warns one time, as it does for an empty set: the rule is that no given keeper is a player of the events. An extract of a match in which no keeper has an event warns too. Task 7 counts how many of the 40 matches would warn.
4. **A rebound with a card.** Today the card can be the result of the row of the rebound, and the row of the foul has it too. The rebound gets the result of the spec, and the card stays on the row of the foul. The sample has 0 of them.
5. **A memo of an earlier cycle.** `scripts/validate_corner_gk.py` reads `corners` and the GS matches of `tc3`, and `docs/research/corner_gk_construct_validity/metrics.json` holds its numbers. GS has 0 readings of `gk_intervention` there, because a corner with no intervention is missing and not `False` (ADR-151). The new claims and pick-ups can give it its first readings. Task 9 compares its rows. If they differ, the owner chooses between a new run and a dated text, with a measured price.
6. **73 calls in the tests, and not 71.** `tests/spadl/_delivery_scenes.py` calls both converters through a helper. The keyword also puts the SC converter into the id registry of the tests, which asks for an entry.

**The answers.** The supervisor told the owner the six points at 2026-12-28T03:51:23Z. For 1, 2, 5 and 6 the owner has said nothing against a ruling. A point of these becomes a question when a count shows an effect: the ranges in Task 7, the memo in Task 9. For 3 and 4 the supervisor asked one question. The owner answered "1" at 2026-12-28T04:03:49Z: the gold standard for both, as the points say it above. The copy of the spec in the tree gets both as clauses, as it does for point 1. The owner's answer approves no commit, push, upload, job or delete.

## The files

| File | What changes |
|---|---|
| `silly_kicks/spadl/base.py` | `_known_goalkeepers`, the check of the keyword for both converters |
| `silly_kicks/spadl/gradientsports.py` | the keyword, two input columns more and one less, `_touch_actions`, the types and results of `RE` and `IT`, the own goal, the body part, the report |
| `silly_kicks/spadl/_skillcorner_inference.py`, `skillcorner.py` | the keyword and the rule of the inferred save |
| `silly_kicks/bridge.py` | `_goalkeepers`, the keyword in two calls, two paths more and one less |
| `silly_kicks/spadl/utils.py` | one docstring example, one sentence of `add_pre_shot_gk_context` |
| `docs/examples/gradientsports_wc2022_walkthrough.py` | the keyword and the columns |
| `tests/spadl/test_gradientsports_keeper.py` (new) | the rows of spec 10 for GS, and the Review Focus |
| `tests/spadl/test_skillcorner_inference.py`, `test_skillcorner.py`, `test_gradientsports.py`, `tests/test_bridge_actions.py` | the turned tests and the new cases |
| `tests/invariants/conftest_id_scalar.py` | an entry for SC, and the keepers in the entry of GS |
| the other files of the 73 calls | the argument alone |

## The sizes

Spec 11 has the parts. **One stop,** after Task 5: the added library lines by `git diff --numstat` against the merge base. The sum of the spec is 131, and the build stops above 164, which is one quarter more. The builder gives the measured count to the supervisor, and it goes to the owner as one question.

## Phase A: the code

### Task 1: The keepers reach both converters, with no effect (spec 5)

**Files:** Modify `silly_kicks/spadl/base.py`, `gradientsports.py:90-153`, `:438-497`, `skillcorner.py:244-320`, `utils.py:924`, `silly_kicks/bridge.py:55-116`, `:470-486`, `:586-618`, `docs/examples/gradientsports_wc2022_walkthrough.py`. Modify the 73 calls: GS in `tests/invariants/_loaders.py` (1), `tests/invariants/conftest_id_scalar.py` (1), `tests/regressions/extratime/_builders.py` (1), `tests/spadl/_converter_cases.py` (1), `_delivery_scenes.py` (1), `test_cross_provider_parity.py` (1), `test_end_coord_integration.py` (3), `test_gradientsports.py` (4), `test_gradientsports_event_time.py` (1), `test_time_seconds_convention.py` (1), `tests/test_bridge_actions.py` (1); SC in `test_skillcorner_invariants.py` (1), `_converter_cases.py` (1), `_delivery_scenes.py` (1), `test_restart_kicks.py` (2), `test_skillcorner.py` (28), `test_skillcorner_completion.py` (3), `test_skillcorner_data_quality.py` (3), `test_skillcorner_e2e.py` (7), `test_skillcorner_goals.py` (5), `test_skillcorner_kick_point.py` (4), `tests/test_bridge_actions.py` (1), `test_builder_event_anchored_gate.py` (1). `count_calls.py` lists them again after the merge. It does not see a call through a helper, so the builder also searches for `_spadl(` and for `convert_to_actions` with no module name. Test `tests/spadl/test_gradientsports_keeper.py`, `tests/spadl/test_skillcorner.py`, `tests/test_examples_run.py`.

**Interfaces:** Produces:

```python
# spadl/base.py
def _known_goalkeepers(goalkeeper_ids: Iterable[int | str] | None, players: pd.Series, *, provider: str) -> frozenset: ...
# both converters, keyword-only and with no default
goalkeeper_ids: Iterable[int | str]
# bridge.py
def _goalkeepers(tables: Mapping[str, pa.Table]) -> set[str]: ...
# spadl/_skillcorner_inference.py: the argument comes here, and Task 5 gives it its effect
def infer_keeper_saves(pp: pd.DataFrame, goalkeeper_ids: frozenset) -> pd.DataFrame: ...
```

`EXPECTED_INPUT_COLUMNS` of GS gains `keeper_player_id` (`possessionEvents.keeperPlayerId`, in `_GS_NULLABLE_IDS`) and `initial_body_type` (`initialTouch.initialBodyType`).

- [ ] **Step 1:** Write the tests. `convert` is a fixture that runs each converter on a small match of its own, so each test runs for both.

```python
@pytest.mark.parametrize("given", [None, "1001"])
def test_the_keepers_are_asked_for(convert, given):
    with pytest.raises(ValueError, match="goalkeeper_ids"):
        convert(goalkeeper_ids=given)

def test_a_call_without_the_keepers_raises(convert):
    with pytest.raises(TypeError, match="goalkeeper_ids"):
        convert()

@pytest.mark.parametrize(("given", "warnings"), [("nobody", 1), ("another match", 1), ("a keeper who plays", 0)])
def test_a_set_with_no_player_of_the_events_gives_one_warning(convert, given, warnings): ...
    # the three sets: empty; 999999 alone; 999999 and the keeper of the match. `warnings` counts the ones that name goalkeeper_ids
```

  `test_missing_required_column_raises` of `test_gradientsports.py` gets the two new columns as cases.
- [ ] **Step 2:** Run them by path. Expected: red, each with "unexpected keyword argument 'goalkeeper_ids'" or `DID NOT RAISE`.
- [ ] **Step 3:** Implement. `None` and a `str` raise `ValueError` with the name of the keyword and of the provider. If no given keeper is in `players` (by `ids_isin`), and so for an empty set too, one `UserWarning` with `stacklevel=3` names `goalkeeper_ids` and the line of the caller. The set changes no action yet.
- [ ] **Step 4:** Give the argument to the 73 calls, to the direct calls of `infer_keeper_saves` in its test file, and to the walkthrough. A fixture gives the keepers that its players hold: player 1 and player 12 in the made match of GS (`synthetic_match.json`), and the player of the possession after the shot where a SC test asks for a save. The walkthrough reads the keepers from `positionGroupType` `"GK"` of the roster file, and the runner in `test_examples_run.py` gives players 1 and 12 that word. Its text on the two ranges changes in Task 7, when the values are known.
- [ ] **Step 5:** The docstring of `goalkeeper_ids` in both converters says that the converter warns if no given keeper is a player of the events. The three docstring examples get the keyword (`gradientsports.py`, `skillcorner.py`, `utils.py`).
- [ ] **Step 6:** The id registry. `goalkeeper_ids` is one of its parameters, so `test_registry_covers_every_public_id_scalar_function` is red until the SC converter has an entry. The entry has a shot and then a possession of a keeper, and it gives the set of keepers in both types of id. Its case of `test_entity_id_collection_is_load_bearing` stays red until Task 5, because the set decides nothing before. It is the one red that this task leaves.
- [ ] **Step 7:** Run by path: the files of the calls, `tests/spadl/test_converter_deliveries.py`, `test_cross_blocked_unchanged.py`, `tests/invariants/test_public_id_scalar_registry.py`, `tests/test_examples_run.py`, `tests/test_public_api_examples.py`, and the doctest of the three modules. Expected: all pass but the one case of step 6, and no assertion on an action changes in this task.

### Task 2: The rebound of an outfield player on GS (spec 4.1)

**Files:** Modify `silly_kicks/spadl/gradientsports.py:177-290`, `:590-620`, `:900-925`. Test `tests/spadl/test_gradientsports_keeper.py`, `tests/spadl/test_gradientsports.py:713-746`, `:1570-1605`.

**Interfaces:**
- Consumes: `goalkeeper_ids` from Task 1.
- Produces: `_touch_actions(events: pd.DataFrame, voided: np.ndarray, goalkeeper_ids: frozenset) -> tuple[np.ndarray, np.ndarray]`: for each row of `events`, in its order, the name of the SPADL type and of the result. Both are `""` where the row is no rebound and no receipt that becomes an action. Task 3 adds the receipts.

**The two neighbours,** which every rule of Tasks 2 and 3 reads. The function runs after `_split_shootout`, so the rows of a shoot-out are not in the last period. The team of an event is the one that its action gets (`_resolve_team_ids`). The function sorts by (`game_id`, `period_id`, `event_time`) with the tiebreak of today (`start_time`, `possession_event_id`, `event_id`), and leaves the voided rows out.

- *Before:* the last possession event in the same period. A row with no possession event is skipped.
- *After:* the next row in the same period. A row with no possession event is not skipped: it is no event of the own side.
- A row with no period has no neighbour (ADR-141).

- [ ] **Step 1:** Write the helper of the test file. `_ev(kind, player, team, **columns)` is one event, and `_match(*events, keepers=(1, 12))` gives the actions with the names of type, result and body part. The events come one second after the other. Players 1 to 11 are of team 100, and 12 to 22 of team 200.
- [ ] **Step 2:** Write the tests.

```python
@pytest.mark.parametrize(("after", "result"), [
    pytest.param([_ev("PA", 3, 100)], "success", id="the own side"),
    pytest.param([_ev("PA", 14, 200)], "fail", id="the other side"),
    pytest.param([], "fail", id="nothing"),
    pytest.param([_ev("PA", 3, 100, period_id=2)], "fail", id="the next period"),
    pytest.param([_ev(None, 3, 100, game_event_type="OUT"), _ev("PA", 3, 100)], "fail", id="the ball is out"),
    pytest.param([_ev("CH", None, None)], "fail", id="an event with no team"),
    pytest.param([_ev("PA", 14, 200, nonEvent=True), _ev("PA", 3, 100)], "success", id="a voided event between"),
])
def test_a_rebound_of_an_outfield_player(after, result):
    got = _match(_ev("PA", 14, 200), _ev("RE", 2, 100), *after).iloc[1]
    assert (got["type"], got["result"], got["player_id"]) == ("interception", result, 2)

@pytest.mark.parametrize(("card", "of_the_foul"), [(None, "success"), ("Y", "yellow_card")])
def test_a_rebound_with_a_foul_keeps_the_foul(card, of_the_foul):
    got = _match(_ev("PA", 14, 200), _ev("RE", 2, 100, foul_type="I", final_foul_outcome_type=card), _ev("PA", 3, 100))
    assert got["type"].tolist() == ["pass", "interception", "foul", "pass"]
    assert got["is_synthetic"].tolist() == [False, False, True, False]
    assert got["result"].iloc[1:3].tolist() == ["success", of_the_foul]

@pytest.mark.parametrize(("player", "type_name"), [(1, "keeper_save"), (2, "interception")])
def test_an_own_goal_that_fails_its_check(player, type_name):
    with pytest.warns(UserWarning, match="own-goal"):
        got = _match(_ev("RE", player, 100, shot_outcome_type="G", ball_x=30.0)).iloc[0]
    assert (got["type"], got["result"]) == (type_name, "fail")

def test_an_empty_set_gives_no_keeper_action():
    with pytest.warns(UserWarning, match="goalkeeper_ids"):
        got = _match(_ev("PA", 14, 200), _ev("RE", 1, 100), keepers=())
    assert got["type"].tolist() == ["pass", "interception"]
```

- [ ] **Step 3:** Run by path. Expected: each case of the first test, the foul test, the empty set and the case `player=2` are red with `keeper_save`. The case `player=1` is a guard and is green.
- [ ] **Step 4:** Implement. The types and the results of `RE` in the dispatch come from `_touch_actions`, also where the event holds a card: the card stays on the row of the foul. The void mask is made before the exclusion, so that the function can read it. The check of the own goal gives the row the type and the result that `_touch_actions` gave it, in place of `keeper_save` and `fail`. Its warning and the comment above it name the type that the row gets. The words "own-goal" and "attacking half" stay, because tests read them. The names travel with the rows as private columns, as `__order__` does, and they go before the output.
- [ ] **Step 5:** Turn the tests of today in `test_gradientsports.py` that hold the old rule: `test_rebound_default_is_keeper_save`, `test_re_without_g_still_keeper_save` and `test_re_g_in_attacking_half_reverts_with_warning`. Each names a keeper, and each gets a twin with an outfield player.
- [ ] **Step 6:** The entry of the GS converter in the id registry gives the pair of the home team and the keepers, as the entries of Metrica and the DFL do. Its match has a rebound of a keeper, so an empty set changes the output.
- [ ] **Step 7:** Run by path. Expected: all pass but the one case that Task 1 leaves red until Task 5. Show three cases, one fault at a time. For the foul: set the new type after the rows of the fouls are made. For the own goal: give each player `interception`. For the ball that is out: compare the team alone, and do not ask for a possession event. Expected: red. Take each fault out.

### Task 3: The saves, the claims and the pick-ups of a keeper on GS (spec 4.2, 4.3)

**Files:** Modify `silly_kicks/spadl/gradientsports.py` (`_touch_actions`, `:140-146`, `:230-240`, `:569-583`), `silly_kicks/bridge.py:99`, `tests/datasets/gradientsports/_generate_synthetic_match.py:462-477`, `synthetic_match.json`, the walkthrough. Test `tests/spadl/test_gradientsports_keeper.py`, `tests/spadl/test_gradientsports.py:728-746`, `:988-998`, `:1316-1383`, `tests/test_bridge_actions.py`.

**Interfaces:** `_touch_actions` as in Task 2. The rules, in this order:

| Row | Before | Type | Result |
|---|---|---|---|
| `RE` of a keeper | a shot with the outcome `S` | `keeper_save` | `success` |
| `RE` of a keeper | another event, or none | `keeper_save` | `fail` |
| `IT` of a keeper | a shot with the outcome `S` whose `keeper_player_id` is this player | `keeper_save` | `success` |
| `IT` of a keeper, `initial_body_type` in `("CA", "TWOHANDS")` | a `CR` event of the other team | `keeper_claim` | `success` |
| `IT` of a keeper, `initial_body_type` in `("CA", "TWOHANDS")` | another event, or none | `keeper_pick_up` | `success` |
| each other `IT` | | none, and it stays in `excluded_counts["OTB+IT"]` | |

An event with no team before a coded receipt is not of the other team, so it gives a pick-up.

- [ ] **Step 1:** Write the tests.

```python
SAVED = _ev("SH", 14, 200, shot_outcome_type="S", keeper_player_id=1)

@pytest.mark.parametrize(("events", "saves"), [
    pytest.param([SAVED, _ev("IT", 1, 100)], 1, id="the named keeper"),
    pytest.param([SAVED, _ev("IT", 1, 100, initial_body_type="CA")], 1, id="the named keeper, with the first code"),
    pytest.param([SAVED, _ev("IT", 1, 100, initial_body_type="TWOHANDS")], 1, id="the named keeper, with the second code"),
    pytest.param([SAVED, _ev(None, 3, 100, game_event_type="OUT"), _ev("IT", 1, 100)], 1, id="a row with no possession event between"),
    pytest.param([SAVED, _ev("PA", 15, 200, nonEvent=True), _ev("IT", 1, 100)], 1, id="a voided event between"),
    pytest.param([SAVED, _ev("IT", 1, 100, period_id=2)], 0, id="the next period"),
    pytest.param([SAVED, _ev("IT", 2, 100)], 0, id="an outfield player"),
    pytest.param([SAVED, _ev("IT", 12, 200)], 0, id="the other keeper"),
    pytest.param([SAVED, _ev("IT", None, 100)], 0, id="no player"),
    pytest.param([_ev("SH", 14, 200, shot_outcome_type="S", keeper_player_id=2), _ev("IT", 2, 100)], 0, id="the shot names an outfield player"),
])
def test_a_receipt_after_a_saved_shot(events, saves): ...
    # the count of keeper_save, and no other keeper action; for 1: result success, and the time, the place and original_event_id of the IT event

@pytest.mark.parametrize(("before", "result"), [
    ([SAVED], "success"),
    ([SAVED, _ev(None, 3, 100, game_event_type="OUT")], "success"),
    ([_ev("SH", 14, 200, shot_outcome_type="S", keeper_player_id=2)], "success"),
    ([_ev("PA", 14, 200)], "fail"),
])
def test_the_result_of_a_rebound_of_a_keeper(before, result): ...

@pytest.mark.parametrize("code", ["CA", "TWOHANDS"])
@pytest.mark.parametrize(("before", "type_name"), [
    pytest.param(_ev("CR", 14, 200, ball_x=-45.0, ball_y=30.0), "keeper_claim", id="a cross event that SPADL types as a cross"),
    pytest.param(_ev("CR", 14, 200, ball_x=0.0, ball_y=0.0), "keeper_claim", id="a cross event that SPADL types as a pass"),
    pytest.param(_ev("PA", 14, 200), "keeper_pick_up", id="a pass event"),
    pytest.param(_ev("CR", 3, 100), "keeper_pick_up", id="a cross event of the own team"),
    pytest.param(_ev("CR", None, None), "keeper_pick_up", id="a cross event with no team"),
])
def test_a_receipt_with_the_hands(before, type_name, code): ...
    # the receipt of keeper 1 lies in the own box (ball_x=-47.0, ball_y=0.0): the type, and the result success.
    # The two cross cases also assert the SPADL type of `before`: cross, and pass.

@pytest.mark.parametrize(("player", "code"), [(2, "CA"), (1, "R"), (1, None)])
def test_a_receipt_that_is_no_action(player, code): ...            # one row, the pass, and OTB+IT is 1

def test_the_report_counts_the_receipts_that_stay_out(): ...       # a save, a pick-up and one other receipt: OTB+IT is 1
def test_a_foul_on_a_receipt_that_becomes_an_action(): ...         # keeper_pick_up, then foul with is_synthetic
def test_the_order_of_the_input_does_not_matter(): ...             # ten events of the cases above, reversed: equal frames
def test_the_ids_of_the_keepers_can_have_another_type(): ...       # {1, 12} and {"1", "12"}: equal frames
```

- [ ] **Step 2:** Write `test_the_keepers_of_the_table_reach_the_converter[gradientsports]` in `tests/test_bridge_actions.py`. The made match has passes alone. So the test writes an events file as `_gs_tables_with_a_challenge` does: one home pass becomes a saved shot that names the away keeper 2001, and the next event becomes an `IT` event of that keeper. Expected: one `keeper_save` of `"2001"` with `success`. With `is_goalkeeper` false in the table for each player: no save, and one warning that names `goalkeeper_ids`.
- [ ] **Step 3:** Run by path. Expected: red by value but for the guards: the five cases with 0 saves, the case `fail`, `test_a_receipt_that_is_no_action`, and the two tests on the order and on the ids.
- [ ] **Step 4:** Implement. The exclusion filter leaves out the `IT` rows with no type from `_touch_actions`. `keeper_touch_type` goes from `EXPECTED_INPUT_COLUMNS`, from `_GS_PATHS`, from the walkthrough and from the loader of the test file, and the rule that reads it goes.
- [ ] **Step 5:** The made match. The second of the two rebounds of player 12 in the generator becomes an `IT` event with `initialBodyType` `"TWOHANDS"`, so the count of the events stays, and `keeper_pick_up` stays in the dispatch test. The generator writes the file again, and `test_the_generator_reproduces_the_committed_fixture` holds the two together. The receipt that is in the match already stays the one row of `OTB+IT`.
- [ ] **Step 6:** Turn `test_rebound_catch_class_is_keeper_pick_up`: it goes, because its rule goes, and `test_a_receipt_with_the_hands` takes its place. `test_otb_plus_it_excluded` stays, with a receipt of an outfield player.
- [ ] **Step 7:** Run by path. Expected: all pass. Show each guard, and each of the three cases at the end of the table, with one fault at a time, and take it out.

| Guard or case | Fault |
|---|---|
| the next period | "before" reads over the end of a period |
| the other keeper | the player of the receipt is not compared with the named keeper |
| an outfield player, no player | the player is not compared, and the set of the keepers is not read |
| the shot names an outfield player | the set of the keepers is not read at an `IT` event |
| a rebound after a pass | each save has `success` |
| an outfield player with a code | the set of the keepers is not read at a code |
| another code, no code | each receipt of a keeper is a pick-up |
| the order of the input | the function does not sort |
| ids of another type | a plain `isin` in the place of `ids_isin` |
| the named keeper with a code | the codes are read before the saved shot |
| a row with no possession event between | "before" is the row directly before |
| a cross event with no team | a missing team counts as the other team |

### Task 4: The body part of a keeper action on GS (spec 4.2)

**Files:** Modify `silly_kicks/spadl/gradientsports.py:161-174` and the end of `convert_to_actions`. Test `tests/spadl/test_gradientsports_keeper.py`.

- [ ] **Step 1:** Write the test.

```python
@pytest.mark.parametrize(("code", "at_a_rebound", "at_a_pass"), [
    ("R", "foot_right", "foot_right"), ("L", "foot_left", "foot_left"), ("HE", "head", "head"),
    ("O", "other", "other"), ("LH", "other", "foot"), (None, "other", "foot"),
])
def test_the_body_part_of_a_keeper_action_and_of_a_pass(code, at_a_rebound, at_a_pass): ...
    # both actions are of keeper 1
def test_a_new_keeper_action_has_no_foot(): ...    # the save, the claim and the pick-up of Task 3: other
```

- [ ] **Step 2:** Run by path. Expected: red at the two cases `LH` and `None` of the keeper action and at the second test. Each other value is a guard.
- [ ] **Step 3:** Implement. The rule stands at one place, after the check of the own goal: a row of a `keeper_*` type whose code `_dispatch_bodypart` does not know gets `other`. So an own goal that stays one keeps its body part.
- [ ] **Step 4:** Run by path. Expected: all pass. Show the guards with two faults: each keeper action gets `other`, and the rule leaves out its condition on the type. Expected: red. Take each out.

### Task 5: The inferred save on SC (spec 4.4)

**Files:** Modify `silly_kicks/spadl/_skillcorner_inference.py:391-453`, `silly_kicks/spadl/skillcorner.py:8-9`, `:566-588`. Test `tests/spadl/test_skillcorner_inference.py:216-346`, `test_skillcorner.py:424-433`, `test_skillcorner_kick_point.py:119`, `test_converter_kept_event.py:116-191`, `tests/test_bridge_actions.py`.

**Interfaces:** `infer_keeper_saves` has its argument from Task 1. A save needs each of these: the possession ends with a shot, it has no `game_interruption_after`, the next possession is of the other team, of a keeper, and in the same period.

- [ ] **Step 1:** Write the tests.

```python
@pytest.mark.parametrize(("change", "saves"), [
    pytest.param({}, 1, id="a keeper"),
    pytest.param({"player_id": ["p1", "p16"]}, 0, id="an outfield player"),
    pytest.param({"game_interruption_after": ["corner_for", None]}, 0, id="after a corner"),
    pytest.param({"period": [1, 2]}, 0, id="in the next period"),
])
def test_an_inferred_save_is_of_a_keeper(change, saves): ...   # keepers {"p15"}; for 1: body part other, result success

def test_the_derived_dribble_after_a_save_goes_with_it(): ...
    # a shot, then a possession of the other team that starts at A and ends at B. With its player as a keeper:
    # shot, keeper_save, dribble, pass. With no such keeper: shot, pass.
```

- [ ] **Step 2:** Write `test_the_keepers_of_the_table_reach_the_converter[skillcorner]` in `tests/test_bridge_actions.py`. The committed open match `1886347` gives the tables. By its file, a possession of a keeper follows 3 of its shots with no interruption, and one of an outfield player follows others. Expected: 3 saves, each of a player with `is_goalkeeper` true in the table. With `is_goalkeeper` false for each player: no save, and one warning that names `goalkeeper_ids`.
- [ ] **Step 3:** Run by path. Expected: red by value at the three cases with 0 saves, at the body part, at the dribble and at the bridge.
- [ ] **Step 4:** Implement. The ids go through `ids_isin`. The note of `infer_keeper_saves` that names the outfield player goes. The docstrings say that a save that goes out for a corner is not in the table, that no field says that a keeper touched the shot, and that no limit of the time is set.
- [ ] **Step 5:** Turn the tests of today: `test_corner_for_produces_keeper_save` gives no save, and the saves of the other named tests get a keeper. Four tests expect no save, and they would pass for any code with another set. So each names the player of the next possession as a keeper: `p2` in `test_shot_followed_by_goal_no_keeper_save` and `test_shot_followed_by_same_team_no_keeper_save`, `p15` in `test_goal_kick_against_no_keeper_save` and `test_non_save_gi_after_excluded`.
- [ ] **Step 6:** Run by path, with `tests/invariants/test_public_id_scalar_registry.py`. Expected: all pass, and also the case that Task 1 left red. **The stop of "The sizes".**

### Task 6: The records and the documents

**Files:** One new ADR with the next free number. A dated amendment to ADR-133: the keeper actions come before the delivery rule, so a pass before one can get another type. `docs/context/providers.md:16`, `silly_kicks/spadl/utils.py:606-609`, `silly_kicks/atomic/spadl/utils.py:535`, `tests/spadl/test_add_pre_shot_gk_context.py:699`, `CHANGELOG.md`, the spec and this plan in `docs/superpowers/`.

- [ ] **Step 1:** The ADR: who a save belongs to, the keyword, the types of a rebound and of a receipt, the reading of the two codes with the words that no source gives their meaning, two actions with one event id, the warning for a set with no player of the events, the card that stays on the row of the foul, and what the counts do not say.
- [ ] **Step 2:** The paragraph in `providers.md` on the saves of the two providers is written new. It says that an interception of GS and one of StatsBomb are not one measure.
- [ ] **Step 3:** The CHANGELOG. Its first lines say that `ppda` of GS goes down and `defensive_intensity` goes up, that a value from before cannot stand beside a new one, and that stored team metrics are made again. Then each type that changes, comes or goes, by provider with its count. The counts come in after the last count of Task 7. Then the keyword with its warning, the two new columns and the one that is no longer asked for. Then the result of a rebound that holds a card, which the sample does not have. A stored `VAEP` object that was fit on these actions is fit again.
- [ ] **Step 4:** Three texts say that GS and SC actions hold a `keeper_save` of an outfield player: `silly_kicks/spadl/utils.py:606`, `silly_kicks/atomic/spadl/utils.py:535`, which points to it, and the comment at `tests/spadl/test_add_pre_shot_gk_context.py:699`. They say now that the actions of a caller can hold one, as those of the two providers did before this release. The code and the tests there stay, because they guard stored actions. The two docstrings and the comment beside `is_synthetic` say that two actions can hold one event id.
- [ ] **Step 5:** `_SHARD_SCHEMA_VERSION` in `scripts/materialize_tc3_frames.py` goes up by one with a comment, so that no pass takes a shard with the old actions. That script makes `tc3`, `xshot115`, `xshot17` and `corners`, and the flat form of `xcross_probe`.
- [ ] **Step 6:** Run by path: `tests/test_agents_md_budget.py`, the format test of `TODO.md`, the C4 pin tests and `tests/test_howto_links_wired.py`.

### Task 7: The count of the built converter (spec 9, point 5)

**Which tree.** The gate and the CHANGELOG hold the count of the final tree of the code. The count runs before the reviews, so that the reviewers have it. If a file of `silly_kicks/` changes after it, the count runs again on the new tree under a new name, before the commit gate. The run takes minutes.

- [ ] **Step 1:** Write the record before the run, with the script, its hash, the command, the numbers below and the source of each. The supervisor reads the script first.
- [ ] **Step 2:** Run it on the DGX over the 40 matches of GS and SC of the sample: `bridge.to_actions` of `main` and of the build, from the same typed tables. The rows are matched by the event id, the player, the period, the time and `is_synthetic`, and a synthetic row also by its type, because one event can give a shot and a foul. A key that is not unique in one tree stops the run. Sums alone leave the DGX.

| Provider | What | Expected |
|---|---|---:|
| GS | rows that come: `keeper_save`, `keeper_claim`, `keeper_pick_up` | 20, 16, 73 |
| GS | rows that go | 0 |
| GS | `keeper_save` of an outfield player that becomes an `interception`; of these with `success`; with `fail` | 364; 128; 236 |
| GS | new rows with the result `success`; of a keeper of the match; with the id, the time and the place of their event | 109; 109; 109 |
| GS | other rows with another type, each `pass` to `cross` | 7 |
| GS | saves of today that stay, each of a keeper; of these with `success` in the place of `fail` | 39; 33 |
| GS | saves of today with the body part `other` in the place of `foot` | 36 |
| GS | new rows with the body part `other` | 109 |
| GS | other rows with another end | 65 |
| SC | rows that go: `keeper_save`, derived `dribble` | 163, 37 |
| SC | rows that come | 0 |
| SC | saves that stay, each of a keeper and with `other` in the place of `foot` | 39 |
| GS | `save_from_shot` of `vaep.labels` on the build | 53 |
| both | each other difference in a column but `action_id` | 0 |
| both | matches in which no keeper of the table is a player of the events, so that the build warns | not known: a count, and no gate |
| GS, SC | `convert_to_atomic` | the lines of spec 6 |

- [ ] **Step 3:** What the measure of the spec did in another way than the build.
  - **The time of the new type.** The measure gave the rebounds their type after the conversion, and the build gives it before. By code no step of the GS converter treats an `interception` and a `keeper_save` in two ways: not the step that gives an end from the next action, and not the delivery rule.
  - **The order.** The measure took the neighbours in the order of the provider's file, and the build takes them in the order of the time. `saves_7_r2.out` (ead5d7e37d857c4f) applies the rules of this plan in both orders. Seven of the eight numbers are equal. The rebounds with `success` are 131 in the file order and 128 in the order of the time. At these 3 rows the rebound has an earlier time than the event before it in the file. The result follows the order of the table that a user reads, so 128 is the expected number.
  - **A cross event with no team.** The measure made a claim of a coded receipt after it, and the build makes a pick-up. The sample has 0.
  - 53 is the difference of two numbers of the spec, and no run gave it.
- [ ] **Step 4:** A control: the 7 matches of the DFL give equal actions in both trees.
- [ ] **Step 5:** The two values of the example script, for each of the 10 matches of GS, on `main` and on the build. The run takes the lines of the script from `add_possessions` to `boundary_metrics`, and `sequence` of the provider goes through `preserve_native`. The report has the count of the matches inside both ranges, and the lowest and the highest value.
  - All 10 inside, on the build: the text keeps the ranges. It says that they are of the actions before this release, and that the 10 matches of the sample stay inside them.
  - One outside, on the build: the build stops here, and the supervisor hears it. The text of the script is then a question, with its price measured first.
- [ ] **Step 6:** A number that differs stops the gate. Its cause goes into the record and to the supervisor first. No second run of a check with a changed check.

### Task 8: The checks, the reviews and commit 1

- [ ] **Step 1:** The lint trio at CI scope. The changed test files by path on both pandas.
- [ ] **Step 2:** The files of "The tests that read these actions" below, by path, on both pandas, before the reviews.
- [ ] **Step 3:** The guards of the repository, once, by path, on both pandas: the list comes from the command in `docs/context/ci.md`. The list and its output go into the record.
- [ ] **Step 4:** The reviews of A, B and the supervisor. One answers file for each. The builder answers each finding. If a file of `silly_kicks/` changed, the count of Task 7 runs again here.
- [ ] **Step 5:** One full CI run of the finished tree on a throwaway branch. **Owner's gate.**
- [ ] **Step 6:** `/final-review` and `/c4` with a written record that the supervisor reads.
- [ ] **Step 7:** The commit of the code. **Owner's gate**, with the lines by group. The question names the count of the commits, two or three, and the ground of the others. Then the push with a draft pull request to `main`. **Owner's gate.**

**The tests that read these actions** (spec 10, the search by name)

The pattern of the first search is a keeper type or `infer_keeper_saves`, together with `gradientsports`, `skillcorner`, `bridge` or `to_actions`, in small or in large letters: 31 files of `tests/` on the open tree of L3. The second search is each file that gets actions from one of the two converters: by a call, through a helper or through the bridge. The builder runs both again after the merge.

| Files | What happens |
|---|---|
| `test_gradientsports.py`, `test_skillcorner.py`, `test_skillcorner_inference.py`, `test_skillcorner_kick_point.py`, `test_converter_kept_event.py`, `tests/test_bridge_actions.py` | turned or with new cases, in Tasks 2 to 5 |
| `test_cross_provider_parity.py` (at least one keeper action), `test_end_coord_integration.py` (a save keeps its end) | the argument alone. Both read the made match, and they hold with the keepers 1 and 12 |
| The other callers: `test_gradientsports_event_time.py`, `test_time_seconds_convention.py`, `test_restart_kicks.py`, `test_skillcorner_completion.py`, `test_skillcorner_data_quality.py`, `test_skillcorner_e2e.py`, `test_skillcorner_goals.py`, `tests/invariants/test_skillcorner_invariants.py`, `tests/tracking/test_builder_event_anchored_gate.py`, `tests/test_examples_run.py` | the argument alone, by path |
| Through `tests/invariants/_loaders.py`: `test_direction_of_play.py`, `test_gk_position.py`, `test_vaep_geometric_sanity.py`, `tests/atomic/test_atomic_orientation.py`, `tests/spadl/test_block_detection_contract.py` | no change, by path. `test_gk_position.py` leaves the made match of GS out by its own comment, and that comment names the rebound as a save: the builder reads it again |
| Through `_converter_cases.py` and `_delivery_scenes.py`: `test_converter_order_insensitivity.py`, `test_converter_reorder_regression.py`, `test_converter_untimed_event.py`, `test_converter_deliveries.py`, `test_cross_blocked_unchanged.py`, `tests/id_gate/test_missing_value_gate.py`, `tests/test_benchmark.py` | no change, by path |
| Through `tests/regressions/extratime/_builders.py`: `test_et_guard_parity.py`, `test_rt_no_regress.py`, `test_real_et_roundtrip.py` | no change, by path. The stored `golden_gs_events_rt.parquet` is one pass, so it is not made again |
| Through the bridge: `tests/scripts/test_loader_typed_frames.py`, `tests/tracking/test_time_source_readers.py`, `tests/id_gate/test_id_gate.py` | no change, by path |
| With provider data and a token, so marked `e2e`: `tests/spadl/test_gradientsports_scoreline_e2e.py`, `test_gradientsports_block_e2e.py`, and 10 files of `tests/tracking/`, `tests/calibration/` and `tests/restdefense/` that load a match of GS or SC | not run, because the test command of CI leaves the mark out. By a search in their text, none holds a count of a keeper type. The comment on the own goal in the scoreline test names a save, and it changes with Task 2 |
| Of another provider: `test_metrica.py`, `test_sportec.py`, `test_sportec_completion.py`, `test_statsbomb.py`, `test_wyscout.py`, `test_gk_fallback_integration.py`, `tests/scripts/test_build_sb360_coverage.py` | not touched: no action of GS or SC in the tests with a keeper type |
| With actions that the test writes itself: `tests/tracking/_provider_inputs.py` with `test_provider_inputs_convention.py`, `test_synthesizer_fixture_density.py` and `test_action_context_expected_output.py`, `tests/calibration/conftest.py`, `tests/corners/test_keeper.py`, `tests/id_gate/_inputs.py`, `tests/invariants/test_action_with_no_time.py`, `tests/invariants/glossary_emitted_columns.py`, `tests/sb360/_entries/_boundary.py`, `tests/spadl/test_orientation.py`, `test_add_pre_shot_gk_context.py`, `tests/test_enrichment_nan_safety.py` | not touched, but for the one comment that Task 6 names: no converter runs for these rows |

The one stored test file that is made again is `synthetic_match.json` (Task 3).

## Phase B: the staged data and the fits (spec 7, 8)

### Task 9: The five sets and commit 2

- [ ] **Step 1:** Make `tc3`, `xshot115`, `xshot17`, `xcross_probe` and `corners` on the DGX from commit 1, in disjoint workers, into new folders. Two sets need more than `materialize_tc3_frames.py`:
  - `xcross_probe` has one folder for each game. `flat_to_pergame` of `scripts/hf_jobs/repackage.py` makes it from the flat form. Its time is not measured.
  - `corners` also holds `_corner_gk/` and `seasons.json`, which `scripts/stage_corner_gk_inputs.py` made from the possessions of SC, the keepers of StatsBomb by time and the seasons, and from no action. They are copied from the set of today, and their hashes are compared after the copy.
  - The set of today lies on the DGX, so neither this copy nor the comparison is a download. The folders are `c7/stage_corners/out`, `c8/stage/tc3/out`, `c8/stage/xshot115/out`, `c8/stage/xshot17/out` and `rs/xcross_probe` under `~/refactor-c6/fmt/s3/bridge/nc/`. The first four have the generation that `datasets.lock.json` names today. The builder compares the generations again after the merge, and only reads there. If one is not there any more, its download is an **owner's gate**.

  **Owner's gate** before the start: the question names the sets, the folders and the times of spec 8. Nothing is uploaded or deleted there.
- [ ] **Step 2:** The comparison, on the DGX. Each reader makes its rows from the old and from the new set with its own stage, and the rows are compared column by column.

| Reader | Set | Stage |
|---|---|---|
| `train_ghost_gk`, `train_ghost_outfield` | `tc3` | `extract` |
| `train_gk_retention`, both variants | `tc3` | `cohort` |
| `train_receiver_model`, its second source | `tc3` | `pool` |
| `train_xshot_occurrence` | `xshot115`, `xshot17` | `extract` |
| `train_xcross_attempt` | `xshot115`; `xcross_probe` | `extract`; `probe` |
| `train_corner_routines` | `corners` | `snapshots` |
| `validate_corner_gk` (a memo, no model) | `corners`; `tc3` | `match`; `pool` |

  If L3 left a script for this in the repository, this step takes it. Else it is a scratch script of about 80 lines by estimate, which the supervisor reads before its run. Its first match gives the price of the whole run, and the supervisor hears it before the rest.
- [ ] **Step 3:** The counts go to the supervisor and to the owner before a launch. A model with a changed row is fit again, and equal rows give no fit. The keeper retention `default` is expected to change. Its row count and its label count of the 64 matches come from this step. If the rows of `validate_corner_gk` differ, the owner chooses between a new run of the memo and a dated text in its README, with the measured price of a run.
- [ ] **Step 4:** The campaign file with the fits that step 3 asks for, and with the gates of their last fits. The limits do not change.
- [ ] **Step 5:** One short review of A, B and the supervisor, before an upload and a launch: the comparison script with its output, the campaign file and the text of `datasets.toml`.
- [ ] **Step 6:** The upload of the five sets to `karstenskyt`. **Owner's gate**, with the free space read before it. Then `datasets record` writes `scripts/hf_jobs/datasets.lock.json`.
- [ ] **Step 7:** The comment above `[datasets.corners]` in `datasets.toml`: each line that the new set makes untrue goes. The CHANGELOG entry.
- [ ] **Step 8:** Run by path: `tests/scripts/hf_jobs/test_datasets_lock.py`, `test_hf_per_model_characterization.py` and the test of the campaign files.
- [ ] **Step 9:** One full CI run on a throwaway branch. **Owner's gate.** `/final-review` and `/c4` with a written record.
- [ ] **Step 10:** Commit 2, the record of the data. **Owner's gate.** Then the push. **Owner's gate.**

### Task 10: The fits and commit 3

- [ ] **Step 1:** The preflight, the launch and the retrieve, from commit 2. **Each an owner's gate.** The launch question gives the number of jobs from the dry run. A failed check or job stops there, and its log goes to the supervisor.
- [ ] **Step 2:** Adopt the models that pass: the bundled files, the card, `docs/artifacts/manifest.toml` and `observed.json`. A model that fails a gate does not ship. The shipped model stays, and the failure goes to the owner. No second fit with a changed gate.
- [ ] **Step 3:** The changed test files by path. The reviews of the fitted part by A, B and the supervisor.
- [ ] **Step 4:** If a model of the Hub was fit: its upload with its card. **Owner's gate.** Its new commit id goes into `silly_kicks/_hub_revisions.py` (ADR-149).
- [ ] **Step 5:** One full CI run on a throwaway branch. **Owner's gate.** `/final-review` and `/c4` with a written record.
- [ ] **Step 6:** Commit 3, the model. **Owner's gate.** Then the push. **Owner's gate.**

## Phase C: the release

- [ ] **Step 1:** The number of the release at the preparation of the last commit. The release breaks, and the CHANGELOG says so.
- [ ] **Step 2:** The merge, the tag and the release, each on the owner's word, the tag after a green CI of `main`.

## Self-check of this plan against the spec

| Spec | Task |
|---|---|
| 2.2, the seven smaller choices | the rebound after an event of the own team: 2; a rebound of a keeper stays a save: 3; the own goal: 2; the event id, time and place: 3; the body part: 4 and 5; the cross event of the provider: 3; the empty set: 1 and 3 |
| 4.1 | 2 |
| 4.2, 4.3 | 3, 4 |
| 4.4 | 5 |
| 5 | 1, the bridge tests of 3 and 5. The example script: 1, and 7 step 5 |
| 6 | 7, and 6 for the words in the CHANGELOG |
| 7 | 9, 10 |
| 8 | 9 |
| 9 | 7, 8, phase C. The count of step 5 there is the one of the final tree |
| 10 | 1 to 5. Each row of the table has its test, and each guard its fault. The search by name: 8 |
| 11 | "The sizes" |
