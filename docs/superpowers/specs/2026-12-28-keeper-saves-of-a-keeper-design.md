# A keeper save belongs to a keeper: the Gradient Sports and the SkillCorner converter: design

| | |
|---|---|
| Date | 2026-12-28 |
| Status | Draft. The owner approves it before a build, and chooses the forms of section 4 |
| Base | `main` after the merge of L3. Branch, when the owner approves the spec: `fix/keeper-saves-of-a-keeper` |
| Commits | One for the code. A second one for the record of the staged data, where a set is made again: with form A of section 8 always, with form B if a row differs, and with form C if the chosen form changes a row on the sample. A third one for a model, where one is fit again. The ground: the scripts that stage refuse a tree with an edit, and a fit starts only from a committed record |
| Records | One new ADR. It names ADR-001 (identifiers are sacred) and ADR-133 (the order of the steps) |

**This spec and its plan go into the commit.** No message id, no finding id and no section of this file goes into the library, the tests or the docs.

**Words of this file**

- "GS" is Gradient Sports, and "SC" is SkillCorner. "The sample" is their part of the standing sample: 10 and 30 matches.
- "Save" is an action of the type `keeper_save`. "Rebound" is an event of GS with the type `RE`. "Outfield player" is a player who is no keeper of the match by the table `players`.
- "Measured" means a count from a named result file (section 12). "By code" means that somebody read the named lines and ran nothing. "Size by estimate" is the builder's judgment. "Not measured" means that no number exists.
- **Each number is exploratory.** This file gives sums over all matches of a provider alone.

## 1. What a user gets

1. **A save belongs to a keeper.** Today 364 of the 403 saves of GS and 161 of the 202 saves of SC belong to an outfield player.
2. **The saves of a keeper that are missing today.** On GS, 53 saved shots name a keeper, and 21 of them have no action of that keeper within 10 s. At 20 shots the next possession event is one of that keeper, and the converter leaves it out. At 1 shot no event of the keeper comes next.
3. **No save out of nothing.** On SC a shot that ends a half gives a "save" at the start of the next half (1 on the sample).
4. **The pick-ups and the claims of a keeper on GS.** Today there is none: the rule reads a field that is missing at each of the 403 rebounds. Another field of the provider says with what the keeper took the ball.

**What this cycle does not say.** No held file has a truth for a save of SC. The cycle can say who did not make a save there, and not who did.

## 2. What is in and what is not

### 2.1 The owner's words

- 2026-12-27 23:54Z, on the wrong keeper in L3: "1 is fine, if 2 is handled afterwards". Form 1 was: L3 repairs the lookup, and the converters get a cycle of their own with a measure first.
- 2026-12-28 00:55Z, on the place of this cycle: "1". The words of form 1 as the owner got them: "The gold standard: it is the next cycle after L3, before the campaign cycle." With it: "The open item "the pick-up rule on Gradient Sports" (it never fires) goes into this cycle."

### 2.2 In

| Part | Section |
|---|---|
| GS: a rebound of an outfield player is no save | 4.1 |
| GS: the save of a keeper that the converter leaves out | 4.2 |
| GS: the pick-up rule | 4.3 |
| SC: the inferred save | 4.4 |
| How the converters learn who is a keeper | 5 |

**The choices that the owner did not make.** Each row has a yes of the supervisor. The question to the owner shows each of them, so that the owner's yes covers them (section 13, point 7).

| Choice | Section |
|---|---|
| A rebound that follows an event of the same team (18 of 371 events, voided events included) gets the same type as each other rebound | 4.1 |
| A rebound of a keeper stays a save, also the 6 of 39 that follow no saved shot. They follow a cross of the other team (2), a shot with the outcome `F` (2), a pass of the other team (1) and a clearance of the own team (1). No fact of the provider says that the keeper made no save there, so the type stays, and the result stays `fail` | 4.1, 4.2 |
| The own goal that fails its check of the place gets the type of a rebound of its player, and no more always a save. How many rows of the sample this is was not counted | 4.1 |
| A keeper action from an `IT` event keeps the id of the game event, the time and the place. The pass before it then ends there. Two actions can then hold one id (below) | 4.2, 4.3 |
| A keeper action with no known code for its body part has `other`, and no more `foot` | 4.2 to 4.4 |
| A claim follows a cross event of the provider (`CR`), and not each row that SPADL types as a cross | 4.3 |
| A converter that gets an empty set of keepers gives one warning | 5 |

**Two actions with one event id.** `original_event_id` holds the id of the game event. 107 of the 109 new rows of GS share it with an action of the same keeper of today. A caller who drops rows with an equal id loses one of the two.

- By code, the GS converter knows this case already: its own comment says that the id "is not row-unique", because one game event can hold several possession events. A foul or a shot that the converter makes has the id of its parent too, and `is_synthetic` marks it. The new rows are events of the provider, so they are not marked.
- By code, the DFL and the Metrica converter do it another way: the second row that they make from one event gets an id of its own (`..._synth_pass`). That is the other form here: a suffix on the id of each new row, about three lines of code by estimate. It keeps the new ids unique, and it changes an id of the provider. The owner can choose it (section 13, point 7).
- No reader breaks. 27 files of `silly_kicks` and `scripts` name the column outside a docstring. No function of them needs one row for each id in the actions of GS: each lookup by the id is on the pictures of StatsBomb, on the possessions of SC, or on a table of another provider. A column name that comes through a variable is not seen by this search.
- The docstring of the GS converter says that two actions can hold one id. Its comment beside `is_synthetic` calls each other row "1:1" with its event id. That is corrected in the same words.
- If two rows of today share an id was not counted.

### 2.3 Not in, with the ground

| What | Ground |
|---|---|
| Metrica | No build and no measure. Its converter asks for the keepers already |
| The converters of StatsBomb, Opta, Wyscout and the DFL, and the kloppy path | They read a keeper event of the provider, or they ask for the keepers already |
| The lookup of the keeper of a shot | L3 repairs it with frames. Section 6 gives what this cycle changes in it without frames |
| A truth for the saves of SC | No held data has one |

## 3. The fault, measured

### 3.1 Whose the saves are

| | GS | SC |
|---|---:|---:|
| Saves | 403 | 202 |
| of a keeper | 39 | 41 |
| of an outfield player | 364 | 161 |
| of these, outside the own penalty area / inside / no place | 280 / 74 / 10 | 62 / 99 / 0 |

### 3.2 What a rebound of GS is

- The converter makes each rebound a save, for the player of the event (`spadl/gradientsports.py`, the row for `RE`). The design of that converter took `RE` for a rebound of the goalkeeper (`docs/superpowers/specs/2026-04-30-pff-fc-events-converter-design.md`, section 4.12).
- Of the 364 rebounds of outfield players, 308 follow no shot. The event before is a pass (210), a cross (43), a clearance (26), a rebound (16), a challenge (8), `TC` (4) or `IT` (1).
  52 follow a blocked shot, 3 a shot with the outcome `C`, and 1 a saved shot.
- Of the 39 rebounds of a keeper, 33 follow a saved shot.
- Over the 371 rebounds of outfield players (events of the provider, voided events included): 353 follow an event of the other team, and 18 one of the same team. After it the own side has the ball 132 times, the other team has it 112 times, the ball is out 124 times, and 3 have no possession event.
  "Before" skips the rows with no possession event, and "after" does not.

### 3.3 The saves that GS has and the library does not

- 53 of the 54 shots with the outcome `S` name a keeper of the match, and 1 names an outfield player. 32 of the 53 have an action of that keeper within 10 s, and 21 have none in that time.
- **The save is an event of the provider.** Over the events that are not voided, the next possession event after a saved shot is a rebound of a keeper (33) or an `IT` event of a keeper (20). That is 53 events.
  Of the 53 saved shots that name a keeper, 52 have such an event of that keeper next, and 1 has none. For that one the library makes no save, because no event of the provider is there to take.
- The converter leaves out each `IT` event of the kind `OTB`, because it takes it for a receipt of the ball. After a saved shot with no rebound it is the save. Wherever this spec says `IT` event it means one of that kind. On the sample each receipt that this spec takes is one of that kind.
- **With what the keeper touched the ball.** The field `initialTouch.initialBodyType` has the code `CA` or `TWOHANDS` at 112 of 404 events of keepers (107 receipts and 5 rebounds), and at none of 7,439 events of outfield players. 18 of the 107 receipts follow a saved shot, 16 a cross event of the other team, and 73 another event.
  The meaning of the two codes is not in the repository, and no source that was read gives it (4.3).

### 3.4 What a save of SC is

SC has no event for a save. `infer_keeper_saves` makes one after a shot with no goal, for the player who starts the next possession of the other team, 0.01 s before it.

- 34 of the 202 come more than 30 s after the shot. 17 come at a possession that starts after a corner or a free kick, by the provider's own word.
- 1 has its shot in the period before. The function compares no period.
- 156 have another action of the same player at the same place directly after them.
- 30 of the 202 have the interruption `corner_for` at the shot, 2 of them of a keeper. In each of the 30 a corner stands between the shot and the "save". So the row is at the wrong time, also where its player is a keeper.
- For the 171 others in the period of the shot, no action of a restart type stands between the shot and the possession. The count does not say what happened in the seconds between.
- 39 are of a keeper, with no interruption and in the period of the shot. In 16 of the 39 more than 10 s pass between the shot and the possession.

## 4. The forms. The owner chooses

Each part gives the gold-standard form first. "Comes", "goes" and "changes" are actions of the sample. The outputs that move with the gold-standard forms stand in section 6. For the other forms the file `saves_2_r6_compact.txt` has each of these counts, with a column for each form.

### 4.1 GS: a rebound of an outfield player

| Form | Comes | Goes | Changes |
|---|---:|---:|---:|
| **A. The gold standard: the row stays as an `interception`. Its result is `success` where the next event is of the own side, and `fail` else** | 0 | 0 | 364 |
| B. The row stays as a `bad_touch`, with the result `fail` | 0 | 0 | 364 |
| C. The row stays as a `clearance`, with the result `fail` | 0 | 0 | 364 |
| D. The row goes, and a foul on the same event stays. 10 crosses or passes change their type with it, because the delivery rule reads the next action. 272 actions get another end | 0 | 364 | 10 types |

In the forms A to C no cross and no pass changes its type. The numbers of D in this file come from a measure that takes one foul row too (365 rows that go). The repair keeps that foul, so a number of D can differ by the effect of this one row.

**The ground for A.** The row is an event of the provider with a named player, and in 353 of 371 events (events of the provider, voided events included) the event before is of the other team. The library has six readers that decide it, by code:

| Reader | `interception` | `bad_touch` |
|---|---|---|
| `defensive_credit` | no credit | the nearest opponent gets a credit for a forced bad touch, though the player blocked a pass |
| `convert_to_atomic` | in one group with `keeper_save`, so it adds no row | in no group, so it adds rows |
| `add_elastic_sync` | incoming, as a save is today | minor |
| `team_metrics` (pressing) and `territory` | a defensive action. GS has no `interception` today | not read |
| `territorial_defense`, an experimental metric with no public name (ADR-090) | in its domain, with the tackles and the clearances | not in its domain |

The last one names its types by number (`_config.py`, `(9, 10, 18)`). A search of the syntax tree for such numbers (`type_numbers.out`) found one other place in `silly_kicks`: `tracking/_kernels.py` takes passes and crosses together, so no form moves it. In `scripts` one tuning script takes the passes, and one file makes toy data. A number that comes through a variable is not seen.
There is a precedent in the library: the Opta converter makes a "blocked pass" an `interception` (`spadl/opta.py`). On the sample 253 of the 364 rebounds follow a pass or a cross.

**The price of A.** GS has no `interception` today, so A moves the pressing numbers of each team. The count is of teams (20, two for each match) and of players whose value differs. A "player" is the row of a player in one match: 260 in `territory`, and 295 in `territorial_defense`. The second table gives the size of the move.

| Metric | A `interception` | B `bad_touch` | C `clearance` | D the row goes |
|---|---:|---:|---:|---:|
| `ppda`, `buildup_opp_int_own_half` | 20 teams | 0 | 0 | 0 |
| `defensive_intensity`, `time_to_defensive_action_s`, `buildup_opp_won_own_half` | 20 teams | 0 | 0 | 20 teams |
| `defensive_action_height_m` | 2 teams | 0 | 0 | 0 |
| columns of `team_metrics` that differ for one team or more | 6 | 0 | 0 | 37, and 16 of them for each team |
| the hull of a player in `territory` | 117 players | 0 | 117 players | 0 |
| `add_elastic_sync`, actions with another frame | 0 | 211 | 274 | 263 |
| `territorial_defense`: of the 148 players with a value today, those whose value differs / other players who get a first value | 73 / 26 | 0 / 0 | 73 / 26 | 16 / 1 |

How far the two main metrics move, over the 20 values of a team (exploratory, 10 matches):

| Metric | Form | Values that differ | Median of today and then | Median change | Largest change |
|---|---|---:|---|---:|---|
| `ppda` | A | 20, all down | 5.032 to 4.792 | -0.421 | 11.333 to 9.067 |
| `ppda` | B, C, D | 0 | 5.032 | 0 | 0 |
| `defensive_intensity` | A | 20, all up | 4.842 to 5.904 | +0.793 | 6.296 to 7.591 |
| `defensive_intensity` | B, C | 0 | 4.842 | 0 | 0 |
| `defensive_intensity` | D | 20, 7 up and 13 down | 4.842 to 4.806 | -0.018 | 5.654 to 5.564 |

The experimental `territorial_defense`, over the 148 players with a value today:

| Form | Values that differ | Median of today and then | Median size of a change | Largest change |
|---|---:|---|---:|---|
| A, C | 73 | 8.45 to 10.88 | 7.00 | 0.11 to 52.84 |
| B | 0 | 8.45 | 0 | 0 |
| D | 16 | 8.45 to 8.45 | 0.003 | 23.36 to 28.09 |

**What a user of `ppda` on GS sees after the release with form A:** a lower `ppda` than before for the same match. On the sample that holds for each of the 20 values. A value from before the release and one from after it cannot stand in one table. A user who stored team metrics of GS makes them again. The CHANGELOG says this in the first lines.
A reading of the builder, and no result: a lower `ppda` is commonly read as more pressing, so each team looks as if it presses more. The counts do not say which of the two values is nearer to the play.

The forms of 4.2 and 4.3 do not move `ppda`. They move the `defensive_intensity` of a team by 0.083 at most.

In A the numbers move because the metric reads a touch that it could not see before. With B no team metric and no territory metric moves, and the touch stays out of them.

**What A does not say.** GS does not say that the player meant to win the ball. StatsBomb has an own event for a block, and its converter leaves it out. So a count of interceptions of GS and of StatsBomb is not one measure, and the documents say so. That is the ground for form D. The Opta converter does the opposite, as the ground for A says.

**The own goal.** A rebound with the `shotOutcomeType` `G` in the attacking half goes back to a save today. It gets the type of a rebound of its player: a save for a keeper, and the type of this section for each other player.

**A rebound with a card** (a clause of the plan, by the owner's answer of 2026-12-28): the rebound has the result of this section or of 4.2, and the card stays on the row of the foul. Before, the card could be the result of both rows. The sample has none.

### 4.2 GS: the save that the converter leaves out

| Form | Comes | Goes | Changes |
|---|---:|---:|---:|
| **A. The gold standard: the `IT` event of the named keeper after a saved shot is a save, with its own time, place and event id. A save directly after a saved shot has the result `success`** | 20 | 0 | 33 results |
| B. The same, and each save keeps the result `fail` | 20 | 0 | 0 |
| C. No new save | 0 | 0 | 0 |

- Form A takes the row of the provider as it is. No row is made up, and no player is replaced (ADR-001).
- **The ground for `success`:** the converters of StatsBomb and of the DFL give it to a save. The label `save_from_shot` asks for it, so today it is never true on GS. With form A it is true at 53 rows: 20 new ones and 33 of today. The atomic label of the same name asks for the type alone. So it is true at each save: at 403 rows today, and at 59 with form A.
- **6 of the 39 saves of today follow no saved shot:** a cross (2), a pass (1), a clearance (1) and a shot with the outcome `F` (2). The label says "the goalkeeper saved the current shot", so there is no ground for `success` there. They keep `fail`.
  Script 2 gave them `success` too. So its count of 59 true labels is 6 too high, and the column "GS, gold" of section 6 says 53.
- **The body part, with each form of 4.2 and 4.3.** The converter reads `bodyType` and turns each unknown or missing code into `foot`. The field is missing at each of the 365 receipts of keepers, so each new row would say `foot`. 36 of the 39 saves of today say it for the same reason (`LH`, `RH`, `PA`, `TWOHANDS` and others).
  A keeper action with no known code gets `other`, as the DFL, the Metrica and the StatsBomb converter have it. The codes `L`, `R`, `H`, `HE` and `O` keep their meaning. That changes the body part of 36 saves of today.

### 4.3 GS: the pick-up rule

The rule of today reads `keeperTouchType` at a rebound and asks for `C`. On the sample (events of the provider, voided events included) the provider fills the field at 7 of 40 goals and at no other event, with `LH`, `LS`, `PA` and `RH`. So the rule never fires.

| Form | Comes | Goes | Changes |
|---|---:|---:|---:|
| **A. The gold standard, if the codes `CA` and `TWOHANDS` mean hands: an `IT` event of a keeper with one of the two codes, where it is no save, is a `keeper_claim` directly after a cross event (`CR`) of the other team, and a `keeper_pick_up` else, with the result `success`.** The old rule goes | 16 claims, 73 pick-ups | 0 | 65 ends, 7 types |
| B. Pick-ups alone, on the same condition: each of these events is a `keeper_pick_up` | 89 pick-ups | 0 | 65 ends, 7 types |
| C. The old rule goes, and nothing takes its place. GS has no pick-up and no claim, and the documents say so | 0 | 0 | 0 |

- **The forms A and B rest on a meaning that nobody of this project has read.** What stands for the reading "hands" is a count of the field (exploratory, voided events left out):

  | The code of the first touch | A receipt of a keeper (365) | A rebound of a keeper (39) | Outfield players (7,439) |
  |---|---:|---:|---:|
  | `CA` | 86 | 0 | 0 |
  | `TWOHANDS` | 21 | 5 | 0 |
  | `LH`, `RH` | 1, 0 | 8, 7 | 3, 5 |
  | `PA`, `PU` | 1, 0 | 8, 2 | 0, 0 |
  | `R`, `L` | 145, 103 | 1, 2 | 4,210, 2,607 |
  | `CH`, `VM` | 5, 3 | 2, 0 | 247, 121 |
  | other codes | 0 | 4 | 246 |

  The converter reads `R` and `L` as the right and the left foot today. The choice of A or B takes the two codes `CA` and `TWOHANDS` as hands on this count. Form C needs no meaning.
- **Where the meaning was searched (2026-12-28):**

  | Place | Result |
  |---|---|
  | Eight web searches, two of them on the pages of the provider | not found |
  | The change log in the provider's release of the World Cup 2022, as an earlier design read it (`docs/superpowers/specs/2026-06-04-gs-goal-capture-design.md`) | not found: it "is an incremental change log, not a semantic data dictionary" |
  | The PDF documents that the provider's blog names beside its later release of the same data | not read. A search by file name went through `D:\Development` and the home folder on the DGX, 7 folders deep, and found no copy. It left out two folders of the owner that are no part of this project, so a copy there is not seen |
  | The provider's page of documents | not read. The page answers with an error, and the Internet Archive refused its copy to a program |
  | kloppy: the main branch, and the open proposal 467 for the events of this provider | not found. The main branch has no reader of these events, and the proposal names no body part |

  `TODO.md` has the codebook of this provider as an open item already.
- **What speaks against the reading.** 22 of the 107 receipts with a code follow an event of the keeper's own team: 12 a pass and 10 another event. A keeper may not take a deliberate kick of a team mate with the hands. Nobody looked at these 22, and a header or a chance touch is allowed. The place: 20 of the 22 lie in the own penalty area, where hands are allowed, and 2 outside.
- **Which cross.** The event of the provider decides. The Opta and the DFL converter take a claim from an event of their provider too, and ADR-133 types the deliveries alone. The label of the provider stays in `cross_native`. So 8 of the 16 claims stand after a row of the type `pass`. A rule by the type of the library would give 10 claims and 79 pick-ups.
- **The place of all 89.** 84 lie in the own penalty area, 3 pick-ups lie outside, and 2 have no place. A place in the area fits the reading and does not prove it, because a keeper is there most of the time. How far outside the 3 lie was not counted. No form leaves them out.
- **Two rebounds of a keeper follow a cross event of the other team** (codes `LH` and `PU`). They stay a save in each form. If `PU` is a punch, SPADL has the type `keeper_punch` for it. No form builds that.
- **The claims are a point of their own.** The owner's word of 2026-12-28 names the pick-up rule, and a claim is not in it. The ground for A: SPADL has the type `keeper_claim` for a keeper who takes a cross, and the label `claim_from_cross` asks for it. With form B a claimed cross of GS stands as a pick-up, and that label is never true there. No claim is built without the owner's word on this spec.
- The DFL converter does the same with the event `pickUp` of its provider: a `keeper_pick_up` with the result `success` in front of the pass.
- A row between a pass and its next action moves the end of that pass to the place where the keeper took the ball, and a wide pass into the box can become a `cross` (ADR-133). The last column counts these.
- **With A or B the keeper retention model `default` is fit again in this cycle** (section 7): 5 of its 522 training rows on the sample change, and 3 of them get another label.

### 4.4 SC: the inferred save

| Form | Comes | Goes | Changes |
|---|---:|---:|---:|
| **A. The gold standard: an inferred save for a keeper alone, after a shot with no interruption, in the period of the shot** | 0 | 163 saves, and the 37 derived dribbles after them | 39 body parts |
| B. An inferred save for a keeper, also after a corner | 0 | 161 saves and 37 derived dribbles | 41 body parts |
| C. No inferred save | 0 | 202 saves, and the 57 derived dribbles after them | 0 |

- With a save goes the derived dribble directly after it. The converter makes that dribble because the action before it is of the same team. Without the save the action before it is the shot.
- The result stays `success`, and `action_provenance` stays `derived`. So `save_from_shot` is true at the 39 saves of form A, at the 41 of form B and at none with form C.
- The converter writes `foot` for each inferred save, and nothing in the data says so. It becomes `other`, as in 4.2.
- **What A does not say.** 39 saves stay. The counts of this spec read the events of SC: the possessions, their ends and their interruptions. None of these fields says that a keeper touched the shot. No count read the tracking, so if the ball and the frames can say it is not known here. A save that goes out for a corner is not in the table, because the event does not name who touched the ball. The docstring says both.
- **A limit that stays, and that the owner sees:** no limit of the time is set. 16 of the 39 come more than 10 s after the shot. No fact of the provider says from which second on a possession is no save, so each limit would be a number with no ground.

## 5. How the converters learn who is a keeper

- Both converters get the keyword `goalkeeper_ids`. The Metrica converter has it with this meaning. The DFL and the Wyscout converter have it as one more sign beside the marks of the provider, and in the StatsBomb and the Opta converter it does nothing.
- `bridge.to_actions` hands it over from the typed table `players` (`is_goalkeeper`). A caller of the bridge changes nothing.
- The converter needs no frames for it. `bridge.to_frames` takes the keeper flag of a frame from the same table, so the two agree by construction.
- Each comparison of ids goes through `silly_kicks.id_compat` (ADR-019).
- **An empty set** says that no keeper is known. Then no row is a save, a claim or a pick-up, and the converter gives one warning. That is also the case of a match whose table names no keeper. The sample has none.
- **A set that names nobody of the match** (a clause of the plan, by the owner's answer of 2026-12-28) gives the same one warning, and no save, claim or pick-up. The rule is that no given keeper is a player of the events, so an extract of a match in which no keeper has an event warns too.
- **The new input columns of GS:** the keeper whom a shot names (`possessionEvents.keeperPlayerId`, for 4.2) and the first body code (`initialTouch.initialBodyType`, for 4.3 A or B). The bridge hands over both. `keeper_touch_type` is no longer asked for.

**The direct caller: a question for the owner.** A direct caller is somebody who calls one of the two converters without the bridge. In the library only the bridge calls them. One example script does too (a clause of the plan): `docs/examples/gradientsports_wc2022_walkthrough.py` calls the GS converter, and it gets the keyword and the two columns.

| Form | What a call of today gets | What it loses |
|---|---|---|
| **A. The gold standard: `goalkeeper_ids` is required, and the new columns are expected columns** | An error at once, which names the keyword or the column. The repair of the call is one argument, and on GS two columns | Each direct call breaks. 71 calls in the tests get the argument (15 of GS, 56 of SC) |
| B. The keyword is optional, and a call without it warns. A missing column warns too | The actions with no save. A rebound of GS has the type of 4.1, also the 33 rebounds of a keeper after a saved shot | Real saves stand as another type, and with 4.1 A `defensive_intensity` counts them. The warning can go unseen |
| C. The keyword is optional, and a call without it gives the rows of today, with a warning | What it gets today | The false saves stay for each such caller, and two rules live in the code |

The ground for A: without the keepers a converter cannot know a save. Each other form gives a false row or loses a real one.

## 6. The readers of the type

The numbers come from script 2 on the final library of L3, and they count how many values differ, not by how much. "Gold" is the first form of each part of section 4. On GS a number in brackets is the same without the claims and pick-ups of 4.3. `territorial_defense` has its numbers from script 6. Script 2 gave `success` to all 39 saves of today, and in another form `fail` to all 39. The two forms differ in the result itself and in the standard `save_from_shot`, and in no other count. So the 6 saves that keep `fail` move no other row of this table.

| Reader | GS today | GS, gold | SC today | SC, gold |
|---|---|---|---|---|
| `add_gk_role`, actions with a role | 410 | 364 outfield players lose it, 6 distributions go, 107 [20] come, and 109 [20] new rows have one | 404 | the 163 rows go, and 126 distributions |
| `add_gk_distribution_metrics`, a pass length | 7 | 73 [15] differ | 202 | 126 differ |
| `vaep.labels.save_from_shot`, true | 0 | 53 (4.2) | 202 | 39 |
| `atomic.vaep.labels.save_from_shot`, true | 403 | 59 | 202 | 39 |
| `claim_from_cross`, both forms, true | 0 | 16 [0] | 0 | 0 |
| `add_elastic_sync`, actions with another frame | 11,198 have a frame | 15 [1] | 31,882 have a frame | 39 |
| `add_pre_shot_gk_context` with frames, any column | 242 shots | **0** | 715 shots | **0** |
| `add_pre_shot_gk_context`, events alone: another keeper | 20 shots name one | 12 | 8 shots name one | 8 |
| `resolve_next_touch_receiver` | 8,092 | 0 | 21,732 | 0 |
| `xtgk.retains`, each action | 14,206 | 110 [12] | 48,634 | 1 |
| `actiontype_onehot` of three states, rows | 14,385 | 1,251 [1,086] | 49,039 | 325 |
| `add_corner_gk`, corners with an intervention | 0 of 87 | 1 claim and 2 pick-ups [0] | 0 of 275 | 0, and no other column of a corner moves |
| `team_metrics` and `territory` | | see 4.1. The new rows of 4.2 and 4.3 move more: `time_to_recovery_s` for 19 [12] of 20 teams, `pass_tempo` for 18 [4] | | `defensive_intensity` differs for 42 of 60 teams and `pass_tempo` for 36. `territory` does not move |

`convert_to_atomic` on GS, gold: `interception` +311 [+364], `keeper_save` -344, `out` -33, `dribble` +47 [+2], `keeper_pick_up` +73, `keeper_claim` +16. `cross` +7, `pass` -7, `receival` -13. On SC: `keeper_save` -163, `out` -32, `dribble` -12, `interception` +12, `receival` +2. These are all types that move.

- **The keeper of a shot with frames does not move,** because the lookup of L3 takes the flagged keeper of the frame. Without frames the wrong player goes, and the shot has the keeper that the events name, or none.
- `territorial_defense` (4.1) reads tackles, interceptions and clearances. With the forms of 4.3 the value differs at 22 players of GS, 1 loses it, and the median goes from 8.57 to 8.16. With all gold-standard forms it differs at 84 of the 148, 26 others get a first value, and the median goes from 8.45 to 10.72. With A or C of 4.1 the table has 6 rows more. The forms of 4.2 and of 4.4 do not move it. On frames of a tracking match only one of its two values exists, today and with each form.
- **The readers of the body part, by code.** It changes at the rows of 4.2 to 4.4 that get `other`. No count of script 2 holds it. Its readers in `silly_kicks` and `scripts` are the four body features of VAEP (the atomic form copies the value), the expected success (`XSuccessModel`), the feature list of the calibration, and two that ask for a header alone: `xg`, at shots, and the rule for the derived dribbles. `other` in the place of `foot` moves nothing in these two.
- By code, not measured: `XSuccessModel` scores each row by its type, its body part and its place. So the expected success changes at the rows of section 4 that get another type or body part, and a new row gets one.
- By code, not measured: the atomic twins of `add_packing` and `add_defensive_credit` count a pass whose next action is a claim or a pick-up of the own keeper as received. `add_defensive_credit` gives an opponent a credit for a `bad_touch`, and none for an `interception`.
- `play_left_to_right` in a shoot-out reads the keeper actions of period 5. GS has 4 of them among 21 rows of a shoot-out. SC has no shoot-out in the sample, so for SC it is not shown.

## 7. The fits

**The rule:** a model whose training rows change is fit again in this cycle, and equal rows give no fit. So the fit is a part of the price of a form, and no question of its own.

By code one kind of model with rows of GS or SC reads the next action: the keeper retention. Its rows are the goal kicks and the passes and throw-ins of the keeper. Its label asks if the team keeps the ball in the next 10 s.
A claim or a pick-up of the other keeper ends that, and it moves the end of the pass before it. The count makes the rows as the trainer makes them.

| Form | Variant | Rows of the sample | Rows that change | Labels that change | Fit again |
|---|---|---:|---:|---:|---|
| 4.1 A, B or C | `default` (GS) | 522 | 0 | 0 | by the comparison of section 8 |
| 4.1 D | `default` | 522 | 14 | 14 | **yes** |
| 4.2 A or B | `default` | 522 | 0 | 0 | by the comparison |
| 4.3 A or B | `default` | 522 | 5 | 3, each from 1 to 0 | **yes** |
| 4.3 C | `default` | 522 | 0 | 0 | by the comparison |
| 4.4 A, B or C | `skillcorner` (SC) | 1,895 | 0 | 0 | by the comparison |

- 0 on the sample does not show equal rows for the whole set. The variant `default` has 3,480 rows of 64 matches, and `skillcorner` has 6,201 rows of 108 matches. The choice of section 8 says what decides for the whole set.
- The rows of 4.3 change in the end of the pass (3 rows) and in the label (3 rows). No row enters the set, and none leaves it.
- **The price of one fit of `default`:** 45.68 s in one process on the DGX, for a trial on the 64 matches in the cycle of 4.159.0. As a Hugging Face job this variant has no measured price. The other variant took 8 jobs, 7 minutes and 0.19 job hours in that cycle. It has the gates of its last fit, with the limits written before the run. A model that fails a gate does not ship, and there is no second fit with a changed gate.

By code no other shipped model has a row that changes. The models with rows of GS or SC are the ghost keeper, the ghost outfield, shot occurrence, cross attempt, keeper retention and the corner models. All but the keeper retention read goals, set pieces, shots, crosses or corners.
With 4.3 A or B, 7 passes of GS become crosses on the sample, because the delivery rule reads the next action. The cross attempt model learns from crosses, and it has rows of SC and of the DFL alone. On SC no action changes its type.
The other shipped models have rows of StatsBomb alone. The expected success is one of them, and it is the one shipped model that reads the body part. So the change to `other` asks for no fit.

> **Correction, 2026-12-29 (from the comparison of section 8).** The sentence "By code no other shipped model has a row that changes" does not hold for four kinds. The ghost keeper `sweeper` and `sweeper_position_only` lose 10 training rows, and the ghost outfield `default` and `position_only` lose 19, each in one SkillCorner match. A save that 4.4 takes away stood directly after a corner with no time, and it gave the latest possible time of that corner. The next action with a time is 5.71 s later. So the phase of play is unknown for 5.71 s more, and the trainers leave such rows out. By the rule of this section these four ask for a fit too. "No fit by the sample" in the row of part 4 in section 13 is true for the sample alone.

Two limits: no trainer ran for this answer, and the larger variants on the Hub were not opened. A model that a user fitted on actions of GS or SC is not seen. A VAEP model reads each type, so that user fits it again.

## 8. The staged data sets: a question for the owner

`tc3`, `xshot17`, `xshot115`, `xcross_probe` and `corners` hold actions of GS or SC with the types of before this cycle. The keeper retention reads its actions from `tc3`, so a new fit of `default` needs a new `tc3`.

| Form | What it gives | What it loses |
|---|---|---|
| **A. The gold standard: the five sets are made again.** The training rows of each model that reads one are made from the old and from the new set, and compared column by column. A row that differs asks for a fit, and equal rows give none | The staged data are what the library gives. The whole set decides each fit, and not the sample | The highest price (below) |
| B. The rows of the keeper retention are made for its 64 and 108 matches and compared. A new `tc3`, its upload and a fit follow only if a row differs | The whole set decides the fit of this one kind of model | The other four sets, and `tc3` if no row differs, keep the types of before. The text of `datasets.toml` names what they do not hold. For the other models the answer stays "by code" |
| C. `tc3` alone is made again, and only if the chosen form changes a row on the sample (4.1 D, 4.3 A or B) | The new fit that the sample shows | The spec stands on the sample for each other form. The four other sets keep the types of before, with a text |

**The price of A:**

| Step | Price | Source |
|---|---|---|
| The staging of `tc3`, `xshot115` and `xshot17` | 1,225 s, 328 s and 181 s on the DGX, 29 minutes in sum | the spec of 2026-12-26, section 9 |
| The staging of `corners` (1,229 matches) | 2,064 s (34 minutes) with 10 workers on the DGX | the spec of 2026-12-23, section 6 |
| The staging of `xcross_probe` (2 matches) | not measured. L3 makes this set again, so its time exists after L3 | the spec of L3, section 11 |
| The upload of `corners` | 97 s for 28.98 GB | the same spec |
| The upload of the other four | not measured. `tc3` had 15.7 GB on 2026-10-20 | `datasets.toml` |
| The comparison of the rows | not measured. The round of L3 makes the same comparison, and this cycle takes its script. If L3 leaves none in the repository, the plan of this cycle names its size | the plan of L3, task B1 |
| A fit of `default` | 45.68 s in one process on the DGX (a trial). As a job not measured; the variant `skillcorner` took 8 jobs, 7 minutes and 0.19 job hours | the spec of 2026-12-18, its part on the keeper retention |

- **The staging needs the DGX.** It reads the raw data of the providers with a token, and neither that token nor the loader goes to Hugging Face. That is the rule in the docstring of `scripts/hf_jobs/stage.py`.
- **The comparison runs on the DGX too,** because it comes before the upload, and the new set is there alone at that time. On Hugging Face it would need the upload first, and its price there is not measured.
- **The fits run as Hugging Face jobs.** The launch question gives the number of jobs from the dry run.
- Each upload, each start of jobs and each commit has a question of its own to the owner. An old revision of a set stays on the Hub.
- B and C hold a part of these steps, with the same sources. The rows of B read more matches than the standing sample, so B runs only with the owner's word on this question.

## 9. The order and the gates

1. The reviews of this spec by the two reviewers and the supervisor. Then the owner approves it and chooses the forms.
2. The plan, with its three reviews.
3. After the merge of L3: one feature branch off `main`. The build, test first for each change of behaviour.
4. The three reviews of the build.
5. **The count of the built converter, before the commit gate of the code.** It runs on the sample, in minutes. The actions of `main` and of the build are compared: each row that comes or goes, and each changed type, result, body part and end. The expected numbers are those of the chosen forms in section 4 and of `convert_to_atomic` in section 6. They are written into the record before the run. The builder runs it, and the supervisor reads the output. A number that differs stops the gate, and its cause comes first. The CHANGELOG takes its counts from this run.
6. The guards of the repository by path. Then a full CI run of the finished tree on a throwaway branch, after the owner's yes.
7. A complete `/final-review` and `/c4`, with a written record. Then the commit gate for the code.
8. The push of the code, which is asked like each other push. Then the steps of the chosen form of section 8 from that commit: the staging, the comparison, each upload, the commit of the record, the start of the fits, and the commit of a model. Each has a gate of its own where it uploads, starts jobs or commits.
9. The last push, the pull request, the merge, the tag and the release. Each is asked in the builder's session.

The release breaks: actions of GS and SC get another type, come or go. The CHANGELOG names each of these by provider with its count.

## 10. The tests

Each row is written first. The expected value stands beside the case. The build adds the new keyword first, with no effect. Then each case of section 4 with no mark is red by its value. A case with the mark (guard) has the result of today, or the result of another case, so it is not red. A guard is shown to work by a fault that is put into the build: the test goes red, and the fault is taken out again. The plan names the fault for each guard. The rows follow the gold-standard forms, and a chosen form changes its rows.

| Part | Case | Expected |
|---|---|---|
| 4.1 | A rebound of an outfield player; the next event is of the own side, of the other side, missing, or in the next period | `interception`, with `success` in the first case alone |
| 4.1 | The same, with a voided event directly after it | the result reads the event after the voided one |
| 4.1 | A rebound with a foul on the same event | two rows: the rebound with its new type, and the foul as today (guard) |
| 4.1 | An own goal that fails its check of the place, for a keeper and for another player | `keeper_save` with `fail` (guard), and `interception` |
| 4.2 | A saved shot, then the `IT` event of the named keeper; also with a voided event between | one `keeper_save` with `success`, and the time, place and event id of the `IT` event |
| 4.2 | The same `IT` event in the next period, or of another player | no save (guard) |
| 4.2 | A rebound of a keeper after a saved shot, and after a pass | `success`, and `fail` (guard) |
| 4.2 | The body codes `R`, `HE`, `LH` and missing, at a keeper action and at a pass | the keeper action: right foot (guard), head (guard), `other`, `other`. The pass keeps `foot` for the last two (guard) |
| 4.3 | An `IT` event of a keeper with each of the two codes, after a `CR` event of the other team that SPADL types as a cross, after one that SPADL types as a pass, and after a pass event | `keeper_claim`, `keeper_claim`, `keeper_pick_up` |
| 4.3 | The same code at an outfield player, and another code at a keeper | no row (guard) |
| 4.2, 4.3 | The conversion report | a receipt that becomes an action is not in `excluded_counts["OTB+IT"]` |
| 4.4 | A shot, then a possession of the keeper; of an outfield player; after a corner; in the next period | one save with `other`, and no save in the three others |
| 4.4 | The derived dribble after a save that goes | it goes too |
| 5 | A call without the keyword, with `None`, and on GS without each new column | an error that names it |
| 5 | An empty set, and a match whose table names no keeper | no save, one warning |
| 5 | Keepers with ids of another dtype | the same rows (guard) |
| 5 | `bridge.to_actions` on the made match of each provider | the keepers of the table reach the converter |

**Tests that hold a rule of today and are turned round:** in `tests/spadl/test_gradientsports.py` the default save of a rebound, the catch by `keeper_touch_type`, the rebound with no goal, the own goal that fails its check, and the two counts of `OTB+IT`. In `tests/spadl/test_skillcorner_inference.py` the save after the shot and the save after a corner. In `tests/spadl/test_skillcorner.py` the save after a shot.
The plan names, for each row of section 4 and each choice of section 2.2, the test that holds it. It names each stored test table that is made again, and each other test that holds a count of saves, after a search by name.

## 11. The size

Each number is a count of added lines, and not of the net. The limits of the owner count the net of a group, so the net is this number or a smaller one.

| Task | Code | Docstring | Glossary | Basis |
|---|---:|---:|---:|---|
| GS: the keyword, the type and the result of a rebound, the own goal | 16 | 14 | 0 | estimate. The same keyword has 13 docstring lines in the DFL converter |
| GS: the save from the `IT` event, its result, one new input column | 17 | 5 | 0 | estimate |
| GS: the pick-ups and the claims, one new input column | 17 | 7 | 0 | estimate |
| GS: the body part of a keeper action, and the report | 6 | 3 | 0 | estimate |
| SC: the keyword and the inferred save with its body part | 13 | 18 | 0 | estimate |
| Both: the warning for an empty set | 5 | 2 | 0 | estimate |
| The bridge | 8 | 0 | 0 | estimate |
| `add_pre_shot_gk_context`: a sentence of its docstring is no longer true. With form A of section 5, three docstring examples get the keyword (`gradientsports.py`, `skillcorner.py`, `utils.py`) | 0 | 0 | 0 | the lines change. One new line of an example is in the first row |
| **Sum, library** | 82 | **49** | **0** | |

| Group | Lines | Basis |
|---|---:|---|
| Library | 131 | the sum above |
| Tests, new | 274 | L3 has 2.09 test lines for each library line, with its new files (1,987 and 949, its open tree of 2026-12-28) |
| Tests, a changed call | 71 | by code, with form A of section 5 |
| Scripts | 0 | by code: the scripts that name `keeper_save` read StatsBomb or make a fixture of the DFL. The comparison of section 8 is not in it |
| Docs | 110 | estimate: a new ADR (ADR-153 has 64 lines), the CHANGELOG, `docs/context/providers.md` (its paragraph on the saves of the two providers) and the text of `datasets.toml`. This spec and its plan go into the commit too, and they are not in the number |

A new fit changes the files and the card of its model, and a new set changes its record. Tools write these lines, and they are in no group.

**Held against measured tasks of L3:** `add_detection_coverage` has 48 lines of code, 43 of docstring and its glossary rows. The repair of the lookup in `spadl/utils.py` has 28 new lines. No task here is as large as the first.
A count far from this sum goes to the owner through the supervisor. The plan names the stop at which the lines are counted.

## 12. Sources

All in `D:\Temp\sk-extra\saves\`.

| File | Hash | What |
|---|---|---|
| `saves_1_r2.out` | `4667e3a369480cce` | sections 3.1 to 3.3 and 4 |
| `saves_a4.out` | `6d0765adbc987ff8` | section 3.4 |
| `saves_1_result.md` | `43039236d90fde50` | the reading of both |
| `saves_d1_r2.md` | `2ae45d268413df91` | section 7 |
| `saves_3_r2.out` | `12d280476774d5d8` | sections 3.2 to 3.4 and 4 |
| `saves_3_result.md` | `d731d4dc90587382` | the reading of it |
| `saves_4.out` | `83eea12197a20def` | sections 3.3 and 4.3 |
| `saves_4_result.md` | `bf136ef0d7e4f904` | the reading of it |
| `saves_2_r6.out` | `de6c698c9ac73eb8` | sections 3.3, 4, 6 and 7 |
| `saves_2_r6_compact.txt` | `8eacb22e7e953012` | the same counts in one table, with a column for each form (section 4) |
| `saves_2_result.md` | `0fc84ce270fdd10c` | the reading of it |
| `saves_5.out` | `9c814c797764dd71` | sections 4.1 and 7 |
| `saves_5_result.md` | `da3282d18b97f62c` | the reading of it |
| `saves_6.out` | `690435e81c307a19` | sections 2.2, 4.1, 4.3 and 6 |
| `saves_6_result.md` | `958f548a30038525` | the reading of it. Its table in section 1 has the players with a value today and then. The count line of the output has 26, 1 and 1 more: the players with a value on one side alone |
| `id_readers.out` | `b1045189efb1e5e9` | section 2.2, the readers of the event id |
| `type_readers.out` | `6f0ba98d88144af9` | sections 4.1 and 6, the readers of a type by its name |
| `type_numbers.out` | `0c183c3f384b6cf4` | section 4.1, the types by number |
| `count_calls.py` | `2c4e90c77fe1b955` | section 5, the calls in the tests (15 and 56) |

## 13. The forms, for the owner's word

The supervisor brings this spec to the owner as one question. Its first form is the gold-standard form of each part. The owner can name a part that takes another form. This list has the forms.

**What the gold-standard forms cost.** The counts are of the sample, and they are exploratory: 20 values of a team on GS and 60 on SC. This table names the largest moves, and section 6 has the other readers.

| Part | What moves | Fits, sets and calls |
|---|---|---|
| 1 | 364 saves of GS become interceptions. `ppda` goes down for each of the 20 values and `defensive_intensity` goes up for each, by 2.27 and 1.30 at most. The hull of 117 of 260 players in `territory` changes. `territorial_defense` changes for 73 of 148 players, and 26 others get a first value | no fit by the sample |
| 2 | 20 saves come. 33 results and 36 body parts of the saves of today change. `ppda` stays. `defensive_intensity` changes for 5 of 20 values, by 0.03 at most, `time_to_recovery_s` for 12, `turnover_line_height_m` for 11 | no fit by the sample |
| 3 | 16 claims and 73 pick-ups come. 65 passes or other actions get another end, and 7 passes become crosses. `ppda` stays. `defensive_intensity` changes for 19 of 20 values, by 0.08 at most, `time_to_recovery_s` for 19, `pass_tempo` for 18 | a new fit of the keeper retention `default` (45.68 s in one process; as a job not measured), and a new `tc3` for it |
| 4 | 163 of the 202 saves of SC go, and 37 derived dribbles with them. The body part of the 39 others changes. `ppda` stays. `defensive_intensity` changes for 42 of 60 values, by 0.07 at most, `pass_tempo` for 36, `time_to_recovery_s` for 34 | no fit by the sample |
| 5 | no action and no metric. The staged sets hold the new types | the staging on the DGX: 29 minutes for three sets, 34 minutes for `corners`, not measured for `xcross_probe`. The uploads: 97 s for `corners`, not measured for the other four. The comparison: not measured. A fit for each model whose rows differ |
| 6 | no value | each direct call of the two converters breaks at once. 71 calls in the tests get the argument |

The size of a move is measured for `ppda`, `defensive_intensity` and `territorial_defense` alone. For the others the count of the changed values is all that is known.

1. **The rebound of an outfield player on GS (4.1).** A moves the pressing numbers of each team. A: an `interception`, with `success` where the own side has the ball next. B: a `bad_touch`. C: a `clearance`. D: the row goes, with a new fit of the keeper retention `default` and a new `tc3`.
2. **The save that the GS converter leaves out (4.2).** A: it comes, and a save directly after a saved shot has the result `success`, so the label `save_from_shot` is true at 53 rows. The 6 saves of today that follow no saved shot keep `fail`. B: it comes, and each save keeps `fail`. C: no new save.
3. **The keeper who takes the ball with the hands on GS (4.3).** A: claims after a cross event, and pick-ups. B: pick-ups alone. C: neither. With A or B the owner takes the codes `CA` and `TWOHANDS` as hands. *What speaks for it:* the name `TWOHANDS`; none of 7,439 events of outfield players has one of the two codes; 84 of the 89 receipts lie in the own penalty area. *What is not known:* no list of the values was read. 22 of the 107 receipts with a code follow an event of the own team, and 3 lie outside the area. The claims are not in the owner's word of 2026-12-28, so A is a wider scope by the owner's choice. With A or B the keeper retention `default` is fit again, and it needs a new `tc3` (7, 8).
4. **The inferred save on SC (4.4).** A: a keeper alone, after a shot with no interruption, in the same period, with no limit of the time (16 of the 39 come more than 10 s after the shot). The label `save_from_shot` stays true at these 39, and no data can check them. B: also after a corner. C: no inferred save, and no true label.
5. **The staged data sets (8).** A: the five sets are made again, and the comparison of the rows decides each fit. B: the rows of the keeper retention alone are made and compared, and an upload and a fit follow only if a row differs. C: `tc3` alone, and only if the chosen form changes a row on the sample.
6. **The direct caller of a converter (5).** A: `goalkeeper_ids` is required, and a call without it is an error. B: it is optional with a warning, and such a call gets no save. C: it is optional with a warning, and such a call gets the rows of today, with the false saves.
7. **The smaller choices of section 2.2.** Each changes what a user gets, so the one question shows them in plain words. The owner's yes covers them, and the owner can name one that takes another form.
   - A rebound right after an event of the own team gets the same type as each other rebound.
   - A rebound of a keeper stays a save, also the 6 of 39 that follow no saved shot. These 6 keep the result `fail`.
   - An own goal at a place that cannot be right is a save for a keeper alone. For another player it is a rebound like the others.
   - A new action of a keeper keeps the event id, the time and the place of the provider. So two actions can have one event id (107 of the 109 new rows). The other form is a suffix on the id.
   - A keeper action whose body part the provider does not name in a known code says `other`, and no more `foot`. That also changes 36 saves of today on GS and the 39 that stay on SC.
   - With form A of part 3, a claim follows a cross event of the provider. 8 of the 16 claims then stand after a row of the type `pass`.
   - A match with no known keeper gets no save, claim or pick-up, and the converter gives one warning.

No form reads the field `reboundOutcomeType` of GS, and the converter does not read it today, so its letters are no question.
