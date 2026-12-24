# Bridge cycle 4: the StatsBomb and Wyscout actions, the data sets made again, and the six fits: design

| | |
|---|---|
| Date | 2026-12-23 |
| Status | Draft r4 with the changes after its three reviews. The line on the old list in 5.1 names the owner's decision 146. The table of defect 1 in 3.9 has 0.137799. Steps 21 and 22 of section 7 name the runs of `scripts/validate_hub_variants.py`. The last row of the first table in section 10 names decision 146. All other text is as in r4 (`6b8e08e22bc36dd4`) |
| Base | `main` at `56fdfa19` (the release 4.160.0), branch `refactor/bridge-statsbomb-wyscout-actions` (local only, no commit) |
| Commits | Three: the code, the record of the data, the model weights (section 5.1). Each commit has its own gate |
| New records | ADR-150 (the StatsBomb and Wyscout actions through the bridge; the form of an events-only load; the World Cup file). Amendments: ADR-062, ADR-128, ADR-130, ADR-145, ADR-146 |

**This file is not a part of a commit** unless the owner says "commit the spec". No message id, no finding id and no section of this file goes into the library, the tests or the docs.

**Words of this file**

- "Measured" means a count from a named result file (section 10). "By code" means that I read the named lines and did not run them. "Calculated" means arithmetic on measured numbers.
- "The draft" is `cycle4_draft.patch` (`f187483db852b118`) on `56fdfa19`, plus the made World Cup file (`540fd28b9a537d98`). The draft is the basis of the build, not the build. Each line lands through this spec, failing test first.
- "The standing sample" of this cycle is `sample_events.json` (`a80552ee7e3b0442`): 176 matches. Section 3.10 gives its rules.
- "`main`" is the tree of 4.160.0. A line number with no other word is a line of `main`.
- "Text id" is an id as text, for example `"7584"`. "Integer id" is the same id as a number.
- "Tried" means that a change ran on a copy of the draft, with a named result file. "Not tried" means that I ran nothing.

## 1. What a user gets

1. **`silly_kicks.bridge.to_actions` reads the typed tables of all five providers.** On `main` it reads three (`silly_kicks/bridge.py:656`). A user of StatsBomb or Wyscout data gets the actions, the frames and the seen areas of one match from one set of tables.
2. **StatsBomb: no value of an action changes.** In all 3,961 open matches 7,964,268 of 7,964,268 actions are equal. In the 327 stored matches 670,241 of 670,241 are equal. Only the form of the ids is new: text, as in the frames.
3. **Wyscout: a player that the file does not name is missing.** The file writes the player 0 there. In 70 public matches this is 435 of 90,856 actions. 55 times move by at most 1 ms. No other value changes, and the ids are text.
4. **A direct caller of a converter sees no change.** `silly_kicks.spadl.statsbomb.convert_to_actions` and `silly_kicks.spadl.wyscout.convert_to_actions` keep each line and their integer ids.
5. **Two models learn from the crosses and dribbles of today.** The pass-completion model and the expected-success model are older than the one cross rule (4.144.0) and the dribble repair (4.159.0). In the 64 matches of the World Cup 2018, 519 balls that they learned as crosses are passes today, and 442 passes are crosses.
6. **The expected-receiver model learns from its data made again.** Its data set `sb360` still holds frames that were made before 4.136.0.
7. **Three models are checked and are expected to stay:** win probability, match outcome and the corner pair. A shipped file changes only where the fit differs.
8. **The World Cup 2018 test file holds what the converter gives today**, and a test holds it there.

## 2. What is in and what is not

### 2.1 The owner's words

**Decision 143** (question header "Next cycle"). The question: "What should the next cycle hold? By your order of 12/15 the last part of the bridge is the StatsBomb and Wyscout actions. Ragna's price paper is in; I read its counts at the source. The standing sample holds no match of either provider, so the trials ran on 90 StatsBomb matches (80 open, 10 stored) and 70 public Wyscout matches. StatsBomb: 184,744 of 184,744 actions equal; the ids change from integer to text. Wyscout: 90,856 actions; 55 times move by at most 1 ms, and 435 actions with the made player 0 read as no player. In every option these stay for later cycles: the keeper probe of xCross, L2, L3, the campaign cycle, 3b, the library xG, the id-gate cycle, item 12b, the legacy drivers."

The answer: "Both, bridge complete (Recommended)". Its text: "Gold standard. StatsBomb and Wyscout actions through the bridge at every site. sb360 and corners made again, so all stored data has one id form. The receiver model fitted again; the other five StatsBomb models fitted and compared. Measured: StatsBomb draft 193 new, 147 removed lines; Wyscout library draft 47 lines; six fits 8.92 job hours, 0.27 dollars. Not measured: three script sites, the Wyscout tests. One more decision in the cycle: the corner parity number."

**Decision 144** (question header "Test file"). The question: "Which form should the repair of the World Cup 2018 test file take? Ragna's trial for the bridge move showed two old defects on main. The script that makes this file of StatsBomb actions has failed since 4.56.0. The file dates from 3.0.0 and holds 128,484 actions; the converter gives 128,363 today. Ragna traced each difference to a known cause: StatsBomb changed its open files, and releases 3.15.0, 4.144.0 and 4.159.0 changed the converter. No library defect shows. 20 test files read the file. I read the counts at the source. By your decision 99 the repair is part of this cycle."

The answer: "Make it again (Recommended)". Its text: "Gold standard, and the design of the file from April: it is made again when the converter changes. The script is repaired (three defects) and reads a fixed revision of the open data. A new test compares one of the 64 matches with the converter. Measured: 51 new and 12 removed lines in 4 files; one new binary file of 6.5 MB, and one more with each later change of the converter; 399 tests pass on both pandas versions; the id checks pass as before. The file keeps integer ids, as its tests expect."

**Decision 145** (question header "Corner check"). The question: "Which tolerance should the parity check of the corner model get? The check compares a new fit with the stored fit on one number, the zone log-likelihood of the cross-validation. A new fit that is worse by more than the tolerance is refused, and the shipped model stays. Today the number is not set, so the check refuses each compare run. The cycle of 4.160.0 left the number to you, after a measure. That measure exists now: three fits of one staged data revision gave 71 of 71 equal numbers on the HF machines (x86). I compared the three files myself. In this cycle the corner model is fitted and compared on the corner data made again, so the check needs its number."

The answer: "Zero (Recommended)". Its text: "Gold standard by the measure: a fit on the HF machines repeats exactly, so a worse value is a real change. It stops the run, and you decide with the numbers in hand. An equal or better value passes. Not covered: a fit on the DGX (arm64) can stop on a last-bit difference. That spread is not measured; the fits of this cycle run as HF jobs."

The source of the three texts is the supervisor's record `2026-12-15-bridge-cycle-owner-decisions-verbatim-C.md`.

### 2.2 In

| Part of a decision (the supervisor's reading of 143 is a to f) | Section |
|---|---|
| (a) The StatsBomb actions through `bridge.to_actions` at all five script sites | 3.1, 3.2, 3.3 |
| (b) The Wyscout actions through it, with the driver and the tests | 3.4 |
| (c) `sb360` and `corners` made again, so all stored data has one id form | 3.7 |
| (d) The receiver model fitted again | 3.8 |
| (e) The other five StatsBomb models fitted and compared; a model file changes only where the fit differs | 3.8 |
| (f) The corner parity number: zero (decision 145) | 3.8, 3.9 |
| The World Cup 2018 test file made again (decision 144) | 3.5 |

**Work that these parts need, and that no decision names.** I name it here so that it does not come in without a word.

- The keys of the stored results (section 3.6). Without new keys a corpus run mixes results with integer ids and results with text ids.
- Six defects on `main` (section 3.9). Four of them stop or blind the fits of this cycle. One lets a stored result of old actions pass for a new one. One stops the comparison of a new receiver model with the shipped one. Decision 99 says: "We are not parking this in yet another Todo. If there is an issue, it gets investigated and solved now."

### 2.3 Not in

By the words of decision 143: the keeper probe of xCross, L2, L3, the campaign cycle, 3b, the library xG, the id-gate cycle, item 12b, the legacy drivers. By decision 144: text ids in the World Cup file, and the frozen form of the file. No committed study is made again (section 4).

## 3. The parts

### 3.1 The StatsBomb actions in the library

`to_actions` gets the entry `"statsbomb"`. The converter keeps all rules. The new function `_statsbomb_actions` gives it the facts of the typed tables in the form of the provider's file. It must do five things. In the draft a test and a mutant hold points 2 to 5. Point 1 gets both in the build.

1. **The order.** It gives the events in the order of `sequence`, the place in the file. The typed reader writes the rows in that order, so the sort changes nothing for a table as read. It counts for a caller who put the rows in another order. I turned the rows of 20 matches. With the sort, all 20 give equal actions. Without it, 0 of 10 StatsBomb matches and 3 of 10 Wyscout matches do. The reason is events that share a time.
2. **The direction.** The typed positions show the home team to the right. The converter reads the acting team to the right. So it turns the positions of the away team back.
3. **The rounding of the way back.** It rounds a position to 6 digits. A match file of data version 1.0 states no fidelity, and the converter then reads the fidelity from whole numbers (`silly_kicks/spadl/statsbomb.py:216-285`). Without the rounding each position moves by 0.394 m along the pitch and 0.3825 m across it.
4. **The height of a shot.** An end with three values has the finer cell. Without the height, the end of 15 to 35 shots of an old match moves by 0.3825 m across the pitch.
5. **The ids.** The converter gets integer ids. The typed ids go into the result in their place (`_with_typed_ids`, on `main` `_gs_with_typed_ids`). A missing id stays missing.

**The fidelity.** The function passes both fidelities of the match file. The draft has no test that holds the shot fidelity, and the build adds it (section 8). The released open-data loader passes none and lets the converter find them. The two ways give equal actions in all 3,961 open matches. The match lists state this (`fidelity.json`):

| Data version | Fidelities that the list states | Matches |
|---|---|---|
| 1.1.0 | both, as 2 | 3,718 |
| 1.1.0 | the shot fidelity alone, as 2 | 46 |
| 1.1.0 | none | 7 |
| 1.0.2 and 1.0.3 | none | 188 |
| no metadata | none | 2 |

My first sample held none of the 46. The rule of the sample now takes them in (section 3.10), and the full count below holds all 46.

**An event that the typed tables leave out, and a match that the reader refuses.** The typed reader can lose data in two ways. The loaders of `main` have neither for the actions.

- It puts some events into `left_out` (ADR-142, decisions 4 and 5). Such an event has no period or no time, a period outside 1 to 5, a new type, or an id with no integer form. For the other three providers `to_actions` reads some of these records back, because their real files hold such events.
- It refuses a whole match with `StatsbombFileError`. One case is a team that is not of the match (`silly_kicks/ingest/statsbomb/_map.py:617`).

So I counted both, in all open matches, with the supervisor's word (`full_all.json`):

| Files | Matches read | Matches refused | Events in `left_out` |
|---|---|---|---|
| StatsBomb, all open matches | 3,961 of 3,961 | 0 | 0 of 13,911,986 |
| StatsBomb, all stored matches | 327 of 327 | 0 | 0 |
| Wyscout, the 70 matches of the sample | 70 of 70 | 0 | 0 of 116,822 |

The same run compares the actions of the two loaders: the one of `main` and the one of the draft. They give the same 7,964,268 actions in 20 columns. No value differs. Only the three id columns have another type. The run repeats on the final tree (section 7, step 3). For Wyscout the count stays at the 70 matches, by the supervisor's ruling: no fit reads this data.

The rule for these two providers is the rule of ADR-142: such an event gives no action, and `left_out` and the report name it. A trial on small made files shows what that means:

| The event | From the file (`main`) | Through the bridge |
|---|---|---|
| A new type (both providers) | no action | no action; the other actions are equal |
| StatsBomb: no period, period 6, or no time | an action with a missing period, period 6 or no time | no action |
| Wyscout: no period, or an unknown period | an action in period 1 | no action |
| Wyscout: no time | an action at second 0. If the file gives `null`, the driver stops with an error | no action |
| A player id with no integer form (both providers) | the loader or the driver stops with an error | no action |

The bridge is the safer form: the driver on `main` puts an event with no period into the first half. The docstring of `to_actions` gets this rule, and a new test holds the first three rows (section 8).

### 3.2 The five script sites

On `main` five scripts call a converter themselves. In the draft no script does.

| Site on `main` | What it is | After |
|---|---|---|
| `scripts/_loader_pining.py:758` | the loader of the stored matches | `to_actions` on the tables that the loader reads for the frames. The file is read once in place of two times |
| `scripts/_sb_open_data.py:323` | the loader of the open data | `read_statsbomb_match` on the cached files, then `to_actions` |
| `scripts/build_sb360_coverage.py:210` | the coverage study of the 360 data | the actions of the open-data loader. The study still reads the raw 360 records for its own count |
| `scripts/build_worldcup_fixture.py:184` | the script of the World Cup file | section 3.5 |
| `scripts/validate_team_kpi_reliability.py:223` | the Wyscout driver | section 3.4 |

Points that a reader of the diff needs:

- **`xg` and the names.** The loaders take the provider's shot xG and the player names from the typed tables. The values are equal to those of `main` on the 86 open matches and on the ten stored matches of the sample. A shot with no xG value gives NaN, and a player with no name gives no name. I saw both in a trial on the draft, and the build adds the test lines (section 8).
- **`player_jersey` has the dtype `object`.** On `main` the dtype follows the data (`int64`, or `float64` where a player has no entry). In a stored parquet file it stays an integer column. No script, test or library module reads it.
- **`home_team_id` is text** in what the open-data loader and the stored loader return. `OpenDataRef.home_team_id` stays an integer, because it comes from the match list. One end-to-end test still demands an integer, and the build corrects it (section 3.11).
- **Time.** An events-only load of an open match takes 0.310 s in place of 0.092 s (mean of 86 matches, one process). In the full count with 12 workers it takes 0.338 s in place of 0.122 s. So one pass over the 3,961 open matches takes about 14 core minutes more, or 0.03 job hours for each open-data trainer (calculated).
- **No cache folder.** The typed reader reads files. With no cache folder the open-data loader writes the two files into a temporary folder and removes it after the load. It then also asks for the match list again for each match. Each campaign job and each corpus run has a cache folder.
- **Two loads at one time.** Each load now asks for the match list of its competition. Two loads on an empty cache folder write that list through one temporary name. One of them can then stop with `FileNotFoundError`; I saw it in a trial. The HF jobs read a full snapshot, so they are safe. The build writes the cache files with the atomic writer of `scripts/_driver.py`, which gives each writer its own temporary name (section 3.11). That writer also notes each file, and a check at the end of the process fails if a noted file is gone (`scripts/_write_confirm.py`). With no cache folder these files are gone by then. So the load removes its cache files from the note.

- **One event id two times.** The typed tables keep both rows and count the second one (`copy_index`). `to_actions` then equals the converter. But both loaders of the draft stop at such a file (`InvalidIndexError`), because they look up the xG and the names by event id. `main` loads it. A made file shows both (`probe_dup.txt`). No open and no stored match holds such an id: all 3,961 and all 327 load. The build takes the first row of each id, as the DFL loader does (`scripts/_loader_pining.py:915`). Both actions then have the xG of the first row, and its value in each column of `preserve_native`. The player names follow the player id. I build no exact form for the second row, because no match that we hold has the case.

**Three points that the supervisor asked for.** Two are about the lineups:

- The strict lineup reader reads all 327 stored matches and refuses none.
- Its `left_out` rows are 108 match persons with no id: 72 managers and 36 referees, 3 in each of 36 matches, with the reason `no_key`. `silly_kicks/ingest/statsbomb/_map.py` states the same counts. No action reads a match person.

The third point is the time of an events-only load, above.

### 3.3 `scripts/_sb_raw.py` and `scripts/_sb_roster.py`

After section 3.2 no script reads these two modules. The draft does this:

- `flatten_events` and `parse_metadata` move to `tests/_sb_raw.py`. They are the reference of the tests, because they lead from the file to the converter without the bridge. 14 test files change their import line.
- `parse_roster`, `scripts/_sb_roster.py` and their tests go. The typed reader gives the lineups. Section 8 lists each test that goes, with the test that holds its check now.

The other form keeps the module in `scripts/`. I recommend the move: a module in `scripts/` that only tests read invites a sixth site that does not use the bridge. It is a point for A and B (section 5.2).

`AGENTS.md` line 141 names `_sb_raw` as the single source of the loader. Its new text: "**The StatsBomb actions, frames and areas come from the bridge**, in each loader; `tests/_sb_raw.py` (`flatten_events`) is the reference of the tests, and no script reads it. (ADR-062/146/150; `docs/context/corpus-drivers.md`)". The inventory `tests/fixtures/agents_md_invariant_inventory.json` keeps its tokens.

### 3.4 The Wyscout actions: library, driver, tests

**Library.** `to_actions` gets the entry `"wyscout"`. The function `_wyscout_actions` gives the converter the events in file order, with tags and positions in the percent of the file.

- **Places.** Some events have a placeholder in the place of a position. The typed tables hold no position there and keep the two given numbers. The function gives the converter those numbers, so the converter does what it did.
- **Times.** The file gives seconds with six decimals. The typed table holds microseconds. The function rounds to the millisecond that the converter reads. The old driver rounded a half millisecond in another direction, so 55 of 90,856 times move by at most 1 ms.
- **The player 0.** The file writes 0 for a player that it does not name. The result has a missing player. On `main` the driver makes a player with the id 0: 435 of 90,856 actions.

**Driver.** `scripts/validate_team_kpi_reliability.py` reads the matches with `read_wyscout_matches` and takes the actions from `to_actions`. Its own code for the Wyscout file goes. The study of the driver compares team numbers over matches.

| 70 matches, `main` against the draft | Count |
|---|---|
| Rows equal in number | 70 of 70 matches, 90,856 actions |
| Times that differ (by at most 1 ms) | 55 |
| Player 0 that is missing now | 435 |
| Other values that differ | 0 |
| Team numbers that differ | 16 of 6,160; the largest relative difference is 0.0000014 |
| Time | 21.0 s, now 27.8 s |

**Three changes for a user of the driver.**

- The matches come in the order of the matches file. On `main` they come in the order of their first event. So `--max-matches N` takes other matches. The set of all matches is the same.
- The folder of `--wyscout-dir` must also hold `players.json`, `teams.json` and `competitions.json`. On `main` the events files and the matches files are enough. Without the three files the driver now stops with an error.
- The reader refuses an events file and a matches file that do not fit (`silly_kicks/ingest/wyscout/_map.py:501-514`). There are two cases: a match with no event, and an event of a match that the matches file does not hold. The driver of `main` left both out without a word.

**The committed study.** `docs/research/tf52_team_kpi_reliability/` names its own run commit and is not made again. No record of the public Wyscout set enters the repository. The tests use made events.

### 3.5 The World Cup 2018 test file (decision 144)

**What it is.** `tests/datasets/statsbomb/spadl-WorldCup-2018.h5` holds the actions of 64 matches. 20 test files read it. 11 read it directly, 5 through `tests/spadl/_id_spellings.py`, and 4 id-gate files through `tests/id_gate/_inputs.py`. 213 of the 458 entries of the id gate take their tables from it. The file dates from 3.0.0. By its design of 2026-04-29 it is made again when the converter changes. That was not done, because the script has failed since 4.56.0.

**What changes.**

| | On `main` | In the draft |
|---|---|---|
| Actions | 128,484 | 128,363 |
| File | 6,350,528 bytes | 5,634,132 bytes, `540fd28b9a537d98` |
| Script | fails | three defects repaired; reads the open data at the revision of `datasets.toml` (`4b73468`); refuses pandas 3 |
| `tests/id_gate/_inputs.py` | adds the columns that the old file lacks | +2 -4 lines |

**This part has grown since question 144.** The question says 51 new and 12 removed lines in 4 files, and a file of 6.5 MB. In the draft the same 4 files have 109 new and 22 removed lines:

| File | Lines |
|---|---|
| `scripts/build_worldcup_fixture.py` | +30 -16 |
| `tests/scripts/test_worldcup_fixture.py` | +60 |
| `tests/datasets/statsbomb/README.md` | +17 -2 |
| `tests/id_gate/_inputs.py` | +2 -4 |

The cause is four tests in place of one, the same bytes in each run (point c), and the text of the README. The file is smaller, 5.6 MB, because it holds no query index.

**(a) The file holds the converter's values. In two groups of columns it does not hold its types, and one column is extra.**

- The ids `game_id`, `team_id` and `player_id` are integers. The bridge gives text. The tests of this file expect integers, and the id gate makes its text forms from them.
- The flags `shot_blocked`, `cross_blocked` and `cross_native` are 1.0, 0.0 or missing. The bridge gives nullable booleans, and an HDF table holds none.
- The column `possession` is extra: `to_actions` does not give it. The script takes it from the typed table `events_statsbomb` by `original_event_id`. A made dribble has no event, so 2,090 of the 128,363 actions have no value there. All 2,090 are dribbles. In all 64 matches the values are equal to those that the released loader gives (`wc_file_check.json`).

The README of the folder says the three points, so that no reader takes the file for the output of `to_actions`. It also gets the two corrected match names: `7298.json` is Chelsea FCW and Manchester City WFC, `7584.json` is Belgium and Japan at the World Cup 2018.

**(b) What the test match shows.** The new test compares match 7584, because its raw file is committed. Five releases changed the converter since the file was made, and each of the five changes this match (counts from the walk through the releases):

| Release | What changed in match 7584 | Matches of the 64 that change |
|---|---|---|
| 3.15.0 | 2 values of `end_x` and 2 of `end_y` | 36 |
| 4.56.0 | two new columns, no value | 64 |
| 4.86.0 | 31 values of `cross_blocked` | 64 |
| 4.144.0 | 20 values of `type_id`, and the new column `cross_native` | 64 |
| 4.159.0 | 2 dribbles go (2,140 actions, now 2,138) | 52 |

So this one match would have shown each of the five. A later change can miss it: a rule that touches a rare event need not touch this match. The test guards the file against the known kinds of change and is no proof for the other 63 matches. The proof for all 64 is a run of the script (point c).

**(c) Two runs give the same bytes.** The first form of the repair gave equal values and other bytes in two runs. The cause: HDF5 stores a creation time in each table and in the query index of each table. The script now writes no index and no times. Two runs then give the same file. This holds on the PC (x86) and on the DGX (arm64), with pandas 2.3.3, PyTables 3.11.1, HDF5 1.14.6 and zlib 1.3.2. A reviewer shows on the DGX that the committed file is the script's output:

```
cd <checkout of the tree>
~/refactor-c6/fmt/s3/bridge/nc/fit/venv/bin/python -B scripts/build_worldcup_fixture.py --quiet \
    --cache-dir ~/refactor-c6/fmt/s3/bridge/nc/nx/sp/raw_cache --output <new file>
sha256sum <new file> tests/datasets/statsbomb/spadl-WorldCup-2018.h5
```

**(d) The raw files.** The 64 event files and the match list come from the stored snapshot of the open data (`sb_open`, revision `4b73468`). The snapshot holds the content of each file, not its bytes. I wrote each file in StatsBomb's own format. Then I compared its git blob hash with the file listing of GitHub for revision `4b73468`. 64 of 64 event files are equal (192,438,382 bytes), and so is the match list `43/3.json` (114,527 bytes). So they are the files of that revision, byte for byte. **The 64 files and the match list need no download.** The listing of GitHub is a read from the network: three calls of its API on 2026-12-23, 08:22Z to 08:25Z.

On `main` the script asks the network for the match list again when its stored copy is older than seven days. The script reads a fixed revision now, so the age has no meaning. The build removes the age rule (section 3.11). A run on this folder then needs no network on any day. A reviewer repeats the check on the DGX:

```
cd ~/refactor-c6/fmt/s3/bridge/nc/nx/sp
python3 -B rawcheck.py events_tree.tsv matches43_tree.tsv raw_cache
```

**(e) Each new behaviour of the script has a test** (`tests/scripts/test_worldcup_fixture.py`):

| Test | It holds |
|---|---|
| `test_the_worldcup_file_holds_what_the_converter_gives` | the file equals the converter for match 7584, with the column `possession`. `original_event_id` is outside: the committed raw file comes from another revision of the open data, with other event ids |
| `test_two_runs_write_the_same_bytes` | the bytes do not follow the clock |
| `test_the_script_refuses_pandas_3` | pandas 3 is refused with a clear text, and nothing is written. Pandas 2 cannot read the text columns of an HDF file from pandas 3 |
| `test_the_script_reads_the_open_data_revision_of_the_campaigns` | the revision of the script is the one of `sb_open` in `datasets.toml` |

On the file of `main` the first test fails and the other three pass. On the made file all four pass. Seven mutants of the script fail, each at the expected test.

### 3.6 The keys of the stored results

A corpus driver stores one result for each match under a key. A result with integer ids must not mix with a result with text ids. The rule of this cycle: **each stored result with rows of StatsBomb or Wyscout actions gets a new key.** Two lists give the population (`readers2.txt`). The first holds the scripts that import a loader of the actions. The second holds the scripts that read a staged data set or the shared stages of the open data. Four trainers stand in the second list alone: expected success, win probability, the receiver and the corner pair. The table covers both lists.

| Kind of key | What changes |
|---|---|
| The form of the pining loader (`FRAMES_FORM`, `scripts/_loader_pining.py:45`) | `"typed-3"` becomes `"typed-4"`. It moves each driver whose key names the form. This holds for the frames of all providers |
| Drivers that name no form | a new version by hand: `xsuccess-shard-2`, `pass-completion-shard-2`, `match-outcome-shard-2`, `win-probability-shard-2`, `cross-def-sb-2`, `census-fit-2`, `census-score-2`, `xsuccess-evolve-shard-2`, `match-outcome-calibration-2`, `match-outcome-calibration-stats-2`, `territory-counterfactual-2` (new), `sb360-coverage-5`, `team-kpi-4` |
| Stages that read a staged data set (`corner-snapshots-4`, `receiver-rows-3`) | nothing by hand. The key holds the revision of the data set, and that revision is new (section 3.7) |
| The staged data sets `tc3`, `xshot17`, `xshot115`, `xcross_probe` | nothing. They hold no StatsBomb unit, and a new form does not ask for a new staging |

**The events-only loads name no form on `main`.** This is the fourth defect of section 3.9, and its repair is part of this section. The drafted form has three parts. The events-only load of the pining loader names `FRAMES_FORM`. A count pass passes on the form of the load that it gets. Each of the eight scripts that use such a load names the form in its key.

**The open-data loader keeps no form** (`Load(load, frames_form=None)`). One constant covers all providers. With the constant, a later change of the DFL frames would drop the stored results of 3,961 open matches that did not change. So its readers have a version by hand, as in the table.

### 3.7 `sb360` and `corners` made again

| | `sb360` | `corners` |
|---|---|---|
| Live revision | `karstenskyt/hf-refit-sb360@44b89fdd` | `karstenskyt/hf-refit-corners@139f1d27` |
| Units | 30 StatsBomb matches | 1,229: 895 SkillCorner, 327 StatsBomb, 7 DFL |
| Why again | the frames were made before 4.136.0; the ids are integers | the StatsBomb ids are integers; the data set has one generation, so all units are made again |
| Size | 11.6 MB; 21.4 MB made again | 28.98 GB |
| Read by | the receiver model | the corner pair |

- Both stay private in `karstenskyt`. The licence class of the units does not change. No match id of a licensed unit is in this file.
- The 327 stored StatsBomb matches are 291 matches of the open data and 36 licensed matches. The 30 units of `sb360` are 30 of these 36 (`counts_r2.json`).
- `sb_open` holds the raw files of StatsBomb and stays. `tc3` and the xShot and xCross data sets hold no StatsBomb unit and stay.

**How.** The tool is `scripts/materialize_tc3_frames.py`, as in the last cycle. It refuses a tree with an edit (ADR-037), so it runs on a clean checkout of commit 1. The raw files are on the DGX. No download is needed. The new files go into a new folder. The folder of the live revision stays as it is, because the check below reads it.

**The check before the upload.** The files of the live `corners` revision are on the DGX. The check compares the new units with them:

- The 902 units of SkillCorner and DFL are equal in each value and each type.
- The 327 StatsBomb units are equal in each value after the ids are read as text. `game_id`, `team_id` and `player_id` are the only columns with another type. For the actions this holds in the ten stored matches of the standing sample (measured).
- A unit that breaks one of the two rules stops the upload and goes to C.

For `sb360` no such rule is possible, because its frames change by design. The check there: the same 30 units, and a table of the differences from the live revision, each with its cause. C reads the table before the upload gate.

The check tables of both data sets hold counts, column names and unit ids. They hold no value of a row, and they are not committed.

**The policy check of `datasets record`** runs on the real unit list before the staging. In the last cycle a stand-in record hid a refusal of this check.

### 3.8 The six fits

#### The runs

| Model | Data | Campaign file and mode | Certification |
|---|---|---|---|
| receiver | `sb360`, and the pool `tc3` | `cycle6_refit.toml`, refit | owner |
| expected success | `sb_open` | `cycle6_refit.toml`, refit | public |
| pass completion | `sb_open` | `cycle6_refit.toml`, refit | public |
| win probability | `sb_open` | `cycle1.toml`, rematerialize | public |
| match outcome | `sb_open` | `cycle1.toml`, rematerialize | public |
| corner pair (two files, one job) | `corners` | `cycle1.toml`, rematerialize | owner |

The refit mode is for a model whose data or rules changed. `verify` passes such a model on its own acceptance gates and reports the comparison. The rematerialize mode demands the shipped model again within the tolerance (ADR-128, ADR-130). It is the "compare run" of the owner's words. Each run takes its jobs by name (`--jobs`), so no other job of the two files runs.

**The receiver reads a second data set.** Its job names the pool `tc3`: the 64 Gradient Sports matches of that data set. The trainer fits with the pool and without it (`train_receiver_model.py:410-420`). It keeps the pool if the held-out top-1 on the StatsBomb passes does not fall. The shipped fit left the pool out: 0.5097 without it, 0.4876 with it. Both sides have new data now, because `tc3` was made again on 2026-12-21, after the shipped fit.

If the new fit keeps the pool, three things change:

- The model learns from two providers.
- `top1_cv` covers the passes of both. So it does not compare with the shipped number.
- The manifest row expects `providers_trained = ["statsbomb"]`, so `verify` fails.

The run then stops, and the owner gets one question.

#### The matches of each fit

A fit must say that it read each match. Step 17 checks this before a `verify` counts:

| Fit | Where the number stands | It must be |
|---|---|---|
| expected success, pass completion, win probability | `metrics.json`: `n_attempted`, `n_failed`, `n_excluded` | 3,961, 0 and 0 |
| match outcome | `model.json`: `n_matches`, counted from the rows | 3,961 |
| receiver | `metrics.json`: `n_matches`, counted from the rows | 30 |
| corner pair | `metrics.json` in each of the two folders: `n_attempted`, `n_failed`, `n_excluded`, `n_games` | 1,229, 0, 0 and 1,229 |
| the pool of the receiver | no number. A failed match stops the stage, with the fifth repair of section 3.9 | the stage done |

Another number stops the run and goes to C.

**The committed fits have no failed match.** The fifth defect of section 3.9 could let one through. The stored records show that it did not (`fit_records.json`, and the job logs of 2026-11-10 for the pool):

| Committed fit | Run | Record | Matches |
|---|---|---|---|
| expected success, pass completion | `a1a3b52f` | `metrics.json` of the weights | 3,961 attempted, 0 failed, 0 excluded |
| win probability | `6771c1d1` | `metrics.json` of the weights | 3,961 attempted, 0 failed, 0 excluded |
| match outcome | `6771c1d1` | `model.json`, `n_matches`, counted from the rows | 3,961 of 3,961 |
| outfield ghost, two variants | `244e1bad` | `metadata.json`, `corpus_provenance.n_games`, counted from the rows | 179 of 179 |
| corner pair | `244e1bad` | `metrics.json` in each of the two weights folders | 1,229 attempted, 0 failed, 0 excluded |
| receiver | `a1a3b52f` | `metrics.json`, `n_matches`, counted from the rows | 30 of 30 |
| the pool of the receiver, which the fit left out | `a1a3b52f` | no record in the repository; the job logs | 64 of 64 |

#### Where a fold, a split or an order reads an id, and what the text form does there

This table is written before any fit runs. "Nothing" means: the code turns the id into text itself, or the order of the ids has no effect.

| Trainer | Where it reads an id | What the text form does |
|---|---|---|
| receiver | `train_receiver_model.py:288-295` makes `"<provider>:<id>"`; the folds (`:127`, `:152`) read that text | nothing |
| expected success | the shard holds `str(match_id)` (`train_xsuccess.py:37`); the folds read it as text (`silly_kicks/xsuccess/_training.py:78,86,88`) | nothing |
| pass completion | the shard holds `str(match_id)` (`train_pass_completion.py:53`); the folds read that column (`silly_kicks/expected_passing/_training.py:54-60`) | nothing |
| match outcome | a group by match with no sort (`silly_kicks/match_outcome/_training.py:113`); the acceptance folds go round the match list (`:83-85`) | nothing |
| **win probability** | the shard holds the raw ids; the folds read the raw `game_id` (`silly_kicks/win_probability/_training.py:133-140`); one order reads date and id (`:73`) | **the folds can move.** The fold tool sorts the matches by id and then puts the largest match into the lightest fold. Text sorts in another order than numbers, so two matches with the same number of rows can change places. The final model reads no fold. The order by date and id cannot matter: no team has two matches on one date (7,922 team dates) |
| corner pair | the ids are read as text (`train_corner_routines.py:229`), then the folds (`:241`); the parts come in the order of their keys (`:295`) | nothing |

**A correction.** The addendum of my price paper says "yes" for pass completion in this table. That is wrong: the shard holds the id as text already.

**Measured** on the first match of each of the 80 open match lists (`idform.json`), and on ten matches of `sb360` (`idform_frames.json`):

| Trainer | Training rows | Folds | Held-out numbers | Fitted model |
|---|---|---|---|---|
| expected success | 164,703, equal in 80 of 80 | equal | not fitted | not fitted |
| pass completion | 68,065, equal in 80 of 80 | equal | equal | not compared; its rows are equal |
| match outcome | equal in 80 of 80 | equal | equal | equal (rho 0.01260855343044586) |
| win probability | 164,703, equal in 80 of 80 | 2 matches change places | ECE 0.0534252 to 0.0539936; slope 0.9992049 to 0.9986658; Brier 0.1429984 to 0.1435463 | equal |
| receiver | 15,603, equal in 10 of 10 | nothing to move | not fitted | not fitted |
| corner pair | 949, equal in 10 of 10 | nothing to move | not fitted | not fitted |

#### What I expect of each fit, and why

| Model | Shipped fit | Expected | Cause |
|---|---|---|---|
| receiver | 4.140.0 | other parameters | the frames of 4.159.0 and later |
| expected success | 4.140.0 | other parameters | the cross rule (4.144.0), the dribble repair (4.159.0) |
| pass completion | 4.140.0 | other parameters | the same. On 64 matches the rows go from 56,439 to 56,516 |
| win probability | 4.150.0 | equal parameters, other held-out numbers | the held-out numbers are over the action rows. 114 dribbles fewer in 64 matches (4.159.0) change the rows, and the text ids change the folds |
| match outcome | 4.150.0 | equal | the goals do not change (64 of 64 matches equal) |
| corner pair | 4.160.0 | equal | the same rows, the same folds |

The section "Retrains owed" of CHANGELOG 4.144.0 names expected success and pass completion, among other models, because their training rows read the cross rule. This cycle pays these two.

**Earlier full fits show what to expect.** Three campaigns fitted the two success models and the receiver after the cross rule: at `6eee84ce`, `3ec4b79a` and `aece4fa8`, in November 2026. Each success model read the 3,961 open matches, with 0 failed. The three results are equal. No release holds one of these fits. Their files are on my PC and on the DGX, so I needed no download (`earlier_fits_pc.txt`, `earlier_fits_dgx.txt`). These fits hold the cross rule. They do not hold the dribble repair (4.159.0), the text ids, or the frames of 4.158.0 and later. So they are plan values, and not the result of this cycle.

| Number | Shipped fit | The earlier fits | I expect |
|---|---|---|---|
| pass completion, ECE (its stop number) | 0.006436 | 0.004401 | better. The limit is 0.006758: **no stop** |
| pass completion, Brier | 0.129346 | 0.131046 | worse |
| pass completion, AUC | 0.794063 | 0.790641 | worse |
| pass completion, pass rows | 3,337,914 | 3,346,702 | 3,346,702 |
| expected success, Brier (its stop number) | 0.083822 | 0.084210 | worse, about 0.0843. The limit is 0.088013: **no stop** |
| expected success, AUC | 0.894840 | 0.894327 | worse |
| receiver, top-1 (its stop number) | 0.509691 | 0.509691, on the old `sb360` | not known. No full fit on the new frames exists. The run stops below 0.499691 |

- **Pass completion.** On the 64 World Cup matches the pass rows of today equal those of the 4.144.0 converter, match by match (`earlier_rows.json`). The count of step 3 gives the number of pass rows before the fits.
- **Expected success.** The earlier fits had 7,974,436 rows, and today there are 7,964,268. On the 64 matches all 114 lost rows are dribbles with success. The model gives such a row the probability 1, so its error is 0. The mean over 10,168 fewer rows is then higher by 0.13 %, that is by 0.000107 (calculated). So about a fifth of the move from 0.0838 to 0.0843 comes from the rows that are gone.
- **What follows.** By these numbers the rule of point 4 below stops neither success model. Expected success gets worse by about 0.6 %, and its limit is 5 %. Pass completion has a better stop number, but its Brier and its AUC are worse. For the receiver nothing is known. The text of the launch gate names these numbers and the limits, so the owner sees them before the fits.

**A worse number need not mean a worse model.** The cross rule changes the rows. On the 64 matches 442 passes became crosses, and 519 crosses became passes (`fits64b.txt`). So the held-out numbers of two fits do not come from the same balls. I scored the shipped fits and the fits of `aece4fa8` on the same rows: the 86 open matches of the standing sample (`equal_rows_4145.json`). The number in brackets is the half range, which the next part explains.

| Number | Held-out, earlier fit against shipped | Same rows, earlier fit against shipped |
|---|---|---|
| pass completion, ECE | better by 0.0020 | worse by 0.0033 (0.0015) |
| pass completion, Brier | worse by 0.0017 | better by 0.00054 (0.00015) |
| pass completion, AUC | worse by 0.0034 | better by 0.0031 (0.0008) |
| expected success, Brier | worse by 0.00039 | better by 0.00005 (0.00006): no difference shown |
| expected success, AUC | worse by 0.0005 | worse by 0.0002 (0.0001) |

Two limits hold for the last column. Both fits learned from these 86 matches. And the sample gives each match list about the same weight, so it does not stand for all 3,961. The next part fixes the comparison that decides.

#### The comparison on equal rows, fixed before the fits

If a refit model has a worse number, the owner must be able to judge between two models. The two held-out numbers are not enough, because they come from other rows. `verify` has a pair on equal rows for the two public models. It takes the first three matches of the World Cup 2022, with 2,952 passes (`verify_rows.json`). That is too few. With three matches the half range of an ECE difference is 0.0066 to 0.0189, and the shipped ECE is 0.0064. For the receiver `verify` has no pair.

The "half range" is half of the 95 % range of the difference between the two models, over draws of matches. A difference that is smaller than the half range shows nothing.

So this spec fixes two comparisons now. In both, the shipped model and the new model score the same rows, made by the final tree. Both models learned from the matches of group A. Neither model has seen a match of group B (`group_b_check.txt`).

| | Expected success | Pass completion | Receiver |
|---|---|---|---|
| Group A | each action row of the 3,961 open matches: 7,964,268 | each pass row of the same matches; the shipped fit had 3,337,914 | each labelled pass of the 30 matches of the new `sb360`; the shipped fit had 7,230 |
| Group B (row counts calculated) | each action row of the 36 licensed stored matches: about 74,000 | each pass row of the same 36: about 31,000 | each labelled pass of the 297 stored matches outside `sb360`: about 92,000 |
| Numbers | Brier | ECE and Brier | top-1 |
| Half range to plan with, group A | Brier 0.00002 to 0.00005 | ECE 0.0004 to 0.0013; Brier 0.00002 to 0.00006 | 0.0013 |
| Half range to plan with, group B | Brier 0.0002 to 0.0006 | ECE 0.005 to 0.014; Brier 0.0002 to 0.0006 | 0.0004 |

- **What each group can show.** Group A shows a small difference. It does not show which model does better on a new match. Group B shows that, for matches like its own. For the receiver, group B is also the more exact one. For pass completion, group B can show only a large ECE difference.
- **For expected success, group B is the score to read.** Both models learned from the rows of group A, and more trees fit such rows closer. The shipped fit has 568 trees of depth 7, near the limits of the search (600 and 7). The earlier fits have 201 trees of depth 7, from a new search of 30 trials (`hpo_best_params` in the `metrics.json` of each fit). So group A can lean to the shipped fit. The text of gate 3 says this, and so does the question at a stop. The other two models are logistic, with a fixed number of parameters.
- **The final range is measured,** with 2,000 draws of matches on these rows. The ranges of the table are plan values from trial fits. For the two public models they come from 85 open matches, scaled by the square root of the number of matches (`equal_rows.json`). For the receiver, group A comes from ten matches of `sb360` (`equal_rows.json`). Group B comes from nine stored matches outside it (`rcv_unseen.json`).
- **I use the two files for these half ranges alone.** Their trial models learned from 64 matches and from ten or nine. So they do not show which model is better.
- **Where the rows come from.** Group A of the public models: the count of step 3 keeps them. Group B of the public models: the stored loader. The receiver: `build_eval` of `scripts/hf_jobs/headtohead.py`, after the sixth repair of section 3.9. It reads each match of its folder. For group A that is the new `sb360`. For group B it is the StatsBomb units of the new `corners`, without the 30.
- **The script proves itself first,** as the script of the full count does. A model against itself gives 0, and a planted difference is counted.
- **For pass completion** the report also gives the numbers for the balls that are passes under the old and the new rule. So a reader sees which part comes from the rule.
- **The result file and its hash stand in the text of gate 3** for each refit model, with a stop or without one.
- **The kept rows stay in the scratch folder on the DGX.** They go on the list of step 23. The rows of the licensed matches are private, so the report holds pooled numbers alone.
- **The two scripts run once before commit 1,** on sample data (part f of step 3). So their code is known before the fits.

Group B reads more matches than the standing sample. The supervisor allowed it on 2026-12-23. Its price is about 12 core minutes (section 6).

#### When a model file changes

1. **The comparison comes first.** `campaign compare` reads the new files against a copy of the shipped files.
2. **The parameter files decide.**

| Model | Parameter files |
|---|---|
| receiver, pass completion, win probability | `model.json` |
| match outcome | `model.json`, without its commit |
| expected success | `model.json`, and the calibration step in `metadata.json` |
| corner pair | `model.npz` and `metadata.json` of each of the two |

3. **Equal parameters: no file changes.** No bundle, no card, no row of the manifest and no Hub model changes. A held-out number that moved is told to the owner with its cause.
4. **Other parameters with a cause of the table above** (receiver, expected success, pass completion): `verify`, then the stop number. Each model has one stop number. It is the `cv_metric` of its trainer.

   The owner's ruling for a retrain says how much worse it may be (November 2026: R20, with its correction R21; section 10). A better value passes. The two public models may be worse by at most 5 % of the shipped value. The receiver is of the owner tier, and R20 keeps the rule of that tier: the `delta` of its trainer, 0.01 (`train_receiver_model.py:679`).

   | Model | Stop number | Shipped | The run stops if the new value is | I expect |
   |---|---|---|---|---|
   | receiver | `top1_cv` | 0.509691 | below 0.499691 | not known |
   | expected success | `brier` | 0.083822 | above 0.088013 | no stop |
   | pass completion | `ece` | 0.006436 | above 0.006758 | no stop |

   R20 also keeps the pair of `verify` for the two public models. On its three open matches the new ECE may be worse by at most 0.01. In November the new fits were better there: 0.0398 against 0.0404 for pass completion, and 0.0266 against 0.0276 for expected success. So I expect no stop from the pair. Three matches are few, so a stop there can come from chance. The question to the owner then says so.

   In refit mode `verify` reports these checks and stops nothing. Its check of the 5 % has two sides, so it says "not ok" for a much better value. It did so in November for pass completion. So I read the numbers and use the limits of this point.

   If a number is beyond its limit, the run stops before any `adopt`. The owner then gets one question on all three models, and chooses once. For each model the question holds:

   - the shipped and the new held-out numbers
   - both groups on equal rows, with their row counts and ranges
   - the cause
   - the two forms with their prices: the new fit comes in, or the shipped fit stays

   For expected success the question also says which part of the Brier move comes from the dribble rows that are gone. That part is the shipped Brier times 10,168 / 7,964,268, so 0.000107.

   If each number keeps its limit, the run goes on to `adopt`. The other held-out numbers (AUC, Brier, ECE) do not stop the run. With a stop or without one, the text of gate 3 holds the same numbers for each refit model:

   - the held-out numbers
   - both groups on equal rows, with their ranges
   - for expected success, the part from the dribble rows

   The report of step 17 goes to C at once, before `adopt` and before the reviews of commit 3. C gives the owner the table. The owner can then say no to a model before the review work. The run does not wait for this.
5. **Other parameters with no known cause** (win probability, match outcome, corner pair): the run stops and goes to C before any `adopt`.

Some files can differ while the fit is equal, and point 3 holds for them:

- `metrics.json` and the card of win probability: the row count and the held-out numbers.
- `metrics.json` of match outcome: it names the rho of the installed wheel.
- `metrics.json` of the corner pair: the digest of its declared inputs.

#### The corner check at tolerance zero

The number is the zone log-likelihood of the cross-validation. The shipped value is -6.389195564786905.

| New value | `verify` | Then |
|---|---|---|
| Equal | passes | no file changes if the parameters are equal. This is what I expect |
| Better, by any amount | passes | the parameters differ with no known cause, so point 5 holds: C sees it before any `adopt` |
| Worse, by any amount | refuses, and `adopt` refuses | the owner gets one question with the two numbers and the cause. The shipped model stays until the answer |
| Missing or not a number | refuses | a defect: C |

- **The id form cannot stop this run.** The folds read the ids as text already, and the rows are equal.
- **The number does not cover a fit on arm64.** The measure behind it is three fits on the HF machines (x86). The fits of this cycle run there. A fit on the DGX can stop on a difference in the last bit.

**The check of win probability can stop.** Its ECE must lie within 5 % of the shipped 0.0146002, that is within 0.00073. On 80 matches the text ids alone moved the ECE by 0.00057. With 3,961 matches I expect a smaller move, but I did not measure it. If `verify` stops there and the parameters are equal, no file changes at first, and the owner gets one question. It holds the two numbers, the cause, and two forms with their prices:

- The shipped record stays. Then each later rematerialize run of this model stops at the same place.
- The record is made again with equal parameters: `metrics.json`, the card and the row of the manifest.

The question also shows the part of the id form. For that, one run on the DGX does the cross-validation two times on the same rows: with text ids and with integer ids. It runs only after this stop, because the campaign run is the check. It reads the rows that the count of step 3 keeps, so no match is converted again. The pass with text ids must agree with the campaign run to six digits. The DGX is arm64, so the last digits can differ. The supervisor allowed this run on 2026-12-23. Section 6 gives the price.

### 3.9 Six defects on `main`, and their repairs

Each of the six is in the released tree. No released number is wrong because of one of them. Points 4 and 5 give the proof for the two defects that could change a number. The draft holds the repairs 1 to 4. The build adds 5 and 6 (section 3.11).

1. **Three trainers have no acceptance gates.** By ADR-130 and the how-to, a trainer writes its gates, and its parity test proves the way to `adopt`. `train_receiver_model.py`, `train_xsuccess.py` and `train_pass_completion.py` write none, so `verify` refuses each of them in refit mode (`scripts/hf_jobs/adopt.py:865-867`). The drafted gates:

| Model | Gate | Shipped value |
|---|---|---|
| expected success, pass completion | the Brier score is below that of a constant guess, `base * (1 - base)` | 0.083822 against 0.137799; 0.129346 against 0.160503 |
| expected success, pass completion | the ECE is at most 0.10, the limit of the win-probability model (`WinProbabilityParams.ece_max`) | 0.006436 for pass completion; the shipped record of expected success holds no ECE, and the draft adds it |
| receiver | the top-1 rate is above that of a random choice among the candidates | 0.509691 |

These gates are floors that catch a broken fit. They are no claim of skill. The comparison with the shipped model is the judge of quality (section 3.8).

2. **The refit mode only reports the comparison.** So the tolerance of decision 145 has an effect in the rematerialize mode alone. On `main` the corner job is in no campaign file of that mode. The draft adds it to `cycle1.toml` and sets `delta=0.0` in `train_corner_routines.py:401`. The three refit jobs go into `cycle6_refit.toml`.

3. **`campaign compare` does not see the files of the corner job.** It reads the files of one folder and no folder below it (`scripts/hf_jobs/identity.py:125-126`). The corner job writes two folders, `run_zone/` and `routine/`. So two different corner fits compare as equal. This is so since the corner trainer came in (4.160.0). The measure behind decision 145 does not rest on this command: C and I compared the files of the three fits themselves. The draft reads all folders below.

4. **An events-only load names no form.** `Load(load, frames_form=None)` in `scripts/_events_admission.py:172` and in the count pass `scripts/_xt_corpus.py:155`. So the key of such a stored result does not say with which rules the actions were made. The dribble repair of 4.159.0 did not move the key `xt-counts-1`. A run that resumes on an old folder would mix old and new counts. **No committed number mixes them.** Eight scripts have an events-only load. This table holds each committed folder of the eight (`events_only_folders.txt`):

   | Script | Committed folder | Run commit | Why no older result is in it |
   |---|---|---|---|
   | `build_skillcorner_s1_event_validity.py` | `skillcorner_s1_event_validity` | `70d61534` | the script is new in this commit |
   | `build_tf56_positioning_validity.py` | `tf56_positioning` | `26156e14` | the script is new in this commit |
   | `measure_gs_shot_distribution.py` | `gs_input_convention` | `c487c493` | the script is new in this commit |
   | `build_tf60_layer3_arm_values.py` | `tf60_layer3_construct_validity` | `a867f9b3` | no converter and no loader changed between the first commit of the script and this commit |
   | `measure_cover_shadow_argmax_agreement.py` | `cover_shadow_identity` | `7475a278` | no converter and no loader changed between the commit that made the script store results (`2424608a`) and this commit |
   | `calibrate_tracking_defaults.py` | `tf24_stage2_refresh` | `aa340176` | its 16 stored results are of one run (2026-08-13, 23:32 to 23:34). They still exist, and the xT grid of that run has the hash of the report |
   | `_pass_completion_pining.py`, `calibrate_xt_bandwidth.py` | none | | |

   The repair is in section 3.6.

5. **A failed match can leave a fit unseen.** Six trainers set `max_failures=None` at eight places. A match that fails is then recorded, and the fit goes on with the others. `verify` reads the number of the listed matches, not of the fitted ones, so each gate stays green. The places are `train_match_outcome_dependence.py:193`, `train_pass_completion.py:220`, `train_receiver_model.py:533`, `:550` and `:583`, `train_win_probability.py:257`, `train_xsuccess.py:268` and `train_ghost_outfield.py:538`.

   The default of `scripts/_stages.py` is 0, and the build removes the eight lines. So one failed match stops the fit, and a person sees it. A test shows for each of the six trainers that a failed match stops the fit. The committed fits have no failed match (section 3.8).

   Two more places are in the census (`build_territory_ranking_census.py:855` and `:874`). They stay. The check of the census before `adopt` refuses a run with a failed match already (`fresh_zero`, `scripts/hf_jobs/registry.py:140`).

6. **The comparison of a new receiver with the shipped one always refuses.** The tool `scripts/hf_jobs/headtohead.py` labels its rows by player id (`train_receiver_model.py:623`). The frames of StatsBomb 360 hold no player identity: their rows are numbered. So the trainer labels them by the way of the ball (`:71-82`). The tool finds no row and stops with `EvalDataUnavailableError`. On ten matches of `sb360` it gives 0 rows, and the rule of the trainer gives 15,603 (`owner_eval_check.txt`). No campaign command calls this form, so nobody saw it. It is so since `6f6508a2` (2026-10-14).

   The repair is one line: the tool takes the rule of the trainer for the provider of each file. The test fails on `main`. It shows that the tool gives the rows of the trainer for the same files. It does this for a provider with no player identity in the frames, and for a provider with one. This cycle uses the tool for the receiver comparison of section 3.8, which names the matches.

### 3.10 The standing sample of this cycle

The standing sample of the last cycle holds no StatsBomb and no Wyscout match. The new one is made by `sample_lists.py` with fixed rules:

| Part | Rule | Matches |
|---|---|---|
| StatsBomb, stored | each 33rd of the 327 stored matches, by name | 10 |
| StatsBomb, open | in each of the 80 match lists, the first match of each stated form of the metadata (data version, two fidelities) | 86 |
| StatsBomb 360 | the first ten, by id, of the 30 matches of `sb360` | 10 |
| Wyscout | the first ten matches of each of the 7 match files | 70 |

- The first rule for the open data gave 80 matches. It held none of the 46 matches that state the shot fidelity alone (section 3.1), so I changed the rule. That added six matches.
- A count over more matches goes to C first. C accepted three such counts: the 327 stored matches, the 80 open matches of the first rule and the 64 World Cup matches. C ordered the fourth, over all 3,961 open matches. The count of the fidelities reads the 80 match lists (3,961 rows of metadata) and no event file.

### 3.11 Changes of the build against the draft

The draft stays as reviewed. The build starts from it and makes these changes, each with its test first. I ran no trial of the changes that say "not tried". The build counts the lines, and the text of gate 1 gives them.

| # | Change | File | State |
|---|---|---|---|
| 1 | The eight `max_failures=None` go, so the default 0 holds. In the receiver the branch that counts failed matches goes too, because nothing reaches it (`train_receiver_model.py:395-397`) | the six trainers of section 3.9 | tried for five trainers, seven places: 15 test files and the five parity tests pass (`maxfail.txt`, `maxfail2.txt`). Not tried: the outfield trainer, and the branch |
| 2 | The tool takes the label rule of the trainer | `scripts/train_receiver_model.py` | not tried |
| 3 | The cache files are written with the atomic writer, and are removed from its note | `scripts/_sb_open_data.py` | not tried |
| 4 | The script reads its stored match list at any age | `scripts/build_worldcup_fixture.py` | not tried |
| 5 | The README names the extra column `possession` | `tests/datasets/statsbomb/README.md` | text |
| 6 | `_SB_ID_KINDS` becomes `_EVENT_ID_KINDS`. The docstring of `to_actions` gets the rule for `left_out` | `silly_kicks/bridge.py` | not tried |
| 7 | The end-to-end test demands a text id | `tests/scripts/test_sb_open_data.py:54` | not tried |
| 8 | An event id that stands two times no longer stops a load. The first row of each id gives both actions their xG. Three calls of `drop_duplicates("event_id")` | `scripts/_loader_pining.py`, `scripts/_sb_open_data.py` | not tried |
| 9 | The tests that say "new in the build" in section 8 | the files named there | not tried |
| 10 | A corner refit on equal data gives the released file again. The scale step of `keep_numbers` rounds, so the refit of this cycle gave other last digits: 384 of 1,092 cells, at most 5.8e-16 of the value. A row that equals the released one within 1e-12 is now the released row | `scripts/train_corner_routines.py` | found at step 17, tried on a scratch copy before the edit; no fit runs again, and the shipped pair stays |
| 11 | The card of pass completion names its two readers. It said that no shipped feature reads the model | `scripts/train_pass_completion.py` and the card | text, found at step 17 |
| 12 | `verify` writes no coverage note for a refit. The note said "CV parity FAIL" for each refit on the open data, and no check had failed | `scripts/hf_jobs/adopt.py`, the runbook | found at step 17; one test, red before and green after |

`maxfail.txt` shows five red parity tests. The cause is the copy of that run: it had no git tree. `maxfail2.txt` is the measure. There the five tests pass in a copy with a git tree, with the change and without it.

## 4. The named changes

Each goes into the CHANGELOG with its count.

| # | Change | Who sees it | Count |
|---|---|---|---|
| 1 | `to_actions` reads `statsbomb` and `wyscout` | new for a user | two providers |
| 2 | The ids of these actions are text | a user of the bridge. A direct caller of the converters: no change | each action |
| 3 | A Wyscout action whose player the file does not name has no player | a user of the bridge | 435 of 90,856 |
| 4 | A Wyscout time moves by at most 1 ms against the old driver | a reader of the study's driver | 55 of 90,856 |
| 5 | The error text of an id with no typed id no longer says "Gradient Sports" | a reader of the error | one text |
| 6 | The fit record of the expected-success model holds an `ece` | a reader of `metrics.json` | one key |
| 7 | New weights where the fit differs: receiver, expected success, pass completion (expected) | each user of these models (below) | up to three bundles, one Hub model |
| 8 | The World Cup 2018 test file is made again | tests only; it is not in the wheel | 128,484 to 128,363 actions |
| 9 | The Wyscout driver takes the matches in the order of the matches file. Its folder must hold `players.json`, `teams.json` and `competitions.json` too. It refuses a match with no event, and an event of an unknown match | a user of the driver | one script |
| 10 | A failed match stops the fit | a person who runs one of the six trainers of section 3.9 | eight places |

**Who reads the three models:**

- `XSuccessModel`: the VAEP ratings `rate_adjusted` and `rate_ximpact`.
- `PassCompletionModel`: the goalkeeper decision value and the counterfactual territory metric.
- `ReceiverModel`: `resolve_intended_receiver` and `intended_receiver_positions`.

The CHANGELOG names them and gives the shift of the held-out numbers. A stored rating is not made again by itself.

**What does not change.** The VAEP and xT code, the frames, the seen areas, `silly_kicks/_hub_revisions.py` (it does not hold `silly-kicks/xsuccess-v1`), and each committed study. A study that reads one of the three models keeps its numbers and names its own commit.

## 5. Design points

### 5.1 Told to the owner, through C

Two points rest on earlier rulings of the owner. C tells the owner, and the owner can overrule.

1. **Three commits:** the code; the record of the data; the weights. The ground is decision 75, of 2026-12-17 for bridge cycle 2. The last cycle had the same three commits (`8caec7b6`, `244e1bad`, `684d64a6`). The reasons:
   - A campaign reads the data revisions from the record in its own commit (`scripts/hf_jobs/campaign.py:196-212`), and preflight refuses another commit (`scripts/hf_jobs/preflight.py:74-99`). So the record must be committed before the fits.
   - The staging refuses a tree with an edit. So the code must be committed before the staging.
   - The weights name the commit that made them. So they come after the fits.
   - Two commits would need a staging from a throwaway commit that `main` never holds. The data would then name a commit that nobody can find.
   - The owner's rule is one commit for one cycle, with more only where provenance needs it. This is that case.
2. **How much worse a refit model may be** (section 3.8). The ground is the owner's ruling for a retrain of 2026-11-17: R20, with its correction R21. The source gives R20 as the builder of that cycle reported it. It gives the owner's own words for R21. The stop numbers are `top1_cv` of the receiver, `brier` of expected success and `ece` of pass completion. A better value passes. The two public models may be worse by at most 5 %, and the receiver by at most 0.01. For the two public models the pair of `verify` counts too: at most 0.01 on the ECE. By the earlier full fits I expect no stop for them. Expected success gets worse by about 0.6 %, and pass completion gets better. For the receiver nothing is known. The owner sees the numbers of all three models in each case. C sends a table after step 17, and the text of gate 3 holds them.

**Facts for the text of gate 1:**

- The World Cup part has 109 new and 22 removed lines in the draft. Question 144 said 51 and 12.
- The rest of the draft stands against the numbers of question 143 in section 6.
- Decision 143 names neither the new keys (section 3.6) nor the six defects on `main` (section 3.9).
- The repair of the first defect returns two items of an old list. The owner decided it on 2026-12-23, before the build: "Yes, all three (Recommended)" (decision 146). The question named the three trainers: expected success, pass completion and the receiver. A directive of 2026-11-17 parked "acceptance blocks for PassCompletion, XSuccess and ghost-outfield" (line 61 of the file that section 10 names for R20). An item of that list returns only by a new decision of the owner. Repair 1 of section 3.9 adds the blocks for pass completion, expected success and the receiver, because `verify` refuses a refit without them. Two things changed since that day. The outfield trainer got its block in `6771c1d1` (2026-12-03, 4.150.0). Since `e3216c15` (2026-12-17, 4.159.0), `docs/howto/hf-jobs-training.md:65-66` says that the trainer writes the gates. On `main` six trainers write them in their own file. The shot and the cross trainer write them in a file that they share.
- The gate text gives the lines of the final tree beside the numbers of both questions.
- What I expect at step 17 by the owner's ruling for a retrain (section 3.8, point 4). Expected success: a Brier of about 0.0843 against 0.083822, inside the limit of 0.088013, so no stop. Pass completion: a better ECE, so no stop. Receiver: not known; the run stops below 0.499691.

### 5.2 For A and B

The nine points stand as in r1.

| # | Point | Recommended (drafted) | The other form |
|---|---|---|---|
| 1 | The form of an events-only load (3.6) | the load names `FRAMES_FORM` | a version by hand in each of the eight scripts. Fewer lines now, and the same defect again at the next change of the actions |
| 2 | The open-data loader (3.6) | no form, versions by hand | the one constant. Each change of another provider's frames then drops the results of 3,961 matches |
| 3 | `_sb_raw.py` (3.3) | to `tests/`; the roster part goes | it stays in `scripts/` |
| 4 | The acceptance gates (3.9) | a constant guess, ECE 0.10, a random choice | tighter numbers. I have no measure for a tighter limit |
| 5 | The campaign files (3.9) | three jobs in the refit file, three in the rematerialize file, each run by name | a new campaign file for this cycle. A third file that nobody runs after it |
| 6 | The toy data (section 7, commit 2) | the toys follow the data: each provider has text ids. `test_datasets_lock.py:119` demands today that the staged data mix both forms, and it changes to "each staged provider gives text ids" | one toy keeps integer ids for a case that no staged data has. `tests/scripts/test_combine_frames.py` keeps the mixed case in both forms |
| 7 | An event in `left_out` (3.1) | no action, as ADR-142 says | read the record back, as for the other three providers. No file that I read holds one |
| 8 | `player_jersey` (3.2) | dtype `object` | remove `player_jersey` and `player_position`, which nothing in the repository reads. ADR-062 added them on purpose, so I keep them |
| 9 | The name `_SB_ID_KINDS`, which the Wyscout function reads too | rename to `_EVENT_ID_KINDS` in the build | keep |

## 6. Prices

| What | Price | State |
|---|---|---|
| Library | 2 files, +140 -15 lines | measured on the draft |
| Scripts | 34 files, +232 -302 lines | measured on the draft |
| Tests | 43 files, +440 -194 lines; one file moved, +5 -44 | measured on the draft |
| Changes of section 3.11 | not counted | the build counts them, for the text of gate 1 |
| World Cup file | one binary file, 5.6 MB | measured |
| Documents, ADR-150, CHANGELOG, C4 | not in the draft | counted at the gate of commit 1 |
| The full count of step 3 | 2.6 minutes with 12 workers, 30 core minutes | measured on the draft |
| The rows of group A for the two public models, kept by that count | about 5 core seconds more, and 107 MB in the scratch folder | calculated from 86 matches (`rows_price.json`) |
| The rows of win probability, kept by the same count | about 3 core seconds more, and 83 MB | calculated from 86 matches (`wp_price.json`) |
| Group B of the comparison on equal rows | about 12 core minutes | calculated from nine matches (`rcv_unseen.json`) and the load time of section 3.2 |
| Part f of step 3 | about 2.5 minutes in one process for nine more units of `corners`; the scores are not measured | calculated from the last cycle |
| The id form of win probability, only after the stop of section 3.8 | about 5 minutes for each of the two passes, one process | calculated from 86 matches (`wp_price.json`) |
| One whole run of each of the six fits on sample data | no number | the run of step 3 measures it |
| `corners` staging | 2,064 s with 10 workers | measured in the last cycle |
| `corners` upload | 97 s for 28.98 GB | measured in the last cycle |
| `sb360` staging | the load takes 23 s in one process; the write is not measured | a smoke on one match measures it before its gate |
| Private storage of `karstenskyt` | up to 28.98 GB more; the old revision stays | read before the upload gate |

**Against the text of question 143.** The question says 193 new and 147 removed lines for StatsBomb, and 47 lines for the Wyscout library. Those drafts held two of the five script sites and no Wyscout test, and the question says so. The rows above are the whole cycle. They hold all five sites, all tests, the keys, the first four repairs of section 3.9 and the World Cup part.

| Fit (measured in earlier runs) | Job hours | Jobs | Minutes from start to end |
|---|---|---|---|
| receiver | 0.33 | 9 | 18 |
| corner pair | 0.55 | 13 | 8 |
| expected success | 4.50 | 29 | 172 |
| pass completion | 1.45 | 29 | 52 |
| match outcome | 1.10 | 16 | 10 |
| win probability | 0.99 | 14 | 28 |
| **Sum** | **8.92 ($0.27)** | **110** | |

The slower load adds about 0.03 job hours for each of the four open-data trainers (calculated). No number of the table rests on a reused stage. Each campaign run has its own store, and each of the three runs has jobs for all its stages. The source is the HF job list, read on 2026-12-23 (`job_stages.txt`).

## 7. The order, and what proves each step

Each line in bold is a gate. A gate is one question to the owner in the builder's session, and C reads its text first. An answer covers that step alone.

| Step | What | What proves it |
|---|---|---|
| 1 | This spec, then the plan. A, B and C read both | no open finding |
| 2 | The build on the branch, part by part, the failing test first. At its end the repository guards run once, by path | the tests by path on pandas 2 and 3; the mutants; ruff check, ruff format and pyright at the scope of CI; the guards: 145 files today, by the command of `docs/context/ci.md:72-73` |
| 3 | The runs on the final tree, parts a to f below | the last column of the table below |
| 4 | The documents. **`/final-review` and `/c4`, each with a written record** | the budget and link tests; C reads the record before gate 1 |
| 5 | The reviews of the working tree by A and B | no open finding |
| 6 | **Push of two throwaway branches for CI:** (i) the finished tree; (ii) the same tree with the edits of commit 2 that need no new data (the id form of StatsBomb in the toys and in the record) | both runs green on all legs |
| 7 | **Commit 1: the code** (library, scripts, campaign files, tests, World Cup file, documents) | step 6 |
| 8 | **Push of the branch, and a draft PR** | CI green on commit 1 |
| 9 | A clean checkout of commit 1 on the DGX; the policy check of `datasets record`; a smoke on one match of each provider | seconds and bytes, for the text of the next gate |
| 10 | **The staging of `sb360` (30 units) and `corners` (1,229 units)** on the DGX, in new folders | the check of section 3.7 |
| 11 | **The upload of `sb360`, the upload of `corners`** (two private repositories) | each remote file against the local sha256 |
| 12 | `datasets record` for both; the closed file list of commit 2; `/final-review` and `/c4`, each with a written record; CI on a throwaway branch (**a push**) | CI green; C reads the record before the gate of commit 2 |
| 13 | **Commit 2: the record of the data**; **its push** | CI green on commit 2 |
| 14 | **The preflight of both campaigns** (it uploads a report) | seven checks each |
| 15 | **The launch of the six fits** (110 jobs, 8.92 job hours, $0.27). Its text holds the seconds and the peak memory of step 3e, named as numbers of the sample. From section 3.8 it holds the expected numbers, the owner's ruling for a retrain with its limits, and what I expect by it: no stop for the two success models, not known for the receiver | each unit done |
| 16 | **The retrieve of the results** (a download), and three open matches of our stored snapshot, on which `verify` scores the public models | the checksums |
| 17 | `compare`; the matches of each fit; `verify`; the comparisons on equal rows; the rule of section 3.8 | the report. It goes to C at once, before step 18. A stop goes to C or to the owner, as the rule says |
| 18 | `adopt` for each model that changes, after the owner's answer if the run stopped; the held-out numbers in the documents | the integrity tests of each bundle; the gates of `adopt` |
| 19 | `/final-review` and `/c4`, each with a written record; the reviews of commit 3 by A and B; CI on a throwaway branch (**a push**) | no open finding; CI green; C reads the record before the gate of commit 3 |
| 20 | **Commit 3: the weights**; **its push** | CI green |
| 21 | **The upload of `silly-kicks/xsuccess-v1`**, only if that model changes. After an upload, **two runs of `scripts/validate_hub_variants.py`**: on the last release, and on commit 3. Each run downloads the public models | the remote files against the local sha256; the two reports |
| 22 | **The merge**; then, after CI is green on `main`, **the tag**; then **one run of `scripts/validate_hub_variants.py`** on the released commit, with an upload or without one | the release, and a check of the wheel; the report of the run |
| 23 | **The cleanup** (the list of the wrap-up) | the listing before and after |

**The parts of step 3.** Each run writes into a scratch folder on the DGX.

| Part | What | What proves it |
|---|---|---|
| a | The standing sample | 0 different values but those of section 4 |
| b | The World Cup file from the script | the same bytes as the file in the tree |
| c | The full count over the 3,961 open matches. It keeps the rows of the two success models and of win probability | 0 matches refused, 0 events in `left_out`, 0 values not equal. If a count is not 0, I stop, and C gets the number and the cause |
| d | The eight end-to-end files of StatsBomb on the stored snapshot, with no network, on pandas 2 and 3. I repair my stand-in for `statsbombpy` first (section 8) | each test of the eight files runs, and all pass |
| e | One whole run of each of the six fits on sample data | each stage ends. I record the seconds and the peak memory of the heaviest stage |
| f | One run of each comparison on equal rows (section 3.8), on sample data | the script passes its own control; each group has rows; the report holds each number of the tables of section 3.8 |

- **Part c runs again only if a file of its load path changed** after the run on the draft. The load path is 203 files of the repository (`full_all.json.files`, `f09906e65a7d916e`). The build changes two of them, `scripts/_sb_open_data.py` and `silly_kicks/bridge.py`, so the count runs again. Section 10 names the files that make the actions.
- **The version file does not count as a change.** `silly_kicks/_version.py` is one of the 203 files, and it changes at the commit gate. It holds the version number alone. The code identity of the stored results leaves it out too (`scripts/_provenance.py:59`).
- **The data of part e.** The four open-data fits take the World Cup 2018, 64 matches of the stored snapshot. The receiver takes ten units of `sb360`, and ten matches of `tc3` as its pool. The corner pair takes ten units of `corners`. The staging tool makes the units of both from the final tree.
- **The data of part f.** The new models are those of part e. For the two success models, group A is the 86 open matches of the standing sample. Group B is its ten stored matches, through the stored loader. For the receiver, group A is the ten units of `sb360`. Group B is the nine stored matches of the sample outside `sb360`, as units of `corners` from the final tree. The numbers of this run judge no model, because its new models learned from a small sample.
- **A written record of `/c4`** says "no change of the architecture" where a commit has none.

**The closed file list of commit 2.** Each other file needs a word to C first.

- `scripts/hf_jobs/datasets.lock.json`
- `scripts/_toy_corpora.py`: the id form of StatsBomb, and its comments
- `tests/scripts/hf_jobs/test_datasets_lock.py`
- the CHANGELOG, and a document that names a data revision

**The toys with text ids, measured on the draft.** 17 test files read a toy with a StatsBomb unit, or the record. They hold 366 tests. With the text form in both, one test fails: `test_the_toy_id_profile_matches_every_staged_provider`, at the line that demands both id forms (section 5.2, point 6).

**Commit 3 with no new weights.** If all six fits are equal, there is no commit 3. The record of the fits then goes into the PR.

**The rows of the manifest.** Each model that changes gets a new `refit_event` with one event for this cycle. A model that stays keeps its row.

The spec names no version number. The release takes the next free number at the commit gate.

## 8. The tests that fail first

| Part | Test | Red on `main` because |
|---|---|---|
| 3.1 | `tests/test_bridge_actions.py::test_statsbomb_actions_equal_the_converter_on_the_providers_own_file` (as given; no fidelity; an away shot with a height, with no fidelity) | `to_actions` refuses the provider |
| 3.1 | new in the build, for both providers: an event of a new type gives no action and the others stay equal; an event with no period gives no action, and `left_out` names it | the same |
| 3.1 | new in the build, for both providers: two events share a time, and the rows of the table are turned; the actions are equal | the same |
| 3.1 | new in the build: a match file states a shot fidelity that the converter would not find itself; the end of the shot follows the file | the same |
| 3.4 | `::test_wyscout_actions_equal_the_converter_on_the_providers_own_file` (each place of the percent grid, both teams, a placeholder, the player 0) | the same |
| 3.2 | `tests/scripts/test_sb_open_data_refs.py::test_load_open_data_matches_wrapper_is_4ac26d0_with_text_ids`; the loader tests in `test_loader_statsbomb.py` and `test_build_sb360_coverage.py` | integer ids |
| 3.2 | new in the build: two loads write one match list at the same time | it is red on the draft (`FileNotFoundError`). On `main` a load does not ask for the list |
| 3.2 | new in the build: after a load with no cache folder, the check at the end of the process finds no lost file | it is green on `main`. It guards change 3 of section 3.11 |
| 3.2 | new in the build, for the stored loader: `test_build_statsbomb_match_gives_the_provider_xg`; the position and the jersey of a player, each in its own column | it is green on `main`. A mutant shows that it can fail |
| 3.2 | new in the build, for the open-data loader: a column of `preserve_native` holds the values of the file | the same |
| 3.2 | new in the build, for both loaders: a shot with no xG value, and a player with no name | the same |
| 3.2 | new in the build, for both loaders: a file that holds one shot two times loads, and both actions have the xG and the player name | it is green on `main` and red on the draft (`InvalidIndexError`) |
| 3.4 | `tests/scripts/test_team_kpi_reliability.py::test_the_wyscout_matches_come_in_file_order_with_the_actions_of_the_bridge` | another order, integer ids |
| 3.5 | the four tests of section 3.5 | the file is of 3.0.0, and the script fails |
| 3.5 | new in the build: the script reads a stored match list of any age | the script asks the network |
| 3.6 | `tests/scripts/test_frames_form.py::test_an_events_only_load_has_the_form_too`; `tests/scripts/test_xt_corpus.py::test_a_count_pass_must_name_the_form_of_its_load` | the form is `None` |
| 3.8 | `tests/scripts/hf_jobs/test_adopt_folders.py::test_a_rematerialize_of_the_bundled_pair_stops_on_the_smallest_loss` (equal, one step better, one step worse) | the number is not set |
| 3.9 | `tests/scripts/test_train_pass_completion.py::test_the_acceptance_gates_of_a_success_probability`; `test_train_receiver_model.py::test_the_acceptance_gate_of_a_refit_is_a_random_choice`; the three parity tests on the way to `adopt` | no gates |
| 3.9 | `tests/scripts/hf_jobs/test_identity.py::test_the_files_of_every_bundle_of_a_job_are_compared` | the folders below are not read |
| 3.9 | new in the build, for each of the six trainers that section 3.9 names: one match of a made corpus fails, and the fit does not start | the fit goes on with the other matches |
| 3.9 | new in the build: the tool gives the rows of the trainer for the same files, for a provider with no player identity in the frames and for a provider with one | `EvalDataUnavailableError` for the first |

**Nine tests go.** Each check has a holder, or its code is gone:

| Test on `main` | What holds its check |
|---|---|
| `hf_jobs/test_adopt_folders.py::test_a_rematerialize_of_the_bundled_pair_fails_on_its_unmeasured_delta` | `test_a_rematerialize_of_the_bundled_pair_stops_on_the_smallest_loss`, in the same file |
| `test_sb_open_data_refs.py::test_load_open_data_matches_wrapper_is_byte_identical_to_4ac26d0` | `test_load_open_data_matches_wrapper_is_4ac26d0_with_text_ids`, in the same file |
| `test_team_kpi_reliability.py::test_shape_pappalardo_event_matches_wyscout_contract` | `tests/test_bridge_actions.py::test_wyscout_actions_equal_the_converter_on_the_providers_own_file` |
| `test_sb_raw.py::test_parse_roster_lineups_shape` | its function goes. The lineups: the tests in `tests/ingest/statsbomb/`, and `test_loader_statsbomb.py::test_build_statsbomb_match_attaches_roster_identity` |
| `test_sb_roster.py::test_build_gk_roster_map_filters_goalkeepers_keyed_by_team` | its function goes. Nothing called it |
| `test_sb_open_data.py::test_player_id_to_name_builds_the_join_and_tolerates_missing` | the names: `test_sb_open_data_refs.py::test_load_open_data_match_is_event_only_with_names_and_xg`. A player with no name: new in the build |
| `test_sb_open_data.py::test_event_id_to_xg_extracts_nested_statsbomb_xg` | an event with no id: `tests/ingest/statsbomb/test_sb_tables.py::test_an_event_with_no_id_is_a_damaged_file_named_in_the_error`. A shot with no xG value: new in the build |
| `test_loader_pining_events_only.py::test_sb_shot_xg_column_extracts_nested_statsbomb_xg` | new in the build: `test_build_statsbomb_match_gives_the_provider_xg` |
| `test_loader_typed_frames.py::test_an_id_column_has_one_form` | its function goes. The form: `test_the_ids_of_the_frames_have_the_form_of_the_actions`, in the same file |

A name with no folder is in `tests/scripts/`.

**Mutants.** Each is one changed place in the code, and at least one test must fail. I ran 38 on the draft:

| Part | Mutants |
|---|---|
| StatsBomb in the library | 6 |
| Stored loader | 2 |
| Open-data loader | 4 |
| Form of the load | 4 |
| HF tools | 5 |
| Wyscout | 10 |
| World Cup script | 7 |

For each of the 38 a test fails. Two passed at first and showed two gaps in my tests. These were the height of a shot with no stated fidelity, and a count pass that dropped the form of its load. Both gaps are closed.

One of the 38 does not count: the xG of the stored loader. It changed three lines at once, and tests of other providers failed. On its one line no test fails.

**Six gaps are open in the draft.** Each of these mutants changes one line, and all tests pass:

- the shot fidelity not given to the converter
- the StatsBomb rows not sorted
- the Wyscout rows not sorted
- the xG of the stored loader always missing
- `player_position` and `player_jersey` of the stored loader exchanged
- a column of `preserve_native` in the open-data loader always missing

I ran the six on the draft (`sb_mut3.txt`, `sb_mut4.txt`). The build closes each gap with one of the new tests in the first table. Then all mutants run again on the final tree:

- the 38, with the xG one on its one line
- the five others of this list
- one for the `left_out` test
- at least one for each of the changes 1 to 4 and 8 of section 3.11

**Checks of the draft** (pandas 2.3.3 and 3.1.2 on the DGX):

- The 37 changed test files, whole: 651 passed, 8 skipped, on each version.
- The World Cup readers: 401 passed on each version.
- The id gate with the made file: 1,138 passed on pandas 2 and 1,136 on pandas 3, as before the change.
- Bare pyright: 0 errors. Ruff check and format at the scope of CI: clean.
- The eight end-to-end files of StatsBomb on the stored snapshot, with a stand-in for `statsbombpy` and no network (`e2esb.txt`, `e2esb2.txt`):
  - Seven files pass on `main`. On the draft six of the seven pass, on both pandas versions. In `tests/scripts/test_sb_open_data.py` one test fails, `test_load_open_data_matches_yields_named_event_only_tuples`, at the line of change 7 in section 3.11.
  - The eighth file, `tests/restdefense/test_e2e_method.py`, has one StatsBomb test that gave no result on any tree. My stand-in gives a list where the test reads a dict. Step 3d runs it with a repaired stand-in.
- Not run: the whole suite and `tests/test_ci_durations_coverage_wired.py`, which collects it. That is the work of CI.

## 9. Documents

**Commit 1**

- `docs/superpowers/adrs/ADR-150-…`, with five subjects: the StatsBomb and Wyscout actions; the order, the direction, the rounding and the height; the rule for `left_out`; the form of an events-only load; the World Cup file and its two groups of types.
- Dated amendments:
  - ADR-062: `_sb_raw` is a reference of the tests.
  - ADR-128: the corner number, and `compare` reads the folders below. A failed match stops the fit of each trainer. The tool that compares two receivers takes the label rule of the trainer.
  - ADR-130: the gates of three more trainers.
  - ADR-145: the form of a load covers the actions.
  - ADR-146: the id form of StatsBomb and Wyscout.
- `AGENTS.md`: the Ingest bullet and line 141. `docs/context/ingest.md`: "The StatsBomb actions come from their converter in `silly_kicks/spadl/`" no longer holds. `docs/context/corpus-drivers.md`: lines 16 and 25. `docs/howto/hf-jobs-training.md`: the comparison of a job with more than one bundle. `docs/howto/compute-pipelines.md:49`: each trainer keeps the default of `max_failures`.
- `docs/c4/architecture.dsl` line 46 and `architecture.html`: the bridge gives the actions of five providers.
- `tests/datasets/statsbomb/README.md` (section 3.5). The CHANGELOG. `silly_kicks/_version.py` at the commit gate.

**Commit 2:** the CHANGELOG, and the comments of `scripts/_toy_corpora.py`.

**Commit 3:** the cards of the models that change; `docs/artifacts/manifest.toml` and `observed.json`; `docs/context/event-metrics.md` line 7 (pass completion). Line 15 of that file gives win probability an ECE of 0.017 and a slope of 0.991; the shipped record says 0.0146 and 0.988. I check in the build if the line names an older fit, and correct it if not.

**The row of `TODO.md`** "The stored StatsBomb 360 data set holds the frames of 4.157.0" goes when the receiver fit is done. The owner's word for the upload is its condition.

`docs/PRIVATE_CONSUMERS.md` names none of the modules that move or go, so it gets no row.

## 10. Sources

The folder is `~/refactor-c6/fmt/s3/bridge/nc/nx/sp/` on the DGX, if no other is named. The hash is the first 16 digits of the sha256.

| Count | File |
|---|---|
| The draft and its lines | `cycle4_draft.patch` `f187483db852b118`; `cycle4_numstat.txt` `0aa908afff434194` (PC, `D:\Temp\refactor-c6\bridge\nx\sp\`) |
| The standing sample | `sample_events.json` `a80552ee7e3b0442`; `sample_lists.py` `f023a6068e81d83d` |
| 327 stored matches; 108 persons | `../sb327.json` `e63171c24ebe69f0` |
| The full count: 3,961 open matches, released loader against draft | `full_all.json` `7594159b4985a061`; `full_all_main.json` `10c43317b6ed8f80`; its files `full_all.json.files` `f09906e65a7d916e`; the script `full_count.py` `9da308ee61f16ca0`; the trial on 86 matches `full_s86.json` `a647bdc3012496c0` |
| 86 open matches; load times | `sample86_result.txt` `2f6114085ecada55` |
| 291 open and 36 licensed matches; the units of `sb360` and `corners`; 7,922 team dates | `counts_r2.json` `fa62120264f5bf1e` |
| 213 of 458 entries of the id gate | `idgate_family.txt` `f9631f9fcff7b1a8` |
| Which scripts take these actions | `readers2.txt` `6c21c625282e966c` |
| The matches of the committed fits | `fit_records.json` `30f0f4a70f54192c`; the job logs of 2026-11-10 `logs_a1a3b52.json` `1fee60cf945fa6ba` (PC, `D:\Temp\hfu-next\measure\`) |
| The folders of the scripts with an events-only load | `events_only_folders.txt` `0174ff0878576332` |
| The comparison on equal rows: half ranges and prices; what the shipped models learned from | `equal_rows.json` `fae9fda394ac3090`; `rcv_unseen.json` `935a20975741fb32`; `rows_price.json` `f08a218cc5e3baef`; `group_b_check.txt` `b39ff417f147509c` |
| The earlier full fits: their numbers; their rows against the rows of today | `earlier_fits_pc.txt` `93e3958a7bc42c1b` and `earlier_fits_dgx.txt` `0c8f1fbfb835227f` (PC, `D:\Temp\refactor-c6\bridge\nx\sp\`), read from `D:\Development\_staging\` and `~/refit144/`; `earlier_rows.json` `d7baa2de8e77fb38` |
| The shipped fits and the fits of `aece4fa8` on the same rows; the rows that `verify` scores | `equal_rows_4145.json` `8318d2c9b0a10ab0`; `verify_rows.json` `de4b8702a49dfc39` |
| The owner's ruling for a retrain, R20, and its correction R21 | `D:\Development\_reviews\2026-11-17-release-refit-cycle-supervisor-directive-C.md`, lines 95 and 97 |
| The checks of `verify` on the two success fits of `aece4fa8` | `D:\Development\_staging\cycle1-aece4fa\verify.json` `1a2ac0c1add1270d` |
| The price of the last win-probability run | `wp_price.json` `a00ae67a3b63ed69` |
| One event id two times, `main` against the draft | `probe_dup.txt` `c8e59fe9536e14b2` |
| The tool that compares two receivers | `owner_eval_check.txt` `664050cb1c26fd91` |
| The jobs of the earlier runs by stage | `job_stages.txt` `f3b7fb387d8e7567` |
| The trial with `max_failures=0` | `maxfail.txt` `dbf514ecab101e7d`; `maxfail2.txt` `a5a61137d3b0fb73` |
| The end-to-end files on the snapshot | `e2esb.txt` `a03cfacddce2bc00`; `e2esb2.txt` `04a34b0b3b733af2` |
| The stated fidelities | `fidelity.json` `155e6d6cc5ff41b8` |
| Events in `left_out` | `leftout_sample.txt` `c6c381acd8b71bcc`; the trials `leftout_trial.py` `d66c2ac56b22a660` and `wy_main_periods.py` `3b282b1d348f93e2` (PC) |
| The order of the rows, 20 matches | `roworder_full.txt` `159da52c613e48c6` |
| Wyscout, driver against draft | `wy_driver_cmp.json` `0b4e6bfa64dab0fd` |
| The id form at the folds | `idform.json` `81c2987bf3d2f43b`; `idform_frames.json` `fae975b411e13a9a` |
| The rows and the fits of the 64 World Cup matches | `fits64b.txt` `350c4d4d98762d2e` |
| The World Cup file: what each release changed; the made file against the released loader | `walk_five.txt` `511a3345e8919891`; `wc_file_check.json` `b54124ebd9d3e6a3` |
| The raw World Cup files against GitHub | `rawcheck.txt` `d8f185fa20e5f7a8` |
| The toys with text ids | `s1.txt` `9d9d3022e275f87e`; `s2.txt` `d54825ba195330a8`; `s3.txt` `6e66ea80213c311a`; `s4.txt` `188beba6fad8dcd8` |
| The mutants | `sb_mut.txt` `5f867a1bd9528301`; `sb_mut2.txt` `b7cafe74c90115a5`; `wy_mut.txt` `a68c22d42c12e523`; `wc1.txt` `be88b53f82fd0e95`; the six open gaps `sb_mut3.txt` `71a15adcbef9d5e8` and `sb_mut4.txt` `598f118abaa45957` |
| The changed test files | `m1.txt` `e82b1155736be99b`; `m2.txt` `a5f758fbbd8ccd9b`; `m3.txt` `ed60c2fec2acda04`; `m4.txt` `b80a111a5b64c0cd` |
| The id gate; the World Cup readers; pyright | `gate_cy.txt` `ba2590bb4c9cbaee`; `readers_cy.txt` `751fa29f4d632beb`; `pyright_cy.txt` `408af9abff4a4f96` |
| The price papers | `D:\Development\_handoffs\2026-12-23-next-cycle-price-paper.md` `bde54d27a12bbffb`; its addendum `28a7f9fc6ba09cd8`; `2026-12-23-worldcup-file-price-paper.md` `d302dd7b6ebed8ff` |
| The owner's words | `D:\Development\_reviews\2026-12-15-bridge-cycle-owner-decisions-verbatim-C.md`, decisions 143, 144, 145 and 146 |

**The files that make the actions** in the full count on the draft, with their hashes. The whole load path is in `full_all.json.files`.

| Folder | Files |
|---|---|
| `scripts/` | `_sb_open_data.py` `30edfe2eb5a9c5e8`, `_driver_sources.py` `34241c4113651ec9`, `_item_outcome.py` `0950f93345fcb775` |
| `silly_kicks/` | `bridge.py` `1170d9b2bae42390`, `id_compat.py` `8bbc3f5e9087dad1`, `_flags.py` `38477ea2a678310a`, `_missing.py` `4cd9f050b43b662d` |
| `silly_kicks/spadl/` | `statsbomb.py` `90c6807ed8cc520f`, `_sb_coordinates.py` `652d50b2e690dd3c`, `_coordinate_diagnosis.py` `0b037fa08a904b6b`, `_restart_kicks.py` `3bc12308b57af0ad`, `_goals.py` `881b1a318bcb39af`, `base.py` `8c239bef7bc5803b`, `config.py` `c5c2afb1b1042740`, `orientation.py` `c24ed699fa90ec63`, `schema.py` `ddafe342f0d045f2`, `utils.py` `0bb4d12671c00c9a` |
| `silly_kicks/ingest/` | `__init__.py` `40cc3180e81d53a8`, `_anchor.py` `4877b6c514620e1f`, `_instants.py` `2c472319f7df2ed3`, `_json_fields.py` `8795cc9317c43a78`, `_json_values.py` `c6f8dca5f679aa12`, `_on_pitch.py` `8d7bd2ec30f094ab`, `_provider_paths.py` `0c17a1fa657b412d`, `checks.py` `02bb2215b21badf9`, `errors.py` `d1a389f79ad2d853`, `ids.py` `22da9670590a26ca`, `report.py` `ff110a81f1542892`, `schema.py` `a9fbec98d83e5d2b` |
| `silly_kicks/ingest/statsbomb/` | `__init__.py` `ebaec7e3e08df2f4`, `_errors.py` `286307dbb58b5341`, `_event_paths.py` `7f0832e05188b015`, `_map.py` `21282b46b7a78db3`, `_read.py` `db62a70bdccd36c3`, `_tables.py` `b8033a09801053b7` |
