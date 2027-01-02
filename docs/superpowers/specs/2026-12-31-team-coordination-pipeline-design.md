# The team coordination studies as one pipeline, and the parameters derived again: design

| | |
|---|---|
| Date | 2026-12-31 |
| Status | Draft for review round 5 |
| Base | `main` at 586a7a02 (4.168.0). The text is for the tree after the second id cycle, which lands first (section 11) |
| Branch | One feature branch, when the owner approves this file |
| Commits | Two. The second holds the results of the run, so its ground is provenance (section 10) |
| Release | A version of its own, because the default parameters of a public function change |
| Records | One new ADR, "A visibility bar for each construct". An amendment of ADR-111. ADR-113 and ADR-114 (both are about D2 alone) become "superseded". A line in ADR-128 |

**Words of this file**

- "Measured" is a number from a run, a trial or a diff. "Estimate" is a judgment, and its start stands beside it.
- "Net" is lines added less lines removed.
- "Family" is one of the eight groups of coordination metrics: relative phase, cross-correlation, vector coding, coherence, spectral, cluster, team synchrony, relative stretch.
- "Construct" is one metric with its keys: the level, the two signals and the axis. An example is the mean difference of the stretch of the two teams, along the pitch.
- "D1" derives the parameters. "D2" sweeps them. "D3" tests the metrics on the corpus. The "numerics gate" compares the fast code with the slow reference code.
- "H1" to "H7" are the hypotheses of the design of October, which D3 tests.
- "Middle" is the median.
- "Bar" is the share of the signal that must be seen before a row gets a value.
- "The camera test" scores fully seen matches two times: with every player, and with the players hidden that a broadcast camera does not show. "The approved text" is the design of October with ADR-111.
- "Broadcast tracking" is tracking with players who are not detected in each frame. SkillCorner and Gradient Sports are read so.
- "The trial" is a scratch copy of `main` with the changes of sections 5 to 9 in it. It gave the measured lines. It is no build: nothing of it is committed, and the build starts again with its own tests.

## 1. What the owner gets

1. **The studies run as one pipeline on Hugging Face,** with one command, from the one store. Today they are four programs with 14 workers that a person starts and joins by hand. Three of them stay, and D2 goes (point 2).
2. **The parameters rest on the data and the code of today.** The committed ones come from October. Since then the frames and the actions of three providers changed.
3. **Values for broadcast tracking where a study supports them.** Today a metric counts only where each player was seen at each moment. That leaves a value in 0.3% of the main columns of SkillCorner. With this cycle it is 3.8%, and 78.5% for the stretch of the two teams (section 5). The run makes the bars again, with a camera that is probably narrower. So these two shares can change, and they will rather fall (5.3).
4. **The measured error of each metric under a camera, as a table** (section 5.5). The owner's choice of 2026-12-31 names it: "a user sees the measured error in every case".
5. **Fourteen defects go** (section 6.5). Eleven are repaired, and three go with D2.
6. **Work of `TODO.md` ends** (section 7.3). The row on the Gradient Sports artifacts goes. The row on D1 goes but for one sentence (point 9). Part 2 of the row on the filter design goes (point 10).

**What this cycle does not give.** No new metric, no new match, and no new hypothesis. A result that gets worse is written down as it is.

## 2. The points of the owner's yes

The first form is the gold standard, for the ground beside it. The owner chose one bar for each construct on 2026-12-31. That choice is no point here.

**One fact is newer than that choice** (section 5.1). The rule has another limit for the error of a row than the approved text. For the stretch it gives many more values. For relative phase it gives fewer (3.8% and not 24.5%), and over all main columns too (3.8% and not 4.9%). The rule stays, for the ground in 5.1.

| | Point | This spec | The other way |
|---|---|---|---|
| 1 | **The studies that run again** (section 7) | D1, D3 and the numerics gate, on all 966 matches, with no threshold changed | D1 alone. The later files then rest on parameters that nobody ships |
| 2 | **D2 goes for good, or stays** (section 7.2) | It goes. It changed nothing in October, and on the numbers of October it can change nothing. 963 lines of scripts and about 1,370 of tests go with it. **The yes takes back two decisions of the approved design (D5 in part, and D14) and one sentence of ADR-111** | It stays, with its three defects repaired. Each run takes 20 to 51 core hours more |
| 3 | **Where the bars of the constructs stand** (section 5.4) | A public field of the parameters, so a user can switch them off | A private table, as the approved text of October says |
| 4 | **The gap that ends the run of a player** (6.1) | A new rule, and bars for three more groups of metrics. The run of section 7 finds both, so it is no run of its own | The gap stays at 0.5 s, and one sentence in the documents says what that means |
| 5 | **The gap inside one possession** (6.2) | The rule counts the gaps and not the clock. Where it finds no clear limit, the 3.0 s of today stay | Two other forms in 6.2 |
| 6 | **Coherence, and two families on single possessions** (6.3) | The documents say that they seldom have a value. Nothing is taken away | A shorter piece, or the family goes. Both have a price in 6.3 |
| 7 | **The camera of the test** (6.4) | One camera for each provider, with that provider's own parameters. It shows as many outfield players as the provider shows in its possessions, and the run counts that share. Each provider gets its own bars. **Gradient Sports, and a call with no provider, can end with no bar below 1.0** | One camera of 62.15% and one table of bars for all. That is the rate of SkillCorner over all moments. Or 66.6%, the rate of one match, as the approved text says |
| 8 | **Frames with no frame rate** (section 8) | The times of the frames give the rate. Only frames with neither are refused | The answer of 2026-12-04 stays for two functions: refused, and 25.0 Hz where the column is absent |
| 9 | **The evidence for two metrics on StatsBomb 360** (section 9) | A scene of their own in the test data. The gate rows of the companion columns come with the companions, and one sentence in `TODO.md` holds them until then | They stay as "no evidence", and that part of the `TODO.md` row stays open |
| 10 | **The filter that finds the cutoff** (6.6) | The same exact design as the filter that uses it. `TODO.md` asks for it if D1 finds cutoffs above about 1 Hz, and it does | The old design stays. On made signals at 10 Hz it finds a cutoff that is about 9% too low |

### 2.1 Where this file departs from the approved text

A yes to this file is a yes to each line here.

| What the approved text says | What this file does | Where |
|---|---|---|
| A bar needs a row error of at most half of the spread **between the matches** | Half of the spread **of the rows** of the same tenth, and a second test for the mean of a match | 5.2. It is form 1 of the owner's choice of 2026-12-31 |
| It does not say which edge of a tenth is the bar. The code takes the upper one | The lower edge | 5.2 |
| The curve of a construct must cross its limit one time only | The search goes down from the highest tenth and stops at the first row test that fails | 5.2 |
| `derivation.json` says how much more strictly the bar of a family gates than each construct needs. The owner decides on a finer bar with it | The finer bar is here, so the record holds the bar of each construct and no such difference | 5.4 |
| The public parameter stays one bar for each family | A public field with a bar for each construct | 5.4, point 3 |
| The error of a tenth reads all its rows | Two kinds of rows leave the test, because the camera is right there by construction | 5.2 |
| `COORD_SOURCE_VALUES` is a closed list of words, and a row has a value or a reason | One more word, `partly_scored`: some metrics of the row have a value | 5.3 |
| The camera sees 66.6% of the outfield players. The test reads Gradient Sports and IDSSE | One camera for each provider, with the share that it shows in its possessions. The test reads IDSSE alone | 6.4, point 7 |
| The goalkeeper's rate under the camera is checked against 19.6%, from one match | Against the rate of each provider in the same possessions. It is a number in the record and decides nothing | 6.4 |
| The stoppage study of D3 reads Gradient Sports and IDSSE | IDSSE alone. The library refuses Gradient Sports there, because that provider has no mark for a dead ball | 6.5, defect 4 |
| D1 tests with one filter, and D3 tests the error again with the final parameters | One test, with the final parameters | 3.1, 6.4 |
| `max_detection_gap_s` allows an error of twice the noise of a position | A share of a player's swing | 6.1, point 4 |
| `possession_gap_s` is one of 0.2 to 3.0 s, by the best score of the boundaries | It decides most gaps right. The grid goes to 25 s, and with no clear limit 3.0 s stay | 6.2, point 5 |
| D2 and its gate exist (tier C, D14), and "No default changes without a D2 gate clearing on the corpus" | D2 goes. A default changes when a rule of D1 gives a new value and the owner has read the results | 7.2, point 2 |
| Section 8.3: each study is a program with workers, a manifest for each one, and a join. A person carries the files from one study to the next | One pipeline by ADR-128. The rule that no run writes the repository stays: commit 2 copies the results | 3.1 |
| The time of each stage stands in each manifest (goal 6, section 8.3, D18). `TODO.md` asks for `stage_seconds` in the new `derivation.json` | The files hold no time, because their bytes must be the same for each count of workers. The store keeps the wall time and the CPU time of each unit, and ADR-111 gets the sum of each stage | 3.1, 7.3 |
| The owner runs the studies on the DGX, "the canonical compute" (section 13) | Jobs on Hugging Face, by the owner's choice of 2026-12-31 for this cycle | 4.1 |
| Each pass checks first that the frames kept their mark for a detected player (ruling of the owner, 2026-10-03) | The staging of the store makes the same check, before any job reads it | 3.1 |

## 3. One pipeline in place of four programs

### 3.1 The form

ADR-128 says how heavy work runs: stages with units, and a result that is equal for each count of workers. The four coordination programs are on its list of old ones. The three that stay go together into **one** pipeline, because each later study reads the result of the one before.

| Stage | Unit | Reads |
|---|---|---|
| `cutoffs` | a match | the store. It counts too how many outfield players the provider shows in its possessions (point 7) |
| `camera` | a public match | the store, those counts. It counts the players that a camera of each width shows in the possessions, and that gives the width for each provider |
| `gap` (point 4, form 1) | a public match | the store, the cutoffs, the widths |
| `signals` | a match | the store, the cutoffs, the gap |
| `parameters` | one | all of the above. It gives every parameter but the bars |
| `occlusion` | a public match and a camera | the store, the parameters |
| `derivation` | one | the parameters, the camera test. It adds the bars |
| `metrics` | a match | the store, the derivation |
| `stoppage` | a match of a provider with ball states | the store, the derivation |
| `numerics` | a match | the store, the derivation |
| `report` | one | all of the above |

The output is one set of files: `derivation.json`, `metrics.json`, `numerics_noflip.json`, `report.md` and the generated parameter module.

**Why one and not three.** Three pipelines hand files to each other. That needs the code that finds a file, checks its hash and refuses a wrong one, three parity tests and three starts by hand. In one pipeline the stage contract does all of that.

**The order gives the camera test the final parameters.** In October D1 tested with a filter of 0.4 Hz and D3 tested again with the final one. Now one test serves both: `metrics.json` takes its errors from the stage `occlusion`. The reduce refuses a test that ran with other parameters than those that it writes.

**It gives the signals the final gap too.** Three values of `min_shift_s` read the runs of single players: `player_x`, `player_y` and `cluster_amplitude`. They say how far a surrogate must be shifted. In October each run ended at a gap of 0.5 s, and a short run cannot show a slow signal: `player_x` is 9.5 s for SkillCorner and 59.0 s for IDSSE. So `gap` stands before `signals`, and the three values come from runs with the gap that ships. The reduce refuses signals that were made with another cutoff or another gap than those that it writes.

**What goes:**

- the command lines, the split into workers and the join of the workers;
- the manifests and the resume;
- the pre-flight on visibility, because staging does it;
- the clock of each stage. The store keeps the wall time and the CPU time of each unit.

**What stays:** the mathematics of each study. The rules, the reducers and the hypotheses keep their names and their tests, but for the changes of sections 5 and 6.

### 3.2 The proof that the move changes no number

- **One parity test.** One worker in one job and two workers in two jobs give the same bytes. In the trial of one script the test took 328 s on a PC. The units held 28 s of it, and the rest is the start of processes. It is new in CI, in the `slow` job, and the first full CI run measures it there.
- **The reduce of today on the stored rows of October gives 128 of 128 committed values again** (measured). The same check runs on the reduce in its new form.
- **Each moved unit function** gets the same match as the old one, on three matches, before the old one goes. All tables must be equal.
- **The order of the build:** the move comes first, with its proof. The changes of sections 5 to 9 come after it, each with a test that is red first. So a changed number has one cause.

### 3.3 What the trial of one script showed

The numerics gate went into the stage form in the trial. 222 tests passed. The lines, net: scripts +275, tests −535. The synthetic match (337 lines) moved from the tests to the scripts, because a job needs it for its toy run. The numbers count it where it lands. The script itself has 94 lines less.

## 4. The run

### 4.1 The size of it

| | |
|---|---|
| Matches | All 966 with tracking: 895 SkillCorner, 64 Gradient Sports, 7 IDSSE. They are the 966 of the old run |
| Data | The one store. One new list of matches. It is an entry of the committed file `datasets.lock.json`, so nothing of it is uploaded |
| Machine | `cpu-upgrade`, $0.03 for each hour |
| Time on the DGX | 23 to 26 core hours (section 7.1) |
| Time as jobs | 8 to 21 machine hours, $0.24 to $0.64 (estimate, from the measured ratio of a job unit to the DGX) |
| Jobs side by side | 10. The campaign file allows 25 |
| The wait by the clock | **About 2 to 4 hours** (estimate). The units take 0.8 to 2.1 hours with 10 jobs. The stages come one after the other, and each has a start of jobs and a reduce. Those two are not measured over 966 matches |
| The limit of a job | 7,200 s. The longest stage is `numerics`, with 0.3 to 0.7 hours for each of 10 jobs (estimate), so no stage needs a longer limit |
| Memory | The largest unit takes 6.6 GB of 32 GB. The reduce was measured over three matches (3.3 GB) and not over 966: the first job shows it, and its stage can get a larger machine |

**If D2 stays:** 43 to 77 core hours, 15 to 63 machine hours, $0.44 to $1.90, and a wait of about 3 to 9 hours (all estimates).

**Why not a smaller choice of matches.** The present selection has 179 matches. With it the lower edge of the SkillCorner band moves from 0.230 to 0.129 cycles per minute, and the upper one from 0.916 to 0.581. That is measured on the stored rows. The whole run costs less than a dollar.

### 4.2 The seven public matches: each read of this cycle

They are the only matches in which every player is seen, so the camera test has no others.

| When | Matches read | For what |
|---|---|---|
| Before this file | one | Five small reads. The time of each study (7.1). The 20 code states (7.4). The clock of the possession score (6.2). The length of unbroken runs (6.3). A first look at the error of the camera test |
| Before this file | all seven | The count of rows with a value today |
| Before this file | all seven | The camera test with the rule of October on the repaired code. No family got a bar below 1.0 |
| Before this file | all seven | The camera test with the rule of 5.2. It gave the 50 bars |
| In the build | one | The proof that the move changes no number (3.2) |
| In the run | all seven | D1, D3 and the numerics gate, one time. The camera test runs once for each camera of point 7. **It is the same read in each form of the points 4 and 7** |

**What follows from it.** The rule of 5.2 was written after the first camera test, and the shipped bars come from the same seven matches. So no match outside them has tested a bar. The change log and the ADR say that.

### 4.3 The order of the acts

Each act stops for the owner's own yes, in the session of the builder. A yes covers its act alone. An approval of this file starts the plan and nothing else.

| | Act | What must stand before it |
|---|---|---|
| 1 | The build | The plan, read by both reviewers |
| 2 | The full CI on a throwaway branch: one push and one draft pull request | The build is at its end, with the final review, its five audits and the first round of both reviewers |
| 3 | Commit 1, and its push on the feature branch | Both reviewers approve, and the full CI is green on the same tree |
| 4 | The check before the launch, which uploads its report | Commit 1 is pushed and its CI is green, because the jobs clone it |
| 5 | The start of the jobs | The check has passed |
| 6 | The fetch of the results | The jobs are at their end |
| 7 | The full CI again on a throwaway branch, with the results in the tree | The test files that read a changed value have passed by path. The final review of the change has its record. A, B and C have read the results against the rules of this file, and each finding has a fix or an answer |
| 8 | Commit 2 with the results, the parameters and the release papers, and its push | That CI is green on the same tree. The owner has read the results: each new parameter, each bar, the table of 5.5, and each hypothesis with its old and its new verdict. Also each flag that a provider has too few matches for a parameter (ADR-111). And each new value whose error is "not assessable", with its reason. For the gap of 6.2 the record gives the lead in standard errors beside the word, because a strong result can get it too (6.2) |
| 9 | The pull request | The CI of commit 2 is green |
| 10 | The merge | The CI of the pull request is green |
| 11 | The tag and the release | The CI of `main` is green |
| 12 | The check of the released package, which installs it | The index that the installer reads has the release |
| 13 | The deletes: the test branches and the stores of the run | A list with the place and the size of each |

**The tree between the two commits.** Commit 1 has the new code and the old values. `calibration.json` goes in it, with D2. The other files of October and the generated values stay until commit 2, and so do the tests that read them. The new field for the bars is empty until then.

**Where the tables of single matches stand.** In a private store under `karstenskyt`, for the time of the run. The committed files hold sums over matches, and the ids of matches as today.

The delete of the scratch trial is a question of its own, after the yes to this file.

## 5. The bar for broadcast tracking

### 5.1 The choice, and the two sentences that it must meet

The owner chose **one bar for each construct: the highest of its bars with all matches and with one match out** (2026-12-31). The approved text of October names two conditions for such a step.

| The approved text | The numbers |
|---|---|
| It is "taken only if the over-restriction diagnostic shows the retention loss is material" | **It is.** On 30 SkillCorner matches the bar alone takes the value of 42.5% of all rows, and 0.9% keep one. Of the main columns 0.3% have a value today, and without a bar it would be 30.2% |
| A bar is "never lowered to manufacture rows" | **Each bar comes from a measure, but one limit is not the approved one** (the table below). The rule was frozen and read before the run, and the owner chose its form. It compares the value under a camera with the true value of the same match. A construct that does not pass keeps 1.0. 50 of 408 constructs are below 1.0 |

**What the change of the row test does** (counted on the stored rows; 30 SkillCorner matches):

| Main columns with a value | The approved limit | This rule |
|---|---|---|
| relative stretch | 16.8% | **78.5%** |
| vector coding | 1.6% | **9.1%** |
| relative phase | **24.5%** | 3.8% |
| all | **4.9%** | 3.8% |

"The approved limit" is that limit on the same errors, in each tenth from the top down, with no match test and all matches in. Against the 50 entries here it gives 34 a higher bar, 4 the same and 12 a lower one. 19 of the 34 have no bar below 1.0 then.

**Why the limit changed.** The approved limit compares the error of one row with the spread between the means of matches. A mean of many rows spreads much less than single rows do. So the limit is too strict for a metric like the stretch, where single possessions differ by metres. And it is too soft for a metric whose rows of one kind lie close together: there an error can be as large as every difference that a reader sees.

**What the owner read.** The question of 2026-12-31 said of the approved limit: "The rule compares the error of one possession with the spread between match averages, and that is too hard a test for a single possession." The owner chose the form in which "each value is judged at the level at which it is read, and a user sees the measured error in every case". **The table above is newer than that choice.** It shows that the sentence of the question holds for the stretch and for vector coding. It does not hold for relative phase, where the approved limit is the softer one. The new ADR says the same.

### 5.2 The rule

The camera test scores the seven public IDSSE matches two times. For each row it gives the true value, the value under the camera, and the share of the signal that the camera saw. The rule judges each tenth of the share, from the highest down.

**1. A row must be right.** In the tenth, the middle size of the error is at most half of the spread of the true values.

- Each match has the same weight in the middle and in the spread.
- The spread is the smaller of two: the standard deviation, and 1.4826 times half of the shortest interval that holds half of the rows. For a normal spread the two are equal. So no fixed guess can pass, also where some extreme rows make the standard deviation wide.
- Two kinds of rows leave this test, because the camera is right there by construction: a row with each player seen, and a row whose two values rest at the same end of the range of the metric.
- For an angle the error goes the short way round, and the limit is at most 67 degrees. A random angle errs by 90 degrees.
- A tenth with rows of fewer than five matches has no estimate. The same holds where half of the rows still have one value. The search ends there.

**2. A match must be right.** Take all rows from the bar up. For each match with ten such rows or more, take the mean under the camera less the true mean. The middle size of that error is at most half of the standard deviation between the means of the matches. At least five matches must count. The ten rows are a convention.

**3. The bar is the lower edge of the lowest tenth for which this holds:** the tenth and each one above it pass the first test, and the bar itself passes the second one.

- **A higher bar can fail the second test and does not close the search,** unless each match errs to the same side there. Few rows make a noisy mean, and nobody reads the mean of that higher bar. Errors to one side are a bias, and a lower bar must not hide it.
- Eight of the 50 entries have such a higher bar that fails. Annex A marks them.

**4. One match must not decide.** The rule runs again with each match left out, and the highest bar counts.

These limits stand by name in `scripts/_coordination_thresholds.py`: the half, the five matches and the ten rows. The 0.26, the candidates and the ten gaps of section 6.1 stand there too. So do the 3.0 s of 6.2. The three standard errors of 6.2 stand beside the candidates of that gap in D1.

The result is one run on seven matches of one league that were seen before. **It is exploratory.** That run also had two inputs that the shipped bars will not have: a filter of 0.4 Hz, and one camera for all providers. The library scores with a filter of 0.9 to 1.6 Hz. So the shipped bars can differ from annex A by more than noise.

**How much a filter can change.** In October both tests ran, with 0.4 Hz and with the final filter. 41 of the 50 constructs have an error in both files, in the tenth of their bar. For 16 of them the two errors differ by more than a factor of 0.8 to 1.25. For the mean difference of the stretch the factor is 0.87 along the pitch and 1.01 across it. The largest factors are on the stretch of both teams across the pitch. The error of `coord_rp_circ_sd_deg` doubles there (2.03, from 0.45 to 0.91 degrees). The error of `coord_rp_hist_bin_p000` is 18.3 times as large, from 0.0003 to 0.006 on a scale from 0 to 1. The other way, two errors of 0.006 degrees fall to almost 0.

The cluster, team synchrony and the spectral family read the bar of their family alone. No construct of them passed. If one passes in the new run, `derivation.json` records it and the package does not use it. Point 4 in form 1 changes that for the cluster and team synchrony.

### 5.3 What a user gets

| Main columns with a value | SkillCorner today | with this cycle | Gradient Sports today | with this cycle |
|---|---|---|---|---|
| relative stretch | 0.6% | **78.5%** | 0.2% | **73.6%** |
| vector coding | 0.7% | **9.1%** | 0.3% | **7.7%** |
| relative phase | 0.7% | 3.8% | 0.3% | 2.7% |
| cluster | 2.4% | 2.4% | 1.4% | 1.4% |
| team synchrony | 0.6% | 0.6% | 0.2% | 0.2% |
| cross-correlation, spectral, coherence | 0 | 0 | 0, but for 3 rows | 0, but for 3 rows |
| **All** | **0.3%** | **3.8%** | **0.2%** | **3.3%** |

Counted on 30 SkillCorner and 10 Gradient Sports matches of an older staged form, with the bars of annex A. They come from the camera and the filter of 5.2, so the run changes these shares too.

**All four columns show form 2 of point 7: one camera of 62.15% for both providers.** The recommended form 1 changes them, and rather down:

- **SkillCorner:** its camera is probably narrower too. Counted from any step of the share up, its real possessions have fewer rows than that camera has. From 0.6 up it is 52.8% and not 57.1%. With the middle of the same steps for both, the mean share is 0.58 and not 0.62 (estimate). The step from 66.6% to 62.15% was about as large. It took the entries from 69 to 50, and relative phase from 12.3% to 3.8% of the main rows. The stretch has the most room, because its two bars for the mean difference are 0.3 and 0.1.
- **Gradient Sports** can end with no bar below 1.0. Then it keeps the shares of today, and so does a call with no provider (6.4).
- **How much this costs is not measured.** The run shows it, and the owner reads the bars before commit 2.

**In football words, for SkillCorner.** A coach can now read by how many metres one team is more stretched than the other. With the bars of annex A that holds for about three of four possessions. For Gradient Sports it holds only if the run finds a bar. The number has an error. Along the pitch it is 0.62 m in the middle where three to four tenths of the signal are seen. At eight to nine tenths it is 0.16 m. The possessions themselves spread by 1.8 m and 2.7 m there. So a difference of some decimetres says nothing about which team is more stretched. Whether both teams get wider or narrower at the same time can be read for some possessions. How steady that link is can seldom be read, because that needs nearly all players in the picture.

- **How often the sign is right** was not counted. The run counts it, and the table of 5.5 shows it. The share of time in which one team is more stretched keeps the bar 1.0 along the pitch: it does not pass with one match left out.
- **A row can now hold a part of its values.** The gate opens at the lowest bar of the row. A metric that needs more is missing, and the source column says `partly_scored`. A reader that takes `scored` alone gets no new row.
- **The rows of the thirds of a possession keep the bar of the family.** No study has judged them. **The same holds for the surrogate columns of a metric** (the mean of the surrogates, the percentile and the excess). Nine of the 50 entries belong to metrics with such columns.
- **Three of the 50 bars rest on a tenth with fewer than 20 judged rows:** `coord_rp_hist_bin_p120` for the width of the two teams, `coord_rsi_fraction_positive` across the pitch and `coord_rsi_switch_rate_per_min` along it. The rule asks for five matches and not for a count of rows. The derivation file records the count, and no bar changes for it.

**Six limits of the test, which the documents say too:**

- **Gradient Sports has no truth of its own.** Its bars come from IDSSE matches under a camera that shows as many players as its own does.
- **The test fills a hidden position with a straight line.** SkillCorner fills it with a model of its own, whose error nobody has measured here.
- **Possessions decide.** They are 99.5% of the rows (counted on one match). 17 of the 50 bars are 0.5 or lower, and a whole half of SkillCorner has a share below 0.6. So a whole half can get a value from a bar that possessions set. The table of 5.5 shows the two kinds of windows apart.
- **The truth has 25 positions for each second, and SkillCorner has 10.** The filter runs on those positions. After it the library brings the signals to one rate, and that one is the same in the test and in the library: 10 Hz for SkillCorner, 15.5 Hz for Gradient Sports (values of today). What the rate before the filter does to the error is not measured.
- **The camera has one width for a whole match,** and a real picture changes. Of the real possessions of SkillCorner, 5.2% have a share of the stretch of 0.9 or more, and 11.8% have one below 0.3. Under the camera of 62.15% it is 5.7% and 3.7%.
- **The camera decides what passes.** With 66.6% in place of 62.15% there are 69 entries: 27 are new, and 8 of the 50 are gone.

### 5.4 Where the bars stand: a point for the owner

The approved text of October, in the design and in ADR-111, says: the public parameter "stays `Mapping[family → float]`", and the finer bars stand in "a private per-construct threshold table behind the gate" that "widens no public API". It rules out "widening the public dataclass to ~thousands of entries". The study gave 50 entries and not thousands.

| | Form | What a user can do | Lines, net |
|---|---|---|---|
| 1 | **A public field,** `CoordinationParams.min_observed_fraction_by_construct`. An entry counts only where it is lower than the bar of its family | See each bar, set one, and switch all off with `{}` | Library +82 written, +51 generated (measured in the trial) |
| 2 | **A private table,** as in the approved text | Nothing. The bars work, and no parameter shows them | Library about +66 written (estimate: form 1 without the check of the names), +51 generated |

Form 1 is the gold standard, for two reasons. A user who needs "each player seen, or no value" can ask for it. With form 2 that is not possible: the bar of a family is 1.0 by default, so setting it to 1.0 cannot switch an entry off. And D3 and the numerics gate compute with derived bars before the package holds them, so the bars must pass through the parameters.

**The new ADR** ("A visibility bar for each construct") is the one that the approved text asks for. In the trial it has 42 lines. Its cost is the library lines of this table and 185 lines of tests for the rule.

### 5.5 The table of the measured error

The owner's choice of 2026-12-31 has two parts: the rule of 5.2, and a table in which "a user sees the measured error in every case". The stage `report` writes the table from the camera test.

- **One table for each camera test,** so one for SkillCorner and one for Gradient Sports (point 7, form 1). The heading names the provider, the parameters and the share of the players that the camera sees. No number mixes the two. With form 2 or 3 there is one table.
- **One line for each construct,** so a reader finds the metric with the signals and the axis that they read. No line is a middle of several constructs. The one run has 408 constructs of 36 metrics, and 384 have an error in at least one tenth.
- **Ten cells for the possessions,** one for each tenth of the share. A cell has the middle error and the spread of the rows beside it, for example "0.62 of 1.8" in metres. An empty tenth, or one with rows of fewer than five matches, has a dash.
- **One cell for whole halves,** with all shares together, because the seven matches have 14 halves.
- **The end of the line** has the bar, and the signed error of the mean of a match from the bar up. It has the rows that rest too: their share, and how often the camera agrees with them. The text above the table says: "A bin that is empty with and without the camera is no measured agreement of a value. Read the error of the other rows."
- **A second table has each entry below 1.0:** its error with the 95% interval, its spread, its count of rows and matches, and its range with one match out. Each higher bar that fails the second test stands there too. For the difference of the stretch it says how often the sign is right.
- **`derivation.json` has all of it for each cell.** The 95% interval and the count of rows and matches stand there, as the approved text asks ("n/CI per bin"). The interval draws whole matches again, 1,000 times with a fixed seed. It rests on seven matches, so it is wide, and it decides no bar.
- **Where a user finds it:** a page in `docs/research/tf58_team_coordination/`. `docs/context/tracking-metrics.md`, the glossary and the docstring of the new field point to it.

Its price: scripts about +40, tests about +15, docs about +10 by hand (estimate, from the code that wrote the table of the one run). The interval is in the trial already (scripts +15, tests +21, measured). The page is generated. A dry run with the stored numbers of the one run gives 890 lines and 174 KB for two cameras.

## 6. The defects, and the rules that need a new form

### 6.1 The gap that ends the run of a player

**What happens.** A player leaves the picture for a moment. If the gap is longer than `max_detection_gap_s`, 0.5 s today, the library ends the run of the player and starts a new one. Then it computes the phase of each run alone. A player swings forward and back in one to two minutes. A run of some seconds holds no such swing, so its phase is wrong.

**How much that is, on made numbers.** Both teams of a made match fall out of step together. The true `coord_team_sync_pearson_r` on the lateral axis is 0.945.

| 5% of the samples hidden | The value, three draws |
|---|---|
| gaps of 0.5 s | 0.15, 0.17, 0.17 |
| gaps of 2 s | 0.68, 0.64, 0.63 |
| gaps of 0.4 s, and a gap of up to 5 s is allowed | 0.94, 0.93, 0.94 |

These are made numbers. They show the cause and not the size on a real match.

**Where the value 0.5 s comes from.** The rule of today asks for a bridged position that is wrong by at most twice the noise of a position. In October no gap passed it, so 0.5 s stood as a fallback, the shortest gap that was tried (`derivation.json`, `fallbacks`). That run took the estimated positions of Gradient Sports as true. On the seven IDSSE matches alone the limit is 0.06 m. There a gap of 0.5 s errs by 0.03 m and passes, and one of 1.0 s errs by 0.11 m and fails. So the rule of today would give 0.5 s in the new run too.

**So the value is right for a position and too strict for a phase.** A phase does not need 0.06 m. It needs an error that is small against a swing of many metres.

**What reads it.** The pairs of players in four families, the cluster, team synchrony, and the series of the cluster in `compute_coordination_series`. The signals of a team (stretch, width, centroid, line) do not read it: they use the best position of each player in each frame. The library refuses a value of `max_stoppage_s` (25 s) or more.

**How long the gaps of SkillCorner and Gradient Sports are:** not measured. No stored count exists.

| | Form | Lines (estimate, net) | Run |
|---|---|---|---|
| 1 | **A new rule, and new bars measured with it for the three groups: the pairs of players, the cluster and team synchrony.** The rule: the longest gap whose bridged position is wrong by at most 0.26 of the size of a player's swing. 0.26 is 15 degrees, half a bin of the phase histogram of this library | Library +10 (the gates of the cluster and of team synchrony learn the bars by construct), scripts +30, tests +55, docs +15 | None of its own. The run of section 7 finds the gap and then the bars |
| 2 | **The rule stays, which gives 0.5 s, and the documents say it:** "Cluster phase, team synchrony and the phase of two players need tracking without gaps: a player who is hidden for more than 0.5 s starts a new run, and the phase of a short run is not reliable." | Docs +3 | None |

Form 1 is the gold standard. It is the only one in which these three groups can get more values on broadcast tracking. It does not promise one: if the bars stay at 1.0, the result says that too.

- **A longer gap without new bars gives nothing.** With the bar at 1.0, a row that passes has no hidden sample. So the two belong together.
- **It needs no run of its own.** The camera test of D1 reads the seven matches in the run of section 7 in both forms. In form 1 the pipeline finds the gap first and then the bars with that gap. The owner sees the result before commit 2.

**The rule of form 1, fixed here before the run.**

1. The candidates are 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15 and 20 s. The library refuses 25 s.
2. **Each candidate is judged on its own band of gaps:** the gaps longer than the candidate before it and up to its own length. The first band has each gap up to 0.5 s. So many short gaps cannot hide a long one that fails.
3. **The players** are the outfield players of the seven public matches. The goalkeeper stays out. The pairs of players do not read that position. The cluster reads it, and team synchrony reads the cluster. But there it is one of eleven, and the gap must hold for the other ten. The bars of those two groups are tested with the keeper in. So an error from the gaps of the keeper shows there.
4. **The runs** are those of the library. A stoppage of more than 25 s ends a run, so no hidden position in it counts, and no gap goes over it. Each camera of point 7 then hides players. A gap is the time between two seen positions of one player in one run.
5. **The error** is that of the position that the library reads. For a band, a longer gap ends the run, and each other gap is filled with a straight line at the rate of the frames. Then the filter runs, with the cutoff of the provider whose camera it is. The true positions go through the same filter. The error of a match is the root mean square of the difference over all hidden frames of the band.
6. **The swing** of a player is the root of 2 times the standard deviation of the true filtered position around the mean of its run. For a sine that is its height. All frames of all runs of the player go into one standard deviation, each with the same weight. A match has the middle over its players.
7. **A band passes** if the middle of error divided by swing, over the matches, is at most 0.26. It must pass on both axes and with each camera. A match counts in a band with ten gaps or more, and that number is a convention.
8. A band in which fewer than five matches count has no estimate, and the search ends there. The gap is the longest candidate whose band passes, with each shorter band.
9. The rule runs again with each match left out, and the shortest result counts.
10. If no band passes, 0.5 s stays and the record says so. The result is one value, for each provider and for the base.

**The test that fixes step 2:** made matches with many nearly exact gaps up to 1 s, and ten gaps of 4 to 5 s in each that are far off. The pool of all gaps up to 5 s passes there, and the band of 4 to 5 s fails. The expected answer is the candidate before that band.

The bars of section 5 do not wait for this point. None of the 50 entries belongs to these three groups.

### 6.2 The gap inside one possession

**What is wrong.** `possession_gap_s` says how long nobody can have the ball before a spell of one team ends. D1 takes the value whose spells fit the possessions of the event data best. But it counts a hit only if both change on the same frame. So the score measures the clock of the events and not the gap. On one public match I put noise on the times of the actions. Noise of 0.04 s gives a score of 0.024 to 0.035. Noise of 1.0 s gives about 0.009. The shipped value, 3.0 s, is the end of the grid, for each provider.

| | Form | Ground | Lines, net |
|---|---|---|---|
| 1 | **Count the gaps.** Take each stretch in which nobody has the ball, between two spells of one team. The event data say if both sides belong to one possession. A candidate gap bridges the stretches up to its own length, and the value is the gap that decides most stretches right. The grid goes to 25 s, where a stoppage ends a run anyway | It needs no clock and no tolerance. Up to this length a bridge is right more often than wrong | Scripts −6, tests +31, docs +1 (measured in the trial. The tests are those of "no limit" alone) |
| 2 | The score of today with a tolerance in time | The time error of an action. It differs for each provider and each source of a time, so it needs a measure for each | Scripts +15, tests +15, docs +5 (estimate) |
| 3 | A fixed value of 2.0 s, named as a convention | None | Scripts −60, tests −30, docs +3 (estimate) |

Form 1 is the gold standard.

**The rule of form 1, fixed here before the run.**

1. The candidates are 0.2 to 25.0 s in steps of 0.2 s.
2. A stretch counts if one team has the ball before it and after it, in one period. Each side must lie in a possession of the event data. A stretch with a side in no possession leaves.
3. A candidate is right for a stretch in two cases. It bridges the stretch, and both sides are one possession. Or it does not bridge the stretch, and they are two.
4. A match gives the share of its stretches that a candidate decides right. A provider has the mean of its matches, each with the same weight. The base has the mean of the providers, each with the same weight. So each provider gets a value of its own, and so does the base.
5. The best candidate has the highest mean. A tie takes the shorter gap.
6. **The best candidate is a limit only if it is clearly better than the last one, 25.0 s.** For each match, take its share at the best candidate less its share at 25.0 s. The mean of these differences must be more than three of its standard errors over the matches. For the base, the standard error is the root of the sum of the squares of those of the providers, divided by their count. One match alone has no standard error, so it gives no limit. The three is a convention with a ground: the rule takes the best of 125 candidates, so chance helps it. On made numbers with no true limit, two standard errors find one in 10 to 16 of 100 cases. Three find one in 1 to 4 (7, 30 and 300 matches). The record gives this rate beside the result. A draw of matches with no limit gives no value, and one such draw leaves the error of the gap with no value. So the word "not assessable" does not mean a weak result. On made numbers a limit that leads by five standard errors gets it in 67 to 100 of 100 cases. One that leads by eight never gets it. The record gives the lead in standard errors beside the word, and the owner reads both (4.3).
7. **With no limit the 3.0 s of today stay,** and the record says "no limit". The base and each provider have the test alone, so one can have a limit and another none.

**Why step 6.** On the one public match the best value is the end of the grid. That means "no limit up to 25 s", and it is no measure of 25 s. Few stretches are nearly 25 s long. Without step 6 one of them could move the best value to 24.8 s, and that would ship. The owner sees the curve before commit 2.

- **What a longer gap does to a user.** `possession_windows_from_frames` joins two spells of one team over it, so there are fewer possessions and longer ones. The rows of each metric on possessions change with them. With 3.0 s nothing changes there.
- **The possessions of the event data get no time limit of their own here.** By default they end after 7 s without an action, and then that limit would decide the answer.
- **The score of today depends on the clock of the actions** (the same match and frames, four gaps). With the times of the events it falls from 0.014 to 0.013 as the gap grows. With the times that the actions carry since 4.160.0 it rises from 0.045 to 0.068. So the clock turns the answer round, and form 1 does not read it.
- **One part is not examined.** The score of this match in October was 0.008, and the times of the events give 0.013 to 0.014 on the frames of today. The price report of this cycle has 0.06 to 0.09 with the times of the actions. This file does not use that number: the direct comparison above replaces it.

### 6.3 Families that seldom have a value

**Coherence** has no value today for any provider, also with no bar at all (47 matches: 30 SkillCorner, 10 Gradient Sports, 7 IDSSE). It needs four overlapping pieces of an unbroken run in a half. The rule makes a piece 350 to 560 s long. Play is not unbroken for so long:

| Halves with four pieces or more, by the length of a piece | 120 s | 150 s | 180 s | 240 s | 300 s | 360 s |
|---|---|---|---|---|---|---|
| SkillCorner, 60 halves | 72% | 30% | 8% | 0 | 0 | 0 |
| Gradient Sports, 20 halves | 100% | 95% | 75% | 50% | 5% | 0 |
| IDSSE, 2 halves of one match | 2 of 2 | 2 of 2 | 2 of 2 | 1 of 2 | 0 | 0 |

The sample is 30 SkillCorner matches, 10 Gradient Sports matches and one public IDSSE match, the first two periods of each.

**Why October had values.** They came from Gradient Sports. The code of October took the ball state of that provider as true, and its frames said "alive" at each moment. So no stoppage cut a half, and a half counted as 45 minutes of unbroken play. In the stored rows of ten such matches 220 of 336 whole-period rows had a value then, and none has one now. Since 4.141.0 the stoppages come from the events.

**The spectral family and cross-correlation on a single possession** have almost none either. The first asks for two swings of one to four minutes, and a possession is much shorter. The second has a value in at most 1.4% of the possessions.

| | Form | What it gives | Lines, net |
|---|---|---|---|
| 1 | **The documents and the docstrings say it.** Nothing is taken away. Coherence still works where play is not cut, for example a training game | A user knows before the run why the column is empty | Library +6, docs +1 (measured in the trial) |
| 2 | A piece of 120 s | A value for most halves. But such a piece has one or two frequencies inside the band. Two signals with no relation get about 0.07 to 0.20 and not 0. It would be a number that says little | Scripts +5, tests +10, docs +5 (estimate) |
| 3 | The family goes | A smaller library. Six columns and a public function disappear for users who have a value today | Library about −250, tests about −120, docs −10 (estimate) |

Form 1 is the gold standard: relative phase answers the question for football, and a weak number is worse than none.

### 6.4 The test of the camera

- **The error stood against the wrong share.** The test put it against the mean share of a window. The library gates a row on the share of that row's own signals. The approved fixes of October ask for "ONE detection construct, D1 matches production". The library has the seam for it, and no script called it. Now the test does.
- **Gradient Sports is no truth.** D1 and D3 take its positions as fully seen. Since 4.159.0 the library knows that many are estimates. A ruling of the owner of 2026-11-25 says it for the class: "Fully observed only, both legs (Recommended)". So the test reads the 7 IDSSE matches alone.
- **The join of the errors is wrong.** The table of the pairs of players joins without the players. On one public match 1,176 rows become 373,968, and 0.3% of them have the right partner. With nothing hidden the error must be 0. In the code of today 48 of 396 constructs have a middle error above 0 then. The repair joins on the teams and the players too, and it refuses a join that is not one to one. The stored occlusion numbers of D3 rest on the same join.
- **The test scores with another filter than the library.** D1 ran it with the values that stand before a derivation: a filter of 0.4 Hz and a tolerance of 0. The library scores with 0.89 Hz for SkillCorner and 1.55 Hz for Gradient Sports. A bar is a statement on the numbers that a user gets, so the test must use the same parameters. Now it runs after the other parameters, with them (3.1).
- **The camera sees too much.** The approved text asks for a camera that sees 66.6% of the outfield players. That number comes from one match. Over the 30 SkillCorner matches of the standing sample it is 62.15%. The choice matters: with 66.6% relative phase would have a value in 12.3% of the main rows of SkillCorner and not in 3.8%.
- **Gradient Sports has another camera.** Over all moments of 10 matches it shows 38.2% of the outfield players. Until now the bars of SkillCorner's camera would count there too.
- **But the bars judge possessions, and those two rates count all moments.** Under the camera, the mean share of the stretch rows is near the rate of the camera: 0.63 with 62.15%, and 0.67 with 66.6%. The real possessions of Gradient Sports have a mean share of 0.44 to 0.60 (from the counts of rows by steps of the share). A camera of 38.2% would hide far more than that provider does in the rows that count. For SkillCorner the same range is 0.51 to 0.66. The 62.15% lies in it, but the possessions of that provider stand below its camera, counted from any step of the share up (5.3).
- **So both sides are counted in the possessions.** For Gradient Sports about half is to be expected, and not 38.2% (estimate, from the range above).

**The rule for the width, fixed here before the run:**

1. **The possessions** are those of the event data, as the camera test builds them. They do not read `possession_gap_s`, which comes later. A match with no events leaves, and the record counts such matches.
2. **The share of a possession:** all positions of outfield players of both teams in its frames, and the part of them that is seen. Frames outside the possessions do not count.
3. **Each possession counts once,** long or short, because the bars judge a possession as one row. A match has the mean of its possessions. A provider has the mean of its matches, each with the same weight.
4. **The seven public matches** are counted in the same way under a camera of each width. The widths go from 10 to 105 m, in steps of 5 m. The result is the mean of the seven, each with the same weight.
5. **The width** is where that curve reaches the share of the provider, on a straight line between two steps. The curve can only rise, because a wider camera sees each player that a narrower one sees.
6. **If the curve does not reach the share,** below or above, there is no width. Then no test runs for that provider, it gets no bar below 1.0, and the record says why.
7. The width is found once, from all matches. The runs with one match out (5.2) use the same width.

- **So the test has a form for each provider, and that is point 7:**

| | Form | What a user gets | Lines (estimate, net) and time |
|---|---|---|---|
| 1 | **A test for SkillCorner and one for Gradient Sports.** Each has the final parameters of that provider and the share that it shows in its possessions. `for_provider()` gives its bars. The base, for a call with no provider, takes the higher bar of the two | A bar that was tested for the data that it gates | Scripts +30, tests +20, and a generated table for each provider (about +50 each). The camera test takes 8 core minutes for each camera. It takes the place of the second test of D3, so the hours of 7.1 stay. The count of the share in the possessions comes on top, and its time is not measured |
| 2 | One test, with the parameters of the base and the camera of 62.15% | One table. For Gradient Sports the bars rest on a camera that sees more than its own does | Scripts +5, tests +5 |
| 3 | As 2, with the 66.6% of the approved text | More rows with a value, from a rate of one match | As 2 |

  Form 1 is the gold standard: only there each bar was tested for the data that it gates.

  **Form 1 can leave Gradient Sports with no bar below 1.0, and the base with it.** The search of 5.2 starts at the highest tenth, and a tenth with rows of fewer than five matches ends it. For the stretch, the tenth from 0.9 has 273 rows with the camera of 66.6%, and 145 with the one of 62.15%. Both have rows of all seven matches. A narrower camera leaves fewer. Of the real possessions of Gradient Sports 2.7% stand in that tenth, which would be about 70 rows here (estimate). If fewer than five matches have such a row, that provider keeps the 0.2% of today. The base keeps it too, because it takes the higher bar of the two. The numbers of 5.3 for Gradient Sports show form 2.
- **The goalkeeper is a check and no limit.** The record holds the share of the time in which the camera sees a goalkeeper, beside the real one in the same possessions. Over all moments the real one is 18.6% for SkillCorner and 9.2% for Gradient Sports.
- **A limit of the count:** the 30 SkillCorner and 10 Gradient Sports matches of these counts come from an older staged form. On 5 matches the two forms differ by 248 of 194,245 rows.

### 6.5 The fourteen defects, in one list

| | Defect | Repair | Test | Section |
|---|---|---|---|---|
| 1 | Two studies take Gradient Sports as fully seen | The list of providers reads the library's own answer and names no provider | `test_validate_team_coordination.py`, the providers of the two studies against the library's own list | 6.4 |
| 2 | The errors of the pairs of players join with the wrong rows | Two keys more, and a join that must be one to one | `test_a_camera_that_hides_nobody_changes_no_value` | 6.4 |
| 3 | The error of the camera test stands against the share of the window and not of the row | The test scores each row as the library does | `test_each_row_is_compared_with_itself_and_none_is_withheld` | 6.4 |
| 4 | The stoppage study of D3 stops on Gradient Sports. The library refuses the mode `ball_state` there, because that provider has no mark for a dead ball | As in 1 | As in 1 | here |
| 5 | The score of `possession_gap_s` measures the clock | It counts the gaps | `test_a_gap_inside_one_possession_asks_for_a_bridge`, `test_a_possession_gap_with_no_limit_keeps_the_value_that_ships` | 6.2 |
| 6 | **`rsi_switch_times` does not test the bar.** A public function gives switches for a half that `compute_relative_stretch` refuses. One hypothesis pools them over all matches | It tests the bar of the switch rate and gives no row for such a half | `test_the_switch_times_test_the_bar_of_the_switch_rate` | here |
| 7 | **D2 can lower the bar.** One of its axes moves the bar for a gain in reliability | It goes with D2. If D2 stays, this axis goes, although the approved text names it | None in form 1: the code goes | 7.2 |
| 8 | **D2 compares unlike scores.** It scores a level on the family that reads the parameter, but the baseline on all families. So the "gain" of 0.091 for a shorter coherence piece in October is 0.132 for coherence less 0.040 for all | It goes with D2. If D2 stays, the baseline of each parameter is scored on the same families as its levels. The approved text asks for that: "computed over the constructs the parameter affects" | As in 7 | 7.2 |
| 9 | **D2 stops as a whole where one level has no value.** Today that is coherence, whose piece is too long for play (6.3), and not a matter of the bar | It goes with D2. If D2 stays, the level is recorded as "no score" and is never chosen (owner, 2026-11-25: "Record it, never select it (Recommended)") | As in 7 | 7.2 |
| 10 | **The numerics gate compares empty with empty** in 99.7% of the main columns of SkillCorner, because the bar empties them first | Inside the gate each bar is 0. One match takes 33.9 s and not 8.7 s | `test_each_match_runs_the_reference_leg_then_production_with_its_providers_parameters` | here |
| 11 | **`smooth_frames` and `derive_velocities` read one frame rate for a whole table.** A second match with another rate gets wrong speeds, with no error | Each period is read at its own rate | `test_each_game_of_a_table_is_read_at_its_own_rate` | 8 |
| 12 | **The StatsBomb 360 audit reads a missing value as 0.** So a value that appears counts as a move | It compares rows that have a value on both sides | `test_a_value_that_appears_is_no_move` | 9 |
| 13 | **The camera test scores with a filter of 0.4 Hz,** and the library with the derived one | The test runs after the parameters and with them. The reduce refuses another set | New in the build: a test with changed parameters is refused by name | 6.4 |
| 14 | **D1 gives the parameters too small an error.** It draws whole matches again to get the error, but a match that is drawn two times counts once. On made numbers the error is 0.76 to 0.83 of the right size. An error with no value reads "ok". No parameter reads this error. The flag for too few matches reads it, and the owner reads that flag | Each draw counts as a match of its own, as D3 does it in its own function. An error with no value reads "not assessable" | `test_a_match_that_is_drawn_twice_counts_twice`, `test_an_estimate_whose_error_has_no_value_is_not_ok` | here |

The tests of 1 to 12 and of 14 stand in the trial.

**What defect 14 changes in the file of October:** nothing that ships. Of its 96 flags none turns to "flagged" with an error that is larger by 1/0.76. Three turn from "ok" to "not assessable": the two ends of the band and the length of a coherence piece, each for IDSSE.

**A limit that stays.** Two of ten Gradient Sports matches of the sample have extra time in which the library cannot say which goal a team defends. The rows there say `goal_end_unresolved`. That is a decision of the owner of 2026-12-13 and no defect.

### 6.6 The filter that finds the cutoff: a point for the owner

D1 finds the cutoff of the position filter with a filter of its own (`residual_analysis_cutoff`). That one uses the older design, which misses its frequency a little at a low frame rate. The filter that prepares the signals uses the exact design. `TODO.md` names this as part 2 of the row on the filter design: adopt the exact one "when the default flips, or sooner if D1 derives high cutoffs". It names a derived cutoff ">~1 Hz". D1 derived 1.49 Hz for the base and 1.55 Hz for Gradient Sports.

**How much it is, on four made signals for each rate:** the exact design finds a higher cutoff. The step is 9.5% to 10.1% at 10 Hz. It is 1.4% to 1.5% at 25 Hz and 1.0% to 1.1% at 30 Hz. SkillCorner has 10 Hz. On its real signals the size is not measured.

| | Form | Lines, net (measured in the trial) |
|---|---|---|
| 1 | **The exact design in D1, in this run.** `residual_analysis_cutoff` gets the keyword `prewarp`, with the default of today | Library +11, scripts +1, tests +15 |
| 2 | The old design stays, and so does that part of the row | 0 |

Form 1 is the gold standard: the parameters are made again now, and a later change would ask for another run. Part 1 of that row, the default for each filter of the library, changes speeds and models. It stays where it is, and this file does not touch it.

## 7. The studies that run again

### 7.1 D1, D3 and the numerics gate, with no threshold changed

**The rules that stood before the first run:**

- "Hypotheses and thresholds are pre-registered in `scripts/_coordination_thresholds.py` and referenced, never inlined".
- The module says of itself: "a change here is a pre-registration change, visible in the diff".
- "A failed hypothesis is a finding recorded in the ADR for the owner to rule on; nothing is auto-dropped."
- ADR-111 on D2: "D2's selections may move on re-run."

No sentence forbids a second run with the same thresholds, and one expects it. So the studies that stay run again, and **no threshold of a hypothesis changes.** The rules of sections 5, 6.1 and 6.2 change how a parameter is found. They are written in this file before the run. `OCCLUSION_MIN_MATCHES_PER_BIN` stays 5. The old results stay in the record beside the new ones, and each hypothesis has a line with both. In October D3 passed H1, H2 and H5, and failed H3, H4 and H7. H6 had no verdict.

| Study | Runs on | Core hours on the DGX |
|---|---|---|
| D1 | all 966 matches. The camera test on the 7 IDSSE matches | 12.3 |
| D3 | all 966. The stoppage study on IDSSE | 1.5 to 4.2 (the bars of today, and each bar at 0) |
| Numerics gate, each bar at 0 | all 966 | 9.2 |
| **Sum** | | **23 to 26** |
| D2, only if it stays | all 966 | 19.6 to about 51. The first number is with the bars of today. With the new bars more rows have a value, and that is not measured. The upper end is an estimate: the metrics of D3 take at most 2.6 times as long with each bar at 0 |
| **Sum with D2** | | **43 to 77** |

Each number is one timed match of each provider times the count of its matches.

**Five rulings of the owner stand from the first try of this work.** Each was given for the class, so this file does not ask them again.

| Date | The owner's words | What it means here |
|---|---|---|
| 2026-11-23 | "Fix after projection, this cycle (Recommended)" | A loss of Gradient Sports ids in that code. This tree has no such loss: 0 ids are missing after three matches are joined |
| 2026-11-25 | "Fully observed only, both legs (Recommended)" | Section 6.4 |
| 2026-11-25 | "Record it, never select it (Recommended)" | Defect 9, if D2 stays |
| 2026-11-25 | "Keep the stable hand-written rule (Recommended)" | The rule of `min_shift_s`. It is in `main` since 4.151.0 |
| 2026-11-25 | "Keep 5 (Recommended)" | The five matches of section 5.2 |

**What the hypotheses can rest on.** A half of two teams has a share below 0.6 in each of the 30 SkillCorner matches. So with the new bars the hypotheses still rest on the 14 halves of IDSSE, and seven matches do not tell teams apart. The report says so.

### 7.2 D2 goes for good, or stays: a point for the owner

**What D2 does.** It changes one parameter at a time and asks if a family of metrics then tells teams apart better. The best levels count only if all six gated hypotheses pass with them. If not, the derived values stand.

**What it has changed since it exists: nothing.** And on the numbers of October it can change nothing:

| | What the rule asks | What October had |
|---|---|---|
| H7: the stretch of the two teams alternates between two states | At least 50% of the rows have two states | 11 of 296 rows, 3.7%. With the levels of D2 it was 4.9% |
| H7 with the new bars | The same. It now rests on the 28 IDSSE rows alone | If all 11 rows stood in IDSSE, it would be 39% |
| H4: the area and the spread of a team swing faster in the first half than in the second | p below 0.01 for each of the two | p = 0.88 and 0.72. With the levels of D2 it was 0.96 and 0.74 |
| The cutoff, the gap and `vc_epsilon` | A better score by more than the noise | "no candidate cleared". The gap and `vc_epsilon` were compared with the wrong baseline (defect 8) |
| The length of a coherence piece | A better score than the baseline | The baseline has no value now (6.3), so there is no gain to measure, also where a shorter piece has a score. That is a safe answer, and a test holds it |

**This is no proof for the new run.** The input has changed, and a hypothesis can pass now that failed then. But at least two would have to turn, and both were far from their limit.

**What D2 still gives if it can adopt nothing.** To a user: nothing, because no value of the package comes from it. To the owner: one line for each parameter, "a better level was found" or not. The committed file keeps no score for a level that was not chosen, so it does not show how much a parameter matters.

| | Form | Lines, net | Core hours |
|---|---|---|---|
| 1 | **It goes for good.** Defects 7, 8 and 9 go with it. ADR-111 keeps what October found | Scripts −963: 917 for the file, 27 for a helper that only D2 reads, 19 for the step that applies its result. Tests −1,371 at most: three whole files with 1,186 lines, and seven tests with 185 lines that also check other things. The reference file −503 and its generator −66. `calibration.json` −1,167. All counted in the trial | 0 |
| 2 | It stays, with the three defects repaired | Scripts +5, tests +51 (measured in the trial) | 19.6 to about 51 |
| 3 | It stays, and its rule changes: a level counts if it makes no hypothesis fail that passes without it | As form 2, and about scripts +10, tests +15 (estimate) | 19.6 to about 51 |

**Form 1 is the gold standard.** A check that can change nothing is a cost with no value, and it reads as if the parameters were tuned. Each parameter keeps its ground: the rule of D1 that derives it, and D3, which tests the metrics with it.

- **What is lost with form 1.** Nobody tests if another filter, gap or tolerance tells teams apart better. If the owner wants that one day, it needs a rule that can say yes, and more matches with every player seen than seven.
- **Why form 3 is not the first one.** It changes a rule after its result is known. And with the new bars the teams are told apart on few rows.
- **What goes from the approved text with form 1:**
  - Section 8.4 as a whole and the lines on tier C in section 8.1. In section 8.5 the sentences on the difference between the score of D2 and that of D3, and the hash of D2 in `metrics.json`. Also the sentence "The D2-gate population dependence of H1–H7 is stated in `metrics.json` / `report.md`", because no gate is left. In D21 the part on the store of D2.
  - **Two decisions of the owner of 2026-09-26.** D5: "Three parameter tiers (A paper-fixed, B derived, C gated sensitivity)", of which two tiers stay. D14: "The sensitivity sweep runs as cached per-level corpus passes". The yes to form 1 takes them back.
  - In ADR-111 the "three owner-run construct-validity drivers", which are two then, and the sentence "No default changes without a D2 gate clearing on the corpus". The new sentence is: "A default changes when a rule of D1 gives a new value and the owner has read the results of D1 and D3."
  - ADR-113 and ADR-114, which become "superseded". ADR-114 has a rule that D3 needs too: a row that belongs to no team is left out of the score by team. D3 has that rule in its own code and keeps it, with its test.
  - In the C4 model the relation "calibrate_coordination / validate_*", which gets the name of the pipeline.

### 7.3 The two rows of `TODO.md`

| Part of the row "Derive the TF-58 coordination parameters again (D1)" | Where |
|---|---|
| (1) Run D1 again, with the tie values, the standard errors from the new seed, the stamps and `stage_seconds`. "Measure the stable sort's run time in the reduce" | Section 7.1. `stage_seconds` does not come back: the files hold no time, and ADR-111 gets the time of each stage (2.1). A stable sort of ten million made numbers takes 1.6 s, and the unstable one 1.0 s (measured). The reduce of three matches takes 74 s as a whole. The ledger of the job gives the time over all matches |
| (2) The 18 stamps of the derivation's hash in the three later files | 13 of them go with `calibration.json`. The other two files are new, and in one pipeline the stage contract holds the link |
| (3) The retired label `"full"` in `tests/scripts/test_corpus_registries.py` | The four coordination files leave that list: three are new and carry the label of the store, and `calibration.json` goes |
| (4) The StatsBomb 360 evidence, and the gate rows of the companion columns | The evidence: section 9. **The gate rows stay open** and come with the companions (point 9) |
| (5) One reading of `frame_rate` | Section 8 |

The row "Re-run the TF-58 artifacts that hold Gradient Sports matches" is done by the same run, and it goes. The row on D1 goes too, but for one sentence on the gate rows, if the owner says yes to point 9. With point 10, part 2 of the row "Butterworth exact pre-warp" goes, and part 1 stays.

### 7.4 Why each parameter can move

Passes a and b of D1 ran with the code of 20 states of the library, from the run of October to 4.168.0. The input was the same for each state: one match for each provider. All of it is measured.

| Quantity | Moved by the code, in | Moved by the input |
|---|---|---|
| filter cutoff | Gradient Sports: 4.159.0 | all three providers |
| `min_shift_s` | IDSSE and Gradient Sports: 4.129.0, and back in 4.151.0. Gradient Sports: 4.159.0 | SkillCorner, Gradient Sports |
| score of the possessions | SkillCorner: 4.155.0, 4.158.0, 4.164.0 | all three providers |
| band and segment | none | Gradient Sports |
| `vc_epsilon` | none | SkillCorner, Gradient Sports |

"Moved by the input" means: the oldest code on the input of today does not give the rows of October. Which release changed the input of which provider comes from the change log and is not measured: 4.158.0 and 4.159.0 for the frames, 4.160.0 for the actions. "None" is one match and no proof for the others.

## 8. One reading of the frame rate

**Today** eight functions read `frame_rate` in ten places of the code, each in its own way. The row of `TODO.md` names six of them. One tested reading exists: the ball contacts take the first valid rate, and with none they take the middle step of the times.

**The form.** One private function gives the rate of each game and period: the first valid rate, else one over the middle step of the times, else missing. Each reader calls it and keeps its own answer to "missing", with that answer in its docstring.

**What a user gets, for a table with more than one rate.** Nothing that works today stops here. No place gets a new refusal of two rates in one match: 0 of 33 matches of the sample have them.

| Place | Two matches, each with its own rate: today, then after | One match with two rates: today, then after |
|---|---|---|
| `smooth_frames`, `derive_velocities` | **Wrong and silent today:** the first rate for both. After: each match its own | The first rate of the table. After: the first of each period |
| `period_windows` | Its own rate, before and after | The first of the period, before and after |
| `possession_windows_from_frames` | Its own rate, before and after | The first row of the period. After: the first valid rate of the period |
| `subsample_frames` | Its own rate, before and after | The first of the period, before and after |
| `add_corner_gk` | Its own rate, before and after | The middle rate of the match. After: the first |
| the restart kicks | One match for each call | The first row. After: the first valid rate |
| `build_coordination_signals` (three places) | Refused by name, before and after | Refused by name, before and after |

**What a user gets for a table with no valid rate.**

| Place | Today | After |
|---|---|---|
| `smooth_frames`, `derive_velocities`, all rates missing | Refused by name | The times give the rate |
| the same, no column | 25.0 Hz, a guess | The times give the rate |
| the same, no rate and no step in the times (for example one frame) | 25.0 Hz with no column | **Refused by name. This call works today and stops after the change** |
| `build_coordination_signals`, all rates missing | Refused by name | The times give the rate |
| the same, the first row missing beside a valid rate | A rate of NaN. No test covers it | The valid rate |
| `period_windows`, possession windows, corner keeper, restart kicks | A missing value, or an error where the column is absent | The times give the rate |
| `subsample_frames` | All frames stay in, and it says nothing | The times give the rate. With no step it keeps all frames and warns |
| **Freeze frames** (StatsBomb 360), in each reader | `smooth_frames` and `derive_velocities` refuse them by name where the column is there, and take 25.0 Hz where it is absent. `subsample_frames` keeps all frames and says nothing. The other readers have no rate | **As today, but for two things.** With no column the two functions refuse them by name too. `subsample_frames` keeps all frames and warns. Their times are the times of events, some seconds apart, so they give no rate. The frames say it themselves (`speed_source` is `unavailable`), and the one reading looks there |

**The point for the owner.** On 2026-12-04 the owner answered "Yes" to this question: "a frame whose `frame_rate` is all missing. Answer yes for my recommendation (the two functions refuse with a clear error now; one rule for all six readers goes on the refit cycle's list), or name another form." So the refusal was the form for that release, and this cycle brings the one rule. The recommendation of that day listed "a 25 Hz guess" under "Not taken". The 25.0 Hz was no part of the question. It stands in the change log of 4.152.0: "an absent column still reads 25.0 Hz".

| | Form | Lines, net |
|---|---|---|
| 1 | **The times give the rate in each reader.** The frame schema asks for times, so the rate is known and no guess is needed | Library +46, tests +136, docs +1 (measured in the trial) |
| 2 | The one reading, but `smooth_frames` and `derive_velocities` keep the refusal and the 25.0 Hz | About +6 more in the library (estimate: the two old branches in one helper) |

**The lines of form 1 by place, net (measured):**

| Place | Lines |
|---|---|
| the one reading, with the freeze frames | +52 |
| `smooth_frames`, `derive_velocities`, and their shared window length | −8, −3, +5 |
| `period_windows` and `possession_windows_from_frames` | +7 |
| `subsample_frames` | +6 |
| `build_coordination_signals` | +1 |
| the ball contacts, which had the tested reading | −13 |
| the elastic sync | −1 |
| the corner keeper, the restart kicks | 0 |

Form 1 is the gold standard: a wrong rate gives wrong speeds with no error, and 25.0 Hz is wrong for SkillCorner (10 Hz). `docs/context/tracking-features.md` gets the rule. The bridge and two loaders write the column themselves and stay as they are.

## 9. The evidence for two metrics on StatsBomb 360

`add_xshot_occurrence` and `add_xcross_attempt` stand in the test data as "no support": no test shows that a player near the ball moves their value. The cause is the scene. The player whom the test moves is the keeper at a goal kick.

- **The form of this spec:** a scene of their own, in the way that `main` has for other metrics. A teammate stands 0.8 m from the ball at a shot. Moving that player changes xShot from 0.0503 to 0.0459 and xCross from 0.0886 to 0.0576 (measured). The version of the test data stays.
- **Why not the scene that exists.** With the pressed shot both metrics also "move", but the evidence is false. There is no value before the move and one after it. The test reads a missing value as 0.
- **So the test gets a repair too:** a value that appears is no move. None of the 22 other classes that show a move today changes, and all 261 cases of the audit pass (measured in the trial).
- **One more line of the audit changes.** With a value in the scene, taking a defender away now shows "differs by design" for both metrics, where it showed "no value".
- **Both metrics are named as exempt from a companion column** (owner, 2026-12-01: "Companions + 2 exemptions (Recommended)"): their model reads the whole frame, so no single region can be named.
- **The question to the owner.** The row of `TODO.md` names a ruling of 2026-11-22. No words of the owner are on record for it, so it cannot be quoted. This file asks for the form again.
- **The gate rows of the companion columns are not in this cycle, and the owner is asked for it** (point 9). The row of `TODO.md` holds them too. The companions are the next item after this cycle, by the owner's order of 2026-12-30. A gate row tests a column that does not exist before them. So one sentence stays in `TODO.md`: "The gate rows of the companion columns come with the companions."
- **Lines, net:** library +3, tests +29, generated page +10 −10 (measured in the trial).

## 10. The size, the commits, the release

| Group | In the trial, measured | D2 goes, counted | The move of the other two programs, estimate | Together, net |
|---|---|---|---|---|
| Library, written | +284 −127 | 0 | 0 | **+157** |
| Library, generated | +52 −1 (with the 50 entries) | 0 | the new values, in place | **+51** |
| Scripts | +962 −826 | −963 | about +560 −795 | **about −1,065** |
| Tests | +877 −1,006 | −1,437 at most, with the generator | about +100 −590 | **about −2,060** |
| Docs | +63 | about −5 | about +60 | **about +115** |
| Other generated files | +29 −73 (the reference file of D2, the 360 page) | −503 and −1,167 | the results of the run | |

- **If D2 stays** (point 2, form 2): scripts about −205, tests about −870.
- **Not in the table, because the trial does not hold them** (estimates):

| Part | Library | Scripts | Tests | Docs | Generated |
|---|---|---|---|---|---|
| Point 4, form 1, with the gap before the signals | +10 | +40 | +60 | +15 | 0 |
| Point 7, form 1, with the final parameters (defect 13) | 0 | +30 | +20 | 0 | about +100 |
| The page of 5.5 | 0 | +40 | +15 | +10 | about +900 |
| The lead in standard errors in the record (6.2) | 0 | +5 | +5 | 0 | 0 |
| The list of the 966 matches in `datasets.lock.json`, in commit 1 | 0 | 0 | +1 | 0 | +1,342 (counted in a dry run) |
| **Sum** | **+10** | **+115** | **+101** | **+25** | **about +2,340** |

- **Where the library lines go:** the bars +82, the frame rate +46, the filter of the cutoff +11, `rsi_switch_times` +8, docstrings +7, StatsBomb 360 +3.
- **Against the two questions of 2026-12-31.** Their sizes were estimates. These are the measured ones for the camera test and the bars together, net:

| Group | In the two questions | In the trial |
|---|---|---|
| Library, written | +45 to +65 | **+82** |
| Library, generated | about +55 | +51 |
| Scripts | −232, and +30 that stood in the page and not in the question | −133, and +70 for the page and the cameras of the small table above |
| Tests | −69 and +130 | +175, with the tests of section 6.2 and of defect 14, and +35 as above |
| Docs | about +60, and +10 that stood in the page and not in the question | +62, +10 for the table of 5.5, and the rest comes with the build |

- **The start of the estimate:** 1,160 script lines do work that the store, the jobs and the stage contract do now, and 50 have no caller. 315 of them stand in D2 and 97 in the numerics gate, so they are not counted again. The adapters of these studies in another clone have about 850 lines, 209 of them for D2. 81 tests with 1,090 lines name a part that goes, and 251 of these lines stand in the files of D2.
- **Commit 1:** the code, the tests, the documents. **Commit 2:** the results of the run, the generated parameters and the tests that read them. The results name the commit that made them, so they cannot be in it.
- **One release,** after both commits. `AGENTS.md` keeps its size limit.
- **The release papers get one step more:** the check of the package waits for the index that the installer reads. In the last release the first check read an old index.

### What changes for a user

| What | Today | After |
|---|---|---|
| `CoordinationParams()` and `for_provider()` | The values of October | New values. So `compute_team_coordination`, `build_coordination_signals`, the seven functions of the families and `possession_windows_from_frames` give other numbers for a user who passes no parameters. The change log names each parameter with its old and its new value, for each provider, and what moved it (section 7.4) |
| `CoordinationParams` | | A new field, `min_observed_fraction_by_construct` (point 3). `for_provider()` gives the bars of the provider (point 7) |
| `possession_gap_s` | 3.0 s | A new value only if the rule finds a limit (6.2) |
| `residual_analysis_cutoff` | The older filter design | The same, and a keyword `prewarp` for the exact one (6.6) |
| Rows of broadcast tracking | Missing below the bar of the family | Some metrics have a value there, and the source column says `partly_scored`, a new word of `COORD_SOURCE_VALUES`. The surrogate columns stay missing there |
| A family bar of 1.0 | The default, and nothing is below it | It does not switch an entry off. `{}` does |
| `rsi_switch_times` | Rows for each half | No row for a half below its bar. For broadcast tracking the table is empty |
| `smooth_frames`, `derive_velocities` | One rate for the whole table | One for each period. A period with no rate and no step in its times is refused by name |
| `subsample_frames` | Silent with no rate | Reads the times, else it warns. For freeze frames it warns |
| A frames table with a missing or absent rate in the other readers | See section 8 | See section 8 |
| `metrics.json` | A tenth of the share is named by its upper edge | By its lower edge |
| The results in `docs/research/tf58_team_coordination/` | The run of October | The new run. The old numbers stay in the history of the file and in the report. `calibration.json` goes, and ADR-111 keeps what it found |

## 11. The meeting with the second id cycle

It makes `coordination` strict on ids and lands first. This text is for the tree after it, and the build starts from there.

I compared its build of 2026-12-31 with the trial of this file, both against 586a7a02, in the library, the scripts, the tests and the documents. It changes 214 files, adds four and takes two away. This one changes or adds 64. Both change 13: `_columns.py`, `_compute.py`, `_series.py`, `_signals.py` and `_windows.py` of `coordination`, `corners/_keeper.py`, five test files and two pages of `docs/context`. One of the five test files goes with D2. A merge of the two in scratch joins 12 of the 13 with no conflict. The one conflict is in `tests/coordination/_fixtures.py`, whose synthetic match moves to the scripts here. That build is not merged yet, so the files are read again before the build of this file starts.

## 12. The tests

- **Red first, for each repair.** The trial has a test for each repair that it holds, and each was seen red for its reason. The new gap rule, the order of the stages, the camera of each provider and the page of 5.5 are not in the trial. Their tests come with the build, red first too. The trial still has one camera with the fixed rate of 62.15%. That constant goes with the build of form 1 of point 7. The drafts of ADR-111 and ADR-156 have the rule of 6.4.
- **The rule of the bars** was compared with the frozen script of the run on 1,500 made constructs: 0 differences in the bar, the cause and the numbers.
- **The trial at its end:** ruff clean, pyright 0 errors, and the changed test files pass on pandas 2 and pandas 3. The parity test and the slow cases of the StatsBomb 360 audit ran on pandas 2 alone (annex B).
- **In the build:** the changed test files by path on both pandas, the guards once, and the five audits on the change. The full CI runs on a throwaway branch before the question on the commit.
- **The reference file of D2** and its generator go with D2.

## 13. Sources

| What | Where it comes from |
|---|---|
| The rows and the bars of section 5 | One run on the seven public matches, and counts of stored rows of 30 SkillCorner and 10 Gradient Sports matches. The rule was frozen and read before the run |
| The made numbers of 6.1 | Three scripts with made matches |
| The lengths of the runs in 6.3 | 41 matches of the standing sample, read once |
| The rows with a value today, and in October | The same count on 47 matches of the standing sample |
| The hours of section 7.1 | One timed match of each provider on the DGX |
| The numbers of 7.2 | `metrics.json` and `calibration.json` of October |
| The table of 7.4 | 20 code states on one staged match of each provider |
| The rulings of section 7.1 | The spec of that first try, in another clone, with the date of each |
| The lines | `git diff --numstat` of the trial against 586a7a02, and a count of the syntax tree for D2. The trial still holds D2, with its repairs |
| The October numbers | The committed files in `docs/research/tf58_team_coordination/` |
| The quotes of the approved text | `docs/superpowers/specs/2026-09-26-tf58-team-coordination-design.md`, sections 8.2, 8.4 and 8.5, and ADR-111 |

## Annex A. The 50 bars below 1.0

They come from the one run, with a filter of 0.4 Hz and the camera of 62.15%. The recommended form 1 of point 7 probably has a narrower camera, so fewer entries are to be expected (5.3). The new run of D1 derives them again by the same rule, with the final parameters and the camera of each provider. A range shows the bars with one match out, where they differ. The highest one counts.

| Family | Pair | Signal, axis | Metric and bar (the bars with one match out, where they differ) |
|---|---|---|---|
| relative phase | both teams | `centroid_x`, x | `rp_circ_sd_deg` 0.6 (0.3 to 0.6) |
| relative phase | both teams | `centroid_y`, y | `rp_circ_sd_deg` 0.5‡ (0.3 to 0.5) |
| relative phase | both teams | `stretch_index`, scalar | `rp_mean_deg` 0.6‡ (0.1 to 0.6) |
| relative phase | both teams | `stretch_x`, x | `rp_circ_sd_deg` 0.9 |
| relative phase | both teams | `stretch_y`, y | `rp_circ_sd_deg` 0.9 (0.5 to 0.9), `rp_hist_bin_p000` 0.7, `rp_pct_near_in_phase` 0.6, `rp_resultant_length` 0.8 (0.5 to 0.8) |
| relative phase | both teams | `team_width`, y | `rp_circ_sd_deg` 0.5 (0.1 to 0.5), `rp_hist_bin_p000` 0.7, `rp_hist_bin_p090` 0.9 (0.8 to 0.9), `rp_hist_bin_p120` 0.8†, `rp_hist_bin_p150` 0.8‡, `rp_mean_deg` 0.1 (0.0 to 0.1), `rp_pct_near_in_phase` 0.6 (0.5 to 0.6), `rp_resultant_length` 0.6 (0.3 to 0.6) |
| relative phase | two signals of one team | `stretch_x`, x | `rp_circ_sd_deg` 0.9 |
| relative phase | two signals of one team | `team_length / compactness_x`, x | `rp_mean_deg` 0.7 (0.2 to 0.7) |
| relative stretch | stretch of both teams | `stretch`, x | `rsi_mean_m` 0.3, `rsi_switch_rate_per_min` 0.9† |
| relative stretch | stretch of both teams | `stretch`, y | `rsi_fraction_positive` 0.4† (0.3 to 0.4), `rsi_mean_m` 0.1 (0.0 to 0.1) |
| vector coding | a line against its team | `defensive_line_x / centroid_x`, x | `vc_angle_variability_deg` 0.6 (0.5 to 0.6) |
| vector coding | both teams | `centroid_x`, x | `vc_angle_variability_deg` 0.6 (0.5 to 0.6), `vc_mean_angle_deg` 0.9 (0.8 to 0.9), `vc_pct_a_phase` 0.9 (0.6 to 0.9) |
| vector coding | both teams | `centroid_y`, y | `vc_angle_variability_deg` 0.8 (0.5 to 0.8), `vc_mean_angle_deg` 0.1 (0.0 to 0.1), `vc_pct_in_phase` 0.9 (0.7 to 0.9) |
| vector coding | both teams | `convex_hull_area`, scalar | `vc_mean_angle_deg` 0.4 (0.2 to 0.4) |
| vector coding | both teams | `spread`, scalar | `vc_mean_angle_deg` 0.6 (0.5 to 0.6), `vc_pct_in_phase` 0.7‡ (0.6 to 0.7) |
| vector coding | both teams | `stretch_index`, scalar | `vc_angle_variability_deg` 0.8 (0.5 to 0.8), `vc_mean_angle_deg` 0.6 (0.5 to 0.6) |
| vector coding | both teams | `stretch_x`, x | `vc_angle_variability_deg` 0.8 (0.6 to 0.8), `vc_mean_angle_deg` 0.5 |
| vector coding | both teams | `stretch_y`, y | `vc_angle_variability_deg` 0.5 (0.3 to 0.5), `vc_mean_angle_deg` 0.4 (0.1 to 0.4), `vc_pct_in_phase` 0.4‡ (0.3 to 0.4) |
| vector coding | both teams | `team_length`, x | `vc_angle_variability_deg` 0.7‡ (0.6 to 0.7) |
| vector coding | both teams | `team_width`, y | `vc_angle_variability_deg` 0.5 (0.4 to 0.5), `vc_mean_angle_deg` 0.4 (0.0 to 0.4), `vc_pct_a_phase` 0.5‡ (0.4 to 0.5), `vc_pct_anti_phase` 0.6‡ (0.5 to 0.6), `vc_pct_in_phase` 0.5 |
| vector coding | two signals of one team | `centroid_x / defensive_line_x`, x | `vc_angle_variability_deg` 0.7 (0.6 to 0.7), `vc_mean_angle_deg` 0.9 (0.8 to 0.9) |
| vector coding | two signals of one team | `stretch_x`, x | `vc_angle_variability_deg` 0.8 (0.6 to 0.8), `vc_mean_angle_deg` 0.5 |
| vector coding | two signals of one team | `team_length / compactness_x`, x | `vc_mean_angle_deg` 0.8 (0.6 to 0.8) |

The names of the metrics stand without `coord_`. † marks the three bars that rest on a tenth with fewer than 20 judged rows (section 5.3). ‡ marks the eight entries with a higher bar that fails the test of a match (section 5.2).

## Annex B. The tests of the trial

| Tests | pandas | Passed | Skipped | Failed | After the repairs of rounds 2 and 3 |
|---|---|---|---|---|---|
| the rule of the bars, D1, the numerics gate | 2 | 147 | 0 | 0 | yes |
| D2 | 2 | 147 | 0 | 0 | no |
| the gate of the bar in the library | 2 | 81 | 0 | 0 | no |
| D3 and the contracts of the scripts | 2 | 376 | 41 | 0 | yes |
| the frame rate and the preprocessing | 2 | 94 | 0 | 0 | no |
| the StatsBomb 360 classes | 2 | 98 | 0 | 0 | no |
| the StatsBomb 360 audit, all cases, the slow ones too | 2 | 261 | 0 | 0 | no |
| the readers of the frame rate | 2 | 1,703 | 0 | 0 | no |
| the compute contract, the join of the workers | 2 | 158 | 0 | 0 | yes |
| the parity test of the numerics gate | 2 | 1 | 0 | 0 | round 2 alone |
| the files with the repairs of round 1 | 2 | 194 | 0 | 0 | no |
| the files that read a line of those repairs | 2 | 273 | 1 | 0 | no |
| the files with the repairs of round 1 | 3 | 194 | 0 | 0 | no |
| the files that read a line of those repairs | 3 | 273 | 1 | 0 | no |
| the changed files, first half | 3 | 292 | 0 | 0 | no |
| the changed files, second half | 3 | 193 | 0 | 0 | yes |
| the changed contract files | 3 | 145 | 0 | 0 | yes |

- A file can stand in more than one row, so the rows have no sum.
- The 41 skipped cases read result folders of other drivers, which the scratch copy does not hold. The one other skip is a case that `main` skips too: a numpy integer column cannot hold a missing value.
- The repairs of round 2 changed three scripts and two test files. Those of round 3 changed one number in D1 with its comment, one test, and the draft of ADR-111. Each row with "yes" ran after both. The parity test does not read that number. A row with "no" ran before them. Where it holds a test file that reads one of them by name, that file ran again in a row with "yes". The two test files of D2 alone did not run again. They reach the three scripts through the file of the limits, which got one new number, and through two names of the rule that did not change. The parity test took 319 s beside other runs, and 328 s alone in an earlier round.
- Type check: 0 errors. Lint and format: clean at the scope of the CI.
