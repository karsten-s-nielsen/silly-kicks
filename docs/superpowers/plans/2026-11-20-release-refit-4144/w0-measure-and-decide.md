# W0: Before-measures, owner data decisions, the dataset list, the ledger's test column

Master plan: `../2026-11-20-release-refit-4144-plan.md` (its Global Constraints apply). Spec sections 4, 5.8b, 5.10, 9 (N4), 10, 13.

W0 writes no product code. Its scripts live under `D:\Temp\xshot187\refit144\w0\` (local) and `~/refit144/w0/` (DGX), never in the repository. Each measurement keeps its script, its raw output and the sha256 of both.

### Task 0.1: Set-up and the progress ledger

**Files:**
- Create: `.superpowers/sdd/2026-11-20-release-refit-4144-plan/progress.md` (git-ignored)

- [ ] **Step 1:** Check the branch and the base. Run `git rev-parse --abbrev-ref HEAD` and `git merge-base HEAD main`. Expected: `feat/release-refit-4144` and `6eee84ce...`. Run `git status --short`. Expected: only the spec, the ledger and the plan files are untracked.
- [ ] **Step 2:** Write the ledger's first line: `# SDD ledger — plan: docs/superpowers/plans/2026-11-20-release-refit-4144-plan.md`. Add the spec hash `0d65647e...` and the ledger hash.
- [ ] **Step 3:** On the DGX, check the clean clones: `git -C ~/refit144/sk status --porcelain` and `git -C ~/refit144/corners-sk status --porcelain` give no output. They hold `8d96d36c` and `d6bb375b` (the old branch, read only, for the before-measures).

### Task 0.2: Before-measures (N4; the audit's OPEN list)

Each item runs the OLD code on the input that the new code will see, with no profiler for the wall time and with cProfile for the shares, 3 repeats where a pair is timed. The results go into the audit's section 12 and into the plan of the task that changes the code.

| Item | Old code | Input | Command shape | Bar / use |
|---|---|---|---|---|
| H7 share | `main` `6eee84ce` | one tc3 GS unit and one SC unit of the stage of record (`~/refit144/stage-8d96d36/tc3`) | ghost_gk extract of one unit, `--workers 1`, cProfile; tottime of the per-frame loop (`_ghost_gk.py:1038-1129`) over the unit's extract time | above 30 % of extract: the vectorization (W4 Task 4.1) states its gain from this number |
| M1, L1, L2 | `d6bb375b` (the old branch's `_action_time.py`) | 3 staged matches (SC, idsse, GS) | `sync_action_times` on each, cProfile; tottime of Rule 1, Rule 2's ball-frame build, the `restart_gaps` loop, the per-row `.at` loop | any loop above 5 % of the function time is named in W1's task text; all are fixed anyway |
| M3 | `main` | one receiver extract unit of tc3 | `train_receiver_model` extract unit, cProfile; tottime of `scripts/_receiver_validation.py:95` and `scripts/train_receiver_model.py:166` | the gain claim of W4 Task 4.8 |
| H9 | `main` | `train_win_probability` fit on sb_open | code analysis of the fit, then a cProfile of one fit | whether a split is possible with a bitwise oracle (W4 Task 4.9) |
| F3 footprint, corner corpus | `8d96d36c` | the 909 SC refs of `~/refit144/stage-8d96d36/corners/cache` | `detect_ball_contacts` with the default and with `contact_max_z_m = inf` per match, as `~/refit144/prof/f3_sc.py` does for the 118 staged matches; K disjoint workers | the count goes into spec 5.10's measured statement before the corner refit (O28); it is reported to C |
| SkillCorner detected share over the xShot and xCross training rows (O41; C R4144-SPEC-26) | `8d96d36c` (the row filter `training_frame_mask` equals `6eee84ce`'s) | the 118 SC matches of the stage of record | `~/refit144/w0/sc_rows_census.py`: the rows of `prepare_xshot_training_data` and `prepare_xcross_training_data` as the trainers call them, the share with `visibility` True by role, 12 workers. Done 2026-11-21: xShot 687,160 rows, keeper 0.653; xCross 396,037 rows, keeper 0.602 (spec 5.10). The first census of the shot and cross windows (`sc_census.py`) is kept as a record; it is not the training population | went to the owner before W5 Task 5.6b's code (O41) |
| GS staging (N4 of Finding G) | `main` | one GS match | done: 128.2 s wall (audit 8b). The after-measure is in W5 Task 5.7 | — |

- [ ] **Step 1:** Write each script under `~/refit144/w0/` (DGX). Each script reads only; each writes its `.out` beside it.
- [ ] **Step 2:** Run them with K disjoint workers where they walk a corpus (the F3 corner footprint: 909 matches). Never a serial corpus run.
- [ ] **Step 3:** Record each result (number, script sha256, output sha256) in the progress ledger and in the audit, section 12.

### Task 0.3: The owner's data decisions (P2) and the dataset list (P2a)

Spec section 10 and 13: each entry point that needs raw pining content goes to the owner before its dataset is built; the corner dataset's `gi_events` too.

**Files:**
- Create: `D:\Development\_reviews\2026-11-20-release-refit-4144-p2-datasets-author.md`

- [ ] **Step 1:** Generate the table from the inventory (`D:\Temp\xshot187\refit144\speed\inventory.json`), one row per moved entry point (88): the entry point; what it reads today (pining raw files, the raw provider cache, a stage dir, public data); the staged Hub dataset that would hold that input (an existing one by name, with its revision, or a new one); whether that dataset holds raw provider content (a P2 question) or only derived tables; the recommendation.
- [ ] **Step 1b:** Add the fixture column (W6 Task 6.4): for each entry point, the fixture its pipeline test reads: a committed dataset of `tests/datasets/` that holds its input types, or a slim fixture made by a committed generator from a staged dataset under the redistribution policy (ADR-116; the reversibility test).
- [ ] **Step 2:** Group the rows by the dataset they need. Expected: most rows read the new stage datasets (`xshot187`, `tc3`, `xcross_probe`) or the corner dataset; the 6 open-data rows read public data; the rows that need raw provider files are listed with the files they read.
- [ ] **Step 3:** Ask the owner per dataset group, not per row: one question per new dataset kind, with the recommendation (a derived table where the entry point's reads allow it; the raw file only where it does not). For the corner dataset: `gi_events` of 895 matches as a derived table or as the provider event file. A second question: the slim fixtures that the fixture column names (which generator, from which staged dataset, committed under ADR-116), per group.
- [ ] **Step 4:** Record each ruling in the audit, section 0, as O42 onward, with the owner's words, and in the P2 file. Each new private Hub repository keeps its own owner gate at its first upload (W8).

Status at plan r11: done 2026-11-21. The P2 file holds the 47 pining rows (44 after three public-data corrections). The owner ruled O52 (converted tables where the reads allow; raw provider files only for the 16 raw readers, P2 rows 1-3, 7, 23, 29, 38-47; each dataset keeps each entry point's current corpus) and O53 (the corner `gi_events` as a derived table). At plan r12 the owner ruled O56 (C R4144-SPEC-36): the 19 tracking-corpus entry points read a new private dataset `tracking_corpus` of the whole converted tracking corpus (966 matches: GS 64, idsse 7, SkillCorner 895), with the SkillCorner conversion report as a table. W6 Task 6.9 builds the four new datasets. At plan r13 the owner ruled O57 (A SPEC-A-28: the cycle's storage in the `karstenskyt` namespace, limit 1 TB; the two superseded stage generations there deleted behind their own gate; W8 Task 8.4 Step 1a) and O58 (P2 row 25, `train_gk_retention.py`, read the Databricks marts; it is re-sourced from `tracking_corpus`, W6 Task 6.10). At plan r14 the owner ruled O59 (C R4144-SPEC-40): `karstenskyt/hf-refit-xshot187` is the calibration unit's input and stays; five repositories are deleted. At plan r15 the owner ruled O60 (A SPEC-A-30, B RF4-SPEC-30, C R4144-SPEC-41): the five deletes stand, told that each is a locked input of an old-cycle run; the check protects the cycle's pinned inputs by name. At plan r17 the owner ruled O61 (the scope of R3): every live reference to the retired `xshot17` / `xshot115` datasets moves to `xshot187`; records stay as written (W6 Task 6.9b). At plan r18 the owner ruled O62 (C R4144-SPEC-42): the manifest's `dataset` fields and the two dataset-record entries are the training record of the committed weights, so they move in commit 3 with the refit models; every other live reference moves in commit 1. At plan r19 (round 23) the move counts eight manifest entries, not six (the owner was told the corrected count), the fields are set before `verify`, and the adoption release of the corpus-widening design (the bundled pin, its gates and the gates on the two entries) is in commit 3.

### Task 0.4: The ledger's "New test" column

**Files:**
- Modify: `D:\Temp\xshot187\refit144\ledger2.py` (a `TESTS` mapping and a check)
- Modify: `docs/superpowers/specs/2026-11-20-release-refit-4144-requirements-ledger.md` (regenerated)

Status at plan r20: done (`ledger2.py`; 1,844 rows, 0 blank). Every ruling, bar and scope row (`HAND`, `HAND_O`: 288 rows, that is 233 rulings, 46 bars and 9 scope rows; the C-register rulings R109-R159 map to O1-O51, R160 is the owner's start decision, R161-R171 map to O52-O62) was read by hand by the author on 2026-11-21; each names its test, a W8 check, or a reason, and the generator exits non-zero on a ruling, bar or scope row that is not in the hand list. The code findings of the old cycle (the IMPL, C3C, ATR-C2/C3, C1-IMPL, XS187-C1 families and C's code findings: 68 rows, 48 of them pinned by a named test, the other 20 resolved in a record's text) were read by hand too (`D:/Temp/xshot187/refit144/hand_findings.py`, `HAND_F`), each naming the test that pins its resolved form; every other finding is a finding on a record's text or process, resolved in that record, and says so. The spec rows carry their test by stated rules (`ATR_SEC`), with the precedence marks of spec section 4. At execution, each task's ledger line names the exact test node ids that meet its rows; a row whose test the task did not write is a defect of that task.

- [ ] **Step 1:** After W1-W7 are written, give each ledger row its task and test from the task that meets it:
  - a row of kind "old test": the new test that replaces it (same behaviour), or the O35 run result class when the plan keeps no replacement (a test that names a symbol of the old code);
  - a row of kind "spec requirement", "ADR", "bar", "scope": the test of the task that implements it;
  - a row of kind "finding": the test that pins the resolved form of the finding;
  - a "RECORD" or "ENDED" row: no test, with its mark as the reason;
  - a ruling row: the test of the section it maps to, or "no test: a process ruling" with the reason.
- [ ] **Step 2:** Add a check to the generator: every row has a test id or a stated reason; the generator exits non-zero otherwise.
- [ ] **Step 3:** Run the generator. Expected: `rows=1757` (or more, if C's directive grows: each new row is classed before the run passes), 0 rows without a test or reason, 0 unreviewed sweep rows. Copy the ledger into the repo.
