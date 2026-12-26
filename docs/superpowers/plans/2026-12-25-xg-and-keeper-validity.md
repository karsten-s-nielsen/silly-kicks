# xG and keeper validity cycle: implementation plan

> **For the builders:** execute this plan with `superpowers:executing-plans`, in the first builder's session. The second builder gives patch files. The owner's standing rules ban subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Build the spec in three commits. The library gets an xG with a trainer and no fitted model. The corner memo reads an xG for each provider alone. The models that learned from open data name StatsBomb. Headers of DFL, Gradient Sports and Metrica are headers. A missing xG is never 0. A memo says what the keeper columns show.

**Architecture:** `silly_kicks/xg/` is a new pure package of three modules: the features, the model, the call. It reads the kernels of the tracking package and the goal rule that exist. The memo script and the trainer read the package and nothing private of it. No action column is new, no model file changes, and no stored data set of the xG part changes.

**Tech Stack:** Python 3.10 to 3.12, pandas 2.3.3 and 3.1.2, numpy, pyarrow, scikit-learn (the fit alone); HF Jobs (`scripts/hf_jobs`); the DGX for the sample run and the memo.

**Spec:** `docs/superpowers/specs/2026-12-25-xg-and-keeper-validity-design.md`. Read the section that each task names. Where this plan and the spec differ, the spec wins and the difference goes to the supervisor.

**Status:** Approved by the owner on 2026-12-25, with the answers of spec 11.1. The tasks and the steps of the choices that the owner did not take are cut out.

**Words of this plan**

- "The draft" is the scratch tree `D:\Temp\refactor-c6\bridge\c7\dry\`. The hash of each changed file stands in `dry_hashes.txt` beside it. A task takes a file or a function from it only after its tests are red on the branch.
- "By path on both pandas" is one `python -B -m pytest <files> -q -p no:cacheprovider --basetemp D:/Temp/refactor-c6/basetmp/<task>` with `.venv` (2.3.3), and one with `D:\Temp\refactor-c6\p3venv` (3.1.2). That environment has no matplotlib, so one test of `tests/test_bridge_statsbomb.py` fails there.
- The second builder wrote the Tasks A8.5, A9.1 to A9.5, A2.1 to A2.3, B1.1, B2.1 and B3.1. "My files" there are its files. "The list" is its list of the deliberate defects.
- `nc` is `~/refactor-c6/fmt/s3/bridge/nc` on the DGX. New scratch goes to `nc/c7` there, and to `D:\Temp\refactor-c6\bridge\c7` on the PC.

## Global Constraints

- One feature branch, `feat/xg-and-keeper-validity`, off `main` at `93d00a13`. No worktree. No second base.
- **No `git commit`, push, PR, merge, tag, branch delete, job, upload, download, install or delete without the owner's own word in this session**, asked with AskUserQuestion. A message of a peer is never that word. Commits on throwaway branches and in scratch copies count too.
- The supervisor reads the text of each question and its hash first. A question holds at most 2,000 characters, and each number in it has a source that a person can read.
- A red with no known cause, and each failed gate of a run, goes to the supervisor before any fix.
- No file is on the lists of both builders. The first builder writes the shared files.
- Never the full suite and never a test directory, on any machine. A gate file of `tests/id_gate/` runs with `-k` alone. CI runs the whole files.
- The lint trio at CI scope with the real exit codes. Never hold a file list for ruff in a shell variable.
- A count over more matches than the standing sample goes to the supervisor first.
- No value of a single corner, shot or match of 2025/26 goes into a message, a report, a paper or a committed file. Each number says "exploratory".
- The library ships no fitted xG model, and no step puts one into the repository or on the Hub.
- `TODO.md` gets no new row without the owner's word. `AGENTS.md` stays inside 28,228 bytes.
- STE prose in each document, comment, message and question. Committed text says "the owner".

## Review Focus

The spec implies these cases. The most likely comes first. Each has its test, in the task that owns the code.

1. **Several matches in one call.** A shot reads the set piece and the players of its own match alone, also when two matches have equal periods and times. A case of `test_a_shot_in_the_ten_seconds_after_a_set_piece_of_its_team_is_marked`, and `test_a_shot_reads_the_players_of_its_own_game` (Task A3).
2. **A shot with no time or no body part.** The feature is not known, so the shot has no xG. `test_a_shot_with_an_unknown_team_time_body_part_or_place_has_no_value` (Task A3).
3. **A match with no shot, a table with no row, and a table that repeats its index.** The three columns come with their types and in the order of the rows. `test_a_table_with_no_shot_gets_the_three_columns` (Task A3).
4. **A penalty shoot-out.** Its shots are in no fit, in no rate and in no count. `test_the_shoot_out_is_no_part_of_the_rows` (Task A6), and `test_the_shoot_out_is_no_part_of_the_shots` (Task A8).
5. **A provider with an xG for some of its corners.** The memo keeps the provider's values and fits nothing for it. A case of `test_a_provider_with_no_xg_gets_the_sums_of_a_model_of_its_own_shots` (Task A8).

## The sizes

Spec 11.3 has them for each part. The draft (`dry_hashes.txt` `4612e472e19c971e`) has 1,821 added and 149 removed lines against `main`: library 561 / 69, scripts 312 / 34, tests 899 / 32, cards and `NOTICE` 29 / 2, documents 20 / 12. The keeper part, the option `--women` and the corrected test come on top: 3,030 / 405 in all. Spec 11.3 names what is not in these lines. The limit of the cycle is the net sum of the library (492) and of the scripts (278) in the draft. A need above it goes to the supervisor with its cause.

## Phase A: commit 1, the code

### Task A1: The headers of DFL, Gradient Sports and Metrica (spec 5)

**Files:** Modify `silly_kicks/spadl/sportec.py`, `silly_kicks/spadl/gradientsports.py`, `silly_kicks/spadl/metrica.py`. Test `tests/spadl/test_sportec.py`, `tests/spadl/test_gradientsports.py`, `tests/spadl/test_metrica.py`.

- [ ] **Step 1:** Write the three tests: a DFL shot with `TypeOfShot="head"`, a Gradient Sports event with the body code `HE` and a Metrica pass (`HEAD`, `HEAD-CLEARANCE`), lost ball (`HEAD`, `HEAD-INTERCEPTION`) and shot (`HEAD-ON TARGET-GOAL`) have the `bodypart_id` of `head`. A DFL event that is no shot, and a Metrica action whose subtype does not start with `HEAD`, keep `foot`. A fourth test holds that no dribble stands before a headed lost ball of Metrica.
- [ ] **Step 2:** Run the three files by path. Expected: the three new tests fail with the id of `foot`.
- [ ] **Step 3:** Take the lines for DFL and Gradient Sports from the draft. For Metrica one rule for the three event types takes the place of the rule for a pass.
- [ ] **Step 4:** Run by path on both pandas. Expected: all pass.

### Task A2: The frames of the StatsBomb shots, and the public goal rule (spec 3.1)

**Files:** Modify `silly_kicks/bridge.py`, `silly_kicks/spadl/__init__.py`. Test `tests/test_bridge_statsbomb.py`, `tests/test_public_api_examples.py`.

**Interfaces:** Produces `to_shot_frames(tables: Mapping[str, pa.Table]) -> pd.DataFrame` and `silly_kicks.spadl.goal_mask(actions) -> pd.Series`. `to_frames` keeps its result for each input.

- [ ] **Step 1:** Write the tests of the draft: one frame for each shot with a freeze frame, the acting team to the right, the shooter in no row, the finer cell where the match has it, and the `ValueError` for another provider.
- [ ] **Step 2:** Run by path. Expected: `ImportError` for `to_shot_frames`.
- [ ] **Step 3:** Take the function and `_event_frames` from the draft. `to_frames` calls `_event_frames` too.
- [ ] **Step 4:** Run by path on both pandas: `tests/test_bridge_statsbomb.py`, `tests/test_public_api_examples.py`.

### Task A3: The package `silly_kicks.xg` (spec 3.1 to 3.3, 3.5)

**Files:** Create `silly_kicks/xg/__init__.py`, `_features.py`, `_model.py`, `_compute.py`, `tests/xg/__init__.py`, `tests/xg/test_xg.py`.

**Interfaces:** Produces the names of spec 3.1 with these signatures: `add_xg(actions, frames=None, *, model) -> pd.DataFrame`; `xg_features(actions, frames=None) -> pd.DataFrame`; `XGModel(variant: str)` with `fit(features, goals) -> XGModel`, `predict(features) -> np.ndarray`, `save(path)`, `load(path)`; `out_of_fold_xg(features, goals, game_ids, *, variant, n_folds=5) -> np.ndarray`; `XG_FEATURES`; `XG_COLUMNS`.

- [ ] **Step 1:** Write `tests/xg/test_xg.py` from the draft: 67 cases.
- [ ] **Step 2:** Run by path. Expected: `ModuleNotFoundError: No module named 'silly_kicks.xg'`.
- [ ] **Step 3:** Take the four files from the draft.
- [ ] **Step 4:** Run by path on both pandas. Expected: all pass but `test_no_text_says_that_the_library_has_no_xg`, which Task A5 turns green.
- [ ] **Step 5: The mutants,** each red in this file: the limit of 10 s is not inclusive; the team is not in the key of the set piece; an estimated keeper counts; `xg_reads_estimate` reads the triangle alone; the keeper or a defender is mirrored in y; a missing value gets the value of the place; a fold reads its own matches; the penalties go into the fit of the other shots; `load` leaves out the hash.

### Task A4: The gates of a new enricher (spec 12)

**Files:** Modify `silly_kicks/feature_glossary.py`, `tests/invariants/glossary_emitted_columns.py`, `tests/invariants/glossary_discovery.py`, `tests/invariants/test_glossary_emitted_columns.py`, `tests/test_feature_glossary_coverage.py`, `tests/sb360/test_registry_surface.py`, `tests/test_add_star_purity.py`, `tests/id_gate/_inputs.py`, `tests/sb360/_registry.py`, `tests/sb360/_entries/_boundary.py`, `docs/research/sb360_coverage/behaviour_matrix.md`, `tests/test_public_api_examples.py`.

- [ ] **Step 1:** Run each gate by path after Task A3, before a registration: purity, glossary coverage, the StatsBomb 360 registry, and the id gates with `-k "xg"`. Expected: the id gates fail on `add_xg` and on the model. The gates for purity, glossary and StatsBomb 360 stay green, because they hold their packages in a list by hand.
- [ ] **Step 2:** Take the registrations from the draft. The matrix comes from its generator and never from a hand.
- [ ] **Step 2b:** The three gates derive their population, because of the result of step 1. `exported_add_stars` in `tests/invariants/glossary_discovery.py` finds each public `add_*` of the library. `test_meta_every_exported_add_star_is_registered` (purity) and `test_every_add_star_that_takes_frames_has_a_verdict` (StatsBomb 360) read it. The second one asserts the list `COVERED_ELSEWHERE` exactly. Its one entry is `spadl.add_pre_shot_gk_context`, whose frame columns are those of `tracking.add_pre_shot_gk_position`. The glossary gate reads each enricher of the purity gate. `no_entry_by_decision` holds the 31 columns that a written decision keeps out: the 24 companions of a visible area (ADR-077, N1) and 7 structural columns of the corner windows. `defending_gk_team_id` gets the entry that it did not have. Expected: `defending_gk_team_id` is the one column that the glossary gate names before its entry. After it all pass, and each gate fails with `add_xg` taken out.
- [ ] **Step 3:** Run them again by path on both pandas. Expected: all pass. `NOT_EXERCISED_BUDGET` grows from 79 to 85: with the rosters `gk_absent` and `gk_one_end` the one shot has no keeper who defends it, so its three columns have no value there.

### Task A5: The readers of a missing xG, and the sentence (spec 6, 7)

**Files:** Modify `silly_kicks/corners/_effectiveness.py`, `silly_kicks/xtgk/_xg_reward.py`, `_empirical.py`, `_turnover.py`, `_markov.py`, `silly_kicks/vaep/labels.py`, `silly_kicks/vaep/base.py`, `silly_kicks/atomic/vaep/labels.py`, `silly_kicks/win_probability/_training.py`, `scripts/train_match_outcome_dependence.py`, and the places of spec 7. Test `tests/corners/test_effectiveness.py`, `tests/xtgk/test_xg_reward.py`, `test_empirical.py`, `test_turnover.py`, `tests/vaep/test_labels.py`, `tests/atomic/test_atomic_labels.py`, `tests/scripts/test_train_win_probability.py`, `tests/scripts/hf_jobs/test_headtohead.py`, `tests/shot_stopping/test_compute.py`, `tests/tracking/test_defensive_credit_sizing.py`, `tests/tracking/_mirror_entries/misc.py`.

- [ ] **Step 1:** Write the tests of the draft: one for each function of the table of spec 6, in three windows for the labels, `test_a_goal_has_the_xg_of_its_shot` for the atomic actions, `test_an_absent_xg_column_raises`, the cell with unknown shots alone, and the four error texts.
- [ ] **Step 2:** Run them by path with `-k "xg or unknown"`. Expected: each new test fails on a 0, on a mean with a 0 in it, or on a missing error.
- [ ] **Step 3:** Take the changes from the draft. Then the sentence in each place of spec 7. Expected: `test_no_text_says_that_the_library_has_no_xg` passes.
- [ ] **Step 4:** Run by path on both pandas: the test files of this task. CI runs the rest. Expected: all pass but `test_the_xg_alone_has_no_committed_model`, which needs the trainer of Task A6. The three pinned counts of the id gates grow with `add_xg`, `xg_features` and `goal_mask`, and with three functions of `silly_kicks.xg` that have no id column: 178 to 180; 646 and 9 to 653 and 12; 920 and 11 to 930 and 14.

### Task A6: The trainer and its campaign file (spec 3.4)

**Files:** Create `scripts/train_xg.py`, `scripts/hf_jobs/campaigns/xg_fit.toml`, `tests/scripts/test_train_xg.py`, `tests/scripts/test_parity_xg.py`. Modify `scripts/_sb_open_data.py`, `scripts/_open_data_stages.py`, `scripts/_toy_corpora.py`, `tests/scripts/test_compute_contract.py`, `tests/scripts/test_provenance_wiring.py`, `tests/scripts/hf_jobs/test_registry.py`.

- [ ] **Step 1:** Write the tests of the draft. With them comes the hunk of the test in `forms/form1_women.patch` `05fa12620f75cc1b`: `test_the_corpus_...` gets the case of `--women`. One more test reads the campaign file: its two jobs are the fit of men and the fit of women.
- [ ] **Step 2:** Run by path. Expected: `ImportError` for `scripts.train_xg`.
- [ ] **Step 3:** Take the trainer and the changes of the shared modules from the draft and the other hunk of that patch. The campaign file has `name = "xg_fit"`, no `mode` (the default: there is no committed model that a fit could take the place of), the bucket `karstenskyt/hf-refit-scratch`, and one job: `job = "xg"`, `tier = "public"`, `dataset = "sb_open"`, `variants = ["default", "women"]`.
- [ ] **Step 4:** Run by path on both pandas. The parity test (`slow`) runs on the DGX. `campaign … launch --dry-run` plans the jobs and starts none. Before commit 1 it stops at `code_identity`, because a job runs a commit and no open tree.

### Task A7: The StatsBomb credit (spec 4)

**Files:** Modify `scripts/_sb_open_data.py` (`STATSBOMB_CREDIT`), `scripts/train_pass_completion.py`, `scripts/train_win_probability.py`, `scripts/train_xsuccess.py`, four `MODEL_CARD.md`, `NOTICE`, `tests/test_bundled_card_citations.py`, `tests/test_model_cards_match_bundles.py`. Create `tests/test_statsbomb_credit.py`.

- [ ] **Step 1:** Write `tests/test_statsbomb_credit.py` and the two tests of the changed gates.
- [ ] **Step 2:** Run by path. Expected: `ImportError` for `STATSBOMB_CREDIT`.
- [ ] **Step 3:** Add the constant, the cards and `NOTICE` from the draft, but not the changes of the two gates. Expected: the gates fail on the address of the logo and on the card of `corners_run_zone`.
- [ ] **Step 4:** Take the changes of the two gates. Each still refuses its old defect: `test_the_address_of_the_open_data_is_no_commit_of_a_fit` and `test_a_model_with_licensed_matches_cannot_call_its_data_open`.
- [ ] **Step 5:** Run by path on both pandas, with the tests of the three trainers.

### Task A8: The xG in the corner memo (spec 3.6)

**Files:** Modify `scripts/validate_corners.py`. Test `tests/scripts/test_validate_corners.py`.

**Interfaces:** Consumes `out_of_fold_xg`, `xg_features`, `XG_FEATURES`, `goal_mask`. Produces in `metrics.json`: `sum_xg_of_each_provider`, `level_of_the_own_xg`, `xg_coverage`. The row schema is `corner-validity-8`.

- [ ] **Step 1:** Write the tests of the draft. They hold the level rule on both sides (`may_be_read`), a provider with too few shots in its three forms, the shoot-out, a shot with no xG in the level, and each mark of the coverage.
- [ ] **Step 2:** Run by path. Expected: the functions do not exist, and the pooled report has a `sum_xg` of two providers.
- [ ] **Step 3:** Take the changes from the draft. `_shot_rows` reads the rows of the match alone (`in_match_mask`).
- [ ] **Step 4:** Run by path on both pandas. Task A8.5 comes after Task A9.1.

### Task A9: The validity driver of the keeper columns (spec 8)

The first builder reads each hunk before it goes in, and writes the shared files.

**The choices of the owner** (2026-12-25): the keeper memo runs as Hugging Face jobs (spec 8.6.2), it has the third reading (spec 8.5.6), and both released memos get the corrected test (spec 3.7).

In each command `nc` is the folder `~/refactor-c6/fmt/s3/bridge/nc` of the DGX, as in the plan.

**The patches,** all against the frozen tree, in `D:\Temp\sk-extra\plan\`. One file comes out of a patch with `git apply --include=<path>`:

| Patch | Hash | Task | Who writes it |
|---|---|---|---|
| `keeper_kernel_shared.patch` | `5a938b88ef027cf0` | A9.1 | **shared: the first builder** |
| `keeper_formA_own_third.patch` | `85f48dc8414dcb0e` | A9.2 to A9.4 | my five new files |
| `keeper_formA_shared_third.patch` | `5c58ec6608c34a5a` | A9.4 | **shared: the first builder** |
| `memo_corner_shared.patch` | `abf8723114d68a5a` | A8.5 | **shared: the first builder** |
| `memo_reliability_shared.patch`, after the first one of this table | `674bc6b0a7fd7c55` | A8.5 | **shared: the first builder** |
| `memo_gkd_answerA_own.patch` | `4207ea87dace4fe7` | A8.5 | `validate_gk_decision.py` and its test |
| `memo_texts_answerA.patch` | `7bebb6ca1a3c977e` | A8.5 | the texts of Task A8.5 step 6; **shared: the first builder** |

**Each hunk for a shared file**

| File | Hunk (line in the frozen file) | Task | What it is |
|---|---|---|---|
| `scripts/_reliability.py` | at the end | A9.1 | `icc_test`, `correlation_test`, 61 lines |
| `tests/scripts/test_reliability_module.py` | import, at the end | A9.1 | their 7 tests, 88 lines |
| `scripts/_toy_corpora.py` | 1229, 1241 | A9.4 | `build_corner_corpus` gets `providers=` |
| | 1256 | A9.4 | `_corner_gk_toy` |
| | 1457, 1477 | A9.4 | the entries in `TOY_PARAMS` and `TOY_BUILDERS` |
| `scripts/hf_jobs/campaign.py` | 228, 241 | A9.4 | a driver job gets its second data set (3 / 3) |
| `scripts/hf_jobs/registry.py` | 143 | A9.4 | the job `validate_corner_gk` |
| `tests/scripts/hf_jobs/test_campaign_recipes.py` | 3, 43 | A9.4 | the test of the second data set |
| `tests/scripts/test_compute_contract.py` | 27, 246 | A9.4 | the staging script is no pipeline; the compliant set |
| `tests/scripts/test_provenance_wiring.py` | 252 | A9.4 | the population of the artifact drivers |
| `scripts/validate_corners.py`, `tests/scripts/test_validate_corners.py` | the whole patch | A8.5 | the corrected test |
| `tests/scripts/test_reliability_module.py` | import, `test_reliability_functions_are_shared`, `test_shared_icc1_matches_both_drivers_numerically` | A8.5 | the first one asks for `icc_test` in both scripts; the second one goes out (2 / 11) |

The list of the deliberate defects is `D:\Temp\sk-extra\keeper_defects.md` `8ede7e41568c7b5a`.

**The cases of the Review Focus** that this part owns. Each has its test:

1. **A team that changes its keeper inside a match** gives two units. `test_a_team_that_changes_its_keeper_in_a_match_gives_two_units` (Task A9.2).
2. **A match with no season, and a season of a team with one keeper,** have no part net of the team. `test_a_match_with_no_season_and_a_team_with_one_keeper_have_no_part_net_of_the_team` (Task A9.2).
3. **A provider that never has a reading of a column** gives "too few" and stops nothing. `test_each_provider_is_read_alone` (Task A9.2).
4. **A run that names no second data set** is refused, and a campaign gives the name to the job. `test_a_run_with_no_second_dataset_is_refused` (Task A9.4), `test_a_driver_job_gets_its_second_dataset` (Task A9.4).
5. **A staged match with no extra file, or one that the manifest does not list,** stops the staging. `test_a_match_with_no_table_stops_the_run`, `test_a_staged_match_that_is_not_listed_stops_the_run` (Task A9.3).

#### Task A9 in one table

| | |
|---|---|
| Files of the second builder | `scripts/validate_corner_gk.py`, `scripts/stage_corner_gk_inputs.py`, `tests/scripts/test_validate_corner_gk.py`, `test_stage_corner_gk_inputs.py`, `test_parity_validate_corner_gk.py` |
| Files of the first builder (shared) | `scripts/_reliability.py`, `_toy_corpora.py`, `hf_jobs/registry.py`, `hf_jobs/campaign.py`; `tests/scripts/test_reliability_module.py`, `test_compute_contract.py`, `test_provenance_wiring.py`, `hf_jobs/test_campaign_recipes.py` |
| First reds | A9.1: 8 failed. A9.2 and A9.3: the import fails. A9.4: 9 failed, then 1 failed for `campaign.py` |
| Own tests at the end, on both pandas | 46 cases in 4 files, and 2 of parity |
| Guards, in Task A11 | all pass |
| Deliberate defects | 37: 7 kernel, 26 driver, 2 staging, 2 campaign; and the 6 of `mutants_nm.py` |

### Task A9.1: The test on the units, `icc_test` (spec 8.5)

**Files:** Modify `scripts/_reliability.py` (+61). Test `tests/scripts/test_reliability_module.py` (+88).

**Interfaces:** Produces

- `icc_test(values, groups, units, *, strata=None, n_orders: int, seed: int) -> dict` with `icc`, `null_p95`, `p`, `n`, `n_units`, `n_groups`, and `likeness_in_a_unit` if there is a row. A unit with two groups or two strata raises `ValueError`. No row gives NaN and counts of 0.
- `correlation_test(a, b, *, n_orders: int, seed: int) -> dict` with `n`, `sign_agreement`, `rank_corr`, `p` (one-sided).

Task A8.5 reads `icc_test` too. It lands one time, here, so this task comes before Task A8.5.

- [ ] **Step 1:** Take the test file from the patch.
- [ ] **Step 2:** Run it by path. Expected: 8 failed, 3 passed. Each red is `AttributeError: module 'scripts._reliability' has no attribute 'icc_test'` or the same for `correlation_test`.
- [ ] **Step 3:** Take `_reliability.py`. No function that exists there changes.
- [ ] **Step 4:** Run by path on both pandas. Expected: 11 passed.
- [ ] **Step 5:** The 7 defects of the kernel in the list, each red in the named test.

### Task A9.2: The driver (spec 8.3 to 8.8)

**Files:** Create `scripts/validate_corner_gk.py`, `tests/scripts/test_validate_corner_gk.py`.

**Interfaces:** Consumes `icc_test`, `correlation_test`, `split_half_reliability`; `add_corner_gk`, `resolve_keeper_identities`, `add_defending_gk_player_id`. Produces

- `PIPELINE` with the steps `match`, `report` and `pool`, which reads the Gradient Sports matches of the second data set.
- `reduce_rows(rows, *, n_orders=1000) -> dict`: for each provider the counts, `all_readings` and `without_marks`. Each of the two has `n_corners`, `responsiveness` and one block for each column: `n_readings`, `n_keeper_matches`, `discrimination` (`keeper_one_way`, `keeper_net_of_team`) and `transfer` (`season_to_season`, `split_half`).
- `verdict(p, n, *, named=False) -> str` with the four words of spec 8.8.
- The constants `SHOWN, OPEN = 0.04, 0.06`; `OTHER_COLUMNS = 10`; `MIN_GROUPS = MIN_MATCHES = 5`; `MAIN_CLAIM = ("skillcorner", "gk_setup_depth_m")`; `AT_THE_BALL_M = 2.0`; `N_ORDERS = 1000`; `SEED = 20261225`.
- `LEFT_OUT = ("Premier League", "2024/2025")`, and for SkillCorner the block `without_one_season` with `n_matches` and the block of the main column. The rows then also have `competition`. `seasons.json` has a competition and a season for each match.

- [ ] **Step 1:** Take the test file: 19 tests, 26 cases. `test_a_team_effect_alone_is_found_one_way_and_not_net_of_the_team` also holds that the report has no leg of the team one way. `test_the_third_reading_of_the_main_claim_leaves_out_one_league_season` holds the third reading (spec 8.5.6).
- [ ] **Step 2:** Run it by path. Expected: a collection error, `ImportError: cannot import name 'validate_corner_gk' from 'scripts'`.
- [ ] **Step 3:** Take the driver.
- [ ] **Step 4:** Run by path on both pandas. Expected: 26 passed.
- [ ] **Step 5:** The 26 defects of the driver in the list, each red in the named test, and the six of `mutants_nm.py`: five of the driver, one of the staging step.
- [ ] **Step 6:** Compare the constants with the tables of spec 8.8. A difference goes to the supervisor. After the first run on real matches no limit changes.

### Task A9.3: The staging step (spec 8.6.2)

**Files:** Create `scripts/stage_corner_gk_inputs.py`, `tests/scripts/test_stage_corner_gk_inputs.py`.

**Interfaces:** Consumes `SEASONS`, `SIDE`, `SIDE_PROVIDERS` of Task A9.2. Produces, in the staged tree of `corners`, `_corner_gk/<provider>__<match>.parquet` for each SkillCorner and StatsBomb match, and `seasons.json` for all matches. It writes no other file of that tree.

- [ ] **Step 1:** Take the test file.
- [ ] **Step 2:** Run it by path. Expected: a collection error, `ImportError: cannot import name 'stage_corner_gk_inputs' from 'scripts'`.
- [ ] **Step 3:** Take the script.
- [ ] **Step 4:** Run by path on both pandas. Expected: 3 passed.
- [ ] **Step 5:** The 2 defects of the staging in the list.

### Task A9.4: The registrations and the shared lines

**Files:** Modify `scripts/_toy_corpora.py` (35 / 3), `scripts/hf_jobs/registry.py` (3 / 0), `scripts/hf_jobs/campaign.py` (3 / 3), `tests/scripts/test_compute_contract.py` (5 / 0), `tests/scripts/test_provenance_wiring.py` (3 / 0), `tests/scripts/hf_jobs/test_campaign_recipes.py` (8 / 0). Create `tests/scripts/test_parity_validate_corner_gk.py` (37).

- [ ] **Step 1: The reds before a registration.** Run by path `tests/scripts/test_compute_contract.py`, `test_provenance_wiring.py`, `test_dataset_read_audit.py`, `test_frames_form.py`. Expected: 9 failed. The pipeline is not declared (staging script), it has no toy plan (2), no parity file and no job entry (2), the compliant set, the population of the artifact drivers, and the readers of the data sets (2).
- [ ] **Step 2: the second data set of a driver job.** Today `scripts/hf_jobs/campaign.py:231` gives `--pool-dataset` to a trainer and not to a driver. So the job would mount `tc3` and get no name for it. My first draft then left out the 64 Gradient Sports matches with no error. The driver now refuses such a run, and this change gives it the name. No released run had this gap: the committed campaigns give a second data set to `receiver_model` alone. Take `test_campaign_recipes.py`. Run it by path. Expected: 1 failed, 5 passed. `test_a_driver_job_gets_its_second_dataset` fails. Then take `campaign.py`. Expected: 6 passed. `test_hf_per_model_characterization.py` passes with no new hash: no committed campaign has a driver with a second data set.
- [ ] **Step 3:** Join the other shared lines by hand.
- [ ] **Step 4:** Run step 1 again on both pandas. Expected: all pass.
- [ ] **Step 5:** The parity test needs a checkout, because it reads the commit. It runs on the branch, by path. Expected: 2 passed. `test_w1n1_equals_w2n2` has the mark `slow` (ADR-023), so CI runs it in the job `slow`. It took 278 s on a Windows PC with two threads.
- [ ] **Step 6:** The guards of the repository run one time for the cycle, in Task A11. Its list has the 19 files of this step.
- [ ] **Step 7:** The 2 defects of the campaign in the list.

### Task A9.5: The texts of commit 1

**Files:** Modify `docs/howto/construct-validity.md`, `docs/context/corners.md`, `CHANGELOG.md`, `docs/c4/` (the relation "Trains and validates the corner bundles of" names `validate_corner_gk`), `.test_durations`.

- [ ] **Step 1:** The how-to, lines 22 to 28: the unit is a subject in one match, the leg net of the team is `icc_test` with one season of the team as its stratum, and the two traps of spec 8.5.1. It names no result.
- [ ] **Step 2:** `docs/context/corners.md`: the driver, its three readings and its unit in three lines. The sentence on the validity of the columns stays until Task B3.
- [ ] **Step 3:** The CHANGELOG line of commit 1 names the driver and says that no number of it is known yet.
- [ ] **Step 4:** Run by path the C4 tests, the durations and the budget of `AGENTS.md`.

**Done** for Task A9 shows: each red of the steps 2 with its text, the passes on both pandas, the list of the defects with each red, and the guards.

### Task A8.5: The corrected test of the two memos (spec 3.7)

**Files:** Modify `scripts/validate_corners.py`, `tests/scripts/test_validate_corners.py` (**shared**, 22 / 66 and 40 / 36), `scripts/validate_gk_decision.py`, `tests/scripts/test_gk_decision_battery_kernels.py` (89 / 98), `tests/scripts/test_reliability_module.py` (**shared**, 2 / 11).

**Interfaces:** Consumes `icc_test` (Task A9.1). Produces in the `metrics.json` of the corner memo `net_of_opponent_season` in the place of `opponent_adjusted`, for the counts and in each block of `sum_xg_of_each_provider`. In that of the keeper-decision memo `keeper_inside_team_season` in the place of `club_adjusted` and `team_fixed_effect`, and `--keep-reconstruction <report>`. `team_one_way` goes out of the keeper-decision memo. `icc_vs_permutation` and `opponent_adjusted` go out of `validate_corners.py`, and their copies out of `validate_gk_decision.py`.

- [ ] **Step 1:** After Task A8 step 4 and Task A9.1. Take the two test files and the change of `test_reliability_module.py`.
- [ ] **Step 2:** Run them by path. Expected, each red with its reason:

| File | Expected | The test that fails | Its reason |
|---|---|---|---|
| `test_validate_corners.py` | 3 failed, 19 passed | `test_the_level_of_the_defending_team_is_not_the_team_that_attacks_it` | `KeyError: 'net_of_opponent_season'` |
| | | `test_a_defending_team_that_changes_between_seasons_is_not_the_team_that_attacks_it` | the same |
| | | `test_reduce_samples_net_of_team_and_transfer_when_columns_present` | the report has the old leg |
| `test_gk_decision_battery_kernels.py` | 5 failed, 6 passed | `test_a_team_effect_is_no_keeper_effect_inside_the_team`, `test_a_team_that_changes_between_seasons_is_no_keeper`, `test_a_keeper_effect_is_found_inside_the_team` | no attribute `separates` |
| | | `test_reduce_samples_verdict_structure_and_counts` | the report has the old legs |
| | | `test_a_kept_block_names_the_run_that_made_it` | no attribute `kept_reconstruction` |
| `test_reliability_module.py` | 1 failed, 9 passed | `test_reliability_functions_are_shared` | `validate_gk_decision` has no attribute `icc_test` |

- [ ] **Step 3:** Take `validate_corners.py`. In a block of one provider the column of the provider is gone (`reduce_xg`), so the stratum of the leg one way is the prefix of the team key, `_provider`.
- [ ] **Step 4:** Take `validate_gk_decision.py`.
- [ ] **Step 5:** Run by path on both pandas: the two files and `test_reliability_module.py`. Expected: 43 passed (22, 11, 10).
- [ ] **Step 6: The texts.** They are in `memo_texts_answerA.patch` (79 / 41), with an `N` for each number of the runs and `YYYY-MM-DD` for the date. The how-to changes in commit 1 (Task A9.5 step 1). The others change in Phase B, with the numbers. No `N` and no `YYYY-MM-DD` of this patch stays in the commit:
  - `docs/research/corner_routines/README.md` and `docs/research/gk_decision_construct_validity/findings.md`: the two memos.
  - `docs/howto/construct-validity.md`.
  - `docs/context/corners.md` and `docs/context/gk-metrics.md`.
  - `silly_kicks/corners/_run_zone_weights/default/MODEL_CARD.md`: one line. No Hub repository has this card, so no card is uploaded.
  - `docs/superpowers/adrs/ADR-092-tf62-gk-buildup-decision-value.md`: a dated amendment.
  - `CHANGELOG.md`. The lines stand before the entry of 4.162.0, so they go into the entry of this cycle.
- [ ] **Step 7, Phase B: the run of the keeper-decision memo,** with a gate of its own, "Decision memo run", in the dialog of the corner memo. From a clean checkout on the DGX:

  `nice -n 19 python -m scripts.validate_gk_decision --out nc/c7/gk_decision_out --cache-dir ~/gk_decision_gi_cache --keep-reconstruction docs/research/gk_decision_construct_validity/metrics.json`

  About 86 s in one process for the rows (calculated), and some seconds for the orders. Without `--cache-dir` the script would download each match again. The cache has both files of each of the 909 listed matches (counted, `gkd_cache.out` `a2197c895f5d898b`, on the DGX in `~/sk-extra/kv/`). The run reads the list of the matches from pining and no file.
  Expected: 22,934 decisions, 153 keepers, 92 teams and 17 keepers with two teams, `run_tree_dirty` false, and in each one-way leg `n` 22,921 and `n_groups` 149, as in the release.
- [ ] **Step 8, Phase B: the paths that may move.** They come from a comparison of both reduces on the same made rows (`plan/moved_keys.py`). Each other path has its released value, or the task stops.

| File | May have a new value | Goes out | Comes in |
|---|---|---|---|
| `corner_routines/metrics.json`; `<m>` is `n_shots` and `n_goals`, and `sum_xg` in each block of `sum_xg_of_each_provider` | `icc`, `null_p95`, `p` of `discrimination_one_way.<m>`, `net_of_team.<m>.team_one_way` and `net_of_team.<m>.routine_fixed_effect` | `net_of_team.<m>.opponent_adjusted` | `net_of_team.<m>.net_of_opponent_season`; `n_units`, `n_groups`, `likeness_in_a_unit` in each leg |
| `gk_decision_construct_validity/metrics.json`; `<m>` is `decision_value`, `sel_efficiency`, `decision_pct` | `icc`, `null_p95`, `p` of `discrimination_one_way.<m>`; `run_commit` | `n_keepers` of `discrimination_one_way.<m>` (now `n_groups`); `net_of_team.<m>.club_adjusted`, `.team_fixed_effect`, `.team_one_way` | `net_of_team.<m>.keeper_inside_team_season`; `n_units`, `n_groups`, `likeness_in_a_unit` in each leg; `reconstruction.run_commit` (the run of the release, `22575deb`); `n_gi_unavailable`, 0 |

  In both files `n`, the counts, `responsiveness`, `transfer`, `cross_provider`, `input_contract` and the other values of `reconstruction` keep their values. What the xG of this cycle changes in the corner file is Task A8, and not in this list.

### Task A10: The documents (spec 7, 9)

- [ ] **ADR-152:** the xG of a shot. Its decision: code and trainer, no fitted weights; one logistic form; `after_set_piece`; the shots of the provider itself for its level; an estimated keeper gives no value and an estimated defender counts; a missing xG is missing everywhere. Its limits: exploratory, the players not measured on all matches, the women's numbers. Decision 6 has the owner's answer on the estimated defenders.
- [ ] One amendment line in ADR-036, ADR-047 and ADR-085, and one in ADR-077 on the point N1 (Task A4 step 2b), with the same clause in `docs/context/velocity-fov.md`.
- [ ] `docs/context/event-metrics.md` gets the section of the package; `corners.md`, `gk-metrics.md` (with the two calls for the xG that a keeper faced) and `xt-gk.md` get the new sentence.
- [ ] `AGENTS.md`: the text in and the text out of spec 11.3. After it 28,224 bytes.
- [ ] The C4 model: a container `xg` with its relations, and the count of the feature columns; `architecture.html` from its generator.
- [ ] **The spec and the plan** go into the repository with the owner's answers in them. The text of each form that the owner did not take is cut out.
- [ ] **The search for the fixed sentences,** before each commit of this cycle: `find_5b.py` with the phrases of `words_5b.txt` and the fixed sentences of the answer, all in `D:\Temp\refactor-c6\bridge\c7\` and not in the repository. So this step is no find of its own search. It reads the added lines of the commit, its message, and the texts of the pull request, the tag and the release. It takes out the fixed sentences first, word for word. Expected: no find. A phrase can stand for another thing, so each find gets a read. The supervisor and both reviewers read the same texts at the gate.
- [ ] `.test_durations` for `tests/xg` and the new script tests, from a measured run. `CHANGELOG.md` with the lines of spec 9. The version is fixed at the preparation of the commit.
- [ ] Run by path: the budget of `AGENTS.md`, the C4 tests, the durations, the format of `TODO.md`, the card tests.

### Task A11: The sample run, the records and the reviews

- [ ] The memo script of the branch on the DGX, on 30 SkillCorner and 7 DFL matches of the sample and three of StatsBomb (`run_memo_dry2.sh`, about two minutes). Expected: each value outside the xG blocks is equal to that of the base, `memo_base_metrics.json` `0856d3dcb2f5e535` (compared with `cmp_memo.py`), but for the digest of the input contract. A value may be in the base alone if its path has `sum_xg` or `sum_xg_mean` in it, because the pooled line goes out: 27 values on these matches. Another value that is in the base alone stops the task. The other exceptions are the paths of Task A8.5 step 8.
- [ ] The trainer on one release. Expected: 0.2751 and 0.2618 for the log loss of place and players.
- [ ] Ruff, format and pyright at CI scope. The doctests of the new public functions.
- [ ] The guards of the repository one time, by path, on pandas 2: the 55 files of the list at the end of this plan, in two parts. This is the one run of the guards for the cycle. The gate of the readers of the goal rule (`tests/spadl/test_goal_with_no_time.py`) and the gate of the metric of each trainer (`tests/scripts/hf_jobs/test_floor.py`) are two of them. Expected: all pass. The four tests that are red on the draft are green here, because the C4 model, the durations and ADR-152 are in the tree.
- [ ] `/final-review` and `/c4`, each with a written record that names the tree hash. The supervisor reads the record before the gate. Then the built tree goes to the supervisor, Reviewer A and Reviewer B.

### Task A12: CI of commit 1 (gate "CI run")

- [ ] A full CI run on a throwaway branch. Each red gets its cause before a second run.

### Task A13: Commit 1 and its push (two gates)

- [ ] The search of Task A10 on the added lines, on the message of the commit and on the text of the pull request.
- [ ] One commit of the code, the push, and the draft pull request.

## Phase A2: the staged inputs

The staged tree is `nc/c4/stage_corners/out` on the DGX. It is the source of the data set `corners` that the lock names. Each gate is a question of its own to the owner, in the first builder's session. The lines on a gate give the facts for its question.

### Task A2.1: The staging on the DGX (gate "Staging", with commit 1 on the branch)

- [ ] **Step 1:** Compare the tree with the lock record of `corners`: 1,229 matches (895 SkillCorner, 327 StatsBomb, 7 DFL). A difference stops the task.
- [ ] **Step 2: The gate.** The question names the new folder `nc/c7/stage_corners/out`, the raw files that it reads, the time, and that nothing is uploaded or deleted. The time is about 15 minutes in one process (calculated from 65 matches in 34 s). The store has each raw file: 2 for each of the 895 SkillCorner matches and 3 for each of the 327 StatsBomb matches (counted, `stage_cache.out` `ab4611b1f3779689`, on the DGX in `~/sk-extra/kv/`). So the run downloads no file. It reads the lists of the matches from pining.
- [ ] **Step 3:** From a clean checkout of commit 1. The old tree stays as it is:

  `mkdir -p nc/c7/stage_corners && cp -al nc/c4/stage_corners/out nc/c7/stage_corners/out`

  `nice -n 19 python -m scripts.stage_corner_gk_inputs --out nc/c7/stage_corners/out --cache-dir ~/refactor-c6/pining_cache`

  The records of the finished matches go to `nc/c7/stage_corners/corner_gk_inputs_shards`. A second start goes on after them.
- [ ] **Step 4:** Read the output. Expected: 1,222 files in `_corner_gk/`, `seasons.json` with 1,229 matches, no excluded match, `run_tree_dirty` false. Each old file has its old hash. For the third reading (spec 8.5.6), 369 of the 895 SkillCorner matches have the competition and the season of `LEFT_OUT`. Another number stops the task before the upload.

### Task A2.2: The upload and the lock record (gate "Upload")

- [ ] **Step 1: The gate.** The question names `karstenskyt/hf-refit-corners` (private), 1,223 new files and their measured bytes, that no old file changes or goes, and that the old revision stays readable. It says what the files hold: possession starts of single matches of 2025/26, the names of keepers by time, seasons and the competitions.
- [ ] **Step 2:** After the yes: the form of `nc/rs/upload_corners.py`, first without `--go`, then with it. It refuses a repository that is not private or that has another live revision. Then each remote file is compared with the local sha256.
- [ ] **Step 3:** `python -m scripts.hf_jobs datasets record corners`. Expected in `datasets.lock.json`: a new revision of `corners`, and the same units, generation and identities. Each other data set is unchanged.

### Task A2.3: The job of the campaign, and the commit of the lock record

**Files:** Modify `scripts/hf_jobs/campaigns/xg_fit.toml` (Task A6 makes it), `scripts/hf_jobs/datasets.lock.json`, `tests/scripts/hf_jobs/test_hf_per_model_characterization.py`.

- [ ] **Step 1:** Add the job to `xg_fit.toml`: `job = "validate_corner_gk"`, `tier = "owner"`, `dataset = "corners"`, `pool_dataset = "tc3"`, `variants = ["default"]`; and under `[campaign.mount_cap_by_dataset]` the line `tc3 = 6`, as in `cycle1.toml`.
- [ ] **Step 2:** Run `test_hf_per_model_characterization.py` by path. Expected: `cycle1.toml` and `cycle6_refit.toml` fail, because each names `corners` and its revision is new. The set of the campaign files gets `xg_fit.toml`. Put in the three hashes that the test prints, after a read of the instances: the revision alone differs.
- [ ] **Step 3:** `campaign scripts/hf_jobs/campaigns/xg_fit.toml launch --dry-run`. Expected: the args of the keeper job are `--dataset corners --pool-dataset tc3`, both are mounted, and nothing starts.
- [ ] **Step 4:** `/final-review` and `/c4`, each with a written record that names the tree hash. The supervisor reads the record before the gate.
- [ ] **Step 5, gate "CI run":** a full CI run on a throwaway branch.
- [ ] **Step 6, gate "Commit":** one commit with the lock record, the job and the hashes alone, after the search of Task A10.
- [ ] **Step 7, gate "Push".** CI is green on that commit before the launch.

## Phase B: the results

### Task B1: The launch

- [ ] The xG fit (gates "Preflight", "Launch" and "Retrieve", each a question of its own): `preflight`, `launch`, and `retrieve` after the jobs end. The campaign file has two jobs, so each command names its own: `--jobs xg` here and `--jobs validate_corner_gk` in Task B1.1. A yes starts that one command. A no to one job changes nothing for the other.

### Task B1.1: The run

- [ ] The jobs (gate "Launch keeper memo" and gate "Retrieve keeper memo", in the dialog of the xG fit, each a question of its own): `preflight`, `launch`, and after the end `retrieve`. `verify` has no base for this first result. The question gives the estimate of spec 8.6.2: 17 jobs, 0.9 to 1.0 job hours, 8 to 10 minutes, about 3 cents.
- [ ] `n_matches_asked` is 895, 327, 7 and 64. `n_matches` of `without_one_season` is 526. Another number means that the reading left out other matches or none. It then gives no word, and the supervisor hears of it. `run_tree_dirty` is false. The result has counts and summary values alone. A provider with a lower count, or an excluded match, goes to the supervisor before a reader sees a p.

### Task B2: The memo runs

- [ ] The corner memo on the DGX on all its matches, from a clean checkout (gate "Memo run"). A value outside the xG blocks that is not the released one stops the task, and so does a released value that is gone and has no `sum_xg` or `sum_xg_mean` in its path. The other exceptions are the paths of Task A8.5 step 8, and no other. The run of the keeper-decision memo is step 7 there.

### Task B2.1: The reading, by the rules that stood before the run

- [ ] **Step 1:** Copy the words of the result into the table of spec 8.8 with a script. No word is written by hand.
- [ ] **Step 2:** Give the second reading beside the first one in each case, also when the words agree. The same holds for the third reading of the main claim (spec 8.5.6). Beside a "not shown" of its leg inside one season of the team stands how often that leg misses an effect. Give the counts beside each word.
- [ ] **Step 3:** The main claim is `gk_setup_depth_m` on SkillCorner. Each other column is a side result with the limit 0.004. No limit, no column and no unit changes after the run. A second run needs the word of the supervisor.

### Task B3: The texts

- [ ] The corner memo with one `sum_xg` block for each provider, the level lines and the coverage; `docs/research/xg_model/README.md` with the scores, the checksums, the population and the credit; the keeper memo by the rules of spec 8.8; the amendment of ADR-151. The words follow the rules that stood before the run. Also the texts of Task A8.5 step 6. If `may_be_read` is false for the place, the result goes to the supervisor before a text is written, and the sentence of spec 3.6 stands in the place of a claim on SkillCorner. No limit changes, and no second run follows.

### Task B3.1: The texts

**Files:** Create `docs/research/corner_gk_construct_validity/README.md` and `metrics.json`. Modify `docs/superpowers/adrs/ADR-151-the-keeper-at-corners.md` line 118, `docs/context/corners.md`, `CHANGELOG.md`.

- [ ] **Step 1:** The memo has the four questions of spec 8.1, the table of the words, the section "What it does not measure" of spec 8.7, and the times and hashes of the run. From spec 8.8 it takes the meaning of each leg, with the limit of the leg one way beside each of its words, and the paragraph "What was known before the run" with the fixed sentences of spec 8.5.6, word for word, with nothing added. It says that each p has one side.
- [ ] **Step 2:** ADR-151 line 118 says today: "No validity gate ran on these columns." An amendment with the date gives the words of the main claim, each reading, the fixed sentences of spec 8.5.6 and the path of the memo. The old sentence stays as the state of 4.162.0.
- [ ] **Step 3:** `docs/context/corners.md` gets one sentence with the same words.
- [ ] **Step 4:** Each number of a text is compared with `metrics.json` by a script.
- [ ] **Step 5:** The search of Task A10 runs on the added lines of this commit too, and later on its message and on the text of the pull request. Expected: no find beside the fixed sentences, and each find gets a read. Then the reviews and the gates of Task B4.

### Task B4: The commit of the results

- [ ] Reviewer A, Reviewer B and the supervisor review the results.
- [ ] `/final-review` and `/c4`, each with a written record that names the tree hash. The supervisor reads the record before the gate.
- [ ] A full CI run on a throwaway branch (gate "CI run"), the commit (gate "Commit") and its push (gate "Push").

## Phase C: the end

- [ ] The merge and the release (two gates). CI of `main` is green before the tag.
- [ ] The search of Task A10 on the texts of the tag and of the release, before the question of the release. Expected: no find beside the fixed sentences.
- [ ] The Hub card of `silly-kicks/xsuccess-v1` with `publish_card_only` (gate "Hub card").
- [ ] The wrap-up (gate "Cleanup"): the scratch of this cycle on both machines and the branches. `l2_dfl_shots.patch` stays for L2.

## The guard files of Task A11

`tests/invariants/test_glossary_discovery.py`, `tests/invariants/test_glossary_emitted_columns.py`, `tests/invariants/test_public_id_scalar_registry.py`, `tests/scripts/hf_jobs/test_adopt.py`, `tests/scripts/hf_jobs/test_campaign_recipes.py`, `tests/scripts/hf_jobs/test_floor.py`, `tests/scripts/hf_jobs/test_hf_per_model_characterization.py`, `tests/scripts/hf_jobs/test_launch_typed.py`, `tests/scripts/hf_jobs/test_plug_and_play.py`, `tests/scripts/hf_jobs/test_registry.py`, `tests/scripts/test_artifact_provenance_output.py`, `tests/scripts/test_compute_contract.py`, `tests/scripts/test_corpus_driver_resilience.py`, `tests/scripts/test_corpus_guard.py`, `tests/scripts/test_dataset_read_audit.py`, `tests/scripts/test_driver_sources.py`, `tests/scripts/test_frames_form.py`, `tests/scripts/test_input_contracts.py`, `tests/scripts/test_item_outcome.py`, `tests/scripts/test_loader_refs.py`, `tests/scripts/test_no_blind_study.py`, `tests/scripts/test_no_private_library_import.py`, `tests/scripts/test_partition.py`, `tests/scripts/test_provenance.py`, `tests/scripts/test_provenance_wiring.py`, `tests/scripts/test_reduce_categorical_safety.py`, `tests/scripts/test_script_population_call_graph.py`, `tests/scripts/test_stage_contract.py`, `tests/scripts/test_stage_reads.py`, `tests/scripts/test_toy_corpora.py`, `tests/scripts/test_train_xg.py`, `tests/spadl/test_goal_with_no_time.py`, `tests/spadl/test_goals.py`, `tests/test_add_star_purity.py`, `tests/test_agents_md_budget.py`, `tests/test_c4_aggregator_count.py`, `tests/test_c4_feature_column_count.py`, `tests/test_c4_import_edges.py`, `tests/test_ci_durations_coverage_wired.py`, `tests/test_feature_glossary_coverage.py`, `tests/test_feature_glossary_notice_linkage.py`, `tests/test_feature_glossary_registry.py`, `tests/test_feature_glossary_roundtrip.py`, `tests/test_howto_links_wired.py`, `tests/test_id_compat.py`, `tests/test_id_compat_seams.py`, `tests/test_missing_contract.py`, `tests/test_model_cards_match_bundles.py`, `tests/test_no_import_cycles.py`, `tests/test_notice_md_format.py`, `tests/test_repo_guard_marker_wired.py`, `tests/test_research_artifacts_carry_no_ids.py`, `tests/test_scripts_seam_imports_qualified.py`, `tests/test_training_interfaces.py`, `tests/xg/test_xg.py`.
