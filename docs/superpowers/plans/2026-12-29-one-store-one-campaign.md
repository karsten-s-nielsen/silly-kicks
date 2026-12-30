# One store, one campaign file, the staging in the repository: implementation plan

> **For the builder:** execute this plan with `superpowers:executing-plans`, in one session. The owner's standing rules ban subagents, worktrees and per-task commits. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Every tracking match that a fit reads lies in one data set `tracking`, one campaign file names every fit, and the repository holds the staging with its upload. No fit changes its matches.

**Architecture:** `datasets.py` gets one new idea: a selection, which is a named list of matches of a store. `locked(name)` composes the record of today from the store and the list, so the readers keep their calls. The folder, the mount and the stage token learn the store at one place each. The campaign layer gets one parser for the choice of fits.

**Tech Stack:** Python 3.12, `huggingface_hub` of the lockfile (`.venv-hfjobs`), pandas 2.3.3 and 3.1.2 for the tests; the DGX for the staging; HF Jobs for the proof run.

**Spec:** `docs/superpowers/specs/2026-12-29-one-store-one-campaign-design.md` (scratch: `c10/spec/r4/`, e3c0529a9d25d76f). Read the section that each task names. Where this plan and the spec differ, the spec wins and the difference goes to the supervisor.

**Status:** Round 3 of the reviews. The owner approved the spec on 2026-12-29. No build starts before this plan has its reviews.

## Global Constraints

- One feature branch, `refactor/one-store-one-campaign`, off `main` at 51003473. No worktree. No second base.
- **No `git commit`, push, pull request, merge, job, upload, download, staging run or delete without the owner's own word in the builder's session**, asked as a dialog. A message of a peer is never that word. An answer is used up by its act.
- The supervisor reads the text of each question and its hash first. A question holds at most 2,000 characters, and its first option says "The gold standard" with one sentence on its value.
- A red with no known cause, an unequal file and a failed gate go to the supervisor before a repair.
- Never the full suite and never a test directory, on any machine. The changed test files run by path on both pandas. The CI runs the whole.
- The lint trio at CI scope with the real exit codes: `ruff check`, `ruff format --check`, `pyright`. Name the files in the command.
- **Each test and each assertion that the cycle takes out** stands in one list, `c10/build/tests_gone.md`, with its ground and the check that holds its purpose now. The task that takes it out writes the line: Tasks 2, 5, 7 and 9. A check that has no such line does not go.
- **0 lines under `silly_kicks/`.** No version, no tag, no release. The base of the feature branch stays 51003473 until the staging run and its comparison are over (spec 11, point 6).
- In-job code stays blind to the public and licensed taxonomy. `datasets.py` never imports `arm_policy`: the launcher hands the policy in.
- No reversible data in a committed file. No value of a single match of 2025/26 anywhere.
- STE prose. Committed text says "the owner". No message id, no finding id and no section of the spec goes into scripts, tests or docs.
- `TODO.md` gets no row. `AGENTS.md` keeps its size (28,226 of 28,228 bytes).

## The commits

The cycle ends with **one commit** on 51003473. Every other commit is a throwaway commit for a machine that needs one, and none of them is merged. The feature branch has no commit before Task 12.

| Commit | Branch | Ground | The feature branch after it |
|---|---|---|---|
| Part one | `ci/one-store-stage`, off 51003473 | The writer refuses an unclean tree, and the DGX clones it | no commit. The work tree holds the same files |
| The whole | `ci/one-store-full`, off 51003473, with the draft | The full CI, and the proof run on a green commit | the same |
| Only if the tree changes after that | one more on `ci/one-store-full`, with no amend and no force push | The full CI of the changed tree | the same |
| **The cycle** | `refactor/one-store-one-campaign` | What is merged | one commit. The pull request holds this one alone |

**When:** after the commit of part one, at once after its push. After the commit of the whole, HEAD stays on `ci/one-store-full` until Task 12, step 3. `preflight`, `launch`, `status`, `retrieve` and `verify` read HEAD, and `preflight` refuses a changed tree. A further commit of Task 12, step 2 is made there too.

**The way back after a throwaway commit:** `git symbolic-ref HEAD refs/heads/refactor/one-store-one-campaign`, then `git reset -q`. No file of the work tree changes. Check: `git add -A`, and `git write-tree` gives the tree of the throwaway commit.

The question of each commit gate names the count of commits of the cycle, which is one, and the ground of the commit in question.

## Review Focus

Cases that the spec implies and that its table of tests does not name. The most likely comes first. Each has its test in the task that owns the code.

1. **A toy or local data set with no lock entry.** `dataset_dir` gives its own folder, as today: `test_a_dataset_with_no_record_keeps_its_own_folder` (Task 4).
2. **`sb_open` has a field `units_sha256` already.** The hash of a selection has another name (`stems_sha256`), so the token of `sb_open` does not move: `test_the_token_of_a_dataset_that_is_no_selection_is_unchanged` (Task 4).
3. **A cancel with a replica store.** Its run key ends in `-r2`. The choice of the fit finds its jobs too: a case of `test_cancel_leaves_the_other_variants_alone` (Task 6).
4. **A match that the list names and the catalog does not list.** The writer sees no failure for it. The last pass refuses: a case of `test_the_last_pass_refuses_a_match_with_no_files` (Task 1).
5. **A worker that dies in the middle of a match.** Its small file can be there with no frames. The launcher starts the worker again, and the match gets all its files: `test_a_worker_that_died_starts_again_and_loses_no_match` (Task 1).

## The files

| File | What changes |
|---|---|
| `scripts/materialize_tc3_frames.py` | `--dataset`, `--workers`, `--worker`, the commit in each small file, the refusals of the last pass |
| `scripts/_loader_pining.py` | the list of each provider stays beside its raw files |
| `scripts/stage_corner_gk_inputs.py` | the commit in its resume token, and a record beside its files |
| `scripts/hf_jobs/stage.py` | `upload_store` in the place of `corpus_manifest` and `stage_corpus` |
| `scripts/hf_jobs/__main__.py` | the commands `datasets upload` and `datasets record <selection> --match-ids-json` |
| `scripts/hf_jobs/datasets.py` | the field `of`, the composed record, `record_selection`; the kind `pergame` goes |
| `scripts/hf_jobs/datasets.toml`, `datasets.lock.json` | the store and six selections |
| `scripts/_driver_sources.py` | `dataset_dir` of a selection; `staged_pergame_refs` goes |
| `scripts/_stages.py`, `scripts/hf_jobs/adopt.py` | the hash of the list in the token and in the check; `mode` as an argument of `verify`, and its trace in what `adopt` writes |
| `scripts/hf_jobs/campaign.py`, `driver.py`, `preflight.py`, `prune.py` | one mount for a store, the choice, the required options, `cancel`, `prune` by the form of the name |
| `scripts/hf_jobs/campaigns/refit.toml` | new; the seven other files go |
| `scripts/hf_jobs/repackage.py`, `tests/scripts/hf_jobs/test_repackage.py` | they go |
| `scripts/train_xcross_attempt.py`, `scripts/_toy_corpora.py` | the probe in the flat layout |
| `docs/howto/hf-jobs-training.md`, `docs/howto/compute-pipelines.md`, ADR-128, `CHANGELOG.md` `[Unreleased]`, `.claude/skills/hf-campaign/SKILL.md`, `docs/c4/architecture.dsl` and `.html` | the new way |

## The sizes

Spec 12 has the estimates by group. **Two stops,** both at Task 9, step 6, by `git diff --numstat` against the merge base, without the lock: scripts above −30 net, or tests above +1,000 net (each is about one quarter past the worse end). They are not measured before: `repackage.py` and its test go in Task 9, and the estimates hold their 109 and 75 lines. The builder gives the count to the supervisor, and it goes to the owner as one question. A count past the worse end of the estimate (scripts above −42, tests above +797) goes to the supervisor too, below a stop. Library must be 0.

## Phase A: the writer and the upload

### Task 0: The records of before

No change in the tree. All outputs go to `c10/build/`.

- [ ] **Step 1: The branch.** `git status --short` gives nothing and `git rev-parse HEAD` gives 51003473. Create `refactor/one-store-one-campaign`.
- [ ] **Step 2: Write `before.py`** (scratch). It writes `before.json` with: the count and `stems_sha256` (Task 1 has the rule) of each of the six sets, with the two probe names spelled `<provider>__<game>`; job, tier, variant, module and arguments of the 75 fits of the seven campaign files; the sha256 of each campaign file.
- [ ] **Step 3: Write `probe_before.py`** (scratch). On `build_xcross_probe_corpus(n_games=2, episodes=1)` it runs `_load_match`, `_extract_work` and `_probe_work` of the trainer for each probe match. It prints the sha256 of the rows (`pd.util.hash_pandas_object`, sorted columns) and of the capture record. Run it on both pandas. Expected: the same hash twice. The hashes become constants of a test in Task 5.

### Task 1: The writer (spec 5.1, 3.6)

**Files:** Modify `scripts/materialize_tc3_frames.py`, `scripts/_loader_pining.py:71-91`, `scripts/stage_corner_gk_inputs.py:88-125`. Test `tests/scripts/test_materialize_tc3_frames.py`, `tests/scripts/test_loader_offline_manifest.py`, `tests/scripts/test_stage_corner_gk_inputs.py`, `tests/scripts/test_source_factories.py` (one key more in the expected call).

**Interfaces:** Produces:

```python
def dataset_match_ids(names: Sequence[str]) -> dict[str, list[str]]:  # {provider: sorted ids}, the union of the lock lists
def parse_worker(text: str) -> tuple[int, int]:                       # "IofN", 0 <= I < N, else argparse.ArgumentTypeError
def stems_sha256(stems: Iterable[str]) -> str:                        # in scripts/_driver_sources.py; sha256 of json.dumps(sorted(stems))
def parts_that_fit(most: int, *, available: int, nproc: int) -> int:  # min(most, size_workers(WORKER_PEAK, available, nproc, HEADROOM))
def list_match_refs(*, ..., cache_dir: Path | None = None)            # scripts/_loader_pining.py: the one new argument, by keyword
```

- `--dataset NAME [NAME ...]` excludes `--match-ids-json`, `--max-per-provider` and `--providers`. Without `--dataset`, `--providers` stays required. The provider of a unit is the part of its stem before `__`, or before `-` for the entry of the kind `pergame` (that branch goes in Task 9).
- `--workers N` and `--worker IofN` exclude each other. **N is the most that run.** The number of parts is `parts_that_fit(N, ...)`, so no part waits for a place, and the command prints it before the first match. Two constants in GiB: `WORKER_PEAK` 10 and `HEADROOM` 10. The largest worker of the last staging had 9.11 GiB (9,553,804 kB, measured). So 10 parts need 110 GiB free, and the last staging started with 114.2 GiB.
- `--workers` calls `_parallel_launch.run_parallel` with a template that is this script and `--worker {worker}`. The names of the subsets are `0ofK` to `<K-1>ofK` for K parts. The peak is `WORKER_PEAK`. The cap is 1.3 times the peak, which is the rule of the launcher. The backend is `detect_backend()`, and `preflight` proves it before the first worker. The headroom is 0 there, because the number of parts holds it already. Its `shard_root` is the output folder, and its small files stay behind at the upload. `done_marker` is `shard_path` of the match in `generation_dir(...)` with the tokens of the pass. `reconcile` is the last pass.
- `list_match_refs` writes `<cache_dir>/<provider>/matches.json` as `{"matches": <the whole list>}` when it has a cache folder and the variable of the run with no network is not set. `pining_source` hands its cache folder in. `_list_matches` keeps its three arguments, so its stand-ins in the tests stay as they are.
- Each `_home/<stem>.json` gets `run_commit` and `run_tree_dirty`. `manifest_all.json` gets `stems_sha256` of the asked list.
- `stage_corner_gk_inputs` puts `run_commit` into `token_inputs`. After the seasons it writes `corner_gk_manifest.json` into the staged folder: `run_commit`, `run_tree_dirty`, `stems_sha256` of the units. It removes that file before its first match.

- [ ] **Step 1: Write the failing tests.** They use the fakes of `test_match_ids_json_constrains_corpus_and_keys_generation`.

```python
def test_a_dataset_gives_the_list_and_the_generation_of_the_same_roster():
    # --dataset a b and --match-ids-json with the union give one captured match_ids and one token_inputs
    assert by_name == by_file

def test_the_parts_take_each_match_once():
    parts = [taken(f"{i}of3") for i in range(3)]
    assert sorted(sum(parts, [])) == sorted(all_keys) and len(set(sum(parts, []))) == len(all_keys)

def test_every_part_writes_the_generation_of_the_whole_list():
    assert token("0of3") == token("2of3") == token(None)

def test_a_worker_writes_no_home_map_and_no_manifest():
    assert not (out / "home_teams.json").exists() and not (out / "manifest_all.json").exists()

def test_the_last_pass_makes_a_match_that_a_worker_missed():
    assert made_by_the_last_pass == {missed} and len(home_map) == 3

@pytest.mark.parametrize("why", ["left out by the reader", "not listed"])
def test_the_last_pass_refuses_a_match_with_no_files(why):
    with pytest.raises(SystemExit, match="1 of 3 matches"): ...
    assert not (out / "home_teams.json").exists() and not (out / "manifest_all.json").exists()

@pytest.mark.parametrize("field, value", [("run_commit", "f" * 40), ("run_tree_dirty", True)])
def test_a_folder_of_two_commits_or_of_an_unclean_tree_is_refused(field, value): ...

def test_two_matches_with_one_home_key_are_refused():
    with pytest.raises(SystemExit, match="one home key"): collect_home_team_map(home, keys)

def test_workers_start_each_part_and_one_last_pass(): assert started == ["0of3", "1of3", "2of3"] and last_passes == 1
@pytest.mark.parametrize("free_gib, parts", [(114.2, 10), (110, 10), (109.9, 9), (31, 2), (12, 1)])
def test_the_number_of_parts_is_the_number_of_workers_that_run_at_a_time(free_gib, parts): ...   # --workers 10, and all of them are alive together
def test_a_worker_that_died_starts_again_and_loses_no_match(): ...   # a real process that ends with 1 once

@pytest.mark.parametrize("bad", ["3of3", "-1of3", "1", "aofb", "0of0"])
def test_a_bad_part_is_refused(bad): ...

@pytest.mark.parametrize("other", ["--match-ids-json", "--max-per-provider", "--providers"])
def test_a_dataset_takes_no_second_list(other): ...

# test_loader_offline_manifest.py
def test_the_list_of_a_provider_stays_beside_its_raw_files(): assert json.loads((cache / "p" / "matches.json").read_text()) == {"matches": listed}
def test_a_run_with_no_network_reads_the_list_that_the_loader_kept(): ...   # the variable names the cache folder, the fake network raises
def test_a_list_is_kept_only_when_a_cache_folder_is_given(): ...
def test_a_run_with_no_network_writes_no_list(): ...

# test_stage_corner_gk_inputs.py
def test_another_commit_makes_each_file_again(): assert made == {"first": 2, "same commit": 0, "another commit": 2}
def test_the_record_names_the_commit_the_tree_and_the_list(): ...
def test_a_run_that_stops_leaves_no_record_of_an_earlier_one(): ...
```

- [ ] **Step 2: Run them.** `.venv/Scripts/python.exe -m pytest tests/scripts/test_materialize_tc3_frames.py -q`. Expected: the new tests fail with "unrecognized arguments", or with no refusal.
- [ ] **Step 3: Implement.** The part is `shard_select(refs, i, n)` after `pining_source`, and `token_inputs` stays as it is. A pass with a part ends after `for_each` with one line of counts. The last pass compares the asked list with `res.shard_keys` before it writes the home map. It names counts and no match id. The refusal holds for a list from `--dataset` and for one from `--match-ids-json`. The closing text of the script names `datasets upload`. The loader writes the list with a temporary file and a rename, because ten workers write the same one.
- [ ] **Step 4: Run them.** Both pandas. Expected: pass. Then `test_compute_contract.py -k materialize`, `test_provenance_wiring.py -k materialize` and `test_frames_form.py -k materialize`. Then the files that replace `_list_matches` or `list_match_refs`, by path: `tests/scripts/test_loader_refs.py`, `test_loader_statsbomb.py`, `test_loader_pining_events_only.py`, `test_loader_artifacts.py` and `tests/calibration/test_loader_pining.py`.

### Task 2: The upload (spec 5.2)

**Files:** Modify `scripts/hf_jobs/stage.py`, `scripts/hf_jobs/__main__.py`, `scripts/hf_jobs/datasets.toml` (one entry). Test `tests/scripts/hf_jobs/test_stage.py` (its two tests of today go with `stage_corpus`), `test_datasets_fields.py` (one line of its map).

**Interfaces:** Produces:

```python
#: What the store takes of a staged folder. Everything else in it is a working file.
STORE_FILES = ("shards/{generation}/*.parquet", "_actions/*.parquet", "home_teams.json", "_corner_gk/*.parquet", "seasons.json")

def upload_store(name: str, folder: pathlib.Path, *, approved: Sequence[str], api: Any, lock_path: pathlib.Path = LOCK, say=print) -> dict: ...
# {"repo", "revision", "before", "files": {path: sha256}, "unequal": [path]} ; with no approval {"repo", "run_commit", "would_upload", "would_leave", "bytes"}
```

- [ ] **Step 1: Write the failing tests** with a fake API that keeps repositories in memory.

```python
def test_with_no_approval_it_uploads_nothing_and_makes_no_repository(): assert api.commits == api.made == [] and got["would_upload"] == 8
@pytest.mark.parametrize("state", ["unclean tree", "two generations", "another list than the manifest", "frames with no home team", "a home team with no frames",
    "frames with no actions", "actions with no frames", "no keeper input of a skillcorner match", "no keeper input of a statsbomb match", "no season",
    "keeper inputs with no record", "keeper inputs of another commit", "keeper inputs of an unclean tree", "keeper inputs of another list"])
def test_a_wrong_folder_is_refused(state): ...        # and the fake holds no commit
def test_a_repository_that_is_not_private_is_refused(): ...
@pytest.mark.parametrize("state, ok", [("head of the lock", True), ("empty, no lock entry", True), ("no repository, no lock entry", True),
    ("only .gitattributes, no lock entry", True), ("a head whose message names a hash of the record", True), ("a head with a hash that no record names", False), ("empty, with a lock entry", False), ("another head", False)])
def test_a_try_starts_from_these_states_alone(state, ok): ...
def test_the_first_upload_makes_a_private_repository(): ...
def test_one_commit_holds_everything_and_names_the_head_that_was_checked(): assert [c.parent for c in api.commits] == [head]   # the fake has no upload_folder
def test_a_head_that_is_not_the_commit_of_this_try_is_an_error(): ...   # another writer after the commit
def test_a_commit_that_the_hub_refuses_leaves_the_head_and_the_next_try_starts(): ...
def test_a_stop_after_the_commit_leaves_a_state_for_the_next_try(): ...   # the fake raises at the first listing after the commit
def test_two_stops_with_two_folders_leave_a_state_for_the_next_try(): ...
def test_gitattributes_is_no_file_too_many(): ...
def test_working_files_stay_behind(): assert not {f for f in api.files if f.startswith("_home/") or f.endswith((".sha256", ".checksummed"))}
def test_a_second_staging_with_one_match_more_leaves_one_generation_and_record_takes_it(): ...
def test_the_files_of_a_match_that_left_are_named_first_and_then_gone(): ...   # with no approval `would_leave` holds their paths
def test_a_file_at_the_root_that_the_folder_does_not_hold_goes_out(): ...
def test_a_file_on_the_hub_that_the_folder_does_not_hold_is_an_error(): ...   # the fake keeps one
def test_an_unequal_hash_is_an_error_and_the_next_try_may_start(): ...   # the record is written, the exit code is 1
```

- [ ] **Step 2: Run them.** Expected: `ImportError` for `upload_store`.
- [ ] **Step 3: Implement.** One `create_commit` call, with `parent_commit` set to the head that was checked. Its operations are one `CommitOperationAdd` for each file of `STORE_FILES` in the folder, and one `CommitOperationDelete(path, is_folder=False)` for each other file of that head, at the root too, but not `.gitattributes`. **`upload_folder` is not used:** with `hf_xet` it makes several commits (the last upload of `corners` made eight), and the parent and the deletes go with the first one alone. After the call the head of the repository must be the `oid` that the call gave back. So the check sees one new commit, and no other writer. The checks of the folder run before the first call of the API. The record is a list of tries. Before the commit a try gets the repository, the head, `run_commit`, the generation, each path with its sha256, and the hash of that list. The message of the commit is `store <name>: <that hash>`. After the check the try gets the new head and the files that are unequal, too many or missing. The entry `[datasets.tracking]` goes into `datasets.toml` here, without a selection. Three tests are red from here to Task 9 (the table below), and any other red in part one is a stop. The map of `test_committed_declarations_carry_the_spec_values` gets its line for `tracking` here. The remote hash of a large file is `lfs.sha256`. For a small file compute the git blob hash of the local bytes and compare it with `blob_id`: so nothing is fetched. The record goes to `<folder>/../uploaded_<name>.json`. The command is `_upload` in `__main__.py`, beside `_record`.
- [ ] **Step 4: Run them** with `.venv` on both pandas and with `.venv-hfjobs`. Then check the names and arguments of the four API calls against the installed `huggingface_hub` by `inspect.signature`. Expected: each argument is there.

**The known reds of part one.** The store has no entry in the lock until `record` has run. Found in memory with the entry added (`m38_reds`). All three are in `tests/scripts/hf_jobs/test_datasets_lock.py`.

| Test | Message |
|---|---|
| `test_every_campaign_dataset_is_locked` | `AssertionError` at `assert set(lock) == set(D.declared())`: the one extra item is `tracking` |
| `test_every_staged_dataset_records_its_providers_id_kinds` | ``KeyError: "dataset 'tracking' has no staging record; run `python -m scripts.hf_jobs datasets record tracking`"`` |
| `test_the_toy_id_profile_matches_every_staged_provider` | the same `KeyError` |

The review paper of part one and the question of the gate of step 2 name these three.

### The scripts of the staging (scratch)

- [ ] **Step 1: The script for the folder of raw files.** Write `c10/stage/raw_one.py` (scratch). It is an act on the raw data, so it runs behind the gate of the staging run alone. It makes hard links from the three places of today into one folder `<raw>/<provider>/<match>/`. Where a match is at two places, its files are equal by hash, else stop. It counts matches and files, and it writes nothing into the three places. The four lists of the last staging go beside the matches as `<provider>/matches.json`.
- [ ] **Step 2: The run script** `c10/stage/stage_c10.sh` (scratch) holds the first two commands of spec 5.3 as they stand there, with `--dataset tc3 corners`, and these checks before them: a clean clone of the commit; the list of packages has the hash 7146c4e12b84a4ca; free disk above 100 GB. **The network is closed after the clone,** as in the last staging: no token in the environment, and each request goes to a closed port. So a missing raw file stops the run, and nothing is fetched.
- [ ] **Step 3: The comparison script** `c10/stage/compare_store.py` (scratch). It hashes every file of the new store and reads the five records in `nc/c10/hash_4166/`. Expected: 2,586 frame and action files and 895 keeper inputs of SkillCorner by hash; 327 keeper inputs of StatsBomb by their values, with the ids as text; `home_teams.json` and `seasons.json` by their entries; 3,810 in all. It prints counts and no match id, and it writes the hash of the list of all hashes. **Show that it can fail:** run it on a folder of three copied files, one with one byte changed, and on one StatsBomb file with one changed id. Expected: one unequal each.

### The review of part one (spec section 8, step 1)

- [ ] **Step 1:** The changed test files by path on both pandas, and the lint trio. Then the review paper for A, B and the supervisor: the diff of Tasks 1 and 2, the three scripts above, the three known reds, and the part of `tests_gone.md` that Task 2 made. Fix or answer every finding before the gate.

### The staging run and the upload (spec section 8, steps 2 to 4)

- [ ] **Step 1: Gate: commit and push** to the throwaway branch `ci/one-store-stage`. The commit holds Tasks 1 and 2. After the push the work goes back to the feature branch, as "The commits" says. The question names the three known reds. The throwaway branch stays as it is, because the clone on the DGX and the record of the staging name its commit.
- [ ] **Step 2: Gate: staging run.** The question names three acts on the DGX: the clone of the commit, the folder of raw files, and the two commands with their times: about 42 minutes with 10 parts, about 47 with 9 (computed, 42 × 10 / 9), and 16 minutes for the keeper inputs. Then go on with Task 3. No step waits for the DGX.
- [ ] **Step 3: Read the end.** Expected: 1,293 matches, one generation, one commit, and `compare_store.py` with 0 unequal. **An unequal file stops the line:** the supervisor hears it, and no change and no new run starts without the owner's word.
- [ ] **Step 4: Gate: upload** to `karstenskyt/hf-refit-tracking`. The dry print goes into the question: what goes in and what goes out, bytes, the commit of the folder, the repository, and that it is private. Expected after it: one new commit, 3,810 files, 0 unequal, and no other file on the Hub. **Not proven before the act: that the Hub takes 3,810 files in one commit.** The client documents a limit of 25,000 large files for one commit, and the Hub recommends fewer than 100. The largest commit of our last uploads had 1,479 operations (250 files in, 1,229 out). The question says this. A refused commit leaves the head as it was, and then the line stops: the supervisor hears it, and several commits would be a change of the spec.

## Phase B: the code that reads the store

### Task 3: A selection in the declaration and in the lock (spec 3.1 to 3.3)

**Files:** Modify `scripts/hf_jobs/datasets.py:36-165` and `:241-358`, `scripts/hf_jobs/__main__.py`. Test `tests/scripts/hf_jobs/test_datasets_fields.py`, `test_datasets_lock.py`. The real `datasets.toml` and lock do not change here: the tests write their own.

**Interfaces:** Produces:

```python
@dataclasses.dataclass(frozen=True)
class Declared:
    ...
    of: str | None = None          # a selection's store
    @property
    def store(self) -> str: ...    # of, or its own name


def record_selection(name: str, match_ids: Mapping[str, Sequence[str]], *, policy, lock_path=LOCK, now=None) -> dict: ...
```

A selection's lock entry: `of`, `stems` (sorted), `stems_sha256`, `n_units`, `identity`, `public_ids`, `recorded_at`. `locked(selection)` gives the record of the store with the units of the list, `n_units`, `identity`, `public_ids`, `recorded_at` and `stems_sha256` of the selection, and the id kinds of its providers. It counts the number and the hash from the units that it hands out, and it refuses an entry whose stored number or hash differs. So the hash that the stage token takes is the hash of the matches that a reader gets.

- [ ] **Step 1: Write the failing tests.**

```python
@pytest.mark.parametrize("key", ["repo", "kind", "access", "read_concurrency"])
def test_a_selection_with_a_field_of_the_store_is_refused(key): ...
def test_a_selection_of_an_unknown_store_is_refused(): ...
def test_a_selection_of_a_selection_is_refused(): ...
def test_a_selection_takes_the_repository_and_the_kind_of_its_store(): ...
def test_the_composed_record_has_every_key_of_a_flat_record(): assert set(flat) <= set(composed)
def test_a_match_that_the_store_does_not_hold_is_refused_at_the_read(): ...   # a lock edited by hand
def test_a_match_that_the_store_does_not_hold_is_refused_at_the_write(): ...  # the lock file keeps its bytes
@pytest.mark.parametrize("field", ["n_units", "stems_sha256"])
def test_an_entry_whose_number_or_hash_is_not_that_of_its_list_is_refused(field): ...   # at the read
def test_recording_the_store_keeps_every_list(): assert lists_after == lists_before
def test_recording_the_store_without_a_match_of_a_selection_is_refused(): ... # the lock file keeps its bytes
def test_recording_a_selection_changes_that_entry_alone(): ...
def test_a_selection_is_not_recorded_without_a_file(): ...
def test_a_store_is_not_recorded_with_a_file(): ...
def test_each_selection_is_checked_against_its_own_provenance(): ...          # record of the store, and of the selection
def test_a_store_with_the_access_download_is_refused(): ...                   # when a selection names it
def test_id_kinds_refuses_a_selection_and_the_lock_keeps_its_bytes(): ...
```

- [ ] **Step 2: Run them.** Expected: fail with `KeyError: 'repo'` or no refusal.
- [ ] **Step 3: Implement.** `record` measures the store and then makes each entry with `of == name` again from its own `stems`. Every check runs before the one write of the lock. `record_selection` calls no API.
- [ ] **Step 4: Run both files** on both pandas. Expected: pass.

### Task 4: The folder, the mount, the token, the adoption (spec 3.4, 3.6, 3.7)

**Files:** Modify `scripts/_driver_sources.py:82`, `scripts/hf_jobs/campaign.py:195-217`, `scripts/_stages.py:459-480`, `scripts/hf_jobs/adopt.py:393-410`, `scripts/hf_jobs/preflight.py:198-240`. Test `tests/scripts/test_driver_sources.py`, `tests/scripts/test_stage_contract.py`, `tests/scripts/hf_jobs/test_campaign.py`, `test_adopt.py`, `test_preflight.py`, `test_hf_driver.py`.

- [ ] **Step 1: Write the failing tests** over a fixture with one store and two selections.

```python
def test_a_selection_is_read_from_the_folder_of_its_store(): assert S.dataset_dir("/d", "part") == Path("/d/store")
def test_a_dataset_with_no_record_keeps_its_own_folder(): assert S.dataset_dir("/d", "toy") == Path("/d/toy")
def test_two_selections_of_one_store_are_one_mount(): assert [m.name for m in C._mounts(("part", None, "other"))] == ["store"]
def test_the_mount_limit_counts_the_store(): ...   # two fits with two selections, mount_cap 1: one job in the first step
def test_another_list_at_the_same_revision_gives_another_token(): assert a["revision"] == b["revision"] and token(a) != token(b)
def test_the_token_of_a_dataset_that_is_no_selection_is_unchanged(): assert _dataset_identity({"dataset": "sb_open"}, None) == <the dict of today, written out>
def test_a_job_that_read_another_list_is_refused(): assert any("another list" in v for v in bad)
def test_preflight_lists_a_store_once(): assert api.listed == ["o/store"]
@pytest.mark.parametrize("name", ["part", "no_such"])
def test_a_mount_limit_under_a_name_that_no_job_mounts_is_refused(name): ...
def test_a_choice_that_does_not_mount_a_limited_store_is_no_error(): ...
```

- [ ] **Step 2: Run them.** Expected: fail, each on its own assertion.
- [ ] **Step 3: Implement.** `_dataset_identity` adds `stems_sha256` when the record has `of`. `_mounts` keys on `declared()[name].store`. The refusal of a limit under a wrong name stands in `load_campaign`: it reads the whole file, before a choice. `check_datasets` maps the names to stores, and it still calls `locked(name)` for each name, because that call finds a match that the store does not hold. `driver.py` does not change: its count reads the name of the mount.
- [ ] **Step 4: Run the changed files** by path, both pandas. Expected: pass.

### Task 5: The probe in the flat layout (spec 3.6)

**Files:** Modify `scripts/train_xcross_attempt.py:270-330`, `scripts/_toy_corpora.py:334-360`, `:655-672`, `scripts/_driver_sources.py:232-249`. Test `tests/scripts/test_train_xcross_attempt.py`, `test_driver_sources.py`, `test_toy_corpora.py`, `test_dataset_read_audit.py`, `test_corpus_driver_resilience.py`. Read `test_parity_xcross_attempt.py`, `test_integrity_counters.py`, `test_expect_variant_wiring.py` and `test_xcross_no_cohort_refusal.py`: they build the toy probe.

- [ ] **Step 1: Write the failing test.**

```python
def test_the_probe_rows_of_the_flat_layout_are_those_of_the_old_one(tmp_path):
    probe = build_xcross_probe_corpus(tmp_path / "data" / "probe", n_games=2, episodes=1)
    assert (probe / "home_teams.json").is_file() and len(list((probe / "shards").glob("*/*.parquet"))) == 2
    assert [r.mid for r in xc._probe_refs(ctx)] == ["gradientsports-200", "gradientsports-201"]
    assert (rows_hash, record_hash) == (<probe_before.py>, <probe_before.py>)
```

- [ ] **Step 2: Run it.** Expected: fail, no `home_teams.json`.
- [ ] **Step 3: Implement.** The toy writes the flat layout. `_probe_refs` and `_extract_refs` become one function over the parameter name. `_load_match` takes the home map of the data set that the reference names. `staged_pergame_refs` and `build_pergame_corpus` go with their tests and with their names in the two registries.
- [ ] **Step 4: Run the five changed files and the four that build the toy probe,** by path, both pandas. Expected: pass. **If a hash differs, stop:** the claim of spec 3.6 is then false on the toy data.

### Task 6: The choice of the fits (spec 4.2)

**Files:** Create `scripts/hf_jobs/campaigns/refit.toml`, beside the seven files. Modify `scripts/hf_jobs/campaign.py:176-186`, `:427-438`, `scripts/hf_jobs/driver.py:547`, `:571-576`. Test `tests/scripts/hf_jobs/test_campaign.py`, `test_hf_driver.py`, `test_preflight.py`.

**Interfaces:** `select_jobs(c, value) -> Campaign` keeps its name. `Campaign.selection` holds the sorted `job-tier/variant` of each fit that the value takes, and `None` for `all`. So the report of `preflight` names the fits, and two values that take the same fits have one report.

- [ ] **Step 1: The file, and the arguments of today.** `refit.toml` comes from `c10/map/one_campaign.toml`, without each line that equals a default and without the table `[campaign.mount_cap_by_dataset]`: the store has no limit of its own. The line `mode` stays until Task 7, because the reader of today needs it. Then run `c10/build/args_after.py` (scratch) with the new file beside the seven. Expected: 75 of 75 fits have the module and the arguments of `before.json`, and the hash of the 25 is `5dcbb51aa86f6200`. `test_hf_per_model_characterization.py` has no hash for the new file until Task 9.
- [ ] **Step 2: Write the failing tests.**

```python
@pytest.mark.parametrize("value, n", [("ghost_gk", 5), ("xshot_occurrence", 4), ("xshot_occurrence-public", 2),
    ("ghost_gk-owner/sweeper", 1), ("ghost_gk-owner/sweeper,xsuccess", 2), ("all", 25)])
def test_a_choice_takes_these_fits(value, n): ...      # and each instance equals the one of the whole file
@pytest.mark.parametrize("bad", ["", "ghost_gk,", "no_such", "ghost_gk-public", "ghost_gk-owner/no", "ghost_gk/sweeper",
    "ghost_gk,ghost_gk", "ghost_gk,ghost_gk-owner/sweeper", "all,ghost_gk"])
def test_a_choice_refuses_a_bad_value(bad): ...
def test_the_names_hold_no_hyphen_and_no_slash(): ...  # each job, tier and variant of refit.toml matches [a-z0-9_]+
@pytest.mark.parametrize("command", ["preflight", "launch", "resume", "status", "cancel", "retrieve", "verify", "adopt", "compare"])
def test_a_command_on_fits_needs_the_choice(command): ...   # exit 2, and no API is made
@pytest.mark.parametrize("command", ["prune", "publish"])
def test_a_command_on_no_fit_refuses_the_choice(command): ...
@pytest.mark.parametrize("replica", [None, 2])
def test_cancel_leaves_the_other_variants_alone(replica): ...
```

```python
# test_preflight.py, test_hf_driver.py
def test_the_report_names_the_chosen_fits(): assert report["selection"] == ["ghost_gk-owner/sweeper"]
def test_two_spellings_of_one_choice_share_a_report(): assert report_rel(by_job) == report_rel(by_fits)
def test_all_gives_a_report_with_no_list(): assert report["selection"] is None
def test_the_launch_of_another_variant_than_the_checked_one_is_refused(): ...
```

- [ ] **Step 3: Run them.** Expected: fail. The test of `cancel` fails because the job of the other variant is stopped too: the fault of today.
- [ ] **Step 4: Implement.** `cancel` compares the labels `run_key` (without a final `-r<N>`) and `variant` with those of the chosen instances. With `all` it stops every job of the commit, as today.
- [ ] **Step 5: Run the three files** by path, both pandas. Expected: pass.

### Task 7: One file, the mode, `prune` (spec 4.1, 4.3, 4.4)

**Files:** Modify `scripts/hf_jobs/campaigns/refit.toml` (the line `mode` goes). Remove the seven files. Modify `campaign.py` (`mode` goes), `adopt.py:787-835`, `driver.py`, `prune.py:32-110`. Test: `test_hf_per_model_characterization.py`, `test_campaign.py`, `test_campaign_arms.py`, `test_campaign_cycle1.py` (it becomes `test_campaign_refit.py`), `test_campaign_recipes.py`, `test_datasets_fields.py`, `test_adopt.py`, `test_adopt_folders.py`, `test_adopt_shipped_arm.py` (it writes a file with `mode`), `test_hf_driver.py`, `test_plug_and_play.py`, `test_prune.py`, `tests/test_artifact_manifest.py` (`mode` joins the observed fields), `tests/scripts/_refit_way.py`, `test_open_data_snapshot.py`, `test_toy_corpora.py`, `test_train_receiver_model.py`, `test_train_xg.py`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_the_file_and_the_manifest_name_the_same_fits():
    assert {fit: dataset} of the manifest artifacts == the same of refit.toml without REST
    # REST = {"xg-public/default", "xg-public/women", "build_territory_ranking_census-public/default", "validate_corner_gk-owner/default"}
def test_the_loaded_settings_are_these():
    assert (c.name, c.concurrency_cap, c.attempts, c.launch_batch, c.mount_cap, c.storage_limit_bytes) == ("refit", 25, 3, 16, 25, 10**12)
    assert c.mount_cap_by_dataset == {}
def test_the_file_states_no_default(): ...            # each key of [campaign] differs from the default of its field, or has none
def test_a_file_with_a_mode_is_refused(): ...
def test_verify_needs_a_mode(): ...                   # exit 2
def test_the_report_of_verify_names_its_mode(): assert _read_json(staging / "verify.json")["mode"] == "refit"
def test_adopt_refuses_a_report_with_no_mode(): ...
def test_adopt_writes_the_mode_into_the_record_and_the_draft(): assert entry["mode"] == "refit" and "refit" in draft
def test_the_longest_fit_is_the_first_instance(): assert (first.job, first.tier) == ("xsuccess", "public")
def test_the_listing_of_prune_names_the_campaign_of_each_store(): ...
def test_prune_lists_a_store_of_an_old_campaign_name(): ...
def test_a_running_job_under_an_old_name_protects_its_commit(): ...
@pytest.mark.parametrize("name", ["_campaign", "_staged", "_canary", "refit-abc-ghost_gk-owner", "x-0123456-no_such_job-owner"])
def test_a_folder_that_is_no_run_store_is_never_listed(name): ...
```

- [ ] **Step 2: Run them.** Expected: fail.
- [ ] **Step 3: Implement.** The pattern of `prune` is campaign `[a-z0-9_]+`, commit 7 hex, a job of the registry, tier `[a-z0-9_]+`, and a final `-r<N>` or none. `_live_commits` asks for each campaign name in the listing. `_refit_way.refit_instances` gives each fit of the one file that has an artifact in the manifest: 21 fits of 11 trainers. The test of the way to adoption asserts these 11.
- [ ] **Step 4: Turn the tests that load an old file.** Each keeps its assertion and loads `refit.toml`. `test_tf46_refit_holds_exactly_the_six_refit_instances` goes: its place is the test against the manifest. Each assertion that goes gets its line in `tests_gone.md`.
- [ ] **Step 5: Run every changed file** by path, both pandas. Expected: pass, but the hash of the instances, which Task 9 sets.
- [ ] **Step 6: Read the bucket** (a listing, no delete): `campaign refit.toml prune`. Expected: 84 stores, or the difference is explained before Task 9.

### Task 8: The texts

- [ ] **Step 1: The how-to.** `docs/howto/hf-jobs-training.md`: the store and its selections; the staging with the four commands of spec 5.3, the variable of a run with no network, and the time of one run; the campaign file; the choice; `verify --mode`; `prune`. `compute-pipelines.md:130`: the reader that is left.
- [ ] **Step 2: One amendment of ADR-128,** 16 to 25 lines: the decision, the hash of the list at two places, what goes, what a selection costs (the lines of the lock), and **the record of the proof** (spec 9): the revision and the generation of the store, the staging commit, d73014a1 and 4995c894, the four counts, and the hash of the list of all hashes.
- [ ] **Step 3:** The spec and this plan go into `docs/superpowers/`, so the tree of the CI run is the tree of the commit. `CHANGELOG.md` `[Unreleased]`, the skill, the comment heads of `datasets.toml` and `materialize_tc3_frames.py`, the relation in `docs/c4/architecture.dsl:231` with the rendered page.

## Phase C: the switch and the proof

### Task 9: The store in the lock (spec section 8, step 5)

It needs the upload of Phase A.

**Files:** Modify `scripts/hf_jobs/datasets.toml`, `datasets.lock.json`, `datasets.py`, `preflight.py`, `scripts/materialize_tc3_frames.py`. Remove `scripts/hf_jobs/repackage.py`, `tests/scripts/hf_jobs/test_repackage.py`. The switch breaks nine tests of today. Eight were found by a run of eight test files with the new declaration in memory (`m39_switch`), and the ninth by the import. That run shows one red more, `test_every_staged_dataset_records_its_providers_id_kinds`. It is no effect of the switch, and it is green after it: the stand-in for the store had the id kinds of `corners` alone, and the provider of the probe is not in them. With the id kinds of each provider, as `record` measures them, the test is green (`m43_kinds`). Each keeps its purpose:

| Test | After the switch |
|---|---|
| `test_datasets_lock.py`: `test_every_campaign_dataset_is_locked` | the same two assertions on `D.locked(name)`, the composed record, for each declared name |
| `test_datasets_lock.py`: `test_pergame_name_matches_the_repackage_tool` (its import stops the whole file) | it goes with the tool. The names stay pinned by `test_expected_identity_uses_the_trainer_function` and by the match names of the test of Task 5 |
| `test_datasets_fields.py`: `test_committed_declarations_carry_the_spec_values` | the line for `tracking` is there since Task 2. No other line changes |
| `test_datasets_fields.py`: `test_staged_repos_exempt_only_the_upstream_open_source` | the repository of `tc3` is `karstenskyt/hf-refit-tracking` |
| `test_datasets_fields.py`: `test_campaign_preflight_refuses_public_staged_repo` | the refused repository is the store, and the detail names `tracking` |
| `test_datasets_fields.py`: `test_every_locked_dataset_still_classifies` | it reads `D.locked(name)`, and its set is the store and the six selections |
| `test_campaign_recipes.py`: `test_instance_recipe_args`, `test_a_driver_job_gets_its_second_dataset` | the mount is `tracking`, and the argument stays `--pool-dataset tc3` |
| `test_campaign_refit.py`: `test_a_staged_dataset_instance_fails_loud_without_its_dataset` | the access comes from `declared()[name]`, and no more from the name of the mount |

One more would stay green and hold less: `test_the_private_data_of_every_run_is_in_the_1_tb_space` counts six repositories. It then asserts the exact set: the store and the snapshot of the open data. A tenth red is a stop. `tests_gone.md` gets each line of this table.

- [ ] **Step 1:** The entries of `datasets.toml` as spec 3.1 has them. The kind `pergame` goes from `KINDS`, `record`, `_unit_files`, `_unit_provider` and `preflight`, with `repackage.py`, `test_repackage.py` and the branch of Task 1.
- [ ] **Step 2: Write the six lists** as files in scratch from the lock of `git show 51003473:scripts/hf_jobs/datasets.lock.json`. Take the six old entries out of the lock. Run `datasets record tracking`, then `datasets record <selection> --match-ids-json FILE` six times.
- [ ] **Step 3: Write the test that keeps the lists.**

```python
#: The number and the hash of each selection's list on 2026-12-29. A changed list changes the matches of a fit: change it here too.
_LISTS = {"tc3": (179, "..."), "xshot115": (115, "..."), "xshot17": (17, "..."), "corners": (1229, "..."), "sb360": (30, "..."), "xcross_probe": (2, "...")}
def test_each_selection_keeps_its_list(name):
    stems = [u["stem"] for u in D.locked(name)["units"]]      # what a reader gets, and no stored field
    assert (len(stems), stems_sha256(stems)) == _LISTS[name]
```

The hashes come from `before.json` of Task 0, and not from the new lock. Expected: pass at once. Show that it fails on a copy of the lock with one match taken from `stems`, in two forms: with the stored number and hash left as they were (`locked()` refuses), and with both made new (the assertion fails).

- [ ] **Step 4: The proof 6.1.** `c10/build/compare_lock.py` (scratch) compares each composed record with the entry of 51003473, field by field. Expected: the table of spec 6.1, and nothing else unequal. Check that no artifact of the manifest names the corpus `xcross_probe`.
- [ ] **Step 5: The proof 6.3.** `args_after.py` again. Expected: 75 of 75, `5dcbb51aa86f6200`. Then put the one hash for `refit.toml` into `_CAMPAIGN` of `test_hf_per_model_characterization.py`.
- [ ] **Step 6: The size.** `git diff --numstat` by group, against the two stops.
- [ ] **Step 7: Every changed test file** by path, both pandas, and with `.venv-hfjobs`. Then the guards of the repository once by path. The lint trio with exit codes.

### Task 10: The reviews and the CI (spec section 8, step 6)

- [ ] **Step 1:** The review paper for A, B and the supervisor: the diff against 51003473, `tests_gone.md`, the results of the proofs. Fix or answer every finding. A disagreement of A and B goes to the owner.
- [ ] **Step 2: Gate: commit, push and draft** on `ci/one-store-full`. The full CI runs. A red goes to the supervisor with its cause. The question names one act more: `preflight` of Task 11 on the green commit, because it writes its report into the private bucket: `karstenskyt/hf-refit-scratch`, `_campaign/refit/<commit7>/preflight-jobs-<digest>.json`. The digest is that of the chosen fits, so the question holds the whole path.

### Task 11: The proof run (spec 6.4, 3.7)

- [ ] **Step 1:** `campaign refit.toml preflight --jobs <the six fits>` on the green commit, with the yes of Task 10, step 2. Expected: seven checks pass. Then `launch --dry-run`, which writes nothing, and one line of scratch code over `campaign.instances()`: the dry run prints no mount. Expected: `tracking` is the one mount of each of the six.
- [ ] **Step 2: Gate: job launch.** The question names the six fits, about 87 jobs, 4.33 job hours and $0.13 from the last runs, and that nothing of it ships.
- [ ] **Step 3: Read the mounts** at the end with `m33_mounts_by_repo.py`: the mount faults that name `tracking`, and the mounts that started while 19 or more jobs ran. 0 to 2 faults: the default stays. 3 or more: stop, and tell the supervisor. The builder changes nothing of the rule after the launch.
- [ ] **Step 4: Gate: download** of the results. Then `verify --mode rematerialize` for the driver first, because `compare` reads the row of the driver from `verify.json`. Then `compare` with the three baseline folders in the order of the table. It takes the last folder that holds a fit, and two of the six fits stand in two folders. Check the `baseline_run_key` of each row before its result. Expected: three identical and the driver passes. For xShot and xCross `compare` names `metrics.json`. `c10/build/time_source.py` (scratch, written before the launch) then shows that `n_actions_by_time_source` has the values of spec 6.4 and that nothing else differs. **Any other difference stops the line:** the supervisor hears it, and no change and no new run starts without the owner's word.

| `--baseline`, in this order | Fits of it | `baseline_run_key` |
|---|---|---|
| the fetched jobs of `12df2a9` | `receiver_model-owner/default` | `cycle6_refit-12df2a9-receiver_model-owner` |
| the fetched jobs of `d004c73` | `xshot_occurrence-public/default` | `exact_filter_refit-d004c73-xshot_occurrence-public` |
| | `xcross_attempt-sc_extended/default` | `exact_filter_refit-d004c73-xcross_attempt-sc_extended` |
| the fetched jobs of `2458e9d`, last | `ghost_gk-owner/sweeper` | `keeper_save_refit-2458e9d-ghost_gk-owner` |
| | `gk_retention-owner/default` | `keeper_save_refit-2458e9d-gk_retention-owner` |

### Task 12: The commit, the pull request, the merge (spec section 8, steps 9 to 12)

- [ ] **Step 1:** `/final-review` and `/c4` on the finished tree, each with a written record.
- [ ] **Step 2: Gate, if so: commit and push to the draft.** If Task 11, a review, `/final-review` or `/c4` changed the tree since the last green run, the changed tree gets its own CI run. Then Step 1 reads the change once more.
- [ ] **Step 3: Gate: commit.** First the way back to the feature branch. Before the question, `git write-tree` gives the tree of the last green run. If not, Step 2 comes first. The question names the lines by group, and that the cycle has one commit.
- [ ] **Step 4: Gate: push and pull request.** The pull request holds one commit. The full CI runs on it.
- [ ] **Step 5: Gate: merge,** when the CI is green.
- [ ] **Step 6: The tidy-up dialog,** after the merge, when the record of the proof stands on `main`. Each delete is one line with place, count, size, what is lost and what stays: the six old data sets, the staged copy of 4.166.0, the old run stores by commit, the throwaway branches, one helper script on the DGX.

## What each part of the spec has

| Spec | Task |
|---|---|
| 3.1 to 3.3 | 3, 9 |
| 3.4, 3.5 | 4, 9 |
| 3.6 | 1 (home key), 4 (folder), 5 (probe) |
| 3.7 | 4, 11 |
| 4.1, 4.3, 4.4 | 7 |
| 4.2 | 6 |
| 2.4, 5.1, 5.2, 5.3 | 1, 2, 8 |
| 6.1, 6.3 | 0, 7, 9 |
| 6.2 | Phase A, staging run |
| 6.4 | 11 |
| 7 | in each task |
| 8, 9 | the gates; 12 |
