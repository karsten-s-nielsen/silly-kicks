# W2: The compute path (C1, H1, H3, H8, C2, H2, D1, D3, D4, H4, H6, D5) and the gates of section 7

Master plan: `../2026-11-20-release-refit-4144-plan.md` (its Global Constraints apply). Spec 5.1-5.6, 5.9, 7. Audit findings C1, C2, H1-H6, H8, D5; audit sections 3 (Phase 3, Phase 4) and 11 (the oracles).

Plan decisions (the spec leaves them to the plan; each is marked "Plan decision" for the reviewers):
- **PD-2.1 The shared pool.** C1's job-wide pool is a new `UnitAffinePool` in `scripts/hf_jobs/executor.py`, used in place of `InnerPool` for every `inner_parallel` stage. It has a fixed set of spawn children, one queue each. A unit leases free children; a child serves one unit at a time (unit affinity), so its prepared-fold cache holds one unit's folds. The worker runs several units of one stage at once, as threads that each lease from the pool. Threads only submit and wait; all compute is in the children, so the GIL does not limit it.
- **PD-2.2 The packing factor.** The number of unit threads per worker is the stage's `packing` entry of the cost record (W7), measured from the fold-time spread by the measurement run. Until the record has an entry, it is 2 (the audit: two units give 10 fold tasks on 8 slots).
- **PD-2.4 The fuse threshold.** A stage whose central cost is under 300 s fuses with the next stage of its instance (Task 2.6). 300 s is a starting value, above the measured median hand-off between stages (69 s, audit H6); the job start with the image is not measured yet. The measurement run records both, and the threshold moves into `costs.toml` as `fuse_below_s`, set to the measured hand-off plus job start, times 2.
- **PD-2.3 One extract.** A stage gains `shared: bool`. A shared stage's output lives under one campaign-wide store path keyed by its token, not under the instance; instances whose tokens are equal read one output, and the driver launches it once.

### Task 2.1: `UnitAffinePool` and the packed study job (C1, H3)

**Files:**
- Modify: `scripts/hf_jobs/executor.py` (`UnitAffinePool`; `worker_main` for an `inner_parallel` stage runs `packing` unit threads; the planner's `wmax` record names `slots` and `packing`)
- Modify: `scripts/_stages.py` (`Stage.inner_parallel` stages get the pool through `run_unit(..., pool=...)` as today; `plan()` reports `packing`)
- Test: `tests/scripts/hf_jobs/test_unit_affine_pool.py` (new)

**Interfaces:**
- Produces: `class UnitAffinePool(slots: int, *, cap_bytes: int | None = None, backend: str = "none", role: str = "pool", priority: Callable[[str], int] | None = None)` with `lease(unit_key: str, want: int) -> UnitLease` (blocks until at least one child is free; gives at most `want`), `UnitLease.map_keyed(fn, items, *, on_done=None) -> dict[str, Any]` (the `InnerPool.map_keyed` contract: callers combine with `ordered_values`), `UnitLease.release() -> None`; `slots = available_cpus()` (the cgroup CPU count).
- Produces: `available_cpus() -> int` in `scripts/hf_jobs/executor.py` (cgroup `cpu.max` quota over period, else `os.cpu_count()`).

- [ ] **Step 1: Write the failing tests:**
  - `test_pool_has_available_cpus_slots` (a fake cgroup file of `800000 100000` gives 8);
  - `test_a_child_serves_one_unit_at_a_time` (two leases never share a child while both are open; a child's role log names one unit between lease and release);
  - `test_unit_dispatched_when_a_slot_is_free_not_as_a_fixed_pair` (3 units, 8 slots, 5 folds each: the third unit starts as soon as one child is free);
  - `test_results_combine_in_sorted_key_order` (completion order shuffled; `ordered_values` equal to the serial result);
  - `test_priority_unit_leases_first` (the HPO key, by `priority`, gets free children before a waiting study unit);
  - `test_packed_job_equals_serial_bitwise` (a toy study with 3 units of 5 folds: best params and every trial value of the packed run equal the serial run, `W=1`, `packing=1`).
- [ ] **Step 2:** Run `pytest tests/scripts/hf_jobs/test_unit_affine_pool.py -q`. Expected: FAIL (`UnitAffinePool` not defined).
- [ ] **Step 3:** Implement. Each child runs `_inner_init` as today (the deterministic, single-threaded environment).
- [ ] **Step 4:** Run the test file and `tests/scripts/hf_jobs/test_executor*.py` by path. Expected: PASS.

### Task 2.2: The fold cache (H1)

**Files:**
- Modify: `silly_kicks/tracking/_xshot_occurrence_objective.py:91-98` and the matching fold code of `scripts/train_xshot_occurrence.py:777-797`, `scripts/train_xcross_attempt.py`, `scripts/train_xsuccess.py`
- Test: `tests/tracking/test_fold_cache.py` (new)

**Interfaces:**
- Produces: `FoldCacheKey = tuple[str, str, str, int, float, int]` = `(corpus_digest, rows_digest, plan_digest, fold, negative_subsample, seed)`; `prepared_fold(key: FoldCacheKey, build: Callable[[], PreparedFold]) -> PreparedFold` (per child, bounded to the leased unit: cleared on a new lease); `PreparedFold` holds the row slice, the same-seed subsample and the xgboost `QuantileDMatrix`.

- [ ] **Step 1: Write the failing tests:** `test_same_key_builds_once`; `test_changed_rows_digest_misses` (N11: a changed input cannot hit a stale entry); `test_cache_cleared_on_new_lease`; `test_cached_fold_gives_bitwise_equal_fit` (`n_jobs = 1`; the booster JSON of a fit on a cached fold equals a fit on a freshly built fold).
- [ ] **Step 2:** Run by path. Expected: FAIL.
- [ ] **Step 3:** Implement. xgboost keeps `n_jobs = 1`.
- [ ] **Step 4:** Run the file and the existing trainer test files that touch the objective, by path. Expected: PASS.

### Task 2.3: One extract per job type (H8)

**Files:**
- Modify: `scripts/_stages.py` (`Stage.shared: bool = False`, `ItemStage.shared`; `compute_tokens` and the store path of a shared stage), `scripts/hf_jobs/driver.py` (`decide` launches a shared stage once per token), `scripts/train_xshot_occurrence.py` and `scripts/train_xcross_attempt.py` (the extract is keyed on the superset build; `feature_set` leaves the extract key and becomes a prep-time column projection)
- Test: `tests/scripts/test_shared_extract.py` (new)

- [ ] **Step 1: Write the failing tests:** `test_four_instances_share_one_extract_token` (the 4 xShot instances of `tf46_refit.toml` give one extract token); `test_extract_token_changes_when_a_declared_input_changes` (N11; the 4.77.1 fence: a changed column set changes the key); `test_prep_projection_equals_the_old_per_instance_extract` (the prep output of each instance equals what the per-instance extract gave, column by column, on a fixture, with `detection_off` = SkillCorner and GS on the new side, since the old extract had no O40/O41 mask); `test_public_artifact_keeps_is_public_row` (ADR-038 / ADR-132); `test_driver_launches_a_shared_stage_once`.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 2.4: The cost record and derived sizing (C2, H2, H3, D1, D3, D4)

**Files:**
- Create: `scripts/hf_jobs/costs.toml` (in commit 1 it holds `[meta] state = "format-only"` and no stage; commit 2 writes the measured entries and `state = "measured"`, W8), `tests/fixtures/costs_fixture.toml` (a complete record for the tests), `scripts/hf_jobs/costs.py`
- Modify: `scripts/hf_jobs/driver.py` (`decide` takes the sizes from `costs.py`; `units_per_job_by_stage` goes), `scripts/hf_jobs/campaign.py` (`units_per_job_by_stage` leaves the campaign schema; a campaign file that sets it is refused with the reason), `scripts/hf_jobs/campaigns/tf46_refit.toml`, `scripts/hf_jobs/campaigns/cycle1.toml`
- Test: `tests/scripts/hf_jobs/test_costs.py` (new), `tests/scripts/hf_jobs/test_campaign.py`

**Interfaces:**
- Produces: `costs.toml` tables `[stage."<job>/<stage>"]` with `ratios = [r_short, r_median, r_long]`, `units = {"<unit key>" = {limit_s = ..., central_s = ...}}`, `profile = [share at trial 1, ..., share at trial n]` (study and HPO stages), `peak_rss_bytes`, `packing`, `host_ratio`, `measured_by = "<run key>"`; `[meta] state = "format-only" | "measured"` and `fuse_below_s`; and `[chain."<job>"]` with `central_s` (the critical chain).
- Produces: `load_costs(path) -> Costs`; `Costs.unit(job: str, stage: str, key: str) -> UnitCost` (`limit_s`, `central_s`); `Costs.stage(job, stage) -> StageCost`; `derive_sizing(costs: Costs, job: str, stage: str, keys: Sequence[str], *, limit_s: int, worst_ratio: float = 4.87, margin: float = 0.6) -> Sizing` (`units_per_job`, `n_jobs`); `MissingCostError(job, stage)`.

Sizing rule (spec 5.4 and 8 f): a job of a stage holds the most units, in sorted key order, whose summed limit costs over `packing`, times the ratio of the limits of spec 8 g (`worst_ratio`: 4.87 by default; the launcher passes the ratio that the launch gate takes), stay at or below 0.6 x the stage's limit; `n_jobs = ceil(n_units / units_per_job)`, never more than one job per unit unless a single unit alone fills the margin. "The limit" is the stage's `timeout_s`, else `DEFAULT_TIMEOUT_S` (7,200 s).

- [ ] **Step 1: Write the failing tests:** `test_units_per_job_fills_the_margin` (unit limit costs 600 s each, packing 2, limit 7,200 s: `floor(7,200 x 0.6 x 2 / (4.87 x 600))` = 2 units per job); `test_sizing_takes_the_ratio_it_is_given` (the same units with `worst_ratio` = 5.2: `floor(8,640 / 3,120)` = 2; with 9.0: `floor(8,640 / 5,400)` = 1); `test_long_unit_needs_timeout_s` (a unit of 2,000 s limit cost at 4.87 exceeds 0.6 x 7,200 s: the stage without `timeout_s` is refused); `test_missing_cost_raises_missing_cost_error`; `test_campaign_with_units_per_job_by_stage_is_refused`; `test_no_one_job_per_unit_to_the_cap` (ADR-128 2026-11-03 fix 1: 22 study units of 600 s give 11 jobs, not 22).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS). Remove the hand-set sizes from both campaign files.

### Task 2.5: Critical-path launch order (H4)

**Files:** Modify `scripts/hf_jobs/driver.py` (`decide` orders launches by the remaining central cost of each instance's chain, from `Costs`). Test: `tests/scripts/hf_jobs/test_launch_order.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_hpo_instance_launches_first`; `test_study_instances_before_short_stages`; `test_order_is_by_remaining_chain_cost` (after the HPO's extract finishes, its hpo stage still outranks a study job).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 2.6: Cheaper driver steps (H6)

**Files:** Modify `scripts/hf_jobs/driver.py` (`_cached_reader`: read an instance's plan again only when its bucket generation changes), `scripts/hf_jobs/executor.py` and `scripts/_stages.py` (a stage whose central cost is under 300 s runs in the job of the next stage of its instance, on the same box). Test: `tests/scripts/hf_jobs/test_driver_steps.py` (new).

- [ ] **Step 1: Write the failing tests:** `test_plan_read_once_per_generation`; `test_changed_generation_reads_the_plan_again`; `test_short_stage_fuses_with_its_next_stage`; `test_fused_stages_give_byte_equal_unit_outputs` (the outputs of a fused run equal the separate run).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 2.7: Cross-commit reuse with no stale reuse (D5, O8, N11)

**Files:** Modify the study, prep, cv, fit and hpo stages of `scripts/train_xshot_occurrence.py`, `scripts/train_xcross_attempt.py`, `scripts/train_xsuccess.py` (`cross_commit_version="<name>-1"` and `declare_inputs`, ADR-056). Test: `tests/scripts/test_cross_commit_identity.py` (new).

- [ ] **Step 1: Write the failing test** `test_each_declared_input_changes_the_identity_or_fails_the_gate`: for each of these stages, for each declared input and for each module the stage can run (from the stage's import closure), a mutation of it either changes `compute_tokens` or fails `test_compute_contract`; the 4.77.1 trap case (a changed upstream column with the same version) changes the identity.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 2.8: The gates of spec section 7 (G3)

**Files:** Create `tests/scripts/hf_jobs/test_resource_gates.py` and `tests/scripts/hf_jobs/test_resource_gates_meta.py`.

One gate test and one anti-rot meta-test per row of spec section 7. The meta-test runs the gate on a shim that breaks the rule and asserts that the gate fails.

| Gate test | Meta-test shim |
|---|---|
| `test_gate_few_big_jobs` | sizes 1 unit per job |
| `test_gate_long_unit_declares_timeout_s` | a stage with a long unit and no `timeout_s` |
| `test_gate_inner_parallel_fills_the_box` | a 5-slot pool on 8 CPUs |
| `test_gate_every_heavy_stage_has_a_cost_entry` (reads `tests/fixtures/costs_fixture.toml` while `costs.toml` is `format-only`, so CI is green on commit 1; reads `costs.toml` once it is `measured`; and asserts that the launch gate refuses every launch while the record is `format-only`) | a stage with no entry |
| `test_gate_cross_commit_identity` | a changed declared input with the same identity |
| `test_gate_image_digest_equals_the_lock` (W3) | a stale digest |
| `test_gate_critical_path_first` | a plan that launches a short stage before the HPO |
| `test_gate_plan_cache_and_fusing` | a changed generation with a cached plan; a short stage launched alone |
| `test_gate_one_extract_per_job_type` | two extracts with one build key |
| `test_gate_image_build_context` (W3) | a data path in the context; a secret mount |
| `test_gate_one_margin_rule` | a stage at 0.61 x its limit at the worst ratio |

- [ ] **Step 1:** Write each gate and meta-test pair.
- [ ] **Step 2:** Run the meta-tests on a shim before the gate exists. Expected: FAIL.
- [ ] **Step 3:** Wire each gate to the code of Tasks 2.1-2.7, W3 and W7.
- [ ] **Step 4:** Run both files by path. Expected: PASS.
