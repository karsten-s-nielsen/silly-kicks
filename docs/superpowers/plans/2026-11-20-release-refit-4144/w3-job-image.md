# W3: The job image (M2, O7, O36, N12) and the `xgboost-cpu` compare

Master plan: `../2026-11-20-release-refit-4144-plan.md` (its Global Constraints apply). Spec 5.7 and the gate rows of section 7 (image digest, build context).

Today a job starts from `python:3.12.14-bookworm@sha256:dbbe4ceb...` (`scripts/hf_jobs/launch.py:29`), clones the commit, and runs `pip install` of `uv` and `uv sync --frozen ... --extra train ... --group hfjobs` (`launch.py:231-246`). After this workstream, a job starts from the project's image, pinned by digest, which holds the locked dependencies. It clones the commit and runs from `PYTHONPATH`, and installs nothing.

Plan decision PD-3.1, the mechanism (A PLAN-A-03: an extra and a group in one `uv sync` would select both `xgboost` and `xgboost-cpu`, and both wheels write the `xgboost/` package):
- `pyproject.toml` gains a `cpu-jobs` group that holds only `xgboost-cpu==<the locked xgboost version>`. The `train` extra keeps `xgboost` for every other user (O7). The lock resolves both; they never install together.
- The CI workflow builds two images from one Dockerfile, with a build argument `XGB = xgboost | xgboost-cpu`:
  - `xgboost` image: `uv sync --frozen --no-install-project --extra train --group hfjobs`;
  - `xgboost-cpu` image: the same line with `--no-install-package xgboost`, then `uv sync --frozen --no-install-project --inexact --only-group cpu-jobs`.
- Each image is tagged `lock-<16 hex>-<xgb>` and labelled with the lock sha256.
- A CI step lists each built image's installed distributions (`uv pip list --format json` in the image). The `xgboost-cpu` image holds `xgboost-cpu` and no `xgboost`; the `xgboost` image holds `xgboost` and no `xgboost-cpu`.
- The release launches the `xgboost-cpu` image only if the M2 compare (Task 3.3) is bitwise for every consumer. Otherwise it launches the `xgboost` image (spec 5.7: "the image keeps `xgboost` until the owner rules"), and the owner rules.

### Task 3.1: The dependency group and the image build

**Files:**
- Modify: `pyproject.toml` (the `cpu-jobs` dependency group, holding only `xgboost-cpu==<the locked xgboost version>`; no conflict rule, because the two packages never install together: PD-3.1), `uv.lock` (regenerated with `uv lock`; the diff is reviewed: only the new group's entries change)
- Create: `docker/jobs.Dockerfile` (base `python:3.12.14-bookworm@sha256:dbbe4ceb97851e2e5fa83798b239811f871cb743b259ba3563737349f6bcfaa0`; label `org.silly-kicks.lock-sha256=<sha256 of uv.lock>`), `docker/jobs.dockerignore` (an allowlist: `*` excluded, then only `pyproject.toml`, `uv.lock` and `docker/`)
- Create: `.github/workflows/job-image.yml` (build on a push that changes `uv.lock`, `pyproject.toml` or `docker/`; build the two images of PD-3.1 and push them to `ghcr.io/karsten-s-nielsen/silly-kicks-jobs` with the tags `lock-<first 16 hex of the lock sha256>-xgboost` and `-xgboost-cpu`; write each image's installed-distribution list as a workflow artifact; permissions `packages: write`, `contents: read`; no secret mount. The package starts private; the owner sets it public once, at its first build (O36, O39; W8 Task 8.2))
- Test: `tests/test_job_image.py` (new)

- [ ] **Step 1: Write the failing tests:**
  - `test_each_image_package_set_equals_its_install_lines`: for each image, its installed distributions (the CI artifact) equal the set that its own install lines select from `uv.lock`: the `xgboost` image = `uv export --frozen --no-hashes --extra train --group hfjobs`; the `xgboost-cpu` image = that set without `xgboost`, plus `uv export --frozen --no-hashes --only-group cpu-jobs` (CI only; the local run reads the Dockerfile's two install lines);
  - `test_image_build_context_is_the_allowlist` (N12): `docker/jobs.dockerignore` admits only `pyproject.toml`, `uv.lock` and `docker/`; the Dockerfile has no `--mount=type=secret` and no `ARG` that names a token;
  - `test_dockerfile_base_is_pinned_by_digest`;
  - `test_workflow_pushes_only_from_ci` (the workflow is the only file that names the registry with a push; its permissions are `packages: write` and `contents: read`);
  - `test_xgboost_cpu_version_equals_xgboost_version` (from `uv.lock`);
  - `test_cpu_image_installs_xgboost_cpu_not_xgboost` and `test_xgb_image_installs_xgboost_not_xgboost_cpu` (CI only: they read the installed-distribution list of each built image, written by the workflow as an artifact; the local run reads the Dockerfile's two install lines).
- [ ] **Step 2:** Run `pytest tests/test_job_image.py -q`. Expected: FAIL.
- [ ] **Step 3:** Write the files; regenerate `uv.lock`.
- [ ] **Step 4:** Run the test file. Expected: PASS. The `docker build` itself runs only in CI (no local build: the AI-PC limit).

### Task 3.2: Launch from the image (no install at job start)

**Files:**
- Modify: `scripts/hf_jobs/launch.py` (`IMAGE` becomes the resolved project image `ghcr.io/karsten-s-nielsen/silly-kicks-jobs@sha256:<digest>`; `job_command` keeps the clone and the commit check, drops the `pip install` and `uv sync` lines, and runs with `PYTHONPATH=/work`), `scripts/hf_jobs/image.py` (new: `resolve_image(lock_sha256: str, xgb: Literal["xgboost", "xgboost-cpu"], *, registry_api) -> str` returns `name@sha256:<digest>` for the tag `lock-<16 hex>-<xgb>`; `release_image(lock_sha256, *, compare_verdict, registry_api) -> str` picks `xgboost-cpu` only on a bitwise verdict, else `xgboost`; `read_image_label(ref) -> str`), `scripts/hf_jobs/preflight.py` (a check that the image's lock label equals the sha256 of the commit's `uv.lock`)
- Modify: `scripts/_provenance.py` (`IMAGE_ENV` records the resolved digest)
- Test: `tests/scripts/hf_jobs/test_launch.py`, `tests/scripts/hf_jobs/test_image.py` (new), `tests/scripts/hf_jobs/test_preflight.py`

- [ ] **Step 1: Write the failing tests:** `test_job_command_has_no_install` (no `pip install`, no `uv sync`); `test_job_command_runs_from_pythonpath`; `test_launch_uses_the_image_digest` (an image reference without `@sha256:` is refused); `test_resolve_image_reads_the_lock_tag`; `test_preflight_refuses_a_stale_digest` (the label differs from the commit's lock hash; this is also the section 7 gate `test_gate_image_digest_equals_the_lock`, W2 Task 2.8); `test_provenance_records_the_digest`.
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS).

### Task 3.3: The `xgboost-cpu` compare (M2; spec 5.7, audit section 11)

**Files:**
- Create: `scripts/hf_jobs/xgb_image_compare.py` (an ADR-128 `PIPELINE`, registered; one unit per consumer; each unit fits the consumer on its production stage input under both images and writes the two boosters' JSON and the two prediction arrays)
- Create: `scripts/hf_jobs/campaigns/xgb_image_compare.toml`
- Test: `tests/scripts/hf_jobs/test_xgb_image_compare.py` (new)

The consumers (audit section 11, M2): the xShot and xCross study, cv and fit; the xsuccess HPO and fit (8 M-row units); the VAEP learners; the calibration objectives; and every other trainer that imports xgboost. The plan lists them by a scan: `git grep -l "import xgboost\|from xgboost" -- scripts silly_kicks` on the branch, each file a consumer row in the campaign file.

- [ ] **Step 1: Write the failing tests:** `test_every_xgboost_importer_is_a_consumer_unit` (the campaign's unit list equals the scan); `test_compare_is_bitwise` (a toy fit under two fake images with equal output passes; one flipped bit fails); `test_a_failed_compare_keeps_xgboost` (the compare's verdict file says "keep xgboost" on any non-bitwise unit; `image.py` then resolves the `xgboost` image for a release launch, never the `xgboost-cpu` one, until the owner rules; launches are not blocked); `test_compare_runs_each_unit_in_both_images` (each consumer unit has one job in each image).
- [ ] **Step 2-4:** Run (FAIL), implement, run (PASS). The HF run itself is W8 step 3a.
