# The 4.144.0 Release Refit, Rebuilt: Implementation Plan (master)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline; the owner bans subagents). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the 4.144.0 release refit on a clean branch: the action-time repair, the compute-path fixes, Finding G, the HF move of 88 entry points, the job image, the watch tool, and the restage, with 3 commits at merge.

**Architecture:** The work splits into ten workstreams (W0-W9), one plan file each in `docs/superpowers/plans/2026-11-20-release-refit-4144/`. W0 runs first (measurements and owner data decisions). W1-W7 and W9 build commit 1 under TDD. W8 runs the checks of spec section 12 on the candidate commit and makes commits 2 and 3.

**Tech Stack:** Python 3.12, pandas, numpy, numba, xgboost (`n_jobs = 1`), pytest, ruff, pyright; HF Jobs (`cpu-upgrade`), the HF bucket and Hub datasets; GitHub Actions and GHCR; the DGX (aarch64) for staging and pining work.

**Spec:** `docs/superpowers/specs/2026-11-20-release-refit-4144-design.md`, r25 (sha256 `21639c5df955278e3c653ca30a8c88ef0d65fe33d1857f2ccb264c8e5f0a65e4`). A, B and C approved r5 (`c7240999...`). B and C checked the r6 wording (`9fed383a...`). C checked the one-line change to `0d65647e...` (his record V64). r7-r23 carry the plan reviews' spec points (O39-O62, the calibration job, the reading rule of 8 c, the oracle modes, the candidate records and their manifest); A, B and C approved r14 (the spec of record) and plan r9; r16 and plan r11 carried their CONSIDER notes, the short-round fixes and O52-O55; r17 and plan r12 carried the round-16 findings and O56; r18 and plan r13 carried the round-17 findings and O57-O58; r19 and plan r14 carried the round-18 findings and O59; r20 and plan r15 carried the round-19 findings and O60 (C approved spec r20); r21 and plan r16 carried the record of the stage of record in commit 1 (A, B and C approved spec r21); r22 and plan r17 carried the stage-record tests in both commit states (C R4144-PLAN-29) and O61 (R3's scope); r23 and plan r18 carried O62 (C R4144-SPEC-42) and the tracked-file population of the O61 test (B RF4-PLAN-24, A PLAN-A-22); r24 and plan r19 carried the eight manifest entries, the manifest change before verify and the adoption release of the corpus-widening design; r25 and plan r20 carry gk_completion's own pin (A SPEC-A-32), the corpus-guard tests of the adoption and the clean-checkout launches after the manifest change (C R4144-PLAN-31, R4144-PLAN-32); A, B and C approved spec r25; plan r21 names the registry of each provider in the commit-3 corpus-guard test (A PLAN-A-25, C R4144-PLAN-33) and the staging folder of a retrieve from the clean checkout, and goes to A, B and C (the owner's rule: each spec to A and B). The rulings O1-O62 are in the audit, section 0 (`D:\Development\_reviews\2026-11-20-release-refit-optimization-audit-author.md`). The requirements ledger is `docs/superpowers/specs/2026-11-20-release-refit-4144-requirements-ledger.md`. It had 1,753 rows at spec approval and has 1,844 now: its generator reads C's directive, which gained verification rows (V58 onward, each a RECORD row) and finding rows, and the audit gained O39-O62. Its "New test" column is filled for every row (W0 Task 0.4).

## Global Constraints

- One branch: `feat/release-refit-4144`. No worktree. No subagent.
- 3 commits at merge (O33): (1) code, tests, docs and records; (2) the run record of commit 1; (3) the adoption and the research outputs. Each commit, push, force-push, Hub repository, HF launch and deletion needs the owner's explicit yes, each time.
- No micro-commits: no commit at the end of a task. The plan's tasks end in a green local test run, not a commit.
- Never run the full test suite or a whole test directory, locally or on the DGX. Run the changed test files by path, plus the lint trio at CI scope: `python -m ruff check silly_kicks/ tests/ scripts/`, `python -m ruff format --check silly_kicks/ tests/ scripts/`, `pyright`. CI is the full-suite gate.
- Temp files under `D:\Temp\xshot187\refit144\` (local) or `~/refit144/` (DGX). Never the C: drive.
- Do not change `~/cross-def`, `~/xshot187/{out,gatecheck,staging}` or `~/dl-review-xdef` on the DGX. Keep the bucket of the cancelled run `tf46_refit-d6bb375` (no prune).
- Do not touch the HF write token, the historical wheels or the off-repo audit bundle. Eyestone NDA Rule #1. Databricks is not an approved source. No licensed derived data on the local PC.
- Pining stays off HF (O5). Staging and every DGX corpus run use K disjoint workers into one generation, K at most 6.
- No code of the old branch (`d6bb375b`) enters the new tree (O6). Where a check needs the old branch's code, it runs from a checkout outside the tree, as the old-test job does (O35).
- A deviation from this plan, or a finding that is not fixed, goes to the owner. The progress ledger records his ruling; a line written by the session is never a ruling.
- One flavor, `cpu-upgrade` (O13). xgboost keeps `n_jobs = 1`.
- Numbers of record (spec section 8): no wall-time bar (O49); the chain of the HPO's instance 8,534 s at the reference speed (2026-11-17, `tf46_refit-3ec4b79`); `r_break` = 1.69, a fixed slowdown threshold; low load = slowdown 1.6, for the projection; worst ratio 4.87 (O13); one margin rule 0.6 of the limit; HPO limit at least 59,292 s; cap on heavy jobs `L` = min(`--max-jobs`, `L_max`), default 25 (O51); `ALIVE_INTERVAL_S` = 300 s; fail-safe 900 s; calibration commit `3ec4b79a`.
- Each optimization lands only with a bitwise oracle; a change that is not bitwise does not land, its finding stays open, and the owner decides (spec section 9).
- Only an owner ruling removes a requirement. The ledger names the ruling on each row it touches.

## Review Focus

The five failure modes that the spec implies and that no task's main tests cover, most likely first. Each line names the owning task and its pinning test.

1. A Gradient Sports unit in which every keeper position is `ESTIMATED` gives 0 detected rows. The trainer reports the unit with its count and keeps it in the frames; it does not skip it silently and does not raise. Pinned by `test_zero_detected_unit_is_reported` (W5 Task 5.6).
2. A Gradient Sports `VISIBLE` ball row with no `z` (NaN) gets `z_source` "measured" and a NaN z. F3 must not remove a contact there (an absent z never removes a contact). Pinned by `test_f3_nan_z_measured_keeps_contact` (W5 Task 5.4).
3. A concat of frames from two providers keeps `detection_confidence` as the fixed ordered category; it does not fall back to object. Pinned by `test_detection_confidence_survives_concat` (W5 Task 5.1).
4. A campaign whose cost record lacks one stage: the launch gate refuses and names the stage. Pinned by `test_launch_gate_refuses_unmeasured_stage` (W7 Task 7.3).
5. A host that changes speed inside a measurement job (calibration readings more than 1.25x apart): the job repeats at most twice, then reports to the owner with the readings. Pinned by `test_calibration_repeat_limit` (W7 Task 7.1).

## The workstreams

| File | Workstream | Spec | Produces for |
|---|---|---|---|
| `w0-measure-and-decide.md` | W0: before-measures, owner data decisions (P2), the dataset list (P2a), the ledger's test column | 4, 5.8b, 9 (N4), 10, 13 | all |
| `w1-action-time-repair.md` | W1: the action-time repair and the shoot-out rules, fresh, by the record plan's Tasks 1-13 | 6, 4 | W4, W5, W8 |
| `w2-compute-path.md` | W2: study pool (C1, H1, H3), one extract (H8), derived sizing (C2, H2), launch order (H4), driver steps (H6), cross-commit reuse (D5), the gates of section 7 | 5.1-5.6, 5.9, 7 | W7, W8 |
| `w3-job-image.md` | W3: the image, its CI workflow and its gates; the `xgboost-cpu` compare harness | 5.7 | W7, W8 |
| `w4-hot-spots.md` | W4: H7, H9-H14, M1-M4, L1-L4, O16, with their oracles | 5.3, 5.8, 5.8b | W8 |
| `w5-finding-g.md` | W5: Finding G, the schema column (O34, O37), F3 (O20, O22, O28), the contact mark (O23), the retrain switch and control fits (O21, O31) | 5.10 | W6, W8 |
| `w6-hf-move.md` | W6: the 88 pipelines, the bucket read kind (O38), the test campaign (O12), the old-test job (O35), the frozen harness (O14) | 10, 4, 12 step 8 | W7, W8 |
| `w7-watch-and-launch.md` | W7: the cost record, the measurement campaign, the launch gate (preflight check 8), the watch tool and its back-tests, `adopt`'s gate | 8, 12 step 9 | W8 |
| `w8-checks-and-commits.md` | W8: steps 1-11 of spec section 12, the oracle runs, the restage, N7b, the commits | 9, 11, 12 | — |
| `w9-library-xg.md` | W9: the library xG model (geometric and shot-context), the xT-GK cohort on it and its four entry points; its own spec `docs/superpowers/specs/2026-11-23-library-xg-model-design.md` r6 (r3 approved, owner ruling 16; r4-r6: the review alignments and owner ruling 18, no shipped weights; they go to him with W9) | the xG spec; 10 | W7, W8 (it consumes W6 Task 6.10) |

## Order

1. W0 Tasks 0.1-0.3 (before-measures and owner decisions) run first. Their outputs are inputs of the other workstreams.
2. W1-W7 and W9 build commit 1 under TDD (W9 Tasks 9.9-9.10 after W6 Task 6.10). Their order follows the Interfaces blocks: W5 Task 5.1 (the schema column) comes before W1's converter tasks; W2 Task 2.4 (the cost record format) comes before W7.
3. W0 Task 0.4 fills the ledger's "New test" column from the test names of W1-W7. A ledger row with no test at plan approval is a defect.
4. W8 runs section 12 of the spec: the local checks, commit 1 (owner gate), step 3a, step 3b, commit 2 (owner gate), the release campaign (owner go), the research re-runs, the adoption, commit 3 (owner gate), the parity run (owner go).

## Progress

The execution ledger is `.superpowers/sdd/2026-11-20-release-refit-4144-plan/progress.md`, with one line per finished task, the test node ids that meet its ledger rows, and each owner ruling on a deviation.

## Estimate

A rough estimate, for planning only: W1 is the largest (about the old cycle's code part, 4-6 working days). W2-W7 are about 2-3 days each. W4's eight H11 families are about 1 day each. DGX runs, derived from the measured staging wall per match (audit 8b: SkillCorner 41 s, idsse 117 s, GS 128 s, before H10): `xshot187` (118 SC, 7 idsse, 62 GS) about 13,600 s and `tc3` (108 SC, 7 idsse, 64 GS) about 13,400 s of CPU, so about 75 min at K = 6; the corner dataset about 2.6 CPU hours, about 26 min at K = 6. These are estimates; W8 records the measured times. HF: the measurement run is about 2-3 h; the release campaign has no wall-time bar (O49). Its study work for xShot and xCross is two fits of each (O42): per fit, the study units of the 4 xShot instances took 19.7 job-hours and those of the 4 xCross instances 4.8 on 2026-11-17 (C's sum of the unit times). The two fits are 49.1 job-hours of study (spec 5.10). C's rough estimate for the release after the measured cuts of H8, C1 and H1 is 56 to 60 job-hours, 51 to 55 with H7: about 4.4 h at `L` = 25 and a slowdown of 1.6. The first measured `W` comes from the measurement run of step 3b; the launch gate shows the projection, the job-hours and the cost for the owner's go (O49). The attribution run after it (O42, O48) is about 49 job-hours of study (C's estimate after the cuts: 32 to 36), with its own launch gate, the owner's go and the stop rule; commit 3 waits for it.
