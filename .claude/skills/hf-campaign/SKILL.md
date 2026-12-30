---
name: hf-campaign
description: Use when running, resuming, inspecting or adopting an HF Jobs campaign — `python -m scripts.hf_jobs campaign <file> …`, preflight, launch/resume (--dry-run), the choice of the fits with --jobs, status, cancel, retrieve, verify, compare, adopt, publish, prune, the run ledger, datasets upload/record, a new list of matches for a fit — always on cpu-upgrade, with owner gates on every commit, push and Hub publish.
---

# HF campaigns

Read `docs/howto/hf-jobs-training.md` and follow it. It is the canonical runbook; this shim owns no
substance. The owner gates, every time:

- Commit: `adopt` stops at the commit gate; commit only after an explicit owner "yes".
- Push: a separate explicit "yes".
- Hub publish: an owner go per `publish` run; a public repo needs `--i-have-owner-approval`.
- Data set upload: `datasets upload` without the approval only prints; the upload needs an owner yes per run.
- Bucket delete: `prune` only lists; `prune --delete --i-have-owner-approval <commit7>` needs an owner yes per run.

`preflight` runs seven checks (the seventh is the org's storage headroom). After a launch that changes no
model, `compare --staging NEW --baseline OLD` is the parity proof: adopt and publish nothing when it passes.
