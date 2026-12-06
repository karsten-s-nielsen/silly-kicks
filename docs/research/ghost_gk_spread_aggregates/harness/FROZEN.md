# Frozen record (an owner ruling of the 4.144.0 refit)

This harness is the record of a closed study: the ghost-GK spread aggregates. An owner ruling of the 4.144.0 release
refit retires its scripts as a frozen record. They are the named exception to the rule that moves every heavy job: they do not move to the HF
pipelines, and nobody runs or edits them again.

The 24 frozen files:

- The 12 scripts: `01_build_queries.py`, `02_ground_truth_36k.py`, `03_score.py`, `04_score_loso_c.py`,
  `05_score_loso_constant.py`, `06_seen_unseen.py`, `07_verify_ground_truth.py`, `08_ground_truth_prod.py`,
  `09_assemble_prod.py`, `10_collisions_prod.py`, `11_unseen_only_prod.py` and `13_backend_compare.py`.
- The 12 logs: `logs/36k_backend_compare.log`, `logs/36k_ground_truth.log`, `logs/36k_score.log`,
  `logs/36k_score_loso_c.log`, `logs/36k_score_loso_constant.log`, `logs/36k_seen_unseen.log`, `logs/36k_verify.log`,
  `logs/prod_probe1.log`, `logs/prod_probe2.log`, `logs/prod_probe3.log`, `logs/prod_probe4.log` and
  `logs/prod_probe5.log`.

`tests/test_frozen_harness.py` pins the sha256 of each one (line ends normalized to LF), so an edit fails the test.
The scripts carry one edit of the refit: the `<repo>` placeholder for a local path (a record bar of the refit).

Not frozen: the five `12_prod_probe*.py` scripts and their shared `_probes.py`. They are in the move set (the
entry-point inventory) and run as HF pipelines.
