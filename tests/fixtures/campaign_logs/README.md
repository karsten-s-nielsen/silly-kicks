# Saved campaign logs (the watch's back-tests)

Two saved HF campaigns, parsed for the back-tests of the stop rule (refit spec 8 d;
`tests/scripts/hf_jobs/test_watch_backtest.py`):

- `d6bb375.jsonl.gz`: `tf46_refit-d6bb375`, 2026-11-20 (the slow day): 266 jobs, 44 job logs, 12 timeout jobs.
- `3ec4b79.jsonl.gz`: `tf46_refit-3ec4b79`, 2026-11-17 (the reference day): 407 jobs, 22 job logs, and the
  reference trial times of 114 study and HPO units (the reference profile).

Each line is one JSON record (`job`, `progress`, `done`, `alive`, `ref`), with times in seconds from the campaign's
first job creation. The jobs are numbered in creation order: no HF job id is committed, and no log text beyond these
fields.

Regenerate (the inputs are the saved files outside the repo; a second run is byte-equal):

    python scripts/make_campaign_log_fixture.py D:\Temp\xshot187\refit144\speed

Known property: the saved log of job 59 of `d6bb375` ends at 4,419 s while the job ran to 5,692 s (the log was
fetched while the job ran), so the replay shows a fail-safe stop for it at minute 84.4, after its first unit printed.
