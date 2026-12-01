# The 2026-11-17 unit times (the reference day of the 4.144.0 refit)

`tests/fixtures/ref1117_times.json.gz` holds each unit's wall time on 2026-11-17 (run `tf46_refit-3ec4b79`), as
`{job: {tier: {variant: {stage: {unit key: seconds}}}}}`, from the run's unit ledgers (done units only). It is the
input of `scripts/hf_jobs/measure_plan.py`, which generates `scripts/hf_jobs/campaigns/tf46_refit_measure.toml`;
`tests/scripts/hf_jobs/test_measure_campaign.py` checks that the committed campaign file equals the generator's output
over it, and that each measurement job fits its hand limit (owner rulings 114, 119). The unit keys are corpus ids,
which stay in the repo (ADR-116).

- sha256 of the JSON: `4789ebc93941a53b1206ec55aa079dda8bce0e195de8140be00586a8fc2eb19f` (792,823 bytes)
- gzip: mtime 0, level 9, no name.

Fetch again (read-only HF reads; the bucket of the reference day):

    python -m scripts.hf_jobs.costs_build reference --staging <dir outside the repo> --times <out.json> --shares <shares.json>
