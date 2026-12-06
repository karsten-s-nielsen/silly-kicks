# The calibration reference job

The calibration unit of the 4.144.0 refit (spec section 8 b; `scripts/hf_jobs/calibrate.py`, pinned by
`scripts/hf_jobs/calibration.toml`) reruns one job of the run of 2026-11-17 and compares its wall time with that
job's. This record gives the reference job, its 19 unit times and its job line, and the command that fetches its log.

## The job

- Run `tf46_refit-3ec4b79`, job `6afcdb31884144d2f44f95de`
  (`tf46_refit-3ec4b79-xshot_occurrence-public--default--extract--5of10`): the xShot extract stage, 19 SkillCorner
  units, 8 workers.
- Its job line: `[job] 19/19 done, 0 failed, exit 0, 288 s`. The reference time is 288 s.
- The code: `main` at `6eee84ce`, whose xShot extract files equal those of `3ec4b79a` (no remote branch holds
  `3ec4b79a`). The data: `karstenskyt/hf-refit-xshot187` at revision `b6013d0f0749fb511379724d2e276f1dc29135e4`.
- The whole run had 40 xShot extract jobs and 748 unit times, with a median unit of 95.2 s.

## Its 19 unit times (seconds)

| Unit | Time |
|---|---|
| `skillcorner__skillcorner-1414465` | 101.7 |
| `skillcorner__skillcorner-1422928` | 85.8 |
| `skillcorner__skillcorner-1429036` | 86.8 |
| `skillcorner__skillcorner-1434991` | 88.4 |
| `skillcorner__skillcorner-1443283` | 76.9 |
| `skillcorner__skillcorner-1463749` | 82.3 |
| `skillcorner__skillcorner-1481937` | 93.2 |
| `skillcorner__skillcorner-1486704` | 79.4 |
| `skillcorner__skillcorner-1492545` | 145.8 |
| `skillcorner__skillcorner-1498966` | 80.0 |
| `skillcorner__skillcorner-1506182` | 67.6 |
| `skillcorner__skillcorner-1512139` | 72.8 |
| `skillcorner__skillcorner-1517179` | 93.4 |
| `skillcorner__skillcorner-1524305` | 85.4 |
| `skillcorner__skillcorner-1528510` | 76.9 |
| `skillcorner__skillcorner-1534700` | 94.4 |
| `skillcorner__skillcorner-1543050` | 90.6 |
| `skillcorner__skillcorner-1552423` | 95.5 |
| `skillcorner__skillcorner-1562415` | 69.0 |

The unit times add to 1,665.9 s; on 8 workers the job took 288 s.

## The fetch command

The job's log, read with the owner's Hugging Face token:

```
python -c "from huggingface_hub import HfApi; print(''.join(HfApi().fetch_job_logs(job_id='6afcdb31884144d2f44f95de', namespace='karstenskyt')))"
```

The unit times above are the `done in <s> s` lines of that log; nothing else of the log is kept here.
