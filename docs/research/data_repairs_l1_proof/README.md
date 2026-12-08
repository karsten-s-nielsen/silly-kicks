# Data repairs L1a: the two-tree proof of the nine speed-ups

The L1a speed-ups change no value: each speed-up's function on 4.153.0 and on the L1a end tree, unit for unit, gives
equal outputs and equal warning lists. The harness, the unit records and the inputs stay outside the tree (section 6).

## 1. The trees and the platform

- Old tree `4e9130d2` (4.153.0); end tree: the `silly_kicks/` subtree `278af59e913dcf0efb1e7235ae981a9c228ada8a`, frozen
  after the reviews, in one run for every end-tree part below (2026-12-08, 04:38 to 06:49 EST). The 4.153.0 side (stage
  A, the old rows, the null run) ran on 2026-12-07; older end-tree runs are history in the run record.
- Platform: aarch64 (the DGX), Python 3.12.14, pandas 2.3.3, numpy 2.4.4, numba 0.65.1, scikit-learn 1.9.0. W = 10
  workers, `nice -n 19`. The missing-value row runs on pandas 2.3.3 and 3.1.2.

## 2. Row 0: the staged inputs

Stage A (4.153.0) and stage B (the end tree) stage the same 179 matches with the same settings. The rows-v1 hash of
each of the 179 shards of stage B equals stage A's: 179 of 179 (stage B 895 s; bar 90 min).

## 3. Rows 1 to 11 and 11b

Each unit runs in its own process on each side; the new side replays the old side's input pickles. The compare is
`fastcompare.first_difference` (the rule of `s1compare.first_difference`: equal values, dtypes, index and column
order, with a fast check for each column) plus equal warning lists. Its float rule: a NaN equals a NaN of either sign,
and a zero compares with its sign; so "equal" is not "equal file bytes". A raise is the unit's outcome: equal when
both sides raise the same class with the same message. Each side's unit count is checked against the spec's table.
Row 11b is row 11 with each action row that has a non-finite start or end coordinate dropped before the fit: row 11
proves the raise at production scale, and row 11b proves the values of the units that row 11 compares by their raise.

| Row | Speed-up | Function | Units | Equal (results / raises by class) | Old side, wall s | New side, wall s |
|---|---|---|---|---|---|---|
| 1 | H7 | `_extract_all_ghost_gk_features` | 179 | 179 (179) | 499.1 | 58.7 |
| 2 | H10 | `smooth_frames` + `derive_velocities`, Kalman and savgol | 189 | 189 (189) | 1,581.2 | 950.5 |
| 3 | M4 | `parse_dfl_tracking` | 7 | 7 (7) | 24.2 | 24.7 |
| 4 | H15 | `align_events_to_frames` | 7 | 7 (7) | 13.0 | 8.8 |
| 5 | H15 | `add_elastic_sync` | 179 | 179 (179) | 523.0 | 295.6 |
| 6 | H14 | `detect_ball_contacts` | 179 | 179 (179) | 80.4 | 54.9 |
| 7 | the corner lookup | the corner nearest-frame lookups | 179 | 179 (179) | 270.1 | 42.6 |
| 8 | player lookup, influence | `add_player_influence` | 179 | 179 (179) | 275.7 | 224.4 |
| 9 | xT values | `add_cover_shadows` | 179 | 179 (179) | 613.7 | 521.4 |
| 10 | OBSO reuse | `run_tracking_features` with `add_obso` and `add_pausa` | 179 | 179 (179) | 2,355.4 | 1,881.3 |
| 11 | xT, the fit path | `ExpectedThreat().fit`, `rate`, `zones_of`, `flat_indexes_of` | 179 | 179 (104 / `IntCastingNaNError` 64, `NotFittedError` 11) | 63.4 | 40.2 |
| 11b | xT, the fit path, finite coordinates | the same, on the actions with finite coordinates | 179 | 179 (168 / `NotFittedError` 11) | 53.3 | 26.6 |

The controls: control 1 (each process's imported `silly_kicks` root and the sha256 of each changed module are its own
tree's): no failure in the 12 compares. Control 2 (one planted value and one planted warning in a copy of one new-side
output): exactly one difference, at its unit, in each of the 12 rows and in row 0.

The wall columns are each side's wall time for the row with 10 processes; they are no benchmark. A new-side unit pays
the library's first import inside its timed part, and the old side's loader imports the library before the timer, so
the per-unit seconds of the smallest units show the new side slower in places (row 7 on SkillCorner, rows 11 and 11b).
The supervisor's clean measure (one pinned process, an idle machine, each tree twice), 4.153.0 against the end tree:
row 7 on three SkillCorner games 0.30, 0.20 and 0.38 s against 0.039, 0.038 and 0.040 s; on Gradient Sports 10502
6.4 s against 0.18 s; on IDSSE J03WMX 2.66 s against 0.16 s; the xT fit unit 5.9 ms against 2.9 ms. Memory
(synthetic): the ghost-GK build 936 to 194 MB, the DFL parse 998 to 513 MB, the Kalman pass 292 to 299 MB.

## 4. The missing-value row

The library's id-gate cases in five spellings of a missing value, both variants, tree against tree; the outcome of
each case is the sha256 of the result's exact canonical form (full precision, dtypes, index, row order) or the
exception class. The null run (4.153.0 against itself): 8,000 of 8,000 equal on each leg. The end tree: 8,020 cases,
7,996 equal, 24 expected (the 20 new cases of `FrameSnapshots.__init__` and the 4 named refusals of `identify_corners`),
no stop and no hidden case, on each leg (646 s and 639 s; bar 2,271 s). The control (one case's hash changed) stops.

## 5. The x86_64 run and the record probe

- x86_64 (H7, H10): SkillCorner games 1512139 and 1882238, rows 1 and 2, one process at a time, on Windows (Intel64
  Family 6 Model 197; Python 3.12.14, pandas 2.3.3, numpy 2.4.4, numba 0.65.1), on the end tree: 4 of 4 equal; both
  controls find their differences; peak working set 1.18 GiB new, 1.20 GiB old (watchdog 6 GiB).
- The record probe: 43 of 43 records equal to `rec_t153.json` (`cmp_rec.py` and `eq.py`); the new record file's
  sha256 equals it. 356 s (bar 648 s). The control (one hash changed) reports 1 difference of 43.

## 6. The tools

| Tool | sha256 |
|---|---|
| the run (`l1_full.sh`) | `82ac1f6adc7f8f4f…` |
| harness (`l1_harness.py`, r3b) | `dd032d5526f3522a…` |
| compare (`fastcompare.py`, r3; it calls `s1compare.py` `af40733e…`) | `833d19c0f7b1021e…` |
| its self-test (`fc_selftest.py`; 408 checks OK; log `e72925d920201086…`) | `9b7587109f7ac643…` |
| missing-value harness (`mv_twotree.py`, `mv_compare.py`, `mv_expected.py`) | `ed644c38…`, `1f71aa8b…`, `41f698ba…` |
| input manifest (1,814 units: row, key, input sha256) | `10acb22ce992013c…` |

## 7. What this does not measure

- Inputs that the 179 staged matches do not hold: no staged match has a missing frame time or corner time, so rows 1
  to 11 do not reach the corner lookup's missing-value answers (the corner tests hold those), and no staged frame
  holds a coordinate column outside the tracking schema (the ghost-GK and xT dtype probes and their tests hold those).
- Platforms other than aarch64 and Windows x86_64, and pandas majors other than the run's own (CI holds the span).
