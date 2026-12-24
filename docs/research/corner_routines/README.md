# TF-46 Arm 1 corner-offence — construct-validity memo

**Corpus:** owner-tier SkillCorner (895 matches) + IDSSE/Sportec (7) + StatsBomb SB360 (327).
**Provenance:** `metrics.json` in this directory, `run_commit` `fb65264`, `run_tree_dirty: false`
(ADR-037). The numbers below are the reading of that file; the file is the source of truth. The models are the pair that
was fit on `fb65264`. That commit left the branch on 2026-12-22; `244e1ba`, which replaced it, differs from it in no library
file. This run replaces the one of 4.159.0 (`e3216c1`). The study of 2026-10-18 had SkillCorner corners with a late time
(ADR-145).

The encoder (`RunZoneModel`, GMM) and the routine basis (`CornerRoutineModel`, NMF) are UNSUPERVISED.
TF-46 names the construct by its mechanism, so there is no accuracy claim and no accuracy gate. This is an
instrument, not a validated team-quality ranking.

## Headline

Corner **shot generation (`n_shots`) separates teams beyond chance and survives netting out the opponent
faced and the routine mix** (ICC 0.033 vs permutation null 0.026, p < 0.001; opponent-adjusted p = 0.009;
routine-fixed-effect p < 0.001; n = 9,300 corners with a time, 205 teams). This is a real team-level instrument of
corner shot creation. **The signal is small.** The teams hold 3.35% of the variance, and chance alone gives 2.19% with
this many teams and corners, so 1.16% is above chance. In the study of 2026-10-18 it was 6.8% against 3.3%, so 3.5%. The run of
4.159.0 also split the value by provider, and this run did not repeat the split. There the pooled
value also holds a difference between the providers: with the mean of each provider taken out, 0.8% is above chance
(p < 0.001). Inside one provider it is 0.5% for SkillCorner (6,211 corners, 92 teams, p = 0.026) and 1.3% for StatsBomb
(3,032 corners, 103 teams, p = 0.006).

## What it does NOT measure

- **Causal routine value.** Per-routine chance quality is an outcome ASSOCIATION, not a causal valuation
  of the routine (that is Arm 3). It does not control for finishing skill.
- **Goal / xG ranking.** The team signal holds for `n_shots` only. `n_goals` and `sum_xg` do not clear
  the permutation null at this corpus (rare events: 0.028 goals per corner; xG defined on 3089 corners).
- **Season-to-season skill.** Transfer is not established (see gate 3).
- **Defender position beyond the opponent mean.** The net-of-opponent leg removes defending-team strength
  only as a leave-one-attacker-out mean, not per setup.
- **SkillCorner xG.** SkillCorner ships no shot xG, so `sum_xg` is honest-NaN there, never imputed.
- **Which division into routines is better.** See "The two pairs of models" below.
- **A corner whose kick is not seen.** 2,340 of the 8,551 SkillCorner corners have no time, so they have no counts.
  Nobody checked if they differ from the others.

## The three gates (`docs/howto/construct-validity.md`)

### 1. Responsiveness — PASS
The per-corner chance quality moves off its neutral baseline on real data: `n_shots` mean 0.300,
`n_goals` mean 0.028, `sum_xg` mean 0.033 per corner.

### 2. Discrimination, net of team — PASS for `n_shots`; not for `n_goals` / `sum_xg`
One-way team ICC vs a 1000-permutation label null, then net of the opponent faced (leave-one-attacker-out
defending-team residual) and net of the routine mix (dominant-routine fixed effect).

| metric | one-way ICC | null p95 | p | opponent-adjusted p | routine-FE p |
|---|---|---|---|---|---|
| `n_shots` | 0.033 | 0.026 | 0.000 | 0.009 | 0.000 |
| `n_goals` | 0.025 | 0.029 | 0.203 | 0.067 | 0.208 |
| `sum_xg`  | 0.042 | 0.050 | 0.196 | 0.238 | 0.191 |

The last column was computed again with the released lengths of the routines (see "What changed since 4.159.0");
`metrics.json` holds the values from before that step (0.001, 0.224 and 0.194).

`n_shots` clears the null and survives both adjustments — the team shot-generation signal is not merely
"faced weak defences" nor an artefact of which routine a team favours. `n_goals` and `sum_xg` stay inside
the null throughout: underpowered, not a team signal at this corpus.

### 3. Transfer (season to season) — NOT ESTABLISHED
A team's season residual (team-season mean net of the leave-the-team-out season-league baseline) in its
two most-sampled seasons, correlated across teams. `n_shots`: 63 teams, sign-agreement 0.51, residual
correlation 0.08. `n_goals`: 0.56 / -0.02. `sum_xg`: 36 teams, 0.50 / -0.12. Sign-agreement near 0.5 and
residual correlation near 0 — season-to-season persistence is not demonstrated. This is a stated
limitation, not a pass; a longer per-team history is needed to settle it.

## Reported structural + reliability checks (spec section 12)

- **12.5 cross-provider stability.** Per-provider `n_shots` means differ by provider shot definition
  (SkillCorner 0.28, IDSSE 0.30, StatsBomb SB360 0.34), so the metric is comparable WITHIN a provider,
  not across. Goal rates agree more closely (0.030 / 0.035 / 0.024).
- **12.6 convergent timing: taken out.** The study of 2026-10-18 compared the time of the first contact with the time of the
  first possession in the SkillCorner event file, and gave a Spearman rho of 0.9997 on 2,965 corners. Both were times of
  the match clock. Two clocks that run from 0 to 45 minutes agree near 1 almost by themselves, so the number did not show
  that the contact was right. A SkillCorner corner has no first contact now (ADR-146), so the check has no corner left.
- **12.7 SB360 init divergence.** A StatsBomb corner gives the start zones its picture of the kick, and not one 2 s before it.
  On IDSSE (continuous tracking at both) the two places differ by 1.92 m mean / 4.99 m p95 over 577 players, and the most
  likely start zone changes for 14.6% of players (1.84 m, 4.88 m and 14.2% in 4.159.0). The old study had 1.10 m, 3.35 m and 5.2%; its kick was the time of the event,
  and now it comes from the ball. With the models of 4.158.0 the new places change 11.3%.
- **Non-vacuity, orientation invariance, synthetic recovery, NMF reconstruction curve.** Covered CI
  test-side (`tests/corners/`, `tests/scripts/test_validate_corners.py`) and in the fit summary
  (fit `metrics.json`: target GMM k = 13, NMF reconstruction 115.1 -> 42.2 at the rank-14 elbow,
  78 run columns).
- **Fetch integrity.** `n_manifest_listing_failed` = 0: no provider listing was silently swallowed.

## What changed since 4.159.0

**The DFL shots.** The same 57 DFL corners have 17 shots in their window, where they had 10. So the mean is 0.298 shots per
corner (0.175 before), and the mean xG is 0.027 (0.015 before). The cause is measured. The actions hold the same 164 shots.
Since 4.160.0 the time of a DFL action comes from the tracking, and 162 of the 164 shots move (0.89 s earlier in the
median). The 7 new shots stood 6.0 s to 8.0 s after the kick, and the window ends at 6 s. The move of the shot is enough for
each of the 7; the move of the kick alone is enough for 3 of them. No shot leaves a window. This is 57 corners of 7 matches,
so the number of a single provider stays uncertain (`dflshots/sum.out`, sha256 `56739a662553dcc8`).

**The models.** The refit and the pair of 4.159.0 read the same 11,640 corners. The numbers without a model are equal by
construction. With a model:

| | This fit, as shipped | This fit, before the lengths | Pair of 4.159.0 |
|---|---:|---:|---:|
| `n_shots`: ICC net of the routine mix | 0.0310 (p < 0.001) | 0.0307 (p = 0.001) | 0.0309 (p < 0.001) |
| `n_goals`: the same | 0.0244 (p = 0.208) | 0.0243 (p = 0.224) | 0.0243 (p = 0.221) |
| `sum_xg`: the same | 0.0420 (p = 0.191) | 0.0419 (p = 0.194) | 0.0419 (p = 0.193) |
| Players whose most likely start zone changes (StatsBomb picture, see 12.7) | 14.6% | 14.6% | 14.4% |

The last two columns are the two runs of `validate_corners`: `new.json` (sha256 `33c952b724fadd7a`, `metrics.json` here)
and `shipped.json` (`0f2141ca90257ddf`), off-repo with the author. The run read the fit before its routines had the
released numbers and the released lengths of their basis rows. A number does not change a result here. A length changes
which routine of a corner is the largest, and the rows "net of the routine mix" read that routine. So these three rows
were computed again from the stored rows of the run, with the lengths (`memo_len.py`, sha256 `b0f5cd193488dce7`; result
`memo_len.json`, `b4cb63d8dd5ec81f`). The shipped files of `244e1ba` give each of these values again (`memo_len3.json`,
`cf0da6f93df6e874`). 72.5% of the 5,890 corners with a run vector keep their largest routine in this step. No reading
changes. The p values come from 1,000 random orders; the script reads the rows in another order than the run, and that
alone moves a p value by up to 0.004.

**The groups of corners.** `cluster_corner_routines` measures distances over the routine columns. On 305 corners of 48
matches, the adjusted Rand index between the groups of 4.159.0 and those of this fit is 0.39 at the default parameters. It
is 0.53 when the routines keep the numbers alone and not the lengths. At 6, 8, 10 and 14 groups it is 0.36, 0.40, 0.41 and
0.46, and 0.42, 0.51, 0.45 and 0.44 with the numbers alone. So the groups change much in both forms (`clus.out`,
`b6fbaccab64dd897`). How much they change by a small change of the data is not measured.

## The two forms of the corner fit (exploratory)

`scripts/train_corner_routines.py` can learn from each place (`--places all`, the default) or from the detected places
(`--places detected`). SkillCorner estimates the place of a player whom no camera sees: 41,352 of the 131,201 places of the
fit are such estimates. Both forms were fit on the same staged files (895 SkillCorner, 327 StatsBomb and 7 DFL matches).
**This is one exploratory run. It shows where the two forms differ, and it names no better form.** The owner chose `all`,
the form of the released pair. `detected` is an option of the script, and no file of the comparison ships.

| | `all` | `detected` |
|---|---:|---:|
| Corners with a run vector in the fit | 3,367 | 2,471 |
| Start zones / end zones / routines | 6 / 13 / 14 | 6 / 13 / 15 |
| Gate `zones_beat_one_zone` | pass | pass |
| Gate `routines_beat_rank_one` | pass | pass |
| Gate `no_zone_is_a_point` | pass | pass |
| Narrowest spread of a zone, m (the gate asks for 0.1 m) | 0.82 | 1.47 |
| Held-out zone score, all places; higher is better (one zone alone) | -6.36 (-7.28) | -6.83 (-8.26) |
| Held-out zone score, detected places; higher is better | -6.26 | -6.19 |
| Held-out error of the routines; lower is better (one routine alone) | 0.28 (0.69) | 0.32 (0.74) |

**Why no number here chooses.** Each zone score favours the form that learned from the places it reads. On made corners with
a known answer, each of the two scores named its own form in 64 of 64 runs, right or wrong. The two routine errors do not
compare, because each form counts the runs in zones of its own. Nobody knows where the hidden SkillCorner players stood. DFL
shows each player, but it cannot judge: the players who stay back decide such a vote, and no run vector counts them.

**Where the zones differ.** Each cell has the number of zones and their share of the places. The near side is the side of the
corner kick.

| Area | Starts, `all` | Starts, `detected` | Ends, `all` | Ends, `detected` |
|---|---|---|---|---|
| Goal area, near half | 0 | 1 (28%) | 2 (27%) | 2 (26%) |
| Goal area, far half | 0 | 0 | 1 (11%) | 1 (11%) |
| Penalty area, middle | 2 (62%) | 1 (40%) | 3 (25%) | 3 (25%) |
| Penalty area, near side | 0 | 0 | 2 (10%) | 2 (11%) |
| Penalty area, far side | 0 | 0 | 1 (7%) | 1 (7%) |
| Edge: outside the penalty area, at most 25 m from the middle of the goal | 1 (15%) | 2 (24%) | 4 (21%) | 4 (19%) |
| Deeper | 3 (23%) | 2 (7%) | 0 | 0 |

- **The ends of the runs hardly depend on the form.** Each of the 13 end zones has one of the other form within 0.7 m
  (median 0.2 m).
- **The starts do.** The median distance from a start zone to the nearest one of the other form is 5.2 m. `detected` has the
  players in front of the goal inside the goal area, and `all` has the same group just outside it.
- **The players far from the goal make the largest difference.** `all` has a zone for the corner taker, one for the players
  who stay back, and one for the own keeper of the attacking team. The camera seldom shows the last two groups. `detected`
  has a wide zone near the corner flag, a small one near the halfway line (0.5% of the places), and none for the own keeper.

**The coded place.** StatsBomb codes the corner taker at one and the same place, 0.06 m from the flag, in 1,666 of the
1,667 StatsBomb corners with a start place (1,667 places, because one corner has two). No camera measured it. In a first
run, `detected` spent one of its six start zones on that point: the zone had a spread of 0.001 m, and the two gates of
that time passed. The owner chose the repair with a gate:

- `detected` leaves out a place within 0.1 m of the flag. The rule took the 1,667 coded start places of StatsBomb. It took
  no place of SkillCorner or DFL, and no end place. The lead of `detected` on the detected places went from 0.14 to 0.07.
- The gate `no_zone_is_a_point` fails a fit with a zone that spreads less than 0.1 m in one direction. The 0.1 m of the rule
  and of the gate are constants of the training script; no published source.
- `all` keeps the coded place. Its zone at the flag also holds the estimated places of SkillCorner, and it is 1.0 m by 1.9 m
  wide.

**What this does not show.** Each form was fit with one random start, so the spread from start to start is not known. The
encoder and `scripts/validate_corners.py` read all places in both forms. The comparison says nothing about the value of a
routine.

The run used the tree of this change before its commit (`8331b036a464`), so its record says `run_tree_dirty: true`. The
report (sha256 `96089e1b8c8b209f`), the record of each command and output (`44326e457fe74db6`) and the count of the rule
(`3ec45fab444727c3`) are off-repo with the author.

## The pairs of 4.159.0 and 4.158.0

This part is of the 4.159.0 run, and its "new pair" is the pair of 4.159.0. The same 11,640 corners went through the new pair
and through the pair of 4.158.0. The numbers of both are in `docs/research/bridge-actions-corners/evidence.json`.

| | New pair | Pair of 4.158.0 |
|---|---:|---:|
| `n_shots`: ICC net of the routine mix (null p95 0.026) | 0.031 | 0.032 |
| `n_goals`: the same (null p95 0.029) | 0.024 | 0.024 |
| `sum_xg`: the same (null p95 0.050) | 0.042 | 0.042 |
| SkillCorner corners with a routine, of 8,551 | 5,837 | 5,837 |
| Routines in use on SkillCorner | 14 | 13 |
| Share of the largest of them | 17% | 51% |
| Corners in the smallest of them | 102 | 25 |
| Mean log-likelihood of a start place, out of fold | -6.73 | -7.67 |
| Mean log-likelihood of an end place, out of fold | -6.05 | -6.29 |

The new zones describe the places better, and the corners spread over more routines. **No check here shows which division
into routines is better:** the team signal is the same with both. The new pair ships because it learned from corners that
are read in one direction, from the kick on.

## Reading (GO / NO-GO)

GO as a corner **shot-generation** instrument, net of opponent and routine. NO-GO for a goal- or
xG-based team ranking, and NO-GO for a season-predictive claim, at this corpus. Use within-provider.
Arm 3 (causal routine valuation) remains a later cycle.
