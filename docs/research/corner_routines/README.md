# TF-46 Arm 1 corner-offence — construct-validity memo

**Corpus:** owner-tier SkillCorner (895 matches) + IDSSE/Sportec (7) + StatsBomb SB360 (327).
**Provenance:** `metrics.json` in this directory, `run_commit` `519ef0b`, `run_tree_dirty: false`
(ADR-037). The numbers below are the reading of that file; the file is the source of truth. **Each number of this memo is
exploratory.** The models are the pair of 4.162.0, fit on `519ef0b`. This run replaces the one of 4.160.0 (`fb65264`). The
study of 2026-10-18 had SkillCorner corners with a late time (ADR-145).

The encoder (`RunZoneModel`, GMM) and the routine basis (`CornerRoutineModel`, NMF) are UNSUPERVISED.
TF-46 names the construct by its mechanism, so there is no accuracy claim and no accuracy gate. This is an
instrument, not a validated team-quality ranking.

## Headline

Corner **shot generation (`n_shots`) separates teams beyond chance and survives netting out the opponent
faced** (ICC 0.033 vs permutation null 0.026, p < 0.001; opponent-adjusted p = 0.009;
routine-fixed-effect p < 0.001; n = 9,300 corners with a time, 205 teams). **Whether it survives the
routine mix is open:** the routine is known for 36% of these corners, and on those alone the signal is not shown (see gate
2). This is a real team-level instrument of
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
- **Which division into routines is better.** See "What changed since 4.161.0" and "The pairs of 4.159.0 and 4.158.0".
- **A corner whose kick is not seen.** 2,340 of the 8,551 SkillCorner corners have no time, so they have no counts.
  Nobody checked if they differ from the others.

## The three gates (`docs/howto/construct-validity.md`)

### 1. Responsiveness — PASS
The per-corner chance quality moves off its neutral baseline on real data: `n_shots` mean 0.300,
`n_goals` mean 0.028, `sum_xg` mean 0.033 per corner.

### 2. Discrimination — `n_shots`: PASS net of the opponent, open net of the routine mix; no pass for `n_goals` / `sum_xg`
One-way team ICC vs a 1000-permutation label null, then net of the opponent faced (leave-one-attacker-out
defending-team residual) and net of the routine mix (dominant-routine fixed effect).

| metric | one-way ICC | null p95 | p | opponent-adjusted p | routine-FE p |
|---|---|---|---|---|---|
| `n_shots` | 0.033 | 0.026 | 0.000 | 0.009 | 0.000 |
| `n_goals` | 0.025 | 0.029 | 0.203 | 0.067 | 0.228 |
| `sum_xg`  | 0.042 | 0.050 | 0.196 | 0.238 | 0.182 |

**The last column reads the routine of 3,367 of the 9,300 corners (36%):** 3,314 of SkillCorner and 53 of DFL. The other
5,933 have no run vector, so they count as one group: 3,032 of StatsBomb, whose picture names no player; 2,523 of
SkillCorner, where no frame shows the start of the run; and 378 short or unclear corners. For these the column takes no
routine out.

**On the 3,367 corners alone the `n_shots` signal is not shown (exploratory).** They are of 100 teams, with a median of 10
corners. The ICC is 0.032 before the routine is taken out (p = 0.269) and 0.031 after it (p = 0.316), and the null p95 is
0.036 both times. A third of the corners does not show that the signal is absent: here a value must lie 0.7% above chance to
pass, and SkillCorner alone had 0.5% in the run of 4.159.0. The part is not random either: it is the corners whose start a
frame shows. The pair of 4.161.0 gives the same reading (p = 0.256 after the routine; `known_routine.out`, sha256
`6a34f93827e20523`).

`n_shots` clears the null and survives the opponent adjustment — the team shot-generation signal is not merely
"faced weak defences". The routine row clears the null too, but 64% of its corners have no routine. So it does not
show that the signal is no artefact of which routine a team favours.
`n_goals` and `sum_xg` stay inside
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
  likely start zone changes for 7.3% of players. With the pair of 4.161.0 it changes for 14.6% on the same places. A smaller
  share does not show that the new zones are better, because it also depends on where the zones lie and how wide they are.
  4.159.0 had 1.84 m, 4.88 m and 14.2%. The old study had 1.10 m, 3.35 m and 5.2%; its kick was the time of the event, and
  now it comes from the ball.
- **Non-vacuity, orientation invariance, synthetic recovery, NMF reconstruction curve.** Covered CI
  test-side (`tests/corners/`, `tests/scripts/test_validate_corners.py`) and in the fit summary
  (fit `metrics.json`: target GMM k = 13, NMF reconstruction 88.2 -> 39.6 at the rank-14 elbow,
  78 run columns).
- **Fetch integrity.** `n_manifest_listing_failed` = 0: no provider listing was silently swallowed.

## What changed since 4.161.0 (exploratory)

The pair of 4.161.0 is the fit of 4.160.0. Both pairs read the same 11,640 corners with the encoder of 4.162.0. The numbers
without a model are equal with both pairs, and equal to those of the last run.

| | Pair of 4.162.0 | Pair of 4.161.0 |
|---|---:|---:|
| `n_shots`: ICC net of the routine mix | 0.0324 (p < 0.001) | 0.0325 (p < 0.001) |
| `n_goals`: the same | 0.0242 (p = 0.228) | 0.0245 (p = 0.214) |
| `sum_xg`: the same | 0.0423 (p = 0.182) | 0.0420 (p = 0.191) |
| Players whose most likely start zone changes (StatsBomb picture, see 12.7) | 7.3% | 14.6% |

The two pairs give the same readings, and no number here shows which pair is better. One reading of the last memo is taken
back: it said that the `n_shots` signal survives the routine mix, and that is open now (see gate 2). The columns are two
runs of `validate_corners`, on `519ef0b`: `new.json` (sha256 `40671308260cf7a4`, `metrics.json` here) and `shipped.json`
(`717202d98b648167`), off-repo with the author.

**Fewer corners have a run vector.** The encoder gives one only when a frame lies within 0.2 s of the start of the run and
of its end (ADR-146). So 3,367 corners have a vector, where the last run had 5,890. For the other 2,523 the frame lay more
than 0.2 s from the start, and often near the kick. This alone moves the first row of the pair of 4.161.0 from 0.0310 in
4.160.0 to 0.0325. The rows of the last run give 0.0325 too when these 2,523 corners have no routine, and each of the 3,367
keeps its routine. (The `metrics.json` of 4.160.0 has 0.0307, from before the routines had their released lengths.) With no
routine taken out, the value is 0.0335. The first row is nearer to that now because fewer corners have a routine, and not
because the routines matter less (`routine_count.out`, sha256 `5dace420bb1613ac`; `cause.out`, `ad3af56fb3d60998`).

**The models.** The fit has 6 start zones, 13 end zones and 14 routines, as before. The end zones are equal to those of
4.161.0, and the middle of a start zone moves by 0.3 m to 3.7 m. Routines 2, 11 and 13 are new. The other 11 keep their
number, but 5 and 12 are only the nearest ones (cosine of the basis rows 0.77 and 0.71; the other nine have 0.96 or more).

**Stored values and the groups of corners.** On 191 corners with a run vector, of 47 matches (30 SkillCorner, 10 Gradient
Sports, 7 DFL), the median cosine between the value of 4.161.0 and the new one is 0.935 for a run vector and 0.852 for the
routine features. The largest routine has the same number on 48% of them, and on 55% of the 3,367 corners of this run. The
groups of `cluster_corner_routines` are others: the adjusted Rand index is -0.10 at the default parameters, and 0.07 to 0.12
at 6, 8, 10 and 14 groups (1 is the same groups, 0 is chance). How much the groups change by a small change of the data is
not measured (`vec_sum_digits.json`, sha256 `38205ff971982fc1`).

What changed from 4.159.0 to 4.160.0 (the DFL shots, the released lengths) is in the CHANGELOG of 4.160.0, and in this file
at the tag `v4.160.0`.

## The two forms of the corner fit (exploratory)

`scripts/train_corner_routines.py` can learn from each place (`--places all`, the default) or from the detected places
(`--places detected`). SkillCorner estimates the place of a player whom no camera sees: 41,352 of the 131,201 places of the
fit are such estimates. Both forms were fit on the same staged files (895 SkillCorner, 327 StatsBomb and 7 DFL matches).
**This is one exploratory run. It shows where the two forms differ, and it names no better form.** The owner chose `all`,
the form of each released pair. `detected` is an option of the script, and no file of the comparison ships. The pair of
4.162.0 is a second fit of `all`, made on Hugging Face from `519ef0b`. It gives each number of the column `all`, and no value
of its model files differs from the first fit by more than 3e-12 (`spread_dgx.txt`, sha256 `f247a5661da22882`).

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

The comparison used the tree of 4.162.0 before its commit (`8331b036a464`), so its record says `run_tree_dirty: true`. The
report (sha256 `96089e1b8c8b209f`), the record of each command and output (`44326e457fe74db6`) and the count of the rule
(`3ec45fab444727c3`) are off-repo with the author.

## The pairs of 4.159.0 and 4.158.0

This part is of the 4.159.0 run, and its "new pair" is the pair of 4.159.0. The same 11,640 corners went through the new pair
and through the pair of 4.158.0. The numbers of both are in `docs/research/bridge-actions-corners/evidence.json`.
That file counts 7,757 direct SkillCorner corners. The staged data of the 4.162.0 fit has 7,794 (`direct.out`, sha256
`60a5879279a79048`, off-repo with the author). The old count has no source left, and the file stays as the record of its run.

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

GO as a corner **shot-generation** instrument, net of the opponent. Net of the routine it is open: 36% of the corners have
one, and on those alone the signal is not shown. NO-GO for a goal- or xG-based team ranking, and NO-GO for a
season-predictive claim, at this corpus. Use within-provider.
Arm 3 (causal routine valuation) remains a later cycle.
