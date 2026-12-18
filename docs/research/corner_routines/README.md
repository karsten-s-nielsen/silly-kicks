# TF-46 Arm 1 corner-offence — construct-validity memo

**Corpus:** owner-tier SkillCorner (895 matches) + IDSSE/Sportec (7) + StatsBomb SB360 (327).
**Provenance:** `metrics.json` in this directory, `run_commit` `e3216c1`, `run_tree_dirty: false`
(ADR-037). The numbers below are the reading of that file; the file is the source of truth. The models are the pair of
silly-kicks 4.159.0 (fit on `124b3c4`). This run replaces the study of 2026-10-18, whose SkillCorner corners had a late time
(ADR-145).

The encoder (`RunZoneModel`, GMM) and the routine basis (`CornerRoutineModel`, NMF) are UNSUPERVISED.
TF-46 names the construct by its mechanism, so there is no accuracy claim and no accuracy gate. This is an
instrument, not a validated team-quality ranking.

## Headline

Corner **shot generation (`n_shots`) separates teams beyond chance and survives netting out the opponent
faced and the routine mix** (ICC 0.034 vs permutation null 0.026, p < 0.001; opponent-adjusted p = 0.009;
routine-fixed-effect p < 0.001; n = 9,300 corners with a time, 205 teams). This is a real team-level instrument of
corner shot creation. **The signal is small.** The teams hold 3.4% of the variance, and chance alone gives 2.2% with this
many teams and corners, so 1.2% is above chance. In the study of 2026-10-18 it was 6.8% against 3.3%, so 3.5%. The pooled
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
The per-corner chance quality moves off its neutral baseline on real data: `n_shots` mean 0.299,
`n_goals` mean 0.028, `sum_xg` mean 0.032 per corner.

### 2. Discrimination, net of team — PASS for `n_shots`; not for `n_goals` / `sum_xg`
One-way team ICC vs a 1000-permutation label null, then net of the opponent faced (leave-one-attacker-out
defending-team residual) and net of the routine mix (dominant-routine fixed effect).

| metric | one-way ICC | null p95 | p | opponent-adjusted p | routine-FE p |
|---|---|---|---|---|---|
| `n_shots` | 0.034 | 0.026 | 0.000 | 0.009 | 0.000 |
| `n_goals` | 0.025 | 0.029 | 0.203 | 0.067 | 0.221 |
| `sum_xg`  | 0.043 | 0.050 | 0.170 | 0.237 | 0.189 |

`n_shots` clears the null and survives both adjustments — the team shot-generation signal is not merely
"faced weak defences" nor an artefact of which routine a team favours. `n_goals` and `sum_xg` stay inside
the null throughout: underpowered, not a team signal at this corpus.

### 3. Transfer (season to season) — NOT ESTABLISHED
A team's season residual (team-season mean net of the leave-the-team-out season-league baseline) in its
two most-sampled seasons, correlated across teams. `n_shots`: 63 teams, sign-agreement 0.52, residual
correlation 0.09. `n_goals`: 0.56 / -0.02. `sum_xg`: 36 teams, 0.50 / -0.12. Sign-agreement near 0.5 and
residual correlation near 0 — season-to-season persistence is not demonstrated. This is a stated
limitation, not a pass; a longer per-team history is needed to settle it.

## Reported structural + reliability checks (spec section 12)

- **12.5 cross-provider stability.** Per-provider `n_shots` means differ by provider shot definition
  (SkillCorner 0.28, IDSSE 0.18, StatsBomb SB360 0.34), so the metric is comparable WITHIN a provider,
  not across. Goal rates agree more closely (0.030 / 0.035 / 0.024).
- **12.6 convergent timing: taken out.** The study of 2026-10-18 compared the time of the first contact with the time of the
  first possession in the SkillCorner event file, and gave a Spearman rho of 0.9997 on 2,965 corners. Both were times of
  the match clock. Two clocks that run from 0 to 45 minutes agree near 1 almost by themselves, so the number did not show
  that the contact was right. A SkillCorner corner has no first contact now (ADR-146), so the check has no corner left.
  `metrics.json` is the file of a run that still had the check: its `convergent_timing` has n = 0.
- **12.7 SB360 init divergence.** A StatsBomb corner gives the start zones its picture of the kick, and not one 2 s before it.
  On IDSSE (continuous tracking at both) the two places differ by 1.84 m mean / 4.88 m p95 over 577 players, and the most
  likely start zone changes for 14.2% of players. The old study had 1.10 m, 3.35 m and 5.2%; its kick was the time of the event,
  and now it comes from the ball. With the models of 4.158.0 the new places change 11.3%.
- **Non-vacuity, orientation invariance, synthetic recovery, NMF reconstruction curve.** Covered CI
  test-side (`tests/corners/`, `tests/scripts/test_validate_corners.py`) and in the fit summary
  (fit `metrics.json`: target GMM k = 13, NMF reconstruction 114.5 -> 43.2 at the rank-14 elbow,
  78 run columns).
- **Fetch integrity.** `n_manifest_listing_failed` = 0: no provider listing was silently swallowed.

## The two pairs of models

The same 11,640 corners went through the new pair and through the pair of 4.158.0. `metrics.json` holds the new pair alone;
the numbers of both are in `docs/research/bridge-actions-corners/evidence.json`.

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
