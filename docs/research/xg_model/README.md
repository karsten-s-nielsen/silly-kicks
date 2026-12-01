# The library xG: validation memo

<!-- generated:data_credit -->**Data source: StatsBomb.** Fit on StatsBomb Open Data (https://github.com/statsbomb/open-data), used under the StatsBomb Public Data User Agreement (non-commercial). ![StatsBomb](https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png)<!-- /generated:data_credit -->

The library xG (`silly_kicks.xg`, ADR-136) ships its logic and no fitted weights. This memo holds the measured evidence
of that logic: the numbers come from the release's research runs (a `train_xg` fit, its independent re-fit, and
`scripts/validate_xg.py` over both), each identified below by its run key and artifact checksums. Until those runs
exist, every number of this memo is open.

## The runs

| Run | Run key | Artifact checksums |
|---|---|---|
| The fit (`train_xg`, campaign `xg_research`) | open | open |
| The re-fit (`train_xg`, campaign `xg_reproduce`) | open | open |
| The validation (`validate_xg`) | open | its `metrics.json` |

## The model gates (both variants)

- ADR-131 `skill_gates` on the fit's out-of-fold predictions (each fold's matches held out of its fit): open.
- The repeatability evidence that replaces the ADR-126 ship gate (nothing ships): the reproduction check (`n_rows` and
  `n_positive` exact, `pr_auc` and `positive_rate` within 0.05 relative) and the per-shot label band (the positives
  equal a second count of the goals among the same fit shots, with the play type and the outcome read from the raw
  events, never the SPADL label; the positive rate in [0.05, 0.15]): open.
- The shot-context variant against the geometric variant on the same rows and folds (the fold rule): open.

## The evidence

1. Skill and calibration on the held-out open data per competition group, both variants, against the base rate and
   against StatsBomb's own xG as a reference (never a target): open.
2. The tracking providers that an xT-GK run serves (Gradient Sports, SkillCorner, IDSSE): skill and calibration against
   the goals with the shot counts, split by masked positions on a detection-aware provider (0, 1 or more, and no
   frame read); the share of shots the shot-context variant cannot score; IDSSE also against the DFL xG; per
   `time_source`, the gap from the shot time back to the frame the scene reads; the coverage of the three flags the
   xG reads (headers, free kicks, penalties) beside StatsBomb's held-out shots: open.
3. The World Cup 2022: the library xG from Gradient Sports tracking against the library xG from the StatsBomb freeze
   frames of the same shots (same team and period, period clocks within 2 s), with the unmatched count and every
   World Cup match that pairs with no unit, or with two or more, named with its shot count: open.
4. Construct validity: responsiveness (the xG falls with distance, rises with the goal-mouth angle, and falls with one
   more defender in the cone): open. Predictive transfer is items 1 to 3. Discrimination between subjects does not
   apply: the xG is a per-shot probability, not a subject's skill.

## What the number does not measure

The xG is the probability that a shot from this place and this scene is a goal, for an average finisher against an
average keeper of the fit population (men's senior StatsBomb open data). It does not measure the shooter's finishing
skill, the keeper's shot-stopping, the shot's placement or power (it is a pre-shot quantity), or a chance that ended
without a shot. A penalty is the fit data's conversion rate, not a model output. The shot-context variant has no value
for a shot without a usable scene.

## The known gaps of the inputs

Measured on the staged tracking corpus and the raw events (2026-11-28); `validate_xg`'s flag coverage gives the shares
of each run.

- Headers. Before owner ruling 98 the converters gave no Gradient Sports or IDSSE shot the head body part (0 of 1,363
  and 0 of 164 open-play shots), so the xG scored every header there as a foot shot. The Gradient Sports events code a
  header `HE` (261 of their 1,559 shots), which the converter now maps to head; the DFL events name it in
  `TypeOfShot` (30 of the 164 IDSSE shots), which the converter now reads for shots.
- Free kicks. SkillCorner has no free-kick shot type (0 of 20,516 shots): its direct free kicks read as open play.
  On IDSSE, DFL nests a direct free kick's shot in the free-kick event; the converter made each of these 4 shots
  (in 4 of the 7 matches) a completed free-kick pass. Owner rulings 103 and 104 fixed the parser and the converter,
  so they are `shot_freekick` now (an earlier count of top-level shots only, 0 of 164, missed them).
- Penalties. SkillCorner carries the penalty type (221 penalties against 20,516 shots).

## The same-date list

Every open-data match that shares only its date with a tracking unit (the hold-out keeps it in the fit), in full, from
the fit's `metrics.json`, each with the date and both sides' team names as each source spells them: open. The tracking
units that have no date held nothing out; the fit lists them (`units_without_meta`) and the cohort refuses them: open.
