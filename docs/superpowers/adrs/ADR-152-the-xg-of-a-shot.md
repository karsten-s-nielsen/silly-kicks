# ADR-152: The xG of a shot

| Field | Value |
|---|---|
| **Date** | 2026-12-25 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner): the library ships the code and the trainer of an xG model and no fitted weights (ruling of 2026-11-23); the xG goes into this cycle (2026-12-25) |
| **Amends** | ADR-036, ADR-047 and ADR-085, in one sentence each: the library has an xG now, and still no fitted xG model |

## Context

The library reads an xG in several functions, and each time from a column that the caller gives. SkillCorner and Gradient Sports have no such column. So 6,211 SkillCorner corners had shots and goals and no chance quality, and a keeper of these providers had no xG that he faced.

Three facts shape the decision.

1. **A model of one data set has the wrong level on another one.** A fit on the public StatsBomb data gives all SkillCorner shots together 513 goals too few (423 to 595).
2. **The shots after a corner are other shots.** With the place alone a fit on the public data reads them too high there: the sum is 203 above the 431 goals (165 to 243).
3. **Tracking data hold players whom no camera saw.** SkillCorner and Gradient Sports give an estimated place for them.

All numbers of this record are exploratory.

## Decision

1. **`silly_kicks.xg` gives each shot a probability:** `add_xg` with a fitted `XGModel`, and `out_of_fold_xg` for shots that have their own goals. The library ships the code and the trainer, and no fitted model.
2. **Two variants.** `place` reads where the shot is and what kind it is. `players` also reads the keeper and the defenders. A shot whose players are not known has no value in the second one. It never falls back to the place.
3. **`after_set_piece` is a feature:** at most 10 s after a corner or a crossed free kick of the same team. Its gain in log loss on the public data is 0.0020 (0.0014 to 0.0026) for the place. For the players no gain is shown; they have it too, because without it their sum after a corner is 55 too high (18 to 92).
4. **One form, a logistic regression on standardised features, for both variants.** A boosted form has a lower log loss on the public data by 0.0019 for the players. On tracking data that gain is not shown, and on 30 matches the logistic form is better (0.3167 against 0.3449).
5. **A provider's own shots give its level.** `out_of_fold_xg` fits on the other matches of the same provider. On SkillCorner its log loss is 0.3101, against 0.3229 for the fit on the public data.
6. **An estimated keeper gives no value. An estimated defender counts, and `xg_reads_estimate` marks the shot** where the features are others without him. The rule of the measure was: his place stands if the sum changes by less than 2 %. On Gradient Sports it changes by 2.6 %, so the rule failed there, and the owner decided on 2026-12-25: the value stays, with the mark.
7. **A penalty has the share of the penalties of the fit that were goals.**
8. **A missing xG stays missing in each reader.** Seven functions and one script took it as 0. They give a missing value now, or leave the row out of the mean.
9. **The trainer learns from the matches of men in the public data, without the FIFA World Cup 2022.** Gradient Sports tracks that tournament, so a user can hold the same shots.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Ship a fitted model | a value with no fit | the level is wrong on the next provider | the owner's ruling, and fact 1 |
| B. A boosted form for the players | 0.0019 less log loss on the public data | needs `xgboost`, and is worse with few matches | the use here is tracking data with few matches |
| C. The public fit with one step of level for each provider | needs few goals of the provider | a log loss that is 0.0074 worse on SkillCorner | the provider's own shots are enough |
| D. No value for a shot with an estimated defender | only seen players | the crowded shots go missing from each sum | the mark says which shots they are |

## Consequences

### Positive

- Each provider with shots and goals can have an xG, and so a chance quality for its corners and an xG that a keeper faced.

### Negative

- A user must fit a model or have goals to learn from.
- Without the estimated defenders the sum of the players variant on Gradient Sports changes by 2.6 %. `xg_reads_estimate` marks these shots, 17 of 174 on ten matches. Keep them in a sum, and give their number beside it.

### Neutral

- Two providers with two models do not compare. Each result names whose xG it reads.

## What it does not measure

The skill of the shooter, the quality of the contact, or anything after the ball leaves the foot. An xG after the shot (PSxG) is another model, and the library has none. The variant of the players is measured on the public data and on 47 tracked matches alone. The fit on men gives the shots of women 10.7 % too much with the place alone.

## Related

- **ADRs:** ADR-011 (artifacts without pickle), ADR-055 (a missing value and an unseen player), ADR-109 (detected players), ADR-128 (the pipeline), ADR-138 (the goal rule), ADR-141 (missing values), ADR-146 (corners).
- **Measured in:** `docs/research/xg_model/`, `docs/research/corner_routines/`.

## Amendment (2026-12-27): an estimated keeper gives an xG too

Point 6 says "An estimated keeper gives no value". The owner's ruling of 2026-12-07 replaces that sentence: the xG of the
variant `players` reads the estimated place of the keeper, and `xg_reads_estimate` is true. A seen keeper goes first where a
frame holds one of each kind. On Gradient Sports the depth of a keeper is held at 27.5 m (ADR-083).
