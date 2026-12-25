# xG in the library, the StatsBomb credit, the readers of a missing xG, and the validity of the keeper columns: design

| | |
|---|---|
| Date | 2026-12-25 |
| Status | Approved by the owner on 2026-12-25, with the answers of section 11.1. The forms that the owner did not take are cut out |
| Base | `main` at `93d00a13` (the release 4.162.0). Branch: `feat/xg-and-keeper-validity` |
| Commits | Three (section 10). Each commit has its own gate |
| New records | ADR-152 (the xG of a shot). Amendments: ADR-036, ADR-047 and ADR-085 (one line each), ADR-151 (the validity of the keeper columns) |

**This spec and its plan go into commit 1.** No message id, no finding id and no section of this file goes into the library, the tests or the docs.

**Words of this file**

- "Measured" means a count from a named result file (section 13). "By code" means that somebody read the named lines and ran nothing. "Calculated" means arithmetic on measured numbers. "Not known" means that no number exists.
- "The sample" is the standing sample: 30 SkillCorner, 7 DFL and 10 Gradient Sports matches. Where StatsBomb stands beside it, those are 28 more matches. A count with another set of matches names the set.
- "All SkillCorner matches" for xG are the 909 held matches with events: 20,963 shots without penalties and 2,422 goals. The corner memo reads 895 of them, those with tracking.
- "The open data" is the StatsBomb open data at the pinned revision `4b73468`.
- "Level" is the sum of the xG minus the number of goals. An interval is a 95 % interval from 2,000 draws of whole matches, if the text names no other count.
- "After a corner" means: at most 10 s after a corner of the same team, in the same period.
- "The older branch" is `feat/release-refit-4144` at `9e23ac6b`, which holds an xG that never landed. It is the reference for this part and not its source.
- "The draft" is a scratch copy of the base with the drafted parts in it. It is the basis of the build, not the build. Each line lands through this spec, failing test first.

**Each number of this cycle is exploratory.** The measures and the memos read the season 2025/26 too (decisions 72 and 89). No value of a single corner, shot or match of that season goes into a message, a paper or a file of the repository.

## 1. What a user gets

1. **An xG for each shot.** `silly_kicks.xg` gives a shot the probability that it is a goal: from its place, or from its place and the players around it. The library ships the code and the trainer, and no fitted model.
2. **The corner memo gets an xG on SkillCorner.** Today 6,211 of its 8,551 SkillCorner corners have shots and goals, and none has an xG. Each of them gets the sum of the xG of its shots, from a model that did not see the match.
3. **A keeper gets the xG that he faced,** with two calls: `add_xg`, then `add_defending_gk_player_id`, which exists. The sum over the shots of a keeper is one `groupby`. `compute_shot_stopping` is not the function for this: it reads an xG after the shot, and there a missing value means "not on target".
4. **A header is a header on DFL, Gradient Sports and Metrica.** Today their headed shots are shots with the foot, and so are other headed actions of Gradient Sports and of Metrica.
5. **A shot with no xG is not a shot with an xG of 0.** Seven functions and one script read it as 0 today. And a goal of the atomic actions has the xG of its shot, where it has none today.
6. **The models that learned from StatsBomb open data credit StatsBomb as the terms ask.** Today `NOTICE` and three of the four cards name the open data in words. The card of the corner run zones names StatsBomb, and not that a part of its data is open. The logo is in none of them.
7. **A memo says if the keeper columns of 4.162.0 show the keeper,** or only the corner and the team.

## 2. What is in and what is not

### 2.1 The owner's words

**Decision 189.** The question named five forms of the next cycle. Form 1: "xG in the library and the validity check of the keeper columns, with both builders as in the corner cycle." The answer, on 2026-12-25: **"1"**. The same text says: "Ragna builds it again in minimal form, with Part Deux's code as the oracle (there: 1,009 library lines and 1,367 script lines)", and "The size on this tree is not measured for either part. The spec gives it, and a cut comes back to you as one question."

**Ruling 18** (2026-11-23), as the record of the older branch gives it (`progress.md` line 572, sha256 `22e84ca3c08bb5f0`): "Repeatable logic, no shipped weights (Recommended)". The record adds: "The library ships the xG CODE [...] and the trainer pipeline on the pinned public open data; the fitted artifact stays private". **The limit of this source:** the record is a text of that session. The dialog itself is not found.

**Ruling 22** (the same record, line 582): "Credit now, own spec (Recommended)". The credit was built on the older branch alone and never reached `main`. The other half of the ruling, a refit or a retirement of the five models, is its own spec and not a part of this cycle.

**Ruling 20** (the same line): "Keep the match (Recommended)". It kept a hold-out of the older trainer: each match of the open data that a tracking provider also has stays out of the fit. Section 3.4 replaces the rule by a fixed list, and it gives the ground and the limit.

### 2.2 In

| Part | Section |
|---|---|
| The package `silly_kicks.xg`, with two variants | 3.1, 3.2 |
| The level of the values on SkillCorner: a model of the provider's own shots | 3.3 |
| The trainer on the open data, one fit as Hugging Face jobs, one memo of the fit | 3.4 |
| The players around the shot on tracking data | 3.5 |
| `sum_xg` in the corner memo for each provider | 3.6 |
| The StatsBomb credit | 4 |
| The headers of DFL, Gradient Sports and Metrica | 5 |
| The readers of a missing xG | 6 |
| The sentence "ships no xG model" in each live place | 7 |
| The validity memo of the keeper columns | 8 |
| The corrected test of the corner memo and of the keeper-decision memo | 3.7 |

### 2.3 Not in

- **By decision 189:** L2 with its three debts, item 12b, L3, the campaign cycle, 3b, the id-gate cycle, the 37 old drivers and the keeper probe of xCross.
- **By ruling 22:** the refit or the retirement of the five models that learned from open data.
- **DFL penalties and DFL direct free kicks.** The DFL converter gives them another type, so they get no xG. On the sample these are 3 penalties and 4 direct free kicks. The repair exists as a patch file and goes with L2, because it moves the training rows of three shipped fits: 182 of 2,005,288 xShot labels in 6 of 7 matches, 2,549 of 40,113 seconds of the score state in 3 matches, and 40 s of the phase in 4 matches (measured). This is the owner's answer (section 11.1).
- **Other body codes of Gradient Sports.** The events of the ten sample matches have 21 more codes in 1,060 places, most of them `TWOHANDS` (437) and `VM` (280). No text of the provider says here what each means, so no converter reads them, and such an action keeps the part `foot`. Their place in the lineup needs the owner's word.
- **The xT-GK runs of the older branch.** They are a row of their own: `TODO.md` line 61, "Rebuild the xT-GK v2 scripts on pining and delete the Databricks loader". Decision 189 does not name it. That row waits for an xG source, because "SkillCorner has none". After this cycle that sentence is out of date, and commit 1 corrects it on the owner's word (section 11.1). The price of the row in this cycle is not measured.
- **The second fit of the older branch,** which repeats the first one. The test of the pipeline with one and with two workers shows the same.

## 3. The xG of a shot

### 3.1 The functions

```python
# silly_kicks/xg/__init__.py
def add_xg(actions, frames=None, *, model) -> pd.DataFrame
def xg_features(actions, frames=None) -> pd.DataFrame
class XGModel(variant)          # .fit(features, goals)  .predict(features)  .save(path)  .load(path)
def out_of_fold_xg(features, goals, game_ids, *, variant, n_folds=5) -> np.ndarray
XG_FEATURES: dict[str, tuple[str, ...]]
XG_COLUMNS: dict[str, Any]
```

Two more public names go with them: `silly_kicks.bridge.to_shot_frames(tables)`, the frames of the shots of a StatsBomb match from the freeze frame of each shot, and `silly_kicks.spadl.goal_mask`, the goal rule that exists and is private today.

**`add_xg` adds three columns:**

| Column | Type | Meaning |
|---|---|---|
| `xg` | float64 | the probability that the shot is a goal; missing for an action that is no shot, and where a feature is not known |
| `xg_source` | object | `place`, `players` or `penalty_rate` |
| `xg_reads_estimate` | boolean | true if the xG reads the place of a defender whom the provider estimated: without him the shot has other features. Missing where the xG reads no player: with a model of the place, for a penalty, and for a shot with no xG. (`xg_features` gives the mark of the features, so it can be true there.) |

**Edge cases**

| Case | What the function does |
|---|---|
| The actions have one of the three columns | `ValueError`. A provider's own xG is never replaced |
| A model of the players with no frames, or a model of the place with frames | `ValueError` that names what is wrong |
| A shot with no team, no time, no body part or no place | no value |
| No seen keeper, two keepers, or a defender with no place | no value in the variant of the players. It never gives the value of the place alone |
| A penalty | the share of the penalties of the fit that were goals, in both variants. A fit that saw no penalty gives a penalty no value (the older branch refuses such a fit) |
| A shot from the goal line or from behind it | the place: the angle between the posts is 0. The players: no value |
| The body part `head/other` of Wyscout | a header. Wyscout has one mark for the head and the body |
| Atomic actions | not read. Give the standard actions their xG first, then `convert_to_atomic(actions, preserve_native=["xg"])` |
| A model with no fit, a changed file, or features that the library now computes in another way | `IntegrityError` |

A saved model is `model.json` with `SHA256SUMS`: numbers alone, no pickle. `load` compares the features on fixed frames and the direction, as each shipped model does.

### 3.2 The features and the form of the model

**The place:** the distance to the centre of the goal, the angle between the posts, their product, header, direct free kick, and `after_set_piece` (at most 10 s after a corner or a crossed free kick of the same team). **The players** add five: the distance of the keeper from the goal line, the distance of the keeper from the line between ball and goal, the open share of the goal, the defenders in the triangle of ball and posts, and the distance of the nearest defender, at most 30 m.

**Why `after_set_piece` is a feature.** The older branch does not have it. Without it the place reads the shots after a corner too high. On the open data 431 goals come from 5,068 such shots, and the sum of the xG is 203.4 too high (165 to 243). The provider's own xG, which sees the players, is +22.6 (-14 to 59) there.

| `after_set_piece`, logistic form | Gain in log loss | Level after a corner, without / with it |
|---|---|---|
| Open data, place | 0.0020 (0.0014 to 0.0026) | +203.4 (165.2 to 243.0) / +7.8 (-29.7 to 44.7) |
| Open data, players | 0.0002 (-0.0001 to 0.0004) | +55.3 (18.4 to 91.9) / -1.4 (-38.9 to 34.6) |
| SkillCorner, its own shots, place | 0.0015 (0.0007 to 0.0022) | +102.6 (70.8 to 134.8) / +9.6 (-21.2 to 40.9) |

**The gain is the ground, and not the level.** A mark gives its own group the right total by construction. The group here is a corner or a crossed free kick, so the level after a corner alone is near to that identity. **For the players no gain in log loss is shown.** They have the feature too, because without it their level after a corner is too high, and one list of marks for both variants is the smaller code.

**Three builds were drafted and measured.** All three pass the same tests of the package.

| | (a) logistic for both | (b) logistic for the place, boosted for the players | (c) boosted for both |
|---|---:|---:|---:|
| Lines of `_model.py` | 174 | 198 | 178 |
| Needs the extra `xgboost` | no | for the players | for each user and for the memo |
| Log loss on the open data, place / players, with `after_set_piece` | 0.2646 / 0.2513 | 0.2646 / 0.2495 | 0.2633 / 0.2495 |

The open data here are 1,551 matches, 38,279 shots and 3,636 goals. The goal rate alone gives 0.3139, and the provider's own xG gives 0.2482.

**On tracking data the difference between the forms is not shown.** The models are fit on the open data and value shots of the sample:

| | SkillCorner | DFL | Gradient Sports |
|---|---|---|---|
| Shots / goals | 707 / 82 | 164 / 16 | 218 / 22 |
| Log loss of the goal rate / place / players logistic / players boosted | 0.3548 / 0.3395 / 0.3221 / 0.3288 | 0.3197 / 0.2933 / 0.3088 / 0.2937 | 0.3574 / 0.3531 / 0.3330 / 0.3515 |
| Place over the goal rate | 0.0153 (-0.0105 to 0.0399) | 0.0265 (-0.0242 to 0.0706) | 0.0044 (-0.0547 to 0.0614) |
| Players logistic over place | 0.0173 (-0.0001 to 0.0383) | -0.0155 (-0.0643 to 0.0235) | 0.0200 (-0.0143 to 0.0723) |
| Players boosted over players logistic | -0.0066 (-0.0166 to 0.0046) | 0.0151 (-0.0034 to 0.0306) | -0.0185 (-0.0549 to 0.0036) |

Each interval of these three rows holds 0. **What 47 matches can decide:** that the headers were read wrong (section 5), and how much the estimated players move a value (section 3.5). **What they cannot decide:** which variant or which form is right for a provider. These models do not have the feature `after_set_piece`; they were fit before it.

**The gold standard is form (a).** It has one form of code and no extra for a user. It gives a small data set a stable fit: on 30 SkillCorner matches the logistic form has a log loss of 0.3167 and the boosted one 0.3449 (measured with the place alone). On all SkillCorner matches the boosted form gains 0.0011 (-0.0002 to 0.0025), which is not shown.

**This deviates from the older branch.** Its rule takes the boosted form if the mean gain of the folds is larger than their spread. On the open data that rule takes the boosted form for the players (gain 0.0021, spread 0.0005, without `after_set_piece`; with it the gain is 0.0019, 0.0009 to 0.0029). The ground for the deviation is the use: this library values tracking data with few matches, and there the gain is not shown.

**The scale of the features.** A logistic regression with a penalty reads a large number as a small weight. So `fit` brings each feature to mean 0 and spread 1 first, and the saved model holds both. The strength of the penalty is the default of scikit-learn, as in the other logistic fits of the library. A fit with almost no penalty (`C=1e4`) gives the same log loss to five decimals on all SkillCorner matches (0.31009) and on the open data (0.26458 and 0.25133). On 30 matches the two are 0.000009 apart. The reason to take the default: scikit-learn 1.10.0 says "`C` was deprecated in version 1.10 and will be removed in 1.14. Use `alpha` instead", and the version 1.9.0 of the fit environment has no `alpha`. The type check runs with 1.10.0 and refuses a number for `C`: `Argument of type "float" cannot be assigned to parameter "C" of type "str" in function "__init__"`.

### 3.3 Whose shots the model learns from

This is the main design point. A model of one data set can be right about the order of the shots of another one and wrong about their level. Measured on all SkillCorner matches with the variant of the place, logistic:

| Form | Log loss | Level, all shots | Level, after a corner (2,855 shots, 300 goals) |
|---|---:|---|---|
| The older branch: the fit on the open data, without `after_set_piece` | 0.3238 | -513.3 (-595.3 to -423.3) | +21.0 (-9.9 to 52.2) |
| (i) the same fit with `after_set_piece` | 0.3229 | -534.5 (-616.0 to -446.6) | -80.0 (-111.3 to -48.9) |
| (ii) **the provider's own shots, in five folds of matches** | **0.3101** | -0.2 (-80.9 to 89.0) | +9.3 (-21.7 to 40.5) |
| (iii) the fit on the open data with one step of level for the provider | 0.3175 | -0.1 (-82.2 to 90.5) | +5.6 (-24.7 to 36.8) |

The line of the older branch and those of (i) and (iii) are from one run with four folds, and that of (ii) is from the library's own function with five. The goal rate of SkillCorner alone gives 0.3579. For form (ii) the level after a corner is -1.0 (-23.2 to 21.5) for the 1,269 headers with 156 goals, and +10.3 (-10.4 to 31.1) for the 1,586 other shots with 144 goals. After a crossed free kick it is -9.5 (-28.8 to 9.1).

**The gold standard is form (ii).** It has the lowest log loss and the right total. The fit on the open data gives SkillCorner over 500 goals too few, in both of its forms. The level of the older form after a corner holds 0, but only because two errors go against each other there: its headers are at -15.9 (-37.8 to 6.4) and its other shots at +36.9 (15.8 to 58.1). Form (ii) beats form (iii) by 0.0074 (0.0049 to 0.0100, both with four folds), and with 30 matches still by 0.0033 (0.0012 to 0.0056).

**What each form costs**

| | (i) | (ii) | (iii) |
|---|---|---|---|
| What must run | the open-data fit, then its file for the memo run | nothing before the memo run: the folds take seconds inside it | the open-data fit, its file, and the step inside the memo run |
| What stays private | the fitted model | no model is kept | the fitted model |
| Lines for it beyond the package | the read of a model by checksum in the memo: not drafted | `own_xg`, in the memo seam of section 3.6 | both |

**A provider with few matches.** With a fit on 30 SkillCorner matches the level after a corner is +25.9 (-6.1 to 58.6). The interval holds 0, but it is wide. The log loss there is 0.3167. Form (iii) gives 0.3200 with the logistic form and 0.3154 with the boosted one, and its level after a corner is +23.4 (-8.5 to 55.8) and +22.2 (-8.4 to 54.8). So with few matches no form is shown to be the right one, and there the open-data fit has its use.

**Two limits.** The total over all shots is right by the construction of form (ii), and so is the total of the shots that `after_set_piece` marks. The headers, the other shots and the two set pieces apart are no such identity. And only the place was measured on all matches: there is no such line for the players before the memo run.

### 3.4 The trainer and its one fit

`scripts/train_xg.py` is a pipeline of ADR-128: `refs`, then `shots` (one unit for each match), then `fit` (one unit for each variant).

**What this fit is for.** The memo does not read it (section 3.3). It has three uses: the proof that the shipped trainer runs on the public data from end to end, a start for a provider with few matches, and the public repeat of the method. Its result stays in the private bucket of the run (ruling 18), and the memo `docs/research/xg_model/` gives its scores and its checksums.

**The fit population, in exact words:** each match that a match list of the pinned open data names, of a competition of men that is not youth football, without the FIFA World Cup 2022. These are 65 of the 80 listed releases: 2,586 matches, 64,363 shots without penalties with 6,512 goals, and 732 penalties with 559 goals. The shoot-out after a match is not in. Each of the 64,363 shots has a freeze frame.

| Competition | Matches | Competition | Matches |
|---|---:|---|---:|
| La Liga | 867 | African Cup of Nations | 52 |
| Ligue 1 | 435 | Copa America | 32 |
| Premier League | 418 | Champions League | 18 |
| Serie A | 381 | Major League Soccer | 6 |
| Indian Super League | 115 | Copa del Rey | 3 |
| UEFA Euro | 102 | UEFA Europa League | 3 |
| FIFA World Cup, 7 releases before 2022 | 83 | Liga Profesional | 2 |
| Bundesliga | 68 | North American League | 1 |

**The pin is complete for its lists.** The 80 lists name 3,961 matches, and each has its event file. The pin holds 274 more event files that no list names. 272 of them lie in the range of ids of the Bundesliga season of 2015/16. The fit takes none of them.

**What is left out, and why**

| Group | Matches | Ground |
|---|---:|---|
| The FIFA World Cup 2022 | 64 | from the older branch: Gradient Sports tracks these matches, so a user who values them would get a value from a model that saw the shot |
| Women | 1,310 | from the older branch: "every serve population of the tracking corpus is men's football". Now also measured, below |
| The youth match | 1 | from the older branch: "not youth" |

**The hold-out of ruling 20.** The older branch left out each open match whose day and teams are those of a tracked match. **This spec replaces that rule by a fixed list: "without the World Cup 2022".** Measured with the match lists and the metadata: the old rule marks 65 of the 980 held tracked matches. 64 are the World Cup 2022. The other one is a SkillCorner match that shares its day and both team names with a match of women in the open data (Liga F, 2023/24). All SkillCorner matches are men's, so it is another match. So the list leaves out the same matches as the rule, and a public trainer needs no licensed data for it. **The limit:** the list is right for the matches that are held today. A tracked competition that comes later, and that the open data have too, is not left out until somebody adds it. The model card says that the fit does not know which matches a user has.

**Matches of women.** The record of the measure was written before its run. The fit on men, applied to the 33,879 shots and 3,559 goals of women:

| | Place | Players |
|---|---|---|
| The fit on men: level on women | +380.2 (266.7 to 495.4), 10.7 % too high | -17.2 (-124.0 to 91.7) |
| Its log loss against a fit on women alone | 0.0023 worse (0.0014 to 0.0032) | 0.0006 worse (0.0000 to 0.0013) |
| One fit on both: the log loss of men | 0.0003 worse | 0.0002 worse |
| One fit on both: the level on men | -221.1 (-366.6 to -75.4) | +18.3 (-121.1 to 157.6) |

So one fit for both populations is no form for the place: it moves the men's level.

**So the trainer has an option `--women` that takes the releases of women,** and each population gets its own fit (the owner's answer, section 11.1). Price: 5 more lines against `main`, one in the trainer and four in its test (measured), and one more variant in the launch.

**No held match reads a fit for women today** (measured, by metadata): all 909 SkillCorner matches are men's. The 161 held matches of women are StatsBomb ones, 125 of the open data and 36 licensed, and each StatsBomb shot has the provider's own xG. The option gives both populations the same method. Its use for the data at hand is none.

**The trial of the trainer.** On one release (La Liga 2015/16, 380 matches) the draft gives 383 units in 34 s with 8 workers, and log losses of 0.2751 and 0.2618. Two runs with another number of workers and machines give the same bytes. The whole fit is about 30 minutes of one core (calculated).

**The launch.** The staged data set `sb_open` exists in the private storage. Five jobs of the campaign `cycle1` and four of `cycle6_refit` read it. So the fit needs no upload and no new data record. It needs one campaign file with one job (about 25 lines). The result comes back with `retrieve`, because no committed model exists that `verify` could compare.

### 3.5 The players around the shot on tracking data

**A place that the provider estimated.**

- **An estimated keeper gives no value,** as in `add_corner_gk`. On the sample that is 41 of 707 SkillCorner shots, with 5 goals, and 21 of 218 Gradient Sports shots with 1.
- **An estimated defender counts with his place, and `xg_reads_estimate` marks the shot.** The rule was written before the measure: the value stands if the sum changes by less than 2 % over all shots, and by less than 5 % in the corner windows, when the estimated defenders are left out.

| Change of the sum without them, logistic / boosted | All shots with a seen keeper | In a corner window |
|---|---|---|
| SkillCorner, 663 shots, 55 of them in a window | +1.4 % / +1.1 % | +4.1 % / +3.5 % |
| Gradient Sports, 175 shots | **+2.6 %** / +1.7 % | not measured |
| DFL | 0: it has no estimates | 0 |

The models of this measure do not have `after_set_piece`. The next table has 174 Gradient Sports shots with a value and this one has 175. One shot with a seen keeper has a defender with no place, so the package gives it no value (`noplace_count.out`).

**The rule fails on Gradient Sports for the logistic form, which section 3.2 chooses.** It passes there for the boosted one. By its words such a shot gets no value. A rule that was set before the run and then failed is the owner's to set aside. **The owner set it aside (section 11.1): the value stays, with the mark.** A shot with an estimated defender in the way is a crowded shot. Without a value it would go missing from each sum. The mark shows it. The older branch does another thing: it takes an estimated defender out of the scene, so the shot reads as a free one.

**What speaks against it:** ADR-151 rejected the estimated places for the keeper columns as "a value that looks measured and is not". There the place itself is the result. Here it is one part of a value, and `xg_reads_estimate` names it. No run of this cycle values a shot of Gradient Sports. The advice to a user: keep these shots in a sum, and give the number of them beside it.

| Shots of the sample | With a value in the variant of the players | Of them with an estimate in it: these have the mark |
|---|---:|---:|
| SkillCorner, 707 | 663 | 28 |
| Gradient Sports, 218 | 174 | 17 |
| DFL, 164 | 164 | 0 |

**The frame.** The players come from the frame that the linkage gives the action. It is the nearest one, so it can lie after the shot. The older branch takes the last one at or before it. On the sample no such frame of SkillCorner or DFL lies after the shot. On Gradient Sports 107 of 218 do, by at most 0.001 s (measured).

**Two scenes.** In the freeze frame of StatsBomb a person marked the players. On SkillCorner a camera saw them, or the provider estimated them. A model of the one is not proven on the other, which is one more ground for form (ii).

### 3.6 The corner memo

`scripts/validate_corners.py` gets the xG of the provider's own shots inside its run. No shot gets a value from a model that saw its match. No model file is made.

**`sum_xg` is read for each provider alone.** The published memo pools it: 3,089 corners of StatsBomb and DFL, a likeness of 0.042 with a limit of 0.050 by chance, p 0.196 one way. The rule of the loader (`scripts/_loader_pining.py:681-686`) says that these are different models that "are NEVER pooled across providers", so the published line is wrong in its form. It goes out. Three blocks replace it:

| Provider | Whose xG | Corners with a `sum_xg` |
|---|---|---|
| SkillCorner | the library's, form (ii), the place | up to 6,211 |
| StatsBomb | the provider's own | 3,032 at most |
| DFL | the provider's own | 57 at most, too few for a verdict |

**What the memo reports beside it**

1. **The level of the own xG** after the corners, for both variants: all shots, headers and the others, each with its counts and its interval from 1,000 draws of whole matches.
2. **The coverage** for each provider, without the shoot-out: shots, goals, headers, free kicks, penalties and shots with known players. A mark that a converter does not give stands there as 0. On the sample: DFL 164 shots, 16 goals, 30 headers, 0 free kicks, 0 penalties; SkillCorner 715, 87, 103, 2, 8, and 663 with the players.

**When the sums of the own xG may be read.** The result file says it (`may_be_read`), by a rule from before the run. The headers and the others after a corner must both have an interval that holds 0, and no end of it may lie farther from 0 than 25 % of the goals of that group. The 25 % is a choice; no measure gives it. The line of all shots is no part of the rule, because it is near to an identity. The second half of the rule is there because on few matches each interval holds 0. **What a pass means:** no wrong level is shown. It does not mean that the level is right.

**The result for the place is open.** Section 3.3 has the level on 300 goals, at most 10 s after a corner. There the far end is 14.9 % of the goals for the headers and 21.6 % for the others (`level3.out` `02e6ed11358b4ca7`). The memo has fewer shots: those in the windows of the 6,211 SkillCorner corners with a time. The released `docs/research/corner_routines/metrics.json` has a mean of 0.2789 shots and 0.0299 goals for them, so about 1,732 shots and 186 goals. With the level scaled by the number of goals and the width by its root, the far ends are about 19 % and 25.5 % (calculated). So the place can miss the 25 % by little. The limit does not move for that.

**If `may_be_read` is false for the place,** the memo writes: "The level of the own xG after a corner is not shown to be right, so this memo reads no `sum_xg` of SkillCorner." The numbers stand in the result file. No leg of that block carries a claim then. The StatsBomb block does not change, because its xG is the provider's own. The result goes to the supervisor before a text is written. No limit changes, and no second run follows.

The sums of SkillCorner are of the place, because it has a value for each shot. The players have none for 44 of the 707 shots without penalties on the sample; for 41 of them the provider estimated the keeper.

**Which test carries a claim on `sum_xg`.** The memo has two legs that compare teams: "one way", and "net of the opponent". The second builder put made values with no effect of the attacking team on the real corners (`opponent.out`, 200 runs a line). This share of the runs had a p below 0.05, where 0.05 is right:

| The made values hold | One way | Net of the opponent |
|---|---:|---:|
| nothing | 0.06 | 0.47 |
| an effect of the defending team | 0.77 | 0.47 |
| an effect of the match | 0.62 | 0.96 |

So both legs can find a team where there is only an opponent or a match. The made values are shots and all providers together; for `sum_xg` on SkillCorner alone these rates are not measured. **The owner's answer to question 191 is the corrected test of section 3.7, for both memos, and both run again.** What follows for this memo:

- The leg net of the opponent within its season carries the claim about teams and `sum_xg`, for SkillCorner and for StatsBomb, each alone. For SkillCorner that needs a `may_be_read` that is true for the place.
- That leg passed its check on made values with the form of a `sum_xg` (section 3.7.5).
- No claim is read from the DFL block, because 7 matches are too few. The file can hold a number there.
- The leg "one way" is the new test too, and it is a description.

A result that finds no difference is "not shown". It is never "no difference".

**A provider with too few shots for a fit** gets no own xG, and the result file gives the reason. It does not stop the other providers.

**The trial on the draft of r2.** 30 SkillCorner, 7 DFL and 3 StatsBomb matches ran in 128 s with 8 workers on the DGX. 285 of 355 corners got a `sum_xg`: 205 of 275 on SkillCorner, 57 of 57 on DFL and 23 of 23 on StatsBomb. The level on 55 shots and 9 goals was +0.1 (-4.5 to 3.9) for the place, and `may_be_read` is false for both variants: so few goals cannot show a level. The run on 12/22 of the whole memo took 43 minutes; the added part has no measured price for all matches.

**Each other number of the memo must stay the same.** The models of the corners do not change, and the counts do not read an xG. On the 40 matches of the trial the script of the base ran too. The two results have 74 values at the same place, and 73 are equal. The other one is the digest of the input contract, which names one more function now, `out_of_fold_xg`. A changed value outside the xG blocks stops the cycle until its cause is known. The lines of the two legs change too, and section 3.7 names them.

### 3.7 The corrected test of the two memos

The owner chose answer A to question 191 on 2026-12-25 (decision 191): both memos get the corrected test and new numbers. **What is wrong.** Two released memos take the mean of the OTHER teams of an opponent, or of the OTHER keepers of a club, from each row. All rows of one team share the error of that mean, and the old null does not hold it. The rows of one match are also alike, and the old null orders single rows. On made values with no effect of the attacking team, the corner leg "net of the opponent" finds one in 47 of 100 runs, and not in 5. If the matches differ in their rate, it is 96 of 100, and the one-way leg finds one in 62 (measured, `opponent.out`, 200 runs for each line). The released keeper leg net of the club finds an effect in 100 of 100 runs in each of four conditions with no keeper effect, on the 909 matches of its own memo (measured, `gkd_old.out` `8bbc9d395d44b55a`, record `kv_gkd_old_record.md` `c46a7dcea90ae274`). **What takes its place:** `icc_test` of section 8.5.2. The orders move whole matches, and they stay inside one season of the opponent, or of the club.

#### 3.7.1 What changes

| | |
|---|---|
| Corner memo | New numbers for the team one way, for the team net of the opponent in its season, and for the team with the routine out |
| Keeper-decision memo, net of the club | A new number for the keeper inside one season of the club. The check of this leg ran on the same 909 matches, with 12 conditions of 4,000 runs and the limits 0.040 and 0.060 (`gkd_check.out` `34636a5a6bda26a7`, rule before the run in `kv_gkd_record.md` `92c6d9dca9263d1b`). Eleven gave 0.0400 to 0.0522. One gave 0.0390, under the lower limit: even counts, the decisions of a match alike, no effect. There the leg finds an effect less often than the nominal 0.05. The owner accepted that line with answer A. The memo states it beside the number, with the condition and the words "not passed by the rule that stood before the run; accepted by the owner" |
| Keeper-decision memo, one way | A new number |
| Keeper-decision memo, `team_fixed_effect`: the value less the mean of the whole club, with the keeper in it. **Its rate on made values with no keeper effect:** it finds one in 0 of 100 runs, and its middle value lies below zero (`power.out` `202ce916a0e42aae`, on the matches of the corner keepers, with a share of the club of 0, 0.2 and 0.4). On the matches of the keeper decisions, and with a club that changes between two seasons: not measured. Its power: not measured | It goes out. The leg inside one season of the club takes its place, and the memo says why |
| The one-way ICC of the club | It goes out, for two reasons that the memo and the CHANGELOG name. It has no check on this structure, and it cannot tell a club from its keepers, which the leg of the keeper says already |
| The block `reconstruction` | It stays as released, by a new option of the script. It reads no leg that changes: it holds a rank correlation and the t statistics of a sweep. A new run of it is the optional pass `--reconstruction`. That pass needs the tracking of the 889 SkillCorner matches and the 60 StatsBomb 360 matches of the released run, about 4 hours in one process (calculated from 6 matches, `gkd_recon.out`). Its numbers would move for other reasons: the goal kicks, the pictures and the weights of the pass model are new since then |

#### 3.7.2 The tests that fail first

- `tests/scripts/test_validate_corners.py`: `test_the_level_of_the_defending_team_is_not_the_team_that_attacks_it` and `test_a_defending_team_that_changes_between_seasons_is_not_the_team_that_attacks_it`. On the release each fails, because the result has no leg `net_of_opponent_season`.
- `tests/scripts/test_gk_decision_battery_kernels.py`: `test_a_team_effect_is_no_keeper_effect_inside_the_team`, `test_a_keeper_effect_is_found_inside_the_team`, `test_a_team_that_changes_between_seasons_is_no_keeper`, and `test_a_kept_block_names_the_run_that_made_it` for the option that keeps `reconstruction`.
- The tests of `icc_test` are those of section 8. In their file `test_reliability_functions_are_shared` asks for `icc_test` in both memo scripts, and `test_shared_icc1_matches_both_drivers_numerically` goes out, because the keeper-decision script reads no `icc1` any more. The functions `icc_vs_permutation` and `opponent_adjusted` of the corner memo go out with their three tests.

#### 3.7.3 The lines

Added / removed. Each row counts the diff files that it names. They are in `D:\Temp\sk-extra\plan\`, made against the tree of r3 (`8e8cfebb202d398c`). They apply in their order on the present tree too (`4612e472e19c971e`, `try_patches_r5.out` `0a020136b1bdde89`). The two `metrics.json` and each `N` in a text come from the runs.

| | Lines |
|---|---:|
| `scripts/validate_corners.py` and its test file: `memo_corner_shared.patch` `abf8723114d68a5a` | 62 / 102 |
| `scripts/validate_gk_decision.py` and its test file: `memo_gkd_answerA_own.patch` `4207ea87dace4fe7`. Two older tests of `tests/scripts/test_reliability_module.py`: `memo_reliability_shared.patch` `674bc6b0a7fd7c55` | 91 / 109 |
| Texts of both memos, the how-to, two context files, one model card, ADR-092, CHANGELOG: `memo_texts_answerA.patch` `7bebb6ca1a3c977e` | 79 / 41 |
| **Beside section 8, which is built in this cycle:** the sum of the three rows | **232 / 252** |

#### 3.7.4 The runs and the gates

| | |
|---|---|
| Corner memo, on the DGX | the memo run of this cycle, which section 3 needs already. The last whole run took 43 minutes with 16 workers |
| Keeper-decision memo, on the DGX | one more run on the stored events: 86 s in one process for the rows (calculated from 18 matches in 1.7 s), and some seconds for the orders. It reads the same 909 matches as the release, and all their files are in the cache (counted, `gkd_cache.out`), so it downloads nothing |
| Gates of the owner | the memo run (its question names both memos), then the commit of the results |

The stop rule of section 3.6 ("each other number stays the same") cannot hold for the three legs of the corner memo. It holds for each number but the `icc`, `null_p95` and `p` of `discrimination_one_way` and `net_of_team`. Task A8.5 of the plan names each path that may move, and `n` of a leg that stays is not one of them.

#### 3.7.5 The published numbers that move

- **Corner memo, 4.162.0:** the ICC, the 95th percentile of the null and the p of `n_shots`, `n_goals` and `sum_xg` in `discrimination_one_way` and in `net_of_team`. The key `opponent_adjusted` becomes `net_of_opponent_season`. The claim that rests on them is "teams differ in the shots after a corner, also net of the opponent" (released p < 0.001 and 0.009). It can fall. The means, the transfer and the agreement of the providers do not move.
- **Keeper-decision memo:** `team_one_way` goes out (released 0.036 for `decision_value`, 0.033 for `sel_efficiency`, 0.026 for `decision_pct`), and so does `team_fixed_effect` (0.0026, 0.0023, 0.0003). The numbers of `discrimination_one_way` and `net_of_team` for `decision_value`, `sel_efficiency` and `decision_pct` move. The new `metrics.json` takes the place of the released one in `docs/research/`. The file of the release 4.162.0 keeps the old numbers as the record of that run.

**Which leg carries a claim about `sum_xg`.** `net_of_opponent_season` carries it for SkillCorner and for StatsBomb, each alone. **For SkillCorner there is one condition:** `may_be_read` is true for the place. If it is false, the memo makes no claim there and writes the sentence of section 3.6. The rule of the check of this leg stood before its run: 4,000 runs for each line on made values with the form of a `sum_xg`, limits 0.040 and 0.060 (measured, `sumxg.out` `5206bac498949c18`, rule in `kv_sumxg_record.md` `46124081acaa2b2f`). The one-way leg stands beside it as a description: in one StatsBomb line it is over the limit (0.0648). **The limit of this check:** on SkillCorner 6,211 of 8,551 corners have a value, and the check took the corners with no value at random, each alone. If whole matches have none, or corners of one kind, the check does not cover it.

| Made effect | SkillCorner: the leg / one way | StatsBomb: the leg / one way |
|---|---|---|
| none | 0.054 / 0.053 | 0.057 / 0.047 |
| a rate for each match | 0.056 / 0.051 | 0.055 / 0.043 |
| a rate for each defending team, the same in each season / new in each season | 0.049, 0.052 / 0.051, 0.051 | 0.052, 0.052 / 0.065, 0.059 |
| **Verdict of the leg** | **passed** | **passed** |
| a rate for each attacking team, small (0.05) / large (0.1), found in | 0.66, 0.995 / 0.68, 0.998 | 0.19, 0.64 / 0.26, 0.86 |

On StatsBomb the leg misses four of five small effects, so "not shown" there says little. No claim is read from the DFL block, because 7 matches are too few; the file can hold a number there, because the code makes the leg for each provider.

## 4. The StatsBomb credit

**What a user gets.** Each shipped model that learned from the open data says so on its card, with the name and the logo, and `NOTICE` lists them.

**The ground.** The README of the open data asks each publication that is based on the data to name StatsBomb as the source and to use its logo. `NOTICE` (lines 16 to 18, 485, 574) names the StatsBomb Open Data at each of the 67 release tags from 4.100.0 to 4.162.0. Each of the four cards names StatsBomb at each of these tags that has the card. The cards of pass completion and of win probability say "open-data", and the card of expected success says `statsbomb-open`. The card of the corner run zones does not say that 291 of its 327 StatsBomb matches are open. The word "logo" is in none of these files at any of the tags (`credit_tags.out`). Ruling 22 of 2026-11-23 said to add the credit; the first release after it is 4.145.0.

**Which models**

| Model | Its data | Its credit |
|---|---|---|
| `expected_passing`, `win_probability`, `xsuccess` in the package | open data alone | the card and `NOTICE` |
| `match_outcome` in the package | open data alone | `NOTICE` alone: it has no card |
| `silly-kicks/xsuccess-v1` on the Hub | open data alone | its card, which is the card of `xsuccess`. **The upload is its own gate** |
| `corners_run_zone` in the package | 327 StatsBomb matches, of which 291 are open data and 36 are licensed, and the SkillCorner and DFL matches | the card and `NOTICE` |
| `receiver_default` in the package | 30 licensed matches alone | **none.** It is not one of the five models of ruling 22. A credit that this licence asks for is for the owner to name |

**The text of each card:** "**Data source: StatsBomb.** The fit uses [StatsBomb Open Data](https://github.com/statsbomb/open-data)." and the logo as a link to the file at the pinned revision. No copy of the logo goes into the repository. Before it, the card of `corners_run_zone` says: "Of the 327 StatsBomb matches, 291 are open data." The three trainers that write a card write the credit too, so a new fit keeps it.

**A deviation from the older branch.** It has a generated region in each card and a rule in the manifest. Here the text is one constant, `STATSBOMB_CREDIT`, and one test reads each card for it. A card without the credit fails in both forms.

**Two gates on the cards change.** Each has its own test that is red on the defect that the gate was written for.

| Gate | Why it exists | What changes | What it still refuses |
|---|---|---|---|
| The commits in a card (`tests/test_bundled_card_citations.py`, ADR-128) | a card named a commit that no result file of its model has | the 40 digits in an address of `statsbomb/open-data/` are no commit of this repository | the same digits anywhere else in the card |
| The data in a card (`tests/test_model_cards_match_bundles.py`, ADR-132) | a card of a model with licensed matches said that its data are open | `corners_run_zone` may say "open data" if its card holds the sentence with the count | a claim of open data with no such sentence, also on this card; and the claim on the card of any other model with licensed matches |

## 5. The headers of DFL, Gradient Sports and Metrica

**What a user gets.** `bodypart_id` is `head` for these actions:

| Provider | `head` before this cycle | `head` now | Not known |
|---|---|---|---|
| DFL | a pass or cross with the height `head` | the same, and a shot with `TypeOfShot="head"` | if the file states a header for another action: not measured |
| Gradient Sports | none in the sample: the converter knows the code `H`, and the events of the ten matches have `HE` 1,001 times and `H` never | each action whose event has the body code `HE`: in the sample passes, clearances, shots and rebounds | the meaning of the other body codes that the converter does not know |
| Metrica | a pass with the subtype `HEAD` | each pass, lost ball (`BALL LOST`) and shot whose subtype is `HEAD` or starts with it | nothing on the mark: the public event definitions of Metrica name `HEAD` as the one subtype of "Body part", for `PASS`, `BALL LOST`, `BALL OUT` and `SHOT`. The converter makes no action of `BALL OUT` |

**The defect.** The DFL converter does not read `TypeOfShot="head"`. The Gradient Sports converter does not know the code `HE`. The Metrica converter reads `HEAD` for a pass alone. It does not read a pass `HEAD-CLEARANCE`, a lost ball with `HEAD` or `HEAD-INTERCEPTION`, or a shot with `HEAD-ON TARGET-GOAL`. All three give `foot`. The other converters give a header its part; Wyscout has one mark for the head and the body, `head/other`. An xG then reads a header as a shot with the foot: the 30 DFL headers of the sample sum to 6.95 xG as foot shots and to 2.25 as headers, and they gave 2 goals (measured, the variant of the place).

**Measured on the sample,** the base against the repair:

| | DFL, 7 matches | Gradient Sports, 10 matches |
|---|---:|---:|
| Actions | 8,575 | 14,385 |
| Rows with another body part | 30, all shots | 960 |
| Rows added or lost, or with another type, result or `action_id` | 0 | 0 |
| Labels of xShot and xCross, score state, phase, retention rows, corner rows that change | 0 | 0 |

**Metrica** has no match in the sample. The two public fixtures of the repository have 2,045 events, and 34 of their actions get `head`: 6 shots, 2 passes and 26 lost balls. 23 passes had it before. Their number of actions and of dribbles stays (`metrica_heads.out` `535aad65b6ccc89b`).

**Held rows that the repair of Metrica changes: 0,** because no match of Metrica is held. **No dribble row is added or lost in the sample and in the fixtures.** The rule that puts no dribble before a header (`spadl/base.py:299`) puts none before a shot of any kind either. The changed rows of DFL are all shots, and the Gradient Sports converter adds no dribbles. On another Metrica match a dribble before a headed pass or a headed lost ball goes out, and each later `action_id` of that match moves. A test holds it.

**Who reads the body part.** No shipped fit learned from the actions of these three providers with it. `xsuccess` was fit on StatsBomb and gives another value for a header of these providers. The body-part features of VAEP and `calibration/_features.py` change too. The ghosts read other columns; for them this is a statement about their inputs and not a new fit.

## 6. A shot with no xG

**What a user gets.** A function that needs an xG which nobody knows gives a missing value, or leaves the row out of its mean. It does not count the shot as 0.

**Why now.** Until this cycle each xG came from a provider that values every shot. From now on the library itself makes shots with no xG: the variant of the players has none where no keeper is seen.

**The search.** Pattern `xg_column|"xg"|statsbomb_xg|shot_x_g|psxg` over `silly_kicks/**/*.py` in the draft: 33 files. Each was read for how it treats a missing value (by code). The search over `scripts/` found one more reader, the last line of the table. **The limit of the search:** a reader that names its column in another way is not in it, and neither is code outside this repository.

| Function | Today a missing xG is | After this cycle | Callers in this repository | Published result that reads it |
|---|---|---|---|---|
| `compute_corner_chance_quality` | 0 in the sum of its corner | the `sum_xg` of that corner is missing | `scripts/validate_corners.py` | the corner memo |
| `aggregate_chance_quality_by_feature` (weighted means) | an unknown metric of one corner makes the mean missing | that corner is not in the mean of that metric | none in `scripts/` | none |
| `xtgk._xg_reward.xg_scoring_prob` | 0 in the mean of its cell | the shot is not in the mean | `MarkovPossessionValue.fit`, and through it three xT-GK scripts | the xT-GK memos |
| `xtgk.EmpiricalPossessionValue` | a possession with no shot | the actions before that shot are in no mean | the deep-zone gate | the xT-GK memos |
| `xtgk.EmpiricalTurnoverValue` | a loss that cost nothing | the loss is in no mean | `compute_xt_gk_v2` by injection | the xT-GK memos |
| `vaep.labels` with `xg_column`, in all three windows | a goal with the label 0 | each label that sees that goal is missing; `VAEP.fit` leaves such a row out and counts it (ADR-141), and its warning names this cause too. An own goal with no xG has 0, as each other row that is no goal | none: a caller gives the column to `scores` or `concedes` | none |
| `atomic.vaep.labels` with `xg_column` | **each** goal of `convert_to_atomic` has the label 0, also one with a known xG: the xG stands on the row of the shot, and the label reads the row of the goal | the goal has the xG of its shot. If the shot has none, the label is missing, as above | the same | none |
| `WIN_PROBABILITY_TRAINING.chronological_strength` | a shot that never happened | the match is in no strength of its two teams | `scripts/train_win_probability.py` | the shipped win probability model |
| `_match_outcome_eval_row` in `scripts/train_match_outcome_dependence.py` | a shot that never happened | the match is not scored | the comparison of a new fit with the shipped one | none |

**A cell with unknown shots alone** has the value 0 in the surfaces of `xg_scoring_prob` and `EmpiricalPossessionValue`, as a cell with no action has today. A missing value there would spread over the whole surface. The spec of the older branch has the same rule (its line 185: "keeps the value an empty cell has today"), and its line 187 says: "The owner ruled this rule (Q11)". That line is the source; the dialog was not found. `EmpiricalTurnoverValue` marks such a cell with a support of 0. The docstrings say it.

**An absent column is an error now.** `vaep.labels` gave labels of 0 for each row if the named xG column did not exist. It raises a `KeyError` with the name of the column.

**How many values change.** None that is known:

- 0 of 101,227 shots of the 3,961 listed matches of the open data have no xG. So the training rows and the scores of `win_probability` and `match_outcome` do not change.
- 0 of 965 shots of the sample (164 of DFL, 801 of 28 StatsBomb matches) have none.
- **Not measured:** the xT-GK memos. They read a table of the lakehouse that this session may not read. ADR-036 says that the column was "100% non-null on both cohorts".

**Three readers stay as they are,** because their report counts the shots with no xG: `compute_match_outcome` (`n_shots_null_xg`), `compute_team_kpis` (the same name), and `compute_shot_stopping`, where a missing value means "not on target". The defensive credit gives a missing credit already (ADR-141).

## 7. The sentence "ships no xG model"

The library ships the code and the trainer of an xG now. **The new sentence:** "silly-kicks ships no fitted xG model (ADR-152)". It still ships no model of the xG after the shot (PSxG) in any form.

**The search on the base:** the pattern `ships? (no|none)[^.]{0,40}xg|no xg[ /a-z]*model`, without case, over `silly_kicks`, `scripts`, `tests`, `docs/context`, `docs/howto`, `README.md`, `AGENTS.md`, `NOTICE` and `docs/c4`. Its limit: it reads line by line, so the places where the sentence breaks over two lines come from reading. A new test reads whole texts and refuses the old sentence in `silly_kicks`, `scripts`, `docs/context`, `NOTICE`, `README.md` and `AGENTS.md`.

**The live places:**

| Place | What happens |
|---|---|
| `corners/_effectiveness.py:8, 41` | the new sentence, and a pointer to `add_xg` |
| `match_outcome/_compute.py:41`, `territory/_config.py:100`, `tracking/_run_features.py:57, 249`, `xtgk/_markov.py:88` | the new sentence |
| `shot_stopping/__init__.py:4` | "ships no PSxG model" |
| `scripts/_loader_pining.py:681`, `scripts/_sb_battery.py:122`, `scripts/validate_corners.py:176`, `scripts/validate_xtgk_possession_value.py:70` | the new sentence |
| `NOTICE:408, 1137`; `tests/tracking/_mirror_entries/misc.py:13, 46` | the new sentence; "PSxG" at line 408 |
| `docs/context/corners.md:82`, `event-metrics.md:13`, `gk-metrics.md:5`, `xt-gk.md:9` | the new sentence |
| `docs/research/corner_routines/README.md:36` ("no `sum_xg` on SkillCorner") | the new run of the memo replaces it |
| ADR-036 line 38, ADR-047 line 21, ADR-085 line 20 | the text stays. Each gets one amendment line that names ADR-152 |

**Four error texts change:** `compute_corner_chance_quality` (it now names the two sources of a column), `compute_shot_stopping` ("ships no PSxG model"), the xG of a shot in the defensive credit, and `xg_scoring_prob`. The type of each error stays. A test pins each of the four texts.

**What stays:** the records of their day. These are ADR-053, ADR-084, ADR-094, ADR-097 and ADR-141, three results (`docs/research/sb360_coverage/README.md:201`, `tf19_instrument_responsiveness/findings.md:31`, `xsuccess_vaep_adjusted/README.md:55`), each older spec and plan, and the text fixture `tests/fixtures/claude_md_at_77286f4.md`. `TODO.md` has "xG" in 17 lines. Four of them get out of date: line 43 ("silly-kicks ships no xG model"), lines 46 and 53 ("the no-xG-model boundary"), and line 61 ("SkillCorner has none", section 2.3). No line changes without the owner's word.

## 8. The validity memo of the keeper columns

The second builder measured and wrote this part, and section 3.7 too. Its own words: "the draft" is the draft of this part, in the folder of section 8.9. "The sample" is 30 SkillCorner, 28 StatsBomb, 10 Gradient Sports and 7 DFL matches with 275, 273, 87 and 57 corners. "All held matches" are 895 SkillCorner, 327 StatsBomb, 64 Gradient Sports and 7 DFL matches. "A reading" is a value of a column that is not missing. "The first touch" is the start of the first possession after a corner on SkillCorner, and the first contact with the ball on DFL and Gradient Sports. "A made value" is a random value that the check itself makes, with a known effect or with none.

The memo reads no xG column.

### 8.1 What the owner gets

ADR-151 line 118 says of the columns of `add_corner_gk`: "No validity gate ran on these columns." After this part a memo in `docs/research/corner_gk_construct_validity/` answers four questions for each provider that `add_corner_gk` supports with tracking or pictures: SkillCorner, StatsBomb, Gradient Sports and DFL.

1. Does the keeper answer to the corner?
2. Does the column differ between keepers beyond chance? This can be a difference of their teams.
3. Does it also separate the keepers inside one season of one team?
4. Is it the same for a keeper in another season?

Each answer is one of these words: "shown", "open", "not shown" or "too few". Section 8.8 fixes them before the run. Where a question is not asked, the memo says "not asked" and why (section 8.4). The library function and its columns do not change.

### 8.2 The gates, from their source

`docs/howto/construct-validity.md` lines 14 to 35 name three gates: responsiveness, discrimination (also net of team), and transfer. Lines 54 to 63 ask for a section on what the number does not measure. Line 11 asks for every held match and not for a sample.

Line 25 names `club_adjusted` as the form of the net-of-team leg. That form finds effects that are not there (section 8.5.1). The memo does not use it.

### 8.3 The unit

**The unit is all corners of one keeper in one match.** Two corners of one match are more alike than two corners of two matches: on the sample the corners of a team in a match have a likeness (ICC) of 0.40 for the depth at the kick on SkillCorner, 0.55 on DFL and 0.20 on StatsBomb (measured). An order of single corners does not hold this.

Measured on all held matches, from the keys alone:

| | SkillCorner | StatsBomb | Gradient Sports | DFL |
|---|---|---|---|---|
| Matches / corners | 895 / 8,551 | 327 / 3,032 | 64 / 572 | 7 / 57 |
| Keepers / teams | 150 / 92 | 148 / 102 | 40 / 32 | 10 / 10 |
| Keepers with 5 matches or more | 73 | 38 | 6 | 1 |
| Teams with two such keepers or more | 16 | 5 | 0 | 0 |
| Seasons of a team with two such keepers or more | 24 | 1 | 0 | 0 |
| Keepers with 5 matches or more in each of two seasons | 22 | 1 | 0 | 0 |
| Keepers with 5 matches or more in each of two teams | 6 | 0 | 0 | 0 |

The Gradient Sports matches are one tournament, so they have one season. The table takes one keeper for each team in a match: the one with the most minutes, and on Gradient Sports the one who starts. A team has two keepers in 21 SkillCorner and 11 StatsBomb matches. There the driver makes one unit for each of the two.

These are matches with a corner against the keeper. Not each of them has a reading, so the memo has fewer units. The number is not known until the memo runs.

**What follows from the table**

- SkillCorner is the main provider for all three gates.
- StatsBomb has the reading at the kick alone, and `gk_intervention`. Of gate 2 it has the leg one way alone: one season of one team has two such keepers, with 7 matches of a keeper together, and that is too few for the leg net of the team. One keeper is too few for gate 3. The result file has these two with their counts. The memo does not use them and says why.
- Gradient Sports has gate 1, and of gate 2 the leg one way, if 5 of its 6 keepers have 5 matches with a reading. Each of the 6 is in another team, so this leg cannot separate the keeper from the team.
- DFL has gate 1 alone.
- Each provider is read alone. No value is pooled.
- A keeper who changes the team would be the cleanest test. Six keepers are too few, so the memo does not have it and says so.

**The depth on Gradient Sports has a clamp.** The provider holds the keeper at 27.5 m from the goal or nearer (ADR-083), and the library marks such a place. On the sample no reading of a depth is at 27 m or more (measured), so the memo keeps the column and names the clamp.

**The limit of 5 matches** is the value of the two memos that exist (`_MIN_PER_KEEPER`, `_MIN_PER_TEAM`), here for matches and not for rows.

**The name of the keeper.** The rows of `add_corner_gk` have no keeper id. The driver names the keeper with `resolve_keeper_identities` and `add_defending_gk_player_id`. A StatsBomb picture names no player, so there the driver takes the keeper by time from `extract_keeper_appearances`, a function of the library. On the sample 4 of 275 SkillCorner corners have no named keeper, and none of the others (measured). Without that function 74 of 273 StatsBomb corners had none.

### 8.4 Which column gets which gate

| Column | Gate 1 | Gates 2 and 3 |
|---|---|---|
| `gk_setup_depth_m`, `gk_touch_depth_m` | not asked: a depth has no neutral value | asked |
| `gk_setup_lateral_m`, `gk_touch_lateral_m` | not asked: nothing says which side is right before the touch | asked |
| `gk_setup_nearest_attacker_m`, `gk_touch_nearest_attacker_m` | not asked: no neutral value | asked |
| `gk_setup_n_attackers_within_2m`, `gk_touch_n_attackers_within_2m` | not asked: no neutral value | asked |
| `gk_change_depth_m` | not asked: nothing says if forward or back is right | asked |
| `gk_change_lateral_m` | **the side of the first touch** | asked |
| `gk_displacement_m` | not asked: it is never below 0 | asked |
| `gk_setup_to_contact_m`, `gk_touch_to_contact_m` | **the keeper goes nearer to the first touch** | not asked: the place of the ball is in it |
| `gk_intervention` | not asked: it is a yes or no with no neutral value | asked on StatsBomb alone. A corner of the others with no intervention is missing and not `False` (ADR-151) |
| the two `n_attackers_within_2m_max` | not asked | not asked: an upper bound says what the camera left open |
| `gk_detected_fraction` | not asked | not asked: it says what the camera saw. The memo uses it as a filter |
| the sources and `gk_intervention_type` | not asked | not asked: they are labels |

The main claim of section 8.8, the depth at the kick, has no gate 1. The memo says that beside the claim: the depth can differ between keepers, and nothing here shows that it answers to anything. The means of `gk_change_depth_m`, `gk_setup_lateral_m` and `gk_change_lateral_m` stand in the result file with their t statistic. They describe, and they get no word.

**Gate 1 asks two things of the keeper.** Between the kick and the first touch the keeper goes nearer to the place of the first touch, and goes to its side. A corner whose first touch is less than 2 m from the keeper is in neither answer. There the keeper can be the one who touches the ball, so the place is the keeper's own and the answer would be circular. On the sample (measured, `two_m.out`, sums over the corners):

| | Nearer to the first touch, with the 2 m rule | Without the rule | Side, rank correlation and equal signs, with the rule | Without the rule |
|---|---|---|---|---|
| SkillCorner | 0.56 m, t -4.0, 109 corners, 27 matches | 0.71 m, t -4.5, 117 corners | +0.67, 88% | +0.70, 89% |
| Gradient Sports | 0.81 m, t -2.9, 29 corners, 9 matches | 0.92 m, t -3.6, 31 corners | +0.68, 86% | +0.72, 87% |
| DFL | 0.08 m, t -0.4, 52 corners, 7 matches | 0.37 m, t -1.4, 57 corners | +0.69, 88% | +0.70, 89% |

- **The rule changes each mean.** On SkillCorner and Gradient Sports the direction and the size of t stay. On DFL the rule takes away most of the mean, and the answer is "not shown" with it and without it. The memo gives both values. The one with the rule gets the word, and the other one describes.
- The first touch of SkillCorner is the start of a possession, and the one of the two others is a contact. The means do not compare between them.
- StatsBomb has one picture for a corner and no first touch.

**The place of the first touch** is the ball at the contact, and else the start of the possession. The library reads it in the same way for the distance. On each of the 268 corners of the sample with both values, the sideways part is not more than the distance (measured).

**The t statistic counts matches.** One match is one value.

**The marks.** The memo has two readings of each gate:

1. all readings;
2. without the places that the library marks as more than 4 m from the line (`computed_off_line`), and without the corners with a detected share below one half. A missing share is no low share, because StatsBomb has none.

On the SkillCorner sample the second reading keeps 211 of the 275 corners. The depth at the kick keeps 121 of 127 readings with a named keeper, and the depth at the first touch 177 of 216. The memo gives both, and the first is the main one: a filter that the result chooses is no filter.

**One column is named before the run.** The main claim is the depth at the kick on SkillCorner. Up to ten other columns stand beside it in one table. With a limit of 0.05 for each of them, one find in two such tables would come by chance (calculated: 10 x 0.05 = 0.5 in one table). So their limit for "shown" is a tenth of that of the main claim (section 8.8).

### 8.5 The test

#### 8.5.1 What is wrong with the form of the how-to

The old form takes the mean of the other keepers of the team from each row, and orders single rows. All rows of a keeper share the error of that mean. On made values with no keeper effect, on the real structure of these keepers, it finds an effect in each of 100 runs (measured). The two memos that use it are corrected in section 3.7.

#### 8.5.2 The form of this memo

`icc_test` in `scripts/_reliability.py`, 46 lines. The mean of the stratum is out. Each unit gets the same expected spread by its effective number of rows, `n / (1 + (n - 1) r)`, with `r` measured in the same call. The measure is the mean product of two different units of one group. The orders move the label of a whole unit and stay inside the stratum. For the leg net of the team the stratum is one season of one team (section 8.5.2.1).

Measured on made values, on the keys of all held SkillCorner matches, 4,000 runs for each line. A test with no error finds an effect in 0.050 of the runs. In this first check the stratum was the team over all seasons:

| Made column | Made effect | One way | Net of team |
|---|---|---|---|
| corners of a match are alike | none | 0.048 | 0.048 |
| corners of a match are alike | team, 0.16 of the variance | 1.000 (a keeper is a part of a team) | 0.049 |
| not alike | none | 0.045 | 0.056 |
| not alike | team, 0.16 of the variance | 1.000 | **0.061** |
| corners of a match are alike | keeper, 0.04 / 0.08 of the variance (400 runs) | 0.99 / 1.00 | 0.76 / 0.97 |
| not alike | keeper, 0.04 / 0.08 of the variance (400 runs) | 1.00 / 1.00 | 0.99 / 1.00 |

**This check did not pass for the leg net of team.** The limits were set before the run: 0.040 to 0.060. The line with 0.061 is over them. The team effect cannot change the leg net of team, so the two last values of the third and the fourth line measure one thing. Together they are 0.0585 in 8,000 runs. That is a small excess, and its cause is not known. The memo states it: for a column whose corners are not alike inside a match, about 6 of 100 tests with no effect show a p below 0.05, and not 5.

##### 8.5.2.1 Net of the team in its season

A team can change between two seasons, for example with a new coach, and so can its keeper. The first check had no such effect, so it could not show what the leg does with it. A second check has it. Its rule was written before its run: 4,000 runs for each line with no keeper effect, 400 for each line with one, limits 0.040 and 0.060 (measured, `season.out`):

| Made column | Made effect | Stratum: the team | Stratum: the team in its season |
|---|---|---|---|
| corners of a match are alike | none | 0.054 | 0.053 |
| corners of a match are alike | team, 0.16 of the variance | 0.057 | 0.058 |
| corners of a match are alike | team, 0.16, new in each season | **0.916** | 0.059 |
| not alike | none | 0.048 | 0.052 |
| not alike | team, 0.16 of the variance | 0.047 | 0.057 |
| not alike | team, 0.16, new in each season | **0.989** | 0.056 |
| corners of a match are alike | keeper, 0.04 / 0.08 of the variance | 0.75 / 0.96 | 0.54 / 0.90 |
| not alike | keeper, 0.04 / 0.08 of the variance | 0.98 / 1.00 | 0.94 / 1.00 |

**The stratum "the team in its season" carries the claim "net of the team".** It passes each of its six conditions. The stratum "the team" does not carry it: it gives the change of a team to the keeper. Its verdict "not passed" of the first check stays, and the second check gave it no new one.

**What stays with the leg that passes.** The mean of a stratum goes out, so the three made effects are near to one and the same check. All six rates together are 0.0556 in 24,000 runs. That is a small excess, and its cause is not known. The memo states it: about 6 of 100 tests with no effect show a p below 0.05, and not 5.

**What it costs.** StatsBomb has no such leg (section 8.3), so the claim "inside a team" can come from SkillCorner alone. There fewer matches have a part: about 35 keepers, 22 team seasons and 636 matches of a keeper, and not 39 keepers, 15 teams and 773 matches (measured on made readings, `season_units.out`). A keeper effect of 0.04 in a column whose corners are alike is found in 54 of 100 runs, and not in 75.

#### 8.5.3 The known method beside it

The established method for this structure is a mixed model: a random part for the team, for the keeper in the team, for the match and for the rest. The test of the keeper part is the likelihood ratio, against made sets of the fitted model with no keeper part. Both methods read the same made sets (measured, 500 runs for each line with no keeper effect, 100 with one; the standard error near 0.05 is 0.01):

| Net of team, column not alike in a match | `icc_test` | Model, 100 made sets | Model, usual half-and-half null |
|---|---|---|---|
| no effect | 0.060 | 0.034 | 0.012 |
| an effect of the team | 0.048 | 0.040 | 0.022 |
| an effect of the keeper, 0.04 of the variance | 0.98 | 0.99 | 0.99 |
| seconds for one test, on a loaded machine | 0.02 to 0.03 | 3.6 to 4.8 | in the same fits |
| lines | 46 | 45, for nested parts alone | — |

Each run stopped at its limit of ten minutes. The lines for a column with likeness inside a match have no number.

On the crossed structure (attacking teams against opponents, 11,640 corners) only the usual null fits in the time. With no effect `icc_test` finds one in 0.056 of 250 runs, and the model in 0.028. With an effect of the opponent the rates are 0.028 and 0.008, and with one of the match 0.028 and 0.028. The standard error is about 0.01. One test takes 0.04 to 0.05 s, and 8 to 11 s with the model on a loaded machine.

This comparison has the team as the stratum. It was not made again for the team in its season.

**What this shows.** `icc_test` and the model with made sets are not wrong by a factor of two in any line for the keepers. The usual null of the model finds too few. The model with made sets and `icc_test` find the same real effect.

**Why the library's form is `icc_test`:**

1. It covers the two crossed cases with the same 46 lines: keepers in teams, and teams against opponents. The model needs other code for crossed parts. There a null of 100 made sets needs 8 to 17 minutes for one test (calculated from 5 s on a free machine and 10 s on a loaded one).
2. It does not assume normal values. A count of attackers and a yes or no are not normal.
3. It needs no new package. `statsmodels` is not in the environment.

**The limit of this reason:** the model with made sets has the lower rate in the line where `icc_test` did not pass. A difference of 0.01 cannot be shown with 500 runs.

#### 8.5.4 Gate 3

- **Another season.** For each keeper with 5 matches or more in each of two seasons: the mean of the first against the mean of the second, each less the mean of its season. The measure is the rank correlation against orders. Its p has one side: only the same order of the keepers in both seasons counts. At most 22 keepers have a part. On made values it finds an effect with no effect in 0.05 of 400 runs. It finds a keeper part of 5, 10 or 20% of the variance between matches in 44, 78 and 97% of the runs (measured).
- **Two halves of the matches** (`split_half_reliability`, the function that exists). It says how stable a mean is, and not that it is the keeper's own: a team effect gives the same value. The memo gives it as a description and not as a pass.

**A keeper with two seasons is mostly in the same team.** So gate 3 does not take the team out: with a made team part of 20% and no keeper part it finds an effect in 75% of the runs (measured). The memo says that.

#### 8.5.5 The side of the first touch

The rank correlation of the sideways move with the side of the first touch was tested against orders of single corners. Two corners of one match are alike, so such an order does not hold that. A form with orders inside a match was checked on made values. Its rule was written before the run: 4,000 runs for each line, limits 0.040 and 0.060 (measured, `side.out`):

| Made values with no answer of the keeper | SkillCorner, orders inside a match | SkillCorner, single corners | DFL, orders inside a match | DFL, single corners |
|---|---|---|---|---|
| nothing is alike | 0.042 | 0.045 | 0.044 | 0.041 |
| each column is alike inside a match | 0.045 | 0.087 | 0.052 | 0.122 |
| the keeper and the touches share one side in a match | **0.061** | 1.000 | 0.052 | 0.674 |

**This check did not pass.** One of the six rates is over the limit (0.0607). By reasoning, the form is exact in that line and its rate should be 0.050, so 0.061 is 3.2 standard errors too high. The cause is not known, and there was no second run. So the memo gives this question no p and no word. It gives the rank correlation and the share of equal signs, and it says why.

The word of gate 1 rests on the other question alone. That one has one value for each match and a t test with one side: only "the keeper goes nearer" counts. If the keepers go away from the first touch, p is near 1 and the word is "not shown". Each p of the memo has one side. `icc_test` counts only a larger likeness, and `correlation_test` counts only the same order (section 8.5.4).

#### 8.5.6 The main claim and the third reading

**The main claim.** The owner's decision 189 of 2026-12-25 (03:56Z) names one column for this memo, the start depth of the keeper. The first read of the sample came after it, at 04:05Z, and the first text with the main claim at 04:43Z. So the order of the times is shown, and no record shows that the sample had no part in the choice.

The public texts are the memo, ADR-151, `docs/context/corners.md`, this spec, its plan, the CHANGELOG, the commit messages, and the texts of the pull request, the tag and the release. They say these sentences word for word, and nothing more on the subject. If a count of the run is another one, the number alone changes, and the owner hears of it before the commit.

> The start depth of the keeper is the main claim because of an earlier analysis of the owner on one league season. 369 of the 895 SkillCorner matches of the memo are of that season. The analysis also read a part of the next season, by team, and 267 of the matches are of that one. So the answer of the memo on the difference between keepers, and on the same keeper in another season, is a repeat in part.

**The third reading.** The main claim stays on all matches, with the limit 0.04. The memo also gives it on the 526 SkillCorner matches that are not of the Premier League 2024/25. The memo gives this third reading beside the main one in each case, also when the words agree. It is no reading on unseen matches.

The code has the names `LEFT_OUT` and `without_one_season`. It names the season that it leaves out.

**The counts of keepers in this section are calculated.** They come from made readings, where a corner has a reading with probability 0.47, as on the sample. The run gives the real ones. In one season of the team a keeper of two teams counts two times, as in the driver. On all matches that is 35 keepers, and they are 32 persons.

**What the third reading can show.** Its check has a rule that stood before the run: 4,000 runs for each line with no keeper effect, limits 0.04 and 0.06, on the real structure of the 526 matches with made values like the depth at the kick (measured, `new_matches.out`). The column "all matches" is that of sections 8.5.2 and 8.5.2.1.

| Made effect, found in | One way, 526 matches | One way, all | In one season of the team, 526 matches | In one season of the team, all |
|---|---|---|---|---|
| none | 0.047, passed | 0.048 | 0.052, passed | 0.053 |
| a team, 0.16 of the variance | 1.000 | 1.000 | 0.047, passed | 0.058 |
| a team, 0.16, new in each season | 1.000 | not made | 0.052, passed | 0.059 |
| a keeper, 0.04 | 0.95 | 0.99 | 0.33 | 0.54 |
| a keeper, 0.08 | 1.00 | 1.00 | 0.56 | 0.90 |
| a keeper, 0.16 | 1.00 | not made | 0.87 | not made |
| Keepers with a part (middle of the runs) | 55 | not counted | 15, in 9 team seasons | 35, in 22 team seasons |

- **The leg one way gets a word** on the 526 matches. Its check passed. The limit of this leg stays: it can be a difference of the teams alone.
- **The leg inside one season of the team gets a word.** Its check passed. It is weak: it misses a keeper effect of 0.08 in 44 of 100 runs. So "not shown" there does not take back a "shown" on all matches, and the memo says that beside the word.
- **Another season gets the word "too few".** About 2 keepers have 5 matches with a reading in each of two seasons there, and the limit is 5. The driver writes the word and the count.

**What the third reading costs** (measured on a draft). Scripts 13 more lines, and one test of 15 lines. The third reading takes 0.05 s (`third_reading.out`). `seasons.json` also names the competition of each match, and the upload has the same number of files. No value of the two other readings moves on the sample (`third_diff.out`). Each of six deliberate defects of the new lines makes a test fail.

### 8.6 The driver

#### 8.6.1 The form

`scripts/validate_corner_gk.py`, a pipeline of ADR-128 with three steps: `match` (one match, one table of its corners), `pool` (the same for a match of the second data set) and `report` (the gates, `metrics.json`). It runs with W workers, starts again where it stopped, and refuses a dirty tree. It writes `run_commit`, `run_tree_dirty`, the input contract, the number of matches that were asked for, and the verdicts. Its result file has counts and summary values alone. The gates take some seconds.

For SkillCorner and StatsBomb it needs three things that no staged data set holds: the possession starts of SkillCorner (for the first touch), the keepers of StatsBomb by time (a picture names no player), and the season of each match. Without the possession starts 51 of the 220 readings at the first touch stay on the sample. So 169 depend on them, and with them the change and the displacement. The readings at the kick do not change (measured).

#### 8.6.2 Where it runs

**On Hugging Face jobs.** The owner chose this form at the spec gate (decision 193). On the 75 matches of the sample this draft and a second draft, which reads the raw files itself, give the same 692 rows, and no column differs (measured, `r2_staged.out`). Each block of the two reports is the same. The mean and one correlation of Gradient Sports differ in the 16th digit, because the lists of the sample have another order. No provider of the sample has 5 keepers with 5 matches, so gates 2 and 3 have the word "too few" in that report. Only the tests on made values cover their code.

The driver reads two staged data sets that exist. `corners` has the SkillCorner, StatsBomb and DFL matches, and a small staging step on the DGX adds the three missing things to it. `tc3` has the 64 Gradient Sports matches, by its record in `scripts/hf_jobs/datasets.lock.json` on the base. The driver reads them there with no change of `tc3` and no upload. Today a campaign gives a second data set to a trainer and not to a driver (`scripts/hf_jobs/campaign.py:231`). So three lines change there, and the driver refuses to run without the second data set. To put them into `corners` would change the rows of each later corner fit.

| | |
|---|---|
| New data in `karstenskyt/hf-refit-corners` | 1,222 small files and `seasons.json`: about 0.9 million rows and 14 MB (calculated from 58 files). The data set has 29 GB now |
| The staging step | 34 s for the 65 matches of `corners` in one process (measured); about 15 minutes for all of them in one process (calculated) |
| The upload | one, and it needs the owner's word |
| The run | 17 jobs, 0.9 to 1.0 job hours, 8 to 10 minutes, about 3 cents. **This is an estimate** (below) |
| Of it, Gradient Sports | 4 jobs, about 0.2 job hours, most of it the start of the jobs |
| Of the lines, Gradient Sports | scripts 32 / 6, tests 19 / 0 |
| Lines | scripts 566 / 6, tests 408 / 0 |
| Not in the lines | the lock record of `corners`, the job in a campaign file (6 lines), the hashes of the campaign files that name `corners` (two of the three in `test_hf_per_model_characterization.py:79`) |
| Commits | one more before the run, because a campaign reads the lock record of its own commit, and one more CI run |
| More words of the owner | the upload, the commit with the lock record, the launch |

**The estimate.** The last fit of the corner models reads the same 1,229 matches: 13 jobs, 0.65 job hours, 8 minutes, about 2 cents (measured, spec of the corner cycle, section 3.7). The keeper driver works longer on a match: 2.1 s against 0.5 s on SkillCorner, 5.8 s against 2.1 s on DFL, 0.13 s against 0.09 s on StatsBomb (measured on the DGX, `hf.out`). For all matches that is about 1,400 s of one core more. A Gradient Sports match takes 9.6 s from its staged file (measured, `r2_staged.out`), so 64 of them take about 600 s of one core. Together that is 0.07 hours of a machine with 8 workers. If a core there is half as fast, it is 0.14 hours. The speed of a core there is not measured. The number of jobs comes from the setting of the campaigns, 20 matches for a job and at most 12 jobs for a step: 12 for `corners`, 4 for Gradient Sports, 1 for the report.

**What this form gives**

1. The result names a locked data set. It can be made again in about ten minutes, with no raw file and no key of the data source.
2. It follows the rule for heavy work with no exception.
3. The possession starts and the keepers by time are then staged. The next check that needs one of them starts from there.

**What this form costs.** The staging, the upload and the second CI run come before the first job. The xG fit of this cycle needs no upload and no new data record, because it reads the staged data set `sb_open`, which exists. So the lock record, the upload and the second CI run are the cost of this memo alone. Only the launch can be shared with the xG fit.

**Two effects, by code**

- The record of `corners` gets a new revision. The shipped corner models do not change. The next corner fit makes its rows again, which is the 8 minutes of above.
- `verify` compares a driver with its committed result (`scripts/hf_jobs/adopt.py:553`). The first run has none, so its result comes back with `retrieve` and goes into the commit by hand. From then on `verify` has its base.

**The data word.** Private storage in `karstenskyt` for the tracking and the events of 2025/26, and for computed rows of single corners, has the owner's word (decision 89, spec of 2026-12-18, section 3.6). The upload itself is a new act and needs a new word.

#### 8.6.3 The shared loader does not change

The staging step reads the possession starts. A new field of `LoadedMatch` is the other way. It touches the loader and its open-data twin (`_loader_pining.py:355`, `_sb_open_data.py:315`) and five tests that make a `LoadedMatch`: `test_a_failed_match_stops_the_fit.py:45`, `test_match_outcome_train.py:117`, `test_train_pass_completion.py:62`, `test_xsuccess_drivers_smoke.py:93`, `_fake_corpus.py:33`. Each script that calls the loader then needs evidence that it did not change. It gives the same readings, so it is not in the draft.

**Also looked at: a part of `validate_corners.py`.** That script reads one table for the attack, runs one process and has on the base the old form of the test. The keeper needs another row, another unit and other gates.

#### 8.6.4 The lines

Measured on the draft with the third reading (added / removed):

| File | Lines |
|---|---|
| `scripts/validate_corner_gk.py` (new) | 376 |
| `scripts/stage_corner_gk_inputs.py` (new) | 88 |
| `scripts/_reliability.py` (`icc_test` 46, `correlation_test` 11) | 61 / 0 |
| `scripts/_toy_corpora.py` | 35 / 3 |
| `scripts/hf_jobs/registry.py`, `scripts/hf_jobs/campaign.py` | 6 / 3 |
| **All scripts** | **566 / 6** |
| `tests/scripts/test_validate_corner_gk.py` (new, 19 tests) | 209 |
| `tests/scripts/test_stage_corner_gk_inputs.py` (new, 3 tests) | 58 |
| `tests/scripts/test_parity_validate_corner_gk.py` (new) | 37 |
| tests of `icc_test` on made values, in `test_reliability_module.py` (7 tests) | 88 / 0 |
| `test_compute_contract.py`, `test_provenance_wiring.py` | 8 / 0 |
| `tests/scripts/hf_jobs/test_campaign_recipes.py` | 8 / 0 |
| **All tests** | **408 / 0** |

**What made the draft longer than in r1** (r1 had scripts 482 / 0 and tests 235 / 0): the word for each p, the place of the first touch for DFL and Gradient Sports, which had no value there, and the unit of section 8.6.4 (40 lines of the driver); the second data set (20 lines of the driver, 9 / 3 of the toy data, 3 / 3 of the campaigns); 15 more tests and one mark `slow` (158 lines); and the third reading (13 lines of scripts, 15 of a test). Most of the new tests came from a list of deliberate defects: the r1 tests did not find 8 of 27.

Section 3.7 reads `icc_test` too. It and its tests are in this table alone, and they land one time.

Not measured, because they hold the result of the run: the memo and `metrics.json`; ADR-151 line 118 and its section on what it does not measure; `docs/context/corners.md`; the how-to; the CHANGELOG; `docs/c4`; `.test_durations`.

**A defect of the r1 draft.** Its unit was the team in a match, and the text and the checks had the keeper in a match. A team that changes its keeper inside a match then gives a unit with two keepers. `icc_test` refuses such a unit, so the report would have stopped on SkillCorner: 20 SkillCorner and 10 StatsBomb pairs of a match and a team have corners of two keepers (measured, `two_keepers.out`). The checks of section 8.5 could not show it, because they took one keeper for each team and match. Their rates stand. The unit is now the keeper in a match in the code too. `test_a_team_that_changes_its_keeper_in_a_match_gives_two_units` fails on the r1 code.

**What ran on the draft.** All on a scratch copy of the first builder's frozen tree (list `8e8cfebb202d398c`), each file by path:

- The tests of the driver, of the staging step, of `icc_test` and of the campaigns pass on pandas 2.3.3 and 3.1.2: 46 cases. Each of the 37 deliberate defects of the list (`keeper_defects.md`) makes at least one of them fail, and so does each of the six of the third reading (section 8.5.6).
- Ruff and pyright give no finding on the new and the changed files.
- 19 files with the guards of the repository, on pandas 2.3.3. Without the shared lines 9 tests fail. With them none fails.
- Four more tests are red on the frozen tree, by design, as section 12 says: `test_the_lines_of_the_model_are_the_imports_of_the_code` and `test_the_dsl_feature_column_count_matches_the_glossary` (the C4 model), `test_test_durations_covers_every_sharded_subdirectory`, and `test_howto_context_references_resolve`. They are red with and without the files of this part, and this part adds no other red test to their files.
- Not run on this copy: the parity test. That test cannot pass in a folder that is no git checkout, because there each call gets a new name for its results.

### 8.7 What the memo does not measure

- **If a position is good.** It says that a keeper has a habit, and not that the habit stops goals.
- **The keeper free of the team.** Net of the team compares the keepers of one team in one season. A coach who changes inside a season, the division of the zones and the opponents can still differ between them, because they mostly play in different months.
- **A small effect.** Net of the team rests on about 35 keepers in 22 seasons of a team. An effect of 0.04 of the variance is missed in up to 46 of 100 tests. A result with no pass says "not shown" and not "no effect".
- **The corners that the camera did not show.** On the sample 129 of 275 SkillCorner corners and 42 of 87 Gradient Sports corners have a reading at the kick. Nobody checked if the others differ.
- **StatsBomb: a keeper or a competition.** 161 of the 327 StatsBomb matches are matches of women, and the 327 come from five competitions (`gender_sb.out`). StatsBomb has the leg one way alone, so it cannot tell the habit of a keeper from a difference between competitions.
- **One claim over providers.** The first touch of SkillCorner is not that of DFL and Gradient Sports. Gradient Sports holds the keeper at 27.5 m or nearer. The depths are not pooled.
- **A ranking of keepers.** The memo names no keeper and ranks none.

### 8.8 How the memo reads its result

Each p gets one word, and the word is set before the run. The driver writes it into `metrics.json`. The text and the code have the same limits (`SHOWN`, `OPEN`, `MIN_GROUPS`, `OTHER_COLUMNS`), and `test_each_p_has_one_word` holds the word on both sides of each limit.

| Word | A question that was named before the run | Any other column |
|---|---|---|
| "too few" | fewer than 5 keepers, or fewer than 5 matches in gate 1 | the same |
| "shown" | p below 0.04 | p below 0.004 |
| "open" | p from 0.04 and below 0.06 | p from 0.004 and below 0.06 |
| "not shown" | p from 0.06, or no p | the same |

**Why these limits.** On made values `icc_test` finds up to 6 effects in 100 tests at the limit 0.05. So a p near 0.05 cannot say "shown" or "not shown", and it is "open". The limit 0.004 is 0.04 divided by the ten other columns that stand beside the main claim.

**The words that are possible**, for each question and each provider:

| Question | SkillCorner | StatsBomb | Gradient Sports | DFL |
|---|---|---|---|---|
| Gate 1: goes nearer to the first touch. Named before the run | a word | too few | a word | a word |
| Gate 1: goes to the side of the first touch | a description, no word (section 8.5.5) | none | a description, no word | a description, no word |
| Gates 2 and 3 of `gk_setup_depth_m` | a word. **The main claim**, named before the run | a word, as any other column | a word, as any other column | too few |
| Gates 2 and 3 of the other columns of section 8.4 | a word | a word where the picture gives the column, else too few | a word | too few |
| The main claim without one league season (section 8.5.6) | a word for each leg of gate 2; too few in gate 3 | none | none | none |
| Net of the team in its season | a word | too few | too few | too few |
| Another season | a word | too few | too few | too few |

A word there can still be "too few", when fewer than 5 keepers have 5 matches with a reading. A column with "not asked" in the table of section 8.4 gets no word for that question. The leg of the team one way is not in the memo: it has no check on made values, and one way it cannot tell a team from its keepers.

What the words mean in the memo, for the main claim:

- The leg one way "shown": the depth at the kick differs between keepers, **and this can be a difference of their teams alone**. A made effect of the team with no keeper effect gives a find in each run of this leg (1.000, section 8.5.2). So the memo never writes "separates keepers" from this leg. StatsBomb and Gradient Sports have no other leg of gate 2, so this limit stands beside each of their words.
- The leg net of the team in its season "shown": it separates the keepers of one team in one season. This is the one leg that can carry a claim on the keeper.
- The other season "shown": the order of the keepers holds in another season, with the level of each season out.
- The memo gives the second reading (without the marks) beside the first one in each case, also when the words agree. The same holds for the third reading (section 8.5.6).

**What was known before the run.** The sample is a part of the full run: 30 of the 895 SkillCorner matches, 28 of the 327 of StatsBomb, 10 of the 64 of Gradient Sports, and all 7 of DFL.

- **Gate 1.** "Named before the run" does not mean that its result was not known. On the sample it is t -4.0 on 27 SkillCorner matches, t -2.9 on nine Gradient Sports matches and t -0.4 on the seven DFL matches (section 8.4). The 2 m rule came after the first of these values was read. The DFL sample is all of DFL, so its word "not shown" stands already. The full run repeats the question on more matches, and its word is no blind test. The memo says this beside the word.
- **The main claim, before the sample.** The memo has here the fixed sentences of section 8.5.6, word for word, and nothing more.
- **The main claim, on the sample.** No value of gate 2 or 3 of the depth at the kick on SkillCorner was read there, because there is none. No SkillCorner keeper has 5 matches with this reading in the sample, so each of these tests gave "too few" with no ICC and no p (measured, `r2_metrics.json`). Three other things of this column were read before the first text with the main claim: its quartiles, its spread, and the likeness of the corners of one match (0.40, section 8.3), which is the highest of the SkillCorner columns. That likeness compares corners of one match. It does not compare two matches of one keeper, so it is no value of gate 2. But a habit of a keeper makes the corners of one match alike too, so a high likeness makes a find in gate 2 more probable. The memo says this too.

"Not shown" does not mean "no effect" (section 8.7). Nothing here is a gate for a release: the columns are in the library, and the text about them follows the result.

### 8.9 Sources

All files are in `D:\Temp\sk-extra\kv\`. The same files are in `~/sk-extra/kv/` on the DGX, but for `gender_sb.out`, which the first builder has in `D:\Temp\refactor-c6\bridge\c7\`. The hash is the first 16 characters of the sha256.

| File | Hash | What it gives |
|---|---|---|
| `units.out`, `gs_units.out` | `aa9ff700904e3f87`, `e92fd151ab3d7f6a` | the table of section 8.3 |
| `read.out` | `bf06c03419ea2f8e` | the likeness inside a match, the marks and the shares on the sample |
| `draft.out`, `draft_metrics.json` | `9eadad418580a5c7`, `e32bb106f3e17b88` | the draft on the sample: readings, gate 1, seconds |
| `power.out` | `202ce916a0e42aae` | the old form and gate 3 on made values |
| `hf.out`, `hf_sample.out` | `66b91df9c740b955`, `53625d2b6762c299` | the staged form against the raw files, its seconds and bytes |
| `season_sample.out` | `11fd4e090f4fd952` | the two drafts with the leg of section 8.5.2.1 on the sample |
| `kv_form3_record.md`, `form3.out` | `850f446ad7e960b3`, `3d727bdfb6e82a4d` | the rule and the result of section 8.5.2 |
| `kv_season_record.md`, `season.out` | `3199d4d29cf988ac`, `f6d69ae98fd352ce` | the rule and the result of section 8.5.2.1 |
| `season_units.out` | `70f77aaedf092767` | the keepers and the team seasons with a part, on made readings |
| `team_seasons.out` | `9e91b51484ba1039` | the seasons of a team in the table of section 8.3 |
| `kv_side_record.md`, `kv_side.py`, `side.out` | `3d97d2de685c31bd`, `59aa968208c87eb2`, `3622b7d126a731ee` | the rule and the result of section 8.5.5 |
| `kv_two_keepers_record.md`, `two_keepers.out` | `42992241100e6dcb`, `1c6e6a92a3ef152f` | the defect of section 8.6.4 |
| `source_overlap.out`, `source_units.out`, `source_groups.out` | `cb213ee0b692c33b`, `d5e3494d3b1f53e1`, `5a043747aeb2803c` | the matches of each league season, and the keepers of section 8.5.6 |
| `kv_new_matches_record.md`, `new_matches.out` | `018611b0f40da64b`, `75d0a12c50329d81` | the rule and the result of section 8.5.6 |
| `third_reading.out`, `third_diff.out` | `98e843c80bf9a632`, `d1347763839751e4` | the draft of the third reading: its matches, its seconds, and that no other value moves. The line "False" of the first file is the retired leg of the team one way, which the older report still has |
| `gs_sample.out` | `561630437cfe9e77` | Gradient Sports from its raw files, its readings and seconds |
| `r2_sample.out`, `r2_metrics.json` | `eae02b02b5ca6af7`, `bd51ebf4faae0b2d` | the r2 draft that reads the raw files, on the 75 matches |
| `two_m.out` | `69c2dd24f18cb47b` | the rule of 2 m in section 8.4 |
| `r2_staged.out` | `f6a5670b766a429c` | the draft against the one that reads the raw files, on the 75 matches |
| `r2f_sample.out`, `r2f_staged.out` | `b3e429e8d093d694`, `ad694b59a6437639` | the same two runs with the last state of the drafts (with no p for the side) |
| `kv_mixed_record.md`, `mixed.out` | `33d63ee34934145b`, `87f24aeeb4551a2c` | the comparison of section 8.5.3 |

The two earlier forms of the test did not pass either: `shots_made.out` `ca5dff839203e52a`, `shots2.out` `d1438c13aaaf2b5d`.

## 9. What changes for a user who upgrades

Each line stands in the CHANGELOG under a behaviour notice.

1. `bodypart_id` of DFL, Gradient Sports and Metrica actions: a header is `head` and not `foot`. Models that read the body part give other values. Compute stored actions of these three providers again.
2. A missing xG is no longer 0: one line for each function of section 6. An absent xG column in the VAEP labels raises.
3. A goal of the atomic actions has the xG of its shot in the VAEP labels. Until now each such label was 0. An atomic model that was fit with `xg_column` is wrong and must be fit again; the library ships none.
4. Four error texts name other words (section 7).
5. New: `silly_kicks.xg`, `silly_kicks.bridge.to_shot_frames`, `silly_kicks.spadl.goal_mask`, and four feature columns in the glossary: the three of the xG, and `defending_gk_team_id`, which had no entry.
6. The cards of four models and `NOTICE` name StatsBomb. No model file changes.
7. The published `sum_xg` line of the corner memo is replaced by one block for each provider.

No model is fit again and no weight changes. No stored frame changes.

## 10. The order, the commits and the gates

1. The owner decided on this spec and its plan on 2026-12-25.
2. One feature branch off `main`. The build, failing test first, with the draft as its basis. The review of the built tree.
3. `/final-review` and `/c4` with a record, here and before each other commit of this list. One full CI run on a throwaway branch.
4. **Commit 1: the code,** with the credit, the repairs, ADR-152 and the campaign file. Push and draft pull request.
5. The staging step on the DGX, the upload, and **commit 2 with the lock record,** with one more CI run.
6. The launch: the xG fit, and the keeper memo in the same launch. The runs of the corner memo and of the keeper-decision memo on the DGX.
7. **Commit 3: the results,** which are the corner memo, the keeper-decision memo, the memo of the xG fit, the memo of the keeper columns and the amendment of ADR-151. One full CI run before it.
8. Merge, release, the upload of the Hub card, cleanup.

**The words of the owner that this needs, each at its time.** Each line is one question or one part of a question.

1. The spec and the plan: given on 2026-12-25.
2. The first full CI run, on a throwaway branch. Commit 1. Its push and the draft pull request.
3. The staging run on the DGX. The upload of the staged data. The commit with the lock record, its CI run and its push.
4. The launch of the xG fit and its `retrieve`. The launch of the keeper memo and its `retrieve`.
5. The run of the corner memo on the DGX. The run of the keeper-decision memo on the DGX.
6. The last full CI run, the last commit and its push.
7. The merge. The tag and the release. The Hub card.
8. The cleanup: the throwaway branches, the run store, the scratch files.

## 11. The owner's answers, and the size

### 11.1 The answers of 2026-12-25

| Point | The owner's answer | Section |
|---|---|---|
| 1. A fit for matches of women | "Own fit as an option (Recommended)" | 3.4 |
| 2. Where the keeper memo runs | "Hugging Face jobs (Recommended)" | 8.6.2 |
| 3. The estimated defenders | "Keep the value, with a mark (Recommended)" | 3.5 |
| 4. DFL penalties and direct free kicks | "In L2, with the new fits (Recommended)" | 2.3 |
| 5. The main claim without one league season | "Yes, a third reading (Recommended)" | 8.5.6 |
| 6. The words of a public text on the main claim | "Yes, these sentences (Recommended)" | 8.5.6 |
| The test of the two memos (question 191) | "A": both memos get the corrected test and new numbers | 3.7 |
| This spec and its plan | "Yes, both (Recommended)" | |
| Headed passes and headed lost balls of Metrica (asked in the build; this spec had headed shots alone) | "Yes, each headed ball (Recommended)" | 5 |
| The four lines of `TODO.md` on the xG (asked in the build) | "Yes, correct the four (Recommended)" | below |

With the answer to point 3 the owner accepted that the rule from before the measure failed on Gradient Sports: 2.6 % against a limit of 2 %. With answer "A" the owner accepted one check line of the keeper-decision memo at 3.9 % against a limit of 4.0 %, and the memo says so.

**Facts that stood beside the points:**

- Ruling 18, that no fitted model ships, is known from a record alone. The dialog is not found.
- Ruling 20 is replaced. The older rule left out each open match with the day and the teams of a tracked match. Here it is a fixed list, the World Cup 2022. It leaves out the same matches today, and not those of a tracked competition that comes later.
- Ruling 22: the credit is built now. `NOTICE` names the open data at each of the 67 release tags from 4.100.0 to 4.162.0, and three of the four cards name it too. The card of the corner run zones names StatsBomb, and not that 291 of its 327 matches are open. None has the logo.
- The receiver model gets no StatsBomb credit, because it learned from licensed matches alone.
- The published pooled `sum_xg` line of the corner memo is replaced by one block for each provider.
- Both legs of the corner memo that compare teams can find a difference that is not there: "one way" in 77 % of the runs with an effect of the defending team alone, "net of the opponent" in 47 % of the runs with no effect. Section 3.7 replaces both.
- The SkillCorner block of `sum_xg` can end with no reading (section 3.6). The owner then has the coverage of the xG, and the level after a corner for both variants. The owner does not have a statement on teams and xG for SkillCorner. The xG function of the library does not depend on it.
- The corrected test also takes two released legs out of the keeper-decision memo (section 3.7.1). `team_one_way` (0.036, 0.033 and 0.026) has no check on made values, and it cannot tell a team from its keepers. `team_fixed_effect` (0.0026, 0.0023 and 0.0003) takes out a mean that holds the keeper's own decisions. The leg inside one season of the club takes the place of the second one. The new `metrics.json` takes the place of the released one in `docs/research/`. The file of the release 4.162.0 keeps the old numbers as the record of that run.
- Gradient Sports is in the keeper memo: 64 matches, 572 corners, 40 keepers, 6 of them with 5 matches or more. It costs 51 / 6 lines and 4 jobs.
- The memos need no fitted xG model. So the launch of the xG fit has another ground than on 2026-12-25: the proof that the public trainer runs (section 3.4).
- Four lines of `TODO.md` get out of date: 43, 46 and 53 say that the library has no xG model, and 61 says that SkillCorner has no xG source. The row of line 61, the xT-GK scripts on pining, stays out of this cycle. The owner gave the word for the four texts, and commit 1 has them.
- 21 more body codes of Gradient Sports stay `foot`, 1,060 places in ten matches (section 2.3). Their place in the lineup is open.
- Repairs that this cycle takes in, because the xG reaches them: the headers of three providers, the readers of a missing xG, and the xG labels of the atomic actions.

### 11.2 Where the build deviates from the older branch

| Older branch | Here | Ground |
|---|---|---|
| boosted form for the players by its rule | logistic for both | section 3.2 |
| no feature for a set piece | `after_set_piece` | section 3.2 |
| the memo reads a fitted model | the memo fits on the provider's own shots, in folds | section 3.3 |
| an estimated defender is not in the scene | he counts, and `xg_reads_estimate` marks the shot | section 3.5, the owner's answer |
| the last frame at or before the shot | the nearest frame, as the linkage gives it | section 3.5: at most 0.001 s after the shot on the sample |
| a fit with no penalty is refused | a penalty has no value then | a provider with few matches may have none |
| a hold-out by day and team, which was ruling 20 | the World Cup 2022 by name | section 3.4: the same matches today, with a limit |
| a report of the skill for each group, women too | the measure of section 3.4, in the card | no run of this cycle reads it by group |
| a generated credit region in each card | one constant and one test | section 4 |
| a validation script and a second fit | the scores of the trainer and the level in the corner memo | section 2.3 |

### 11.3 The size

Measured on the draft against `main` with `git diff --no-index --numstat` (added / removed). Without `--text` the local git shows 4 added lines fewer: `.gitattributes` marks the folder `silly_kicks/xsuccess/weights/` as binary, so it leaves out the lines of its card. A pull request shows them.

| Part | Code | Tests | Other files | Held rows whose value changes |
|---|---:|---:|---:|---|
| The package `silly_kicks/xg`, with the part `head/other` of Wyscout | 390 / 0 | below | | none: it is new. No Wyscout match is held |
| `to_shot_frames`, `goal_mask`, the glossary | 87 / 8 | below | | none |
| The trainer and the readers of the open data | 182 / 12 | below | | none |
| The tests of the three parts above, and the gates that name them | | 558 / 6 | matrix of the 360 audit 15 / 3 | |
| The corner memo | 113 / 18 | 112 / 10 | | the `sum_xg` blocks |
| The credit | 9 / 0 | 81 / 5 | cards and `NOTICE` 29 / 2 | none |
| Repair: the headers of DFL and Gradient Sports | 4 / 1 | 9 / 0 | | 30 and 960 rows of the sample |
| Repair: the headers of Metrica | 1 / 0 | 10 / 0 | | 0: no Metrica match is held |
| Repair: the readers of a missing xG, in the library | 62 / 52 | 94 / 6 | | 0 of 101,227 and 0 of 965 shots |
| Repair: the reader in `train_match_outcome_dependence.py` | 5 / 1 | 9 / 1 | | 0 of 101,227 shots |
| Repair: the xG labels of the atomic actions | 9 / 0 | 22 / 0 | | 0: no caller in this repository gives them an xG |
| The sentence, and `AGENTS.md` | 11 / 11 | 4 / 4 | 5 / 9 | none |
| **The draft** | **873 / 103** | **899 / 32** | **49 / 14** | **1,821 / 149 in all** |

The draft of r2 has 1,809 / 149 with this count. r2 gave 1,813 / 153 for it, because its script gave four lines too many on each side.

| Beside the draft | Lines |
|---|---:|
| The option `--women` | 5 / 0 |
| The keeper memo on Hugging Face jobs, with Gradient Sports | 946 / 6 |
| Of it, Gradient Sports | 51 / 6 |
| The third reading of its main claim | 28 / 0 |
| The corrected test of the two memos: its patches. Some of their lines change lines of the draft, so the sum below has 230 / 250 of them | 232 / 252 |
| **All** | **3,030 / 405** |

The sum is measured on one joined tree: the draft and all patches in their order (`count_main_r5.out`). The last paragraph of this section names what is not in these lines. 1,400 of the 3,030 lines are tests.

The older branch has 1,009 library lines and 1,367 script lines for its xG. **Not in the lines:** ADR-152 and the amendments, most of the context files, the C4 model, `.test_durations`, the CHANGELOG, the campaign file, and each memo, which holds results. The build added more that is not in them: the headers of Metrica that are no shots, the three gates that derive their population with the missing glossary entry, the pinned counts and the registries of the gates, the wider tests, and the line of the version. The record of the review of commit 1 has the measured sum.

**`AGENTS.md`** has 28,212 bytes, and the ceiling is 28,228. In goes: "`xg/`" in the list of the event metrics, and "`add_xg`/`XGModel` (ships unfitted; ADR-152);" in the same line. Out goes the section "Open Items" with its one line "See [TODO.md](TODO.md).", because the table "Where the history lives" has that pointer already. After it: 28,224 bytes, and the test file of the budget passes.

## 12. The tests that fail first

| Part | Test | Red on the base because |
|---|---|---|
| 3.1 | each edge case of the table in 3.1, a model of the place with frames too; two games with the same times; a table with no shot; the three columns with their types; the input does not change; ids as numbers and as text give equal values | the package does not exist |
| 3.1 | on a shot from the side: the turned pitch gives the same numbers, and a mirrored keeper or defender gives others; the penalties change nothing but their own rate; the unit of a feature changes no value | the same |
| 3.2 | `after_set_piece` from both sides: 10.0 s is inside and 10.1 s is outside; another team, another period and a throw-in give 0 | the same |
| 3.2 | `save` and `load` give the same values; a changed file, a changed feature and a turned direction are refused | the same |
| 3.3 | `out_of_fold_xg`: a changed goal of a match changes no value of that match, and it changes values of the others | the same |
| 3.4 | one match gives one row for each shot with its goal and its header; a shot of a shoot-out gives no row; the population leaves out women, youth and the World Cup 2022; both variants are scored on the same shots; W1N1 equals W2N2 in bytes | the trainer does not exist |
| 3.5 | an estimated keeper gives no value; an estimated defender between ball and posts, beside them, or nearest to the ball marks the shot, and one far away or seen by a camera does not; a penalty and a shot with no xG have no mark | the package does not exist |
| 3.4 | `--women` takes the releases of women alone, and the campaign file has one job with it and one without it | the option does not exist |
| 3.1 | `to_shot_frames`: one frame for each shot with its players, the finer cell of a place where the match has one, the refusal of another provider | the function does not exist |
| 3.6 | `sum_xg` of two providers is never in one block; the own xG fills SkillCorner alone; the level is the sum of headers and others; `may_be_read` is false for a wrong level, for two errors that cancel out and for few goals; a provider with one match, no goal or no known players gives its reason and stops no other one; the shoot-out is out; the coverage counts each mark | the memo pools them |
| 4 | each model of the list has the credit on its card or in `NOTICE`; a new fit writes it; the two changed gates refuse the old defect | the credit does not exist |
| 5 | a headed shot of DFL, an action of Gradient Sports with the code `HE`, and a headed pass, lost ball and shot of Metrica are `head`; another DFL event with `TypeOfShot` and a Metrica action with no `HEAD` are not; no dribble stands before a headed lost ball of Metrica | each is `foot` |
| 6 | an atomic goal, made by `convert_to_atomic` from a shot with an xG, has that xG in the labels, and none if the shot has none | the label is 0 |
| 6 | for each function: one shot with no xG between known ones gives a missing value or leaves the mean as it is without it | each reads 0. For the weighted mean it gives a missing value today |
| 6 | a cell with unknown shots alone has the value of an empty cell, and the surface has no missing value | a value that an unknown shot changes |
| 7 | no text of the library, the scripts, the context files, `NOTICE`, `README.md` and `AGENTS.md` says that the library has no xG model; each of the four error texts has its new words | 18 files of the base hold it |
| 8 | the tests of section 8.6.4 | the driver and `icc_test` do not exist |

**The gates of the repository that the new names must pass:** purity, id spelling, the audit of the StatsBomb 360 pictures, the glossary, the public examples, the stage contract, provenance, the readers of the goal rule, the metric of each trainer, the bytes of `AGENTS.md`, C4 and the durations. On the draft four of their tests are red: two of the C4 model, one of the durations, and one that looks for the file of ADR-152. These parts land with the build. The gates for purity, the glossary and the StatsBomb 360 pictures held their packages in a list by hand, so they did not name `add_xg`. They derive their population now (plan, Task A4).

**What ran on the draft of r2,** all by path:

- Pandas 2: the changed test files, all test files of the 360 audit, and 54 files with the gates and the guards of the repository. All pass but the four tests above.
- Pandas 3: 25 of the changed files. 1,026 tests pass. One fails, because that environment has no matplotlib.
- The parity of the trainer with one and with two workers: the same bytes. The scratch tree has no git folder, so this run had a fixed code identity. The proof on the branch is the test itself.
- Ruff gives no finding on the 69 Python files. Pyright gives no error and three warnings about packages that are not installed there.
- After these runs one test got its marker for the guard of source readers. The files that it touches ran again.

**What ran on the present draft** (`dry_hashes.txt` `4612e472e19c971e`). Seven files changed since r3: the mark of `add_xg`, its text in two files, its two test files, and the budget and the matrix of the 360 audit. Their test files and the gates that read them pass: 283 tests on pandas 2 (`t_b212_g2.out` `2f648374342a0388`), 87 on pandas 3 (`t_b212_g3.out` `05d9ce83a4d3a6bb`). One joined tree of the draft, the option `--women`, the keeper memo with the third reading, and the corrected test passes its changed test files: 552 tests on pandas 2 (`t_join2.out` `2330a6c391d5c5f8`), and 76 on pandas 3 (`t_join3.out` `64c25b6fbeeba205`). 40 cases of `tests/scripts/test_provenance_wiring.py` are skipped there: that gate leaves these drivers to the gate of the entry points. The parity tests are not in these numbers, because they need a checkout. Ruff and pyright give no finding on the draft and on the joined tree, but for the three warnings above.

## 13. Sources

The files of this part are in `D:\Temp\refactor-c6\bridge\c7\`, and those of section 8 in the folder that section 8.9 names. The hash is the first 16 characters of the sha256.

| What | File and hash |
|---|---|
| Decision 189 | the question `q175g.md`; the answer in the supervisor's record |
| Rulings 18, 20 and 22 | `.superpowers/sdd/2026-11-20-release-refit-4144-plan/progress.md` in the clone of the older branch, lines 572 and 582, `22e84ca3c08bb5f0` |
| Forms on the open data | `form.out` `832a13ddab9dd108`, `form2.out` `b2b3d103223bdd00`; the provider's own xG after a corner: `form3.out` `49aae6bde41796b1`; each with its record |
| `after_set_piece` on the open data | `level4.out` `ab2d2d2932d1cab9`, `LEVEL4_RECORD.md` `28f96bca54077977` |
| The false finds of the legs | `opponent.out` `73aa0a34ae2e65f6`, in the folder of section 8.9 |
| Tracking data, estimated players | `transfer_h.out` `96610e61faffa3fa`; DFL headers as foot shots: `transfer.out` `ce11e02878e10c61`; `TRANSFER_RECORD.md` `e3609f6322de0898` |
| The time of the frames | `scene.out` `9c1137305f58916e` |
| Shots that read an estimated place | `estimate_count.out` `a3c9997380bb4fe2`; none is marked by rounding: `round_count.out` `416c279addf9db38`; a defender with no place: `noplace_count.out` `eab93cb2b0e8be1d` |
| The credit at the release tags | `credit_tags.out` `d6e31db7a365309d` |
| The body codes of Gradient Sports | `gs_body.out` `93354331a0ab73f5` |
| Whose shots | `level2.out` `197b70b06e7b0af0`, `level3.out` `02e6ed11358b4ca7`, `LEVEL2_RECORD.md` `fc2d9ac29dd97d76`, `LEVEL3_RECORD.md` `893fc36fb701080e` |
| The fit population | `fit_population.out` `a55301d9fe4b095d`; the event files that no list names: `pin_count.out` `d96afa1d1250e01f` |
| Women | `women.out` `384760039e541e8e`, `WOMEN_RECORD.md` `b94c30252d9583d9`, `gender2.out` `f5599e8427ea06e5`, `gender_sb.out` `36cdc9e49fcded57` |
| The hold-out | `overlap3.out` `e33b1dcbe3f9af05` |
| The trial of the trainer | `trainer.out` `aaebf24fe009455f`, `TRAINER_RECORD.md` `f1fb18d7ad62da2f` |
| The trial of the memo | `memo_dry2_metrics.json` `09c3fb34d0762d28`; a second run on the tree of r2 gave the same bytes. Its time: `memo_dry2.log` `9f018b96d0c212e5`. The base on the same matches: `memo_base_metrics.json` `0856d3dcb2f5e535`, compared in `cmp_memo.out` `e7e8350033e2f263` |
| Headers | `repair_h.out` `a5f19f31bf2fb96c`; the full repair: `repair.out` `13f8a2e0ab7356ca`; the kept patch `l2_dfl_shots/l2_dfl_shots.patch` `8e94288994a51e75` |
| A missing xG | `xg_missing_open.out` `8e4ab05a582547ef` (101,227 shots), `xg_missing.out` `2f17610690d11b99` (965 shots) |
| The size | `count_main_r5.out` `f1c143c1359a6d19`; the tree: `dry_hashes.txt` `4612e472e19c971e`, 80 files. The tree of r2 and r3: `dry_hashes_r3.txt` `8e8cfebb202d398c` |
| The patches of the second builder on the present tree | `try_patches_r5.out` `0a020136b1bdde89` |
| The checks of the keeper-decision legs (section 3.7), in the folder of section 8.9 | `gkd_check.out` `34636a5a6bda26a7`, `gkd_old.out` `8bbc9d395d44b55a`, `power.out` `202ce916a0e42aae`; the time of the block `reconstruction`: `gkd_recon.out` `b6c692e82c1e4f07`; the files in the cache: `gkd_cache.out` `a2197c895f5d898b` |
| The other builds | `formb_model.py` `6b42de798d95afe1`, `formc/_model.py` `8b698eab70f34358`; the option `--women`: `forms/form1_women.patch` `05fa12620f75cc1b` |
