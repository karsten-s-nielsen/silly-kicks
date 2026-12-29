# The keeper at corners: what the columns of `add_corner_gk` show

**Provenance:** `metrics.json` in this directory, `run_commit` `2458e9d`, `run_tree_dirty: false` (ADR-037), run on 2026-12-29.
The file is the source of truth. The script is `scripts/validate_corner_gk.py`. Each word below was set by its p, its count
and a limit.

**This is a second run, and the result of the first one was known.** The first run is of 2026-12-25. The questions, the
matches and the limits are those that stood before the first run. The data sets and the code of the library differ. "The
first run and this one" has both results side by side.

## Headline

**On SkillCorner the depth at the kick separates the keepers of one team in one season, with all readings. Without the
Premier League 2024/25 this is not shown** (p = 0.078; the first run had p = 0.039, below the limit of 0.04). That is the
season of the owner's earlier analysis, so the memo does not show the claim outside it. The depth is `gk_setup_depth_m`. It
is the main claim, named before the first run, and the reading with all matches is the main one. The order of the keepers
also holds in another season. **It shows a difference between keepers. It does not show that the keeper is its cause, and
not that one depth is better.** The coach, the zones and the opponents can differ between two keepers too.

| Reading | One way | Inside one season of the team | Another season |
|---|---|---|---|
| All readings, the main one | **shown** (ICC 0.126, chance limit 0.011; p < 0.001; 69) | **shown** (ICC 0.002, chance limit -0.010; p = 0.003; 33) | **shown** (rank correlation 0.57; p = 0.003; 22) |
| Without the marks | **shown** (ICC 0.258, chance limit 0.010; p < 0.001; 67) | **shown** (ICC 0.016, chance limit -0.011; p < 0.001; 33) | **shown** (rank correlation 0.69; p < 0.001; 22) |
| Without the Premier League 2024/25 | **shown** (ICC 0.170, chance limit 0.018; p < 0.001; 57) | **not shown** (ICC -0.010, chance limit -0.008; p = 0.078; 15) | too few (2) |

The last number in each cell is the count of keepers. "Too few" is fewer than 5.

**How to read an ICC here.** The chance limit is the 95th percentile of 1,000 orders of the matches. Inside one season of the
team the mean of that season is out, so chance alone gives an ICC below 0. Compare an ICC with its own chance limit, and not
with 0 or with the ICC of another leg. The leg inside one season shows that a difference exists. It measures no size of it.

**What each leg can say**

- **One way:** the depth differs between keepers. **This can be a difference of their teams alone.** On made values with a
  difference between teams and none between keepers, this leg finds one in each run.
- **Inside one season of the team:** this leg alone can carry a claim on the keeper. A keeper counts here with 5 matches or more
  for one team, over all seasons, and counts one time for each team. A season of a team has a part when two such keepers or
  more played in it. That gives 33 keepers in 21 team seasons, and 15 in 8 without the Premier League 2024/25.
- **Another season:** the order of the keepers in one season against their order in another one, with the level of each season
  out. It does not take the team out: most of these keepers stay in one team.

**† marks a p near a limit.** It lies within one standard error of a limit of its word, for 1,000 orders. Another set of orders
could give the other word. No cell of the main claim has such a p in this run.

**The third reading** leaves out one league season and keeps 526 matches. It is no reading on unseen matches. Its leg inside
one season of the team misses a keeper effect of 0.08 of the variance in 44 of 100 runs on made values (counted for the
first run). So "not shown" there does not mean that the keepers are alike.

## The four questions

1. Does the keeper answer to the corner? Gate 1.
2. Does the column differ between keepers beyond chance? Gate 2, one way.
3. Does it also separate the keepers inside one season of one team? Gate 2, inside one season of the team.
4. Is it the same for a keeper in another season? Gate 3.

| Provider | Matches | Corners | Keepers | Teams | Corners with no named keeper |
|---|---:|---:|---:|---:|---:|
| SkillCorner | 895 | 8,551 | 150 | 92 | 27 |
| StatsBomb | 327 | 3,032 | 151 | 102 | 0 |
| Gradient Sports | 64 | 572 | 40 | 32 | 13 |
| DFL | 7 | 57 | 10 | 10 | 0 |

A keeper counts here with one corner or more in which the actions name them, also with no reading of the place. A team can
have two keepers in one match, and each of them counts. Each provider is read alone, and no value is pooled.

**The words.** Each p has one side.

| Word | A question named before the run | Any other column |
|---|---|---|
| too few | fewer than 5 keepers, or fewer than 5 matches in gate 1 | the same |
| shown | p below 0.04 | p below 0.004 |
| open | p from 0.04 and below 0.06 | p from 0.004 and below 0.06 |
| not shown | p from 0.06 | the same |

The limit of another column is a tenth, because ten of them stand beside the main claim. "Not shown" does not mean "no effect".
For some legs with too few keepers the result file has an ICC and a p. This memo reads none of them.

**The test** is `scripts/_reliability.icc_test`. Its unit is all corners of one keeper in one match, because two corners of
a match are alike. On made values with no effect about 6 of 100 tests have a p below 0.05, and not 5. That is why a p from
0.04 to 0.06 is "open".

## Gate 1: the keeper goes nearer to the first touch

This question was named before the run. The word reads the move from the kick to the first touch, one value for each match. A
minus means nearer. A corner whose first touch is less than 2 m from the keeper is out, because the keeper can be the one who
touches the ball. The column after the counts has those corners in, and it describes.

| Provider | Reading | Word | Mean, m | t | Matches | Corners | With the touches at the keeper: mean, t | Side: rank correlation, equal signs |
|---|---|---|---:|---:|---:|---:|---|---|
| SkillCorner | all | **shown** (p < 0.001) | -0.49 | -19.9 | 867 | 3,741 | -0.61, -22.2 | 0.65, 86 % |
| SkillCorner | without the marks | **shown** (p < 0.001) | -0.45 | -19.4 | 863 | 3,610 | -0.52, -21.7 | 0.66, 86 % |
| StatsBomb | all | too few | | | 0 | 0 | | |
| StatsBomb | without the marks | too few | | | 0 | 0 | | |
| Gradient Sports | all | **shown** (p < 0.001) | -0.35 | -3.8 | 59 | 173 | -0.37, -4.0 | 0.52, 82 % |
| Gradient Sports | without the marks | **shown** (p < 0.001) | -0.35 | -3.5 | 57 | 157 | -0.37, -3.6 | 0.56, 83 % |
| DFL | all | **not shown** (p = 0.368) | -0.08 | -0.4 | 7 | 52 | -0.37, -1.4 | 0.69, 88 % |
| DFL | without the marks | **not shown** (p = 0.368) | -0.08 | -0.4 | 7 | 52 | -0.14, -1.0 | 0.69, 88 % |

- StatsBomb has one picture of a corner and no first touch.
- The means do not compare between providers. The first touch of SkillCorner is the start of a possession, and that of the two
  others is a contact with the ball.
- **The side of the first touch has no p and no word.** Its test did not pass its check on made values: with no answer of the
  keeper it found one in 6.1 of 100 runs, over the limit of 6. The rank correlation and the share of equal signs describe.
- The main claim has no gate 1. A depth has no neutral value, so nothing here shows that the depth at the kick answers to
  anything.

## Gates 2 and 3: the other columns

Each cell has the word, its p and the count of keepers. Where the second reading differs, it stands on the second line. The
second reading leaves out the places that the library marks as more than 4 m from the line, and the corners with less than half
of the players seen. The first reading is the main one, because a filter that the result chooses is no filter.

### SkillCorner

| Column | One way | Inside one season of the team | Another season |
|---|---|---|---|
| `gk_setup_lateral_m` | **shown** (p < 0.001; 69)<br>**shown** (p < 0.001; 67) | **shown** (p = 0.002; 33)<br>**open** (p = 0.009; 33) | **not shown** (p = 0.889; 22)<br>**not shown** (p = 0.544; 22) |
| `gk_setup_nearest_attacker_m` | **open** (p = 0.016; 69)<br>**open** (p = 0.024; 67) | **not shown** (p = 0.292; 33)<br>**not shown** (p = 0.566; 33) | **not shown** (p = 0.354; 22)<br>**not shown** (p = 0.257; 22) |
| `gk_setup_n_attackers_within_2m` | **not shown** (p = 0.135; 69)<br>**not shown** (p = 0.128; 67) | **not shown** (p = 0.662; 33)<br>**not shown** (p = 0.688; 33) | **not shown** (p = 0.813; 22)<br>**not shown** (p = 0.820; 22) |
| `gk_touch_depth_m` | **shown** (p < 0.001; 72)<br>**shown** (p < 0.001; 70) | **not shown** (p = 0.301; 35)<br>**shown**† (p = 0.003; 35) | **open** (p = 0.019; 22)<br>**shown** (p < 0.001; 22) |
| `gk_touch_lateral_m` | **open** (p = 0.007; 72)<br>**open**† (p = 0.005; 70) | **not shown** (p = 0.629; 35)<br>**not shown** (p = 0.281; 35) | **not shown** (p = 0.460; 22)<br>**not shown** (p = 0.351; 22) |
| `gk_touch_nearest_attacker_m` | **shown** (p < 0.001; 72)<br>**shown** (p < 0.001; 70) | **not shown**† (p = 0.064; 35)<br>**not shown** (p = 0.089; 35) | **not shown** (p = 0.323; 22)<br>**not shown** (p = 0.112; 22) |
| `gk_touch_n_attackers_within_2m` | **not shown** (p = 0.458; 72)<br>**not shown** (p = 0.677; 70) | **not shown** (p = 0.860; 35)<br>**not shown** (p = 0.165; 35) | **open**† (p = 0.058; 22)<br>**open** (p = 0.044; 22) |
| `gk_change_depth_m` | **shown** (p < 0.001; 64)<br>**shown** (p < 0.001; 63) | **not shown** (p = 0.993; 31)<br>**not shown** (p = 0.464; 31) | **shown**† (p = 0.003; 22)<br>**shown**† (p = 0.004; 22) |
| `gk_change_lateral_m` | **shown**† (p = 0.003; 64)<br>**shown**† (p = 0.004; 63) | **not shown** (p = 0.448; 31)<br>**not shown** (p = 0.321; 31) | **not shown** (p = 0.152; 22)<br>**not shown** (p = 0.140; 22) |
| `gk_displacement_m` | **not shown** (p = 0.221; 64)<br>**open** (p = 0.044; 63) | **not shown** (p = 0.946; 31)<br>**not shown** (p = 0.589; 31) | **not shown** (p = 0.132; 22)<br>**open** (p = 0.010; 22) |

- `gk_touch_depth_m` inside one season of the team has another word in each reading. The first one leads, so this memo claims
  nothing from it.
- **What "not shown" inside one season of the team is worth.** On made values that leg misses a keeper effect of 0.04 of the
  variance in 46 of 100 runs when the corners of a match are alike, and in 6 of 100 when they are not. These rates were
  counted for the first run.
- `gk_intervention` is not asked here. A corner with no intervention is missing and not `False` (ADR-151).

### StatsBomb

| Column | One way | Inside one season of the team | Another season |
|---|---|---|---|
| `gk_setup_depth_m` | **shown** (p < 0.001; 36) | too few (2) | too few (1) |
| `gk_setup_lateral_m` | **open** (p = 0.007; 36) | too few (2) | too few (1) |
| `gk_setup_nearest_attacker_m` | **open** (p = 0.013; 36) | too few (2) | too few (1) |
| `gk_setup_n_attackers_within_2m` | **shown** (p < 0.001; 36) | too few (2) | too few (1) |
| `gk_intervention` | **open** (p = 0.040; 38) | too few (2) | too few (1) |

- **The leg one way cannot tell a keeper from a team, or from a competition.** 161 of the 327 matches are matches of women, and
  the matches come from five competitions.
- One season of one team has two keepers with 5 matches or more, so the leg inside one season has too few.
- The other seven columns need a first touch, so they have too few.

### Gradient Sports and DFL

- **Gradient Sports:** one way, the four columns at the first touch are **not shown** in the first reading, on 5 keepers (p
  from 0.096 to 0.602). Each other leg, and each leg without the marks, has too few keepers. The matches are one tournament,
  and each of these keepers is in another team, so the leg one way cannot separate a keeper from a team. The provider holds
  the keeper at 27.5 m from the goal or nearer (ADR-083).
- **DFL:** each leg has too few keepers. 7 matches answer gate 1 alone.

**Beside the words.** The result file also has the means of `gk_change_depth_m`, `gk_setup_lateral_m` and
`gk_change_lateral_m` with their t statistic, and the correlation of two halves of the matches of a keeper. Both describe
and get no word. For the main claim the two halves correlate at 0.36 with all readings, 0.60 without the marks and 0.35
without the Premier League 2024/25. A difference between teams gives such a value too.

## The first run and this one

The main claim on SkillCorner, `gk_setup_depth_m`:

| Reading | Leg | First run, 2026-12-25 | This run, 2026-12-29 |
|---|---|---|---|
| All readings, the main one | one way | **shown** (ICC 0.127, chance limit 0.009; p < 0.001; 68) | **shown** (ICC 0.126, chance limit 0.011; p < 0.001; 69) |
| All readings, the main one | inside one season of the team | **shown** (ICC 0.008, chance limit -0.010; p = 0.002; 33) | **shown** (ICC 0.002, chance limit -0.010; p = 0.003; 33) |
| All readings, the main one | another season | **shown** (rank correlation 0.54; p = 0.004; 22) | **shown** (rank correlation 0.57; p = 0.003; 22) |
| Without the marks | one way | **shown** (ICC 0.262, chance limit 0.011; p < 0.001; 66) | **shown** (ICC 0.258, chance limit 0.010; p < 0.001; 67) |
| Without the marks | inside one season of the team | **shown** (ICC 0.019, chance limit -0.012; p < 0.001; 33) | **shown** (ICC 0.016, chance limit -0.011; p < 0.001; 33) |
| Without the marks | another season | **shown** (rank correlation 0.67; p < 0.001; 22) | **shown** (rank correlation 0.69; p < 0.001; 22) |
| Without the Premier League 2024/25 | one way | **shown** (ICC 0.168, chance limit 0.018; p < 0.001; 56) | **shown** (ICC 0.170, chance limit 0.018; p < 0.001; 57) |
| Without the Premier League 2024/25 | inside one season of the team | **shown**† (ICC -0.001, chance limit -0.005; p = 0.039; 15) | **not shown** (ICC -0.010, chance limit -0.008; p = 0.078; 15) |
| Without the Premier League 2024/25 | another season | too few (2) | too few (2) |

The file has 299 words, and 5 of them changed. All 5 are of SkillCorner:

| Column | Reading | Leg | First run | This run |
|---|---|---|---|---|
| `gk_change_lateral_m` | all readings | one way | open (p = 0.008) | **shown** (p = 0.003) |
| `gk_displacement_m` | all readings | another season | open (p = 0.045) | **not shown** (p = 0.132) |
| `gk_change_lateral_m` | without the marks | one way | open (p = 0.009) | **shown** (p = 0.004) |
| `gk_displacement_m` | without the marks | one way | not shown (p = 0.067) | **open** (p = 0.044) |
| `gk_setup_depth_m` | without the Premier League 2024/25 | inside one season of the team | shown (p = 0.039) | **not shown** (p = 0.078) |

- **What differs in the readings of SkillCorner.** These columns have more readings. No reading went, and no old one has
  another value. The three other columns at the first touch have the counts of the first run.

  | Column | All readings: first run, this run | Without the marks: first run, this run |
  |---|---|---|
  | `gk_touch_lateral_m` | 5,230, 6,050 | 4,576, 5,166 |
  | `gk_setup_depth_m` | 4,325, 4,524 | 4,078, 4,254 |
  | `gk_setup_lateral_m` | 4,325, 4,524 | 4,078, 4,254 |
  | `gk_setup_n_attackers_within_2m` | 4,325, 4,524 | 4,078, 4,254 |
  | `gk_setup_nearest_attacker_m` | 4,324, 4,522 | 4,077, 4,252 |
  | `gk_change_depth_m` | 3,817, 3,959 | 3,645, 3,777 |
  | `gk_change_lateral_m` | 3,817, 3,959 | 3,645, 3,777 |
  | `gk_displacement_m` | 3,817, 3,959 | 3,645, 3,777 |

  **Each of these new readings is at a kick that only the provider's estimate of the ball shows** (`kick_time_source` is
  `kick_estimated`): 199 of 199 at the depth. This was counted after the run. The same count has each old reading of these
  columns at a detected kick, in the 495 matches with a new reading. For the other 400 matches this holds by the code: the
  first run read the action rows of 4.161.0, which have no estimated kick. The action rows have them since 4.164.0 (ADR-146).
  So the depths of the first run are those at detected kicks alone. The code of the gates is the same in both runs, and the
  199 depths are the whole difference in the data of the main claim.
- **How exact these kicks are is not measured on SkillCorner,** which codes no kick. On Gradient Sports the same rule lies
  within 0.5 s of the coded kick on 0.744 of 125 corners. The reading without the marks has 176 of the 199, because a mark
  speaks of the place of the keeper and not of the kick.
- **What differs between the runs:** the data sets, and the code of the library between the two commits. The actions and
  frames of the first `corners` set are those of 4.161.0, and the ones of this run have the code of ADR-154. So each change
  of the library between them is in the difference, and ADR-154 is not the reason of the new readings. Both runs read seen
  keepers alone. Since 4.165.0 `add_corner_gk` gives an estimated keeper a place with a mark, and the script takes these
  readings away (`readings_of_seen_keepers`). By the code, this keeps the rule of the first run.
- **The other providers.** No word and no p of StatsBomb, Gradient Sports or DFL changed. `gk_intervention` of Gradient
  Sports has 16 readings now, and before none (ADR-154). That is too few for each leg.
- **There is no third run, and no limit changed.** The result file of the first run is in the history of this repository:
  `metrics.json` at the commit `88700460` (sha256 `b9c74007449b9cbf`).

## What was known before the run

**The whole result of the first run was known.** The rest of this section speaks of the first run.

> The start depth of the keeper is the main claim because of an earlier analysis of the owner on one league season. 369 of the 895 SkillCorner matches of the memo are of that season. The analysis also read a part of the next season, by team, and 267 of the matches are of that one. So the answer of the memo on the difference between keepers, and on the same keeper in another season, is a repeat in part.

- **The sample is a part of this run.** It has 30 of the 895 SkillCorner matches, 28 of the 327 of StatsBomb, 10 of the 64
  of Gradient Sports and all 7 of DFL.
- **Gate 1 is no blind test.** Its result on the sample was known: t -4.0 on 27 SkillCorner matches, t -2.9 on 9 Gradient
  Sports matches and t -0.4 on the 7 DFL matches. The rule of 2 m came after the first of these values was read. The word of
  DFL stood before the run, because its sample is all of DFL.
- **The main claim had no value of gate 2 or 3 on the sample,** because no SkillCorner keeper has 5 matches there. Its
  quartiles, its spread and the likeness of the corners of one match (0.40) were read before the first text with the claim.
  That likeness is the highest of the SkillCorner columns. A habit of a keeper makes the corners of one match alike too, so
  a high likeness makes a find in gate 2 more probable.

## What it does NOT measure

- **If a position is good.** This memo does not show that a depth at the kick stops goals.
- **The keeper free of the team.** The leg inside one season compares keepers of one team, who mostly play in different
  months. A coach who changes inside a season, the zones of the defence and the opponents can still differ between them.
- **A small effect.** See the rates beside the words above.
- **The corners that the camera did not show.** 4,524 of the 8,551 SkillCorner corners have a depth at the kick with a named
  keeper. Nobody checked if the others differ.
- **How near an estimated kick is to the true one.** 199 of the 4,524 depths are at such a kick.
- **One claim over providers.** The first touch and the depth do not mean the same with each provider. Nothing is pooled.
- **A keeper who changes the team.** This would be the cleanest test, and 6 such keepers are too few.
- **A ranking of keepers.** The memo names no keeper and ranks none.

## The run

`scripts/validate_corner_gk.py` as a job of the campaign `scripts/hf_jobs/campaigns/xg_fit.toml` on commit `2458e9dd`, on
2026-12-29 from 14:40:25Z to 15:01:24Z: 36 jobs, 1.37 job hours. Three of the jobs ended before they read a match, because
their storage did not open, and other jobs did their part. Each of the 1,293 matches was read, and none is out.
`metrics.json` here is the file of the run (sha256 `9fa6ebf43b548383`).
