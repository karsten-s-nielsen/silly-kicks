# The keeper at corners: what the columns of `add_corner_gk` show

**Provenance:** `metrics.json` in this directory, `run_commit` `de6f6d7`, `run_tree_dirty: false` (ADR-037), run on 2026-12-25.
The file is the source of truth. The script is `scripts/validate_corner_gk.py`. Each word below was set by its p, its count
and a limit that stood before the run.

## Headline

**On SkillCorner the depth at the kick separates the keepers of one team in one season.** This is `gk_setup_depth_m`, the
main claim, named before the run. The order of the keepers also holds in another season. **It shows a difference between
keepers. It does not show that the keeper is its cause, and not that one depth is better.** The coach, the zones and the
opponents can differ between two keepers too.

| Reading | One way | Inside one season of the team | Another season |
|---|---|---|---|
| All readings, the main one | **shown** (ICC 0.127, chance limit 0.009; p < 0.001; 68) | **shown** (ICC 0.008, chance limit -0.010; p = 0.002; 33) | **shown** (rank correlation 0.54; p = 0.004; 22) |
| Without the marks | **shown** (ICC 0.262, chance limit 0.011; p < 0.001; 66) | **shown** (ICC 0.019, chance limit -0.012; p < 0.001; 33) | **shown** (rank correlation 0.67; p < 0.001; 22) |
| Without the Premier League 2024/25 | **shown** (ICC 0.168, chance limit 0.018; p < 0.001; 56) | **shown**† (ICC -0.001, chance limit -0.005; p = 0.039; 15) | too few (2) |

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
could give the other word. The reading without the Premier League 2024/25 has such a p inside one season of the team
(p = 0.039, limit 0.04).

**The third reading** leaves out one league season and keeps 526 matches. It is no reading on unseen matches. Its leg inside
one season of the team misses a keeper effect of 0.08 of the variance in 44 of 100 runs on made values.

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
| SkillCorner | all | **shown** (p < 0.001) | -0.49 | -19.7 | 859 | 3,609 | -0.60, -21.7 | 0.65, 86 % |
| SkillCorner | without the marks | **shown** (p < 0.001) | -0.45 | -18.7 | 857 | 3,485 | -0.52, -21.0 | 0.66, 86 % |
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
| `gk_setup_lateral_m` | **shown** (p < 0.001; 68)<br>**shown** (p < 0.001; 66) | **shown**† (p = 0.003; 33)<br>**open**† (p = 0.006; 33) | **not shown** (p = 0.712; 22)<br>**not shown** (p = 0.620; 22) |
| `gk_setup_nearest_attacker_m` | **open** (p = 0.034; 68)<br>**open** (p = 0.034; 66) | **not shown** (p = 0.291; 33)<br>**not shown** (p = 0.650; 33) | **not shown** (p = 0.576; 22)<br>**not shown** (p = 0.333; 22) |
| `gk_setup_n_attackers_within_2m` | **not shown** (p = 0.128; 68)<br>**not shown** (p = 0.122; 66) | **not shown** (p = 0.721; 33)<br>**not shown** (p = 0.704; 33) | **not shown** (p = 0.931; 22)<br>**not shown** (p = 0.891; 22) |
| `gk_touch_depth_m` | **shown** (p < 0.001; 72)<br>**shown** (p < 0.001; 70) | **not shown** (p = 0.301; 35)<br>**shown**† (p = 0.003; 35) | **open** (p = 0.019; 22)<br>**shown** (p < 0.001; 22) |
| `gk_touch_lateral_m` | **open** (p = 0.009; 71)<br>**open** (p = 0.025; 69) | **not shown** (p = 0.901; 35)<br>**not shown** (p = 0.636; 35) | **not shown** (p = 0.537; 22)<br>**not shown** (p = 0.307; 22) |
| `gk_touch_nearest_attacker_m` | **shown** (p < 0.001; 72)<br>**shown** (p < 0.001; 70) | **not shown**† (p = 0.064; 35)<br>**not shown** (p = 0.089; 35) | **not shown** (p = 0.323; 22)<br>**not shown** (p = 0.112; 22) |
| `gk_touch_n_attackers_within_2m` | **not shown** (p = 0.458; 72)<br>**not shown** (p = 0.677; 70) | **not shown** (p = 0.860; 35)<br>**not shown** (p = 0.165; 35) | **open**† (p = 0.058; 22)<br>**open** (p = 0.044; 22) |
| `gk_change_depth_m` | **shown** (p < 0.001; 63)<br>**shown** (p < 0.001; 62) | **not shown** (p = 0.992; 31)<br>**not shown** (p = 0.294; 31) | **shown** (p < 0.001; 22)<br>**shown** (p = 0.002; 22) |
| `gk_change_lateral_m` | **open** (p = 0.008; 63)<br>**open** (p = 0.009; 62) | **not shown** (p = 0.458; 31)<br>**not shown** (p = 0.402; 31) | **not shown** (p = 0.314; 22)<br>**not shown** (p = 0.239; 22) |
| `gk_displacement_m` | **not shown** (p = 0.235; 63)<br>**not shown**† (p = 0.067; 62) | **not shown** (p = 0.946; 31)<br>**not shown** (p = 0.544; 31) | **open** (p = 0.045; 22)<br>**open** (p = 0.013; 22) |

- `gk_touch_depth_m` inside one season of the team has another word in each reading. The first one leads, so this memo claims
  nothing from it.
- **What "not shown" inside one season of the team is worth.** On made values that leg misses a keeper effect of 0.04 of the
  variance in 46 of 100 runs when the corners of a match are alike, and in 6 of 100 when they are not.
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
and get no word. For the main claim the two halves correlate at 0.36 with all readings, 0.60 without the marks and 0.32
without the Premier League 2024/25. A difference between teams gives such a value too.

## What was known before the run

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
- **The corners that the camera did not show.** 4,325 of the 8,551 SkillCorner corners have a depth at the kick with a named
  keeper. Nobody checked if the others differ.
- **One claim over providers.** The first touch and the depth do not mean the same with each provider. Nothing is pooled.
- **A keeper who changes the team.** This would be the cleanest test, and 6 such keepers are too few.
- **A ranking of keepers.** The memo names no keeper and ranks none.

## The run

`scripts/validate_corner_gk.py` as a job of the campaign `scripts/hf_jobs/campaigns/xg_fit.toml` on commit `de6f6d73`, on
2026-12-25 from 19:44:52Z to 20:04:30Z: 30 jobs, 0.99 job hours. Each of the 1,293 matches was read, and none is out.
`metrics.json` here is the file of the run (sha256 `b9c74007449b9cbf`).
