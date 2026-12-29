# ADR-151: The keeper at corners

| Field | Value |
|---|---|
| **Date** | 2026-12-24 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner), 2026-12-24: the keeper at corners goes into this cycle, by the design of 2026-10-19, with the first touch and the estimated kick of ADR-146. Rulings of the supervisor of the cycle, of which the owner was told: the kick that the ball shows gives the reading at the kick (`t_kick_ball`), and the detected fraction divides by the frames that the frame rate gives. |
| **Amends** | none. It builds on ADR-110 (raw primitives), ADR-109 (detected players), ADR-146 (the corner table) and ADR-083 (the depth of a Gradient Sports keeper) |

## Context

The corner layer described the attack alone. The question of a coach is also where the keeper stood: at the kick, at the
first touch, and with how many opponents close by. The library had no answer for a corner.

Three facts make this reading easy to get wrong.

1. **The camera does not show each player.** On 16 SkillCorner matches with 155 corners, the camera shows the keeper in
   0.63 of the frames around the first touch in the middle match. The provider gives an estimated place for the others.
   A reader who takes it for a seen place measures the estimate.
2. **The two moments are known from different sources.** On SkillCorner no event names the kick, and the first touch is
   the start of the first possession. On DFL the event comes before the kick, by more than 1 s on 4 of 57 corners.
3. **"Nobody near" and "nobody seen near" look the same** in a count of near attackers.

All numbers in this record are exploratory. They come from 16 SkillCorner, 7 DFL, 10 Gradient Sports and 22 StatsBomb
matches.

## Decision

1. **`add_corner_gk(corners, frames, *, actions=None, params=CornerKeeperParams())` adds the reading of the defending keeper** at the kick
   (`gk_setup_*`) and at the first touch (`gk_touch_*`): the depth from the goal line, the lateral place (positive toward
   the near post), the attackers within 2 m with an upper bound, the nearest attacker, and the distance to the place of
   the first touch. It also gives the change between the two moments, the detected fraction and the intervention.
   `compute_corner_gk_coverage` gives one row for each match: how much of its corners the camera saw.

2. **A place is seen or missing.** It is the median over up to 6 frames, none farther than 0.5 s from the moment, and it
   needs 3 frames in which the camera detected the player. The estimate of the provider is never read as a place. It
   enters the upper bound of the near attackers alone.

3. **Each missing reading says why.** `gk_setup_source` and `gk_touch_source` have nine values: `computed`,
   `computed_off_line`, `keeper_undetected`, `keeper_absent`, `keeper_ambiguous`, `keeper_clamped`, `moment_not_known`,
   `direction_unresolved` and `no_tracking`. A corner with no reading keeps its row (ADR-042).

4. **The kick is the one that the ball shows, where a provider shows it, and else `t_kick`.** `add_corner_windows` finds
   this kick for DFL and gives it as the new column `t_kick_ball`. The attackers run between the event and the kick, so
   with the time of the event the nearest attacker would be wrong by more than 1 m on 4 of 57 corners.

5. **The first touch** is the first contact of `add_corner_windows` where there is one, and else `t_kick_latest` of
   `identify_corners` (ADR-146).

6. **Four rules have a premise.** No published source was found for any of them, in a short search of two queries. That
   is no proof that none exists.

   | Rule | Premise | Source |
   |---|---|---|
   | The keeper is the one roster keeper of the other team with rows at the moment. It is never found by its position | the roster mark of the provider is right. If that mark sits on another player, the reading is of that player | none |
   | A keeper more than 4 m from the goal line gets the mark `computed_off_line` | at a kick a keeper is near the line, so a far keeper can be a wrong mark. At the first touch the keeper can also have come out for the ball. The reading stays | a default of the library; no published source |
   | The count of near attackers has two bounds. The upper one adds each hidden attacker whom the provider estimates within 2 m and a margin of 2 m. The own keeper of the corner's team is in neither | the camera does not show each attacker. The error of the estimate is not measured | the margin: a default of the library; no published source |
   | A place needs 3 of 6 frames | one frame can miss a player whom the next one shows | a default of the library; no published source. It gives 71 of 113 readings at a detected SkillCorner kick, and one frame alone gives 65 |

   The settings of the last three are fields of `CornerKeeperParams`, so a caller can change them.

7. **The detected fraction divides by the frames that the frame rate gives for the window,** and not by the frames that
   have a player row. A frame with no player row shows no keeper. The window runs from 3 s before the first touch to 1 s
   after it. With no first touch it lies around the time 2 s after the kick.

8. **`gk_intervention` is `False` for StatsBomb alone.** Only its events name each claim and each punch. The 7 DFL
   matches hold 74 pick-ups, no claim and no punch, so a DFL corner with no such row is missing and not `False`.

9. **No `*_xfns`.** The function reads the first touch, which comes after the kick (ADR-030, ADR-049).

## What each provider gives

| Readings | SkillCorner | DFL | Gradient Sports | StatsBomb |
|---|---|---|---|---|
| Matches / corners | 16 / 155 | 7 / 57 | 10 / 87 | 22 / 202 |
| Place of the keeper at the kick | 71 | 57 | 42 | 122 |
| Place at the first touch | 120 | 57 | 42 | 0 |
| Both moments | 62 | 57 | 31 | 0 |
| Corners with a detected fraction / at least one half | 153 / 107 | 57 / 57 | 79 / 53 | 0 |

A StatsBomb event has one picture, so it gives the reading at the kick alone. It has no upper bound, because a picture
does not say whom it leaves out.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Read the estimated places too | a reading on more corners | the reader measures the estimate of the provider, and its error is not known | a value that looks measured and is not |
| B. One frame at each moment | simple | 65 readings in place of 71 at a detected kick | fewer readings; on the 65 corners that both read, the depth differs by a median of 0.01 m |
| C. Find the keeper by the place nearest to the goal | a reading where the roster mark is wrong | a defender on the line reads as the keeper | the error would have no mark |
| D. One count of near attackers | one column less | a hidden attacker reads as "nobody near" | the two bounds say what the camera left open |
| E. Two moments, seen places alone, a source value for each (chosen) | each number says what it rests on | missing readings on a broadcast provider | — |

## Consequences

### Positive

- A user can say where a keeper stood at each corner, and on how much camera view the number rests.
- A missing value has a reason that a program can read.

### Negative

- On SkillCorner fewer than half of the corners have a reading at both moments (62 of 155).
- On SkillCorner the first touch is the start of the first possession and not the first contact with the ball. So its
  distances do not compare with those of DFL and Gradient Sports.
- The lateral place needs the side of the corner. It is missing where no kick is seen: on 33 of the 120 SkillCorner
  readings at the first touch, and on 16 with the estimated kicks of ADR-146.

### Neutral

- The depth on Gradient Sports is not valid at 27.5 m and beyond (ADR-083); the source says `keeper_clamped`.
- The frame rate is one number for each match. Two rates inside one match are not supported.
- 8 Gradient Sports corners of the sample lie in extra time in which the provider gives the two team lists swapped. The
  format keeps those positions with no certain player (ADR-142), so the source is `no_tracking`.

## What it does not measure

The quality of a position, a deterrence, or the skill to claim a cross. No validity gate ran on these columns.

## Amendment (2026-12-25): a validity check of the keeper columns

"No validity gate ran on these columns" is the state of 4.162.0. `scripts/validate_corner_gk.py` now asks four questions for
each provider alone. The memo with each word, each count and the limits is `docs/research/corner_gk_construct_validity/`.

**On SkillCorner the depth at the kick (`gk_setup_depth_m`) separates the keepers of one team in one season.** This is the
main claim, named before the run.

| Reading | One way | Inside one season of the team | Another season |
|---|---|---|---|
| All readings, the main one | **shown** (ICC 0.127, chance limit 0.009; p < 0.001; 68) | **shown** (ICC 0.008, chance limit -0.010; p = 0.002; 33) | **shown** (rank correlation 0.54; p = 0.004; 22) |
| Without the marks | **shown** (ICC 0.262, chance limit 0.011; p < 0.001; 66) | **shown** (ICC 0.019, chance limit -0.012; p < 0.001; 33) | **shown** (rank correlation 0.67; p < 0.001; 22) |
| Without the Premier League 2024/25 | **shown** (ICC 0.168, chance limit 0.018; p < 0.001; 56) | **shown**† (ICC -0.001, chance limit -0.005; p = 0.039; 15) | too few (2) |

The last number in each cell is the count of keepers. The chance limit is the 95th percentile of 1,000 orders of whole matches.
Compare an ICC with its own chance limit alone. The mark † says that the p lies near its limit (0.04), so another set of orders
could give the other word. One way, the difference can be one of the teams alone. "Too few" is fewer than 5 keepers. The third
reading is no reading on unseen matches.

> The start depth of the keeper is the main claim because of an earlier analysis of the owner on one league season. 369 of the 895 SkillCorner matches of the memo are of that season. The analysis also read a part of the next season, by team, and 267 of the matches are of that one. So the answer of the memo on the difference between keepers, and on the same keeper in another season, is a repeat in part.

It shows a difference between keepers. It does not show that the keeper is its cause, and not that one depth is better. It
measures no size of the difference inside one season.

## Related

- **ADRs:** ADR-146 (the corner table, the first touch, the estimated kick), ADR-109 (`detected_mask`), ADR-110 (raw
  primitives), ADR-028 (the direction from the frames), ADR-141 (a missing period or time), ADR-083, ADR-042.
- **Context:** `docs/context/corners.md`.

## Amendment (2026-12-27): a keeper whom too few frames show has a place, with a mark

A seen place goes first: enough frames that show the keeper give the median over them, as before. Too few of them give the
median over all frames with a place, and `gk_setup_reads_estimate` or `gk_touch_reads_estimate` is true. No reading of
4.164.0 changes. `gk_detected_fraction` does not change. A change or a displacement rests on an estimate where one of the
two marks is true.
On the standing sample 37 of 87 corners of Gradient Sports and 89 of 275 of SkillCorner get a place at the kick, and 8 and 41
at the first touch.

The validity check of the amendment of 2026-12-25 read seen keepers alone, and so does its script.

## Amendment (2026-12-29): the second run of the validity check

The check ran again on new data sets, made with the code of ADR-154. The first `corners` set was of 4.161.0, so the two runs
differ by each change of the library since then, and not by ADR-154 alone. The questions, the matches and the limits are
those of the first run, and its result was known. The amendment of 2026-12-25 has the numbers of the first run.

**On SkillCorner the depth at the kick still separates the keepers of one team in one season, with all readings, the main
one** (p = 0.003), and without the marked places (p < 0.001). **Without the Premier League 2024/25 this is not shown:** p = 0.078
on 15 keepers, and the first run had p = 0.039.
That is the season of the owner's earlier analysis, so the memo does not show the claim
outside it.

SkillCorner has 199 more depths at the kick, and no old depth has another value. **Each of the 199 is at a kick that only the
provider's estimate of the ball shows.** The action rows have these kicks since 4.164.0 (ADR-146, the amendment of
2026-12-26), so ADR-154 is not the reason. How exact they are is not measured on SkillCorner. Four more words of other
SkillCorner columns changed. The memo has both runs side by side, with the readings of each column.
