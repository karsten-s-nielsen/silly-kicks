# The bridge on held matches: 4.157.0 against the typed tables

`silly_kicks.bridge.to_frames` (ADR-145) replaces the frame converters of DFL, SkillCorner and Gradient Sports. This
folder has the comparison of the two: each row of the frames, and what each function gives on them, for the 47 matches
of the standing sample (10 Gradient Sports, 7 DFL, 30 SkillCorner) and SkillCorner 1666921.

The numbers come from a run on a clean checkout of commit 656f3144, against a fresh extraction of the tag v4.157.0.
`docs/superpowers/specs/2026-12-15-bridge-frames-half-design.md` lists the changed columns with their counts and causes.
The run writes one JSON file of counts for each match. These files are not in the repository: the scripts of this folder
make them again from the raw files ("Make it again").

## Result

1. **Each row that both sides have is equal**, apart from the named rules of the bridge. No link of an action to a
   frame moves.
2. **Each difference has a known cause.** With the five truth changes below taken out of the new frames, and with the
   old order of the rows, each function gives the result that it gives on the frames of 4.157.0, apart from what the
   rules of the bridge write in another form (see "The pass mark").
3. **A stored load gives the frames of a new conversion**, value for value.

| Match | Actions | Rows that both sides have | New ball rows with no position | New rows of an absent player | Rows that only 4.157.0 has | Links that change | Feature columns that change | Corners / that change | Other functions that change | With the causes taken out | Store |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gradientsports 10504 | 1,379 | 4,131,133 | 55,330 | 0 | 0 | 0 | not run | 8 / 0 | 0 of 1 | equal | equal |
| gradientsports 10506 | 1,842 | 5,296,217 | 62,713 | 0 | 778 | 0 | 34 | 13 / 0 | 6 of 10 | equal | equal |
| gradientsports 10513 | 1,262 | 4,285,053 | 71,432 | 39,572 | 0 | 0 | 87 | 7 / 1 | 33 of 42 | equal | equal |
| gradientsports 10517 | 1,802 | 5,745,624 | 101,684 | 0 | 630 | 0 | 34 | 11 / 1 | 20 of 42 | equal | equal |
| gradientsports 3815 | 1,432 | 4,263,732 | 58,768 | 0 | 0 | 0 | 29 | 8 / 1 | 5 of 10 | equal | equal |
| gradientsports 3823 | 1,357 | 4,085,133 | 51,610 | 0 | 0 | 0 | not run | 8 / 2 | 0 of 1 | equal | equal |
| gradientsports 3831 | 1,353 | 3,931,316 | 38,126 | 0 | 0 | 0 | not run | 10 / 4 | 0 of 1 | equal | equal |
| gradientsports 3838 | 1,413 | 4,124,543 | 54,897 | 0 | 0 | 0 | not run | 7 / 1 | 0 of 1 | equal | equal |
| gradientsports 3846 | 1,256 | 4,031,754 | 63,215 | 0 | 0 | 0 | not run | 7 / 1 | 0 of 1 | equal | equal |
| gradientsports 3853 | 1,289 | 4,036,101 | 58,623 | 0 | 0 | 0 | not run | 8 / 0 | 0 of 1 | equal | equal |
| idsse DFL-MAT-J03WMX | 1,376 | 3,357,241 | 0 | 148 | 0 | 0 | 2 | 10 / 0 | 22 of 42 | equal | equal |
| idsse DFL-MAT-J03WN1 | 1,077 | 3,124,958 | 0 | 405 | 0 | 0 | 2 | 7 / 0 | 6 of 10 | equal | equal |
| idsse DFL-MAT-J03WOH | 1,141 | 3,155,922 | 0 | 1,853 | 0 | 0 | not run | 6 / 0 | 1 of 2 | equal | equal |
| idsse DFL-MAT-J03WOY | 1,196 | 3,278,328 | 0 | 1,021 | 0 | 0 | not run | 2 / 0 | 1 of 2 | equal | equal |
| idsse DFL-MAT-J03WPY | 1,264 | 3,362,853 | 0 | 1,461 | 0 | 0 | not run | 11 / 0 | 1 of 2 | equal | equal |
| idsse DFL-MAT-J03WQQ | 1,298 | 3,220,946 | 0 | 1,222 | 0 | 0 | not run | 15 / 0 | 1 of 2 | equal | equal |
| idsse DFL-MAT-J03WR9 | 1,229 | 3,376,630 | 0 | 97 | 0 | 0 | not run | 6 / 0 | 1 of 2 | equal | equal |
| skillcorner 1242274 | 1,585 | 1,030,193 | 14,760 | 0 | 0 | 0 | 11 | 6 / 1 | 19 of 41 | equal | equal |
| skillcorner 1534700 | 1,678 | 1,026,214 | 12,653 | 0 | 0 | 0 | not run | 4 / 0 | 0 of 1 | equal | equal |
| skillcorner 1666921 | 1,522 | 977,477 | 17,673 | 0 | 0 | 0 | 11 | 1 / 0 | 4 of 9 | equal | equal |
| skillcorner 1681564 | 1,184 | 803,758 | 26,696 | 0 | 0 | 0 | not run | 5 / 1 | 0 of 1 | equal | equal |
| skillcorner 1738618 | 1,671 | 1,025,340 | 14,822 | 0 | 0 | 0 | not run | 2 / 0 | 0 of 1 | equal | equal |
| skillcorner 1800191 | 1,631 | 973,084 | 20,564 | 0 | 0 | 0 | not run | 1 / 0 | 0 of 1 | equal | equal |
| skillcorner 1846874 | 1,470 | 1,052,158 | 11,575 | 0 | 0 | 0 | not run | 5 / 1 | 0 of 1 | equal | equal |
| skillcorner 1889313 | 1,567 | 981,387 | 15,852 | 0 | 0 | 0 | not run | 6 / 0 | 0 of 1 | equal | equal |
| skillcorner 1913641 | 1,561 | 999,258 | 17,095 | 0 | 0 | 0 | not run | 1 / 0 | 0 of 1 | equal | equal |
| skillcorner 1939712 | 1,403 | 894,493 | 20,320 | 0 | 0 | 0 | not run | 7 / 1 | 0 of 1 | equal | equal |
| skillcorner 1969492 | 1,611 | 974,740 | 16,331 | 10 | 0 | 0 | 57 | 2 / 0 | 30 of 41 | equal | equal |
| skillcorner 1997066 | 1,546 | 999,718 | 17,275 | 0 | 0 | 0 | not run | 3 / 0 | 0 of 1 | equal | equal |
| skillcorner 2004172 | 1,375 | 891,595 | 19,186 | 0 | 0 | 0 | not run | 6 / 2 | 0 of 1 | equal | equal |
| skillcorner 2007191 | 2,309 | 1,439,685 | 14,369 | 0 | 0 | 0 | not run | 8 / 1 | 0 of 1 | equal | equal |
| skillcorner 2010323 | 1,422 | 1,011,609 | 13,838 | 0 | 0 | 0 | not run | 1 / 0 | 0 of 1 | equal | equal |
| skillcorner 2012598 | 1,449 | 951,142 | 18,367 | 0 | 0 | 0 | not run | 4 / 1 | 0 of 1 | equal | equal |
| skillcorner 2016514 | 1,571 | 921,403 | 18,950 | 0 | 0 | 0 | not run | 8 / 0 | 0 of 1 | equal | equal |
| skillcorner 2027016 | 1,270 | 991,806 | 13,519 | 0 | 0 | 0 | not run | 4 / 0 | 0 of 1 | equal | equal |
| skillcorner 2030627 | 1,341 | 883,062 | 22,277 | 0 | 0 | 0 | not run | 3 / 0 | 0 of 1 | equal | equal |
| skillcorner 2032217 | 1,546 | 1,025,409 | 14,988 | 0 | 0 | 0 | not run | 1 / 0 | 0 of 1 | equal | equal |
| skillcorner 2034619 | 1,670 | 1,050,778 | 15,315 | 0 | 0 | 0 | not run | 3 / 1 | 0 of 1 | equal | equal |
| skillcorner 2037363 | 1,553 | 1,023,339 | 13,869 | 0 | 0 | 0 | not run | 1 / 1 | 0 of 1 | equal | equal |
| skillcorner 2040051 | 1,433 | 893,835 | 17,473 | 0 | 0 | 0 | not run | 5 / 1 | 0 of 1 | equal | equal |
| skillcorner 2044494 | 1,488 | 913,307 | 18,042 | 0 | 0 | 0 | not run | 2 / 0 | 0 of 1 | equal | equal |
| skillcorner 2046068 | 1,308 | 837,085 | 23,816 | 0 | 0 | 0 | not run | 1 / 0 | 0 of 1 | equal | equal |
| skillcorner 2047397 | 1,361 | 1,064,969 | 13,399 | 0 | 0 | 0 | not run | 4 / 1 | 0 of 1 | equal | equal |
| skillcorner 2048681 | 1,583 | 985,090 | 16,901 | 0 | 0 | 0 | not run | 3 / 0 | 0 of 1 | equal | equal |
| skillcorner 2049384 | 1,530 | 970,186 | 17,649 | 0 | 0 | 0 | not run | 0 / 0 | 0 of 1 | equal | equal |
| skillcorner 2050968 | 1,621 | 997,303 | 14,490 | 0 | 0 | 0 | not run | 4 / 1 | 0 of 1 | equal | equal |
| skillcorner 2052201 | 1,635 | 957,881 | 21,754 | 0 | 0 | 0 | not run | 4 / 0 | 0 of 1 | equal | equal |
| skillcorner 2054731 | 1,651 | 968,622 | 19,817 | 0 | 0 | 0 | 11 | 1 / 0 | 4 of 9 | equal | equal |

How to read the table:

- *New ball rows with no position*: the file has the frame and gives the ball no position. 4.157.0 had no row there.
- *New rows of an absent player*: the player is on the pitch by the codes of the file, and the frame does not show the
  player.
- *Rows that only 4.157.0 has*: rows with no position in the repaired extra time of two Gradient Sports matches, which the
  typed tables do not have.
- *Feature columns that change*: of 164 columns (161 on SkillCorner), the ones with at least one other value. "not run": the features
  ran on ten matches that hold each known class.
- *Corners / that change*: corners of the match, and the ones with another first contact, target time or run vector.
  Both sides take the corners from the actions, so the column compares one rule on two sets of frames. On SkillCorner
  that is not the table of the two corner scripts: see "The corners of SkillCorner".
- *Other functions that change*: functions whose table or report differs in any column. A function that gives the
  frames back counts here for its label columns alone.
- *With the causes taken out*: "equal" is the pass mark of the check. "The pass mark" says what it leaves out.

## The five truth changes

| | What 4.157.0 did | What the file says |
|---|---|---|
| T1 | SkillCorner: a frame that shows nobody had no row | The frame is there, so it has a ball row with no position |
| T2 | Gradient Sports: a frame whose ball has no position had no ball row | The same |
| T3 | A player on the pitch whom the frame does not show had no row | The player has a row with no position |
| T4 | The extra time of Gradient Sports 10506 and 10517 had no direction and no ball position, because the player lists stand under the wrong teams | The event records give the direction, and the ball has its position |
| T5 | The DFL speed was in km/h | The same speed, in metres per second |

**The order of the rows is no truth change, but a result can read it.** 4.157.0 had the SkillCorner rows of a period one
player after the other. The bridge has the rows of each provider by period and frame. Inside a frame the order is the
old one. One result of the check moves by the order alone: the fit of the frame number against the time in
`link_actions_to_frames_elastic`, on SkillCorner 1969492. The number of candidate frames of 6 of 1,611 actions changes
by 1, and the time offset of 536 actions by less than 4e-11 s. These two numbers are the order alone. They come from a
run of their own. The result of the match has the order and T1 together: the same 6 actions, and 1,164 time
offsets that move by at most 1.7e-11 s. No link moves.

Fifteen repairs in the calculations change results also on frames that did not change (ADR-145, CHANGELOG). The part `edits` of a
result has them apart. The last one, in `build_ghost_frames`, has a second case: a team in possession and two or more
other teams on the pitch. 0 of the 1,392,486 frames of the ten matches with features have it, so no number here shows it.

## The pass mark

It compares the repaired library on the old frames with the same library on the new frames, with the five truth changes
taken out and with the old order of the SkillCorner rows. It leaves out what the rules of the bridge write in another
form, also on a row that did not change:

- the columns `ball_state`, `visibility`, `z`, `is_goalkeeper_source`, `speed` and `speed_source`;
- the two diagnoses that count such values (`validate_velocity_regime` and the coordinate check);
- the rows with no position that the typed tables do not have;
- the count `n_ball_state_unknown` in a report.

Nine matches have such a difference beside an "equal" in the table. The head of `compare.py` names the four comparisons.

## The corners of SkillCorner

The files of SkillCorner have no corner event. Up to 4.157.0 a corner was an action: the first possession after the
corner, with the end of that possession as its time. `identify_corners` now also takes the events table and the frames.
Each restart marker of a corner is then one corner, and the kick is read from the ball (ADR-145). On the 30 matches:

| | From the actions | From the markers |
|---|---:|---:|
| Corners | 105 | 275 |
| with a time of the kick, a side and a window | 105, at a late time | 118 |
| direct / short | 63 / 42 | 254 / 21 |
| with a first contact | 104 | 115 |
| with a run vector | 63 | 113 |
| with counts of shots and goals | 105 | 118 |
| with a shot / goals | 19 / 1 | 25 / 7 |
| corners / player rows for a fit | 63 / 693 | 113 / 1,243 |

- **The old time is late on each corner where both are known**: 45 corners, by 1.1 to 10.3 s, median 4.0 s. A window of
  some seconds from that time starts after the kick.
- **The old side is the other one on 14 of these 45.**
- **157 corners have no time.** The detected ball frames do not show the kick. They have no side and no window, and
  their counts are missing and not 0.
- **A found kick can be wrong.** Gradient Sports gives the time of each corner in its events. On ten matches
  that had no part in the choice of the limits the rule finds 40 of 100 kicks: 27 within 0.5 s, 36 within 1 s, median
  -0.18 s, worst -4.04 s. On the ten matches where the limits were chosen it finds 31 of 87: 27 within 0.5 s, 30
  within 1 s, median -0.23 s, worst -2.34 s. So the time is a little early; nothing corrects it. How good
  the time is on SkillCorner is not measured: it gives no coded time, and there the rule reads detected ball frames
  only. In that condition Gradient Sports gives 6 kicks on 20 matches, 5 of them within 0.5 s. That is too few to say it.
- **The known failure:** the ball stops again 3.5 to 6 m from the flag and is kicked from there. The rule then gives the
  time at which the ball left the flag (3 of the 40 kicks of the ten others, by 1.0 to 4.0 s).
- **Two of the 118 kicks are not clear** in the ball track: 2037363, event 8_32, where the ball leaves the flag and the
  track then goes out of the field; and 1242274, event 8_274, where the ball goes 9 m and lies still for 3 s.

`skillcorner_corners.json` has the counts of each match.

## The time of a load

The whole load of one match (actions, frames, preprocess step), alone on the machine, in seconds:

| Match | First load: the raw file is converted | From the store, read from the disk | From the store, already in memory | Of these the count of the keepers |
|---|---:|---:|---:|---:|
| DFL J03WMX (3,357,389 rows) | 59.1 | 26.2 | 25.8 | 1.3 |
| Gradient Sports 10513 (4,396,057 rows) | 85.5 | 34.2 | 34.3 | 1.1 |
| SkillCorner 1242274 (1,044,953 rows) | 15.9 | 10.8 | 10.7 | 0.4 |

## Make it again

```bash
python -I -B run.py <checkout of v4.157.0> <checkout with the bridge> <raw files> <work folder> <out folder> [match ...]
python -I -B table.py <out folder>
python -I -B corners.py <checkout with the bridge> <raw files> skillcorner_corners.json
```

Give `run.py` (its second checkout) and `corners.py` a checkout of the tag v4.158.0: ADR-146 moved the rule of the kick
into the SkillCorner converter, and the corner fit is now `scripts/train_corner_routines.py` (ADR-128).

Each JSON file has the commit of the checkout with the bridge (`run_commit`). The 48 matches take about 100 minutes on a
machine with 119 GB of memory, eight matches side by side.

The raw files lie as the pining loader caches them, `<provider>/<match>/`. The check needs about 5 GB of memory for a
SkillCorner match and 15 GB for a Gradient Sports match. `run.py` starts the stages: `frames.py` (the frames of each side), `results.py` (the functions),
`store.py` (the stored load) and `compare.py` (the counts).
