# ADR-146: A row for each restart, a mark on its time, and the owner of a 360 picture

| Field | Value |
|---|---|
| **Date** | 2026-12-17 |
| **Status** | Accepted |
| **Deciders** | Per point. The throw-in rule, no run from StatsBomb, the coded corner time of Gradient Sports, the seen labels of the ghost outfield, the height source of the Gradient Sports ball, the end of `shape_snapshots`, one dribble rule for each provider, each SkillCorner goal as a row before the new fits, and the match file as the source of the own goals and the scorers: Karsten Nielsen (owner), 2026-12-16 and 2026-12-17. The models: both large xCross models in the wheel without the two-arm test, the released sweepers stay, the new outfield pair with its loss on Sportec, the new corner pair, and the two large xShot models on the Hub retired: Karsten Nielsen (owner), 2026-12-17. The form of the rows, of the mark and of the links, and the bundled xShot pair with its loss of Brier skill on Sportec (2026-12-17): rulings of the supervisor; the owner was told on 2026-12-17, and the commit question named the loss. Supervisor; reviewers A and B |
| **Amends** | ADR-145 points 1, 7 and 12; ADR-141; ADR-125; ADR-109 and ADR-069 (the list of detection-aware providers); ADR-140 (the retention trainer); ADR-044, ADR-070 and ADR-071 (the names and the place of the xCross models, and the two names of the retired xShot models); ADR-038 and ADR-132 point 4 (an exception for the two bundled xCross models); ADR-062 (`shape_snapshots`); ADR-091 (the default of `frame_convention`) |

## Context

ADR-145 moved the tracking frames of three providers to the typed tables. The actions did not move. Four faults stayed,
and each one gave a value that looks measured and is not.

1. **SkillCorner has no event for a restart.** The converter gave the type of the restart to the first possession after
   it. So a corner had the time, the place and the player of the receiver. On 30 matches 1,729 such rows stood for
   2,462 restarts.
2. **A StatsBomb 360 record can show the picture of another event.** Events of one moment share one picture, and the
   provider turned it for one of them. The library read each record as if it were turned for its own event. On 263
   matches 46,838 of 814,454 records (5.8%) show the direction of the other team.
3. **Gradient Sports says for each position if it is seen or estimated, and no gate read it.** On 64 matches 10.0% of the
   keeper positions are seen.
4. **Two times were compared in floating point.** A window lost or gained a frame at its edge by the last bit.

## Decision

### The restarts of SkillCorner

1. **Each restart is a row of its own**, for the team that the marker names: corner, free kick, goal kick, throw-in and
   penalty. It has no player, because the files do not name the taker. The first possession after it keeps its own type.
2. **The SkillCorner actions come from the typed tables**: `silly_kicks.bridge.to_actions(tables, frames)`. The
   converter stays the one place with the vocabulary of the events. The move alone changes no value.
3. **Each action says where its time comes from**, in the column `time_source`:

   | Value | Meaning |
   |---|---|
   | `event` | the event of the provider |
   | `derived` | a dribble between two rows |
   | `kick` | a restart whose kick the ball shows |
   | `reception` | a restart whose kick is not seen; the time is a limit, the first touch less 0.02 s |
   | missing | a restart with no possession of its own after it, or a goal that no possession shows; it has no time |

   `silly_kicks._missing.measured_times(actions)` is the one reader of the mark. It gives a missing value at a limit.
   A restart with no time has only a place in the order: after the possession before it, and before the other restart
   of its gap, also when the ball shows the kick of that one. Each function that gives the actions
   back in the order of their times keeps the row at that place (`_chronological_order`). The possessions of the other
   rows are those of a table without it. **A goal can be such a row:** on 895 matches 334 of 2,668 goals are. A score by
   time (the ghost models, xCross, the causal census, the fit of the win-probability model) counts it from the next row
   of its period that has a time, and from the last one before it when none follows (`spadl._goals.score_times`). That
   value goes into no column. `tests/spadl/test_goal_with_no_time.py` holds one answer for each function that reads the
   goal rule.
   A lookback over the actions (`add_gk_role`, `add_pre_shot_gk_context`) counts a restart with a time and leaves out
   one with no time, because that one is not the previous action of another row (ADR-141, part 2).
   A reader that needs the moment of the kick uses it: the linker, the VAEP time and speed, the corner table, the
   off-ball runs, the slice around an event, the place of a goal kick, and the start of a contact window. A reader that
   asks only for an order or for "soon after a restart" keeps the limit. A table with no such column has measured times.
   **Each goal of the result is a row.** The files show a goal in one of three ways: `goal_for` after the shot, a goal
   marker on a possession beside the gap, or a rise of the score alone. A penalty or a free kick with no possession of
   its own is a goal when the marker after it names its team, and that free kick is a `shot_freekick`. A penalty whose
   marker also stands on the possession after it did not score, because the ball stayed in play: a goal of that
   possession is a rebound, and it counts one time. One of the 38 such penalties did score: the possession after it is
   the kick-off of the other team, and the score has risen. Each other goal, in the order of the match and up to the
   result of the match file, is the shot of its team beside the gap. With no such shot it is a row of its own, with no
   place and no time, because the files give none: a `shot`, or a `bad_touch` with the result `owngoal`. It stands
   before a restart of its gap that has a possession of its own, because that restart was taken after the goal (8
   goals). It stands after a restart with none (30 goals), because that one can have led to it, and the files say no
   more. Four goals have one restart of each kind in their gap.
   **The match file says who scored.** A shot is the goal only when its player has a goal left there. So an own goal
   that the files mark on a shot of the other team is an own goal here, and that shot is none. Where the other team has
   no own goal, a shot that the files mark stays the goal. A goal row with no player, also a penalty, takes the one
   player of its team who has a goal left. With two such players it stays empty. With none it is the own goal that the
   other team has left. The rule needs the goal count of each player, which each of the 895 files has.
   On 895 matches the rows show 2,668 of 2,668 goals, where 2,518 were shown, and the right result in all 895, where
   759 had it. 125 rows are goals with no place and no time. On 108 matches the score by time is wrong at 5 of
   115,618 possessions. It was wrong at 9,871 before, and at 5,722 with the new reading of a goal with no time alone.
   **The limits:** 1 of 92 own goals still counts as a goal of the other team, one goal stands with another player of
   its team, and 26 goals name no scorer (6 of them own goals). An own goal from a free kick (4 goals) or a
   penalty (none) replaces the row of that kick.
   A reader takes such a row as follows. The VAEP labels, the score and the counts for a team see the goal. The row has
   no VAEP value, no possession number, no zone of the xT grid and no xG, and it names no keeper.
   `add_restart_coordinates` gives an action with no time no end from the next action, which is the kick-off here. The
   row counts for its player when it has one. The other rows keep their possessions.
   A match file with no result adds no goal, and nothing warns. None of the 895 files is one.
4. **The ball gives the time of the kick, and only where a rule passed a test.** The tests and their limits were written
   before the run, on matches that had no part in the choice of a rule.

   | Restart | Rule | Result |
   |---|---|---|
   | Corner | the rest at the flag and the release (ADR-145 point 12); then the flight | built |
   | Free kick | the rest and the release at the place of the restart | built |
   | Throw-in | the ball crosses the touchline into the pitch | built by a decision of the owner, see below |
   | Goal kick, penalty | the rest and the release | not built: each failed |
   | Corner, a second stop near the flag | the later rest | not built: it failed |

   - *The flight.* The first three detected ball frames in a row that go straight away from a flag are the flight. The
     kick is where their line comes back to the corner arc. The method comes from the maintainer's exploratory corner
     study of 2026-11. On 30 matches the corners with a kick go from 118 to 205 of 275.
   - *The throw-in.* The rule met both limits on accuracy: 80.7% of its times are within 1 s and 0.3% are wrong by more
     than 5 s. It missed the limit on the number: it finds 11%, and the limit was 20%. The limit was fixed before the
     run. The owner chose to build it.
   - *The three rules that are not built.* One run judged each of them, on 32 Gradient Sports matches with the holes of
     the SkillCorner track (sha256 of the result
     `de351042132a8c17d220007842c4ca83cd281db2c9de40e10812f6f674e1134d`). A new try needs a new idea and other matches.
     - Goal kick: 69.4% of the times are within 1 s (54.9 to 82.6), and the limit was 80%. It finds 21 of 486, and the
       limit was 50.
     - Penalty: it finds 2 of 21, and the limit was 10.
     - The second stop of a corner: of 10 such corners on 25 matches 2 are right, and the limit was 5. One kick that was
       right before gets worse. So a known failure of the corner rule stays: the ball stops a second time 3.5 to 6 m from
       the flag and is kicked from there, on 3 of 40 kicks on ten Gradient Sports matches.
   - *The numbers before.* An earlier note gave 84% within 1 s for the throw-in rule. That number reads the estimated ball too.
     With the seen ball alone, Gradient Sports shows 2% of its throw-ins, so it cannot say how good the rule is on
     SkillCorner.
5. **The side of a corner comes from the ball that shows the kick, and from nothing else.** Where no kick is seen, the row
   has the x of the goal line and no y. The side of the possession before is wrong on about one corner in seven, and a
   wrong side mirrors each run.
6. **No dribble leads to a restart, in one shared rule for each provider.** The ball is out of play then. Seven DFL
   matches go from 575 to 569 dribbles, 20 open StatsBomb matches from 16,256 to 16,217, and the atomic rows of four
   Gradient Sports matches from 525 to 513. Opta, Wyscout, Metrica and kloppy use the same step and were not measured.

### The corners

7. **The corner table reads the rows.** `identify_corners` loses `events=`, `frames=` and `params=`. A corner with no
   seen kick has no time, no side and no window. It has `kicker_player_id`, which is missing on SkillCorner.
8. **The window starts at the kick and ends at the first contact of another player.**

   | Provider | Start | End |
   |---|---|---|
   | DFL | the kick from the ball, at most 5 s from the event; otherwise the event | the first contact that is not the kicker's |
   | Gradient Sports | the event, with its coded time | the first contact that is not the kicker's |
   | SkillCorner | the kick | the fixed cap of 2 s, with no winner |
   | StatsBomb 360 | the picture of the kick | of the later pictures, the nearest to the cap, at most 1 s from it; otherwise none |

   A ball frame with no position between the kick and the contact makes the first contact unknown: a nearer contact can
   lie in the gap. On SkillCorner the best rule for the winner was right on 56 corners and wrong on 55, so there is none.
   The limit of 3 m from the flag, which a note asked for, changes no first contact on 144 corners and is not built.
9. **A StatsBomb corner has no run vector.** A 360 record names no player, so a run needs a pairing of two pictures. The
   best pairing that we found kept 84.4% of the run vector on a final test, and the limit was 90%. The places of these
   corners still feed the zones. The routines learn from tracked corners only.

### The pictures of StatsBomb 360

10. **The actor says whose picture a record is.** The actor stands at the place of one event, and that event owns the
    picture. `silly_kicks.providers.statsbomb.parse.picture_teams` holds the rule, and the typed reader uses it:
    - the actor is within 2 units of the place of the record's own event: the record is as that event's team sees it;
    - otherwise the first event of the moment that owns an equal picture and is of the other team gives the direction,
      and the marks of the players say whose marks they are;
    - otherwise the direction is not known. The record goes to `left_out` with the reason `direction_not_known`.
      Nothing is guessed.

    The rule reads no keeper mark, so the keepers judge it: after it, more than 99% of the keepers who are more than
    20 m from the halfway line stand at their own end, in each group.
11. **StatsBomb frames come from the bridge, in the direction of the match.** `to_frames` gives one frame for each event
    with a record. The frames carry `original_event_id` and `is_actor`, and `link_actions_to_frames` joins by that id
    where both tables have it: an action gets the picture of its own event, or none. Actions with no such column are
    refused by name.
    `silly_kicks.bridge.to_visible_area` gives the seen area of each action, with the acting team to the right.
12. **A table says its direction, and a reader refuses the wrong one.** `compute_territorial_defense` and
    `ReconstructedOptionSet` take `match_ltr` as their default. A table whose labels contradict the argument is refused
    with the name of the right one (`silly_kicks._frame_convention`).
13. **`shape_snapshots` goes**, with `JoinReport`, `ACTING_TEAM_ID` and `OPPONENT_TEAM_ID`. It has the fault of point 10
    and cannot repair it, because it reads no events.
14. **Each place gets the correction of its own events.** The converter gave the places of all events the correction of
    the shots, and the loader read the versions at the wrong level of the match file. No stored value of a match with
    one version for both moves by the first fault. The second moved each place of the loader by 0.39 m in x and 0.38 m
    in y.

### The detection flag of Gradient Sports

15. **Gradient Sports is a detection-aware provider**, as SkillCorner is. The keeper features and the player series of
    coordination leave out a position that is not seen. The other readers of outfield positions do not change.
16. **A row with no flag and no position is a player whom nobody saw.** `detected_mask` takes the positions (`x`), and the
    refusal of a lost flag looks only at rows that have one. Before this, a match with empty periods stopped the call.
17. **An estimated place is an input of the ghost outfield, and never a label.** The fit leaves out the row of a player
    who is not seen. The serve does not read the flag, because the flag changes none of its values.
18. **The height of the Gradient Sports ball says `estimated`.** Of 2,505 contacts in the air 2 have a seen ball.

### The times

19. **Each comparison of two times reads whole microseconds** (`silly_kicks._missing.whole_micros`). The switch of
    ADR-145 point 7 for the SkillCorner time goes. The form of the stored frames has a new name, `typed-2`.

### The fits

20. **Each fit takes its list of matches as a file with a hash**, and the driver refuses a match that is not in it. The
    trainers read the list of their data set in `scripts/hf_jobs/datasets.lock.json`. The two corner drivers read
    `--match-ids-json` and write its sha256 into `metrics.json`; a provider that the list does not name stops the run.
21. **The rows of the keeper retention model come from the library's own actions and frames.** Its trainer reads a data
    set as the other trainers do, and it has a scorer.

22. **16 fits ran from one commit (`e3216c15`), each with its gates and limits written before the run.** 13 passed, and 3
    stopped at one gate each. A fit that stops gets no other settings and no second run, and its model does not replace
    a released one. Held-out numbers, Brier skill against the base rate of the provider:

    | Model | Matches | All | Sportec | SkillCorner | Result |
    |---|---:|---:|---:|---:|---|
    | xShot `public`, with speed | 17 | +0.074 | +0.033 | +0.113 | passes |
    | xShot `public`, positions only | 17 | +0.072 | +0.033 | +0.108 | passes |
    | xShot `sc_extended`, with speed | 115 | +0.180 | -0.086 | +0.202 | stops: `provider_brier_skill_gt_0` |
    | xShot `sc_extended`, positions only | 115 | +0.165 | -0.068 | +0.184 | stops: `provider_brier_skill_gt_0` |
    | xCross `public`, with speed | 17 | +0.012 | +0.004 | +0.022 | stops: `brier_gain_lb95_gt_0` (-0.00004) |
    | xCross `public`, positions only | 17 | +0.014 | +0.009 | +0.022 | passes |
    | xCross `sc_extended`, with speed | 115 | +0.043 | +0.008 | +0.047 | passes |
    | xCross `sc_extended`, positions only | 115 | +0.041 | +0.012 | +0.044 | passes |

    The five goalkeeper fits, the two outfield fits (179 matches each) and the keeper retention (108 matches) pass.
23. **Each new model is also compared with the released one on the rows of the new fit.** The limits were fixed before the
    fits: the goalkeeper at most 0.05 m worse, the outfield 0.10 m, PR-AUC and the calibration error 0.01. By
    that number all 13 are better than the released model. Both models learned from those matches, so this finds a broken
    model and proves no skill.

    | Model | Released | New |
    |---|---:|---:|
    | Goalkeeper, mean distance | 1.22 m | 1.13 m |
    | Goalkeeper, positions only | 1.27 m | 1.17 m |
    | Sweeper | 1.24 m | 1.14 m |
    | Sweeper, positions only | 1.27 m | 1.19 m |
    | Outfield | 5.83 m | 5.62 m |
    | Outfield, positions only | 5.89 m | 5.68 m |
    | Keeper retention, calibration error | 0.052 | 0.015 |

    What the fits do not show as better:

    - **The held-out error of the goalkeeper models is higher than in their last record** (1.31 m against 1.13 m), because
      other rows count: 328,712 frames with a seen keeper against 1,039,502 frames with estimated ones too. Sportec shows
      all its players, so its rows follow one rule in both fits. There the held-out error goes from 1.67 m to 1.75 m, and
      for the outfield from 6.33 m to 6.56 m. The test below shows how much of it is the price of the rows: all of it for
      the outfield, and 0.065 m of 0.084 m for the goalkeeper.
    - **Above 30 m from the goal the held-out error of both sweepers rises**, from 1.99 m to 2.44 m, and to 2.46 m with
      positions only. 95% of these 9,280 rows come from the 7 Sportec matches. On the same rows, in sample, the new models
      are not worse there: 1.53 m to 1.43 m, and 1.45 m to 1.43 m.
    - **So the library and the Hub keep the two released sweepers** (fit of 4.150.0). The zone above 30 m is the purpose of
      this model, and the test below shows on equal rows that the new rows cost 0.43 m there. The released files load, they
      learned the score of now, and no fault in them is known. They learned from estimated keepers too.
    - **The new outfield pair ships.** It is better on SkillCorner and Gradient Sports and 0.24 m worse on Sportec, and its
      cards name that number.
    - **A seen player who is far away is not the usual far player.** On the two providers with a detection flag the seen
      keepers stand 5 m in front of the goal line that they defend and 23 m from the ball in the mean, the others 16 m and
      48 m (`detection_selection_bias` in `metrics.json` of the `default` model: one frame a second, 260,580 rows of seen
      keepers and 1,182,845 of the others). The models learn from the seen ones alone.
    - **The bundled xShot with speed has less Brier skill on Sportec than the released one**, and more skill on SkillCorner
      (the second test below).
    - **The two `sc_extended` xShot models on the Hub are retired** (ADR-131 point 9). Their new fits have the level of
      SkillCorner, which is 89% of their rows, and are worse than the base rate on Sportec. The released files are no better
      than the bundled pair (the third test below). `from_variant` does not know the two names now, and its error names the
      two bundled models. The files stay on the Hub for older releases, and `from_hub` loads them by the name of the
      repository. Their manifest rows, cards and campaign jobs stay, so a later refit can bring them back.
      **Note 2026-12-22 (4.160.0): both are back.** Their fits pass each gate. Two exploratory tests each had a rule before
      the run. The owner decided the return after the test of 98 matches. When its one-club limit was known, the owner
      chose the test of 100 matches, with the return to stand if the large pair is clearly better. It is. `from_variant`
      loads each by its name alone; the bundled pair stays the default.
      - **The test of 100 matches of other clubs scores the shipped files.** They are one random draw from 779 SkillCorner
        matches that neither pair learned from and that do not have the one club of the 98 below: 42 teams, 527,445 rows,
        14,310 of them positive. The Brier skill is 0.212 against 0.164 for the bundled model with speed (+0.047, 95% range
        +0.040 to +0.054) and 0.196 against 0.153 with positions only (+0.043, +0.035 to +0.051). The log-loss skill and
        the PR-AUC are clearly better too. In 29 of the 100 the large model saw one or both teams in its SkillCorner
        training matches. In the other 71 it saw neither, and there the differences are +0.047 (+0.038 to +0.056) and
        +0.041 (+0.031 to +0.049).
      - What the test of 100 cannot say. It measures SkillCorner alone. The 100 mix matches with and without a seen team; a
        difference between the 71 and the 100 can also come from other clubs and competitions. It counts seen teams, not
        seen competitions. The large files are not reproducible from open data; the small pair is. The two pairs differ in
        the number and in the choice of their training matches, and the test does not say which makes the difference. It is
        the second test of this question in this cycle, after the three tests below, with no correction for their number.
        Record, off-repo with the author: `xs100.json` `244bd913d7c12028`, plan `674e5ea6d63ea266`, script
        `0923a79c96932865`, list of the 100 matches `822c7c3d2bf3584e`.
      - **The test of 98 matches of one club scores held-out fits** (of `fb652646`). The Brier skill is 0.204 against 0.149
        with speed (+0.054, +0.047 to +0.061) and 0.189 against 0.134 with positions only (+0.055, +0.047 to +0.063). Its
        limit: all 98 matches are of one club. Each held-out fit of the large model learned from other matches of that
        club, and the bundled model saw none, so a part of the difference can come from that; the part is not measured. On
        7 DFL matches the differences are +0.017 (+0.002 to +0.032) and +0.013 (+0.002 to +0.026). More limits: the large
        side is scored by its five held-out fits, not by the shipped file; 7 DFL matches are few. Two checks of the test's
        own script failed first; each was corrected before a score was read, and the plan keeps both. Record, off-repo with
        the author: `xs98.json` `636a0be2b0ac9c3f`, plan `60326dd1190fa6d1`, script `883d4ae87d846cbd`.
      - No test says why the fits of 4.159.0 failed their gate. The commit `fb652646` left the branch on 2026-12-22;
        `244e1bad`, which replaced it, differs from it in no library file.
    - **The four released xCross models are no better than a constant guess on the new rows:** their PR-AUC is 0.036 to
      0.046, and the positive rate is 0.041 to 0.042. Which change causes it is not tested: the score per period, the
      frames or the labels.

    **The test of the rows.** Two arms had the same new frames, the same folds by match and the same held-out rows of seen
    players. One arm learned from seen players alone, as the new fits do. The other also learned from
    the estimated ones, as 4.158.0 did: from those of Gradient Sports for the keepers, and of both providers for the
    outfield. The limits were written before the fits (sha256 of the two plans: `657fdafcb778bf0b` for the keepers,
    `94c6b9e6fb9985ca` for the outfield). The keepers had three splits by match, and three of the five folds of the third are
    folds of the first. The outfield had two splits: its third was the first one again, and it is not counted here. Mean
    held-out distance of the models with speed, and the 95% range of the
    difference over whole matches:

    | Model, rows | Seen alone | With estimated ones | Difference |
    |---|---:|---:|---:|
    | Goalkeeper, Sportec | 1.76 m | 1.69 m | +0.065 m (0.037 to 0.090) |
    | Goalkeeper, SkillCorner | 1.13 m | 1.15 m | -0.027 m (-0.030 to -0.023) |
    | Goalkeeper, Gradient Sports | 1.35 m | 1.37 m | -0.017 m (-0.024 to -0.011) |
    | Sweeper above 30 m, Sportec | 2.46 m | 2.03 m | +0.431 m (0.269 to 0.620) |
    | Outfield, Sportec | 6.57 m | 6.32 m | +0.243 m (0.204 to 0.280) |
    | Outfield, SkillCorner | 5.54 m | 5.73 m | -0.197 m (-0.222 to -0.162) |
    | Outfield, Gradient Sports | 5.94 m | 6.13 m | -0.192 m (-0.212 to -0.174) |

    Sportec is the one provider that shows every player, and it has 7 matches. On the two others the held-out rows are
    seen players, as the rows of the first arm are. A player whom no camera saw has no true place, so no test covers them.

    **The test of the bundled xShot pair.** In sample the new pair separates the shots of Sportec less well than the released
    one: the PR-AUC above the base rate goes from 0.388 to 0.312, and from 0.229 to 0.182 with positions only. Both learned
    from these matches, so a test asked if that is a loss or memory. It judged the new fit against the released recipe (the
    old rows of the same 17 matches with the old settings) on the same new rows, from matches that neither had seen. It had
    three splits by match. All 15 sets of held-out matches differ, and 10 of the 15 sets of Sportec matches do, because only
    7 matches are there (sha256 of the plan: `ea4944060a6973a6`). Released recipe first, new fit second, and the 95% range of
    the Brier difference over whole matches:

    | Model, rows | PR-AUC above the base rate | Log-loss skill | Brier skill | Brier difference |
    |---|---:|---:|---:|---:|
    | With speed, Sportec | 0.055, 0.059 | 0.155, 0.158 | 0.028, 0.015 | -0.014 (-0.024 to -0.004) |
    | With speed, SkillCorner | 0.153, 0.203 | 0.206, 0.285 | 0.062, 0.109 | +0.047 (0.031 to 0.059) |
    | Positions only, Sportec | 0.053, 0.059 | 0.153, 0.159 | 0.029, 0.021 | -0.008 (-0.020 to -0.001) |
    | Positions only, SkillCorner | 0.167, 0.202 | 0.203, 0.281 | 0.059, 0.107 | +0.048 (0.033 to 0.057) |

    The loss in sample was memory: on matches that the fit did not see, the PR-AUC is level. The loss of Brier skill with
    speed is real by the limit of the plan (0.01), and with positions only it is inside that limit. The settings cause it,
    and the rows do not: the new rows with the old settings have 0.027 and 0.028. The supervisor ruled that the pair
    ships, because it beats the base rate on Sportec and gains more on SkillCorner. Sportec has 7 matches, and the plan
    made 12 readings there with no correction for their number.

    **The test of the two large xShot files on the Hub.** Both scored the 98 SkillCorner matches that they learned from and
    that the bundled pair never saw (584,234 rows, sha256 of the plan: `f8fe5f5715bd6189`). Hub file first, bundled model
    second:

    | Model | PR-AUC above the base rate | Log-loss skill | Brier skill |
    |---|---:|---:|---:|
    | With speed | 0.187, 0.207 | 0.240, 0.310 | 0.089, 0.123 |
    | Positions only | 0.199, 0.198 | 0.244, 0.297 | 0.090, 0.115 |

    The bundled model is level or better in all six readings, so nobody has a reason on SkillCorner to use the Hub files.
    The Hub files learned from older labels (positive rate 0.013, and 0.027 now). That lowers their log-loss and Brier skill
    here, and the PR-AUC less. Their skill on Sportec matches that they did not see stays unknown.

24. **The two corner models are new, and they ship as a pair.** Their fit ran from `124b3c45`. The zones learned from 8,220
    direct corners (5,837 SkillCorner, 2,330 StatsBomb, 53 Sportec), and the routines from the 5,890 tracked ones. The
    encoder has 6 start zones and 13 end zones (6 and 7 before), and there are 14 routines (15 before). Out of fold the
    new zones describe the places better: mean log-likelihood -6.73 against -7.67 for a start place, and -6.05 against
    -6.29 for an end place. The team signal of the shots is the same with both pairs, so no check shows which division
    into routines is better. The old pair goes because it learned from corners of both directions.
25. **The check `convergent_timing` of `validate_corners.py` is gone.** It compared the time of the first contact with the
    first possession in the event file of SkillCorner, both on the match clock. Two such clocks agree near 1 almost by
    themselves, so its 0.9997 proved nothing. A SkillCorner corner has no first contact now, so no corner was left in it.

26. **Both bundled xCross models are the large ones** (`sc_extended`, 115 matches). Until this release they were the small
    ones (17 public matches). The small new model with speed stopped at its gate, and the released weights are refused
    because they learned another score. So the wheel had no model for frames with speed. The label stays `sc_extended`.
    `XCrossAttemptModel.from_variant("public")` raises now, because no bundled model is the public arm.
    The limits of this choice:
    - **The two-arm test was not run** (ADR-038, ADR-132 point 4). It decides if a larger model takes the place of the public
      one, and the small positions-only model had passed its gates. The owner put both large models in with this known, so
      the test is not planned. A later one needs the `public` job again in a campaign file, where it is out now: the
      manifest has no model that the job could replace.
    - **The comparison at hand describes and does not test.** On the same 70,561 rows of the 17 public matches, out of fold,
      the two large models have a mean Brier of 0.0387 and a log loss of 0.161, and the small positions-only model has
      0.0389 and 0.164. The fits had other folds. The range over matches holds 0 for both Brier differences.
    - **Nobody can make a bundled xCross model again from public matches alone.** The parameters cannot be turned back into
      match data (ADR-116), as with the ghost models, whose corpus also holds such matches.
    - **The keeper probe (ADR-037) fails for both, on both limits.** The probe moves the keeper and takes the median change of
      the crossing chance. With speed it is 0.0023 and 1.27 times the change for the nearest defender. With positions only
      it is 0.0022 and 1.14 times. The limits are 0.01 and 2.0. The last positions-only file on the Hub passed (0.0164 and
      2.47), and the small new positions-only model, which is not shipped, passes the ratio alone (0.0061 and 8.9).

### The amendments

- **ADR-145 point 1**: `to_frames` also reads `statsbomb`, and `to_actions` reads `skillcorner`. Point 7, *The time*: the
  switch is gone. Point 12: the corner comes from the restart row, and the arguments `events=` and `frames=` are gone.
- **ADR-141**: a time can be missing (no time) or a limit (`reception`). A reader of the moment treats both as missing. A
  reader of the order uses the limit.
- **ADR-125**: the source of the ball height of Gradient Sports is `estimated`, and not `measured`.
- **ADR-069 and ADR-109**: the detection-aware providers are `gradientsports` and `skillcorner`.
- **ADR-044**: `"public"` is not a name of the bundled xCross model any more.
- **ADR-070**: the two `sc_extended` names of xShot are gone from `from_variant` (back since 4.160.0; see the note above).
- **ADR-070 and ADR-071**: the `sc_extended` xCross models are in the wheel too, and not on the Hub alone. ADR-071 kept a
  model that did not win the two-arm test out of the wheel. For these two that limit does not hold.
- **ADR-038 and ADR-132 point 4**: the two bundled xCross models are an exception. They ship without the two-arm test, and
  the rule stays for each other model.
- **ADR-140**: `gk_retention` is no longer blocked, and its `cohort` stage has one unit for each match.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Keep the restart type on the first possession, and repair only its time | no new rows | the row keeps the player and the place of the receiver | two facts stay wrong |
| B. Give a restart with no seen kick the time of the first touch, with no mark | one column fewer | the linker and the corner window read a touch as a kick | the fault that this record repairs |
| C. Take the side of a corner from the possession before | each corner has a side | wrong on about one in seven, with no sign | a wrong side mirrors each run |
| D. Turn each 360 record by the mark of the keeper | no search for the owner | a wrong mark gives a wrong turn, and nothing is left to judge the rule | the keepers are the check |
| E. Pair the players of two 360 pictures | runs for StatsBomb corners | 84.4% of the run vector, under the limit | the routines would learn the error of the pairing |
| F. Repair `shape_snapshots` with an events argument | the name stays | a second reader of the same files beside the typed one | one place for each rule |

## Consequences

### Positive

- A restart has its team, its place and, where the ball shows it, the time of its kick.
- A 360 record has the right direction, teams and place, or it is left out by name.
- A keeper position that the provider estimated is not read as seen.

### Negative

- A user loses values: the winner on SkillCorner corners, the run vector of each StatsBomb corner, and the keeper values
  of Gradient Sports frames in which the keeper is not seen.
- Two argument sets and one function of the public surface go.
- 13 bundled models learned from the old rows. 11 of them are new now, and the two sweepers stay.

### Neutral

- The actions of DFL and Gradient Sports keep their sources.
- `snapshot_to_tracking_frames` stays for a user with own snapshots. Its frames need `per_action_ltr`.
- Not measured: the time of a SkillCorner kick against a coded time, because SkillCorner gives none.

## Amendment (2026-12-19): the actions of DFL and Gradient Sports through the bridge

The Neutral consequence "The actions of DFL and Gradient Sports keep their sources" no longer holds. `bridge.to_actions`
reads the typed tables of both providers.

- **The id form.** The actions and the frames of one match carry the ids of the typed tables. DFL `game_id` is
  "DFL-MAT-..." (it was the bare id). The Gradient Sports `game_id`, `team_id`, `player_id` and the four tackle id
  columns (`tackle_winner_player_id`, `tackle_winner_team_id`, `tackle_loser_player_id`, `tackle_loser_team_id`) are
  text (they were integers). Since ADR-155 (2026-12-31) the converter called directly gives text ids too.
- **The dtype of the DFL `team_id`.** The bridge maps the `home` and `away` labels of the DFL actions to the club ids and
  gives the column its declared dtype, `object`. Up to 4.159.0 the loader did the same map after the converter had set
  the declared dtypes, so on pandas 3 the column was `str`. On pandas 2 nothing changes, and the values are equal. Since
  ADR-155 (2026-12-31) `object` is the declared dtype of this column for each provider.
- **The DFL times** come from the tracking where frames are given (ADR-147).

## Amendment (2026-12-23, ADR-150): the id form of StatsBomb and Wyscout

`bridge.to_actions` gives the StatsBomb and Wyscout `game_id`, `team_id` and `player_id` as text, as the typed tables
hold them. So the actions and the frames of one match have one id form for each provider. Since ADR-155
(2026-12-31) the two converters called directly give text ids too. A missing player stays missing; the Wyscout player 0 is a missing player.

## Amendment (2026-12-24): the start of a corner run, and what the corner table says of its kick

Points 7 and 8 stay. The counts are exploratory. They come from 16 SkillCorner matches with 155 corners, where no other
number of matches stands.

- **A run vector needs a frame within 0.2 s of its start and of its end.** 0.2 s is the tolerance of
  `link_actions_to_frames` (ADR-004). Before, the encoder took the nearest frame at any distance. SkillCorner often has
  no player row between the end of play and the corner, so the "start" was often a place from near the kick, and the run
  was too short. 1,341 of 3,196 vectors of 467 SkillCorner matches are missing now. With the same model file, a vector
  that stays is equal. The corner pair of 4.162.0 is fit again with the limit, so the shipped files give each vector new
  values. DFL and Gradient Sports lose none, and StatsBomb has none (point 9). `FrameSnapshots.nearest` has no limit.
- **Each place says if the camera saw it.** `FrameSnapshots.canonical` gives `detected`, from `detected_mask` (ADR-109).
  The encoding gives `init_frame_time`, `init_detected_share` and `target_detected_share` before the run columns. An
  estimated place stays in the vector. SkillCorner or Gradient Sports frames with no `visibility` column raise a
  `KeyError` in `FrameSnapshots` and in the encoder, and a frame with positions and no value in it a `ValueError`: a
  missing flag never reads as a seen player.
- **The fit has an option.** `scripts/train_corner_routines.py --places all|detected` learns from each place, or from the
  detected ones alone. `all` is the default (the owner, 2026-12-24). `metrics.json` says which form ran, how many
  places were estimated and how many the fit left out. The encoder and the validity script read each place in both forms.
- **`detected` leaves out one coded place, and a third gate refuses a point.** StatsBomb codes one place for the corner
  taker, 0.06 m from the flag, in 1,666 of the 1,667 corners with a start place, and no camera measured it. In a fit on
  1,229 matches these places made one of the six start zones of `detected` a point (a spread of 0.001 m). `all` keeps
  these places, because the zones that ship learned from them, and its zone at the flag spreads 1.0 m by 1.9 m.
  `no_zone_is_a_point` holds for both forms: each zone spreads at least 0.1 m in each direction. The two limits of 0.1 m
  are constants of the training script; no published source.
- **The corner table names the source of the kick.** `kick_time_source` is `kick`, `kick_estimated`, `reception` or
  missing on SkillCorner. A corner whose kick no detected ball shows has two bounds: `t_kick_earliest`, the end of the
  possession before it, and `t_kick_latest`, the first touch after it.
- **The first touch after a detected kick comes from `bridge.to_possession_starts`.** The row of a possession has the time
  of its end (ADR-133), so the actions do not hold it. No action column is new. 150 of 155 corners have a first touch;
  another restart follows the other 5.
- **The estimated kick stands outside the action table.** SkillCorner gives the ball a place also where no camera saw it.
  `bridge.to_estimated_corner_kicks` searches the kick there by the same rules, and `identify_corners(...,
  estimated_kicks=)` reads it when a caller asks. 134 of 155 corners have a kick time with it, and 113 without it. Its
  accuracy cannot be measured on SkillCorner, which codes no kick. On Gradient Sports the rule lies within 0.5 s of the
  coded kick on 0.744 of 125 corners, and within 1 s on 0.920. The corner fit and the validity script never read it.
- **The table leads back to the action row** by `action_id`, `original_event_id`, `action_provenance` and
  `source_provider`.

## Amendment (2026-12-26): a restart with no time counts in the order, and the estimated kick stands in the action row

**The two answers of the third point turn round.** "A lookback over the actions leaves out one with no time" and "the
possessions of the other rows are those of a table without it" rested on point 2c of ADR-141, and that ground is gone
(ADR-141, the amendment of 2026-12-26). A restart with no time is the previous action of the row after it. It has a
possession where the order or the gap decides it. A goal with no time counts in a score from the latest second of
its range, as before, and a frame between its earliest and its latest second has no score. `score_times` is gone,
because `_missing.time_range` gives both limits.

**The estimated kick of a corner is in the action row.** `to_actions` searches the kick on each ball row when the
detected ball shows none. The row then has the time, the start and the side of that kick, with the mark
`kick_estimated`, a sixth value of `time_source`. On 30 matches these are 33 of 275 corners: 31 had a limit and 2 had no
time. The accuracy is not measured on SkillCorner, which codes no kick. `kick_estimated` is a moment and no limit, so
`measured_times` keeps it. This replaces the two points of the amendment of 2026-12-24 on the estimated kick:
`bridge.to_estimated_corner_kicks` and the argument `estimated_kicks=` of `identify_corners` are gone, because one fact
has one source.

**The first touch comes from `possessions=` alone for each kick.** A caller that passes nothing has `t_kick` for the
33 corners and has no `t_kick_latest` for the 31 that had the limit.

**A corner with no time has the number of its place.** It had the last number of its period, so each corner after it had
another number than its place. 21 of 275 corners have another `corner_id`, in 6 of 30 matches.

**`corner_routines` does not learn from an estimated kick.** Each trainer names the marks that it learns from
(ADR-140, the amendment of the same day).

## Amendment (2026-12-27): free kicks and throw-ins get the second kick search

The amendment of 2026-12-26 gives a corner with no seen kick the kick that the estimated ball shows. The same search runs
now for each free kick and each throw-in that has no kick and has a possession of its own. The mark is the same,
`kick_estimated`.

**The counts,** on 30 SkillCorner matches: 486 crossed free kicks, 117 short ones and 746 throw-ins can ask. 14, 18 and 60
get a kick. 2 made dribbles go, 29 have another time, 2 actions in 1 match have another place in the order, and 779 of
49,037 rows have another `action_id`. How near these times are to the true ones is not known, because SkillCorner codes no
kick.

**A throw-in is taken before its first touch.** The band of the line held the frame of the first touch too, so the touch
could be the kick. The band ends before it now, in whole microseconds. That was 1 of the 266 kicks of 4.164.0.
