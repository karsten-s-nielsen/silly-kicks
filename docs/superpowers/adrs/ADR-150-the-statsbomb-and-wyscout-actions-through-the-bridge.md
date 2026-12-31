# ADR-150: The StatsBomb and Wyscout actions through the bridge

| Field | Value |
|---|---|
| **Date** | 2026-12-23 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner): both providers in one cycle, one id form in all stored data, the World Cup 2018 test file made again with integer ids, zero for the parity number of the corner pair, acceptance gates for three more trainers, and the repair of three model cards. The supervisor of the cycle: the rule for the events that the typed tables leave out, the first row of a doubled event id, and the stop rule of a refit. |
| **Amends** | ADR-145 (the bridge gives the actions of five providers; point 10, the form of a load); ADR-146 (the id form of StatsBomb and Wyscout); ADR-062 (`_sb_raw`); ADR-128 (a failed match, the comparison of two campaigns, the comparison of two receivers, the corner number, the card of a fit); ADR-130 (the gates of three more trainers) |

## Context

The frames of each provider with tracking come from the typed tables (ADR-145). The actions of SkillCorner, DFL and
Gradient Sports came after them (ADR-146, ADR-147). The actions of StatsBomb and Wyscout still came from the raw
files. Five scripts called a converter themselves, and each one prepared the events in its own way.

Three faults came with that.

1. **The stored data had two id forms.** The StatsBomb actions held integer ids. The frames of the same match, and the
   actions of the other providers, held text.
2. **A stored result could pass for a newer one.** A driver that loads events alone did not name the form of its
   actions in its token. So a run could take up a result that was made on other actions.
3. **The World Cup 2018 test file was old.** 20 test files read `spadl-WorldCup-2018.h5`. It dated from 3.0.0, because
   its script had failed since 4.56.0. Five releases had changed the converter in that time.

## Decision

1. **`to_actions` gives the actions of five providers.** The converters in `silly_kicks/spadl/` keep each rule.
   Since ADR-155 (2026-12-31) they give text ids to a direct caller too, and the Wyscout converter itself gives a
   missing player for `0`. The bridge gives them the facts of the typed tables in the form of the
   provider's file. No script calls the StatsBomb converter or the Wyscout converter.

2. **The way back to the form of the file keeps each value of an action.** The points that a reader would not expect:
   - *The order.* The events go to the converter in the order of `sequence`, their place in the file. Events can share
     a time, so no other column gives this order.
   - *The direction.* The typed positions show the home team to the right. Both converters read the acting team to the
     right. So the positions of the away team turn back.
   - *The rounding.* A position gets six digits. An old StatsBomb file states no fidelity, and the converter then
     reads the fidelity from whole numbers. Without the rounding each position moves by 0.394 m along the pitch and
     0.3825 m across it.
   - *The height of a StatsBomb shot.* An end with three values lies in the finer cell. Without the height the end of a
     shot can move by 0.3825 m.
   - *The fidelity.* Both fidelities of the match file go to the converter.
   - *A Wyscout placeholder.* The typed tables hold no position for it and keep the two given numbers. The converter
     gets these numbers.
   - *A Wyscout time.* The typed time has microseconds. The converter gets whole milliseconds, rounded.
   - *The Wyscout player 0.* It is the file's word for "no player". The action has a missing player.

3. **An event of `left_out` gives no action** for these two providers. This is the rule of ADR-142: `left_out` and the
   report name the event. For the other three providers the bridge reads some of these records back, because their
   real files hold such events. The StatsBomb and Wyscout files that we hold have none: 0 of 13,911,986 events of the
   3,961 open matches, 0 in the 327 stored matches, 0 of 116,822 events in a sample of 70 Wyscout matches. The former
   Wyscout driver put an event with no period into the first half.

4. **The ids of an action are text,** as in the frames (id form 1 of ADR-146). `OpenDataRef.home_team_id` stays an
   integer, because it comes from the match list. What a loader returns as the home team is text.

5. **The form of a load covers the actions too.** An events-only load names `FRAMES_FORM`, and a count pass hands on the
   form of its load. Each driver with such a load has the form in its token. The open-data loader names no form. One
   constant covers all providers. So a later change of the DFL frames would drop the stored results of the 3,961 open
   matches, which did not change. The readers of the open data have a version by hand.

6. **The World Cup 2018 file holds the values of the converter, and not the types of `to_actions`.** The ids are
   integers, because its readers expect integers and the id gate makes its text forms from them. The three nullable
   flags are 1.0, 0.0 or missing, because an HDF table holds no nullable boolean. The column `possession` is extra.
   - The script reads the open data at the revision of `scripts/hf_jobs/datasets.toml`. It reads a stored match list
     of any age, because the revision is fixed.
   - Two runs give the same bytes: the script writes no query index and no creation time.
   - The script refuses pandas 3. Pandas 2 cannot read the text columns of an HDF file that pandas 3 wrote.
   - `tests/scripts/test_worldcup_fixture.py` compares match 7584 with the converter. Each of the five releases that
     changed the converter changed this match. The test is no proof for the other 63. A run of the script is.

7. **`flatten_events` and `parse_metadata` move to `tests/_sb_raw.py`.** They lead from the file to the converter with
   no bridge, so the tests compare against them. No script reads them. `scripts/_sb_roster.py` goes: the typed reader
   gives the lineups.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. The five direct calls stay | no stored result is made again | two id forms; five places that prepare events | the reason for the bridge (ADR-145) |
| B. StatsBomb alone moves | less work now | one provider stays outside the bridge | the owner: the bridge is complete in this cycle |
| C. The bridge gives integer ids for these two providers | the stored results stay valid | the frames and the actions of one match have two forms | the id form of ADR-146 |
| D. The bridge reads the events of `left_out` back | equal to the converter on a damaged file | an event with no period gets one | no file that we hold has the case, and a made period is no truth |
| E. The open-data loader names `FRAMES_FORM` | one rule for each loader | a change of another provider drops results that did not change | a version by hand names the real change |
| F. The World Cup file with text ids | the file equals `to_actions` in its ids | 20 test files and the id gate read integers | the file is a fixture, and its README names the difference |
| G. The chosen: one bridge, the converters keep the rules | one id form; each rule in one place | each stored result with these actions is made again | — |

## Consequences

### Positive

- One function gives the actions of each provider, and one match has one id form.
- A stored StatsBomb match is read once for its frames and its actions.
- A result that was made on other actions is not taken up again.
- The test file is the output of a script that runs, and a test tells when it is old.

### Negative

- Each stored result with StatsBomb or Wyscout actions is made again.
- An events-only load of an open match takes 0.31 s in place of 0.09 s.
- `player_jersey` has the dtype `object`.
- The folder of the Wyscout driver must also hold `players.json`, `teams.json` and `competitions.json`. The reader
  refuses an events file and a matches file that do not fit.

### Neutral

- A direct caller of a converter sees no change.
- On Wyscout, 55 of 90,856 times move by at most 1 ms, because the old driver rounded a half millisecond in another
  direction. 435 of 90,856 actions had the player 0 and have a missing player now.
- On StatsBomb no value of an action changes: 7,964,268 of 7,964,268 actions of the open matches are equal.

## Related

- **Specs:** `docs/superpowers/specs/2026-12-23-statsbomb-wyscout-actions-design.md`
- **ADRs:** ADR-062, ADR-128, ADR-130, ADR-133, ADR-142, ADR-145, ADR-146, ADR-147
- **Code:** `silly_kicks/bridge.py`, `scripts/_loader_pining.py`, `scripts/_sb_open_data.py`,
  `scripts/validate_team_kpi_reliability.py`, `scripts/build_worldcup_fixture.py`
- **Tests:** `tests/test_bridge_actions.py`, `tests/scripts/test_worldcup_fixture.py`, `tests/scripts/test_frames_form.py`,
  `tests/scripts/test_team_kpi_reliability.py`

## Amendment (2026-12-28): the script of the World Cup file refuses HDF5 2

Point 6 says that two runs give the same bytes. `tables` 3.12.0 brings HDF5 2.2.0, and there the file holds the time of the
run in places for which `tables` has no option. The owner decided on 2026-12-28 (decision 273) that the script
refuses HDF5 2, as it refuses pandas 3. The test on equal bytes runs where the script runs, and a second test proves the
refusal.
