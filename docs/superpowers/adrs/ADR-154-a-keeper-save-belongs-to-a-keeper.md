# ADR-154: A keeper save belongs to a keeper

| Field | Value |
|---|---|
| **Date** | 2026-12-28 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner): the forms of the spec (2026-12-28), with the claims, and with the reading of two codes as hands |
| **Amends** | ADR-133: the keeper actions come before the delivery rule |

## Context

On a sample of 10 Gradient Sports (GS) and 30 SkillCorner (SC) matches, 364 of the 403 saves of GS and 161 of the 202 saves of SC belonged to an outfield player.

- **GS** made each rebound event (`RE`) a save of the player of the event. It left out each receipt (`IT`), also the one of the keeper directly after a saved shot, which is the save. Its rule for a pick-up read a field that is missing at each rebound.
- **SC** has no event for a save. The converter made one after a shot, for the player who starts the next possession.

All numbers of this record are exploratory.

## Decision

1. **A save belongs to a keeper of the match.** Both converters need the keyword `goalkeeper_ids`. `bridge.to_actions` takes it from the table `players`. A call without it is an error at once, because without the keepers a converter cannot know a save. If no given keeper is a player of the events, the converter gives one warning, and no row is a save.
2. **GS, a rebound.** Of a keeper it is a `keeper_save`: `success` directly after a saved shot, and `fail` else. Of another player it is an `interception`: `success` where the next event is a possession event of the own team, and `fail` else. The own goal that fails its check of the place follows the same rule.
3. **GS, a receipt of a keeper.** Directly after a saved shot that names this keeper it is a `keeper_save` with `success`. Another receipt with the hands is a `keeper_claim` directly after a cross event of the other team, and a `keeper_pick_up` else, both with `success`. Each other receipt stays out.
4. **GS, the hands.** The codes `CA` and `TWOHANDS` of `initialTouch.initialBodyType` are read as hands. **No source that was read gives their meaning.** What speaks for it: 112 of 404 events of keepers have one of the two, and none of 7,439 events of outfield players. What speaks against it: 22 of the 107 receipts with a code follow an event of the own team, and a keeper may not take a deliberate kick of a team mate with the hands.
5. **GS, the event id.** A new action has the event id, the time and the place of its event. One game event can hold several possession events, so two actions can have one `original_event_id`. `is_synthetic` does not mark the new ones, because the provider has them.
6. **GS, a card at a rebound.** The rebound keeps its own result. The card stands on the row of the foul.
7. **SC.** A save is inferred where a keeper of the other team has the next possession after a shot, in the same period, with no interruption between.
8. **The body part.** A keeper action whose body part the provider does not name in a known code has `other`, and no more `foot`.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. A rebound of an outfield player is a `bad_touch` or a `clearance` | no pressing metric moves | a blocked pass counts as a mistake, or as a ball that was cleared on purpose | in 353 of 371 cases the event before is of the other team |
| B. That rebound goes | nobody reads a wrong type | a touch of a named player is lost, and 272 other actions get another end | the row is an event of the provider |
| C. `goalkeeper_ids` is optional, with a warning | no call breaks | a real save stands as another type, or the false saves stay | the warning can go unseen |
| D. Pick-ups and no claims | fewer types | the label `claim_from_cross` is never true on GS | SPADL has the type for it |
| E. No inferred save on SC | no row that nobody can check | the 39 possessions of a keeper after a shot are lost | the mark `derived` says what they are |
| F. A suffix on the event id of a new action | each id is unique | it changes an id of the provider | ADR-001 |

## Consequences

### Positive

- A save, a claim and a pick-up name a keeper of the match. The label `save_from_shot` of `vaep.labels` is true on GS for the first time. The one of `atomic.vaep.labels` is true at each save, so on GS it goes from 403 rows to 59.

### Negative

- The pressing metrics read the interceptions, which GS did not have before. On the sample `ppda` goes down and `defensive_intensity` goes up for each of the 20 teams. The hull of a player in `compute_territorial_dominance` reads the interceptions too. A value from before cannot stand beside a new one.
- Each direct call of the two converters needs the keyword, and on GS two new columns: `keeper_player_id` and `initial_body_type`. `keeper_touch_type` is no longer asked for.
- A model whose training rows change is fit again, and equal rows give no fit. A user fits a stored `VAEP` object again that was fit on actions of GS or SC.

### Neutral

- An interception of GS and one of StatsBomb are not one measure: StatsBomb has an own event for a block, and its converter leaves it out.
- **On SC a derived dribble after a removed save can stay.** The converter puts a dribble between two actions of one team, inside its limits of the distance and the time. Without the save it looks at the action before the save and the one after it. Where both are of one team and inside the limits, a dribble stands there, and else it goes. The spec said that each such dribble goes with its save: 37 on the sample, so 200 rows go and none comes. **These numbers did not hold.** On the sample 163 saves and 13 dribbles go, and one more dribble has another time. By the key of the check that is 177 rows that go and 1 that comes. The action before the save was a shot (11) or a crossed corner (2) of the other team at the 13, a crossed free kick of the same team at the 1, and an interception of the same team at the 23 that stay. The spec also counted the team metrics of SC that change, without all 37 dribbles: `defensive_intensity` 42, `pass_tempo` 36 and `time_to_recovery_s` 34 of 60 values. With the actions of this decision it is 41, 35 and 34.

## What it does not say

- GS does not say that the player of a rebound meant to win the ball.
- No field of SC says that a keeper touched the shot. A save that goes out for a corner is not in the actions. The time from the shot to the possession has no limit, and 16 of the 39 inferred saves come more than 10 s after the shot.
- One saved shot of GS on the sample has no event of the keeper after it, so it has no save.
- Six rebounds of a keeper on the sample follow no saved shot. They stay a save, with `fail`.

## Related

- **ADRs:** ADR-001 (identifiers), ADR-019 (the comparison of ids), ADR-046 (the blocked shot), ADR-133 (the delivery rule and the times), ADR-141 (missing values).
- **Spec and plan:** `docs/superpowers/specs/2026-12-28-keeper-saves-of-a-keeper-design.md`, `docs/superpowers/plans/2026-12-28-keeper-saves.md`.
