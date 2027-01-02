# ADR-156: A visibility bar for each construct

| Field | Value |
|---|---|
| **Date** | 2026-12-31 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner): one bar for each construct (2026-12-31) |
| **Amends** | ADR-111: its follow-up "true per-construct consumption" of 2026-10-04 is taken. The table is a field of `CoordinationParams` and no private table, because the studies compute with derived values before the package holds them, and a user can switch the entries off |

## Context

Broadcast tracking shows a part of the players. A coordination metric counts only where enough of its signal was seen: `CoordinationParams.min_observed_fraction` holds one bar for each family, the highest that one of its metrics needs. Today each family has the bar 1.0, so a metric counts only where each player was seen at each moment. On 30 SkillCorner matches 42.5% of the rows with enough samples are lost to it. ADR-111 left a bar for each construct open for that case, and the design says that a bar is "never lowered to manufacture rows".

A construct is one metric with its keys: its level, its two signals and its axis.

## Decision

1. **The truth is IDSSE alone.** Gradient Sports has estimated positions (ADR-146). One study scores the seven public matches two times, with every player and with the players hidden that a broadcast camera does not show. The study runs once for each broadcast provider, with its final parameters. Its camera shows as many outfield players as the provider shows in its possessions, and the run counts that share. The base takes the higher bar of the two. A provider whose camera leaves too few rows with a high share gets no bar below 1.0, and then the base gets none.
2. **The rule stands in `scripts/_coordination_bars.py`.** It goes down the tenths of the share while the test of a row passes. The bar is the lower edge of the lowest such tenth at which the test of a match passes too.
   - **A row:** the middle error is at most half of the spread of the rows in the tenth. The approved design of 2026-09-26 took half of the spread between the matches. That is too strict where single rows differ by metres, and too soft where the rows of one kind lie close together. The owner chose the form in which each value is judged at the level at which it is read (2026-12-31). The question said of the approved limit that it is too hard for a single possession. That holds for the stretch and for vector coding, and not for relative phase, where the approved limit is the softer one. This was measured after the choice. The spread is the smaller of the standard deviation and the one that half of the values give. An angle has a limit of 67 degrees at most.
   - Rows that the camera cannot change are not judged: each player seen, or both values at the same end of the range.
   - **A match:** over all rows from the bar up, the middle error of the mean of a match is at most half of the spread between the matches.
   - A higher share that fails the test of a match does not close the search, unless each match errs to the same side there. The derivation record names each such share.
   - Fewer than five matches, or one value in half of the rows, is no estimate and ends the search.
3. **One match decides no bar.** The rule runs again with each match left out. The highest bar counts.
4. **The table is a field.** `CoordinationParams.min_observed_fraction_by_construct` holds each bar below 1.0. An entry counts only where it is lower than the bar of its family, so a user who lowers a family bar gets it for the whole family, as before. `{}` as the whole field gives each metric the bar of its family. A name that no judged metric has is refused, because its bar would do nothing.
5. **A row can hold a part of its values.** The gate opens at the lowest bar of the row. The metrics that need more are missing, and the source column says `partly_scored`.
6. **The rows of the phases and the surrogate columns keep the bar of the family.** No study has judged them.
7. **The user sees the error.** The page `docs/research/tf58_team_coordination/camera_error.md` gives the measured error of each construct for each tenth of the share. The derivation record adds a 95% interval from whole matches drawn again. It decides no bar.

## Consequences

- A user of broadcast tracking gets values where all were missing. A reader that takes `scored` alone sees none of the new rows.
- Setting a family bar to 1.0 does not switch an entry off, because 1.0 is the default. `dataclasses.replace` with `{}` does. `with_override` merges a map, so `{}` changes nothing there.
- The bars rest on seven matches of one league that were seen before. They are exploratory. A new run of D1 writes them again.
- `rsi_switch_times` now reads the bar too. It gave switches for halves in which the family was withheld.

## Alternatives

- **One bar for each family** (as before): right, and nearly no rows for broadcast tracking.
- **One bar for each column:** one entry, and less than half of the rows.
- **The table of errors alone, with no lower bar:** the user must do the work of the gate. The table stands beside the bars (point 7).
