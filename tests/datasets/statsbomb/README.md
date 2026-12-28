# StatsBomb open-data fixtures

Vendored from https://github.com/statsbomb/open-data under the StatsBomb
Public Data License (non-commercial). See
https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf for the
full license text.

Used for offline e2e validation of silly-kicks's SPADL converters and
post-conversion enrichments. The three matches under `raw/events/` are
the same ones measured during the luxury-lakehouse PR-LL2 boundary-
metrics campaign that produced the empirical baselines published in
`silly_kicks.spadl.add_possessions`'s docstring:

- `7298.json` — Chelsea FCW and Manchester City WFC
- `7584.json` — World Cup 2018, Belgium v Japan
- `3754058.json` — Premier League

## `spadl-WorldCup-2018.h5` — the actions of 64 matches

The SPADL actions of the 2018 World Cup, made by `scripts/build_worldcup_fixture.py` from open-data revision
`4b73468`. The file holds the values of `silly_kicks.bridge.to_actions`. In two groups of columns it does not hold
the types:

- The ids `game_id`, `team_id` and `player_id` are integers. The bridge gives text. The tests of this file expect
  integers, and the id gate makes its text forms from them.
- The flags `shot_blocked`, `cross_blocked` and `cross_native` are 1.0, 0.0 or NaN. The bridge gives nullable
  booleans, and an HDF table holds none.

The file has one column more than the bridge: `possession`, the possession number of the StatsBomb event. It is empty
for the 2,090 actions with no event of their own. All of them are dribbles that the converter adds.

`tests/scripts/test_worldcup_fixture.py` compares match 7584 with the converter. When it fails after a change of the
converter, make the file again on pandas 2 and HDF5 1 (`tables` before 3.12). Pandas 2 cannot read the text columns of an
HDF file from pandas 3. With HDF5 2 the file holds the time of the run. Two runs with the same package versions give the
same bytes. The script refuses the other versions.

## `three-sixty/` — SB360 freeze-frame slice

Golden-parity fixture for `silly_kicks.providers.statsbomb`, added with the
parse port. **Women's World Cup 2023, match 3893795**, reduced to 6 freeze-frames
(including a `Goal Keeper` event, ~19 players each) plus the 6 events they join
to. Byte digests are pinned in `SOURCE_SHA` and asserted by
`tests/providers/statsbomb/test_parse_golden.py`, which reads the slice with
stdlib `json` — never `statsbombpy`, so the gate cannot skip where that optional
package is absent. `metadata.json` is not vendored: it is a match object made
from the two teams of the events, with the fidelity that their places show.

Reduced rather than whole-match: the port's contract is per-record, so 6 records
exercise it, and a full 3418-frame payload would be ~10 MB of fixture for no
extra coverage.

License compliance: this is non-commercial use; redistribution is
permitted under the same license.
