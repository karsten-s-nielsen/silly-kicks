# `delivered_substitution/`: the Gradient Sports match with a false `on_pitch` mark and a held feed

`build_delivered(SUBSTITUTED)` of `../_generate_synthetic_match.py` made the four files. Every value is synthetic; no
value comes from a provider file. `test_the_generator_reproduces_the_committed_substituted_match` holds the generator to
these files byte for byte.

| File | Bytes | sha256 |
|---|---|---|
| `gradientsports_99997_events.json` | 899,960 | `a556e92d96eb59a094fe2fe2e0797c8afc426a248fba7a548ecc0ded97d5b6bc` |
| `gradientsports_99997_metadata.json` | 1,363 | `d4e76baeb72c22bffd9ea7efd0e3cf46a7171aeb7b915077f3aef36dc6d8d927` |
| `gradientsports_99997_roster.json` | 5,357 | `cce45031412c729b593d4b70a7ef74fba0b185cac648c41350c6191e110a8085` |
| `gradientsports_99997_tracking.jsonl.bz2` | 49,973 | `3d70420f966cffed7c19288e453c32dc7fecdcf2a43cd5c18b0d2ba2b082a6b8` |

**The substitution.** In period 2, home jersey 9 goes off for jersey 12 at the 60th frame. The tracking keeps jersey 9
for 50 frames after the change. The reader (`read_gradientsports_match`) marks 20 of the rows of jersey 9 off the pitch (`on_pitch`
false). 529 rows have no mark, and 9,621 rows are marked on the pitch.

**The hold.** The match holds each sample for 2 frames (`hold = 2` of `SUBSTITUTED`): the player positions and the ball
(x, y and z) of frame k are those of frame `k - k % 2`. So the hold count `h` is 2 on each of its 93 tracks. This is the
form of the real feed: on the 10 Gradient Sports matches of the sample of bridge cycle 3, `h` is 2 on 24 of 24 ball
tracks and on 515 of 515 player tracks (ADR-148). The bridge puts each held sample on the line between the feed sample
that it copies and the next one (`silly_kicks.bridge.to_frames`). The match writes a speed on 6 player tracks, one
value per track, so the tests of a speed that changes use built tables (`tests/test_bridge_hold.py`).
