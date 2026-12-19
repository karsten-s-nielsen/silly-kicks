# `idsse_substitution/`: the DFL match with a false `on_pitch` mark (ADR-148)

Source: match DFL-MAT-J03WMX of the Sportec Open DFL data set. Bassek, M., Rein, R., Weber, H., and Memmert, D.
(2025). "An integrated dataset of spatiotemporal and event data in elite soccer." Scientific Data.
doi:10.1038/s41597-025-04505-y. Licence: CC BY 4.0. See `NOTICE`.

`make_idsse_substitution.py` made the three files from the source files:

| File | What it holds | sha256 |
|---|---|---|
| `events.xml` | the source events file, byte for byte (1,715 events) | `6f9741ea62e9dee35b604942e1dad2ac0a4dc3fce14ef2f3858aa12b74dafe00` |
| `info.xml` | the source match information file, byte for byte | `a884728647a564cf8b20e5223a1d04a5da6f6725e1e506c8651505327c197ba9` |
| `positions.xml` | the source positions file, cut: each frame of the second half from 124540 to 124940 (16 s around the first four substitutions of the match), and the first frame of each section in each FrameSet (403 frames, 56 FrameSets) | `258f929da613d944e2e59fd39cb840c20d33451960240796f8b317409e54117d` |

The source positions file has sha256 `d3dd92e509421a6466acb0a083c009035f1751bc5fd9ef42ffa8f20d01cf7d49`. The source
events and match information files have the sha256 of the copies above.

Two players are in the positions after their substitution. The read of the cut (`read_dfl_match`) marks 29 rows of
the `tracking` table off the pitch (`on_pitch` false): 6 rows of `DFL-OBJ-002G89` (frames 124579 to 124584) and 23
rows of `DFL-OBJ-J015S4` (frames 124874 to 124896). The read of the whole match marks the same 29 rows false in the
window (148 rows in the whole match).
