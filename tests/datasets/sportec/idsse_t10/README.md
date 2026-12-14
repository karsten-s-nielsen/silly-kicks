# `idsse_t10/`: the DFL fixture of the orientation test (T10)

Source: match DFL-MAT-J03WN1 of the Sportec Open DFL data set. Bassek, M., Rein, R., Weber, H., and Memmert, D.
(2025). "An integrated dataset of spatiotemporal and event data in elite soccer." Scientific Data.
doi:10.1038/s41597-025-04505-y. Licence: CC BY 4.0. See `NOTICE`.

`make_idsse_t10.py` made the three files from the source files:

| File | What it holds | sha256 |
|---|---|---|
| `events.xml` | the source events file, byte for byte (1,363 events) | `d7fa1d4445e3215eb79ec62fabefa4779b4974e496195c2fdc25624c375a9b9b` |
| `info.xml` | the source match information file, byte for byte | `5490286436c86e6f80a538d2b1b379d0efd016e0defcaf594bc59d9ef5079f4c` |
| `positions.xml` | the source positions file, cut: each ball frame within 0.04 s of an event's `EventTime`, and the first frame of each section in each FrameSet (2,852 frames) | `bdeb0a0ee47bc5e9b35711fd1ef8c8db4657b8c68681a2e3b112a27eb209fadd` |

The source positions file has sha256 `56ef948961a18e150dba0b7b16869d0008ff66f3050a0c355d31fa5b8ec2fcec`. The source
events and match information files have the sha256 of the copies above.

The cut keeps each ball frame that the T10 pairing can pick, so the test reads the same pairs as the full-match
measure: 86 pairs within 3 m, 84 of which agree with `static_home_away` (share 0.9767).
