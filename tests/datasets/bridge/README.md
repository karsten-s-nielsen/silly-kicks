# The frames that release 4.157.0 gives for the three committed matches

The measure of `silly_kicks.bridge.to_frames` (ADR-145). `tests/test_bridge_released_frames.py` compares the bridge
with these files, column by column, and names the rule of each difference. The code that made the files does not stay
in the library, so they are never written again from a later version.

| File | Made from | Rows | Frames |
|---|---|---:|---:|
| `dfl.parquet` | `tests/datasets/sportec/idsse_slice/` | 17,273 | 751 |
| `skillcorner.parquet` | `tests/datasets/skillcorner/open_1886347/` | 18,607 | 809 |
| `gradientsports.parquet` | `tests/datasets/gradientsports/delivered/` (a made match) | 10,090 | 440 |

Each file holds the frames of the loader's build function before the smoothing and the derived speeds. The licence of
each match is the one of its source folder.

To make them again, check out the tag `v4.157.0` and run this from the root of the repository:

```python
from pathlib import Path

from scripts import _loader_pining as loader

loader._preprocess = lambda frames, **_: frames
data = Path("tests/datasets")
dfl, sc, gs = data / "sportec/idsse_slice", data / "skillcorner/open_1886347", data / "gradientsports/delivered"
dfl_paths = {"metadata": dfl / "info.xml", "events": dfl / "events.xml", "tracking": dfl / "positions.xml"}
sc_paths = {
    "metadata": sc / "1886347_match.json",
    "events": sc / "1886347_dynamic_events.csv",
    "tracking": sc / "1886347_tracking_extrapolated_cut.jsonl",
}
gs_paths = {k: gs / f"gradientsports_99998_{k}.json" for k in ("metadata", "roster", "events")}
gs_paths["tracking"] = gs / "gradientsports_99998_tracking.jsonl.bz2"
for name, build in {
    "dfl": loader._build_idsse(dfl_paths, "J03WMX", None),
    "skillcorner": loader._build_skillcorner(sc_paths, "1886347", None),
    "gradientsports": loader._build_gradientsports(gs_paths),
}.items():
    build[1].to_parquet(f"{name}.parquet", index=False)
```
