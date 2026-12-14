# SkillCorner Open Data match 1886347 (form A)

The fixture of the SkillCorner adapter of the typed ingestion format (ADR-142). The source is SkillCorner Open Data,
match 1886347 (A-League 2024/2025), from `github.com/SkillCorner/opendata` (`data/matches/1886347/`). Its licence is
MIT: `LICENSE` is the source repository's licence file, as published. Credit: SkillCorner.

| File | Content | SHA-256 (first 16) |
|---|---|---|
| `1886347_match.json` | the match file, as published | `30c608e78663e9f4` |
| `1886347_dynamic_events.csv` | the events file, as published (5,115 events) | `b21368b9b94eb8f8` |
| `1886347_tracking_extrapolated_cut.jsonl` | 812 lines of `1886347_tracking_extrapolated.jsonl`, byte for byte and in file order: the 809 frames that an event names as `frame_start` in the first 10 minutes of its period, the first line of each period (its zero) and the first line of the file (a record with no period) | `2d762cc1a3da9ec9` |
| `_cut_tracking.py` | writes the cut from the three published files | — |

The published files were checked against the copy that the owner's data service serves: the three files are byte-identical
(SHA-256 `30c608e7…`, `b21368b9…`, `3577e280…` for the full tracking file). The data files are pinned `binary` in
`.gitattributes`, so a checkout keeps their bytes. Forms B (a gzip JSON array) and C (Parquet) are made in the tests
from the same records.

Regenerate the cut: `python _cut_tracking.py <folder with the three published files>`.
