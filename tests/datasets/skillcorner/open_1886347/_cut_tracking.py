"""Write the tracking cut of SkillCorner Open Data match 1886347 (MIT licence, github.com/SkillCorner/opendata).

The cut keeps lines of ``1886347_tracking_extrapolated.jsonl``, byte for byte and in file order: each line whose
``frame`` is the ``frame_start`` of an event of ``1886347_dynamic_events.csv`` that starts in the first 10 minutes of
its period (``time_start`` less the period's nominal start: 0, 45, 90, 105 minutes); the first line of each period
(its zero, for T8); and the first line of the file (a record with no period, for T6). The match JSON and the events
CSV are committed as published.

Usage: python _cut_tracking.py <folder with the three published files>
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOMINAL_START_S = {1: 0, 2: 2700, 3: 5400, 4: 6300}
WINDOW_S = 600
CUT_NAME = "1886347_tracking_extrapolated_cut.jsonl"


def _seconds(clock: str) -> float:
    parts = [float(p) for p in clock.split(":")]
    return parts[-1] + 60 * parts[-2] + (3600 * parts[-3] if len(parts) > 2 else 0)


def cut_frames(events_csv: Path) -> set[int]:
    """The frames of the cut: each ``frame_start`` of an event in the first 10 minutes of its period."""
    with events_csv.open(encoding="utf-8", newline="") as handle:
        return {
            int(row["frame_start"])
            for row in csv.DictReader(handle)
            if row["frame_start"]
            and row["period"]
            and _seconds(row["time_start"]) - NOMINAL_START_S[int(row["period"])] < WINDOW_S
        }


def main(source: Path) -> None:
    frames = cut_frames(HERE / "1886347_dynamic_events.csv")
    periods: set[int] = set()
    with (source / "1886347_tracking_extrapolated.jsonl").open("rb") as src, (HERE / CUT_NAME).open("wb") as out:
        for index, line in enumerate(src):
            record = json.loads(line)
            first_of_period = record["period"] is not None and record["period"] not in periods
            if index == 0 or first_of_period or record["frame"] in frames:
                out.write(line)
            if record["period"] is not None:
                periods.add(record["period"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
