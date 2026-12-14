"""Cut the T10 orientation fixture ``idsse_t10/`` from DFL match J03WN1 (ADR-142).

The source is match DFL-MAT-J03WN1 of the public Sportec Open DFL data set (Bassek et al. 2025, CC BY 4.0). The cut:

- ``events.xml`` and ``info.xml``: the source files, byte for byte.
- ``positions.xml``: for each event with a time, each ball frame within 0.04 s of its ``EventTime`` (the frames that
  the T10 pairing can pick), and the first frame of each section over every FrameSet (it gives the period zero).
  Every other frame is left out; each kept frame keeps its attributes and its FrameSet.

Usage::

    python make_idsse_t10.py <events.xml> <info.xml> <positions.xml> <out_dir>

The source files are not in the repository; ``README.md`` gives the sha256 of each input and output.
"""

from __future__ import annotations

import bisect
import shutil
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

WINDOW_S = 0.04


def _seconds(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def _event_times(events_path: Path) -> list[float]:
    times = []
    for _, element in ET.iterparse(events_path, events=("end",)):  # noqa: S314  # the provider's public file
        if element.tag == "Event":
            text = element.get("EventTime")
            if text:
                times.append(_seconds(text))
            element.clear()
    return sorted(times)


def _near_an_event(t: float, times: list[float]) -> bool:
    i = bisect.bisect_left(times, t)
    return any(0 <= j < len(times) and abs(times[j] - t) <= WINDOW_S for j in (i - 1, i))


def cut(events_path: Path, info_path: Path, positions_path: Path, out_dir: Path) -> None:
    """Write the three fixture files to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(events_path, out_dir / "events.xml")
    shutil.copyfile(info_path, out_dir / "info.xml")
    times = _event_times(events_path)

    tree = ET.parse(positions_path)  # noqa: S314  # the provider's public file
    root = tree.getroot()
    framesets = list(root.iter("FrameSet"))
    first: dict[str, int] = {}
    for frameset in framesets:
        section = frameset.get("GameSection", "")
        for frame in frameset.iter("Frame"):
            n = int(frame.get("N", "0"))
            if section not in first or n < first[section]:
                first[section] = n
    for parent in root.iter():
        for frameset in [child for child in parent if child.tag == "FrameSet"]:
            section = frameset.get("GameSection", "")
            is_ball = frameset.get("TeamId") == "BALL"
            for frame in list(frameset):
                keep = int(frame.get("N", "0")) == first[section] or (
                    is_ball and _near_an_event(_seconds(frame.get("T", "")), times)
                )
                if not keep:
                    frameset.remove(frame)
            if len(frameset) == 0:
                parent.remove(frameset)
    tree.write(out_dir / "positions.xml", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    cut(*(Path(a) for a in sys.argv[1:5]))
