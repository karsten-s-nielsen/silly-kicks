"""Cut the fixture ``idsse_substitution/`` from DFL match J03WMX: a DFL match with a false ``on_pitch`` mark.

The source is match DFL-MAT-J03WMX of the public Sportec Open DFL data set (Bassek et al. 2025, CC BY 4.0). The cut:

- ``events.xml`` and ``info.xml``: the source files, byte for byte.
- ``positions.xml``: each frame of the second half from ``FIRST`` to ``LAST`` (a window of 16 s around the first four
  substitutions of the match), and the first frame of each section in each FrameSet (it gives the period zero). Every
  other frame is left out; each kept frame keeps its attributes and its FrameSet.

Two players of the window are in the positions after their substitution, so the read of the cut has rows with a false
``on_pitch`` mark (ADR-148).

Usage::

    python make_idsse_substitution.py <events.xml> <info.xml> <positions.xml> <out_dir>

The source files are not in the repository; ``README.md`` gives the sha256 of each input and output.
"""

from __future__ import annotations

import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SECTION = "secondHalf"
FIRST, LAST = 124_540, 124_940


def cut(events_path: Path, info_path: Path, positions_path: Path, out_dir: Path) -> None:
    """Write the three fixture files to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(events_path, out_dir / "events.xml")
    shutil.copyfile(info_path, out_dir / "info.xml")

    tree = ET.parse(positions_path)  # noqa: S314  # the provider's public file
    root = tree.getroot()
    first: dict[str, int] = {}
    for frameset in root.iter("FrameSet"):
        section = frameset.get("GameSection", "")
        for frame in frameset.iter("Frame"):
            n = int(frame.get("N", "0"))
            if section not in first or n < first[section]:
                first[section] = n
    for parent in root.iter():
        for frameset in [child for child in parent if child.tag == "FrameSet"]:
            section = frameset.get("GameSection", "")
            for frame in list(frameset):
                n = int(frame.get("N", "0"))
                if not (n == first[section] or (section == SECTION and FIRST <= n <= LAST)):
                    frameset.remove(frame)
            if len(frameset) == 0:
                parent.remove(frameset)
    tree.write(out_dir / "positions.xml", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    cut(*(Path(a) for a in sys.argv[1:5]))
