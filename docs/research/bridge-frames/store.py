"""The store of the typed tables on one match: are the frames of a stored load the frames of a new conversion?

Usage: python -I -B store.py TREE PROVIDER MATCH_FOLDER WORK_FOLDER OUT_FILE

Three whole loads (the actions, the frames, the preprocess step) through the loader's own build function, with one new
empty store folder:

1. ``conversion``: the typed reader converts the raw files, and the store is written;
2. ``store_from_disk``: the same load again, after the pages of the raw files and of the store left the memory;
3. ``store_from_memory``: once more.

The frames and the actions of 2 and 3 must be equal to the ones of 1: each value, each type, each row in its place.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

TREE, PROVIDER, FOLDER, WORK, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
sys.path[:0] = [TREE, f"{TREE}/scripts", str(Path(__file__).resolve().parent)]
warnings.simplefilter("ignore")

import pandas as pd  # noqa: E402
from match_files import match_files  # noqa: E402

from scripts import _loader_pining as loader  # noqa: E402
from scripts import _typed_store as typed_store  # noqa: E402
from silly_kicks.tracking.frame_checks import validate_keeper_count  # noqa: E402

WORK.mkdir(parents=True, exist_ok=True)
store = Path(tempfile.mkdtemp(prefix=f"{FOLDER.name}-", dir=WORK))
files = match_files(PROVIDER, FOLDER)
conversions = []
read = typed_store._read


def counted(*args, **kwargs):
    conversions.append(1)
    return read(*args, **kwargs)


def out_of_memory(paths) -> None:
    """Ask the system to drop the pages of these files, so that the next load reads them from the disk."""
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def whole_load():
    start = time.perf_counter()
    actions, frames = loader._build_match(PROVIDER, FOLDER.name, files, None, store=store)[:2]
    return actions, frames, round(time.perf_counter() - start, 1)


typed_store._read = counted
out: dict = {"seconds": {}, "conversions": []}
first = None
for name in ("conversion", "store_from_disk", "store_from_memory"):
    if name == "store_from_disk":
        out_of_memory([*files.values(), store / typed_store.STORE_FILE])
    actions, frames, out["seconds"][name] = whole_load()
    out["conversions"].append(len(conversions))
    if first is None:
        first = (actions, frames)
        continue
    for one, other in zip(first, (actions, frames), strict=True):
        pd.testing.assert_frame_equal(one, other, check_exact=True)
out["equal"] = True  # assert_frame_equal raises on the first difference
out["ok"] = out["conversions"] == [1, 1, 1]
out["rows"] = len(first[1])
out["store_mb"] = round((store / typed_store.STORE_FILE).stat().st_size / 1e6, 1)
start = time.perf_counter()
validate_keeper_count(first[1])
out["seconds"]["of_these_the_keeper_count"] = round(time.perf_counter() - start, 2)
OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
