"""The bridge check on held matches: each stage for each match, side by side.

Usage: python -I -B run.py OLD_TREE NEW_TREE RAW_FOLDER WORK_FOLDER OUT_FOLDER [MATCH ...]

OLD_TREE is a checkout of the tag v4.157.0, and NEW_TREE one with the bridge (ADR-145). RAW_FOLDER holds the raw files
as the pining loader caches them, ``<provider>/<match>/``. With no MATCH the whole sample runs. A match whose result is
in OUT_FOLDER does not run again. Each match uses one of the folders ``WORK_FOLDER/slot<n>``, and it writes over what it
finds there.

The sample has 47 matches: 10 of Gradient Sports, 7 of DFL, 30 of SkillCorner. SkillCorner 1666921 is the 48th: the ten
matches of the features include it. The other public functions run on five matches.
"""

# ruff: noqa: S603 -- it starts this folder's own scripts
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE = {
    "gradientsports": "10506 10517 10513 3815 3823 3831 3838 3846 3853 10504",
    "idsse": " ".join(f"DFL-MAT-J03{m}" for m in "WMX WN1 WOH WOY WPY WQQ WR9".split()),
    "skillcorner": "1242274 1969492 2054731 1666921 1534700 1681564 1738618 1800191 1846874 1889313 1913641 1939712 "
    "1997066 2004172 2007191 2010323 2012598 2016514 2027016 2030627 2032217 2034619 2037363 2040051 2044494 2046068 "
    "2047397 2048681 2049384 2050968 2052201",
}
FEATURES = "3815 10506 10513 10517 DFL-MAT-J03WMX DFL-MAT-J03WN1 1242274 2054731 1666921 1969492".split()
PUBLIC = "10513 10517 DFL-MAT-J03WMX 1242274 1969492".split()
SIDES = {  # the library and the frames of each side of stage 2
    "old": ("old", "released"),
    "new": ("new", "bridged"),
    "edits": ("new", "released"),
    "proof": ("new", "proof"),
}
SLOTS = 8
MEMORY = 18  # units of about 5 GB
NEEDS = {"gradientsports": 3, "idsse": 2, "skillcorner": 1}


class Memory:
    """Let a program start only while the programs that run leave enough memory for it."""

    def __init__(self, units: int) -> None:
        self.free, self.turn = units, threading.Condition()

    def run(self, units: int, command: list[str], log: Path) -> None:
        with self.turn:
            self.turn.wait_for(lambda: self.free >= units)
            self.free -= units
        try:
            threads = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"), "2")
            with open(log, "w", encoding="utf-8") as fh:
                subprocess.run(command, check=True, stderr=fh, stdout=fh, env={**os.environ, **threads})
        finally:
            with self.turn:
                self.free += units
                self.turn.notify_all()


def together(calls: list[tuple]) -> None:
    """Make the calls side by side, wait for all, and raise the first error."""
    with ThreadPoolExecutor(len(calls)) as pool:
        futures = [pool.submit(*call) for call in calls]
    for future in futures:
        future.result()


def main() -> None:
    trees, raw = {"old": sys.argv[1], "new": sys.argv[2]}, Path(sys.argv[3])
    work, out, wanted = Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6:]
    sample = [(p, m) for p, names in SAMPLE.items() for m in names.split() if not wanted or m in wanted]
    memory, slots = Memory(MEMORY), queue.SimpleQueue()
    for n in range(SLOTS):
        slots.put(work / f"slot{n}")

    def one(job) -> str:
        provider, match = job
        result = out / f"{provider}_{match}.json"
        if result.exists():
            return f"{provider} {match} is there"
        slot, start = slots.get(), time.time()
        logs = work / "logs" / match
        logs.mkdir(parents=True, exist_ok=True)

        def stage(script, name, *args) -> None:
            command = [sys.executable, "-I", "-B", str(HERE / script), *map(str, args)]
            memory.run(NEEDS[provider], command, logs / f"{name}.log")

        try:
            groups = ["all", *(["features"] if match in FEATURES else []), *(["public"] if match in PUBLIC else [])]
            frames = slot / "frames"
            where = (provider, raw / provider / match, frames)
            loads = [("released", "old"), ("bridged", "new"), ("proof", "new")]
            together([(stage, "frames.py", side, trees[tree], side, *where) for side, tree in loads])
            calls = []
            for side, (tree, source) in SIDES.items():
                to = (provider, slot / "results" / side)
                for group in groups:
                    table = frames / f"{source}.pkl"
                    calls.append((stage, "results.py", f"{side}-{group}", trees[tree], table, *to, group))
            together(calls)
            here = (trees["new"], provider, raw / provider / match)
            stage("store.py", "store", *here, work / "stores", slot / "store.json")
            stage("compare.py", "compare", trees["new"], provider, match, slot, result, *groups)
        finally:
            slots.put(slot)
        return f"{provider} {match} {round(time.time() - start)} s"

    with ThreadPoolExecutor(SLOTS) as pool:
        for future in [pool.submit(one, job) for job in sample]:
            try:
                print(future.result(), flush=True)
            except Exception as error:
                print("FAILED", error, flush=True)


if __name__ == "__main__":
    main()
