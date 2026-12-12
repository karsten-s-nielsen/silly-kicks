"""Merge the per-shard pytest-split duration slices of one CI run into one ``.test_durations``.

Every sharded ``pytest`` step in ``.github/workflows/ci.yml`` (the ``test`` matrix and the ``slow``
job) runs with ``--store-durations --clean-durations``. Each shard thus writes the durations of only
the tests that it ran, and uploads that slice. The ``durations-merge`` job downloads the slices and
runs this script. The result is the ``test-durations-blended`` artifact of the run.

The blend is leg-aware (ADR-074):

- A matrix test takes the MAXIMUM over the matrix legs that ran it. The windows leg binds (about
  2.4 times ubuntu), so its weights balance the slowest leg.
- A ``slow`` test takes the value of the ``slow`` job, which runs only on ubuntu.

Commit the artifact as ``.test_durations`` when ``tests/test_ci_durations_coverage_wired.py`` asks for
a refresh. No serial capture job is necessary: the shards measure themselves, on their own runners,
with no extra wall-clock time.

Usage::

    python scripts/merge_test_durations.py --matrix-dir DIR --slow-dir DIR \\
        --expect-matrix 48 --expect-slow 6 --committed .test_durations --out .test_durations
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Iterable, Mapping

#: The file name that pytest-split writes and that ``actions/upload-artifact`` keeps.
SLICE_NAME = ".test_durations"


class MergeError(ValueError):
    """A slice set that cannot give a complete, trustworthy ``.test_durations``."""


def load_durations(path: pathlib.Path) -> dict[str, float]:
    """One duration file as ``{node ID: seconds}``; an empty file or a non-mapping is refused."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise MergeError(f"{path}: empty or not a mapping (a shard recorded no durations)")
    return {str(k): float(v) for k, v in data.items()}


def load_slices(root: pathlib.Path) -> list[dict[str, float]]:
    """Every ``.test_durations`` slice under ``root``, one per artifact folder, in path order."""
    return [load_durations(path) for path in sorted(root.rglob(SLICE_NAME))]


def _max_union(slices: Iterable[Mapping[str, float]]) -> dict[str, float]:
    merged: dict[str, float] = {}
    for part in slices:
        for nodeid, seconds in part.items():
            merged[nodeid] = max(seconds, merged.get(nodeid, seconds))
    return merged


def merge(
    matrix: list[dict[str, float]],
    slow: list[dict[str, float]],
    *,
    expect_matrix: int,
    expect_slow: int,
    committed: Mapping[str, float],
) -> dict[str, float]:
    """Blend the matrix slices (maximum over legs) and the slow slices into one duration map.

    Raises :class:`MergeError` when a slice is missing (the counts are not the expected ones), when a slice
    equals ``committed`` (its shard stopped before pytest's session end, so pytest-split wrote nothing and
    the upload carried the committed file), or when a node ID is in both a matrix slice and a slow slice
    (the two selections are disjoint by marker).
    """
    if len(matrix) != expect_matrix:
        raise MergeError(f"{len(matrix)} matrix slices, expected {expect_matrix} (a shard did not upload)")
    if len(slow) != expect_slow:
        raise MergeError(f"{len(slow)} slow slices, expected {expect_slow} (a slow shard did not upload)")
    stale = sum(1 for part in (*matrix, *slow) if part == committed)
    if stale:
        raise MergeError(f"{stale} slice(s) equal the committed file (a shard stopped before it wrote its durations)")
    matrix_map = _max_union(matrix)
    slow_map = _max_union(slow)
    both = sorted(matrix_map.keys() & slow_map.keys())
    if both:
        raise MergeError(f"{len(both)} node(s) in both a matrix and a slow slice, e.g. {both[:3]}")
    return {**matrix_map, **slow_map}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--matrix-dir", type=pathlib.Path, required=True)
    parser.add_argument("--slow-dir", type=pathlib.Path, required=True)
    parser.add_argument("--expect-matrix", type=int, required=True)
    parser.add_argument("--expect-slow", type=int, required=True)
    parser.add_argument("--committed", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        # Read the committed file first: `--out` can be the same path.
        committed = load_durations(args.committed)
        merged = merge(
            load_slices(args.matrix_dir),
            load_slices(args.slow_dir),
            expect_matrix=args.expect_matrix,
            expect_slow=args.expect_slow,
            committed=committed,
        )
    except MergeError as exc:
        print(f"::error::durations merge failed: {exc}", file=sys.stderr)
        return 1
    # The layout of the committed file: one line, sorted keys, no spaces, no trailing newline. A commit of the
    # artifact then diffs as one line, and pytest-split reads it as JSON like any other layout.
    args.out.write_text(json.dumps(merged, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    print(f"OK: {len(merged)} test durations written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
