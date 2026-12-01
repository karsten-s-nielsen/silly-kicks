"""Build ``tests/datasets/idsse/per_period_match.parquet`` from the raw public DFL files of match J03WMX.

The source is the public match J03WMX of Bassek, Rein, Weber and Memmert (2025), "An integrated dataset of
spatiotemporal and event data in elite soccer", Scientific Data 12, 195 (figshare doi:10.6084/m9.figshare.28196177,
CC BY 4.0; see NOTICE). The fixture is this library's own parser output: ``parse_dfl_match_info`` and
``parse_dfl_events``, written as it is, with no step after the parse, so ``match_id`` is the parser's ``J03WMX``.
It replaces the earlier fixture, which was the lakehouse bronze pulled through Databricks: that parser did not read
the outcome of a penalty's nested shot. ``tests/datasets/idsse/README.md`` records the raw files (name, size,
md5, sha256) and the sha256 of the built file.

Usage::

    python scripts/build_idsse_per_period_fixture.py \\
        --match-info DFL_02_01_matchinformation_DFL-COM-000001_DFL-MAT-J03WMX.xml \\
        --events DFL_03_02_events_raw_DFL-COM-000001_DFL-MAT-J03WMX.xml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUT = _REPO_ROOT / "tests" / "datasets" / "idsse" / "per_period_match.parquet"
_MATCH_ID = "J03WMX"


def build(match_info: Path, events: Path) -> pd.DataFrame:
    """The parser's bronze of the match, as it is."""
    from silly_kicks.providers.sportec import parse_dfl_events, parse_dfl_match_info

    info = parse_dfl_match_info(str(match_info))
    return parse_dfl_events(str(events), match_info=info, match_id=_MATCH_ID)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--match-info", type=Path, required=True, help="raw DFL match-information XML of J03WMX")
    parser.add_argument("--events", type=Path, required=True, help="raw DFL event XML of J03WMX")
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT, help=f"output parquet (default: {_DEFAULT_OUT})")
    args = parser.parse_args(argv)
    for path in (args.match_info, args.events):
        if not path.is_file():
            parser.error(f"raw file not found: {path}")
    bronze = build(args.match_info, args.events)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bronze.to_parquet(args.out, index=False)
    print(f"wrote {args.out} ({len(bronze)} events, {bronze.shape[1]} columns)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
