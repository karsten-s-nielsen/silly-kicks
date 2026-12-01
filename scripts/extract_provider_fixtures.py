"""Build production-shape fixtures for the sportec (IDSSE) and metrica converter tests from the approved sources
(refit spec 5.8b: pining or the staged Hub datasets; the former warehouse query path is gone).

1. IDSSE (Sportec/DFL), match J03WMX (it holds throwOut and punt qualifiers; a public DFL competition identifier, no
   PII): the raw DFL match-information and event files -- the pining cache's copies of the public files -- parsed by
   the library's own ``parse_dfl_match_info`` / ``parse_dfl_events`` (``scripts/build_idsse_per_period_fixture.build``,
   one source for both variants).

   - ``--variant default`` -> every keeper ``Play`` row plus 300 other rows drawn with ``numpy.random.default_rng(42)``,
     ordered by (period, timestamp_seconds, event_id) (``sample_match.parquet``; the contract-test fixture).
   - ``--variant per_period`` -> refused: ``scripts/build_idsse_per_period_fixture.py`` builds the full match.

2. Metrica, ``--variant default`` -> subsets the kloppy-vendored fixture ``tests/datasets/kloppy/metrica_events.json``
   (Metrica Sample Game 2, period 1 only) into the bronze shape. No network. ``--variant per_period`` (Sample Game 1)
   is refused: no approved source holds that match.

The committed fixtures are compared with these builds in ``tests/scripts/test_extract_provider_fixtures.py``: equal,
or each difference has a named cause (the committed idsse sample was drawn from the lakehouse bronze).

Output paths:

- ``--variant default``  -> ``tests/datasets/{provider}/sample_match.parquet``

Usage::

    # Metrica (no source files needed).
    python scripts/extract_provider_fixtures.py --provider metrica

    # IDSSE, from the raw DFL files (e.g. the pining cache's ``idsse/DFL-MAT-J03WMX`` folder).
    python scripts/extract_provider_fixtures.py --provider idsse \
        --match-info idsse_DFL-MAT-J03WMX_metadata.xml --events idsse_DFL-MAT-J03WMX_events.xml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
_IDSSE_OUT = _REPO_ROOT / "tests" / "datasets" / "idsse" / "sample_match.parquet"
_METRICA_OUT = _REPO_ROOT / "tests" / "datasets" / "metrica" / "sample_match.parquet"
_METRICA_KLOPPY_SOURCE = _REPO_ROOT / "tests" / "datasets" / "kloppy" / "metrica_events.json"

# Metrica standard pitch dimensions: the kloppy fixture ships 0-1 normalized coords; the silly-kicks-input bronze
# is 0-105 m by 0-68 m.
_METRICA_PITCH_LENGTH_M = 105.0
_METRICA_PITCH_WIDTH_M = 68.0

#: The non-keeper rows drawn into the IDSSE contract-test fixture, and the draw's seed.
_IDSSE_N_OTHER_ROWS = 300
_IDSSE_SEED = 42


def build_idsse_sample(match_info: Path, events: Path) -> pd.DataFrame:
    """The IDSSE contract-test fixture from the raw DFL files: every keeper ``Play`` row plus ``_IDSSE_N_OTHER_ROWS``
    other rows drawn with ``numpy.random.default_rng(_IDSSE_SEED)``, ordered by (period, timestamp_seconds,
    event_id)."""
    from scripts.build_idsse_per_period_fixture import build

    bronze = build(match_info, events)
    is_gk = ((bronze["event_type"] == "Play") & bronze["play_goal_keeper_action"].notna()).to_numpy(dtype=bool)
    others = np.flatnonzero(~is_gk)
    drawn = np.random.default_rng(_IDSSE_SEED).choice(others, size=min(_IDSSE_N_OTHER_ROWS, len(others)), replace=False)
    rows = np.sort(np.concatenate([np.flatnonzero(is_gk), drawn]))
    return (
        bronze.iloc[rows].sort_values(["period", "timestamp_seconds", "event_id"], kind="stable").reset_index(drop=True)
    )


def _extract_idsse(out_path: Path, *, match_info: Path, events: Path) -> None:
    """Write :func:`build_idsse_sample` of the raw DFL files to ``out_path``."""
    df = build_idsse_sample(match_info, events)
    gk_counts = df.loc[df["play_goal_keeper_action"].notna(), "play_goal_keeper_action"].value_counts().to_dict()
    print(f"event_type counts: {df['event_type'].value_counts().to_dict()}")
    print(f"play_goal_keeper_action counts: {gk_counts}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, compression="snappy", index=False)
    print(f"Wrote {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB, {len(df)} rows)")


def _extract_metrica(out_path: Path) -> None:
    """Subset the kloppy-vendored Metrica fixture and convert to bronze shape.

    Source: ``tests/datasets/kloppy/metrica_events.json`` (Metrica Sample
    Game 2, public open-data, CC-BY-NC). Subsets the first ~300 events with
    deterministic ordering and converts to bronze schema.
    """
    if not _METRICA_KLOPPY_SOURCE.exists():
        print(f"ERROR: kloppy source not found at {_METRICA_KLOPPY_SOURCE}", file=sys.stderr)
        sys.exit(1)

    with open(_METRICA_KLOPPY_SOURCE, encoding="utf-8") as f:
        raw = json.load(f)

    events_raw = raw.get("data", raw if isinstance(raw, list) else [])

    subset = []
    for ev in events_raw:
        if len(subset) >= 300:
            break
        if not isinstance(ev, dict):
            continue
        subset.append(ev)

    bronze_rows = []
    for i, ev in enumerate(subset):
        typ_raw = ev.get("type")
        typ = typ_raw.get("name") if isinstance(typ_raw, dict) else typ_raw

        sub = ev.get("subtypes") or ev.get("subtype")
        if isinstance(sub, list):
            sub = sub[0].get("name") if (sub and isinstance(sub[0], dict)) else (sub[0] if sub else None)
        elif isinstance(sub, dict):
            sub = sub.get("name")

        period_raw = ev.get("period")
        period = period_raw.get("id") if isinstance(period_raw, dict) else (period_raw or 1)

        start_obj = ev.get("start") or {}
        end_obj = ev.get("end") or {}
        start_time = start_obj.get("time", 0.0) if isinstance(start_obj, dict) else 0.0
        end_time = end_obj.get("time", start_time) if isinstance(end_obj, dict) else start_time

        # kloppy metrica_events.json uses "from" for the event actor and
        # "to" for the target -- NOT "player". Each is a dict with "id" and
        # "name" keys.
        from_obj = ev.get("from") or {}
        player = from_obj.get("id") if isinstance(from_obj, dict) else from_obj

        team_obj = ev.get("team") or {}
        team = team_obj.get("id") if isinstance(team_obj, dict) else team_obj

        # Skip rows with no actor -- they're informational events (substitutions,
        # set-piece markers, etc.) that the SPADL converter would drop anyway,
        # and they break the cross-provider parity test's GK-detection heuristic.
        if not player:
            continue

        # Defensive coord extraction with provider-frame -> SPADL-frame
        # rescale. kloppy's metrica_events.json ships 0-1 normalized coords
        # (Metrica's native frame); the silly-kicks-input bronze schema is
        # 0-105 / 0-68 (matches both per_period_match.parquet and the
        # lakehouse adapter ``adapt_metrica_events_for_silly_kicks``). When
        # a coord is missing, fall back to SPADL midfield (52.5, 34.0).
        def _coord_x(obj: object) -> float:
            if not isinstance(obj, dict):
                return _METRICA_PITCH_LENGTH_M / 2
            v = obj.get("x")
            if v is None:
                return _METRICA_PITCH_LENGTH_M / 2
            return float(v) * _METRICA_PITCH_LENGTH_M

        def _coord_y(obj: object) -> float:
            if not isinstance(obj, dict):
                return _METRICA_PITCH_WIDTH_M / 2
            v = obj.get("y")
            if v is None:
                return _METRICA_PITCH_WIDTH_M / 2
            return float(v) * _METRICA_PITCH_WIDTH_M

        start_x = _coord_x(start_obj)
        start_y = _coord_y(start_obj)
        end_x = _coord_x(end_obj) if (isinstance(end_obj, dict) and end_obj.get("x") is not None) else start_x
        end_y = _coord_y(end_obj) if (isinstance(end_obj, dict) and end_obj.get("y") is not None) else start_y

        bronze_rows.append(
            {
                "match_id": "metrica_sample_game_2",
                "event_id": i,
                "type": str(typ).upper() if typ else "GENERIC",
                "subtype": str(sub).upper() if sub else None,
                "period": int(period),  # type: ignore[reportArgumentType]
                "start_time_s": float(start_time),
                "end_time_s": float(end_time),
                "player": str(player) if player else None,
                "team": str(team) if team else None,
                "start_x": float(start_x),
                "start_y": float(start_y),
                "end_x": float(end_x),
                "end_y": float(end_y),
            }
        )

    df = pd.DataFrame(bronze_rows)
    print(f"Subsetted {len(df)} Metrica events from kloppy fixture")
    print(f"type counts: {df['type'].value_counts().to_dict()}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, compression="snappy", index=False)
    size_kb = out_path.stat().st_size / 1024
    print(f"Wrote {out_path.name} ({size_kb:.1f} KB, {len(df)} rows)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        choices=["idsse", "metrica", "all"],
        default="all",
        help="Which provider's fixture to (re)build.",
    )
    parser.add_argument(
        "--variant",
        choices=["default", "per_period"],
        default="default",
        help="'default' produces the small contract-test fixture (sample_match.parquet); 'per_period' is refused "
        "(the idsse full match is scripts/build_idsse_per_period_fixture.py; Metrica Sample Game 1 has no approved "
        "source).",
    )
    parser.add_argument("--match-info", type=Path, default=None, help="idsse: raw DFL match-information XML of J03WMX")
    parser.add_argument("--events", type=Path, default=None, help="idsse: raw DFL event XML of J03WMX")
    args = parser.parse_args()
    if args.variant == "per_period" and args.provider in ("idsse", "all"):
        # the idsse full-match fixture is the library parser's output on the public raw files; the lakehouse
        # bronze that this path pulled had no penalty outcome. Refused before any work.
        parser.error(
            "the idsse per_period fixture is built by scripts/build_idsse_per_period_fixture.py from the public "
            "raw DFL files; this script no longer writes it"
        )
    if args.variant == "per_period":
        parser.error(
            "the metrica per_period fixture (Sample Game 1) has no approved source (pining or the staged Hub "
            "datasets); tests/datasets/metrica/per_period_match.parquet stays as committed"
        )
    if args.provider in ("idsse", "all"):
        for path in (args.match_info, args.events):
            if path is None or not path.is_file():
                parser.error(f"idsse needs the raw DFL files (--match-info, --events); not found: {path}")
        _extract_idsse(_IDSSE_OUT, match_info=args.match_info, events=args.events)
    if args.provider in ("metrica", "all"):
        _extract_metrica(_METRICA_OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
