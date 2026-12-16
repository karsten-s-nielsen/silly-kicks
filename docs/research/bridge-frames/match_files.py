"""The raw files of one match, by the names that the pining loader gives them in its cache."""

from __future__ import annotations

from pathlib import Path

ROLES = {
    "skillcorner": {
        "metadata": ("_metadata.json", "_match.json"),
        "tracking": ("_tracking.parquet", "_tracking_extrapolated.jsonl"),
        "events": ("_events.parquet", "_dynamic_events.csv"),
    },
    "idsse": {"events": ("_events.xml",), "metadata": ("_metadata.xml",), "tracking": ("_tracking.xml",)},
    "gradientsports": {
        "events": ("_events.json",),
        "metadata": ("_metadata.json",),
        "roster": ("_roster.json",),
        "tracking": ("_tracking.jsonl.bz2",),
    },
}


def match_files(provider: str, folder: Path) -> dict[str, str]:
    """``{role: path}`` of the raw files of one match. The first name that exists wins."""
    return {
        role: next(str(p) for end in ends for p in sorted(folder.glob(f"*{end}")))
        for role, ends in ROLES[provider].items()
    }
