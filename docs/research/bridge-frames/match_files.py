"""The raw files of one match, by the names that the pining loader gives them in its cache, and the stamp of a run."""

from __future__ import annotations

import contextlib
import sys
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


def run_stamp(tree: Path) -> dict:
    """``run_commit`` and ``run_tree_dirty`` of the checkout that ran, as each committed research result has them."""
    sys.path.insert(0, str(tree))
    from scripts._provenance import git_provenance

    with contextlib.chdir(tree):
        found = git_provenance()
    return {"run_commit": found["commit"], "run_tree_dirty": found["dirty"]}
