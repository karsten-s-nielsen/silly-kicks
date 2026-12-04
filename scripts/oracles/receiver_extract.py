"""The receiver-loop oracle at production scale (refit spec 5.8 and 9): every unit of the staged tracking dataset,
each game of it through the reference receiver loops and the live ones -- the trajectory weak labels, and the
candidate rows of both labeling strategies for the public feature set and, where the frames carry velocity, the
owner feature set.
"""

from __future__ import annotations

from typing import Any

from scripts.oracles.tracking_families import refs  # the staged units of the family oracles


def load(ref, ctx) -> tuple:
    """``(unit, games)``: each game of the unit as (actions, frames)."""
    from scripts.oracles.tracking_families import games_of

    return ref.stem, games_of(ref, ctx)


def _run(games, weak_labels, candidate_rows) -> list[Any]:
    out = []
    for actions, frames in games:
        has_velocity = "vx" in frames.columns and frames["vx"].notna().any()
        rows = {
            (feature_set, strategy): candidate_rows(
                actions, frames, feature_set=feature_set, labeling_strategy=strategy
            )
            for feature_set in ("public", *(("owner",) if has_velocity else ()))
            for strategy in ("id", "trajectory")
        }
        out.append((weak_labels(actions, frames), rows))
    return out


def old(unit, games) -> list:
    from tests.oracles._reference.receiver_extract import (
        extract_candidate_rows_reference,
        trajectory_weak_labels_reference,
    )

    return _run(games, trajectory_weak_labels_reference, extract_candidate_rows_reference)


def new(unit, games) -> list:
    from scripts._receiver_validation import trajectory_weak_labels
    from scripts.train_receiver_model import extract_candidate_rows

    return _run(games, trajectory_weak_labels, extract_candidate_rows)


__all__ = ["load", "new", "old", "refs"]
