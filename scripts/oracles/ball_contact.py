"""The contact-detection oracle at production scale (refit spec 5.8b and 9): every game of every staged unit,
its staged frames through ``detect_ball_contacts`` of the reference (the per-candidate ``RowGroups.get`` slice, after
the overhead rule) and of the library (the per-candidate array slice by ``RowGroups.positions``), compared bit for bit.

    python -m scripts.oracles.run_oracle --oracle ball_contact --dataset <the staged dataset> --data-root <its root> \
        --store <store> --run-all --workers K --allow-dirty

A unit is one staged unit of the tracking dataset (``scripts/oracles/tracking_families.py`` refs and games).
"""

from __future__ import annotations

from typing import Any


def refs(ctx) -> list[Any]:
    from scripts.oracles.tracking_families import refs as staged_refs

    return staged_refs(ctx)


def load(ref, ctx) -> tuple:
    """``(unit, [frames of each game])``."""
    from scripts.oracles.tracking_families import games_of

    return ref.stem, [frames for _actions, frames in games_of(ref, ctx)]


def old(unit, games) -> list:
    from tests.oracles._reference.ball_contact import detect_ball_contacts

    return [detect_ball_contacts(frames) for frames in games]


def new(unit, games) -> list:
    from silly_kicks.tracking import detect_ball_contacts

    return [detect_ball_contacts(frames) for frames in games]
