"""The ELASTIC alignment oracle at production scale (refit spec 9): every idsse match of the stage of record,
its actions and frames through ``sync_action_times`` -- the old side with the elastic-sync reference
``align_events_to_frames`` (the branch's ``_elastic_sync.py`` after the action-time repair and before its
canonicalization, test-only) bound where ``sync_action_times`` calls it, the new side with the library's -- so each side
aligns exactly the rows and frames ``sync_action_times`` hands it. The whole ``sync_action_times`` output is compared.
"""

from __future__ import annotations

from unittest import mock


def refs(ctx) -> list:
    from scripts.oracles.tracking_families import refs as staged_refs

    return [r for r in staged_refs(ctx) if r.source_provider in ("idsse", "sportec")]


def load(ref, ctx) -> tuple:
    """``(unit, actions, frames)``: the unit's actions and frames as staged."""
    from scripts.oracles.action_time import load as staged

    return staged(ref, ctx)


def old(unit, actions, frames):
    from silly_kicks.tracking import _action_time, sync_action_times
    from tests.oracles._reference.elastic_sync import align_events_to_frames as reference

    with mock.patch.object(_action_time, "align_events_to_frames", reference):
        return sync_action_times(actions, frames)


def new(unit, actions, frames):
    from silly_kicks.tracking import sync_action_times

    return sync_action_times(actions, frames)
