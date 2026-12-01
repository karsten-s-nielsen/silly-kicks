"""The ``match_context_revision`` gate (ADR-135; spec r15 section 4.14).

The score and phase lookups are inputs of the ghost-GK, ghost-outfield and xCross models, which stamp the revision tag
``match_context_revision``. This gate runs both builders on a fixed probe that exercises each rule the tag names and
fails when the outputs differ from the pin of the current revision. Mutation teeth: one code change per rule turns it
red. The limit that stays: a change the probe does not exercise is not detected.
"""

from __future__ import annotations

import bisect

import pytest

from silly_kicks.tracking import _ghost_gk
from silly_kicks.tracking._feature_contract import REVISION_CONTRACT_KEYS
from tests.tracking._match_context_probe import probe_outputs

#: The probe outputs per revision of ``match_context_revision``.
PINS: dict[float, dict[str, list[float]]] = {
    1.0: {
        "score_diff": [0.0, 1.0, 1.0, 1.0, 0.0, -1.0, -2.0, -2.0, -2.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, -1.0],
        "phase": [0.0, 1.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0],
    },
}


def test_the_lookups_match_the_pin_of_the_current_revision():
    revision = REVISION_CONTRACT_KEYS["match_context_revision"]
    assert revision in PINS, f"no pin for match_context_revision {revision}: add one"
    assert probe_outputs() == PINS[revision], (
        "The score or phase inputs changed. Raise match_context_revision in REVISION_CONTRACT_KEYS "
        "(tracking/_feature_contract.py), add the pin of the new revision here, and refit the ghost-GK, "
        "ghost-outfield and xCross models."
    )


def _shots_only(real):
    from silly_kicks.spadl import config as c

    return lambda a: real(a) & a["type_id"].eq(c.actiontype_id["shot"])


def _time_only_bisect():
    class _B:
        @staticmethod
        def bisect_right(keys, q):
            return bisect.bisect_right(sorted(k[1] for k in keys), q[1])

    return _B()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("bisect", "time_only"),  # the period key
        ("goal_mask", "shots_only"),  # a penalty and a direct free kick are goals
        ("owngoal_mask", "none"),  # an own goal counts for the other team
        ("in_match_mask", "everything"),  # a shoot-out row is no goal (the one rule, spadl._goals)
        ("_running_score_changes", "fallback"),  # the SkillCorner running score and its effect rule
        ("_SET_PIECE_DECAY_SECONDS", 3.0),  # the 10 s window
        ("is_order_only", "never"),  # an "order_only" row opens and ends no window
    ],
)
def test_each_rule_mutation_turns_the_gate_red(monkeypatch, name, value):
    real = getattr(_ghost_gk, name)
    mutant = {
        "time_only": _time_only_bisect(),
        "shots_only": _shots_only(real) if name == "goal_mask" else None,
        "none": lambda a: real(a) & False,
        "fallback": lambda *_a, **_k: None,
        "never": lambda a: real(a) & False,
        "everything": lambda a: real(a) | True,
    }.get(value, value)
    monkeypatch.setattr(_ghost_gk, name, mutant)
    assert probe_outputs() != PINS[REVISION_CONTRACT_KEYS["match_context_revision"]], name
