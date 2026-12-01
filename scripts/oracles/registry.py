"""The oracle registry (refit spec 9): for each optimization, its old implementation (a test-only reference copied
from ``main`` at 6eee84ce into ``tests/oracles/_reference/``), its new one, and the input it is compared on.

Each entry names callables as ``"module:function"``: ``refs(ctx)`` lists the production units (the staged matches of
the oracle's dataset), ``load(ref, ctx)`` builds one unit's input as ``(unit, *args)``, and ``old(*input)`` /
``new(*input)`` give the two outputs that ``compare.first_difference`` checks bit for bit.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Callable
from typing import Any


@dataclasses.dataclass(frozen=True)
class OracleSpec:
    """``old`` is a ``"module:function"`` in the tree, or -- when ``entry`` is set -- an old COMMIT whose whole
    checkout runs ``entry`` (``"package.module.function"``) in a process of its own (``--old-checkout``)."""

    name: str
    old: str
    new: str
    refs: str
    load: str
    entry: str | None = None


def _entry(name: str, module: str) -> OracleSpec:
    """An oracle whose ``refs``, ``load``, ``old`` and ``new`` live in ``scripts/oracles/<module>.py``."""
    m = f"scripts.oracles.{module}"
    return OracleSpec(name, f"{m}:old", f"{m}:new", f"{m}:refs", f"{m}:load")


def _family_entry(name: str) -> OracleSpec:
    """A ``run_tracking_features`` family oracle of ``scripts/oracles/tracking_families.py``."""
    m = "scripts.oracles.tracking_families"
    return OracleSpec(name, f"{m}:old_{name}", f"{m}:new_{name}", f"{m}:refs", f"{m}:load")


#: One entry per ``tests/oracles/_reference/<name>.py`` (the optimizations of refit spec 5.3 and 5.8b), plus
#: ``obso_reuse`` (the PAUSA family's reuse of the OBSO columns: its old side is the producer without the reuse).
ORACLES: dict[str, OracleSpec] = {
    "ghost_gk_features": _entry("ghost_gk_features", "ghost_gk_features"),
    "dfl_positions": _entry("dfl_positions", "dfl_positions"),
    "receiver_extract": _entry("receiver_extract", "receiver_extract"),
    "chronological_strength": _entry("chronological_strength", "chronological_strength"),
    "win_probability_fit": _entry("win_probability_fit", "win_probability_fit"),
    "elastic_sync": _entry("elastic_sync", "h15_elastic"),
    "kalman_ca": _entry("kalman_ca", "kalman_ca"),
    "ball_contact": _entry("ball_contact", "ball_contact"),  # one extract per match
    "nearest_frame": _entry("nearest_frame", "nearest_frame"),  # one extract per match
    # the old branch's implementation is the oracle, run from its checkout.
    "action_time": OracleSpec(
        "action_time",
        old="d6bb375b",
        new="scripts.oracles.action_time:new",
        refs="scripts.oracles.action_time:refs",
        load="scripts.oracles.action_time:load",
        entry="silly_kicks.tracking.sync_action_times",
    ),
    **{
        name: _family_entry(name)
        for name in (
            "pitch_control_cache",
            "player_lookup",
            "needleman_wunsch",
            "xt_values_at_points",
            "opponents_within",
            "obso_lookup",
            "obso_reuse",
            "player_influence",
        )
    },
}


def resolve(target: str) -> Callable[..., Any]:
    """The callable named ``"module:function"``."""
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


def spec(name: str) -> OracleSpec:
    try:
        return ORACLES[name]
    except KeyError:
        raise KeyError(f"no oracle {name!r}; the registered ones are {sorted(ORACLES)}") from None
