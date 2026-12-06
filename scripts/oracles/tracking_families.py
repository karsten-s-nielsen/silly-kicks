"""The ``run_tracking_features`` family oracles at production scale (refit spec 5.8b and 9): every unit of the
staged tracking dataset, each game of it run through one family live and with that optimization's reference functions
patched back in. The output compared is the enriched actions and the family status of each game.

Each oracle of :data:`FAMILY_ORACLES` names its family (or families) and its patches as ``(target, attribute,
reference)`` dotted names; :func:`old_<name>` and :func:`new_<name>` are its two sides. The inputs every side shares:
a fixed xT that varies on both axes and an ``xg`` column on shots (the oracle compares two implementations, so any
fitted surface serves; it does not measure the features).
"""

from __future__ import annotations

import contextlib
import importlib
from typing import Any
from unittest import mock

#: name -> (families, patches). A patch is (target module or "module:Class", attribute, "module:reference").
FAMILY_ORACLES: dict[str, tuple[tuple[str, ...], tuple[tuple[str, str, str], ...]]] = {
    "pitch_control_cache": (
        ("add_pitch_control",),
        (
            (
                "silly_kicks.tracking.pitch_control._cache:PitchControlCache",
                "_key",
                "tests.oracles._reference.pitch_control_cache:key_reference",
            ),
        ),
    ),
    "player_lookup": (
        ("add_player_influence",),
        (
            (
                "silly_kicks.tracking.pitch_control._surface:PitchControlSurface",
                "player_surface",
                "tests.oracles._reference.player_lookup:player_surface_reference",
            ),
            (
                "silly_kicks.tracking.pitch_control._surface:PitchControlSurface",
                "player_share",
                "tests.oracles._reference.player_lookup:player_share_reference",
            ),
        ),
    ),
    "needleman_wunsch": (
        ("add_elastic_sync",),
        (
            (
                "silly_kicks.tracking._elastic_sync",
                "_needleman_wunsch",
                "tests.oracles._reference.needleman_wunsch:needleman_wunsch_reference",
            ),
        ),
    ),
    "xt_values_at_points": (
        ("add_cover_shadows",),
        (
            (
                "silly_kicks.xthreat",
                "values_at_points",
                "tests.oracles._reference.xt_values_at_points:values_at_points_reference",
            ),
        ),
    ),
    "opponents_within": (
        ("add_defensive_credit",),
        (
            (
                "silly_kicks.tracking.defensive_credit._resolution",
                "opponents_within",
                "tests.oracles._reference.opponents_within:opponents_within_reference",
            ),
        ),
    ),
    "obso_lookup": (
        ("add_obso",),
        (
            (
                "silly_kicks.tracking.features",
                "_precompute_obso_lookup",
                "tests.oracles._reference.obso_lookup:precompute_obso_lookup_reference",
            ),
        ),
    ),
    "obso_reuse": (
        ("add_obso", "add_pausa"),
        (("silly_kicks.tracking._run_features", "_REUSED_COLUMNS", "builtins:dict"),),  # {}: no reuse
    ),
    "player_influence": (
        ("add_player_influence",),
        (
            (
                "silly_kicks.tracking._player_influence",
                "compute_player_influence",
                "tests.oracles._reference.player_influence:compute_player_influence_reference",
            ),
        ),
    ),
}


def _resolve(target: str) -> Any:
    module, _, attr = target.partition(":")
    obj = importlib.import_module(module)
    return getattr(obj, attr) if attr else obj


def _reference(target: str) -> Any:
    if target == "builtins:dict":
        return {}
    ref = _resolve(target)
    return staticmethod(ref) if target.endswith(":key_reference") else ref  # `_key` is a staticmethod


def _xt():
    import numpy as np

    from silly_kicks.xthreat import ExpectedThreat

    xt = ExpectedThreat(l=16, w=12)
    xt.xT = np.outer(np.linspace(1.0, 2.0, 12), np.linspace(0.01, 0.4, 16))
    return xt


def refs(ctx) -> list[Any]:
    from scripts.train_ghost_gk import _refs

    return list(_refs(ctx))


def games_of(ref, ctx) -> list[tuple]:
    """Each game of a staged unit as (actions, frames), in game order; a unit without actions has none."""
    from scripts._driver_sources import read_dataset_parquet
    from scripts.train_ghost_gk import _root
    from silly_kicks.id_compat import ids_match

    root = _root(ctx)
    frames = read_dataset_parquet(root / ref.files[0])
    apath = root / ref.files[1]
    if not apath.exists():
        return []
    actions = read_dataset_parquet(apath)
    games = []
    for game_id in sorted(frames["game_id"].unique()):
        g_actions = actions[ids_match(actions["game_id"], game_id)].reset_index(drop=True)
        if not g_actions.empty:
            games.append((g_actions, frames[ids_match(frames["game_id"], game_id)]))
    return games


def load(ref, ctx) -> tuple:
    """``(unit, games)``: each game of the unit as (actions with an ``xg`` column on shots, frames)."""
    import numpy as np

    from silly_kicks.spadl import config as spadlconfig

    shot = spadlconfig.actiontype_id["shot"]
    games = [
        (actions.assign(xg=np.where(actions["type_id"] == shot, 0.15, np.nan)), frames)
        for actions, frames in games_of(ref, ctx)
    ]
    return ref.stem, games


def _run(name: str, games, *, reference: bool) -> list:
    from silly_kicks.tracking._run_features import run_tracking_features

    families, patches = FAMILY_ORACLES[name]
    out = []
    with contextlib.ExitStack() as stack:
        if reference:
            for target, attribute, ref in patches:
                stack.enter_context(mock.patch.object(_resolve(target), attribute, _reference(ref)))
        for actions, frames in games:
            enriched, report = run_tracking_features(actions, frames, xt=_xt(), xg_column="xg", families=list(families))
            out.append((enriched, dict(report.family_status)))
    return out


def old_pitch_control_cache(unit, games) -> list:
    return _run("pitch_control_cache", games, reference=True)


def new_pitch_control_cache(unit, games) -> list:
    return _run("pitch_control_cache", games, reference=False)


def old_player_lookup(unit, games) -> list:
    return _run("player_lookup", games, reference=True)


def new_player_lookup(unit, games) -> list:
    return _run("player_lookup", games, reference=False)


def old_needleman_wunsch(unit, games) -> list:
    return _run("needleman_wunsch", games, reference=True)


def new_needleman_wunsch(unit, games) -> list:
    return _run("needleman_wunsch", games, reference=False)


def old_xt_values_at_points(unit, games) -> list:
    return _run("xt_values_at_points", games, reference=True)


def new_xt_values_at_points(unit, games) -> list:
    return _run("xt_values_at_points", games, reference=False)


def old_opponents_within(unit, games) -> list:
    return _run("opponents_within", games, reference=True)


def new_opponents_within(unit, games) -> list:
    return _run("opponents_within", games, reference=False)


def old_obso_lookup(unit, games) -> list:
    return _run("obso_lookup", games, reference=True)


def new_obso_lookup(unit, games) -> list:
    return _run("obso_lookup", games, reference=False)


def old_obso_reuse(unit, games) -> list:
    return _run("obso_reuse", games, reference=True)


def new_obso_reuse(unit, games) -> list:
    return _run("obso_reuse", games, reference=False)


def old_player_influence(unit, games) -> list:
    return _run("player_influence", games, reference=True)


def new_player_influence(unit, games) -> list:
    return _run("player_influence", games, reference=False)
