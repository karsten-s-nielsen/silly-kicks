"""The ghost-GK feature-build oracle at production scale (refit spec 5.3 and 9): every unit of the staged tracking
dataset, each game of it fed to the per-frame reference and to the live array build with the arguments the ghost-GK
trainer's extract passes (its carrier, score and phase lookups, its 1 fps subsample, the faithful feature set).
"""

from __future__ import annotations

from typing import Any


def refs(ctx) -> list[Any]:
    from scripts.train_ghost_gk import _refs

    return list(_refs(ctx))


def load(ref, ctx) -> tuple:
    """``(unit, games)``: each game of the unit with its frames, home team, carrier and lookups (the trainer's)."""
    from scripts._driver_sources import read_dataset_parquet
    from scripts.train_ghost_gk import _home_map, _root
    from silly_kicks.id_compat import ids_match
    from silly_kicks.tracking._ball_carrier import infer_ball_carrier
    from silly_kicks.tracking._ghost_gk import _build_phase_lookup, _build_score_lookup

    root = _root(ctx)
    frames = read_dataset_parquet(root / ref.files[0])
    apath = root / ref.files[1]
    actions = read_dataset_parquet(apath) if apath.exists() else None
    home_map = _home_map(ctx)
    games = []
    for game_id in sorted(frames["game_id"].unique()):
        home = home_map.get(str(game_id))
        if home is None:
            continue
        g_frames = frames[ids_match(frames["game_id"], game_id)]
        g_actions = actions[ids_match(actions["game_id"], game_id)] if actions is not None else None
        carrier = infer_ball_carrier(g_frames)  # its defaults are DEFAULT_CARRIER_PARAMS, the trainer's carrier
        carrier = carrier[["game_id", "period_id", "frame_id", "ball_carrier_team_id"]]
        score = _build_score_lookup(g_actions, home) if g_actions is not None else None
        phase = _build_phase_lookup(g_actions) if g_actions is not None else None
        games.append((g_frames, home, carrier, score, phase))
    return ref.stem, games


def _run(build, games) -> list:
    return [
        build(f, home_team_id=h, carrier=c, score_at_time=s, phase_at_time=p, subsample_fps=1.0)
        for f, h, c, s, p in games
    ]


def old(unit, games) -> list:
    from tests.oracles._reference.ghost_gk_features import extract_all_ghost_gk_features_reference

    return _run(extract_all_ghost_gk_features_reference, games)


def new(unit, games) -> list:
    from silly_kicks.tracking._ghost_gk import _extract_all_ghost_gk_features

    return _run(_extract_all_ghost_gk_features, games)
