"""The chronological-strength oracle at production scale (refit spec 5.8 and 9): every StatsBomb open-data release,
its matches turned into the win-probability trainer's shards (``match_shard``, pooled as the trainer's extract reduce
pools them), and the pooled release given to the reference and to the live ``chronological_strength``. A unit is one
release, ``<competition_id>-<season_id>``.
"""

from __future__ import annotations

from typing import cast


def refs(ctx) -> list[str]:
    import scripts._sb_open_data as sbod

    sbod.assert_statsbomb_open_data_mode()
    return [f"{c}-{s}" for c, s in sorted((int(c[0]), int(c[1])) for c in sbod.all_open_competitions())]


def load(ref, ctx) -> tuple:
    """``(unit, pooled)``: the release's match shards pooled in match-key order (``None`` when it has no match)."""
    import scripts._sb_open_data as sbod
    from scripts._driver_sources import resolve_cache_dir
    from scripts._stages import combine_frames
    from scripts.train_win_probability import match_shard

    cid, sid = (int(x) for x in str(ref).split("-"))
    shards = []
    for r in sorted(sbod.list_open_data_refs([(cid, sid)], max_matches=None), key=lambda r: r.key):
        lm = sbod.load_open_data_match(r, cache_dir=resolve_cache_dir(None))
        shards.append(match_shard(lm.actions, cast("int | str", lm.home_team_id), r.match_date))
    return str(ref), (combine_frames(shards, ids=("game_id",)) if shards else None)


def old(unit, pooled) -> dict:
    from tests.oracles._reference.chronological_strength import chronological_strength_reference

    return {} if pooled is None else chronological_strength_reference(pooled)


def new(unit, pooled) -> dict:
    from scripts.train_win_probability import chronological_strength

    return {} if pooled is None else chronological_strength(pooled)
