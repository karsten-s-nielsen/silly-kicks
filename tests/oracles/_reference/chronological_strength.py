"""Oracle reference (refit spec 5.8): ``chronological_strength`` as it stood before that change (two ``iterrows``
passes per date block). Source: ``_chronological_strength`` of silly_kicks/win_probability/_training.py at main a65f102f
(4.149.0 moved the strength into the library and keys the team canonically) plus this cycle's shoot-out exclusion
(`in_match_mask`), so a shoot-out shot is out on both sides -- copied verbatim; only the name differs. Test-only:
tests/oracles/test_chronological_strength_oracle.py and scripts/oracles/chronological_strength.py.
"""

# ruff: noqa
# fmt: off
from __future__ import annotations

import pandas as pd

from silly_kicks.id_compat import canonical_id_series, ids_match, same_id
from silly_kicks.spadl._goals import in_match_mask
from silly_kicks.win_probability._training import _SHOT_IDS


def chronological_strength_reference(pooled: pd.DataFrame) -> dict:
    """{(game_id, team_id): base_strength} = mean xG-supremacy over the team's STRICTLY-EARLIER matches.

    Leakage-free by match_date (spec sec. 5.2): a match's strength uses only prior matches. Ties on date keep
    insertion order. The running mean is keyed by the canonical team (ADR-019); each spelling of a team in a match
    gets the team's strength.
    """
    per = []
    for gid, g in pooled.groupby("game_id", sort=False):
        spellings: dict = {}
        for raw, key in zip(g["team_id"].to_numpy(), canonical_id_series(g["team_id"]).to_numpy(), strict=True):
            if isinstance(key, str) and raw not in spellings.setdefault(key, []):
                spellings[key].append(raw)
        teams = list(spellings)
        date = str(g["match_date"].iloc[0])
        shots = g[g["type_id"].isin(_SHOT_IDS).to_numpy() & in_match_mask(g)]  # no shoot-out shot
        xg_for = {t: float(shots[ids_match(shots["team_id"], t).to_numpy()]["xg"].fillna(0.0).sum()) for t in teams}
        for t in teams:
            opp = [x for x in teams if not same_id(x, t)]
            xa = xg_for.get(opp[0], 0.0) if len(opp) == 1 else 0.0
            per.append(
                {
                    "game_id": gid,
                    "team": t,
                    "spellings": spellings[t],
                    "date": date,
                    "supremacy": xg_for.get(t, 0.0) - xa,
                }
            )
    df = pd.DataFrame(per).sort_values(["date", "game_id"], kind="stable").reset_index(drop=True)
    out: dict = {}
    running: dict = {}  # canonical team -> [sum, n] over strictly-earlier matches
    for _date, block in df.groupby("date", sort=True):
        for _, r in block.iterrows():
            s, n = running.get(r["team"], (0.0, 0))
            for raw in r["spellings"]:
                out[(r["game_id"], raw)] = s / n if n else 0.0
        for _, r in block.iterrows():
            s, n = running.get(r["team"], (0.0, 0))
            running[r["team"]] = (s + float(r["supremacy"]), n + 1)
    return out
