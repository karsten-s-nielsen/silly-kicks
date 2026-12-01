"""The arm of `measure_covariate_invariance`: every xShot/xCross covariate at both goal ends, on the committed
slim fixtures, in THIS interpreter.

It imports only numpy, pandas and `silly_kicks`, because the driver runs it twice: in-process (the current tree) and
in a subprocess against the tree of the baseline commit, where it is loaded by file path so that `silly_kicks`
resolves to the baseline tree and no module of this checkout's `scripts` package is imported (refit 4.144.0). So it
reads its parquet with pyarrow on the path (pyarrow opens the file itself; `scripts/_parquet_bytes.py` explains why
a read from a Python file object can abort the exit).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
SLIM = REPO / "tests" / "datasets" / "tracking" / "action_context_slim"
GOAL_ENDS = (0.0, 105.0)

#: Frame columns the extractors consume. Mirrors the fixture generators.
_KEEP = {
    "game_id", "period_id", "frame_id", "time_seconds", "frame_rate", "player_id", "team_id",
    "is_ball", "is_goalkeeper", "x", "y", "z", "speed", "speed_source", "ball_state",
    "team_attacking_direction", "confidence", "visibility", "source_provider",
}  # fmt: skip


def _load_frames() -> list[pd.DataFrame]:
    """One DataFrame per (game, period, frame) group across the committed slim fixtures."""
    groups: list[pd.DataFrame] = []
    for prov in ("sportec", "skillcorner", "metrica"):
        path = SLIM / f"{prov}_slim.parquet"
        if not path.exists():
            continue
        df = pq.read_table(path).to_pandas()
        frames = df[df["__kind"] == "frame"].drop(columns=["__kind"]).reset_index(drop=True)
        frames = frames[[c for c in frames.columns if c in _KEEP]].copy()
        frames["vx"] = frames["speed"].astype(float) if "speed" in frames.columns else 0.0
        frames["vy"] = 0.0
        outfield = frames[~frames["is_ball"].astype(bool)]
        if outfield.empty:
            continue
        def_team = outfield.groupby("team_id")["x"].mean().idxmin()
        for _, g in frames.groupby(["game_id", "period_id", "frame_id"], dropna=False):
            g = g.copy()
            g.attrs["gk_team_id"] = def_team
            groups.append(g)
    return groups


def _extract_arm(*, old_grid: bool) -> dict[str, dict[str, list[float]]]:
    """Extract every covariate at both goal ends, in THIS interpreter.

    ``old_grid`` swaps ``_grid_centres`` for the pre-PR-5 ``arange(res/2, L, res)`` anchor.
    """
    from silly_kicks.tracking import _geometry as _geo
    from silly_kicks.tracking import _xcross_attempt as _xc
    from silly_kicks.tracking import _xshot_occurrence as _xs

    # `_grid_centres` was ADDED by the fix commit, so the BASELINE tree does not have it -- it
    # anchors its grid inline. Probing with getattr is therefore load-bearing, not defensive: an
    # AttributeError here is what the baseline arm legitimately looks like, and treating it as fatal
    # would make the driver unable to measure the very diff it exists for. (It is also the clearest
    # proof the isolation is real: if the subprocess had resolved `silly_kicks` to the CURRENT tree,
    # the attribute WOULD be present and the arms would silently share a grid.)
    original_grid = getattr(_xc, "_grid_centres", None)
    if old_grid:
        _xc._grid_centres = lambda length, res: np.arange(res / 2.0, length, res)
    try:
        out = _extract_all(_xs, _xc)
    finally:
        # RESTORE, always. Without this the patch LEAKS into the next arm: `current` would run on
        # the OLD grid, axis B would measure exactly 0.0, and the artifact would assert that the
        # grid re-anchor moved nothing -- the very claim the three-arm design exists to test. The
        # positive control does NOT catch it, because axis A still moves.
        if original_grid is not None:
            _xc._grid_centres = original_grid
        elif hasattr(_xc, "_grid_centres"):
            del _xc._grid_centres  # never existed here; do not leave one behind
    out["_geometry_version"] = getattr(_geo, "GEOMETRY_VERSION", "<absent>")
    return out


def _observed_recipe(extract, module, name: str) -> dict:
    """Refit 4.144.0: hold detection FIXED across the arms. The committed SkillCorner slim comes through
    the kloppy gateway with no detection flag, which a detection-aware extractor refuses; this instrument measures
    geometry, so it reads every provider as observed -- main's rule (``MAIN_DETECTION_OFF_*``) -- wherever the
    extractor takes the recipe. A baseline tree that predates the recipe reads every provider as observed anyway."""
    import inspect

    if "detection_off" not in inspect.signature(extract).parameters:
        return {}
    return {"detection_off": getattr(module, name)}


def _extract_all(_xs, _xc) -> dict:
    out: dict[str, dict[str, list[float]]] = {}
    groups = _load_frames()
    xs_kw = _observed_recipe(_xs.extract_xshot_features, _xs, "MAIN_DETECTION_OFF_XSHOT")
    xc_kw = _observed_recipe(_xc.extract_xcross_features, _xc, "MAIN_DETECTION_OFF_XCROSS")
    for goal_x in GOAL_ENDS:
        key = f"goal_x_{int(goal_x)}"
        rows_xs, rows_xc = [], []
        for g in groups:
            gk = g.attrs["gk_team_id"]
            rows_xs.append(_xs.extract_xshot_features(g, gk_team_id=gk, goal_x=goal_x, **xs_kw).iloc[0])
            carrier = g[(~g["is_ball"].astype(bool))]["player_id"].iloc[0]
            rows_xc.append(
                _xc.extract_xcross_features(
                    g,
                    gk_team_id=gk,
                    goal_x=goal_x,
                    carrier_player_id=carrier,
                    score_differential=np.nan,
                    **xc_kw,
                ).iloc[0]
            )
        xs_df, xc_df = pd.DataFrame(rows_xs), pd.DataFrame(rows_xc)
        # gk_depth_x is the Layer-2 TREATMENT and is not in any confounder tuple -- it exists only as
        # _COVARIATES["gk_depth_x"] (opportunities.py:395). Asserting on it without deriving it here
        # is what would raise KeyError before the table was ever written.
        xs_df["gk_depth_x"] = xs_df["GK_r"].astype(float) * np.cos(xs_df["GK_theta"].astype(float))
        cols = {c: xs_df[c].astype(float).tolist() for c in xs_df.columns}
        cols.update({c: xc_df[c].astype(float).tolist() for c in xc_df.columns})
        out[key] = cols
    return out
