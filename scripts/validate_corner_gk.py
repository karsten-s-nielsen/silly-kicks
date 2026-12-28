"""Construct-validity battery for the keeper columns of ``add_corner_gk`` (reported, not gated; ADR-151).

The unit is all corners of one keeper in one match. They are alike, so an order of single corners finds a keeper effect
that is not there. Each provider is read alone. The three gates of ``docs/howto/construct-validity.md``:

- Responsiveness: the keeper goes nearer to the place of the first touch (each match is one value of the t statistic).
  The side of that place is described, with no p.
- Discrimination: the ICC of the keeper against orders of the matches, then net of team: the mean of one season of the
  team is out, and the orders stay inside it. Only a season of a team with two keepers or more has a part in that leg.
- Transfer: one season of a keeper against another, and one half of the matches against the other.

Each gate runs on all readings, and again without the readings that the library marks as far from the line and without
the corners whose players are mostly not detected. The main claim has a third reading, without the league season
:data:`LEFT_OUT`.

It reads the staged dataset ``corners``, and the Gradient Sports matches of the staged dataset ``tc3``.
``scripts/stage_corner_gk_inputs.py`` stages the possession starts, the keepers of StatsBomb by time and the seasons.

    python -m scripts.validate_corner_gk --run-all --store <store> --data-root <root> --dataset corners \\
        --pool-dataset tc3 --out <folder>
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from scripts._driver_sources import dataset_dir, read_dataset_json, read_dataset_parquet, staged_flat_refs
from scripts._input_contract import declare_inputs
from scripts._provenance import git_provenance, require_clean_tree
from scripts._reliability import correlation_test, icc_test, split_half_reliability
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, combine_frames, done_results
from scripts._stages import main as stages_main

SIDE_PROVIDERS = ("skillcorner", "statsbomb")  # a match of these has a file in the folder SIDE of the dataset
SIDE, SEASONS = "_corner_gk", "seasons.json"
MIN_MATCHES = 5  # matches with a reading: of a keeper, of a keeper in one team, of a keeper in one season
MIN_DETECTED = 0.5
AT_THE_BALL_M = 2.0  # a keeper nearer than this to the place of the first touch can be the one who touches the ball
N_ORDERS = 1000
MIN_GROUPS = 5  # keepers of a leg, or matches of the question to the keeper; with fewer the verdict is "too few"
SHOWN, OPEN = 0.04, 0.06  # the limits of a verdict: "shown" below the first one, "not shown" from the second one
OTHER_COLUMNS = 10  # beside the main claim in one table: their limit for "shown" is SHOWN / OTHER_COLUMNS
MAIN_CLAIM = ("skillcorner", "gk_setup_depth_m")  # named before the run
LEFT_OUT = ("Premier League", "2024/2025")  # the third reading of the main claim is without this league season
DESCRIBED = ("gk_change_depth_m", "gk_setup_lateral_m", "gk_change_lateral_m")  # their means have no right side
SEED = 20261225

#: The columns that a keeper can differ in. The upper bound of the count, the sources and the type are no measurement.
COLUMNS = (
    *(
        f"gk_{moment}_{name}"
        for moment in ("setup", "touch")
        for name in ("depth_m", "lateral_m", "nearest_attacker_m", "n_attackers_within_2m")
    ),
    "gk_change_depth_m",
    "gk_change_lateral_m",
    "gk_displacement_m",
    "gk_intervention",
)


# --------------------------------------------------------------------------------------------------------------------
# One match
# --------------------------------------------------------------------------------------------------------------------


def _refs(ctx, param: str = "dataset") -> list:
    """The staged matches, each with its files: the frames, the actions, and what :data:`SIDE` holds of it. The dataset
    of ``pool_dataset`` gives its Gradient Sports matches alone."""
    refs = staged_flat_refs(ctx.data_root, ctx.params[param])
    if param == "pool_dataset":
        return [r for r in refs if r.provider == "gradientsports"]
    side = {r.stem: (f"{SIDE}/{r.stem}.parquet",) for r in refs if r.provider in SIDE_PROVIDERS}
    return [dataclasses.replace(r, files=(*r.files, *side.get(r.stem, ()))) for r in refs]


def _load(ref, ctx, param: str = "dataset"):
    """The match, the possession starts of SkillCorner, and the keepers of StatsBomb by time."""
    root = dataset_dir(ctx.data_root, ctx.params[param])
    frames, actions, *side = (read_dataset_parquet(root / f) for f in ref.files)
    match = SimpleNamespace(provider=ref.provider, match_id=ref.game, frames=frames, actions=actions)
    by_provider = dict(zip([ref.provider], side, strict=False))
    return match, by_provider.get("skillcorner"), by_provider.get("statsbomb")


def keepers_of(corners: pd.DataFrame, match, appearances: pd.DataFrame | None) -> pd.DataFrame:
    """The defending keeper and team of each corner. A period with two keepers of one team names none, unless the
    ``appearances`` give the keeper by time."""
    from silly_kicks.id_compat import canonical_id, canonical_id_series
    from silly_kicks.keeper_identity import add_defending_gk_player_id, resolve_keeper_identities

    if appearances is None:
        names, _report = resolve_keeper_identities(match.actions, match.frames, identity="native")
    else:
        from silly_kicks.spadl import add_names

        first = appearances.drop_duplicates("team_id").set_index("team_id")["player_id"].to_dict()
        names, _report = resolve_keeper_identities(add_names(match.actions), identity="roster", roster=first)
    asked = corners.rename(columns={"attacking_team_id": "team_id", "t_kick": "time_seconds"})
    named = add_defending_gk_player_id(asked, names, appearances=appearances)
    keeper, team = (canonical_id_series(named[f"defending_gk_{c}_id"].astype(object)) for c in ("player", "team"))
    if appearances is None:
        two = {key for key, k in names.items() if k.conflict}
        keys = zip(asked["game_id"].map(canonical_id), asked["period_id"], team, strict=True)
        keeper = keeper.mask(np.array([key in two for key in keys], dtype=bool))
    else:
        keeper = keeper.where(named["defending_gk_source"].str.startswith("appearance"))
    return pd.DataFrame({"keeper": keeper.to_numpy(), "team": team.to_numpy()})


def lateral_of_the_first_touch(windows: pd.DataFrame, contacts: pd.DataFrame) -> np.ndarray:
    """How far the first touch is from the middle of the goal, on the side that ``gk_*_lateral_m`` has: the place of the
    contact with the ball, else the start of the possession. A contact in the left half shows an attack to the left."""
    from silly_kicks.spadl import config as spadlconfig

    at = contacts.drop_duplicates(["period_id", "time_seconds"]).set_index(["period_id", "time_seconds"])
    when = pd.MultiIndex.from_frame(windows[["period_id", "first_contact_time"]])
    x, y = at[["contact_x", "contact_y"]].reindex(when).to_numpy(dtype="float64").T
    y = np.where(x < spadlconfig.field_length / 2, spadlconfig.field_width - y, y)
    middle = np.where(np.isnan(y), windows["touch_y"], y) - spadlconfig.field_width / 2
    return np.where(
        windows["corner_side"].notna(), np.where(windows["corner_side"].eq("right"), -middle, middle), np.nan
    )


def _take_away(rows: pd.DataFrame, moment: str, where) -> None:
    """The readings of ``moment`` go where ``where`` is true, and so do the change and the displacement."""
    names = [c for c in rows if str(c).startswith((f"gk_{moment}_", "gk_change_", "gk_displacement_"))]
    rows.loc[where, names] = np.nan


def readings_of_seen_keepers(got: pd.DataFrame) -> pd.DataFrame:
    """The readings of ``add_corner_gk``, less those of a keeper whom the provider estimated (ADR-109)."""
    rows = got[[*COLUMNS, "gk_setup_to_contact_m", "gk_touch_to_contact_m", "gk_detected_fraction"]].copy()
    for moment in ("setup", "touch"):
        _take_away(rows, moment, got[f"gk_{moment}_reads_estimate"].fillna(False).to_numpy(bool))
    return rows


def _work(item, ctx) -> pd.DataFrame | None:
    from silly_kicks.corners import add_corner_gk, add_corner_windows, identify_corners
    from silly_kicks.id_compat import canonical_id
    from silly_kicks.tracking import detect_ball_contacts

    match, possessions, appearances = item
    corners = identify_corners(match.actions, provider=match.provider, possessions=possessions)
    if corners.empty:
        return None
    contacts = detect_ball_contacts(match.frames)
    windows = add_corner_windows(corners, match.frames, contacts).reset_index(drop=True)
    got = add_corner_gk(windows, match.frames, actions=match.actions)
    got["gk_intervention"] = got["gk_intervention"].astype("Float64").astype("float64")
    rows = readings_of_seen_keepers(got)
    rows["touch_lateral_m"] = lateral_of_the_first_touch(windows, contacts)
    for moment in ("setup", "touch"):
        rows[f"{moment}_marked"] = got[f"gk_{moment}_source"].eq("computed_off_line").fillna(False).to_numpy(bool)
    rows.insert(0, "provider", match.provider)
    rows.insert(1, "match_id", str(canonical_id(match.match_id)))
    return pd.concat([rows, keepers_of(corners.reset_index(drop=True), match, appearances)], axis=1)


# --------------------------------------------------------------------------------------------------------------------
# The gates
# --------------------------------------------------------------------------------------------------------------------


def without_marks(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows of the second reading: a marked place is NaN, and a corner with a low detected share is out."""
    out = rows[~(rows["gk_detected_fraction"] < MIN_DETECTED)].copy()
    for moment in ("setup", "touch"):
        _take_away(out, moment, out[f"{moment}_marked"])
    return out


def named_readings(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """The readings of ``column`` with a known keeper, and the number of matches of the keeper with one."""
    held = rows.dropna(subset=[column, "keeper", "team"])
    return held[["match_id", "season", "team", "keeper", column]]


def _often(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return table[table.groupby(keys, observed=True)["match_id"].transform("nunique") >= MIN_MATCHES]


def verdict(p: float, n: int, *, named: bool = False) -> str:
    """The one word of a p, fixed before the run. On made values :func:`icc_test` finds up to 6 effects in 100 tests at
    0.05, so a p between the two limits is open. ``named``: the question was named before the run."""
    if n < MIN_GROUPS:
        return "too few"
    if not p < OPEN:
        return "not shown"
    return "shown" if p < (SHOWN if named else SHOWN / OTHER_COLUMNS) else "open"


def discrimination(table: pd.DataFrame, column: str, *, n_orders: int, named: bool = False) -> dict:
    """The keeper against orders of the matches; and the keeper against orders inside one season of the team, because a
    team that changes between two seasons is no keeper."""
    inside = _often(table, ["team", "keeper"]).dropna(subset=["season"])
    names = inside.astype({"team": str, "season": str, "keeper": str})
    inside = inside.assign(part=names["team"] + " " + names["season"], own=names["team"] + " " + names["keeper"])
    inside = inside[inside.groupby("part")["keeper"].transform("nunique") >= 2]

    def test(held: pd.DataFrame, group: str, strata=None) -> dict:
        unit = held["match_id"].astype(str) + " " + held[group].astype(str)  # a team can change its keeper in a match
        got = icc_test(held[column], held[group], unit, strata=strata, n_orders=n_orders, seed=SEED)
        return {**got, "verdict": verdict(got["p"], got["n_groups"], named=named)}

    return {
        "keeper_one_way": test(_often(table, ["keeper"]), "keeper"),
        "keeper_net_of_team": {
            **test(inside, "own", inside["part"]),
            "n_team_seasons": int(inside["part"].nunique()),
        },
    }


def transfer(table: pd.DataFrame, column: str, *, n_orders: int, named: bool = False) -> dict:
    """The two seasons of a keeper with the most matches, each less the mean of its season; and the two halves."""
    keys = ["match_id", "season", "team", "keeper"]
    matches = table.groupby(keys, dropna=False, observed=True)[column].mean().reset_index()
    seasons = _often(matches.dropna(subset=["season"]), ["keeper", "season"])
    means = seasons.groupby(["keeper", "season"], observed=True)[column].agg(["mean", "size"]).reset_index()
    means["mean"] -= means.groupby("season")["mean"].transform("mean")
    pairs = _pairs(means)
    alone = _often(matches, ["keeper"])
    held = correlation_test(pairs[:, 0], pairs[:, 1], n_orders=n_orders, seed=SEED)
    return {
        "season_to_season": {**held, "verdict": verdict(held["p"], held["n"], named=named)},
        "split_half": split_half_reliability(alone, column, team_col="keeper", id_col="match_id"),
    }


def _pairs(means: pd.DataFrame) -> np.ndarray:
    top = means.sort_values(["size", "season"], ascending=[False, True]).groupby("keeper", sort=True).head(2)
    pairs = [g.sort_values("season")["mean"].to_numpy() for _k, g in top.groupby("keeper") if len(g) == 2]
    return np.array(pairs, dtype=float).reshape(-1, 2)


def _t_of_matches(values: pd.Series, match: pd.Series) -> dict:
    """The mean of the corners, and the t statistic over the means of the matches."""
    each = values.groupby(match).mean().dropna()
    sd = float(each.std(ddof=1)) if len(each) > 1 else 0.0
    t = float(each.mean() / (sd / np.sqrt(len(each)))) if sd > 0 else float("nan")
    return {"mean": float(values.mean()), "t_vs_0": t, "n": int(values.notna().sum()), "n_matches": len(each)}


def responsiveness(rows: pd.DataFrame) -> dict:
    """If the keeper goes nearer to the first touch, with a verdict; the rest describes and has none. A corner whose
    first touch is at the keeper is in no answer to it: there the place is the keeper's own. The side of the first touch
    has no p: on made values the check of its test did not pass."""
    nearer = rows["gk_touch_to_contact_m"] - rows["gk_setup_to_contact_m"]
    away = rows["gk_touch_to_contact_m"] >= AT_THE_BALL_M
    move = _t_of_matches(nearer.where(away), rows["match_id"])
    p = float(stats.t.cdf(move["t_vs_0"], move["n_matches"] - 1))  # one-sided: the keeper goes nearer
    side = rows.loc[away, ["gk_change_lateral_m", "touch_lateral_m"]].dropna()
    (move_sign, touch_sign), ranks = np.sign(side.to_numpy()).T, side.rank()
    return {
        "move_to_the_first_touch_m": {**move, "p": p, "verdict": verdict(p, move["n_matches"], named=True)},
        "move_with_the_touches_at_the_keeper_m": _t_of_matches(nearer, rows["match_id"]),
        "side_of_the_first_touch": {
            "rank_corr": float(ranks["gk_change_lateral_m"].corr(ranks["touch_lateral_m"])),
            "sign_agreement": float((move_sign == touch_sign).mean()) if len(side) else float("nan"),
            "n": len(side),
        },
        **{c: _t_of_matches(rows[c], rows["match_id"]) for c in DESCRIBED},
    }


def _gates(held: pd.DataFrame, column: str, *, n_orders: int, named: bool) -> dict:
    table = named_readings(held, column)
    return {
        "n_readings": len(table),
        "n_keeper_matches": len(table.drop_duplicates(["match_id", "team", "keeper"])),
        "discrimination": discrimination(table, column, n_orders=n_orders, named=named),
        "transfer": transfer(table, column, n_orders=n_orders, named=named),
    }


def reduce_rows(rows: pd.DataFrame, *, n_orders: int = N_ORDERS) -> dict:
    """The verdicts of each provider, on all readings and without the marked ones; and the main claim without the league
    season :data:`LEFT_OUT`."""
    out: dict = {}
    for provider, part in rows.groupby("provider", sort=True):
        legs = {}
        for leg, held in (("all_readings", part), ("without_marks", without_marks(part))):
            gates: dict = {"n_corners": len(held), "responsiveness": responsiveness(held)}
            for column in COLUMNS:
                gates[column] = _gates(held, column, n_orders=n_orders, named=(provider, column) == MAIN_CLAIM)
            legs[leg] = gates
        if provider == MAIN_CLAIM[0]:
            new = part[~(part["competition"].eq(LEFT_OUT[0]) & part["season"].eq(LEFT_OUT[1]))]
            gates = _gates(new, MAIN_CLAIM[1], n_orders=n_orders, named=True)
            legs["without_one_season"] = {"n_matches": int(new["match_id"].nunique()), MAIN_CLAIM[1]: gates}
        known = part.dropna(subset=["keeper"])
        out[str(provider)] = {
            "n_matches": int(part["match_id"].nunique()),
            "n_keepers": int(known["keeper"].nunique()),
            "n_teams": int(known["team"].nunique()),
            "n_corners_with_no_keeper": len(part) - len(known),
            **legs,
        }
    return out


def _report(_key: str, ctx) -> FileSet:
    prov = require_clean_tree(git_provenance(), allow_dirty=True)
    results = {**done_results(ctx, "match"), **done_results(ctx, "pool")}
    rows = combine_frames([results[k] for k in sorted(results)], ids=("match_id", "team", "keeper"))
    seasons = read_dataset_json(dataset_dir(ctx.data_root, ctx.params["dataset"]) / SEASONS)
    # The file does not name the matches of the pool: Gradient Sports has one season, so no leg needs it.
    keys = zip(rows["provider"], rows["match_id"], strict=True)
    known = [(None, None) if p == "gradientsports" else seasons[f"{p}__{m}"] for p, m in keys]
    rows["competition"], rows["season"] = zip(*known, strict=True)
    report: Mapping[str, Any] = {
        "run_commit": prov["commit"],
        "run_tree_dirty": bool(prov["dirty"]),
        "input_contract": declare_inputs(
            driver="validate_corner_gk",
            metric_columns=list(COLUMNS),
            min_matches=MIN_MATCHES,
            min_detected=MIN_DETECTED,
            at_the_ball_m=AT_THE_BALL_M,
            left_out=list(LEFT_OUT),
            seams=["add_corner_gk", "resolve_keeper_identities", "to_possession_starts"],
        ),
        # A match with no corner is in this count alone.
        "n_matches_asked": dict(
            sorted(Counter(r.provider for r in [*_refs(ctx), *_refs(ctx, "pool_dataset")]).items())
        ),
        "verdicts": reduce_rows(rows, n_orders=ctx.params["n_orders"]),
    }
    return FileSet({"metrics.json": (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()})


PIPELINE = Pipeline(
    name="validate_corner_gk",
    module="scripts.validate_corner_gk",
    params=(
        Param("dataset", str, required=True, help="the staged flat dataset (scripts/hf_jobs/datasets.toml)"),
        Param("pool_dataset", str, required=True, help="a second staged dataset: its Gradient Sports matches"),
        Param("n_orders", type=int, default=N_ORDERS, help="the orders of each permutation null"),
    ),
    stages=(
        ItemStage(
            name="match",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            declare=lambda p: {"metric": "corner_gk_validity", "schema": 1},
            uses_dataset=True,
        ),
        ItemStage(
            name="pool",
            refs=lambda ctx: _refs(ctx, "pool_dataset"),
            key=lambda ref: ref.key,
            load=lambda ref, ctx: _load(ref, ctx, "pool_dataset"),
            work=_work,
            params=("pool_dataset",),
            declare=lambda p: {"metric": "corner_gk_validity", "schema": 1},
            uses_dataset=True,
            dataset_param="pool_dataset",
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("match", "pool"),
            params=("n_orders",),
            reduce=lambda r, ctx: r["only"],
            uses_dataset=True,
            dataset_files=lambda ctx: (SEASONS,),
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(stages_main(PIPELINE))
