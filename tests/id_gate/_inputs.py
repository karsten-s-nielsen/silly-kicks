"""The id gate's inputs (G3): the fixtures, one builder per parameter name, and the callable behind an entry.

- SPADL: two real WC2018 matches of the repository fixture: 7582 (an own goal, a penalty goal, a shoot-out) and 7541 (a
  penalty goal, a direct free-kick goal, a red card); their atomic twin.
- Tracking: the catalogue's live pair (``tests/tracking/_add_star_catalogue.py``) doubled into two games, and its five
  domain scenes doubled.
- A parameter with no builder raises :class:`NeedInput`: its entry belongs on ``not_yet_exercised.txt``.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import importlib
import inspect
import pathlib
from typing import Any, cast

import numpy as np
import pandas as pd

from silly_kicks.typed_ids import to_typed_id, to_typed_ids
from tests.id_gate._population import Entry, is_strict, owner_class
from tests.tracking import _add_star_catalogue as cat

_WC2018 = pathlib.Path(__file__).parents[1] / "datasets" / "statsbomb" / "spadl-WorldCup-2018.h5"
_WC_GAMES = (7582, 7541)
GAME2_OFFSET = 1_000_003  # the second game of a doubled fixture: the same id type, another value

TRACKING_PARAMS = frozenset(
    {
        "frames",
        "frame",
        "links",
        "frame_data",
        "frame_rows",
        "actual_frame",
        "ghost_frame",
        "visible_area",
        "carrier",
        "tracking",
        "pointers",
    }
)
ACTIONS_PARAMS = ("actions", "game_actions", "base_actions", "actions_for_context", "a")
FRAMES_PARAMS = ("frames", "tracking", "frame_data")
ONE_FRAME_PARAMS = ("frame", "actual_frame", "ghost_frame", "frame_rows")
# A module part -> the catalogue scene that holds a live pair for it.
SCENES = {
    "_shot_goalmouth": "_shot_goalmouth_scene",
    "defensive_credit": "_defensive_credit_scene",
    "_press_commitment": "_press_commitment_scene",
    "_elastic_sync": "_elastic_sync_scene",
    "_ball_contact": "_ball_contact_scene",
}
# Scalar parameters with one fixed value.
CONSTANTS: dict[str, Any] = {
    "xg_column": "xg",
    "psxg_column": "psxg",
    "pressure_column": "pressure",
    "pressure_col": "pressure",
    "shot_xg": "xg",
    "passer_xy": (50.0, 34.0),
    "receiver_xy": (70.0, 30.0),
    "attacks_rtl": False,
    "gk_team_id": 6,
    "line_x": 60.0,
    "provider": "statsbomb",
    "home_team_start_left": True,
    "label": "first_extratime",
    "period_id": 1,
    "t0": 0.0,
    "t1": 30.0,
    "target_hz": 10,
    "match_col": "game_id",  # the two orientation functions
    "x_max": 105.0,
    "on_mismatch": "silent",
    "subsample_fps": 1.0,
}


class NeedInput(Exception):  # noqa: N818 - an outcome of the resolution, not an error
    """No builder for a parameter: the entry is not yet exercised."""


def with_shot_columns(a: pd.DataFrame) -> pd.DataFrame:
    """The columns that a shot reader names (``xg``, ``psxg``, ``pressure``), filled where the fixture has none."""
    from silly_kicks.spadl import config as cfg

    a = a.copy()
    shot = (
        a["type_id"].isin([cfg.actiontype_id[n] for n in ("shot", "shot_penalty", "shot_freekick")])
        if "type_id" in a
        else False
    )
    if "xg" not in a.columns:
        a["xg"] = np.where(shot, 0.1, np.nan)
    if "psxg" not in a.columns:
        a["psxg"] = np.where(shot, 0.3, np.nan)
    if "pressure" not in a.columns:
        a["pressure"] = np.random.default_rng(0).uniform(0.0, 1.0, len(a))
    return a


def two_games(df: pd.DataFrame) -> pd.DataFrame:
    """A one-game table doubled: game 2 is a copy under another game id of the same type, with offset action ids."""
    g2 = df.copy()
    g2["game_id"] = g2["game_id"].map(
        lambda v: v if pd.isna(v) else (v + "b" if isinstance(v, str) else v + GAME2_OFFSET)
    )
    g2["game_id"] = g2["game_id"].astype(df["game_id"].dtype)
    if "action_id" in g2.columns:
        off = int(pd.to_numeric(df["action_id"], errors="coerce").max()) + 1
        g2["action_id"] = (pd.to_numeric(g2["action_id"], errors="coerce") + off).astype(df["action_id"].dtype)
    return pd.concat([df, g2], ignore_index=True)


@functools.cache
def _wc() -> tuple[pd.DataFrame, pd.DataFrame]:
    from silly_kicks.spadl import config as cfg

    with pd.HDFStore(_WC2018, "r") as store:
        games = cast(pd.DataFrame, store["games"])
        a = pd.concat([store[f"actions/game_{g}"] for g in _WC_GAMES], ignore_index=True)
    # The file holds a flag as a number.
    a = a.drop(columns=["possession"]).astype({c: "boolean" for c in ("shot_blocked", "cross_blocked", "cross_native")})
    shots = a["type_id"].isin([cfg.actiontype_id[n] for n in ("shot", "shot_penalty", "shot_freekick")])
    a["xg"] = np.where(shots, np.where(a["type_id"].eq(cfg.actiontype_id["shot_penalty"]), 0.76, 0.1), np.nan)
    a = a.sort_values(["game_id", "period_id", "time_seconds", "action_id"], kind="mergesort").reset_index(drop=True)
    g = games.loc[games["game_id"].isin(list(_WC_GAMES))].sort_values(by="game_id").reset_index(drop=True)
    return with_shot_columns(a), g


@functools.cache
def _tracking() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import silly_kicks.tracking as T

    ta, tf = with_shot_columns(two_games(cat.make_actions())), two_games(cat.make_frames())
    va = cat._full_pitch_visible(ta)
    va["game_id"] = ta["game_id"].to_numpy()
    return ta, tf, T.link_actions_to_frames(ta, tf)[0], va


@functools.cache
def _scene(name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A catalogue domain scene (a live pair for its module), doubled, with its links."""
    import silly_kicks.tracking as T

    a, f = getattr(cat, name)()
    a, f = with_shot_columns(two_games(a)), two_games(f)
    return a, f, T.link_actions_to_frames(a, f)[0]


@functools.cache
def _atomic_tracking() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The catalogue's atomic actions (aligned with its frames), doubled, and their links to the doubled frames."""
    import silly_kicks.tracking as T

    aa = two_games(cat._atomic_actions_full())
    return aa, T.link_actions_to_frames(aa, _tracking()[1])[0]


def fixture(name: str) -> pd.DataFrame:
    """A fresh copy of a named fixture: SP, SP_GAMES, AT, TA, TF, TL or TV."""
    if name in ("SP", "SP_GAMES"):
        return _wc()[name == "SP_GAMES"].copy()
    if name == "AT":
        from silly_kicks.atomic.spadl import convert_to_atomic

        ids = dict.fromkeys(("game_id", "team_id", "player_id"), "int64")
        return convert_to_atomic(_wc()[0].copy()).astype(ids)  # numbers, as in SP: these packages take each spelling
    return _tracking()[("TA", "TF", "TL", "TV").index(name)].copy()


def tracking_games() -> pd.DataFrame:
    gids = pd.unique(_tracking()[0]["game_id"])
    return pd.DataFrame(
        {
            "game_id": gids,
            "home_team_id": [cat._HOME] * len(gids),
            "away_team_id": [6] * len(gids),
            "match_date": ["2024-01-01", "2024-01-08"][: len(gids)],
        }
    )


#: The ELASTIC entries outside its module read the module's scene: in the liveness frames no ball sample has a
#: neighbour, so ELASTIC reads no ball speed there (ADR-148).
_ELASTIC_ENTRIES = frozenset({"add_elastic_sync", "link_actions_to_frames_elastic"})


def scene_for(entry: Entry) -> str | None:
    if entry.name in _ELASTIC_ENTRIES:
        return SCENES["_elastic_sync"]
    for part, scene in SCENES.items():
        if part in entry.module or (part == "_shot_goalmouth" and entry.name.startswith("shot_")):
            return scene
    return None


def family(entry: Entry) -> str:
    """spadl, atomic, tracking or atomic-tracking: which fixture the entry's tables come from."""
    if entry.module == "silly_kicks.atomic.spadl.base" and entry.name == "convert_to_atomic":
        return "spadl"  # it reads standard SPADL actions (A6)
    if set(entry.params) & TRACKING_PARAMS:
        return "atomic-tracking" if entry.module.startswith("silly_kicks.atomic") else "tracking"
    return "atomic" if entry.module.startswith("silly_kicks.atomic") else "spadl"


def _one_frame(tf: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    has_link = "frame_id" in links.columns and links["frame_id"].notna().any()
    fid = links["frame_id"].dropna().iloc[0] if has_link else tf["frame_id"].iloc[0]
    return tf[(tf["game_id"] == tf["game_id"].iloc[0]) & (tf["frame_id"] == fid)].reset_index(drop=True)


def _gamestates(fam: str) -> list[pd.DataFrame]:
    if fam.startswith("atomic"):
        from silly_kicks.atomic.spadl import add_names
        from silly_kicks.atomic.vaep.features import gamestates
    else:
        from silly_kicks.spadl import add_names
        from silly_kicks.vaep.features import gamestates
    return gamestates(to_typed_ids(add_names(fixture("AT" if fam.startswith("atomic") else "SP"))), 3)


def _tracking_value(pname: str, fam: str, entry: Entry) -> Any:
    """The tracking tables: a scene's pair for the modules that need one, else the catalogue's pair."""
    scene = scene_for(entry) if fam == "tracking" else None
    if scene is not None and pname in (*ACTIONS_PARAMS, *FRAMES_PARAMS, "links"):
        a, f, links = _scene(scene)
        return (a if pname in ACTIONS_PARAMS else links if pname == "links" else f).copy()
    if pname in ACTIONS_PARAMS:
        return (
            _atomic_tracking()[0].copy()
            if fam == "atomic-tracking"
            else fixture("AT" if fam == "atomic" else "SP" if fam == "spadl" else "TA")
        )
    if pname == "atomic_actions":
        return _atomic_tracking()[0].copy() if fam == "atomic-tracking" else fixture("AT")
    if pname in ("links", "pointers"):  # pointers: the linker's output under its name in the link-identity seam
        return _atomic_tracking()[1].copy() if fam == "atomic-tracking" else fixture("TL")
    if pname in FRAMES_PARAMS:
        return fixture("TF")
    if pname in ONE_FRAME_PARAMS:
        return _one_frame(fixture("TF"), fixture("TL"))
    if pname == "visible_area":
        return fixture("TV")
    raise KeyError(pname)


def _frames_with_ball_gaps() -> pd.DataFrame:
    """The tracking fixture with the ball's position gone from 20 s on: ball rows with no position."""
    frames = fixture("TF")
    frames.loc[frames["is_ball"].astype(bool) & (frames["time_seconds"] >= 20.0), ["x", "y"]] = np.nan
    return frames


#: The entries that say which player the provider estimated: their answer needs a provider with such a flag.
_SEEN_ENTRIES = frozenset({"seen_rows", "pre_shot_gk_reads_estimate", "gk_influence_reads_estimate"})


def _frames_with_unseen_keepers() -> pd.DataFrame:
    """The tracking fixture from a provider with a detection flag: no camera saw the keepers of the first game."""
    frames = fixture("TF")
    first = frames["game_id"].eq(frames["game_id"].iloc[0])
    seen = ~(frames["is_goalkeeper"].astype(bool) & first)
    return frames.assign(source_provider="skillcorner", visibility=seen)


def build_value(pname: str, fam: str, entry: Entry) -> Any:
    """The input for one parameter, or :class:`NeedInput`."""
    import silly_kicks.tracking as T

    if entry.key == "silly_kicks.bridge.to_actions":  # the typed tables of one match, and its frames
        from silly_kicks.bridge import to_frames
        from tests._typed_matches import tables

        return tables("skillcorner") if pname == "tables" else to_frames(tables("skillcorner"))
    if entry.key == "silly_kicks.bridge.on_pitch_view":  # the tables of one match with a false mark, and its frames
        from silly_kicks.bridge import to_frames
        from tests._typed_matches import typed_match_with_false_mark

        marked = typed_match_with_false_mark("gradientsports")
        return marked if pname == "tables" else to_frames(marked)
    if entry.key == "silly_kicks.bridge.to_visible_area":  # the 360 slice, and the actions of its events
        from tests._typed_matches import tables

        if pname == "tables":
            return tables("statsbomb")
        events = tables("statsbomb")["events"].select(["event_id", "team_id", "player_id"]).to_pandas()
        return events.rename(columns={"event_id": "original_event_id"}).assign(game_id="3893795", action_id=range(6))
    if entry.name in _SEEN_ENTRIES and pname in (*FRAMES_PARAMS, *ONE_FRAME_PARAMS):
        frames = _frames_with_unseen_keepers()
        return frames if pname in FRAMES_PARAMS else _one_frame(frames, fixture("TL"))
    if entry.name == "add_xg" and pname == "actions":  # it refuses actions that hold an xG
        return fixture("TA").drop(columns="xg")
    if entry.module.startswith("silly_kicks.xg.") and pname in ("model", "features", "goals", "game_ids", "variant"):
        from tests.xg.test_xg import fitted_model, made_shots

        shots, goals = made_shots("players")
        ids = pd.Series(np.arange(len(shots)) % 2 + 1)
        made = {"model": fitted_model("players"), "features": shots, "goals": goals, "game_ids": ids}
        return {**made, "variant": "players"}[pname]
    if entry.name == "detection_gap_errors":  # one match in which a camera loses one player for 2 s
        from silly_kicks.coordination import CoordinationParams
        from tests.coordination._fixtures import make_coordination_match

        frames = make_coordination_match(seconds=60.0, provider="sportec", periods=1)
        hidden = frames["player_id"].eq(frames["player_id"].dropna().iloc[0]) & frames["time_seconds"].between(20, 22)
        return {"frames": frames.assign(seen=~hidden), "params": CoordinationParams(), "candidates_s": (0.5, 3.0)}[
            pname
        ]
    if entry.name == "compute_corner_gk_coverage":  # two matches, one with a corner that has no fraction
        return pd.DataFrame({"game_id": [7, 7, 8], "corner_id": [0, 1, 0], "gk_detected_fraction": [0.9, 0.4, np.nan]})
    if entry.module == "silly_kicks.corners._training" and pname in ("snapshots", "runs", "zone_model"):
        from tests.scripts.test_train_corner_routines import _fitted_pair, _snapshots

        zones, _, runs = _fitted_pair()
        made = {"snapshots": _snapshots(), "runs": runs, "zone_model": zones}[pname]
        if pname == "zone_model":
            return made
        return made.assign(game_id=7, player_id=made["player_id"].str[1:].astype("int64"))
    if entry.name in ("add_corner_gk", "prepare_corner_routine_training_data") and pname != "provider":
        # two corners a minute apart, and the frames around them, with number ids
        from silly_kicks.spadl.config import actiontype_id
        from tests.corners.test_keeper import corner_table, keeper_frames

        if pname == "corners":
            two = pd.concat([corner_table(t, t + 2) for t in (10.5, 70.5)], ignore_index=True)
            two = two.assign(t_outcome=[16.5, 76.5], source_provider="statsbomb")
            return two.assign(game_id=7, corner_id=[0, 1], attacking_team_id=1)
        if pname == "actions" and entry.name != "add_corner_gk":
            kick = {"period_id": 1, "team_id": 1, "player_id": 10, "type_id": actiontype_id["corner_crossed"]}
            kick |= {"start_x": 105.0, "start_y": 68.0, "end_x": 98.0, "end_y": 36.0}
            return two_games(pd.DataFrame({"game_id": 7, "action_id": [1, 0], "time_seconds": [70.0, 10.0], **kick}))
        if pname == "actions":  # a claim of the keeper of the other team, after each kick
            claim = {"period_id": 1, "team_id": 2, "type_id": actiontype_id["keeper_claim"]}
            return pd.DataFrame({"game_id": 7, "action_id": [0, 1], "time_seconds": [11.0, 71.0], **claim})
        near = keeper_frames()
        later = near.assign(frame_id=near["frame_id"] + 600, time_seconds=near["time_seconds"] + 60)
        frames = pd.concat([near, later], ignore_index=True)
        players = {name: k for k, name in enumerate(frames["player_id"].unique(), 10)}
        frames = frames.assign(
            game_id=7, team_id=frames["team_id"].map({"A": 1, "B": 2}), player_id=frames["player_id"].map(players)
        )
        return frames if entry.name == "add_corner_gk" else two_games(frames)
    if pname == "frames" and entry.name == "prepare_ghost_outfield_training_data":
        frames = _tracking_value(pname, fam, entry)
        frames["team_in_possession"] = frames["team_id"].dropna().iloc[0]  # a training cohort records possession
        return frames
    if pname == "frames" and entry.name == "with_stoppage_state":  # the frames of ONE match, as it requires
        frames = fixture("TF")
        return frames[frames["game_id"] == frames["game_id"].dropna().iloc[0]].reset_index(drop=True)
    if pname == "frames" and entry.name == "rows_with_content":  # a ball row with no position holds nothing
        frames = fixture("TF")
        frames.loc[frames.index[frames["is_ball"].astype(bool)][0], ["x", "y"]] = np.nan
        return frames
    if pname == "frames" and entry.name == "ball_gap_samples":  # frames that hold ball rows with no position
        return _frames_with_ball_gaps()
    if pname == "spans" and entry.name == "with_stoppage_state":  # the event spans of that match
        actions = fixture("TA")
        return T.event_stoppage_spans(actions[actions["game_id"] == fixture("TF")["game_id"].dropna().iloc[0]])
    if entry.module == "silly_kicks.calibration_metrics" and pname in ("y", "p"):  # outcomes and forecasts, no ids
        return np.array([0.0, 1.0, 1.0, 0.0, 1.0]) if pname == "y" else np.array([0.1, 0.8, 0.6, 0.3, 0.9])
    if pname == "events" and entry.name == "skillcorner_stoppage_spans":  # SkillCorner dynamic_events, with ids
        ids = fixture("TF").dropna(subset=["player_id"]).drop_duplicates("player_id").head(4)
        return pd.DataFrame(
            {
                "game_id": ids["game_id"].to_numpy(),
                "team_id": ids["team_id"].astype(object).to_numpy(),
                "player_id": ids["player_id"].to_numpy(),
                "event_type": "player_possession",
                "frame_start": [10, 40, 70, 100],
                "frame_end": [20, 50, 80, 110],
                "game_interruption_after": ["throw_in_against", None, None, None],
                "game_interruption_before": [None, "throw_in_for", None, None],
            }
        )
    if pname in (
        *ACTIONS_PARAMS,
        *FRAMES_PARAMS,
        *ONE_FRAME_PARAMS,
        "atomic_actions",
        "links",
        "pointers",
        "visible_area",
    ):
        return _tracking_value(pname, fam, entry)
    if pname == "served":  # a served ghost-outfield table (ghost_rearguard_coherence)
        frames = _tracking_value("frames", "tracking", entry).assign(team_in_possession=cat._HOME)
        return T.serve_ghost_outfield_positions(frames, home_team_id=cat._HOME)
    if pname == "action_row":  # the action linked to the one-frame input (geometric_proxy_receiver)
        ta, tl = fixture("TA"), fixture("TL")
        return ta.iloc[int(tl.loc[tl["frame_id"].notna(), "action_row"].iloc[0])]
    if pname in CONSTANTS:
        return CONSTANTS[pname]
    spadl = fam in ("spadl", "atomic")
    if pname == "match":  # one match (match_goal_counts)
        a = fixture("SP" if spadl else "TA")
        return a[a["game_id"] == a["game_id"].iloc[0]].reset_index(drop=True)
    if pname in ("games", "game"):
        games = fixture("SP_GAMES") if spadl else tracking_games()
        return games if pname == "games" else games.iloc[0]
    if pname in ("home_team_id", "attacking_team_id", "team_id"):
        return int(fixture("SP_GAMES")["home_team_id"].iloc[0]) if spadl else cat._HOME
    if pname == "player_id" and fam == "tracking":
        tf = fixture("TF")
        return tf.loc[~tf["is_ball"].astype(bool), "player_id"].dropna().iloc[0]
    if pname in ("gk_player_id", "gk_id"):
        tf = fixture("TF")
        gk = tf[tf["is_goalkeeper"].fillna(False).astype(bool) & (tf["team_id"] != cat._HOME)]
        return gk["player_id"].dropna().iloc[0]
    if pname == "xt":
        return cat._fresh_xt()
    if pname == "goal_map":
        return T.resolve_defended_goals(fixture("TF"))
    if pname == "keeper_map":
        return cat._keeper_map(fixture("TA"), fixture("TF"))[1]
    if pname == "contacts":
        return T.detect_ball_contacts(fixture("TF"))
    if pname == "ball_gaps":  # a table with rows, after the first contact of the window [t0, t1) that the gate reads
        return T.ball_gap_samples(_frames_with_ball_gaps())
    if pname == "carrier":
        return T.infer_ball_carrier(fixture("TF"))
    if pname == "gamestates":
        return _gamestates(fam)
    if pname == "rng":
        return np.random.default_rng(0)
    if pname in ("scores", "concedes", "Pscores", "Pconcedes"):
        n = len(build_value("actions", fam, entry))
        return pd.Series(np.random.default_rng(1 if "con" in pname else 2).uniform(0.0, 0.2, n))
    if pname == "mask":
        return np.arange(len(build_value("actions", fam, entry))) % 2 == 0
    if pname in ("input_convention", "declared"):
        from silly_kicks.spadl.orientation import InputConvention

        return next(iter(InputConvention))
    if pname == "events" and entry.module == "silly_kicks.spadl.orientation":
        return fixture("SP")
    if pname == "corners" and spadl:
        from silly_kicks.corners import identify_corners

        return identify_corners(to_typed_ids(fixture("SP")), provider="statsbomb")
    if pname == "table" and entry.name == "to_typed_ids":
        return fixture("SP")
    if pname == "df" and entry.name in ("reflect", "reflect_columns"):
        return fixture("SP")
    if pname == "df" and entry.name in ("validate_spadl", "validate_atomic_spadl"):  # each dtype as the schema says
        table = to_typed_ids(fixture("AT" if entry.name == "validate_atomic_spadl" else "SP"))
        return table.astype({"original_event_id": object})
    if pname == "model" and "win_probability" in entry.module:
        from silly_kicks.win_probability import WinProbabilityModel

        return copy.deepcopy(WinProbabilityModel.bundled())
    if pname == "xsuccess_model":
        from silly_kicks.xsuccess import XSuccessModel

        return XSuccessModel.bundled()
    if entry.name == "align_join_keys" and pname in ("left", "right", "keys"):
        return {"left": fixture("SP"), "right": fixture("SP_GAMES"), "keys": ["game_id"]}[pname]
    raise NeedInput(f"no builder for {pname!r}")


#: Keyword arguments that a callable takes through ``**kwargs`` (G3: the orientation pair's detector arguments), and
#: keyword arguments with a default that the fixtures need: the contacts of the tracking fixture hold two games, and
#: ``first_contact_in_window`` reads one game (ADR-019, a table of two games with no game id is refused).
CALL_EXTRAS: dict[str, dict[str, Any]] = {
    "silly_kicks.spadl.orientation.validate_input_convention": {
        "match_col": "game_id",
        "x_max": 105.0,
        "on_mismatch": "silent",
    },
    "silly_kicks.tracking._ball_contact.first_contact_in_window": {"game_id": 1},
}


def call_shape(entry: Entry, fn: Any) -> Entry:
    """A wrapped callable (the VAEP ``simple`` features) is called through its wrapper's own signature."""
    if not getattr(fn, "__wrapped__", None):
        return entry
    try:
        ps = [
            p
            for p in inspect.signature(fn, follow_wrapped=False).parameters.values()
            if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ]
    except (TypeError, ValueError):
        return entry
    names = tuple(p.name for p in ps)
    if names == entry.params:
        return entry
    required = tuple(p.name for p in ps if p.default is inspect.Parameter.empty)
    tables = tuple(n for n in names if n in ("gamestates", "actions", "frames"))
    return dataclasses.replace(entry, params=names, required=required, tables=tables)


def _as_text(name: str, value: Any) -> Any:
    """An input of a strict package: each id is text (ADR-155)."""
    if isinstance(value, pd.DataFrame):
        return to_typed_ids(value)
    if name.endswith("_ids") or name == "movable":
        return [to_typed_id(one) for one in value]
    return to_typed_id(value) if name.endswith("_id") else value


def resolve(entry: Entry) -> tuple[dict[str, Any], str]:
    """The keyword arguments of one call: every required parameter, and the optional tables the gate always passes."""
    fam = family(entry)
    kw = {}
    for p in entry.params:
        if p in entry.required or p in ("actions", "frames", "frame", "games"):
            value = build_value(p, fam, entry)
            kw[p] = _as_text(p, value) if is_strict(entry.key) else value
    return {**kw, **CALL_EXTRAS.get(entry.key, {})}, fam


def target(entry: Entry) -> Any:
    """The callable: a function, or a bound method of an instance (a bundled model, else a default instance)."""
    if entry.owner is None:
        return getattr(importlib.import_module(entry.module), entry.name)
    cls = owner_class(entry)
    if entry.kind in ("classmethod", "staticmethod"):
        return getattr(cls, entry.name)
    if entry.kind == "init":
        return cls
    if entry.owner[1] == "ExpectedThreat":
        return getattr(cat._fresh_xt(), entry.name)  # a fitted xT (the conftest grid)
    if entry.owner[1] == "XGModel":
        from tests.xg.test_xg import fitted_model

        return getattr(fitted_model("players"), entry.name)
    for factory in ("bundled", "load_bundled", "default"):
        make = getattr(cls, factory, None)
        if callable(make):
            try:
                return getattr(copy.deepcopy(make()), entry.name)  # a copy: a cached model's fit would write to it
            except Exception:  # noqa: S112 - try the next factory
                continue
    try:
        return getattr(cls(), entry.name)
    except Exception as exc:
        raise NeedInput(f"no instance of {entry.owner[1]} ({type(exc).__name__})") from exc
