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

from tests.id_gate._population import Entry, owner_class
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
    a = a.drop(columns=["possession"], errors="ignore")
    for c in ("shot_blocked", "cross_blocked", "cross_native"):
        if c not in a.columns:
            a[c] = pd.array([pd.NA] * len(a), dtype="boolean")
    if "time_source" not in a.columns:  # ADR-135 SPADL column: an event feed's rows carry the event's own time
        a["time_source"] = "event"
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

        return convert_to_atomic(_wc()[0].copy())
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


def scene_for(entry: Entry) -> str | None:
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
    return gamestates(add_names(fixture("AT" if fam.startswith("atomic") else "SP")), 3)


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
    if pname == "links":
        return _atomic_tracking()[1].copy() if fam == "atomic-tracking" else fixture("TL")
    if pname in FRAMES_PARAMS:
        return fixture("TF")
    if pname in ONE_FRAME_PARAMS:
        return _one_frame(fixture("TF"), fixture("TL"))
    if pname == "visible_area":
        return fixture("TV")
    raise KeyError(pname)


# ---- the release refit's public callables (PR-S209; rule 1: each takes a table and runs here) ----------------------
_NO_REFIT_VALUE = object()


@functools.cache
def _timed_actions() -> pd.DataFrame:
    """The SPADL fixture with each ``time_source`` value (ADR-135) on its rows, so the two predicates are live."""
    from silly_kicks.spadl.schema import TIME_SOURCE_VALUES

    a = _wc()[0].copy()
    a["time_source"] = [TIME_SOURCE_VALUES[i % len(TIME_SOURCE_VALUES)] for i in range(len(a))]
    return a


@functools.cache
def _action_time_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A SkillCorner corner whose kick the ball's rest and release measure (ADR-135), in two games: game 2 is game 1
    100 s later, so the restart gaps differ. The ids are numbers, as the catalogue's (a text id's other spelling would
    be another id)."""
    from tests.tracking.test_action_time import _corner_match

    a, f = _corner_match()
    a = a.assign(team_id=cat._HOME, player_id=a["player_id"].map(lambda v: v if pd.isna(v) else 7).astype("Int64"))
    g2 = a["game_id"].iloc[0] + GAME2_OFFSET
    a2 = a.assign(game_id=g2, time_seconds=a["time_seconds"] + 100.0, action_id=a["action_id"] + len(a))
    f2 = f.assign(game_id=g2, time_seconds=f["time_seconds"] + 100.0, frame_id=f["frame_id"] + 1000)
    return pd.concat([a, a2], ignore_index=True), pd.concat([f, f2], ignore_index=True)


@functools.cache
def _xg_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A pass, an open-play shot, a penalty and a shoot-out penalty with the shot's frame (ADR-136), doubled."""
    from tests.xg.test_compute import _match
    from tests.xg.test_scene import _frame, _frames

    a = two_games(_match())
    g2 = a["game_id"] != a["game_id"].iloc[0]
    oid = a["original_event_id"].astype(str)
    a["original_event_id"] = oid.where(~g2, oid + "-g2")  # a feed's event ids are unique
    return a, two_games(_frames(_frame(100, 10.0)))


@functools.cache
def _xg_freeze_frames() -> pd.DataFrame:
    """The StatsBomb freeze frames of the xG fixture's open-play shots (``shot-1`` and game 2's ``shot-1-g2``), parsed
    as a feed gives them."""
    from silly_kicks.providers.statsbomb import parse_shot_freeze_frames

    players = [(10, True, False, [80.0, 45.0]), (20, False, False, [100.0, 42.0]), (21, False, True, [118.0, 40.0])]
    events = [
        {
            "id": event_id,
            "type": {"name": "Shot"},
            "location": [102.0, 40.0],
            "shot": {
                "freeze_frame": [
                    {"location": loc, "position": {"id": 1 if gk else 23}, "teammate": mate}
                    for _pid, mate, gk, loc in players
                ]
            },
        }
        for event_id in ("shot-1", "shot-1-g2")
    ]
    return parse_shot_freeze_frames(events, shot_fidelity_version=2)


@functools.cache
def _xg_model() -> Any:
    from tests.xg.test_compute import _model

    return _model("shot_context")


@functools.cache
def _xg_features() -> tuple[pd.DataFrame, np.ndarray]:
    from silly_kicks.xg import XG_CONTEXT_FEATURES
    from tests.xg.test_model import _data

    return _data(XG_CONTEXT_FEATURES)


def _refit_value(pname: str, entry: Entry) -> Any:
    """The input of a refit callable's parameter, or ``_NO_REFIT_VALUE``."""
    if entry.module == "silly_kicks.spadl.schema" and pname == "actions":
        return _timed_actions().copy()
    if entry.module == "silly_kicks.tracking._action_time" and pname in ("actions", "frames"):
        return _action_time_pair()[pname == "frames"].copy()
    if entry.key == "silly_kicks.tracking.schema.z_source_for":
        if pname == "provider":
            return "gradientsports"  # a provider whose z source reads each row's visibility (ADR-125)
        if pname == "frames":
            f = fixture("TF")
            f["visibility"] = np.arange(len(f)) % 2 == 0
            return f
    if entry.module.startswith("silly_kicks.xg."):
        if pname in ("actions", "frames"):
            return _xg_pair()[pname == "frames"].copy()
        if pname == "model":
            return copy.deepcopy(_xg_model())
        if pname == "freeze_frames":
            return _xg_freeze_frames().copy()
        if pname in ("features", "goals"):
            x, y = _xg_features()
            return x.copy() if pname == "features" else y.copy()
    return _NO_REFIT_VALUE


def build_value(pname: str, fam: str, entry: Entry) -> Any:
    """The input for one parameter, or :class:`NeedInput`."""
    import silly_kicks.tracking as T

    if (got := _refit_value(pname, entry)) is not _NO_REFIT_VALUE:
        return got
    if pname in (*ACTIONS_PARAMS, *FRAMES_PARAMS, *ONE_FRAME_PARAMS, "atomic_actions", "links", "visible_area"):
        return _tracking_value(pname, fam, entry)
    if pname in CONSTANTS:
        return CONSTANTS[pname]
    spadl = fam in ("spadl", "atomic")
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

        return identify_corners(fixture("SP"), provider="statsbomb")
    if pname == "df" and entry.name in ("validate_spadl", "reflect", "reflect_columns", "validate_atomic_spadl"):
        return fixture("AT" if entry.name == "validate_atomic_spadl" else "SP")
    if pname == "model" and "win_probability" in entry.module:
        from silly_kicks.win_probability import WinProbabilityModel

        return copy.deepcopy(WinProbabilityModel.bundled())
    if pname == "xsuccess_model":
        from silly_kicks.xsuccess import XSuccessModel

        return XSuccessModel.bundled()
    if entry.name == "align_join_keys" and pname in ("left", "right", "keys"):
        return {"left": fixture("SP"), "right": fixture("SP_GAMES"), "keys": ["game_id"]}[pname]
    raise NeedInput(f"no builder for {pname!r}")


#: Keyword arguments that a callable takes through ``**kwargs`` (G3: the orientation pair's detector arguments).
CALL_EXTRAS: dict[str, dict[str, Any]] = {
    "silly_kicks.spadl.orientation.validate_input_convention": {
        "match_col": "game_id",
        "x_max": 105.0,
        "on_mismatch": "silent",
    },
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


def resolve(entry: Entry) -> tuple[dict[str, Any], str]:
    """The keyword arguments of one call: every required parameter, and the optional tables the gate always passes."""
    fam = family(entry)
    kw = {}
    for p in entry.params:
        if p in entry.required or p in ("actions", "frames", "frame", "games"):
            kw[p] = build_value(p, fam, entry)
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
        return getattr(copy.deepcopy(_xg_model()), entry.name)  # the library xG ships no weights (ADR-136)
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
