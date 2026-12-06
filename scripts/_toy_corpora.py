"""Toy staged-layout corpora for the stage-contract parity tests and the scaffolder (ADR-128).

Every builder writes the SAME layout an HF job reads, so a migrated pipeline's toy ``--run-all`` exercises
the real data path:

* flat (``kind = "flat_tc3"``): ``shards/<generation>/<provider>__<game>.parquet`` (frames),
  ``_actions/<provider>__<game>.parquet`` (SPADL actions) and ``home_teams.json`` (``{game_id: home}``);
* per-game (``kind = "pergame"``): ``<provider>-<game>/frames.parquet`` (+ ``actions.parquet``,
  ``shots.parquet``).

Each builder is a pure function of its arguments: two builds with the same arguments are byte-identical
(asserted in ``tests/scripts/test_toy_corpora.py``). Toy dataset names are never in
``datasets.lock.json``, so a toy corpus's identity is its file-listing digest (``_stages._dataset_identity``).

``TOY_PARAMS`` maps each migrated module to the CLI arguments its toy ``--run-all`` needs, and
``TOY_BUILDERS`` to the builder that returns its ``--data-root``; the migration tasks add one entry each
and the compute gate asserts the mapping covers every compliant module.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import pathlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from scripts._parquet_bytes import read_parquet_file

#: The generation directory name of every toy flat corpus (a staged corpus has exactly one).
TOY_GENERATION = "0123456789abcdef"

#: The id dtypes each provider's STAGED data really carries, measured from the parquet schemas of the staged
#: datasets (tc3, xshot17, xshot115, xcross_probe, sb360; 2026-10-20). ``"int"``: ``game_id`` int64; frames
#: ``player_id`` Int64 (``<NA>`` on the ball row) and ``team_id`` float64 (NaN); actions ids int64.
#: ``"str"``: ``game_id`` / ``player_id`` str (None on the ball row); frames ``team_id`` a category of str;
#: actions ids str. So a combined multi-provider output MIXES int and str ids -- the defect class Cycle 1
#: found only on real HF because every toy carried ONE id type (ADR-128). Every toy unit is written through
#: `staged_frames` / `staged_actions` so the toys reproduce it.
PROVIDER_ID_KIND: Mapping[str, str] = {
    "gradientsports": "int",
    "statsbomb": "int",
    "idsse": "str",
    "sportec": "str",
    "skillcorner": "str",
    # test-only (never staged): the integration tests' "synthetic" provider keeps the original int toy ids
    "synthetic": "int",
}
_ID_COLUMNS = ("game_id", "player_id", "team_id")


def _as_int_id(v):
    """An int id from a toy id: ints stay; ``"p10"`` / ``"a10"`` -> 1010 / 2010 (a stable, disjoint map);
    the ball's ``"ball"`` / -1 / None / NA -> None."""
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) or v in ("ball", -1):
        return None
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return int(v)
    s = str(v)
    if s[:1] in ("p", "a") and s[1:].isdigit():
        return (1000 if s[0] == "p" else 2000) + int(s[1:])
    return int(s)


def _as_str_id(v):
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) or v in ("ball", -1):
        return None
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def staged_frames(frames: pd.DataFrame, kind: str) -> pd.DataFrame:
    """A toy frame table with the id dtypes a provider of ``kind`` really stages (`PROVIDER_ID_KIND`)."""
    out = frames.copy()
    if kind == "int":
        out["game_id"] = out["game_id"].map(_as_int_id).astype("int64")
        out["player_id"] = pd.array(out["player_id"].map(_as_int_id).tolist(), dtype="Int64")
        out["team_id"] = out["team_id"].map(_as_int_id).astype("float64")
    elif kind == "str":
        out["game_id"] = out["game_id"].map(_as_str_id).astype(object)
        out["player_id"] = out["player_id"].map(_as_str_id).astype(object)
        out["team_id"] = out["team_id"].map(_as_str_id).astype("category")
    else:
        raise ValueError(f"unknown id kind {kind!r}")
    return out


def staged_actions(actions: pd.DataFrame, kind: str) -> pd.DataFrame:
    """A toy actions table with the id dtypes a provider of ``kind`` really stages (`PROVIDER_ID_KIND`)."""
    out = actions.copy()
    for c in (c for c in _ID_COLUMNS if c in out.columns):
        if kind == "int":
            out[c] = out[c].map(_as_int_id).astype("int64")
        elif kind == "str":
            out[c] = out[c].map(_as_str_id).astype(object)
        else:
            raise ValueError(f"unknown id kind {kind!r}")
    return out


def staged_home(team, kind: str):
    """A ``home_teams.json`` value in the provider's id type (the map's values are team ids)."""
    return _as_int_id(team) if kind == "int" else _as_str_id(team)


def ghost_gk_frames(
    *,
    home_team_id: int = 1,
    away_team_id: int = 2,
    period_id: int = 1,
    frame_id: int = 1,
    game_id: str = "100",
    timestamp: float = 1.0,
    source_provider: str = "gradientsports",
) -> pd.DataFrame:
    """Synthetic frames with ball, GK, defenders, attackers.

    ORIENTED (ADR-028): every non-ball row carries ``team_attacking_direction``, so
    ``acting_team_attacks_rtl`` can resolve a real per-action flip. The scene is
    home-attacks-right (frame-LTR): the home GK sits at x=5 defending the x=0 goal,
    so the home team attacks x=105 -> "ltr"; the away GK sits at x=100 defending the
    x=105 goal, so the away team attacks x=0 -> "rtl". Ball rows carry None, which is
    what ``convert_to_frames`` emits and what the helper filters out anyway.

    Before this column existed the fixture always took the all-False no-flip path, so
    every away-team action it fed to ``add_ghost_gk`` / ``ghost_gk_xfns`` silently
    mixed coordinate conventions and was never exercised against ADR-028.

    Moved here from ``tests/tracking/test_ghost_gk.py::_make_ghost_gk_frames`` (ADR-128, which keeps that
    name as an alias) so the toy corpora and the unit tests share ONE synthesis.
    """
    rows = []
    base = {
        "game_id": game_id,
        "period_id": period_id,
        "frame_id": frame_id,
        "timestamp": timestamp,
        "ball_state": "alive",
        "time_seconds": timestamp,
        # A REAL, classified provider: the ghost-GK trainer's detected-only filter (spec 4.3, PR-S115) calls
        # keeper_detection_mask, which fail-closes on an unregistered provider. Gradient Sports is detection-aware
        # since 4.144.0, so every object carries its flag; all detected keeps the filter a no-op.
        "source_provider": source_provider,
        "visibility": True,
    }
    # Ball
    rows.append(
        {
            **base,
            "player_id": "ball",
            "team_id": None,
            "x": 50.0,
            "y": 34.0,
            "vx": 2.0,
            "vy": 0.0,
            "speed": 2.0,
            "is_ball": True,
            "is_goalkeeper": False,
            "team_attacking_direction": None,
        }
    )
    # Home GK (defending goal at x=0 -> home attacks x=105 -> "ltr")
    rows.append(
        {
            **base,
            "player_id": "p1",
            "team_id": home_team_id,
            "x": 5.0,
            "y": 34.0,
            "vx": 0.0,
            "vy": 0.0,
            "speed": 0.0,
            "is_ball": False,
            "is_goalkeeper": True,
            "team_attacking_direction": "ltr",
        }
    )
    # Home defenders (4)
    for i, (px, py) in enumerate([(20, 25), (22, 30), (21, 38), (23, 45)]):
        rows.append(
            {
                **base,
                "player_id": f"p{10 + i}",
                "team_id": home_team_id,
                "x": float(px),
                "y": float(py),
                "vx": 0.5,
                "vy": 0.0,
                "speed": 0.5,
                "is_ball": False,
                "is_goalkeeper": False,
                "team_attacking_direction": "ltr",
            }
        )
    # Away attackers (4)
    for i, (px, py) in enumerate([(40, 30), (45, 34), (38, 40), (50, 34)]):
        rows.append(
            {
                **base,
                "player_id": f"a{10 + i}",
                "team_id": away_team_id,
                "x": float(px),
                "y": float(py),
                "vx": -1.0,
                "vy": 0.0,
                "speed": 1.0,
                "is_ball": False,
                "is_goalkeeper": False,
                "team_attacking_direction": "rtl",
            }
        )
    # Away GK (defending goal at x=105 -> away attacks x=0 -> "rtl")
    rows.append(
        {
            **base,
            "player_id": "a1",
            "team_id": away_team_id,
            "x": 100.0,
            "y": 34.0,
            "vx": 0.0,
            "vy": 0.0,
            "speed": 0.0,
            "is_ball": False,
            "is_goalkeeper": True,
            "team_attacking_direction": "rtl",
        }
    )
    return pd.DataFrame(rows)


def _game_frames(
    game: str, provider: str, *, n_frames: int, seed: int, dt: float = 0.04, keeper_visibility: bool = False
) -> pd.DataFrame:
    """One toy game: ``n_frames`` ghost scenes ``dt`` seconds apart with a seeded, per-game jitter (so
    folds differ). ``keeper_visibility`` adds a detection-aware ``visibility`` flag: every row is detected
    except the two keepers on every third frame (so a detected-only filter keeps a strict subset)."""
    # A STABLE per-game stream (never `hash()`, which is salted per process).
    rng = np.random.default_rng([seed, int(hashlib.sha256(game.encode("utf-8")).hexdigest()[:8], 16)])
    frames = []
    for f in range(1, n_frames + 1):
        scene = ghost_gk_frames(game_id=game, frame_id=f, timestamp=float(f) * dt, source_provider=provider)
        moving = ~scene["is_ball"]
        scene.loc[moving, "x"] = (scene.loc[moving, "x"] + rng.normal(0.0, 0.5, int(moving.sum()))).round(6)
        scene.loc[moving, "y"] = (scene.loc[moving, "y"] + rng.normal(0.0, 0.5, int(moving.sum()))).round(6)
        if keeper_visibility:
            hidden = scene["is_goalkeeper"].to_numpy(dtype=bool) & (f % 3 == 0)
            scene["visibility"] = pd.array(~hidden, dtype="boolean")
        frames.append(scene)
    return pd.concat(frames, ignore_index=True)


def _game_actions(game: str, *, n_frames: int, home: int, away: int) -> pd.DataFrame:
    """Minimal SPADL actions for one toy game: alternating home/away passes and one shot per side."""
    from silly_kicks.spadl import SPADL_COLUMNS

    rows = []
    for i in range(max(2, n_frames // 10)):
        team = home if i % 2 == 0 else away
        rows.append(
            {
                "game_id": game,
                "original_event_id": f"{game}-{i}",
                "action_id": i,
                "period_id": 1,
                "time_seconds": float(i) * 0.4,
                "team_id": team,
                "player_id": 10 + i % 4,
                "start_x": 40.0 + i,
                "start_y": 34.0,
                "end_x": 50.0 + i,
                "end_y": 34.0,
                "type_id": 11 if i in (2, 3) else 0,  # 11 = shot, 0 = pass
                "result_id": 1,
                "bodypart_id": 0,
                "shot_blocked": pd.NA,
                "cross_blocked": pd.NA,
                "cross_native": pd.NA,  # ADR-133 SPADL column
                "time_source": "event",  # ADR-135 SPADL column (the source of each row's time)
            }
        )
    # The toy frames key games by string id; the actions keep the SAME key (game_id is not cast).
    return pd.DataFrame(rows).astype({c: d for c, d in SPADL_COLUMNS.items() if c != "game_id"})


def build_flat_corpus(
    root: str | pathlib.Path,
    *,
    n_games: int,
    providers: Sequence[str],
    seed: int = 0,
    n_frames: int = 40,
    dt: float = 0.04,
    heavy_frames: int | None = None,
    detection_aware: frozenset[str] = frozenset(),
) -> pathlib.Path:
    """Write ONE toy flat dataset IN ``root`` and return ``root``.

    Games are numbered ``100, 101, ...`` and assigned to ``providers`` round-robin, so a two-provider corpus
    has both providers in every CV split that ``StratifiedGroupKFold`` can draw. ``heavy_frames`` (if set)
    makes the FIRST game heavy, so at W >= 2 it finishes last in its extract job (the parity non-vacuity);
    a provider in ``detection_aware`` carries the keeper ``visibility`` flag (``_game_frames``).
    """
    root = pathlib.Path(root)
    shards = root / "shards" / TOY_GENERATION
    actions_dir = root / "_actions"
    shards.mkdir(parents=True, exist_ok=True)
    actions_dir.mkdir(parents=True, exist_ok=True)
    home_teams: dict[str, object] = {}
    for g in range(n_games):
        game = str(100 + g)
        provider = providers[g % len(providers)]
        kind = PROVIDER_ID_KIND[provider]
        stem = f"{provider}__{game}"
        n = heavy_frames if (heavy_frames is not None and g == 0) else n_frames
        frames = _game_frames(
            game, provider, n_frames=n, seed=seed, dt=dt, keeper_visibility=provider in detection_aware
        )
        staged_frames(frames, kind).to_parquet(shards / f"{stem}.parquet", index=False)
        actions = staged_actions(_game_actions(game, n_frames=n, home=1, away=2), kind)
        actions.to_parquet(actions_dir / f"{stem}.parquet", index=False)
        home_teams[game] = staged_home(1, kind)
    (root / "home_teams.json").write_text(json.dumps(home_teams, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return root


def build_pergame_corpus(
    root: str | pathlib.Path,
    *,
    n_games: int,
    provider: str,
    seed: int = 0,
    n_frames: int = 40,
) -> pathlib.Path:
    """Write ONE toy per-game dataset IN ``root`` (``<provider>-<game>/frames.parquet`` + actions + shots)."""
    from scripts.hf_jobs.datasets import pergame_name

    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for g in range(n_games):
        game = str(100 + g)
        gdir = root / pergame_name(provider, game)
        gdir.mkdir(parents=True, exist_ok=True)
        kind = PROVIDER_ID_KIND[provider]
        frames = staged_frames(_game_frames(game, provider, n_frames=n_frames, seed=seed), kind)
        frames.to_parquet(gdir / "frames.parquet", index=False)
        actions = staged_actions(_game_actions(game, n_frames=n_frames, home=1, away=2), kind)
        actions.to_parquet(gdir / "actions.parquet", index=False)
        actions[actions["type_id"] == 11].to_parquet(gdir / "shots.parquet", index=False)
    return root


def build_ghost_corpus(
    root: str | pathlib.Path, *, n_games: int = 6, n_frames: int = 40, heavy_frames: int = 400
) -> pathlib.Path:
    """ONE toy flat ghost-GK dataset IN ``root``: games ``100..`` alternating a detection-aware
    ``skillcorner`` (keeper ``visibility`` flag, so the detected-only filter and the selection-bias counters
    run; string ids) and a fully-observed ``gradientsports`` (integer ids), the real tc3 id mix; frames 1 s
    apart (so ``--subsample-fps 1`` keeps every frame); SPADL actions and ``home_teams.json``. The first
    game is HEAVY (``heavy_frames``)."""
    return build_flat_corpus(
        root,
        n_games=n_games,
        providers=("skillcorner", "gradientsports"),
        n_frames=n_frames,
        dt=1.0,
        heavy_frames=heavy_frames,
        detection_aware=frozenset({"skillcorner"}),
    )


def xshot_frame_rows(fid: int, t: float, ball_x: float) -> list[dict]:
    """One frame's full-schema rows: ball + team-1 (defends x=0) + team-2 (attacks, carrier near the ball).
    ``ball_x`` drives the goal distance ``r``, the dominant feature. Moved from
    ``tests/tracking/test_xshot_occurrence_integration.py::_xshot_frame_rows`` (ADR-128; that name stays an
    alias) so the toy corpus and the integration tests share ONE synthesis."""
    rows = [
        dict(
            player_id=-1, team_id=-1, is_ball=True, is_goalkeeper=False, x=ball_x, y=34.0, frame_id=fid, time_seconds=t
        ),
        dict(player_id=10, team_id=1, is_ball=False, is_goalkeeper=True, x=2.0, y=34.0, frame_id=fid, time_seconds=t),
        dict(player_id=20, team_id=2, is_ball=False, is_goalkeeper=True, x=103.0, y=34.0, frame_id=fid, time_seconds=t),
        # team-2 carrier 0.3 m from the ball -> possession resolves to team 2.
        dict(
            player_id=21,
            team_id=2,
            is_ball=False,
            is_goalkeeper=False,
            x=ball_x + 0.3,
            y=34.0,
            frame_id=fid,
            time_seconds=t,
        ),
    ]
    for k in range(5):  # team-1 outfield defenders
        rows.append(
            dict(
                player_id=11 + k,
                team_id=1,
                is_ball=False,
                is_goalkeeper=False,
                x=6.0 + k,
                y=28.0 + 2 * k,
                frame_id=fid,
                time_seconds=t,
            )
        )
    for k in range(4):  # team-2 outfield attackers
        rows.append(
            dict(
                player_id=22 + k,
                team_id=2,
                is_ball=False,
                is_goalkeeper=False,
                x=ball_x + 2 + k,
                y=30.0 + 2 * k,
                frame_id=fid,
                time_seconds=t,
            )
        )
    return rows


def finalize_xshot_frames(rows: list[dict], game) -> pd.DataFrame:
    """The constant per-game columns of a toy xShot frame table (moved with ``xshot_frame_rows``)."""
    frames = pd.DataFrame(rows)
    frames["game_id"] = game
    frames["period_id"] = 1
    frames["z"] = 0.0
    frames["frame_rate"] = 10.0
    frames["ball_state"] = "alive"
    # ADR-130: a toy dataset is staged like a real one, with the stoppage columns (all frames live here).
    frames["stoppage_state"] = "live"
    frames["stoppage_source"] = "events"
    return frames


def xshot_game(game, *, episodes: int = 20, degenerate: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One toy xShot game: ``(frames, shots)``.

    LEARNABLE (``degenerate=False``): pre-shot frames put the ball NEAR the attacked goal (small ``r``) and
    quiet frames keep it in the attacking third but farther (larger ``r``), so ``r`` cleanly predicts the
    label -- ``episodes`` x (3 positive near + 3 negative far). DEGENERATE: every frame has IDENTICAL
    features (ball fixed at x=20), so no model beats the base rate and the acceptance gates must fail.
    """
    from silly_kicks.spadl import config as spadlconfig

    rows: list[dict] = []
    shot_times: list[float] = []
    fid = 0
    for ep in range(episodes):
        if degenerate:
            base = ep * 6.0
            shot_times.append(base + 0.3)
            specs = [(base, 20.0), (base + 2.5, 20.0), (base + 3.5, 20.0)]
        else:
            base = ep * 7.0
            shot_times.append(base + 0.9)  # one shot covers the 3 near frames (each within 1 s)
            specs = [(base, 8.0), (base + 0.3, 8.0), (base + 0.6, 8.0)]
            specs += [(base + 2.5, 30.0), (base + 3.0, 30.0), (base + 3.5, 30.0)]
        for t, ball_x in specs:
            rows.extend(xshot_frame_rows(fid, t, ball_x))
            fid += 1
    shots = pd.DataFrame(
        {
            "game_id": [game] * len(shot_times),
            "period_id": [1] * len(shot_times),
            "team_id": [2] * len(shot_times),
            "time_seconds": shot_times,
            "type_id": [spadlconfig.actiontype_id["shot"]] * len(shot_times),
        }
    )
    return finalize_xshot_frames(rows, game), shots


#: The toy xShot corpus's providers, one per game: 6 SkillCorner then 2 Gradient Sports (so a three-arm
#: payload has public / sc_extended / full arms that all differ -- the paired path).
XSHOT_TOY_PROVIDERS = ("skillcorner",) * 6 + ("gradientsports",) * 2


def build_xshot_corpus(
    root: str | pathlib.Path,
    *,
    providers: Sequence[str] = XSHOT_TOY_PROVIDERS,
    episodes: int = 20,
    heavy_episodes: int | None = 120,
    degenerate: bool = False,
) -> pathlib.Path:
    """ONE toy flat xShot dataset IN ``root``: game ``100 + g`` of ``providers[g]``, frames (with
    ``source_provider``) + the shot actions as ``_actions/`` + ``home_teams.json``. The first game is HEAVY
    (``heavy_episodes``), so at W >= 2 it finishes last in its extract job (the parity non-vacuity)."""
    root = pathlib.Path(root)
    shards = root / "shards" / TOY_GENERATION
    actions_dir = root / "_actions"
    shards.mkdir(parents=True, exist_ok=True)
    actions_dir.mkdir(parents=True, exist_ok=True)
    home: dict[str, object] = {}
    for g, provider in enumerate(providers):
        game = 100 + g
        kind = PROVIDER_ID_KIND[provider]
        n_ep = heavy_episodes if (heavy_episodes is not None and g == 0) else episodes
        frames, shots = xshot_game(game, episodes=n_ep, degenerate=degenerate)
        frames["source_provider"] = provider
        frames["visibility"] = True  # every object detected (GS / SkillCorner are detection-aware)
        stem = f"{provider}__{game}"
        staged_frames(frames, kind).to_parquet(shards / f"{stem}.parquet", index=False)
        staged_actions(shots, kind).to_parquet(actions_dir / f"{stem}.parquet", index=False)
        home[str(game)] = staged_home(1, kind)
    (root / "home_teams.json").write_text(json.dumps(home, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return root


def xshot_arms(root: str | pathlib.Path, *, paired: bool) -> str:
    """The launcher's neutral ``--arms-json`` for a toy xShot dataset, keyed by the IN-JOB match key
    ``<source_provider>__<provider>-<game>`` (``arm_policy._injob_key``; not imported here, so the
    launcher-only policy module stays out of every import closure but the launcher's). ``paired``: games 0-3
    ``public`` and every game ``sc_extended`` (the two-arm paired path, ADR-132); else ONE all-``public`` arm."""
    stems = sorted(p.stem for p in (pathlib.Path(root) / "shards" / TOY_GENERATION).glob("*.parquet"))
    stems.sort(key=lambda s: int(s.partition("__")[2]))
    return _xshot_arms_payload([s.partition("__")[0] for s in stems], paired=paired)


def _xshot_arms_payload(providers: Sequence[str], *, paired: bool) -> str:
    """`xshot_arms` from the per-game providers alone (game ``100 + g`` of ``providers[g]``)."""
    keys = [f"{prov}__{prov}-{100 + g}" for g, prov in enumerate(providers)]
    if not paired:
        return json.dumps({"arms": {"public": keys}, "ship_order": ["public"]}, sort_keys=True)
    payload = {
        "arms": {"public": keys[:4], "sc_extended": keys},
        "ship_order": ["public", "sc_extended"],
    }
    return json.dumps(payload, sort_keys=True)


def xcross_frame_rows(fid: int, t: float, ball_x: float) -> list[dict]:
    """One frame's rows in the WIDE corridor (y=8). Team-1 defends x=0 (GK x=2); team-2 attacks + carries
    the ball near the byline. ``ball_x`` (= carrier gr_x, goal at 0) drives dist_endline, the learnable
    signal (near byline -> cross imminent -> positive). Moved from
    ``tests/tracking/test_xcross_attempt_integration.py::_xcross_frame_rows`` (ADR-128) so the toy corpus
    and the integration tests share ONE synthesis."""

    def _r(pid, tid, x, y, *, is_ball=False, is_gk=False):
        return dict(
            player_id=pid,
            team_id=tid,
            is_ball=is_ball,
            is_goalkeeper=is_gk,
            x=x,
            y=y,
            frame_id=fid,
            time_seconds=t,
        )

    rows = [
        _r(-1, -1, ball_x, 8.0, is_ball=True),
        _r(10, 1, 2.0, 34.0, is_gk=True),
        _r(20, 2, 103.0, 34.0, is_gk=True),
        _r(21, 2, ball_x + 0.3, 8.0),  # team-2 carrier 0.3 m from the ball -> possession = team 2
    ]
    rows += [_r(11 + k, 1, 6.0 + k, 28.0 + 2 * k) for k in range(5)]  # team-1 defenders (box near x=0)
    rows += [_r(22 + k, 2, 8.0 + k, 30.0 + 2 * k) for k in range(4)]  # team-2 attackers (box)
    return rows


def finalize_xcross_frames(rows: list[dict], game, provider: str = "synthetic") -> pd.DataFrame:
    """The constant per-game columns of a toy xCross frame table (moved with ``xcross_frame_rows``)."""
    frames = pd.DataFrame(rows)
    frames["game_id"] = game
    frames["period_id"] = 1
    frames["z"] = 0.0
    frames["frame_rate"] = 10.0
    frames["ball_state"] = "alive"
    # ADR-130: a toy dataset is staged like a real one, with the stoppage columns (all frames live here).
    frames["stoppage_state"] = "live"
    frames["stoppage_source"] = "events"
    frames["source_provider"] = provider
    frames["visibility"] = True  # every object detected (a detection-aware provider carries its flag)
    frames["vx"] = 0.0
    frames["vy"] = 0.0
    return frames


def xcross_game(game, *, episodes: int = 20, learnable: bool = True, provider: str = "synthetic"):
    """One toy xCross game: ``(frames, actions)``. LEARNABLE: near-byline frames (small dist_endline)
    precede a cross -> positive; farther wide frames -> negative. ``learnable=False`` fixes the carrier
    position, so no model beats the base rate (the gates FAIL)."""
    from silly_kicks.spadl import config as spadlconfig

    rows: list[dict] = []
    cross_times: list[float] = []
    fid = 0
    for ep in range(episodes):
        base = ep * 7.0
        cross_times.append(base + 0.9)  # one cross covers the 3 near frames (each within 1 s)
        near_x = 8.0 if learnable else 20.0
        far_x = 30.0 if learnable else 20.0
        specs = [(base, near_x), (base + 0.3, near_x), (base + 0.6, near_x)]
        specs += [(base + 2.5, far_x), (base + 3.0, far_x), (base + 3.5, far_x)]
        for t, ball_x in specs:
            rows.extend(xcross_frame_rows(fid, t, ball_x))
            fid += 1
    actions = pd.DataFrame(
        {
            "game_id": [game] * len(cross_times),
            "action_id": list(range(len(cross_times))),
            "period_id": [1] * len(cross_times),
            "team_id": [2] * len(cross_times),
            "time_seconds": cross_times,
            "type_id": [spadlconfig.actiontype_id["cross"]] * len(cross_times),
            "result_id": [spadlconfig.result_id["success"]] * len(cross_times),
            # The carrier (player 21) crosses from the wide byline area, in SPADL LTR (the delivery rule reads it).
            "player_id": [21] * len(cross_times),
            "start_x": [97.0] * len(cross_times),
            "start_y": [60.0] * len(cross_times),
            "cross_native": pd.array([True] * len(cross_times), dtype="boolean"),  # ADR-133 SPADL column
        }
    )
    return finalize_xcross_frames(rows, game, provider), actions


def build_xcross_corpus(
    root: str | pathlib.Path,
    *,
    providers: Sequence[str] = XSHOT_TOY_PROVIDERS,
    episodes: int = 20,
    heavy_episodes: int | None = 120,
    learnable: bool = True,
) -> pathlib.Path:
    """ONE toy flat xCross dataset IN ``root``: game ``100 + g`` of ``providers[g]``, frames + the cross
    actions as ``_actions/`` + ``home_teams.json`` (team 1 is home; xcross signs score_differential from
    HOME). The first game is HEAVY (``heavy_episodes``) for the extract non-vacuity."""
    root = pathlib.Path(root)
    shards = root / "shards" / TOY_GENERATION
    actions_dir = root / "_actions"
    shards.mkdir(parents=True, exist_ok=True)
    actions_dir.mkdir(parents=True, exist_ok=True)
    home: dict[str, object] = {}
    for g, provider in enumerate(providers):
        game = 100 + g
        kind = PROVIDER_ID_KIND[provider]
        n_ep = heavy_episodes if (heavy_episodes is not None and g == 0) else episodes
        frames, actions = xcross_game(game, episodes=n_ep, learnable=learnable, provider=provider)
        stem = f"{provider}__{game}"
        staged_frames(frames, kind).to_parquet(shards / f"{stem}.parquet", index=False)
        staged_actions(actions, kind).to_parquet(actions_dir / f"{stem}.parquet", index=False)
        home[str(game)] = staged_home(1, kind)
    (root / "home_teams.json").write_text(json.dumps(home, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return root


def build_xcross_probe_corpus(
    root: str | pathlib.Path, *, n_games: int = 3, provider: str = "gradientsports", episodes: int = 6
) -> pathlib.Path:
    """ONE toy PER-GAME probe dataset IN ``root`` (the staged ``xcross_probe`` layout:
    ``<provider>-<game>/frames.parquet`` + ``actions.parquet``) of ``provider`` games ``200 + g``."""
    from scripts.hf_jobs.datasets import pergame_name

    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for g in range(n_games):
        game = 200 + g
        frames, actions = xcross_game(game, episodes=episodes, provider=provider)
        kind = PROVIDER_ID_KIND[provider]
        gdir = root / pergame_name(provider, str(game))
        gdir.mkdir(parents=True, exist_ok=True)
        staged_frames(frames, kind).to_parquet(gdir / "frames.parquet", index=False)
        staged_actions(actions, kind).to_parquet(gdir / "actions.parquet", index=False)
    return root


#: The committed raw StatsBomb event fixtures a toy open-data tree is built from.
_SB_RAW_EVENTS = pathlib.Path(__file__).resolve().parents[1] / "tests" / "datasets" / "statsbomb" / "raw" / "events"


def _goals(events: list[dict], team_id: int) -> int:
    """Goals scored FOR ``team_id``: its shots that ended in a goal plus the opponents' own goals."""
    n = 0
    for e in events:
        etype = e.get("type", {}).get("name")
        team = e.get("team", {}).get("id")
        if etype == "Shot" and team == team_id and e.get("shot", {}).get("outcome", {}).get("name") == "Goal":
            n += 1
        if etype == "Own Goal For" and team == team_id:
            n += 1
    return n


#: The synthesized HEAVY toy match: it sorts FIRST among the open-data keys and carries about seven times
#: the events of any fixture (measured warm: 1.8 s against 0.2-0.4 s), so at W >= 2 it finishes last in its
#: job and completion order differs from key order -- the parity tests' non-vacuity (spec 5.2), which a
#: per-worker import warm-up of about 2.5 s would otherwise turn into a coin flip. Built from fixture 7298
#: replayed six times as extra time.
HEAVY_MATCH_ID = "1000000"


def _shift_clock(stamp: str, minutes: int) -> str:
    """``HH:MM:SS.mmm`` plus ``minutes``."""
    h, m, s = stamp.split(":")
    total = int(h) * 60 + int(m) + minutes
    return f"{total // 60:02d}:{total % 60:02d}:{s}"


def _with_extra_time(events: list[dict], *, copies: int) -> list[dict]:
    """``events`` followed by ``copies`` replays of its periods 1-2 as extra-time periods 3-4.

    Each replay gets fresh ids (links kept), a later block of the period clock (60 minutes per replay), and
    indices after everything before it, so the match stays chronological and only grows.
    """
    out = list(events)
    for k in range(1, copies + 1):
        base = len(out)
        for e in events:
            if e.get("period") not in (1, 2) or e.get("type", {}).get("name") == "Starting XI":
                continue
            c = json.loads(json.dumps(e))
            c["id"] = f"{e['id']}-et{k}"
            c["index"] = int(e["index"]) + base
            c["period"] = int(e["period"]) + 2
            c["minute"] = int(e.get("minute", 0)) + 60 * k
            c["timestamp"] = _shift_clock(str(e.get("timestamp", "00:00:00.000")), 60 * (k - 1))
            if "related_events" in c:
                c["related_events"] = [f"{r}-et{k}" for r in c["related_events"]]
            out.append(c)
    return out


def build_open_data(
    root: str | pathlib.Path,
    *,
    match_ids: Sequence[str] = ("3754058", "7298", "7584"),
    heavy_first: bool = True,
    heavy_id: str = HEAVY_MATCH_ID,
    aliases: Mapping[str, str] | None = None,
    nonfinite_in: str | None = None,
    season_id: int = 106,
    season_name: str = "2022",
) -> pathlib.Path:
    """Write a toy StatsBomb open-data tree (the ``github.com/statsbomb/open-data`` layout) under ``root``.

    ``data/competitions.json`` lists ONE competition (43/``season_id``, default 106), ``data/matches/43/<season>.json``
    lists the matches, ``data/events/<id>.json`` copies the committed raw fixtures, and ``data/lineups/<id>.json`` is
    built from each match's two "Starting XI" events. The first "Starting XI" team is the home team. With
    ``heavy_first`` the tree also holds the heavy match ``heavy_id`` (default ``HEAVY_MATCH_ID``, see its
    comment), listed first. ``aliases`` (``{new id: fixture id}``) adds copies of a fixture under new ids.
    ``nonfinite_in`` names a match whose first ``Pass`` event loses its ``location``: its SPADL start is then
    NaN, so the xsuccess corpus holds a row with a non-finite feature (HFU fit-units spec 3.5). Serve it with
    ``tests/scripts/_open_data_server.serve_open_data`` and point statsbombpy at it with
    ``SILLY_KICKS_OPEN_DATA_BASE`` (``scripts._sb_open_data.pin_open_data_revision``).
    """
    root = pathlib.Path(root)
    data = root / "data"
    for sub in ("matches/43", "events", "lineups"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    sources = {mid: json.loads((_SB_RAW_EVENTS / f"{mid}.json").read_bytes()) for mid in match_ids}
    if heavy_first:
        heavy = _with_extra_time(json.loads((_SB_RAW_EVENTS / "7298.json").read_bytes()), copies=6)
        sources = {heavy_id: heavy, **sources}
    for new_id, fixture in (aliases or {}).items():
        sources[new_id] = json.loads((_SB_RAW_EVENTS / f"{fixture}.json").read_bytes())
    if nonfinite_in is not None:
        first_pass = next(e for e in sources[nonfinite_in] if e.get("type", {}).get("name") == "Pass")
        del first_pass["location"]
    comp = {
        "competition_id": 43,
        "season_id": season_id,
        "country_name": "International",
        "competition_name": "FIFA World Cup",
        "competition_gender": "male",
        "competition_youth": False,
        "competition_international": True,
        "season_name": season_name,
        "match_updated": "2024-01-01T00:00:00",
        "match_available": "2024-01-01T00:00:00",
    }
    matches = []
    for i, (mid, events) in enumerate(sources.items()):
        (data / "events" / f"{mid}.json").write_text(json.dumps(events), encoding="utf-8")
        xi = [e for e in events if e.get("type", {}).get("name") == "Starting XI"][:2]
        lineups = [
            {
                "team_id": e["team"]["id"],
                "team_name": e["team"]["name"],
                "lineup": [
                    {
                        "player_id": p["player"]["id"],
                        "player_name": p["player"]["name"],
                        "player_nickname": None,
                        "jersey_number": p.get("jersey_number"),
                        "country": {"id": 0, "name": "Unknown"},
                        "cards": [],
                        "positions": [],
                    }
                    for p in e["tactics"]["lineup"]
                ],
            }
            for e in xi
        ]
        (data / "lineups" / f"{mid}.json").write_text(json.dumps(lineups, indent=1), encoding="utf-8")
        home, away = xi[0]["team"], xi[1]["team"]
        matches.append(
            {
                "match_id": int(mid),
                "match_date": f"2022-11-{20 + i:02d}",
                "kick_off": "16:00:00.000",
                "competition": {k: comp[k] for k in ("competition_id", "country_name", "competition_name")},
                "season": {"season_id": season_id, "season_name": season_name},
                "home_team": {"home_team_id": home["id"], "home_team_name": home["name"], "home_team_gender": "male"},
                "away_team": {"away_team_id": away["id"], "away_team_name": away["name"], "away_team_gender": "male"},
                "home_score": _goals(events, home["id"]),
                "away_score": _goals(events, away["id"]),
                "match_status": "available",
                "match_week": 1,
            }
        )
    (data / "competitions.json").write_text(json.dumps([comp], indent=1), encoding="utf-8")
    (data / "matches" / "43" / f"{season_id}.json").write_text(json.dumps(matches, indent=1), encoding="utf-8")
    return root


def _outfield_players() -> list[dict]:
    def r(pid, team, x, y, *, gk=False, ball=False, vx=0.2, vy=-0.1):
        return {
            "period_id": 1,
            "team_id": (pd.NA if ball else team),
            "player_id": (pd.NA if ball else pid),
            "is_ball": ball,
            "is_goalkeeper": gk,
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "team_in_possession": 1,
        }

    return [
        r(101, 1, 3.0, 34.0, gk=True),
        r(102, 1, 20.0, 10.0),
        r(103, 1, 22.0, 27.0),
        r(104, 1, 24.0, 44.0),
        r(105, 1, 26.0, 60.0),
        r(106, 1, 45.0, 20.0),
        r(107, 1, 55.0, 40.0),
        r(201, 2, 102.0, 34.0, gk=True),
        r(202, 2, 18.0, 30.0),
        r(203, 2, 30.0, 40.0),
        r(204, 2, 55.0, 25.0),
        r(205, 2, 70.0, 50.0),
        r(206, 2, 85.0, 22.0),
        r(pd.NA, pd.NA, 55.0, 30.0, ball=True, vx=1.5, vy=0.5),
    ]


def outfield_frames(game_id: str, provider: str = "toy", n_frames: int = 25) -> pd.DataFrame:
    """Jittered 2-team frames with ``team_in_possession`` for the ghost-outfield trainer. Moved from
    ``tests/scripts/test_train_ghost_outfield.py::_tiny_frames`` (ADR-128; that name stays an alias) so the
    toy corpus and the unit tests share one synthesis."""
    base = _outfield_players()
    rows = []
    for k in range(n_frames):
        dx = 3.0 * np.sin(0.3 * k)
        dy = 2.0 * np.cos(0.4 * k)
        for p in base:
            row = dict(p)
            row["game_id"] = game_id
            row["frame_id"] = 1000 + k
            row["time_seconds"] = 100.0 + 0.5 * k
            row["source_provider"] = provider  # for the StratifiedGroupKFold(match+provider) CV
            row["visibility"] = True  # every object detected (GS is detection-aware since 4.144.0)
            if not row["is_ball"]:
                row["x"] = float(min(104.0, max(1.0, row["x"] + dx)))
                row["y"] = float(min(67.0, max(1.0, row["y"] + dy)))
            rows.append(row)
    return pd.DataFrame(rows)


def build_outfield_corpus(
    root: str | pathlib.Path, *, n_games: int = 6, n_frames: int = 25, heavy_frames: int = 600
) -> pathlib.Path:
    """ONE toy flat ghost-outfield dataset IN ``root``: games ``100..`` alternating ``gradientsports``
    (integer ids) and ``skillcorner`` (string ids) -- the real tc3 id mix, and two providers so
    StratifiedGroupKFold and the per-provider MAE run -- frames + an empty actions table +
    ``home_teams.json``. The first game is HEAVY (``heavy_frames`` frames), so at W >= 2 it finishes last
    in its extract job (the parity non-vacuity)."""
    root = pathlib.Path(root)
    shards = root / "shards" / TOY_GENERATION
    shards.mkdir(parents=True, exist_ok=True)
    (root / "_actions").mkdir(parents=True, exist_ok=True)
    home: dict[str, object] = {}
    for g in range(n_games):
        game = str(100 + g)
        provider = "gradientsports" if g % 2 == 0 else "skillcorner"
        kind = PROVIDER_ID_KIND[provider]
        n = heavy_frames if g == 0 else n_frames
        frames = staged_frames(outfield_frames(game, provider=provider, n_frames=n), kind)
        frames.to_parquet(shards / f"{provider}__{game}.parquet", index=False)
        home[game] = staged_home(1, kind)
    (root / "home_teams.json").write_text(json.dumps(home, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return root


#: SPADL columns a toy receiver match carries (the shape `tests/scripts/test_train_receiver_model.py` uses).
_RECEIVER_ACTION_COLS = [
    "action_id",
    "game_id",
    "period_id",
    "time_seconds",
    "team_id",
    "player_id",
    "type_id",
    "result_id",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
]


def receiver_match(game_id: int, *, n_passes: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(actions, frames)`` of one SB360-style toy match: ``n_passes`` completed passes whose intended
    receiver sits ON the release->reception ray (so the TRAJECTORY strategy labels it) with off-ray
    teammates as negatives, one freeze frame per pass. Moved from
    ``tests/scripts/test_train_receiver_model.py::_match`` (ADR-128) so the toy corpus and that test share
    one synthesis."""
    from silly_kicks.spadl.config import actiontypes, results

    pass_id = {n: i for i, n in enumerate(actiontypes)}["pass"]
    success = {n: i for i, n in enumerate(results)}["success"]
    acts, frames = [], []
    aid, t, fid = 1, 10.0, game_id * 1000
    for k in range(n_passes):
        receiver = 10 + k % 3  # 10, 11, 12
        acts.append((aid, game_id, 1, t, 1, 9, pass_id, success, 50, 34, 70, 34))  # pass toward (70,34)
        acts.append((aid + 1, game_id, 1, t + 0.5, 1, receiver, pass_id, success, 70, 34, 30, 40))  # the touch
        rows = [
            (True, pd.NA, pd.NA, False, 50.0, 34.0),
            (False, 9, 1, False, 50.0, 34.0),  # passer
            (False, receiver, 1, False, 70.0, 34.0),  # intended receiver -- ON the +x ray (perp 0)
            (False, 50, 1, False, 55.0, 55.0),  # off-ray teammate
            (False, 51, 1, False, 55.0, 12.0),  # off-ray teammate
            (False, 20, 2, False, 60.0, 34.0),
            (False, 30, 2, True, 100.0, 34.0),
        ]
        fr = pd.DataFrame(rows, columns=["is_ball", "player_id", "team_id", "is_goalkeeper", "x", "y"])
        fr["game_id"], fr["period_id"], fr["time_seconds"], fr["frame_id"] = game_id, 1, t, fid
        fr["source_provider"] = "statsbomb"
        frames.append(fr.astype({"player_id": "Int64", "team_id": "Int64"}))
        aid, t, fid = aid + 2, t + 5.0, fid + 1
    return pd.DataFrame(acts, columns=_RECEIVER_ACTION_COLS), pd.concat(frames, ignore_index=True)


def build_receiver_corpus(root: str | pathlib.Path, *, n_games: int = 4, heavy_passes: int = 400) -> pathlib.Path:
    """ONE toy flat SB360-style dataset IN ``root`` (``shards/<gen>/statsbomb__<g>.parquet`` + ``_actions/``;
    no ``home_teams.json``, like the staged sb360 dataset). The first game is HEAVY (``heavy_passes``
    passes, the others 3), so at W >= 2 it finishes last in its job (the parity non-vacuity)."""
    root = pathlib.Path(root)
    shards = root / "shards" / TOY_GENERATION
    actions_dir = root / "_actions"
    shards.mkdir(parents=True, exist_ok=True)
    actions_dir.mkdir(parents=True, exist_ok=True)
    for g in range(n_games):
        game = 100 + g
        actions, frames = receiver_match(game, n_passes=heavy_passes if g == 0 else 3)
        kind = PROVIDER_ID_KIND["statsbomb"]
        staged_frames(frames, kind).to_parquet(shards / f"statsbomb__{game}.parquet", index=False)
        staged_actions(actions, kind).to_parquet(actions_dir / f"statsbomb__{game}.parquet", index=False)
    return root


@contextlib.contextmanager
def serve_open_data(root: str | pathlib.Path) -> Iterator[str]:
    """Serve a toy open-data tree over local http; yields the base URL (``SILLY_KICKS_OPEN_DATA_BASE``).

    ``toy_session`` starts it for an open-data module; ``tests/scripts/_open_data_server.py`` re-exports it for
    the tests.
    """
    import functools
    import http.server
    import threading

    class _Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format, *args):  # the stdlib signature (keeps test output quiet)
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(root)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


#: Where an open-data module's toy tree lives under its data root.
_OPEN_DATA_DIR = "open_data"


def _open_data_toy(root: pathlib.Path) -> pathlib.Path:
    build_open_data(root / _OPEN_DATA_DIR)
    return root


def _worldcup_toy(root: pathlib.Path) -> pathlib.Path:
    """The WC2018 release (43/3) of the WorldCup fixture builder: the three committed raw matches, no heavy one."""
    build_open_data(root / _OPEN_DATA_DIR, heavy_first=False, season_id=3, season_name="2018")
    return root


#: The match of the xsuccess toy that holds a row with a non-finite feature (`build_open_data(nonfinite_in=)`).
XSUCCESS_NONFINITE_MATCH_ID = "7298"


def _xsuccess_toy(root: pathlib.Path) -> pathlib.Path:
    build_open_data(root / _OPEN_DATA_DIR, nonfinite_in=XSUCCESS_NONFINITE_MATCH_ID)
    return root


#: The census toy: 5 matches sorted 3754058, 7298, 7300000 (heavy), 7584, 7600000 (a copy of 7584). With
#: ``--fit-fraction 0.4`` the leakage-disjoint split fits xT on the two lowest ids -- 7298 has goals, so the
#: xT surface is non-zero (3754058 alone has none) -- and scores three, the HEAVY one first in key order
#: (the parity non-vacuity: a job holding it and a later unit completes out of key order).
CENSUS_HEAVY_MATCH_ID = "7300000"


def _census_toy(root: pathlib.Path) -> pathlib.Path:
    build_open_data(root / _OPEN_DATA_DIR, heavy_id=CENSUS_HEAVY_MATCH_ID, aliases={"7600000": "7584"})
    return root


def _outfield_toy(root: pathlib.Path) -> pathlib.Path:
    build_outfield_corpus(root / "toyof")
    return root


def _receiver_toy(root: pathlib.Path) -> pathlib.Path:
    build_receiver_corpus(root / "toyrecv")
    return root


def _ghost_toy(root: pathlib.Path) -> pathlib.Path:
    build_ghost_corpus(root / "toygk")
    return root


def _xshot_toy(root: pathlib.Path) -> pathlib.Path:
    build_xshot_corpus(root / "toyxs")
    return root


def _xcross_toy(root: pathlib.Path) -> pathlib.Path:
    build_xcross_corpus(root / "toyxc")
    build_xcross_probe_corpus(root / "toyxcprobe")
    return root


# ---- the corner dataset --------------------------------------------------------

#: The two kick times of every toy corner match, and its frame rate (a window of -3 s .. +4 s per corner).
_CORNER_KICKS: tuple[float, ...] = (100.0, 200.0)
_CORNER_FPS = 10.0
#: Attackers (home, team 1): the taker #11 and five runners #12-#16; defenders (away, team 2) #22-#26; keepers #10, #20.
_CORNER_RUNNERS = (12, 13, 14, 15, 16)
_CORNER_DEFENDERS = (22, 23, 24, 25, 26)


def _corner_scene(game: str, k: int, t_kick: float, rng: np.random.Generator, first_fid: int) -> list[dict]:
    """The frames of corner ``k``: the ball rests at the flag, flies to the aim point (96, 34) in 1 s, is headed on
    by #12 (a sharp turn), then rests; the runners move from their initial spots to their targets over 3 s."""
    flag_y = 0.5 if k % 2 == 0 else 67.5  # one corner from each flag
    aim = np.array([96.0, 34.0])
    init = np.array([[88.0, 20.0 + 7.0 * i] for i in range(5)]) + rng.normal(0.0, 0.3, (5, 2))
    target = np.array([aim, [99.0, 30.0], [94.0, 40.0], [100.0, 38.0], [92.0, 28.0]]) + np.vstack(
        [np.zeros((1, 2)), rng.normal(0.0, 0.3, (4, 2))]
    )
    defenders = np.array([[97.0, 31.0 + 2.0 * i] for i in range(5)]) + rng.normal(0.0, 0.2, (5, 2))
    rows: list[dict] = []
    for step in range(int(7 * _CORNER_FPS) + 1):
        t = t_kick - 3.0 + step / _CORNER_FPS
        fid = first_fid + step
        if t <= t_kick:
            ball = (105.0, flag_y, 0.1)
        elif t <= t_kick + 1.0:
            a = t - t_kick
            ball = (105.0 + (aim[0] - 105.0) * a, flag_y + (aim[1] - flag_y) * a, 1.5 + 2.0 * a * (1.0 - a))
        elif t <= t_kick + 2.0:
            a = t - t_kick - 1.0
            ball = (aim[0] + 6.0 * a, aim[1] - 8.0 * a, 1.0)
        else:
            ball = (aim[0] + 6.0, aim[1] - 8.0, 0.1)
        frac = float(np.clip((t - (t_kick - 2.0)) / 3.0, 0.0, 1.0))
        runners = init + frac * (target - init)
        base = {
            "game_id": game,
            "period_id": 1,
            "frame_id": fid,
            "time_seconds": round(t, 6),
            "frame_rate": _CORNER_FPS,
        }
        rows.append({**base, "player_id": None, "team_id": None, "is_ball": True, "is_goalkeeper": False,
                     "x": ball[0], "y": ball[1], "z": ball[2]})  # fmt: skip
        players = [(11, 1, False, (105.0, flag_y) if t <= t_kick + 0.5 else (103.0, flag_y))]
        players += [(pid, 1, False, tuple(runners[i])) for i, pid in enumerate(_CORNER_RUNNERS)]
        players += [(pid, 2, False, tuple(defenders[i])) for i, pid in enumerate(_CORNER_DEFENDERS)]
        players += [(10, 1, True, (5.0, 34.0)), (20, 2, True, (104.0, 34.0))]
        for pid, team, gk, (x, y) in players:
            rows.append({**base, "player_id": pid, "team_id": team, "is_ball": False, "is_goalkeeper": gk,
                         "x": round(float(x), 6), "y": round(float(y), 6), "z": np.nan})  # fmt: skip
    return rows


def corner_game(game: str, provider: str, *, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One toy corner match: ``(frames, actions, raw GI events)`` -- two direct corners by the home team, each
    followed by a header; the raw GI table carries the fields the corner jobs read plus raw ones they do not."""
    from silly_kicks.spadl import SPADL_COLUMNS
    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.tracking.schema import z_source_for

    rng = np.random.default_rng([seed, int(hashlib.sha256(game.encode("utf-8")).hexdigest()[:8], 16)])
    frames_rows: list[dict] = []
    for k, t_kick in enumerate(_CORNER_KICKS):
        frames_rows += _corner_scene(game, k, t_kick, rng, first_fid=1 + k * 1000)
    frames = pd.DataFrame(frames_rows)
    frames["source_provider"] = provider
    frames["visibility"] = pd.array([True] * len(frames), dtype="boolean")
    frames["z_source"] = z_source_for(provider, frames)
    tid = spadlconfig.actiontype_id
    acts: list[tuple] = []
    for k, t_kick in enumerate(_CORNER_KICKS):
        flag_y = 0.5 if k % 2 == 0 else 67.5
        acts += [
            (t_kick - 30.0, 2, 21, 40.0, 30.0, 60.0, 30.0, tid["pass"], 1),
            (t_kick, 1, 11, 105.0, flag_y, 96.0, 34.0, tid["corner_crossed"], 1),
            (t_kick + 1.0, 1, 12, 96.0, 34.0, 105.0, 30.0, tid["shot"], 0),
        ]
    actions = pd.DataFrame(
        [
            {
                "game_id": game,
                "original_event_id": f"{game}-{i}",
                "action_id": i,
                "period_id": 1,
                "time_seconds": t,
                "team_id": team,
                "player_id": pid,
                "start_x": sx,
                "start_y": sy,
                "end_x": ex,
                "end_y": ey,
                "type_id": ty,
                "result_id": res,
                "bodypart_id": 0,
                "shot_blocked": pd.NA,
                "cross_blocked": pd.NA,
                "cross_native": pd.NA,
                "time_source": "event",
            }
            for i, (t, team, pid, sx, sy, ex, ey, ty, res) in enumerate(acts)
        ]
    ).astype({c: d for c, d in SPADL_COLUMNS.items() if c != "game_id"})
    gi = pd.DataFrame(
        {
            "event_id": [f"{game}-gi{i}" for i in range(6)],
            "event_type": ["player_possession", "on_ball_engagement", "player_possession"] * 2,
            "period": [1] * 6,
            "minute_start": [0, 1, 1, 3, 3, 3],
            "second_start": [1.0, 41.0, 41.5, 20.0, 21.0, 21.4],
            "time_start": ["00:01.0", "01:41.0", "01:41.5", "03:20.0", "03:21.0", "03:21.4"],  # raw, never read
            "player_name": ["a", "b", "c", "d", "e", "f"],  # raw, never read
        }
    )
    return frames, actions, gi


# --- the W5.7 role-gate toy (scripts.validate_shape_graph_roles): an offline pining tree --------------------------

#: The toy's pining layout under the data root: the staged manifest dir and the artifact cache root.
SHAPE_ROLES_MANIFEST = "pining_manifest"
SHAPE_ROLES_CACHE = "pining_cache"

_SC_ROLES = ("GK", "LB", "LCB", "RCB", "RB", "LM", "LDM", "RDM", "RM", "LW", "CF")  # a 4-4-2-ish sheet
_SC_SHAPE = np.array(  # the home team attacking +x, centre-origin metres (SkillCorner V3 coordinates)
    [
        [-48.0, 0.0],
        [-30.0, 22.0], [-33.0, 7.0], [-33.0, -7.0], [-30.0, -22.0],
        [-12.0, 20.0], [-15.0, 6.0], [-15.0, -6.0], [-12.0, -20.0],
        [3.0, 12.0], [5.0, -8.0],
    ]
)  # fmt: skip


def _shape_roles_match(match_id: str, seed: int, n_frames: int = 120) -> tuple[dict, list[dict]]:
    """``(match.json, tracking records)`` of one toy SkillCorner match: two 11-player teams over two periods at
    10 fps, the home team attacking +x in period 1, an unused substitute per team."""
    rng = np.random.default_rng(seed)
    home, away = 9100 + seed, 9200 + seed
    players = []
    for team, base in ((home, 100), (away, 200)):
        for k, acronym in enumerate(_SC_ROLES):
            players.append(
                {"id": base + k, "team_id": team, "player_role": {"acronym": acronym}, "start_time": "00:00"}
            )
        players.append({"id": base + 50, "team_id": team, "player_role": {"acronym": "SUB"}, "start_time": None})
    meta = {
        "id": int(match_id),
        "home_team": {"id": home},
        "away_team": {"id": away},
        "pitch_length": 105,
        "pitch_width": 68,
        "players": players,
    }
    records = []
    for period, start in ((1, 0.0), (2, 2700.0)):
        sign = 1.0 if period == 1 else -1.0  # the teams swap ends at half time
        for i in range(n_frames):
            frame = (period - 1) * 100_000 + i
            pdata = []
            for team_sign, base in ((sign, 100), (-sign, 200)):
                for k in range(11):
                    x, y = _SC_SHAPE[k] * np.array([team_sign, team_sign])
                    jitter = rng.normal(0.0, 0.6, 2)
                    pdata.append(
                        {
                            "player_id": base + k,
                            "x": float(x + jitter[0]),
                            "y": float(y + jitter[1]),
                            "is_detected": True,
                        }
                    )
            records.append(
                {
                    "frame": frame,
                    "period": period,
                    "timestamp": start + i / 10.0,
                    "ball_data": {"x": float(rng.normal(0.0, 5.0)), "y": float(rng.normal(0.0, 5.0)), "z": 0.0},
                    "player_data": pdata,
                }
            )
    return meta, records


def _shape_roles_toy(root: pathlib.Path) -> pathlib.Path:
    """Four of the 20 public SkillCorner ids (the first one heavy) as an offline pining tree: the staged manifest
    (``$SILLY_KICKS_PINING_MANIFEST_DIR``) and the artifact cache (``$SILLY_KICKS_CORPUS_CACHE_DIR``) that
    ``_loader_pining`` reads with no network."""
    from scripts import _loader_pining as lp
    from scripts._corpus import RAW_REDISTRIBUTABLE

    matches = []
    for seed, mid in enumerate(sorted(str(m) for m in RAW_REDISTRIBUTABLE["skillcorner"])[:4]):
        # the first match is the heavy one, so a fanned run completes out of key order (the parity non-vacuity)
        meta, records = _shape_roles_match(mid, seed, n_frames=3000 if seed == 0 else 120)
        files = {
            f"{mid}_match.json": json.dumps(meta),
            f"{mid}_dynamic_events.csv": "event_id\n",
            f"{mid}_tracking_extrapolated.jsonl": "\n".join(json.dumps(r) for r in records) + "\n",
        }
        dest = root / SHAPE_ROLES_CACHE / "skillcorner" / mid
        dest.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (dest / lp._dest_name("skillcorner", mid, name, name)).write_text(text, encoding="utf-8")
        matches.append({"id": mid, "artifacts": {name: name for name in files}})
    manifest = root / SHAPE_ROLES_MANIFEST / "skillcorner"
    manifest.mkdir(parents=True, exist_ok=True)
    (manifest / "matches.json").write_text(json.dumps({"matches": matches}), encoding="utf-8")
    return root


def toy_env(module: str, data: pathlib.Path) -> dict[str, str]:
    """Extra environment a module's toy run needs (beyond the served open data)."""
    if module == "scripts.validate_shape_graph_roles":
        return {
            "SILLY_KICKS_PINING_MANIFEST_DIR": str(data / SHAPE_ROLES_MANIFEST),
            "SILLY_KICKS_CORPUS_CACHE_DIR": str(data / SHAPE_ROLES_CACHE),
        }
    return {}


def build_corner_corpus(
    root: str | pathlib.Path, *, n_games: int = 6, providers: Sequence[str] = ("idsse", "skillcorner"), seed: int = 0
) -> pathlib.Path:
    """Write ONE toy corner dataset IN ``root`` (the layout of ``scripts/stage_corners.py``) and return ``root``:
    the flat layout plus ``_gi_events/<stem>.parquet`` (SkillCorner, the derived GI table) and
    ``_matches/<stem>.json`` (the season)."""
    from scripts.stage_corners import derive_gi_events, match_record

    root = pathlib.Path(root)
    shards = root / "shards" / TOY_GENERATION
    for sub in (shards, root / "_actions", root / "_gi_events", root / "_matches"):
        sub.mkdir(parents=True, exist_ok=True)
    home_teams: dict[str, object] = {}
    for g in range(n_games):
        game = str(300 + g)
        provider = providers[g % len(providers)]
        kind = PROVIDER_ID_KIND[provider]
        stem = f"{provider}__{game}"
        frames, actions, gi = corner_game(game, provider, seed=seed)
        staged_frames(frames, kind).to_parquet(shards / f"{stem}.parquet", index=False)
        staged_actions(actions, kind).to_parquet(root / "_actions" / f"{stem}.parquet", index=False)
        if provider == "skillcorner":
            derive_gi_events(gi).to_parquet(root / "_gi_events" / f"{stem}.parquet", index=False)
        record = match_record(provider, game, season="2023/2024" if g % 2 == 0 else "2024/2025")
        (root / "_matches" / f"{stem}.json").write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
        home_teams[game] = staged_home(1, kind)
    (root / "home_teams.json").write_text(json.dumps(home_teams, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return root


def stage_homes(root: str | pathlib.Path) -> pathlib.Path:
    """Each unit's ``_home/<stem>.json`` from the tree's ``home_teams.json``: the staged-corpus layout that
    `_driver_sources.staged_source` reads (refit 4.144.0)."""
    root = pathlib.Path(root)
    homes = json.loads((root / "home_teams.json").read_text(encoding="utf-8"))
    (root / "_home").mkdir(exist_ok=True)
    # The units are the shards (a tracking corpus's frames shards share their stems with `_actions/`; an events
    # corpus has no `_actions/`: its shard IS the actions).
    for p in sorted((root / "shards").glob("*/*.parquet")):
        game = p.stem.split("__", 1)[1]
        rec = {"home_team_id": str(homes[game]), "game_ids": [game]}
        (root / "_home" / f"{p.stem}.json").write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
    return root


def stage_match(
    tc: str | pathlib.Path, provider: str, match_id: str, frames: pd.DataFrame, actions: pd.DataFrame, home_team_id
) -> pathlib.Path:
    """One match as a unit of the staged tracking corpus ``tc``: its frames shard, its actions, its home team (added
    to ``home_teams.json``) and the ``_home/`` records (`stage_homes`)."""
    tc = pathlib.Path(tc)
    (tc / "shards" / TOY_GENERATION).mkdir(parents=True, exist_ok=True)
    (tc / "_actions").mkdir(parents=True, exist_ok=True)
    frames.to_parquet(tc / "shards" / TOY_GENERATION / f"{provider}__{match_id}.parquet")
    actions.to_parquet(tc / "_actions" / f"{provider}__{match_id}.parquet")
    homes_file = tc / "home_teams.json"
    homes = json.loads(homes_file.read_text(encoding="utf-8")) if homes_file.is_file() else {}
    homes[str(match_id)] = home_team_id
    homes_file.write_text(json.dumps(homes) + "\n", encoding="utf-8")
    return stage_homes(tc)


def _shot_corpus_toy(root: pathlib.Path) -> pathlib.Path:
    """A staged tracking corpus of shot episodes (two Gradient Sports games, the first heavy): the input of the moved
    drivers that read shot features."""
    stage_homes(build_xshot_corpus(root / "toytc", providers=("gradientsports", "gradientsports"), episodes=8,
                                   heavy_episodes=24))  # fmt: skip
    return root


def _pass_corpus_toy(root: pathlib.Path) -> pathlib.Path:
    """A staged tracking corpus of passes over ghost scenes (two Gradient Sports games): the input of the moved
    drivers that read completed passes and their frames."""
    stage_homes(build_flat_corpus(root / "toytc", n_games=2, providers=("gradientsports",), n_frames=80))
    return root


#: The Pappalardo 2019 toy (`validate_team_kpi_reliability`'s Wyscout leg): competition -> its team ids.
PAPPALARDO_TOY_TEAMS = {"England": (1601, 1602, 1603, 1604, 1605, 1606), "Italy": (3201, 3202, 3203, 3204)}


def _pappalardo_match_events(match_id: int, home: int, away: int, rng: np.random.Generator) -> list[dict]:
    """One toy match in the public Wyscout event format (Pappalardo 2019): possessions of four passes, a shot every
    third possession, and a defending duel by the other side; positions on Wyscout's 0-100 scale."""
    events, sec = [], 0.0
    for i in range(96):
        period = "1H" if i < 48 else "2H"
        if i == 48:
            sec = 0.0
        block, step = divmod(i, 6)
        team = home if block % 2 == 0 else away
        if step == 5:  # the other side defends
            team, event, sub, tags = (away if team == home else home), 1, 12, [{"id": int(rng.choice([701, 703]))}]
        elif step == 4 and block % 3 == 0:
            event, sub = 10, 100
            tags = [{"id": 101}, {"id": 1801}] if rng.random() < 0.2 else [{"id": int(rng.choice([1801, 1802]))}]
        else:
            event, sub, tags = 8, 85, [{"id": 1801 if rng.random() < 0.8 else 1802}]
        x0, y0, x1, y1 = (int(v) for v in rng.integers(1, 99, 4))
        events.append(
            {
                "id": match_id * 1000 + i,
                "matchId": match_id,
                "matchPeriod": period,
                "eventSec": round(sec, 3),
                "teamId": team,
                "playerId": team * 100 + i % 11,
                "eventId": event,
                "subEventId": sub,
                "positions": [{"x": x0, "y": y0}, {"x": x1, "y": y1}],
                "tags": tags,
            }
        )
        sec += float(rng.uniform(2.0, 9.0))
    return events


def build_pappalardo(root: str | pathlib.Path) -> pathlib.Path:
    """A toy Pappalardo 2019 release in ``root`` (``events_<competition>.json`` + ``matches_<competition>.json``):
    every pairing of `PAPPALARDO_TOY_TEAMS` once per competition, seeded per match."""
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    match_id = 2500000
    for comp, teams in PAPPALARDO_TOY_TEAMS.items():
        events, matches = [], []
        for i, home in enumerate(teams):
            for away in teams[i + 1 :]:
                match_id += 1
                rng = np.random.default_rng(match_id)
                events += _pappalardo_match_events(match_id, home, away, rng)
                matches.append(
                    {"wyId": match_id, "teamsData": {str(home): {"side": "home"}, str(away): {"side": "away"}}}
                )
        (root / f"events_{comp}.json").write_text(json.dumps(events), encoding="utf-8")
        (root / f"matches_{comp}.json").write_text(json.dumps(matches), encoding="utf-8")
    return root


def _team_kpi_toy(root: pathlib.Path) -> pathlib.Path:
    """The Pappalardo toy as the Wyscout snapshot dataset ``toywys``, plus the toy open-data tree (the StatsBomb
    leg)."""
    build_pappalardo(root / "toywys")
    return _open_data_toy(root)


#: The SkillCorner Open Data toy (owner ruling 27): match id -> (home team id, away team id).
SC_OPEN_TOY_MATCHES = {1925299: (1001, 1002), 1925300: (1003, 1001)}
_SC_PHASES = ("build_up", "create", "finish", "direct", "quick_break")
_SC_BLOCKS = ("low_block", "medium_block", "high_block")
_SC_RESTARTS = ("corner_for", "goal_kick_against", "throw_in_for", "free_kick_against", "kick_off_for")


def _sc_open_match(mid: int, home: int, away: int, *, n_frames: int = 700) -> dict[str, bytes]:
    """One toy SkillCorner Open Data match: the match JSON, the dynamic-events CSV and the extrapolated tracking JSONL
    (10 fps, two periods, 22 players; keepers in their own half, sides swapped at half time; seeded per match)."""
    rng = np.random.default_rng(mid)
    teams = {home: [home * 100 + i for i in range(11)], away: [away * 100 + i for i in range(11)]}
    players = [
        {
            "id": pid,
            "team_id": tid,
            "player_role": {"position_group": "Goalkeeper", "acronym": "GK"} if i == 0 else {"acronym": "CM"},
        }
        for tid, ids in teams.items()
        for i, pid in enumerate(ids)
    ]
    meta = {"id": mid, "home_team": {"id": home}, "away_team": {"id": away}, "pitch_length": 105, "pitch_width": 68,
            "players": players}  # fmt: skip
    base_x = [-50.0, -35, -35, -35, -35, -15, -15, -15, -15, 5, 5]
    base_y = [0.0, -25, -8, 8, 25, -20, -5, 5, 20, -10, 10]
    lines, half = [], n_frames // 2
    for f in range(n_frames):
        period = 1 if f < half else 2
        flip = 1.0 if period == 1 else -1.0
        bx = float(45.0 * np.sin(2 * np.pi * f / 140.0) + rng.normal(0, 2))
        by = float(30.0 * np.sin(2 * np.pi * f / 97.0))
        group = None if rng.random() < 0.1 else ("home team" if (f // 40) % 2 == 0 else "away team")
        pdata = []
        for tid, sign in ((home, 1.0), (away, -1.0)):
            for i, pid in enumerate(teams[tid]):
                pdata.append(
                    {
                        "x": round(sign * flip * base_x[i] + float(rng.normal(0, 1.5)), 2),
                        "y": round(base_y[i] + float(rng.normal(0, 1.5)), 2),
                        "player_id": pid,
                        "is_detected": bool(rng.random() < (0.7 if i == 0 else 0.85)),
                    }
                )
        lines.append(
            json.dumps(
                {
                    "frame": f,
                    "timestamp": None,
                    "period": period,
                    "ball_data": {
                        "x": round(bx, 2),
                        "y": round(by, 2),
                        "z": 0.1,
                        "is_detected": bool(rng.random() < 0.9),
                    },
                    "possession": {"player_id": None, "group": group},
                    "player_data": pdata,
                }
            )
        )
    rows = []
    for k, f in enumerate(range(0, n_frames - 15, 20)):
        tid = home if (f // 40) % 2 == 0 else away
        rows.append(
            {
                "event_id": f"{mid}_{k}",
                "event_type": "player_possession" if k % 4 else "on_ball_engagement",
                "frame_start": f,
                "frame_end": f + 15,
                "team_id": tid,
                "player_id": teams[tid][int(rng.integers(1, 11))],
                "team_in_possession_phase_type": _SC_PHASES[int(rng.integers(len(_SC_PHASES)))],
                "team_out_of_possession_phase_type": _SC_BLOCKS[int(rng.integers(len(_SC_BLOCKS)))],
                "game_interruption_before": _SC_RESTARTS[k % len(_SC_RESTARTS)] if k % 3 == 0 else None,
                "start_type": "pass_reception",
            }
        )
    return {
        f"{mid}_match.json": json.dumps(meta).encode("utf-8"),
        f"{mid}_dynamic_events.csv": pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
        f"{mid}_tracking_extrapolated.jsonl": "".join(line + "\n" for line in lines).encode("utf-8"),
    }


def build_sc_open_data(root: str | pathlib.Path) -> pathlib.Path:
    """A toy SkillCorner Open Data snapshot in ``root``: ``matches.json`` (the listing) and, per match,
    ``matches/<id>/<id>_match.json``, ``_dynamic_events.csv`` and ``_tracking_extrapolated.jsonl``."""
    root = pathlib.Path(root)
    for mid, (home, away) in SC_OPEN_TOY_MATCHES.items():
        folder = root / "matches" / str(mid)
        folder.mkdir(parents=True, exist_ok=True)
        for name, payload in _sc_open_match(mid, home, away).items():
            (folder / name).write_bytes(payload)
    listing = [
        {"id": mid, "home_team": {"id": h}, "away_team": {"id": a}} for mid, (h, a) in SC_OPEN_TOY_MATCHES.items()
    ]
    (root / "matches.json").write_text(json.dumps(listing), encoding="utf-8")
    return root


def _sc_open_toy(root: pathlib.Path) -> pathlib.Path:
    """The SkillCorner Open Data snapshot dataset ``toyscopen`` (`gk_observability_multi`,
    `outfield_detection_probe`)."""
    build_sc_open_data(root / "toyscopen")
    return root


def _coordination_toy(root: pathlib.Path) -> pathlib.Path:
    """A staged TF-58 tracking corpus (``toycoord``): one synthetic coordination match per provider (SkillCorner,
    Gradient Sports, IDSSE) with one dead-ball interval, its actions, and the staging's exclusion table (none
    excluded). Each match carries the id types its provider stages (`PROVIDER_ID_KIND`): Gradient Sports' integers
    beside the others' strings, the mix the corpus combine lost ids on (owner ruling 40)."""
    from scripts._toy_coordination import make_coordination_actions, make_coordination_match

    tc = root / "toycoord"
    for i, provider in enumerate(("skillcorner", "gradientsports", "idsse")):
        # one dead-ball interval: Gradient Sports and IDSSE carry a true ball state (the stoppage leg reads it)
        frames = make_coordination_match(seconds=60.0, provider=provider, dead_intervals=((20.0, 26.0),))
        frames = frames.assign(game_id=700 + i)
        kind = PROVIDER_ID_KIND[provider]
        actions = staged_actions(make_coordination_actions(frames), kind)
        stage_match(tc, provider, str(700 + i), staged_frames(frames, kind), actions, staged_home(1, kind))
    (tc / "exclusions.json").write_text("{}", encoding="utf-8")
    return root


#: The derive_coordination_params run whose derivation.json the toy validate_team_coordination run declares
#: (`validate_team_coordination`: the FOV width W).
COORD_TOY_D1_RUN = "toycoord-1111111-derive_coordination_params-owner"


def _team_coordination_toy(root: pathlib.Path) -> pathlib.Path:
    """The coordination toy plus a derive_coordination_params run's derivation.json (its occlusion block: the calibrated
    FOV width W)."""
    _coordination_toy(root)
    out = root / "_campaign" / COORD_TOY_D1_RUN
    out.mkdir(parents=True, exist_ok=True)
    (out / "derivation.json").write_text(
        json.dumps({"occlusion": {"width_m": 40.0}}, indent=2), encoding="utf-8", newline="\n"
    )
    return root


def _calibration_toy(root: pathlib.Path, *, vc_epsilon_scale: float = 1.0) -> pathlib.Path:
    """The coordination toy plus the derive_coordination_params derivation.json calibrate_coordination computes from
    (the artifact handoff): the committed module's Tier-B maps (``pooled``, ``providers``) as the
    derive_coordination_params artifact, with a Welch segment and a coherence band the toy's 60 s matches resolve at
    every swept level (12 s x 0.5-2.0 fits the 34 s live run; each level's Welch bins, 2.5-30 cycles per minute, fall in
    2-30), so every OAT point scores a finite reliability. ``vc_epsilon_scale`` multiplies every signal's ``vc_epsilon``
    (the joint toy)."""
    from silly_kicks.coordination import _provider_params_generated as generated

    _coordination_toy(root)
    out = root / "_campaign" / COORD_TOY_D1_RUN
    out.mkdir(parents=True, exist_ok=True)
    toy = {"welch_segment_s": 12.0, "band_low_cpm": 2.0, "band_high_cpm": 30.0}

    def params(base: dict) -> dict:
        out = {**base, **toy}
        if vc_epsilon_scale != 1.0:
            out["vc_epsilon"] = {s: v * vc_epsilon_scale for s, v in base["vc_epsilon"].items()}
        return out

    derivation = {
        "pooled": params(generated.BASE_COORDINATION_PARAMS),
        "providers": {p: params(v) for p, v in generated.PROVIDER_COORDINATION_PARAMS.items()},
    }
    (out / "derivation.json").write_text(
        json.dumps(derivation, indent=2, sort_keys=True), encoding="utf-8", newline="\n"
    )
    return root


def _calibration_joint_toy(root: pathlib.Path) -> pathlib.Path:
    """The calibrate_coordination toy whose OAT moves TWO parameters, so the joint pass runs (owner ruling 47): every
    ``vc_epsilon`` x 20 moves ``butterworth_cutoff_hz`` (to 0.67) beside ``welch_segment_s`` (measured on the DGX,
    2026-11-24)."""
    return _calibration_toy(root, vc_epsilon_scale=20.0)


#: The joint toy's key in `TOY_BUILDERS` (a second fixture of ``scripts.calibrate_coordination``).
COORD_JOINT_TOY = "scripts.calibrate_coordination#joint"


def _d1_derivation_campaign_inputs(root: pathlib.Path) -> list[dict]:
    f = root / "_campaign" / COORD_TOY_D1_RUN / "derivation.json"
    return [{"root": str(root / "_campaign"), "run_key": COORD_TOY_D1_RUN, "path": "derivation.json",
             "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}]  # fmt: skip


def _das_parity_toy(root: pathlib.Path) -> pathlib.Path:
    """A staged tracking corpus (``toydas``) of the three velocity-bearing providers the DAS parity walks (SkillCorner,
    Gradient Sports, IDSSE), one game each, of ghost scenes with velocities: `validate_das_native_parity`'s input."""
    stage_homes(build_flat_corpus(root / "toydas", n_games=3, providers=("skillcorner", "gradientsports", "idsse"),
                                  n_frames=40))  # fmt: skip
    return root


def _tracking_baselines_toy(root: pathlib.Path) -> pathlib.Path:
    """A staged tracking corpus (``toytpb``) of the three staged probe providers, Gradient Sports, IDSSE and
    SkillCorner, one game each: the input of `probe_tracking_baselines` (Metrica is its committed test dataset). The
    frames get the canonical ``frame_rate`` and ``speed_source`` the probe reads (SkillCorner's speed is derived)."""
    tc = build_flat_corpus(root / "toytpb", n_games=3, providers=("gradientsports", "idsse", "skillcorner"),
                           n_frames=80)  # fmt: skip
    for shard in sorted((tc / "shards").glob("*/*.parquet")):
        f = read_parquet_file(shard)
        f["frame_rate"] = 25.0
        f["speed_source"] = "derived" if shard.stem.startswith("skillcorner") else "native"
        f.to_parquet(shard, index=False)
    stage_homes(tc)
    return root


def _mixed_pass_tracking(tc: pathlib.Path) -> pathlib.Path:
    """Two Gradient Sports games of passes over ghost scenes in ``tc`` with every third pass failed (``result_id``
    0)."""
    tc = build_flat_corpus(tc, n_games=2, providers=("gradientsports",), n_frames=200)
    for p in sorted((tc / "_actions").glob("*.parquet")):
        a = read_parquet_file(p)
        failed = (a["type_id"] == 0) & (a["action_id"] % 3 == 0)
        a.loc[failed, "result_id"] = 0
        a.to_parquet(p, index=False)
    return tc


def _mixed_pass_corpus_toy(root: pathlib.Path) -> pathlib.Path:
    """The pass corpus with every third pass failed (``result_id`` 0): the input of the moved drivers that score
    completed against failed passes."""
    stage_homes(_mixed_pass_tracking(root / "toytc"))
    return root


#: The committed real fixture `tests/datasets/tracking/idsse_half` (CC BY 4.0, DFL-MAT-J03WMX period 1, 1200 s, 12.5 Hz;
#: loader output) and the home team of its match (`tests/datasets/sportec/idsse_slice/info.xml`).
_IDSSE_HALF = pathlib.Path(__file__).resolve().parents[1] / "tests" / "datasets" / "tracking" / "idsse_half"
_IDSSE_HALF_HOME = "DFL-CLU-000008"


def _loader_kinematics(frames: pd.DataFrame) -> pd.DataFrame:
    """The loader's two kinematics steps (`_loader_pining`: smooth, then derive): every staged frame carries them."""
    from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames

    return derive_velocities(smooth_frames(frames))


def _stage_idsse_half(tc: pathlib.Path) -> pathlib.Path:
    """The real idsse half as the unit ``idsse__J03WMX`` of the staged tracking corpus ``tc``."""
    # The fixture keeps the schema columns only (raw positions, no smoothed positions, no velocities); a staged frame
    # carries the loader's kinematics, so the toy applies its two steps.
    frames = _loader_kinematics(read_parquet_file(_IDSSE_HALF / "frames.parquet"))
    return stage_match(tc, "idsse", "J03WMX", frames, read_parquet_file(_IDSSE_HALF / "actions.parquet"),
                       _IDSSE_HALF_HOME)  # fmt: skip


def _idsse_half_toy(root: pathlib.Path) -> pathlib.Path:
    """The real idsse half as a staged tracking corpus (``toyidsse``, one unit ``idsse__J03WMX``): the input of the
    moved drivers whose code paths need a real match (Layer-2 spells, contacts, pressure)."""
    _stage_idsse_half(root / "toyidsse")
    return root


def _idsse_half_with_events_toy(root: pathlib.Path) -> pathlib.Path:
    """The real idsse half as a staged tracking corpus (``toyidsse``) and its actions as a staged events corpus
    (``toyidsse_ev``): the input of the moved drivers that fit xT on events and score on tracking."""
    _idsse_half_toy(root)
    _events_corpus_from(root / "toyidsse", root / "toyidsse_ev")
    return root


def _retention_frame_rows(game: int, t: float, ball_xy: tuple[float, float]) -> list[dict]:
    """The frames at ``t`` and 0.1 s either side: both keepers, one outfielder of each team, the ball (all detected;
    team 5 attacks left to right)."""
    rows = []
    for ft in (round(t - 0.1, 1), t, round(t + 0.1, 1)):
        for pid, team, gk, x, y, ball in (
            (1, 5, True, 4.0, 34.0, False),
            (10, 5, False, ball_xy[0] - 3.0, ball_xy[1], False),
            (2, 6, True, 101.0, 34.0, False),
            (20, 6, False, ball_xy[0] + 6.0, ball_xy[1], False),
            (None, None, False, ball_xy[0], ball_xy[1], True),
        ):
            rows.append(
                dict(game_id=game, period_id=1, frame_id=round(ft * 25), time_seconds=ft, frame_rate=25.0,
                     player_id=pid, team_id=team, is_ball=ball, is_goalkeeper=gk, x=x, y=y, z=0.0, speed=1.0,
                     vx=0.0, vy=0.0, speed_source="native", ball_state="alive",
                     team_attacking_direction=None if ball else ("ltr" if team == 5 else "rtl"), confidence=None,
                     visibility=True, source_provider="gradientsports", is_goalkeeper_source="native")
            )  # fmt: skip
    return rows


def retention_match(game: int, *, episodes: int = 30, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One Gradient Sports match of GK distributions with a learnable retention signal: ``(actions, frames)``.

    Each episode is a goal kick and, 10 s later, a GK pass by the team-5 keeper, each followed 3 s later by the next
    on-ball action: team 5's when the ball is retained, else team 6's. A distribution of length ``L`` (m) is retained
    with probability ``1 / (1 + exp(0.07 L - 2.8))``, drawn from a generator seeded by ``(seed, game)`` -- a logistic
    truth, so the retention model can learn and calibrate it."""
    rng = np.random.default_rng([seed, game])
    actions, frames = [], []
    aid = 0
    for k in range(episodes):
        for type_id, t0, start in ((22, 30.0 * k + 5.0, (5.5, 34.0)), (0, 30.0 * k + 15.0, (8.0, 34.0))):
            length = float(rng.uniform(12.0, 75.0))
            end = (start[0] + length, float(rng.uniform(8.0, 60.0)))
            retained = rng.random() < 1.0 / (1.0 + np.exp(0.07 * length - 2.8))
            actions.append(dict(game_id=game, period_id=1, action_id=aid, time_seconds=t0, team_id=5, player_id=1,
                                type_id=type_id, result_id=1, bodypart_id=0, start_x=start[0], start_y=start[1],
                                end_x=end[0], end_y=end[1]))  # fmt: skip
            frames += _retention_frame_rows(game, t0, start)
            # the next on-ball action, in its own team's left-to-right frame
            team, pid = (5, 10) if retained else (6, 20)
            sx, sy = end if retained else (105.0 - end[0], 68.0 - end[1])
            actions.append(dict(game_id=game, period_id=1, action_id=aid + 1, time_seconds=t0 + 3.0, team_id=team,
                                player_id=pid, type_id=0, result_id=1, bodypart_id=0, start_x=sx, start_y=sy,
                                end_x=min(sx + 10.0, 105.0), end_y=sy))  # fmt: skip
            frames += _retention_frame_rows(game, t0 + 3.0, end)
            aid += 2
    return pd.DataFrame(actions), pd.DataFrame(frames)


def _retention_toy(root: pathlib.Path) -> pathlib.Path:
    """``toyretention``: six Gradient Sports matches of `retention_match` (games 300-305), staged with the real id
    dtypes: the input of the retention trainer."""
    kind = PROVIDER_ID_KIND["gradientsports"]
    for game in range(300, 306):
        actions, frames = retention_match(game)
        stage_match(root / "toyretention", "gradientsports", str(game), staged_frames(frames, kind),
                    staged_actions(actions, kind), staged_home(5, kind))  # fmt: skip
    return root


#: The committed SkillCorner builder fixture `tests/datasets/tracking/sk_metrica_builder` (open-data match 2011166,
#: the loader's bronze; `scripts/build_skillcorner_bronze_fixture.py`).
_SK_BUILDER = pathlib.Path(__file__).resolve().parents[1] / "tests" / "datasets" / "tracking" / "sk_metrica_builder"


def _stage_skillcorner_fixture(tc: pathlib.Path) -> pathlib.Path:
    """The SkillCorner builder fixture as a unit of the staged tracking corpus ``tc``: its bronze through the
    SkillCorner frames builder (the loader's path) with the loader's kinematics, and its actions."""
    from silly_kicks.tracking import skillcorner as sk

    meta = json.loads((_SK_BUILDER / "meta.json").read_text(encoding="utf-8"))
    home = str(meta["skillcorner_home_team_id"])
    frames, _report = sk.convert_to_frames(read_parquet_file(_SK_BUILDER / "skillcorner_bronze.parquet"),
                                           home_team_id=home)  # fmt: skip
    actions = read_parquet_file(_SK_BUILDER / "skillcorner_actions.parquet")
    return stage_match(tc, "skillcorner", str(meta["skillcorner_match_id_native"]), _loader_kinematics(frames),
                       actions, home)  # fmt: skip


def _orientation_pair_toy(root: pathlib.Path) -> pathlib.Path:
    """One SkillCorner and one idsse unit in one staged tracking corpus (``toyrc4``): the committed SkillCorner builder
    fixture and the real idsse half -- the input of the orientation measurement (idsse is its control)."""
    _stage_skillcorner_fixture(root / "toyrc4")
    _stage_idsse_half(root / "toyrc4")
    return root


def _shot_scene_corpus_toy(root: pathlib.Path) -> pathlib.Path:
    """The shot corpus (two Gradient Sports games) with the loader's kinematics on every frame: the input of the moved
    drivers that substitute the goalkeeper in front of his goal (the ghost-GK engine scores only frames with the
    ball near the attacked goal and needs velocities)."""
    tc = build_xshot_corpus(root / "toytc", providers=("gradientsports", "gradientsports"), episodes=8,
                            heavy_episodes=24)  # fmt: skip
    for shard in sorted((tc / "shards" / TOY_GENERATION).glob("*.parquet")):
        _loader_kinematics(read_parquet_file(shard)).to_parquet(shard)
    stage_homes(tc)
    return root


def _events_corpus_from(src: pathlib.Path, ev: pathlib.Path) -> pathlib.Path:
    """The tracking toy ``src``'s actions as a staged EVENTS corpus ``ev`` (the events-only datasets' layout: the
    shard IS the actions, no frames)."""
    (ev / "shards" / TOY_GENERATION).mkdir(parents=True, exist_ok=True)
    for a in sorted((src / "_actions").glob("*.parquet")):
        read_parquet_file(a).to_parquet(ev / "shards" / TOY_GENERATION / a.name)
    (ev / "home_teams.json").write_bytes((src / "home_teams.json").read_bytes())
    return stage_homes(ev)


def _events_corpus_toy(root: pathlib.Path) -> pathlib.Path:
    """A staged EVENTS corpus (``toyev``): the shot corpus's actions as two Gradient Sports units -- the input of the
    moved drivers that read the shots of an events-only corpus."""
    src = build_xshot_corpus(root / "_src", providers=("gradientsports", "gradientsports"), episodes=8,
                             heavy_episodes=24)  # fmt: skip
    _events_corpus_from(src, root / "toyev")
    return root


def _xt_bandwidth_toy(root: pathlib.Path) -> pathlib.Path:
    """A staged EVENTS corpus (``toyxtb``) of two providers, SkillCorner and idsse, two games each, passes with every
    third one failed: the input of the xT bandwidth calibration (its default providers)."""
    src = build_flat_corpus(root / "_src", n_games=4, providers=("skillcorner", "idsse"), n_frames=200)
    for a in sorted((src / "_actions").glob("*.parquet")):
        actions = read_parquet_file(a)
        actions.loc[(actions["type_id"] == 0) & (actions["action_id"] % 3 == 0), "result_id"] = 0
        actions.to_parquet(a, index=False)
    _events_corpus_from(src, root / "toyxtb")
    return root


def _events_pass_corpus_toy(root: pathlib.Path) -> pathlib.Path:
    """A staged EVENTS corpus (``toyev``) of passes, every third one failed: the input of the moved drivers that fit
    on the passes of an events-only corpus (both labels present)."""
    _events_corpus_from(_mixed_pass_tracking(root / "_src"), root / "toyev")
    return root


#: The committed open StatsBomb 360 slice `tests/datasets/statsbomb/three-sixty` (WWC2023 match 3893795, 6 freeze
#: frames).
_SB360_SLICE = pathlib.Path(__file__).resolve().parents[1] / "tests" / "datasets" / "statsbomb" / "three-sixty"


#: The open-data ids of the sb360 coverage toy: the slice's own match, and a copy of it under a second id.
SB360_OPEN_TOY_MATCHES = ("3893795", "3893799")


def _sb360_open_toy(root: pathlib.Path) -> pathlib.Path:
    """The committed open-360 slice served as open data (``build_sb360_coverage``): ONE competition, the Women's
    World Cup 2023 (72/107), with the slice's match and a copy of it under a second id, each with its events and
    its ``three-sixty`` freeze-frames. Denmark (853) is the home team, as in the real fixture."""
    data = root / _OPEN_DATA_DIR / "data"
    for sub in ("matches/72", "events", "three-sixty"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    events = json.loads((_SB360_SLICE / "events.json").read_bytes())
    frames = json.loads((_SB360_SLICE / "frames.json").read_bytes())
    comp = {
        "competition_id": 72,
        "season_id": 107,
        "country_name": "International",
        "competition_name": "Women's World Cup",
        "competition_gender": "female",
        "competition_youth": False,
        "competition_international": True,
        "season_name": "2023",
        "match_updated": "2024-01-01T00:00:00",
        "match_available": "2024-01-01T00:00:00",
    }
    matches = []
    for mid in SB360_OPEN_TOY_MATCHES:
        (data / "events" / f"{mid}.json").write_text(json.dumps(events), encoding="utf-8")
        own = [{**f, "match_id": int(mid)} for f in frames]
        (data / "three-sixty" / f"{mid}.json").write_text(json.dumps(own), encoding="utf-8")
        matches.append(
            {
                "match_id": int(mid),
                "match_date": "2023-07-22",
                "kick_off": "20:30:00.000",
                "competition": {k: comp[k] for k in ("competition_id", "country_name", "competition_name")},
                "season": {"season_id": 107, "season_name": "2023"},
                "home_team": {"home_team_id": 853, "home_team_name": "Denmark Women's", "home_team_gender": "female"},
                "away_team": {"away_team_id": 1207, "away_team_name": "China PR Women's", "away_team_gender": "female"},
                "home_score": 1,
                "away_score": 0,
                "match_status": "available",
                "match_status_360": "available",
                "match_week": 1,
            }
        )
    (data / "competitions.json").write_text(json.dumps([comp], indent=1), encoding="utf-8")
    (data / "matches" / "72" / "107.json").write_text(json.dumps(matches, indent=1), encoding="utf-8")
    return root


def _sb360_fixture_toy(root: pathlib.Path) -> pathlib.Path:
    """The committed open-360 slice as a staged SB360 corpus (``toysb``, one unit ``statsbomb__3893795``): frames,
    actions, home team and its visible-area polygons, converted by the loader's own StatsBomb builder."""
    from scripts._loader_pining import build_statsbomb_match

    paths = {"events": _SB360_SLICE / "events.json", "freeze_frames": _SB360_SLICE / "frames.json"}
    actions, frames, home, visible_area, _report = build_statsbomb_match(paths, 3893795)
    tc = stage_match(root / "toysb", "statsbomb", "3893795", frames, actions, home)
    from scripts._driver_sources import encode_visible_area

    (tc / "_visible_area").mkdir(exist_ok=True)
    encode_visible_area(visible_area).to_parquet(tc / "_visible_area" / "statsbomb__3893795.parquet", index=False)
    return root


def _carrier_toy_match(game_id: str, *, correct: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One synthetic carrier match (the calibration fold's shape): two outfield players and a keeper per team; player 10
    (home) sits ON the ball, and the on-ball pass is by player 10 (``correct``) or by player 99 (not the carrier)."""
    layout = [
        (None, None, True, False, 50.0, 34.0),  # the ball: no player, no team (nullable ids, ADR-058)
        (10, 1, False, False, 50.0, 34.0),  # home outfield, on the ball
        (11, 1, False, True, 5.0, 34.0),  # home GK
        (20, 2, False, False, 80.0, 60.0),  # away outfield, far
        (21, 2, False, True, 100.0, 34.0),  # away GK
    ]
    frames = pd.DataFrame(
        [
            {
                "game_id": game_id, "period_id": 1, "frame_id": 0, "time_seconds": 0.0, "frame_rate": 25.0,
                "player_id": pid, "team_id": team, "is_ball": is_ball, "is_goalkeeper": is_gk, "x": x, "y": y,
                "z": 0.0, "vx": 0.0, "vy": 0.0, "ball_state": "alive", "team_attacking_direction": "ltr",
                "source_provider": "skillcorner",
            }
            for pid, team, is_ball, is_gk, x, y in layout
        ]
    )  # fmt: skip
    frames = frames.astype({"player_id": "Int64", "team_id": "Int64"})
    actions = pd.DataFrame(
        {
            "game_id": [game_id], "action_id": [1], "period_id": [1], "time_seconds": [0.0], "team_id": [1],
            "player_id": [10 if correct else 99], "type_name": ["pass"], "type_id": [0], "result_id": [1],
            "bodypart_id": [0], "start_x": [50.0], "start_y": [34.0], "end_x": [60.0], "end_y": [34.0],
        }
    )  # fmt: skip
    return actions, frames


def _tracking_defaults_toy(root: pathlib.Path) -> pathlib.Path:
    """The TF-24 calibration's two staged corpora: ``toyctd`` (tracking: three synthetic SkillCorner carrier matches,
    two carried correctly, the fold) and ``toyctdev`` (events: three other SkillCorner games of xT-lattice actions,
    the held-out corpus Stage 2 fits its frozen xT on)."""
    kind = PROVIDER_ID_KIND["skillcorner"]
    for i, correct in ((1, True), (2, True), (3, False)):
        actions, frames = _carrier_toy_match(str(800 + i), correct=correct)
        stage_match(
            root / "toyctd", "skillcorner", str(800 + i), staged_frames(frames, kind), staged_actions(actions, kind),
            staged_home(1, kind),
        )  # fmt: skip
    ev = root / "toyctdev"
    (ev / "shards" / TOY_GENERATION).mkdir(parents=True, exist_ok=True)
    homes = {}
    for g in (901, 902, 903):
        staged_actions(xt_lattice_actions(g, 1, team_id=1, player_id=7), kind).to_parquet(
            ev / "shards" / TOY_GENERATION / f"skillcorner__{g}.parquet", index=False
        )
        homes[str(g)] = staged_home(1, kind)
    (ev / "home_teams.json").write_text(json.dumps(homes), encoding="utf-8")
    stage_homes(ev)
    return root


#: The Stage-1 run the argmax check reads (`check_stage1_argmax`): its recorded optimum and completed trials.
STAGE1_TOY_RUN = "toyctd-1111111-calibrate_tracking_defaults-owner"
STAGE1_TOY_BEST = {"beta": 0.05, "gamma": 0.30}
STAGE1_TOY_TRIALS = [
    {"number": 0, "beta": 0.0, "gamma": 0.25, "value": 0.66},
    {"number": 1, "beta": 0.5, "gamma": 0.20, "value": 0.6},
    {"number": 2, "beta": 0.05, "gamma": 0.30, "value": 0.67},
    {"number": 3, "beta": 0.1, "gamma": 1.0, "value": 0.6},
]


def _stage1_argmax_toy(root: pathlib.Path) -> pathlib.Path:
    """The calibration toy (`_tracking_defaults_toy`) plus one Stage-1 run's ``carrier_best.json`` and
    ``stage1_trials.json`` in its output folder (``_campaign/<run>/study/g1/_output.files/``)."""
    _tracking_defaults_toy(root)
    out = root / "_campaign" / STAGE1_TOY_RUN / "study" / "g1" / "_output.files"
    out.mkdir(parents=True, exist_ok=True)
    (out / "carrier_best.json").write_text(json.dumps(STAGE1_TOY_BEST, indent=2), encoding="utf-8")
    (out / "stage1_trials.json").write_text(json.dumps(STAGE1_TOY_TRIALS, indent=2), encoding="utf-8")
    return root


def _stage1_argmax_campaign_inputs(root: pathlib.Path) -> list[dict]:
    out = root / "_campaign" / STAGE1_TOY_RUN
    return [
        {
            "root": str(root / "_campaign"),
            "run_key": STAGE1_TOY_RUN,
            "path": f"study/g1/_output.files/{name}",
            "sha256": hashlib.sha256((out / "study" / "g1" / "_output.files" / name).read_bytes()).hexdigest(),
        }
        for name in ("carrier_best.json", "stage1_trials.json")
    ]


def xt_lattice_actions(
    game_id, first_action_id: int, *, team_id: int, player_id: int, period_id: int = 1
) -> pd.DataFrame:
    """Actions that fit a usable 16 x 12 xT on their own: from each cell one completed pass two columns forward, and
    from each cell of the last four columns one shot (a goal from the centre lane of the last two columns). A toy
    match too sparse to fit an xT carries these beside its own actions; none of them has a frame. ``period_id``
    keeps them out of the time windows of a toy's own period."""
    from silly_kicks.spadl import config as spadlconfig

    pass_id, shot_id = spadlconfig.actiontypes.index("pass"), spadlconfig.actiontypes.index("shot")
    cell_x, cell_y = spadlconfig.field_length / 16, spadlconfig.field_width / 12
    rows = []
    for ix in range(16):
        for iy in range(12):
            x, y = (ix + 0.5) * cell_x, (iy + 0.5) * cell_y
            moves = [(pass_id, "pass", 1, min(spadlconfig.field_length - 1.0, x + 2 * cell_x), y)]
            if ix >= 12:
                goal = 1 if (4 <= iy <= 7 and ix >= 14) else 0
                moves.append((shot_id, "shot", goal, spadlconfig.field_length, spadlconfig.field_width / 2))
            for type_id, type_name, result_id, end_x, end_y in moves:
                n = first_action_id + len(rows)
                rows.append(
                    {
                        "game_id": game_id,
                        "period_id": period_id,
                        "action_id": n,
                        "team_id": team_id,
                        "player_id": player_id,
                        "type_id": type_id,
                        "type_name": type_name,
                        "result_id": result_id,
                        "start_x": x,
                        "start_y": y,
                        "end_x": end_x,
                        "end_y": end_y,
                        "time_seconds": 100.0 + len(rows),
                    }
                )
    return pd.DataFrame(rows).astype({"team_id": "Int64", "player_id": "Int64"})


def _territorial_defense_toy(root: pathlib.Path) -> pathlib.Path:
    """A staged SB360 corpus (``toytd``, one unit ``statsbomb__1``) whose match SCORES the territorial-defense
    battery: the per-action-LTR scene of `tests/territorial_defense/_fixtures` (defender #102, named as an elite
    prior, intercepts three times; three scored Arm-A frames) plus the xT lattice, since the driver fits its xT on
    the match's own actions and six actions fit none."""
    from tests.territorial_defense._fixtures import make_per_action_ltr_fixture

    actions, frames = make_per_action_ltr_fixture()
    lattice = xt_lattice_actions(1, int(actions["action_id"].max()) + 1, team_id=2, player_id=201)
    actions = pd.concat([actions, lattice], ignore_index=True)
    actions["player_name"] = ["Virgil van Dijk" if int(pid) == 102 else None for pid in actions["player_id"]]
    stage_match(root / "toytd", "statsbomb", "1", frames, actions, 1)
    return root


def _positioning_match(game_id: int, shift: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One toy match the positioning battery scores: six defensive frames of the two-team scene of
    `tests/tracking/_gk_test_helpers` (team 2 in possession, velocities present), 12 s apart, each a little
    different; team 2's forward passes inside each frame's conceded-threat window; and the xT lattice in period 2."""
    from tests.tracking._gk_test_helpers import _make_two_team_frame

    frames = []
    for k in range(6):
        f = _make_two_team_frame(
            home_positions=[(12.0 + k, 30.0), (12.0, 38.0 - 0.5 * k), (40.0, 34.0), (46.0, 30.0 + shift)],
            away_positions=[(16.0 + k, 30.0), (16.0, 38.0), (24.0 + shift, 34.0), (34.0, 44.0 - k)],
            home_gk_pos=(3.0, 34.0),
            away_gk_pos=(100.0, 34.0),
            home_velocities=[(-3.0, 0.0), (-3.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
            away_velocities=[(-2.0, 0.0)] * 4,
        )
        ball = f["is_ball"].astype(bool)
        f.loc[ball, "x"] = 26.0 + k
        f.loc[ball, "y"] = 34.0
        f["game_id"] = game_id
        f["frame_id"] = k
        f["time_seconds"] = 100.0 + 12.0 * k
        f["ball_state"] = "alive"
        f["team_in_possession"] = 2
        f["speed_source"] = "derived"
        f["speed"] = np.hypot(f["vx"].astype(float), f["vy"].astype(float))
        frames.append(f)
    moves = pd.DataFrame(
        {
            "game_id": game_id,
            "period_id": 1,
            "action_id": range(6),
            "team_id": 2,
            "player_id": 51,
            "type_id": 0,
            "type_name": "pass",
            "result_id": 1,
            "start_x": [60.0 + 3.0 * k for k in range(6)],
            "start_y": 34.0,
            "end_x": [88.0 + 2.0 * k for k in range(6)],
            "end_y": 34.0 - shift,
            "time_seconds": [102.0 + 12.0 * k for k in range(6)],
        }
    ).astype({"team_id": "Int64", "player_id": "Int64"})
    lattice = xt_lattice_actions(game_id, 6, team_id=2, player_id=51, period_id=2)
    return pd.concat(frames, ignore_index=True), pd.concat([moves, lattice], ignore_index=True)


def _positioning_toy(root: pathlib.Path) -> pathlib.Path:
    """A staged tracking corpus the positioning battery scores (``toypos``, two Gradient Sports units) and its
    events corpus (``toypos_ev``, the same actions): the input of `build_tf56_positioning_validity`."""
    for game_id, shift in ((1, 0.0), (2, 1.5)):
        frames, actions = _positioning_match(game_id, shift)
        stage_match(root / "toypos", "gradientsports", str(game_id), frames, actions, 1)
    _events_corpus_from(root / "toypos", root / "toypos_ev")
    return root


#: The raw SkillCorner dynamic-events columns the S1 toy writes (the schema of the hand-written converter fixture,
#: `tests/datasets/skillcorner/basic_possessions.csv`).
_SC_EVENT_COLUMNS = (
    "event_type,event_id,period,time_start,time_end,team_id,player_id,x_start,y_start,x_end,y_end,start_type,"
    "end_type,game_interruption_before,game_interruption_after,is_header,hand_pass,player_targeted_x_reception,"
    "player_targeted_y_reception,player_targeted_third_pass,player_targeted_channel_pass"
).split(",")
_SC_FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "tests" / "datasets" / "skillcorner"


def sc_toy_events(*, mirror=(), thin=(), stray: int = 0, boundary: int = 0) -> pd.DataFrame:
    """One toy match's raw SkillCorner dynamic events (coordinates centred, the possessing team attacks +x).

    Per (team, period) cell: six shots in the attacking half and six clearances in the own half -- the ANCHORED
    actions of the S1 event check, whose half the laws fix -- and eight open-play passes. ``mirror`` cells have
    their anchored x negated (the reversed signature of a geometry defect) and keep three shots and three
    clearances: six anchored actions still score (``MIN_CELL_N`` = 5), and the team's nine shots in the match stay
    under the 10-shot floor of the converter's direction-of-play invariant (ADR-006), which CI turns on with
    ``SILLY_KICKS_ASSERT_INVARIANTS=1`` and which would refuse the planted defect before the S1 check reads it.
    ``thin`` cells keep one shot and one clearance (too few to score); ``stray`` shots per cell are in the own half;
    ``boundary`` passes per cell end on the touch line (the pile-up of a coordinate clamp).
    """
    rows: list[list] = []

    def add(team, period, t, x0, y0, x1, y1, end_type, *target):
        mm, ss = divmod(t, 60)
        ts = f"{int(mm):02d}:{ss:04.1f}"
        n = len(rows)
        # A missing value is None / NaN, never "": the parquet form needs one type per column, and a CSV reads an
        # empty cell as NaN.
        rows.append(
            ["player_possession", f"e{n}", period, ts, ts, team, f"p{n % 9}", x0, y0, x1, y1, "pass_reception",
             end_type, None, None, False, False, *(target or (float("nan"), float("nan"), None, None))]
        )  # fmt: skip

    for period in (1, 2):
        t = 10.0
        for team in ("team_home", "team_away"):
            cell = (team, period)
            sign = -1.0 if cell in mirror else 1.0
            for i in range(1 if cell in thin else 3 if cell in mirror else 6):
                shot_x = -(30.0 + i) if i < stray else 30.0 + i
                add(team, period, t, sign * shot_x, 2.0, sign * (shot_x + 2.0), 1.0, "shot")
                add(team, period, t + 5.0, sign * (-20.0 - i), 2.0, sign * (-18.0 - i), 1.0, "clearance")
                t += 10.0
            for i in range(8):
                if i < boundary:
                    add(team, period, t, 5.0 + i, 30.0, 20.0 + i, 34.0, "pass", 15.0, 10.0, "middle_third", "center")
                else:
                    add(team, period, t, 5.0 + i, 3.0, 8.0 + i, 4.0, "pass", 15.0, 10.0, "middle_third", "center")
                t += 5.0
    return pd.DataFrame(rows, columns=_SC_EVENT_COLUMNS)


#: The S1 toy's matches: ``(match, tracking side, off-pitch rates, events)``. By event verdict: sound; sound with
#: strays; reversed; sound although S1 excluded it (admitted for events-only use); insufficient; boundary pile-up.
S1_TOY_MATCHES = (
    ("101", "passed", (0.001, 0.002), {}),
    ("102", "passed", (0.0, 0.0), {"stray": 1}),
    ("103", "excluded", (0.31, 0.42), {"mirror": (("team_home", 1),)}),
    ("104", "excluded", (0.2, 0.1), {}),
    ("105", "passed", (0.0, 0.0005), {"thin": (("team_away", 2),)}),
    ("106", "excluded", (0.4, 0.05), {"boundary": 6}),
)


def _s1_toy(root: pathlib.Path) -> pathlib.Path:
    """The S1 event-validity toy: six SkillCorner matches as RAW files (``toys1raw``: each match's dynamic events
    and match JSON, one of them in the parquet form) and as a staged tracking corpus (``toys1``, written by the
    real stager and its ``assemble``): three whose tracking passed S1 (the off-pitch rates in their conversion
    reports) and three that the gate excluded (markers with their rates). An excluded match also has its actions
    and home record there, which only the fake pining source of the golden run reads (its events-only load)."""
    import dataclasses
    import io
    import types

    from scripts import stage_tracking_corpus as stager
    from scripts._driver_sources import LoadedMatch
    from scripts._item_outcome import ItemExcluded
    from scripts._raw_build import _build_match_actions
    from silly_kicks.tracking.schema import TrackingConversionReport

    meta = json.loads((_SC_FIXTURES / "match_metadata.json").read_text(encoding="utf-8"))
    raw, tc = root / "toys1raw", root / "toys1"
    base_report = TrackingConversionReport(
        provider="skillcorner",
        total_input_frames=1,
        total_output_rows=1,
        n_periods=1,
        frame_coverage_per_period={1: 1.0},
        ball_out_seconds_per_period={1: 0.0},
        nan_rate_per_column={},
        derived_speed_rows=0,
        unrecognized_player_ids=set(),
    )
    matches: dict = {}
    excluded_actions: dict[str, tuple[pd.DataFrame, str]] = {}
    for mid, side, (player_rate, ball_rate), kw in S1_TOY_MATCHES:
        options: Any = kw  # the keyword options of `sc_toy_events` (each of its own type)
        events = sc_toy_events(**options)
        match_json = json.dumps({**meta, "id": int(mid)}).encode("utf-8")
        if mid == "101":  # the parquet form of the events and the metadata name of the newer artifacts
            buf = io.BytesIO()
            events.to_parquet(buf, index=False)
            files = {
                f"skillcorner_{mid}_events.parquet": buf.getvalue(),
                f"skillcorner_{mid}_metadata.json": match_json,
            }
        else:
            files = {
                f"skillcorner_{mid}_dynamic_events.csv": events.to_csv(index=False).encode("utf-8"),
                f"skillcorner_{mid}_match.json": match_json,
            }
        stage_raw_match(raw, "skillcorner", mid, files)
        folder = raw / "skillcorner" / mid
        paths = {("events" if "events" in name else "metadata"): folder / name for name in files}
        actions, home = _build_match_actions("skillcorner", mid, paths)
        key = ("skillcorner", mid)
        if side == "excluded":
            rates = {"player_off_pitch_rate": player_rate, "ball_off_pitch_rate": ball_rate}
            matches[key] = ItemExcluded("S1 geometry gate", details=rates)
            excluded_actions[mid] = (actions, str(home))
        else:
            frames = pd.DataFrame(
                {"game_id": [int(mid)], "period_id": [1], "frame_id": [0], "source_provider": ["skillcorner"]}
            )
            report = dataclasses.replace(base_report, player_off_pitch_rate=player_rate, ball_off_pitch_rate=ball_rate)
            matches[key] = LoadedMatch("skillcorner", mid, actions, frames, str(home), None, report)

    def load(ref):
        m = matches[ref.key]
        if isinstance(m, Exception):
            raise m
        return m

    refs = [types.SimpleNamespace(key=k, provider=k[0], match_id=k[1]) for k in sorted(matches)]
    stager.stage(refs, load, out=tc, roster={"skillcorner": [mid for mid, *_ in S1_TOY_MATCHES]})
    stager.assemble(tc)
    for mid, (actions, home) in excluded_actions.items():
        stem = f"skillcorner__{mid}"
        actions.to_parquet(tc / "_actions" / f"{stem}.parquet")
        (tc / "_home" / f"{stem}.json").write_text(json.dumps({"home_team_id": home}), encoding="utf-8")
    return root


def receiver_toy_rows(ids: Sequence[str], *, passes: int = 12, seed: int = 0) -> pd.DataFrame:
    """Candidate rows in the receiver trainer's public schema for the matches ``ids`` (raw ids): four candidates
    per pass, the first one labelled and shifted so that a fit separates it."""
    from scripts.train_receiver_model import _feature_names

    rng = np.random.default_rng(seed)
    names = _feature_names("public")
    recs = []
    for game in ids:
        for action in range(passes):
            for cand in range(4):
                feats = rng.standard_normal(len(names)) + (1.5 if cand == 0 else 0.0)
                recs.append(
                    {
                        "game_id": game,
                        "action_id": action,
                        "label": int(cand == 0),
                        **dict(zip(names, feats, strict=True)),
                    }
                )
    return pd.DataFrame(recs)


#: The run key and the file of the receiver gate's toy campaign input.
_RECEIVER_RUN, _RECEIVER_ROWS = "toyrun", "candidate_rows.parquet"


def _receiver_rows_toy(root: pathlib.Path) -> pathlib.Path:
    """The receiver widening gate's toy: the candidate rows table of a receiver trainer's run (36 matches: the 30
    pinned ids and 6 more) as a campaign artifact (``_campaign/toyrun/candidate_rows.parquet``), and those matches
    in manifest order (``_campaign/_manifest.json``, the pinned 30 first), which only the fake pining source of the
    golden run reads."""
    pin = pathlib.Path(__file__).resolve().parent / "hf_jobs" / "receiver_first30.json"
    pinned = [str(i) for i in json.loads(pin.read_text(encoding="utf-8"))["statsbomb"]]
    ids = [*pinned, *(str(9000001 + i) for i in range(6))]
    folder = root / "_campaign" / _RECEIVER_RUN
    folder.mkdir(parents=True, exist_ok=True)
    receiver_toy_rows(ids).to_parquet(folder / _RECEIVER_ROWS, index=False)
    (root / "_campaign" / "_manifest.json").write_text(json.dumps({"statsbomb": ids}), encoding="utf-8")
    return root


def _receiver_campaign_inputs(root: pathlib.Path) -> list[dict]:
    data = (root / "_campaign" / _RECEIVER_RUN / _RECEIVER_ROWS).read_bytes()
    return [
        {
            "root": str(root / "_campaign"),
            "run_key": _RECEIVER_RUN,
            "path": _RECEIVER_ROWS,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    ]


#: The committed ET fixture: `scripts/regenerate_gs_et_native_gk.py`'s output (Gradient Sports WC2022 match 10517,
#: period 3, its first 500 frames).
_GS_ET_FIXTURE = pathlib.Path(__file__).resolve().parent.parent / "tests" / "regressions" / "extratime" / "gs_et"


def _gs_et_raw_files() -> dict[str, bytes]:
    """The committed ET fixture turned back into the raw Gradient Sports files it was made from, by role: metadata,
    roster, tracking (bz2 JSON lines, one record per frame) and events (empty; the regeneration reads none).

    The fixture keeps no shirt numbers, so each team's players are numbered 1..n in player-id order; the roster
    marks the fixture's goalkeepers ``GK``. Each frame record lists its objects in the fixture's row order (home
    players, away players, ball), so the loader's flattener gives the fixture's rows back in the same order."""
    import bz2

    frames = read_parquet_file(_GS_ET_FIXTURE / "frames.parquet")
    meta = read_parquet_file(_GS_ET_FIXTURE / "meta.parquet").iloc[0]
    home = int(meta["home_team_id"])
    people = frames.loc[~frames["is_ball"], ["team_id", "player_id", "is_goalkeeper"]]
    people = people.drop_duplicates(["team_id", "player_id"]).sort_values(["team_id", "player_id"])
    shirt: dict[tuple[int, int], int] = {}
    roster = []
    by_team: Any = people.groupby("team_id", sort=True)  # Any: the stubs type a group key and a row as Scalar
    for team, grp in by_team:
        for number, row in enumerate(grp.itertuples(index=False), start=1):
            shirt[(int(team), int(row.player_id))] = number
            roster.append(
                {
                    "team": {"id": int(team)},
                    "shirtNumber": number,
                    "player": {"id": int(row.player_id)},
                    "positionGroupType": "GK" if bool(row.is_goalkeeper) else "OUTFIELD",
                }
            )

    def _flag(v):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)

    records: list[dict] = []
    frame_rows: Any = frames.itertuples(index=False)
    for r in frame_rows:  # one pass, frames in fixture order (no rescan per frame)
        if not records or records[-1]["frameNum"] != int(r.frame_id):
            records.append(
                {
                    "period": int(r.period_id),
                    "frameNum": int(r.frame_id),
                    "periodElapsedTime": float(r.time_seconds),
                    "homePlayers": [],
                    "awayPlayers": [],
                    "balls": [],
                }
            )
        obj: dict[str, Any] = {"x": float(r.x_centered), "y": float(r.y_centered)}
        obj.update(visibility=_flag(r.visibility_native), confidence=_flag(r.confidence_native))
        if bool(r.is_ball):
            obj["z"] = None if np.isnan(r.z) else float(r.z)
            records[-1]["balls"].append(obj)
        else:
            obj["jerseyNum"] = shirt[(int(r.team_id), int(r.player_id))]
            records[-1]["homePlayers" if int(r.team_id) == home else "awayPlayers"].append(obj)

    et = meta["home_team_start_left_extratime"]
    metadata = {
        "id": int(frames["game_id"].iloc[0]),
        "homeTeam": {"id": home},
        "awayTeam": {"id": int(meta["away_team_id"])},
        "homeTeamStartLeft": bool(meta["home_start_left"]),
        "homeTeamStartLeftExtraTime": None if pd.isna(et) else bool(et),
    }
    lines = "\n".join(json.dumps(rec) for rec in records) + "\n"
    return {
        "metadata": json.dumps(metadata).encode("utf-8"),
        "roster": json.dumps(roster).encode("utf-8"),
        "tracking": bz2.compress(lines.encode("utf-8")),
        "events": b"[]",
    }


def stage_raw_match(root: pathlib.Path, provider: str, match_id: str, files: Mapping[str, bytes]) -> pathlib.Path:
    """One match of a ``raw_files`` dataset under ``root``, as `scripts/stage_raw_provider.py` stages it: the files at
    ``<provider>/<match>/<name>`` and the match's file table ``shards/g/<provider>__<match>.parquet`` (file, bytes,
    sha256). ``files`` maps each file name to its bytes. Returns ``root``."""
    folder = root / provider / match_id
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, data in sorted(files.items()):
        (folder / name).write_bytes(data)
        rows.append({"file": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    (root / "shards" / "g").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(root / "shards" / "g" / f"{provider}__{match_id}.parquet", index=False)
    return root


#: The SkillCorner Game-Intelligence toy (`validate_gk_decision`): GI match -> {team id: keeper id}; keeper 70 crosses
#: teams (it keeps goal for team 9 in the third match), and match 103 has a roster but no GI events (unavailable).
GI_TOY_MATCHES = {"100": {7: 70, 8: 80}, "101": {7: 70, 8: 81}, "102": {9: 70, 8: 80}}
GI_TOY_UNAVAILABLE = "103"


def _gi_toy_files(mid: str, keepers: dict[int, int]) -> dict[str, bytes]:
    """One GI match's raw files: the dynamic events (each keeper's possessions with 3-5 passing options, exactly one
    targeted; a keeper's skill shifts which option it targets) and the roster JSON (keepers acronym GK)."""
    rng = np.random.default_rng(int(mid))
    rows: list[dict] = []
    for team, gk in keepers.items():
        skill = 0.8 if gk == 70 else 0.4
        for k in range(12):
            pid = f"{mid}_{gk}_{k}"
            rows.append({"event_type": "player_possession", "event_id": pid, "player_id": gk, "team_id": team,
                         "period": 1 + k // 6, "match_id": int(mid)})  # fmt: skip
            n_opt = int(rng.integers(3, 6))
            comp = rng.uniform(0.3, 0.99, n_opt)
            byp = rng.integers(0, 9, n_opt).astype(float)
            value = comp * (1.0 + byp / 4.0)
            chosen = int(np.argmax(value)) if rng.random() < skill else int(rng.integers(n_opt))
            for j in range(n_opt):
                rows.append(
                    {
                        "event_type": "passing_option",
                        "event_id": f"{pid}_o{j}",
                        "associated_player_possession_event_id": pid,
                        "player_in_possession_id": gk,
                        "team_id": team,
                        "player_id": team * 100 + j + 2,
                        "x_start": float(rng.uniform(-40, 40)),
                        "y_start": float(rng.uniform(-30, 30)),
                        "targeted": j == chosen,
                        "xpass_completion": float(comp[j]),
                        "n_opponents_bypassed": float(byp[j]),
                        "period": 1 + k // 6,
                        "match_id": int(mid),
                    }
                )
    players = [{"id": gk, "team_id": team, "player_role": {"acronym": "GK"}} for team, gk in keepers.items()]
    players += [
        {"id": team * 100 + j, "team_id": team, "player_role": {"acronym": "CM"}}
        for team in keepers
        for j in range(2, 7)
    ]
    return {
        f"skillcorner_{mid}_dynamic_events.csv": pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
        f"skillcorner_{mid}_match.json": json.dumps({"id": int(mid), "players": players}).encode("utf-8"),
    }


def build_gi_raw(root: str | pathlib.Path) -> pathlib.Path:
    """A toy ``raw_files`` dataset of SkillCorner GI matches in ``root`` (`GI_TOY_MATCHES`, plus the unavailable
    `GI_TOY_UNAVAILABLE`: its roster only)."""
    root = pathlib.Path(root)
    for mid, keepers in GI_TOY_MATCHES.items():
        stage_raw_match(root, "skillcorner", mid, _gi_toy_files(mid, keepers))
    roster = _gi_toy_files(GI_TOY_UNAVAILABLE, {7: 70, 8: 80})
    stage_raw_match(
        root, "skillcorner", GI_TOY_UNAVAILABLE, {k: v for k, v in roster.items() if k.endswith("_match.json")}
    )
    return root


def _gk_decision_toy(root: pathlib.Path) -> pathlib.Path:
    """`validate_gk_decision`'s inputs: the GI raw files (``toygdraw``), a staged SkillCorner tracking corpus of the
    same match ids (``toygdtc``, the reconstruction's fidelity leg) and the staged SB360 slice (``toysb``)."""
    build_gi_raw(root / "toygdraw")
    stage_homes(build_flat_corpus(root / "toygdtc", n_games=3, providers=("skillcorner",), n_frames=80))
    return _sb360_fixture_toy(root)


#: The goalmouth toy (`validate_shot_goalmouth_sb`): GS match -> (date, home name, away name, home id, away id, SB
#: match id). 9001 is a group-stage match, 9002 a knockout one (the pilot/holdout split reads the date).
GOALMOUTH_TOY_MATCHES = {
    "9001": ("2022-11-21", "Senegal", "Netherlands", 101, 102, 3857001),
    "9002": ("2022-12-03", "Netherlands", "United States", 102, 103, 3857002),
}
#: Each toy match's shots: (period, cumulative clock s, shooting side, SB outcome, crossing y offset m, GK y offset m).
_GOALMOUTH_SHOTS = (
    (1, 600.0, "home", "Goal", 1.5, 1.0),
    (1, 1500.0, "away", "Saved", -1.0, -1.2),
    (1, 2000.0, "home", "Off T", 5.5, 0.8),
    (2, 3300.0, "home", "Saved", 2.0, 1.5),
    (2, 4200.0, "away", "Goal", -2.5, -1.0),
)
_M_PER_YD = 0.9144


def _goalmouth_match(mid: str) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """One toy GS match: its frames (both keepers and the ball, 25 fps, around each shot; the ball waits 0.4 s, then
    flies at 25 m/s and crosses the goal plane 0.8 s later), its SPADL shots and its StatsBomb shot events."""
    from silly_kicks.spadl import config as spadlconfig

    _date, home_name, away_name, home, away, _sb = GOALMOUTH_TOY_MATCHES[mid]
    rows, actions, events = [], [], []
    for k, (period, clock, side, outcome, y_off, gk_off) in enumerate(_GOALMOUTH_SHOTS):
        shooter = home if side == "home" else away
        right = (side == "home") == (period == 1)  # the home side attacks right in period 1
        goal_x, gk_x, other_x = (105.0, 100.0, 5.0) if right else (0.0, 5.0, 100.0)
        sign = 1.0 if right else -1.0
        defending = away if shooter == home else home
        for off in np.arange(-0.4, 1.21, 0.04):
            tt = round(clock + off, 4)
            bt = max(off, 0.0)
            ball = (
                goal_x - sign * 20.0 + sign * 25.0 * bt,
                34.0 + y_off / 0.8 * bt,
                max(4.0 * bt - 4.905 * bt**2, 0.0),
            )
            for pid, team, x, y, z, is_ball, is_gk in (
                (defending * 10 + 1, defending, gk_x, 34.0 + gk_off, 0.0, False, True),
                (shooter * 10 + 1, shooter, other_x, 34.0, 0.0, False, True),
                (None, None, *ball, True, False),
            ):
                rows.append({"game_id": int(mid), "period_id": period, "frame_id": round(tt * 25),
                             "time_seconds": tt, "frame_rate": 25.0, "player_id": pid, "team_id": team,
                             "is_ball": is_ball, "is_goalkeeper": is_gk, "x": x, "y": y, "z": z,
                             "source_provider": "gradientsports"})  # fmt: skip
        actions.append({"game_id": int(mid), "action_id": k, "period_id": period, "time_seconds": clock,
                        "team_id": shooter, "player_id": shooter * 10 + 9, "start_x": 85.0, "start_y": 34.0,
                        "end_x": 105.0, "end_y": 34.0, "type_id": spadlconfig.actiontype_id["shot"],
                        "result_id": int(outcome == "Goal"), "bodypart_id": 0})  # fmt: skip
        team_name = home_name if shooter == home else away_name
        events.append(
            {
                "id": f"{mid}-shot-{k}",
                "index": k + 1,
                "period": period,
                "timestamp": "00:00:00.000",
                "minute": int(clock // 60),
                "second": int(clock % 60),
                "type": {"id": 16, "name": "Shot"},
                "possession": k + 1,
                "possession_team": {"id": shooter, "name": team_name},
                "play_pattern": {"id": 1, "name": "Regular Play"},
                "team": {"id": shooter, "name": team_name},
                "player": {"id": shooter * 10 + 9, "name": f"Player {shooter * 10 + 9}"},
                "position": {"id": 23, "name": "Center Forward"},
                "location": [102.0, 40.0],
                "duration": 0.8,
                "shot": {
                    "statsbomb_xg": 0.1,
                    "end_location": [120.0, round(40.0 + y_off / _M_PER_YD, 2), 0.5],
                    "outcome": {"id": 97 if outcome == "Goal" else 100, "name": outcome},
                    "type": {"id": 87, "name": "Open Play"},
                    "body_part": {"id": 40, "name": "Right Foot"},
                    "technique": {"id": 93, "name": "Normal"},
                    "freeze_frame": [
                        {
                            "location": [118.0, round(40.0 + gk_off / _M_PER_YD, 2)],
                            "player": {"id": defending * 10 + 1, "name": "Keeper"},
                            "position": {"id": 1, "name": "Goalkeeper"},
                            "teammate": False,
                        }
                    ],
                },
            }
        )
    frames = pd.DataFrame(rows)
    for c in ("player_id", "team_id"):
        frames[c] = frames[c].astype("Int64")
    return frames, pd.DataFrame(actions), events


def build_goalmouth_open_data(root: pathlib.Path) -> pathlib.Path:
    """The WC2022 open-data tree (competition 43, season 106) of the goalmouth toy's StatsBomb matches."""
    data = root / "data"
    for sub in ("events", "matches/43"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    comp = {
        "competition_id": 43,
        "season_id": 106,
        "country_name": "International",
        "competition_name": "FIFA World Cup",
        "competition_gender": "male",
        "competition_youth": False,
        "competition_international": True,
        "season_name": "2022",
        "match_updated": "2023-01-01T00:00:00",
        "match_available": "2023-01-01T00:00:00",
    }
    matches = []
    for mid, (date, home_name, away_name, home, away, sb_mid) in GOALMOUTH_TOY_MATCHES.items():
        (data / "events" / f"{sb_mid}.json").write_text(json.dumps(_goalmouth_match(mid)[2]), encoding="utf-8")
        matches.append(
            {
                "match_id": sb_mid,
                "match_date": date,
                "kick_off": "16:00:00.000",
                "competition": {k: comp[k] for k in ("competition_id", "country_name", "competition_name")},
                "season": {"season_id": 106, "season_name": "2022"},
                "home_team": {"home_team_id": home, "home_team_name": home_name, "home_team_gender": "male"},
                "away_team": {"away_team_id": away, "away_team_name": away_name, "away_team_gender": "male"},
                "home_score": 1,
                "away_score": 1,
                "match_status": "available",
                "match_status_360": "unscheduled",
                "match_week": 1,
                "competition_stage": {"id": 1, "name": "Group Stage"},
                # statsbombpy's `sb.matches` reads it (the current main's StatsBomb pull)
                "metadata": {"data_version": "1.1.0", "shot_fidelity_version": "2", "xy_fidelity_version": "2"},
            }
        )
    (data / "competitions.json").write_text(json.dumps([comp], indent=1), encoding="utf-8")
    (data / "matches" / "43" / "106.json").write_text(json.dumps(matches, indent=1), encoding="utf-8")
    return root


def _goalmouth_toy(root: pathlib.Path) -> pathlib.Path:
    """`validate_shot_goalmouth_sb`'s inputs: the staged GS tracking corpus ``toygm`` (each unit's ``_home`` record
    with its match date and team names, as `stage_tracking_corpus` stages them) and the WC2022 open-data tree."""
    tc = root / "toygm"
    for mid, (_date, _home_name, _away_name, home, _away, _sb) in GOALMOUTH_TOY_MATCHES.items():
        frames, actions, _ev = _goalmouth_match(mid)
        stage_match(tc, "gradientsports", mid, frames, actions, home)
    # after every unit is staged (`stage_match` rewrites every `_home` record from the home-team table)
    for mid, (date, home_name, away_name, *_rest) in GOALMOUTH_TOY_MATCHES.items():
        rec_path = tc / "_home" / f"gradientsports__{mid}.json"
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        rec.update({"match_date": date, "home_team_name": home_name, "away_team_name": away_name})
        rec_path.write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
    build_goalmouth_open_data(root / _OPEN_DATA_DIR)
    return root


#: The xG trainer's toy open-data matches (`train_xg`): match id -> (competition, season, the committed raw fixture it
#: copies, match date). Real releases of the trainer's groups: the World Cup 2022 (held out by its release), La Liga
#: 2020/2021 (men's recent), the World Cup 1974 (men's historic) and the FA WSL 2020/2021 (women's).
XG_TOY_OPEN_MATCHES: dict[str, tuple[int, int, str, str]] = {
    "910001": (43, 106, "7584", "2022-11-21"),
    "910011": (11, 90, "3754058", "2021-01-02"),
    "910012": (11, 90, "7584", "2021-01-09"),
    "910013": (11, 90, "3754058", "2021-01-16"),  # held out: a tracking unit on its date shares a team
    "910014": (11, 90, "7298", "2021-01-23"),  # listed: a tracking unit on its date shares no team
    "910015": (11, 90, "7584", "2021-01-30"),
    "910016": (11, 90, "3754058", "2021-02-06"),
    "910021": (43, 51, "7584", "1974-06-14"),
    "910022": (43, 51, "3754058", "1974-06-18"),
    "910031": (37, 90, "7298", "2020-09-05"),
    "910032": (37, 90, "7298", "2020-09-12"),
}
#: The toy tracking units' `_home` match records: stem -> (date, home name, away name).
XG_TOY_UNITS: dict[str, tuple[str, str, str]] = {
    "gradientsports__9001": ("2021-01-16", "Somewhere Athletic", "Leicester City FC"),  # 910013's home team
    "gradientsports__9002": ("2021-01-23", "Nowhere United", "Elsewhere Town"),
}
_XG_TOY_RELEASES = {
    (43, 106): ("FIFA World Cup", "2022", "male", True),
    (11, 90): ("La Liga", "2020/2021", "male", False),
    (43, 51): ("FIFA World Cup", "1974", "male", True),
    (37, 90): ("FA Women's Super League", "2020/2021", "female", False),
}


def build_xg_open_data(root: pathlib.Path) -> pathlib.Path:
    """The xG trainer's open-data tree (the ``github.com/statsbomb/open-data`` layout under ``root/data``): the four
    releases of `_XG_TOY_RELEASES` and the matches of `XG_TOY_OPEN_MATCHES`, each a copy of a committed raw fixture
    (its events carry the shot freeze frames). The home team is the fixture's first "Starting XI" team."""
    data = pathlib.Path(root) / "data"
    (data / "events").mkdir(parents=True, exist_ok=True)
    comps, by_release = [], {}
    for (cid, sid), (name, season, gender, international) in _XG_TOY_RELEASES.items():
        comps.append(
            {
                "competition_id": cid,
                "season_id": sid,
                "country_name": "International" if international else "Europe",
                "competition_name": name,
                "competition_gender": gender,
                "competition_youth": False,
                "competition_international": international,
                "season_name": season,
                "match_updated": "2024-01-01T00:00:00",
                "match_available": "2024-01-01T00:00:00",
            }
        )
        by_release[(cid, sid)] = []
    for mid, (cid, sid, fixture, date) in XG_TOY_OPEN_MATCHES.items():
        events = json.loads((_SB_RAW_EVENTS / f"{fixture}.json").read_bytes())
        (data / "events" / f"{mid}.json").write_text(json.dumps(events), encoding="utf-8")
        home, away = [e["team"] for e in events if e.get("type", {}).get("name") == "Starting XI"][:2]
        name, season, gender, _international = _XG_TOY_RELEASES[(cid, sid)]
        by_release[(cid, sid)].append(
            {
                "match_id": int(mid),
                "match_date": date,
                "kick_off": "16:00:00.000",
                "competition": {"competition_id": cid, "country_name": "Europe", "competition_name": name},
                "season": {"season_id": sid, "season_name": season},
                "home_team": {"home_team_id": home["id"], "home_team_name": home["name"], "home_team_gender": gender},
                "away_team": {"away_team_id": away["id"], "away_team_name": away["name"], "away_team_gender": gender},
                "home_score": _goals(events, home["id"]),
                "away_score": _goals(events, away["id"]),
                "match_status": "available",
                "match_status_360": "unscheduled",
                "match_week": 1,
                "competition_stage": {"id": 1, "name": "Regular Season"},
                "metadata": {"data_version": "1.1.0", "shot_fidelity_version": "2", "xy_fidelity_version": "2"},
            }
        )
    for (cid, sid), matches in by_release.items():
        (data / "matches" / str(cid)).mkdir(parents=True, exist_ok=True)
        (data / "matches" / str(cid) / f"{sid}.json").write_text(json.dumps(matches, indent=1), encoding="utf-8")
    (data / "competitions.json").write_text(json.dumps(comps, indent=1), encoding="utf-8")
    return pathlib.Path(root)


def _with_a_penalty(actions: pd.DataFrame) -> pd.DataFrame:
    """``actions`` plus one scored penalty by the last shot's team and player, 1 s after the last action."""
    from silly_kicks.spadl import config as spadlconfig

    shots = actions[actions["type_id"] == spadlconfig.actiontype_id["shot"]]
    pen = shots.iloc[[-1]].assign(
        action_id=int(actions["action_id"].max()) + 1,
        time_seconds=float(actions["time_seconds"].max()) + 1.0,
        type_id=spadlconfig.actiontype_id["shot_penalty"],
        result_id=spadlconfig.result_id["success"],
        start_x=94.5,
        start_y=34.0,
    )
    return pd.concat([actions, pen], ignore_index=True)


def _xg_toy(root: pathlib.Path) -> pathlib.Path:
    """`train_xg`'s inputs: the open-data tree (`build_xg_open_data`) and the staged tracking corpus ``toyxgtc`` (two
    Gradient Sports units, each ``_home`` record carrying the match date and team names of `XG_TOY_UNITS`, as
    `stage_tracking_corpus` stages them): one holds out toy match 910013, the other lists 910014 by its date."""
    tc = root / "toyxgtc"
    for stem in XG_TOY_UNITS:
        mid = stem.partition("__")[2]
        frames, actions, _events = _goalmouth_match(mid)
        actions = _with_a_penalty(actions)  # the validation's flag coverage reads the penalties (and filters them out)
        # every object detected: Gradient Sports is detection-aware, and the validation scores these frames
        frames = frames.assign(visibility=pd.array([True] * len(frames), dtype="boolean"))
        stage_match(tc, "gradientsports", mid, frames, actions, GOALMOUTH_TOY_MATCHES[mid][3])
    for stem, (date, home_name, away_name) in XG_TOY_UNITS.items():  # after every unit is staged (see _goalmouth_toy)
        rec_path = tc / "_home" / f"{stem}.json"
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        rec.update({"match_date": date, "home_team_name": home_name, "away_team_name": away_name})
        rec_path.write_text(json.dumps(rec, sort_keys=True), encoding="utf-8")
    build_xg_open_data(root / _OPEN_DATA_DIR)
    return root


#: The xT-GK cohort toy's train_xg run in its toy bucket (`root/_campaign/<run>/`): the geometric model files and
#: ``metrics.json``, whose tracking listing names both toy units.
_XTGK_XG_RUN = "toy-train-xg"
#: The xT-GK cohort toy's two matches (`retention_match` games).
_XTGK_TOY_GAMES = (310, 311)
_XTGK_XG_FILES = ("geometric/model.json", "geometric/SHA256SUMS", "metrics.json")


def _xtgk_cohort_toy(root: pathlib.Path) -> pathlib.Path:
    """`build_xtgk_cohort`'s inputs: the staged tracking corpus ``toyxtgkc`` (two Gradient Sports matches of
    `retention_match`, each with one shot of team 5 from (90, 34) and its frame rows appended) and a fixed-parameter
    geometric xG model with its ``metrics.json`` in the toy bucket, declared by `_xtgk_cohort_campaign_inputs`."""
    from silly_kicks.xg import XG_GEOMETRIC_FEATURES, XGModel

    kind = PROVIDER_ID_KIND["gradientsports"]
    units = []
    for game in _XTGK_TOY_GAMES:
        actions, frames = retention_match(game, episodes=6)
        t = float(actions["time_seconds"].max()) + 5.0
        shot = dict(game_id=game, period_id=1, action_id=int(actions["action_id"].max()) + 1, time_seconds=t,
                    team_id=5, player_id=10, type_id=11, result_id=0, bodypart_id=0, start_x=90.0, start_y=34.0,
                    end_x=105.0, end_y=34.0)  # fmt: skip
        actions = pd.concat([actions, pd.DataFrame([shot])], ignore_index=True)
        frames = pd.concat([frames, pd.DataFrame(_retention_frame_rows(game, t, (90.0, 34.0)))], ignore_index=True)
        stage_match(root / "toyxtgkc", "gradientsports", str(game), staged_frames(frames, kind),
                    staged_actions(actions, kind), staged_home(5, kind))  # fmt: skip
        units.append(f"gradientsports__{game}")
    run = root / "_campaign" / _XTGK_XG_RUN
    n = len(XG_GEOMETRIC_FEATURES)
    params = {"coef": [0.1] * n, "intercept": -2.0, "mean": [0.0] * n, "scale": [1.0] * n}
    XGModel("geometric", "logistic", params=params, penalty_rate=0.76).save(run / "geometric")
    units.sort()
    metrics = {"tracking_units": units, "variants": {"geometric": {"form": "logistic"}}}
    (run / "metrics.json").write_text(json.dumps(metrics, sort_keys=True) + "\n", encoding="utf-8")
    return root


def _xtgk_cohort_campaign_inputs(root: pathlib.Path) -> list[dict]:
    run = root / "_campaign" / _XTGK_XG_RUN
    return [
        {
            "root": str(root / "_campaign"),
            "run_key": _XTGK_XG_RUN,
            "path": rel,
            "sha256": hashlib.sha256((run / rel).read_bytes()).hexdigest(),
        }
        for rel in _XTGK_XG_FILES
    ]


#: The four xT-GK entry points' toy cohort runs: per provider, four `retention_match` games, each with a shot of team 5
#: 1.5 s after every retained team-5 pass, through `build_xtgk_cohort.cohort_unit` (the toy geometric xG model).
_XTGK_ENTRY_GAMES = {"gradientsports": (320, 321, 322, 323), "skillcorner": (330, 331, 332, 333)}
_XTGK_ENTRY_RUNS = {"gradientsports": "toy-cohort-gs", "skillcorner": "toy-cohort-sc"}
_XTGK_COHORT_FILES = ("cohort.parquet", "manifest.json")


def _xtgk_toy_model():
    from silly_kicks.xg import XG_GEOMETRIC_FEATURES, XGModel

    n = len(XG_GEOMETRIC_FEATURES)
    params = {"coef": [0.1] * n, "intercept": -2.0, "mean": [0.0] * n, "scale": [1.0] * n}
    return XGModel("geometric", "logistic", params=params, penalty_rate=0.76)


def _xtgk_entry_match(game: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`retention_match` (30 episodes) plus a team-5 shot 1.5 s after each retained team-5 pass, from a seeded point in
    the attacking third, scored a goal with probability 0.25; ``action_id`` renumbered in time order; the team-5 keeper
    is player ``1000 + game``."""
    actions, frames = retention_match(game, episodes=30)
    rng = np.random.default_rng([11, game])
    shots, rows = [], []
    for t in actions.loc[(actions["team_id"] == 5) & (actions["player_id"] == 10), "time_seconds"]:
        ts = float(t) + 1.5
        sx, sy = float(rng.uniform(72.0, 100.0)), float(rng.uniform(18.0, 50.0))
        shots.append(dict(game_id=game, period_id=1, action_id=0, time_seconds=ts, team_id=5, player_id=10, type_id=11,
                          result_id=int(rng.random() < 0.25), bodypart_id=0, start_x=sx, start_y=sy, end_x=105.0,
                          end_y=34.0))  # fmt: skip
        rows += _retention_frame_rows(game, ts, (sx, sy))
    actions = pd.concat([actions, pd.DataFrame(shots)], ignore_index=True)
    actions = actions.sort_values("time_seconds", kind="stable").reset_index(drop=True)
    actions["action_id"] = np.arange(len(actions), dtype=np.int64)
    frames = pd.concat([frames, pd.DataFrame(rows)], ignore_index=True)
    # each game its own team-5 keeper (1000 + game), so the keeper report has keepers to separate
    keeper = 1000 + game
    actions.loc[(actions["team_id"] == 5) & (actions["player_id"] == 1), "player_id"] = keeper
    frames.loc[(frames["team_id"] == 5) & (frames["player_id"] == 1), "player_id"] = keeper
    return actions, frames


def xtgk_entry_cohort(provider: str) -> pd.DataFrame:
    """The toy cohort of one provider for the four xT-GK entry points (`_XTGK_ENTRY_GAMES`)."""
    from scripts.build_xtgk_cohort import cohort_unit

    parts = []
    for game in _XTGK_ENTRY_GAMES[provider]:
        actions, frames = _xtgk_entry_match(game)
        parts.append(cohort_unit(actions, frames, provider=provider, home_team_id=5, model=_xtgk_toy_model()))
    return pd.concat(parts, ignore_index=True)


def _write_xtgk_cohort_run(root: pathlib.Path, provider: str) -> None:
    """A build_xtgk_cohort run of ``provider`` in the toy bucket ``root/_campaign/<run>/``: ``cohort.parquet`` and
    ``manifest.json`` (the toy xG model's checksums, the shot counts)."""
    import io
    import tempfile

    from scripts.build_xtgk_cohort import shot_counts

    cohort = xtgk_entry_cohort(provider)
    with tempfile.TemporaryDirectory() as d:
        _xtgk_toy_model().save(d)
        sha = {
            f"geometric/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pathlib.Path(d).iterdir())
        }
    manifest = {
        "provider": provider,
        "variant": "geometric",
        "xg_model": {"run_key": _XTGK_XG_RUN, "sha256": sha, "fit_data": None},
        "n_matches": int(cohort["game_id"].nunique()),
        "n_rows": len(cohort),
        "shots": shot_counts(cohort),
        "run_commit": "toy",
        "run_tree_dirty": False,
    }
    run = root / "_campaign" / _XTGK_ENTRY_RUNS[provider]
    run.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    cohort.to_parquet(buf, index=False)
    (run / "cohort.parquet").write_bytes(buf.getvalue())
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _xtgk_entry_toy(*providers: str) -> Callable[[pathlib.Path], pathlib.Path]:
    def build(root: pathlib.Path) -> pathlib.Path:
        for provider in providers:
            _write_xtgk_cohort_run(root, provider)
        return root

    return build


def _xtgk_entry_campaign_inputs(*providers: str) -> Callable[[pathlib.Path], list[dict]]:
    def declare(root: pathlib.Path) -> list[dict]:
        out = []
        for provider in providers:
            run = _XTGK_ENTRY_RUNS[provider]
            for name in _XTGK_COHORT_FILES:
                data = (root / "_campaign" / run / name).read_bytes()
                out.append({"root": str(root / "_campaign"), "run_key": run, "path": name,
                            "sha256": hashlib.sha256(data).hexdigest()})  # fmt: skip
        return out

    return declare


#: The validation toy's two train_xg runs in the toy bucket: the fit (both variants' fixed-parameter models and its
#: metrics) and the independent re-fit (its metrics).
_VALIDATE_XG_RUNS = {"fit": "toy-xg-fit", "reproduction": "toy-xg-repro"}


def _validate_xg_metrics() -> dict:
    """A train_xg metrics.json for the toy of `_xg_toy`: its hold-out (910001 by its release, 910013 by a tracking
    unit; 910014 on the same date), its evaluation matches and, per variant, the reproduction inputs and a skill
    block."""
    skill = {"brier_skill": 0.05, "log_loss_skill": 0.04, "pr_auc_lift": 0.1,
             "bootstrap": {"brier_gain_lb": 0.001, "log_loss_gain_lb": 0.001, "pr_auc_lift_lb": 0.01},
             "by_provider": {"statsbomb": {"brier_skill": 0.05, "log_loss_skill": 0.04}}}  # fmt: skip
    folds = [{"fold": k, "logistic": 0.29, "boosted": 0.30, "geometric": 0.30} for k in range(5)]
    variant = {"n_rows": 200, "n_positive": 19, "independent_goal_count": 19, "positive_rate": 0.095, "pr_auc": 0.3,
               "form": "logistic", "skill": skill, "n_usable_folds": 5}  # fmt: skip
    return {
        "held_out": [
            {"match_id": "910001", "reason": "competition", "units": []},
            {"match_id": "910013", "reason": "tracking", "units": ["gradientsports__9001"]},
        ],
        "evaluation_match_ids": ["910031", "910032"],
        "same_date": [
            {
                "match_id": "910014",
                "match_date": "2021-01-23",
                "sb_open_teams": ["Manchester City WFC", "Chelsea FCW"],
                "units": [{"stem": "gradientsports__9002", "teams": ["Nowhere United", "Elsewhere Town"]}],
            }
        ],
        "tracking_units": sorted(XG_TOY_UNITS),
        "variants": {
            "geometric": {**variant, "form_comparison": None},
            "shot_context": {**variant, "form_comparison": {"form": "logistic", "folds": folds}},
        },
    }


def _validate_xg_toy(root: pathlib.Path) -> pathlib.Path:
    """`validate_xg`'s inputs: the xG trainer's toy (`_xg_toy`: the open-data tree and the staged tracking corpus
    ``toyxgtc``) and two train_xg runs in the toy bucket, declared by `_validate_xg_campaign_inputs`."""
    from silly_kicks.xg import XG_CONTEXT_FEATURES, XG_GEOMETRIC_FEATURES, XGModel

    _xg_toy(root)
    fit = root / "_campaign" / _VALIDATE_XG_RUNS["fit"]
    for variant, feats in (("geometric", XG_GEOMETRIC_FEATURES), ("shot_context", XG_CONTEXT_FEATURES)):
        n = len(feats)
        params = {"coef": [0.1] * n, "intercept": -2.0, "mean": [0.0] * n, "scale": [1.0] * n}
        XGModel(variant, "logistic", params=params, penalty_rate=0.76).save(fit / variant)
    for run in _VALIDATE_XG_RUNS.values():
        (root / "_campaign" / run).mkdir(parents=True, exist_ok=True)
        text = json.dumps(_validate_xg_metrics(), indent=2, sort_keys=True) + "\n"
        (root / "_campaign" / run / "metrics.json").write_text(text, encoding="utf-8")
    return root


def _validate_xg_campaign_inputs(root: pathlib.Path) -> list[dict]:
    out = []
    for role, run in sorted(_VALIDATE_XG_RUNS.items()):
        base = root / "_campaign" / run
        rels = ["metrics.json"]
        if role == "fit":
            rels += [f"{v}/{n}" for v in ("geometric", "shot_context") for n in ("model.json", "SHA256SUMS")]
        for rel in rels:
            out.append({"root": str(root / "_campaign"), "run_key": run, "path": rel,
                        "sha256": hashlib.sha256((base / rel).read_bytes()).hexdigest()})  # fmt: skip
    return out


def _gs_et_raw_toy(root: pathlib.Path) -> pathlib.Path:
    """The committed ET fixture's match as a ``raw_files`` dataset (``toygsraw``, one unit ``gradientsports__10517``):
    the raw Gradient Sports files it was regenerated from (`_gs_et_raw_files`), under their staged names."""
    from scripts.stage_raw_provider import RAW_SUFFIXES  # the staged (pining cache) file names

    files = _gs_et_raw_files()
    named = {f"gradientsports_10517{RAW_SUFFIXES[('gradientsports', role)][0]}": data for role, data in files.items()}
    stage_raw_match(root / "toygsraw", "gradientsports", "10517", named)
    return root


#: The committed raw idsse slice (DFL match J03WMX: events, match information and positions XML).
_IDSSE_RAW_SLICE = pathlib.Path(__file__).resolve().parents[1] / "tests" / "datasets" / "sportec" / "idsse_slice"


def _g1_dump_toy(root: pathlib.Path) -> pathlib.Path:
    """The G1 dump's raw toy (``toyg1raw``), one match per line kind of the dump: the committed raw idsse slice with
    all its files (OK); a second idsse match without its tracking (SKIP); and the raw Gradient Sports files of the
    ET fixture, whose events file is empty, which the loader's GS build refuses (ERROR)."""
    from scripts._raw_build import RAW_SUFFIXES

    raw = root / "toyg1raw"
    events = (_IDSSE_RAW_SLICE / "events.xml").read_bytes()
    info = (_IDSSE_RAW_SLICE / "info.xml").read_bytes()
    positions = (_IDSSE_RAW_SLICE / "positions.xml").read_bytes()
    stage_raw_match(
        raw,
        "idsse",
        "DFL-MAT-J03WMX",
        {
            "idsse_DFL-MAT-J03WMX_events.xml": events,
            "idsse_DFL-MAT-J03WMX_metadata.xml": info,
            "idsse_DFL-MAT-J03WMX_tracking.xml": positions,
        },
    )
    stage_raw_match(
        raw,
        "idsse",
        "DFL-MAT-NOTRACK",
        {"idsse_DFL-MAT-NOTRACK_events.xml": events, "idsse_DFL-MAT-NOTRACK_metadata.xml": info},
    )
    gs = {
        f"gradientsports_10517{RAW_SUFFIXES[('gradientsports', role)][0]}": d for role, d in _gs_et_raw_files().items()
    }
    stage_raw_match(raw, "gradientsports", "10517", gs)
    return root


def _g1_frames(game: int, periods: Sequence[int], *, shift: float = 0.0, rows: int = 6) -> pd.DataFrame:
    """A small frames table of one match for the G1 compare: ``rows`` rows per period; ``shift`` moves x in the
    LAST period only (a change the compare must find there and nowhere else)."""
    parts = []
    for period in periods:
        x = np.arange(rows, dtype=float) + 10.0 * period + (shift if period == periods[-1] else 0.0)
        parts.append(
            pd.DataFrame(
                {"game_id": game, "period_id": period, "frame_id": np.arange(rows), "x": x, "y": x / 2.0 + period}
            )
        )
    return pd.concat(parts, ignore_index=True)


#: The G1 compare's toy matches: ``file -> (base frames, tree frames)``; None = the dump of that side has no such
#: match. One of each outcome: a no-op, a value change in one period, a shape change, a no-op with period 5 (PSO),
#: a match only in the base dump and a match only in the tree dump.
def _g1_compare_matches() -> dict[str, tuple[pd.DataFrame | None, pd.DataFrame | None]]:
    return {
        "gradientsports_10501.parquet": (_g1_frames(10501, (1, 2)), _g1_frames(10501, (1, 2))),
        "gradientsports_10502.parquet": (_g1_frames(10502, (1, 2, 3)), _g1_frames(10502, (1, 2, 3), shift=0.25)),
        "gradientsports_10503.parquet": (_g1_frames(10503, (1, 2)), _g1_frames(10503, (1, 2), rows=7)),
        "gradientsports_10504.parquet": (_g1_frames(10504, (1, 2, 5)), _g1_frames(10504, (1, 2, 5))),
        "idsse_DFL-MAT-0001.parquet": (_g1_frames(1, (1, 2)), None),
        "idsse_DFL-MAT-0002.parquet": (None, _g1_frames(2, (1, 2))),
    }


def _g1_compare_toy(root: pathlib.Path) -> pathlib.Path:
    """The G1 compare's toy: two dump runs as campaign artifacts (``_campaign/g1base`` and ``_campaign/g1tree``:
    each match's frames file and the run's ``dump.json`` index, in the dump pipeline's form), and the same frames
    as the two folders that the old main read (``g1_old/base``, ``g1_old/tree``)."""
    indexes: dict[str, list[dict]] = {"base": [], "tree": []}
    for name, pair in sorted(_g1_compare_matches().items()):
        for side, frames in zip(("base", "tree"), pair, strict=True):
            if frames is None:
                continue
            unit = name.removesuffix(".parquet")
            store_path = f"dump/frames/{unit}.parquet"
            dest = root / "_campaign" / f"g1{side}" / store_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            frames.to_parquet(dest, index=False)
            data = dest.read_bytes()
            old = root / "g1_old" / side / name
            old.parent.mkdir(parents=True, exist_ok=True)
            old.write_bytes(data)
            indexes[side].append(
                {
                    "unit": unit,
                    "file": name,
                    "store_path": store_path,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "rows": len(frames),
                    "periods": sorted(int(v) for v in frames["period_id"].unique()),
                }
            )
    for side, matches in indexes.items():
        index = root / "_campaign" / f"g1{side}" / "dump.json"
        index.write_text(json.dumps({"matches": matches}, indent=2) + "\n", encoding="utf-8", newline="\n")
    return root


def _g1_compare_campaign_inputs(root: pathlib.Path) -> list[dict]:
    """The base dump's index first, then the tree dump's (the compare reads them in that order)."""
    return [
        {
            "root": str(root / "_campaign"),
            "run_key": f"g1{side}",
            "path": "dump.json",
            "sha256": hashlib.sha256((root / "_campaign" / f"g1{side}" / "dump.json").read_bytes()).hexdigest(),
        }
        for side in ("base", "tree")
    ]


#: The integrity gate's toy run: a fresh re-fit whose metrics.json is the committed xShot default one.
TAI_TOY_RUN = "toytai-1111111-xshot_occurrence-public"
_TAI_SHIPPED = "silly_kicks/tracking/_xshot_weights/default/metrics.json"


def _artifact_integrity_toy(root: pathlib.Path) -> pathlib.Path:
    """The fresh re-fit's ``metrics.json`` (a copy of the committed xShot default one, so it reproduces) in its
    run's output folder (``_campaign/<run>/assemble/g1/_output.files/``), and in ``fresh/`` where the 6eee84ce CLI
    reads it (the golden run)."""
    src = pathlib.Path(__file__).resolve().parents[1] / _TAI_SHIPPED
    for d in (root / "_campaign" / TAI_TOY_RUN / "assemble" / "g1" / "_output.files", root / "fresh"):
        d.mkdir(parents=True, exist_ok=True)
        (d / "metrics.json").write_bytes(src.read_bytes())
    return root


def _artifact_integrity_campaign_inputs(root: pathlib.Path) -> list[dict]:
    path = "assemble/g1/_output.files/metrics.json"
    data = (root / "_campaign" / TAI_TOY_RUN / path).read_bytes()
    return [
        {
            "root": str(root / "_campaign"),
            "run_key": TAI_TOY_RUN,
            "path": path,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    ]


def _no_data_toy(root: pathlib.Path) -> pathlib.Path:
    """An empty data root: the entry point reads only committed files of the checkout (and a named commit's tree)."""
    return root


#: The ghost-GK full-artifact toy (owner ruling 25): its training rows and its trees.
GHOST_FULL_TOY_ROWS = 160
GHOST_FULL_TOY_TREES = 12


def _ghost_full_toy(root: pathlib.Path) -> pathlib.Path:
    """A FULL ghost-GK artifact as the private dataset ``toyghost`` (the five Stage-B probes): a small model fit on
    closed-form features (no random stream), saved, with the three per-sample training arrays written into its npz
    as the legacy ``ghost_gk_v1`` holds them (``save`` writes parameters only) and ``SHA256SUMS`` re-hashed; its
    ``_feature_cache/features.parquet`` is the training features, so every cached query is a seen one."""
    from silly_kicks.tracking._ghost_gk import GHOST_GK_FEATURE_NAMES, GhostGkModel

    n = GHOST_FULL_TOY_ROWS
    i = np.arange(n)
    # distinct rows (the per-row offset): a repeated row would be every query's twin, and a leave-self-out empty
    feats = pd.DataFrame({c: ((i * (k + 5)) % 41) / 4.1 + k + i * 1e-3 for k, c in enumerate(GHOST_GK_FEATURE_NAMES)})
    labels = pd.DataFrame({"gk_x": 2.0 + (i % 9) * 0.7, "gk_y": -4.0 + (i % 13) * 0.6})
    model = GhostGkModel(n_estimators=GHOST_FULL_TOY_TREES, max_depth=3).fit(feats, labels)
    art = root / "toyghost"
    model.save(art)
    npz = art / "rfcde_weights.npz"
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    arrays.update(
        training_leaves=model._training_leaves, training_gk_x=model._training_gk_x, training_gk_y=model._training_gk_y
    )
    np.savez_compressed(npz, **arrays)
    sums = []
    for name in ("rfcde_weights.npz", "metadata.json"):  # as `GhostGkModel.save` writes them (json LF-normalised)
        raw = (art / name).read_bytes()
        if name.endswith(".json"):
            raw = raw.replace(b"\r\n", b"\n")
        sums.append(f"{hashlib.sha256(raw).hexdigest()}  {name}\n")
    (art / "SHA256SUMS").write_text("".join(sums), encoding="utf-8", newline="\n")
    (art / "_feature_cache").mkdir()
    feats.to_parquet(art / "_feature_cache" / "features.parquet", index=False)
    return root


#: The head-to-head toy's trainer run (owner ruling 24): an xShot public run whose fresh bundle is the committed one.
H2H_TOY_RUN = "toyh2h-1111111-xshot_occurrence-public"
H2H_TOY_TRAINER = ("xshot_occurrence", "default")


def headtohead_toy_rows(n: int = 240) -> pd.DataFrame:
    """The extract rows of the head-to-head toy: xShot's faithful feature columns, ``_y`` and ``_group``, in closed
    form (no random stream, so every machine builds the same bytes); both classes, ten groups."""
    from scripts.train_xshot_occurrence import _feature_names

    i = np.arange(n)
    rows = pd.DataFrame({name: ((i * (k + 3)) % 97) / 9.7 for k, name in enumerate(_feature_names("faithful"))})
    rows["_y"] = (i % 7 == 0).astype(int)
    rows["_group"] = (i // 24).astype(str)
    return rows


def _headtohead_toy(root: pathlib.Path) -> pathlib.Path:
    """The trainer run the head-to-head reads (``_campaign/<run>/``): its fresh bundle (a copy of the committed xShot
    default bundle) under ``assemble/g1/_output.files/``, and its extract rows with the extract's ``_inputs.json``
    (main's detection_off) under ``extract/g0/``. ``fresh/`` and ``rows.parquet`` are the same files as the CLI main of
    6eee84ce reads them (the golden run). The toy reads the manifest itself: that golden run swaps in the 6eee84ce
    module, which has neither `committed_bundle` nor `write_eval_rows`."""
    import shutil

    from scripts.hf_jobs import manifest as mf
    from silly_kicks.tracking._provider_visibility import MAIN_DETECTION_OFF

    job, variant = H2H_TOY_TRAINER
    wheel = next(
        a
        for a in mf.load().artifacts.values()
        if (a.job, a.variant, a.tier, a.kind) == (job, variant, "public", "wheel")
    )
    run = root / "_campaign" / H2H_TOY_RUN
    bundle, fresh = run / "assemble" / "g1" / "_output.files", root / "fresh"
    for d in (bundle, fresh, run / "extract" / "g0"):
        d.mkdir(parents=True, exist_ok=True)
    for f in sorted((pathlib.Path(__file__).resolve().parents[1] / wheel.path).iterdir()):
        if f.is_file():
            shutil.copyfile(f, bundle / f.name)
            shutil.copyfile(f, fresh / f.name)
    rows = headtohead_toy_rows()
    rows.to_parquet(run / "extract" / "g0" / "_output.parquet", index=False)
    inputs = {"params": {"detection_off": ",".join(sorted(MAIN_DETECTION_OFF["xshot_occurrence"]))}}
    (run / "extract" / "g0" / "_inputs.json").write_text(json.dumps(inputs, sort_keys=True), encoding="utf-8")
    rows.to_parquet(root / "rows.parquet", index=False)  # the 6eee84ce CLI reads the rows; it checks no set
    return root


def _headtohead_campaign_inputs(root: pathlib.Path) -> list[dict]:
    """Every file of the toy's trainer run, declared with its sha256 (as `headtohead-jobs` declares them)."""
    run = root / "_campaign" / H2H_TOY_RUN
    return [
        {
            "root": str(root / "_campaign"),
            "run_key": H2H_TOY_RUN,
            "path": f.relative_to(run).as_posix(),
            "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
        }
        for f in sorted(run.rglob("*"))
        if f.is_file()
    ]


_RQ_SCORES_RUN = "rqps"


def pass_scores_toy_rows(n: int = 360) -> pd.DataFrame:
    """A per-pass score table in `build_rq_pass_scores`'s output form, for its two consumers: ``n`` passes of four
    matches. Closed-form values (no random stream, so every machine builds the same bytes): ``u`` drives the
    outcome, so control rises and lane screening falls with completion, and ``v`` blurs each score, so no metric is
    0 or 1. Both outcome classes, passes and crosses, and de-leaked failed passes are present."""
    i = np.arange(n)
    u = ((i * 37) % 101) / 100.0
    v = ((i * 53 + 11) % 97) / 96.0
    w = ((i * 29 + 5) % 89) / 88.0
    completed = (u + 0.35 * v) > 0.45
    p_blocked_mean = np.clip(0.85 - 0.6 * u + 0.5 * (w - 0.5), 0.01, 0.99)
    p_blocked_center = np.clip(p_blocked_mean + 0.2 * (v - 0.5), 0.01, 0.99)
    p_blocked_max = np.clip(np.maximum(p_blocked_mean, p_blocked_center) + 0.05, 0.01, 0.99)
    received = {
        "center": np.clip(0.25 + 0.5 * u + 0.3 * (v - 0.5), 0.01, 0.99),
        "left": np.clip(0.25 + 0.5 * u + 0.3 * (w - 0.5), 0.01, 0.99),
        "right": np.clip(0.3 + 0.4 * u, 0.01, 0.99),
    }
    n_blocked = (
        (p_blocked_center > received["center"]).astype(int)
        + (p_blocked_mean > received["left"]).astype(int)
        + (p_blocked_max > received["right"]).astype(int)
    )
    return pd.DataFrame(
        {
            "game_id": 10501 + i % 4,
            "action_id": i,
            "is_completed": completed,
            "is_fail": ~completed,
            "is_cross": i % 9 == 0,
            "is_blocked_majority": n_blocked >= 2,
            "n_blocked": n_blocked,
            "p_blocked_center": p_blocked_center,
            "p_blocked_mean": p_blocked_mean,
            "p_blocked_max": p_blocked_max,
            "p_received_center": received["center"],
            "p_received_left": received["left"],
            "p_received_right": received["right"],
            "control": np.clip(0.05 + 0.6 * u + 0.5 * (w - 0.5), 0.0, 1.0),
            "target_source": np.where(~completed & (i % 2 == 0), "intended_receiver", "end_xy"),
        }
    )


def _pass_scores_toy(root: pathlib.Path) -> pathlib.Path:
    """The toy of the two pass-scores consumers: one `build_rq_pass_scores` run as campaign artifacts
    (``_campaign/rqps/pass_scores.parquet`` and its ``manifest.json``, a clean run). The manifest sits beside the
    table, which is also where each consumer's folder-reading main looked for it."""
    folder = root / "_campaign" / _RQ_SCORES_RUN
    folder.mkdir(parents=True, exist_ok=True)
    rows = pass_scores_toy_rows()
    rows.to_parquet(folder / "pass_scores.parquet", index=False)
    manifest = {
        "schema": "rq-scores-toy",
        "n_matches": int(rows["game_id"].nunique()),
        "n_passes": len(rows),
        "n_completed": int(rows["is_completed"].sum()),
        "run_commit": "0" * 40,
        "run_tree_dirty": False,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return root


def _pass_scores_campaign_inputs(root: pathlib.Path) -> list[dict]:
    """The run's table, then its manifest."""
    return [
        {
            "root": str(root / "_campaign"),
            "run_key": _RQ_SCORES_RUN,
            "path": name,
            "sha256": hashlib.sha256((root / "_campaign" / _RQ_SCORES_RUN / name).read_bytes()).hexdigest(),
        }
        for name in ("pass_scores.parquet", "manifest.json")
    ]


#: The velocity audit's toy test tree: one file of each class the audit separates (``{relative path: source}``).
_VELOCITY_AUDIT_TREE = {
    # declares velocity, supplies no vector, calls a consumer that refuses that shape: surfaced
    "tests/test_claims_reaches_refusing.py": (
        "import pandas as pd\n"
        "from silly_kicks.tracking import add_pitch_control\n\n\n"
        "def test_case():\n"
        '    frames = pd.DataFrame([dict(speed=0.0, speed_source="native")])\n'
        "    add_pitch_control(pd.DataFrame(), frames)\n"
    ),
    # declares velocity and supplies the vector: a claim, not a candidate
    "tests/test_claims_with_velocity.py": (
        "import pandas as pd\n"
        "from silly_kicks.tracking import add_pitch_control\n\n\n"
        "def test_case():\n"
        '    frames = pd.DataFrame([dict(speed=4.27, vx=4.0, vy=1.5, speed_source="native")])\n'
        "    add_pitch_control(pd.DataFrame(), frames)\n"
    ),
    # declares velocity, supplies no vector, calls no consumer: cleared
    "tests/unit/test_claims_calls_nothing.py": (
        "import pandas as pd\n\n\n"
        "def test_case():\n"
        '    assert len(pd.DataFrame([dict(speed=1.0, speed_source="derived")])) == 1\n'
    ),
    # names the column, claims nothing
    "tests/unit/test_references_only.py": 'ROW = dict(speed=float("nan"), speed_source="unavailable")\n',
    # never names the column
    "tests/unit/test_no_mention.py": "def test_case():\n    assert True\n",
}


def velocity_audit_tree(root: pathlib.Path) -> pathlib.Path:
    """Write the velocity audit's toy test tree under ``root`` and return its parent (``<root>/audit_tree``, which
    holds ``tests/``)."""
    base = pathlib.Path(root) / "audit_tree"
    for rel, source in _VELOCITY_AUDIT_TREE.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8", newline="\n")
    return base


def _velocity_audit_toy(root: pathlib.Path) -> pathlib.Path:
    velocity_audit_tree(root)
    return root


_TF60_ARM_RUN = "tf60arm"
_TF60_ARM_FILES = ("layer3_arm_values.parquet", "layer3_arm_values_manifest.json")


def tf60_arm_toy_rows(n: int = 300) -> pd.DataFrame:
    """An arm-values table in `build_tf60_layer3_arm_values`'s output form, for the construct-validity anchor:
    ``n`` rows of ten keepers. Closed-form values (no random stream). The two named keepers (keys 32 and 4602)
    sit below every other keeper on the keeper arm; the outfield arm falls as numerical superiority rises, and a
    few superiority values are missing."""
    i = np.arange(n)
    k = i % 10
    keys = np.array(["32", "4602", *(f"k{j:02d}" for j in range(3, 11))])
    base = np.where(k == 0, -0.006, np.where(k == 1, -0.005, -0.003 + 0.0003 * k))
    gk_threat = base + 0.0005 * ((((i // 10) * 7) % 11) - 5) / 5.0
    sup = (i * 7) % 5 - 2
    threat = -0.002 * sup + 0.003 * (((i * 13) % 17) - 8) / 8.0
    rows = pd.DataFrame(
        {
            "game_id": (10501 + i % 3).astype(str),
            "period_id": 1 + i % 2,
            "team_id": np.where(k % 2 == 0, "t1", "t2"),
            "action_id": i,
            "keeper_key": keys[k],
            "rd_num_superiority": pd.array(sup, dtype="Int64"),
            "rd_compactness_x": 20.0 + 5.0 * (((i * 11) % 19) / 18.0) + 1.5 * sup,
            "rd_outfield_deter_threat": threat,
            "rd_outfield_deter_space": 0.5 * threat + 0.001 * (((i * 5) % 7) - 3),
            "rd_gk_deter_threat": gk_threat,
            "rd_gk_deter_space": 0.4 * gk_threat,
            "rd_outfield_source": "ghost",
            "rd_gk_source": "ghost",
        }
    )
    rows.loc[i % 97 == 0, "rd_num_superiority"] = pd.NA
    return rows


def _tf60_arm_toy(root: pathlib.Path) -> pathlib.Path:
    """The anchor's toy: one `build_tf60_layer3_arm_values` run as campaign artifacts
    (``_campaign/tf60arm/layer3_arm_values.parquet`` and its manifest, a clean run of one partition)."""
    folder = root / "_campaign" / _TF60_ARM_RUN
    folder.mkdir(parents=True, exist_ok=True)
    rows = tf60_arm_toy_rows()
    rows.to_parquet(folder / _TF60_ARM_FILES[0], index=False)
    manifest = {"n_matches": 3, "n_partitions": 1, "run_commit": "0" * 40, "run_tree_dirty": False}
    (folder / _TF60_ARM_FILES[1]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return root


def _tf60_arm_campaign_inputs(root: pathlib.Path) -> list[dict]:
    """The run's table, then its manifest."""
    return [
        {
            "root": str(root / "_campaign"),
            "run_key": _TF60_ARM_RUN,
            "path": name,
            "sha256": hashlib.sha256((root / "_campaign" / _TF60_ARM_RUN / name).read_bytes()).hexdigest(),
        }
        for name in _TF60_ARM_FILES
    ]


_TF60_ANCHOR = "docs.research.tf60_layer3_construct_validity.harness.construct_validity_anchor"


def _box_delta_match(game: int, *, behind_line: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One match of the box-constant measurement's toy: four ghost scenes and one cross. With ``behind_line`` the
    away attacker ``a10`` stands one metre behind the home goal line, inside the penalty-area band, in two of the
    scenes: the point the measurement exists to count."""
    from silly_kicks.spadl import config as spadlconfig

    frames = pd.concat(
        [ghost_gk_frames(frame_id=k, timestamp=float(k), game_id=str(game)) for k in (1, 2, 3, 4)],
        ignore_index=True,
    )
    if behind_line:
        frames.loc[(frames["player_id"] == "a10") & frames["frame_id"].isin([1, 2]), ["x", "y"]] = [-1.0, 34.0]
    actions = pd.DataFrame(
        {
            "game_id": [str(game)],
            "period_id": [1],
            "team_id": [2],
            "time_seconds": [1.0],
            "type_id": [spadlconfig.actiontype_id["cross"]],
            "result_id": [spadlconfig.result_id["success"]],
        }
    )
    return frames, actions


def _box_delta_toy(root: pathlib.Path) -> pathlib.Path:
    """The box-constant measurement's toy (``toybcd``): three Gradient Sports matches. 201 and 202 are ghost scenes
    (only 201 has a point behind the goal line); 203 is a game of cross scenes, so the cross leg has examples, with
    an attacker behind the goal line in its first two frames."""
    kind = PROVIDER_ID_KIND["gradientsports"]
    for game, behind in ((201, True), (202, False)):
        frames, actions = _box_delta_match(game, behind_line=behind)
        stage_match(
            root / "toybcd", "gradientsports", str(game), staged_frames(frames, kind), staged_actions(actions, kind),
            staged_home(1, kind),
        )  # fmt: skip
    frames, actions = xcross_game(203, episodes=3, provider="gradientsports")
    frames.loc[(frames["player_id"] == 22) & frames["frame_id"].isin([0, 1]), ["x", "y"]] = [-1.0, 34.0]
    stage_match(
        root / "toybcd", "gradientsports", "203", staged_frames(frames, kind), staged_actions(actions, kind),
        staged_home(1, kind),
    )  # fmt: skip
    return root


def tf60_predval_match(game: int, shift: float = 0.0, cycles: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One match of the predictive-validity toy: ``(actions, arm rows)``. Each cycle is a committed-forward
    possession of team 1 (three passes; two of its actions carry arm samples), a live-ball turnover, and a counter
    of team 2 that starts two seconds later (a pass; in every fourth cycle also a shot). Closed-form values: the
    counter goes further when the outfield arm is less deterrent, so that arm predicts the counter danger; the
    keeper arm does not. The next cycle starts after a stoppage-length gap. The xT lattice rows (period 3) make
    the corpus fit a usable surface."""
    from silly_kicks.spadl import config as spadlconfig

    pass_id, shot_id = spadlconfig.actiontypes.index("pass"), spadlconfig.actiontypes.index("shot")
    rows: list[dict] = []
    arm: list[dict] = []

    def add(period, t, team, player, type_id, result, x0, y0, x1, y1):
        rows.append(
            {
                "game_id": game,
                "period_id": period,
                "action_id": len(rows),
                "team_id": team,
                "player_id": player,
                "type_id": type_id,
                "type_name": "shot" if type_id == shot_id else "pass",
                "result_id": result,
                "start_x": x0,
                "start_y": y0,
                "end_x": x1,
                "end_y": y1,
                "time_seconds": t,
            }
        )
        return len(rows) - 1

    for c in range(cycles):
        period = 1 if c < cycles // 2 else 2
        t0 = 30.0 * (c % (cycles // 2))
        depth = 55.0 + ((c * 7) % 11) * 3.0 + shift  # how far team 1 commits forward
        danger = ((c * 5) % 9) / 8.0  # how far the counter of team 2 goes
        step = 2.0 + 0.5 * (c % 3)  # the possession length varies (a constant control is collinear)
        own = [
            add(period, t0 + step * k, 1, 10 + k, pass_id, 1 if k < 2 else 0, depth - 20.0 + 10.0 * k,
                34.0 + 4.0 * ((c + k) % 3 - 1), depth - 10.0 + 10.0 * k, 34.0)
            for k in range(3)
        ]  # fmt: skip
        start = 105.0 - (depth + 10.0)  # the turnover point, seen by team 2
        reach = 50.0 + 45.0 * danger  # the counter's reach depends on the planted danger only
        lost = t0 + 2.0 * step  # the time of team 1's last action
        add(period, lost + 2.0, 2, 20, pass_id, 1, start, 34.0, reach, 34.0)
        if danger >= 0.75:  # the most dangerous counters end in a shot (a goal at the top value)
            add(period, lost + 4.0, 2, 21, shot_id, 1 if danger == 1.0 else 0, reach, 34.0, 105.0, 34.0)
        outfield = -0.004 + 0.003 * danger + 0.0005 * (((c * 3) % 5) - 2) / 2.0
        keeper = -0.002 + 0.001 * (((c * 11) % 7) / 6.0)
        for aid in own[:2]:
            arm.append(
                {
                    "game_id": str(game),
                    "period_id": period,
                    "team_id": "1",
                    "action_id": aid,
                    "keeper_key": "k1",
                    "rd_num_superiority": c % 3 - 1,
                    "rd_compactness_x": 20.0 + c % 5,
                    "rd_outfield_deter_threat": outfield,
                    "rd_outfield_deter_space": 0.5 * outfield,
                    "rd_gk_deter_threat": keeper,
                    "rd_gk_deter_space": 0.5 * keeper,
                    "rd_outfield_source": "ghost",
                    "rd_gk_source": "ghost",
                }
            )
    own_actions = pd.DataFrame(rows).astype({"team_id": "Int64", "player_id": "Int64"})
    lattice = xt_lattice_actions(game, len(rows), team_id=1, player_id=10, period_id=3)
    return pd.concat([own_actions, lattice], ignore_index=True), pd.DataFrame(arm).astype(
        {"rd_num_superiority": "Int64"}
    )


_TF60_PREDVAL = "docs.research.tf60_layer3_construct_validity.harness.predictive_validity"
_TF60_PREDVAL_RUN = "tf60armpv"


def _tf60_predval_toy(root: pathlib.Path) -> pathlib.Path:
    """The predictive-validity toy: a staged tracking corpus ``toypv`` (two Gradient Sports matches; only their
    actions are read), its actions as the events corpus ``toypv_ev`` (the xT fit), and the arm-values run of those
    matches as campaign artifacts (``_campaign/tf60armpv``)."""
    arms = []
    for game, shift in ((301, 0.0), (302, 4.0)):
        actions, arm = tf60_predval_match(game, shift)
        frames = ghost_gk_frames(frame_id=1, timestamp=1.0, game_id=str(game))
        kind = PROVIDER_ID_KIND["gradientsports"]
        stage_match(
            root / "toypv", "gradientsports", str(game), staged_frames(frames, kind), staged_actions(actions, kind),
            staged_home(1, kind),
        )  # fmt: skip
        arms.append(arm)
    _events_corpus_from(root / "toypv", root / "toypv_ev")
    folder = root / "_campaign" / _TF60_PREDVAL_RUN
    folder.mkdir(parents=True, exist_ok=True)
    pd.concat(arms, ignore_index=True).to_parquet(folder / _TF60_ARM_FILES[0], index=False)
    manifest = {"n_matches": 2, "n_partitions": 1, "run_commit": "0" * 40, "run_tree_dirty": False}
    (folder / _TF60_ARM_FILES[1]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return root


def _tf60_predval_campaign_inputs(root: pathlib.Path) -> list[dict]:
    return [
        {
            "root": str(root / "_campaign"),
            "run_key": _TF60_PREDVAL_RUN,
            "path": name,
            "sha256": hashlib.sha256((root / "_campaign" / _TF60_PREDVAL_RUN / name).read_bytes()).hexdigest(),
        }
        for name in _TF60_ARM_FILES
    ]


def _corner_toy(root: pathlib.Path) -> pathlib.Path:
    build_corner_corpus(root / "toycorners")
    return root


#: How many copies of its frames the scaffold toy's first game carries: once a scaffolded module's extract
#: does real per-frame work, that unit is the slow one, so its parity test can assert out-of-order completion.
_SCAFFOLD_HEAVY_COPIES = 120


def scaffold_flat_toy(dataset: str) -> Callable[[pathlib.Path], pathlib.Path]:
    """The toy builder a scaffolded pipeline registers (`python -m scripts.hf_jobs scaffold`): ONE flat
    dataset ``dataset`` of 4 SkillCorner games under the data root; the first game is HEAVY -- its frames
    replicated ``_SCAFFOLD_HEAVY_COPIES`` times along ``frame_id`` (vectorized, so the build stays cheap), for
    the module's later out-of-order non-vacuity. Returns the data root."""

    def build(root: pathlib.Path) -> pathlib.Path:
        root.mkdir(parents=True, exist_ok=True)
        base = build_flat_corpus(root / dataset, n_games=4, providers=["skillcorner"])
        first = sorted((base / "shards").glob("*/*.parquet"))[0]
        frames = read_parquet_file(first)
        span = int(frames["frame_id"].max()) + 1
        copies = [frames.assign(frame_id=frames["frame_id"] + k * span) for k in range(_SCAFFOLD_HEAVY_COPIES)]
        pd.concat(copies, ignore_index=True).to_parquet(first, index=False)
        return root

    return build


#: The corpus label of the coordination toy (`toycoord`): the launcher computes it from the staged units
#: (`arm_policy.corpus_label`, owner ruling 74); `tests/scripts/test_coordination_corpus_visibility.py` checks it.
_TOYCOORD_LABEL = ("--corpus-visibility", "sc_extended")

#: Module -> the CLI arguments its toy `--run-all` needs (Tasks 10-16 add one entry each).
TOY_PARAMS: dict[str, tuple[str, ...]] = {
    "scripts.train_win_probability": ("--competition-id", "43", "--season-id", "106"),
    "scripts.train_match_outcome_dependence": (),  # every release the served toy manifest lists
    "scripts.train_pass_completion": ("--competition-id", "43", "--season-id", "106"),
    "scripts.train_xsuccess": ("--competition-id", "43", "--season-id", "106"),
    "scripts.train_receiver_model": (
        "--dataset",
        "toyrecv",
        "--provider",
        "statsbomb",
        "--feature-set",
        "public",
        "--min-passes",
        "1",
        "--corpus-visibility",
        "restricted",
        "--corpus-n-matches",
        "4",
    ),
    "scripts.train_ghost_outfield": (
        "--dataset",
        "toyof",
        "--variant",
        "default",
        "--n-estimators",
        "10",
        "--max-depth",
        "3",
        "--cv-folds",
        "4",
    ),
    "scripts.train_ghost_gk": (
        "--dataset",
        "toygk",
        "--variant",
        "default",
        "--n-estimators",
        "10",
        "--max-depth",
        "3",
        "--cv-folds",
        "4",
        "--perm-importance-sample",
        "200",
    ),
    "scripts.train_xshot_occurrence": (
        "--dataset",
        "toyxs",
        "--arms-json",
        _xshot_arms_payload(XSHOT_TOY_PROVIDERS, paired=True),
        "--n-trials",
        "4",
    ),
    "scripts.train_xcross_attempt": (
        "--dataset",
        "toyxc",
        "--probe-dataset",
        "toyxcprobe",
        "--arms-json",
        _xshot_arms_payload(XSHOT_TOY_PROVIDERS, paired=True),
        "--n-trials",
        "4",
    ),
    # two fit matches (the lowest ids; one has goals), three scored (the heavy one first)
    "scripts.build_territory_ranking_census": (
        "--competition-id",
        "43",
        "--season-id",
        "106",
        "--fit-fraction",
        "0.4",
    ),
    "scripts.build_cross_definition": ("--dataset", "toyxc"),
    "scripts.validate_shape_graph_roles": ("--max-matches", "4", "--n-draws", "200"),
    "scripts.build_corner_routines": ("--dataset", "toycorners"),
    "scripts.validate_corners": ("--dataset", "toycorners"),  # the bundled corner models
    "scripts.train_xg": ("--probe-dataset", "toyxgtc"),  # --dataset sb_open: the served toy tree
    "scripts.validate_xg": (
        "--probe-dataset",
        "toyxgtc",
        "--fit-run",
        "toy-xg-fit",
        "--reproduction-run",
        "toy-xg-repro",
    ),
    "scripts.build_xtgk_cohort": ("--dataset", "toyxtgkc", "--provider", "gradientsports"),
    # the four xT-GK entry points: no dataset; each reads its declared toy cohort run(s)
    "scripts.validate_xtgk_v2": (),
    "scripts.xtgk_v2_kappa_sweep": (),
    "scripts.xtgk_v2_keeper_discrimination": (),
    "scripts.validate_xtgk_possession_value": (),
    # --- scaffold: toys above ---
    "scripts.derive_opengoal_range": ("--dataset", "toytc", "--providers", "gradientsports"),
    "scripts.tune_structural_pass_sigma": ("--dataset", "toytc", "--n-matches", "3"),
    "scripts.build_rq_pass_scores": ("--dataset", "toytc", "--min-passes", "1", "--min-completed", "1"),
    "scripts.run_signoff_power": ("--dataset", "toyidsse", "--providers", "idsse"),
    "scripts.build_layer2_spells": ("--dataset", "toyidsse", "--providers", "idsse"),
    "scripts.measure_ball_contact_validation": ("--dataset", "toyidsse", "--providers", "idsse"),
    "scripts.validate_xs_probe": ("--dataset", "toytc", "--variant", "both"),
    "scripts.validate_xshot_causal": ("--dataset", "toyidsse", "--providers", "idsse"),
    "scripts.validate_xcross_causal": ("--dataset", "toyidsse", "--providers", "idsse"),
    "scripts.build_gkdv_arm_values": ("--dataset", "toytc", "--providers", "gradientsports"),
    "scripts.build_tf60_layer3_arm_values": (
        "--dataset",
        "toyidsse",
        "--probe-dataset",
        "toyidsse_ev",
        "--providers",
        "idsse",
    ),
    "scripts.build_tf19_instrument_responsiveness": ("--dataset", "toyidsse", "--providers", "idsse"),
    "scripts.train_gk_retention": ("--dataset", "toyretention", "--provider", "gradientsports"),
    "scripts.measure_cover_shadow_argmax_agreement": (
        "--dataset",
        "toyidsse",
        "--probe-dataset",
        "toyidsse_ev",
        "--provider",
        "idsse",
        "--max-matches",
        "1",
    ),
    "scripts.measure_gs_shot_distribution": ("--dataset", "toyev", "--providers", "gradientsports"),
    "scripts.measure_rc4_orientation": ("--dataset", "toyrc4", "--label", "postfix"),
    "scripts._pass_completion_pining": ("--dataset", "toyev", "--providers", "gradientsports"),
    "scripts.validate_sb360_licensed_corpus": ("--dataset", "toysb"),
    "scripts.validate_territorial_defense": ("--dataset", "toytd"),
    "scripts.build_skillcorner_s1_event_validity": ("--dataset", "toys1raw", "--probe-dataset", "toys1"),
    "scripts.validate_receiver_widening": (),  # no dataset: its input is the declared campaign artifact
    "scripts._tf23b_g1_dump": ("--dataset", "toyg1raw"),
    # owner ruling 17: the idsse matches of the G1 raw toy (the committed raw slice, and a match without tracking)
    "scripts.measure_f1b_feature_delta": ("--dataset", "toyg1raw"),
    "scripts._tf23b_g1_compare": (),  # no dataset: its inputs are the two declared dump indexes
    # the coordination drivers: the corpus label the launcher computes from the staged units (owner ruling 74); the
    # toy corpus holds licensed SkillCorner matches, so `sc_extended`
    "scripts.derive_coordination_params": ("--dataset", "toycoord", *_TOYCOORD_LABEL),
    "scripts.calibrate_coordination": ("--dataset", "toycoord", *_TOYCOORD_LABEL),
    # SkillCorner + IDSSE: the golden's current main fails on a Gradient Sports stoppage unit (owner ruling 31)
    "scripts.validate_team_coordination": (
        "--dataset",
        "toycoord",
        "--in-package-params",
        "--providers",
        "skillcorner,idsse",
        *_TOYCOORD_LABEL,
    ),
    "scripts.validate_coordination_numerics": ("--dataset", "toycoord", "--in-package-params", *_TOYCOORD_LABEL),
    # the reference leg reads $SK_DAS_REFERENCE_PYTHON (the job image's /opt/das-ref)
    "scripts.validate_das_native_parity": ("--dataset", "toydas"),
    "scripts.validate_shot_goalmouth_sb": ("--dataset", "toygm", "--matches", "all"),
    # the native leg (the reconstruction legs: their own test; their datasets named so the run identifies them)
    "scripts.validate_gk_decision": ("--dataset", "toygdraw", "--probe-dataset", "toygdtc", "--pool-dataset", "toysb"),
    "docs.research.gk-observability.gk_observability_multi": ("--dataset", "toyscopen"),
    "docs.research.gk-observability.outfield_detection_probe": ("--dataset", "toyscopen"),
    # the Wyscout leg (the Pappalardo snapshot); the StatsBomb leg is tested on the toy's open-data tree
    "scripts.validate_team_kpi_reliability": ("--provider", "wyscout", "--dataset", "toywys"),
    "scripts.probe_tracking_baselines": ("--dataset", "toytpb"),
    "scripts.measure_platform_probe": (),  # no data: it measures the bundled contracts on this platform
    # no dataset: the committed slim fixtures and the tree of ADR-051 PR 5's parent (6e3a132~1)
    "scripts.measure_covariate_invariance": ("--baseline-commit", "ebc5dabec26a6e7c2bdbd39de0cc860524b90d9b"),
    "scripts.check_stage1_argmax": (
        "--dataset",
        "toyctd",
        "--k-neighbours",
        "2",
        "--objective-matches-per-provider",
        "3",
    ),
    "scripts.calibrate_tracking_defaults": (
        "--dataset",
        "toyctd",
        "--probe-dataset",
        "toyctdev",
        "--stage",
        "1",
        "--providers",
        "skillcorner",
        "--n-trials",
        "2",
    ),
    "scripts.calibrate_xt_bandwidth": ("--dataset", "toyxtb", "--n-trials", "3"),
    # no dataset: the fresh re-fit's metrics.json is its one campaign input; the shipped one is a checkout file
    "scripts.validate_trained_artifact_integrity": (
        "--family",
        "xshot_occurrence",
        "--shipped",
        _TAI_SHIPPED,
        "--n-events",
        "21",
        "--fps",
        "10.0",
    ),
    "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe1": ("--dataset", "toyghost"),
    "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe2": ("--dataset", "toyghost"),
    "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe3": ("--dataset", "toyghost"),
    "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe4": ("--dataset", "toyghost"),
    "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe5": ("--dataset", "toyghost"),
    # no dataset: its inputs are the trainer run's files (fresh bundle, extract rows)
    "scripts.hf_jobs.headtohead": ("--trainer", "xshot_occurrence", "--variant", "default"),
    "scripts.validate_territory_counterfactual": ("--n-folds", "2"),
    "scripts.build_sb360_coverage": ("--competitions", "72:107"),
    "scripts.build_worldcup_fixture": (),
    "scripts.validate_match_outcome_calibration": ("--folds", "2"),
    "scripts.evolve_xsuccess_features": (
        "--competition-id",
        "43",
        "--season-id",
        "106",
        "--candidate",
        "docs/research/xsuccess_vaep_adjusted/evolved_logistic_winner.py",
    ),
    "scripts.measure_box_constant_delta": ("--dataset", "toybcd"),
    _TF60_ANCHOR: (),  # no dataset: its input is the declared arm-values run
    _TF60_PREDVAL: ("--dataset", "toypv", "--probe-dataset", "toypv_ev", "--providers", "gradientsports"),
    # no dataset: with no argument it audits the repository's own tests; its golden test names the toy tree
    "scripts.audit_velocity_fixtures": (),
    # no dataset: the input is the declared pass-scores run; the label is the launcher's (registry `base_args`)
    "scripts.validate_cover_shadow_rq1": ("--corpus-visibility", "public"),
    "scripts.validate_pass_risk_calibration": ("--corpus-visibility", "public"),
    "scripts.build_tf56_positioning_validity": (
        "--dataset",
        "toypos",
        "--probe-dataset",
        "toypos_ev",
        "--providers",
        "gradientsports",
        "--sa-iterations",
        "25",
    ),
    "scripts.regenerate_gs_et_native_gk": ("--dataset", "toygsraw"),
}

#: Module -> the builder that writes its toy dataset under a data root and returns that root.
TOY_BUILDERS: dict[str, Callable[[pathlib.Path], pathlib.Path]] = {
    "scripts.train_win_probability": _open_data_toy,
    "scripts.train_match_outcome_dependence": _open_data_toy,
    "scripts.train_pass_completion": _open_data_toy,
    "scripts.train_xsuccess": _xsuccess_toy,
    "scripts.train_receiver_model": _receiver_toy,
    "scripts.train_ghost_outfield": _outfield_toy,
    "scripts.train_ghost_gk": _ghost_toy,
    "scripts.train_xshot_occurrence": _xshot_toy,
    "scripts.train_xcross_attempt": _xcross_toy,
    "scripts.build_territory_ranking_census": _census_toy,
    "scripts.build_cross_definition": _xcross_toy,
    "scripts.validate_shape_graph_roles": _shape_roles_toy,
    "scripts.build_corner_routines": _corner_toy,
    "scripts.validate_corners": _corner_toy,
    "scripts.derive_opengoal_range": _shot_corpus_toy,
    "scripts.tune_structural_pass_sigma": _pass_corpus_toy,
    "scripts.build_rq_pass_scores": _mixed_pass_corpus_toy,
    "scripts.run_signoff_power": _idsse_half_toy,
    "scripts.build_layer2_spells": _idsse_half_toy,
    "scripts.measure_ball_contact_validation": _idsse_half_toy,
    "scripts.validate_xs_probe": _shot_scene_corpus_toy,
    "scripts.validate_xshot_causal": _idsse_half_toy,
    "scripts.validate_xcross_causal": _idsse_half_toy,
    "scripts.build_gkdv_arm_values": _shot_scene_corpus_toy,
    "scripts.build_tf60_layer3_arm_values": _idsse_half_with_events_toy,
    "scripts.build_tf19_instrument_responsiveness": _idsse_half_toy,
    "scripts.train_gk_retention": _retention_toy,
    "scripts.measure_cover_shadow_argmax_agreement": _idsse_half_with_events_toy,
    "scripts.measure_gs_shot_distribution": _events_corpus_toy,
    "scripts.measure_rc4_orientation": _orientation_pair_toy,
    "scripts._pass_completion_pining": _events_pass_corpus_toy,
    "scripts.validate_sb360_licensed_corpus": _sb360_fixture_toy,
    "scripts.validate_territorial_defense": _territorial_defense_toy,
    "scripts.build_tf56_positioning_validity": _positioning_toy,
    "scripts.validate_receiver_widening": _receiver_rows_toy,
    "scripts._tf23b_g1_dump": _g1_dump_toy,
    "scripts.measure_f1b_feature_delta": _g1_dump_toy,
    "scripts._tf23b_g1_compare": _g1_compare_toy,
    "scripts.derive_coordination_params": _coordination_toy,
    "scripts.calibrate_coordination": _calibration_toy,
    COORD_JOINT_TOY: _calibration_joint_toy,
    "scripts.validate_team_coordination": _team_coordination_toy,
    "scripts.validate_coordination_numerics": _coordination_toy,
    "scripts.validate_das_native_parity": _das_parity_toy,
    "scripts.validate_shot_goalmouth_sb": _goalmouth_toy,
    "scripts.validate_gk_decision": _gk_decision_toy,
    "docs.research.gk-observability.gk_observability_multi": _sc_open_toy,
    "docs.research.gk-observability.outfield_detection_probe": _sc_open_toy,
    "scripts.validate_team_kpi_reliability": _team_kpi_toy,
    "scripts.probe_tracking_baselines": _tracking_baselines_toy,
    "scripts.measure_platform_probe": _no_data_toy,
    "scripts.measure_covariate_invariance": _no_data_toy,
    "scripts.check_stage1_argmax": _stage1_argmax_toy,
    "scripts.calibrate_tracking_defaults": _tracking_defaults_toy,
    "scripts.calibrate_xt_bandwidth": _xt_bandwidth_toy,
    "scripts.validate_trained_artifact_integrity": _artifact_integrity_toy,
    "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe1": _ghost_full_toy,
    "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe2": _ghost_full_toy,
    "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe3": _ghost_full_toy,
    "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe4": _ghost_full_toy,
    "docs.research.ghost_gk_spread_aggregates.harness.12_prod_probe5": _ghost_full_toy,
    "scripts.hf_jobs.headtohead": _headtohead_toy,
    "scripts.validate_territory_counterfactual": _open_data_toy,
    "scripts.build_sb360_coverage": _sb360_open_toy,
    "scripts.build_worldcup_fixture": _worldcup_toy,
    "scripts.validate_match_outcome_calibration": _open_data_toy,
    "scripts.evolve_xsuccess_features": _open_data_toy,
    "scripts.measure_box_constant_delta": _box_delta_toy,
    _TF60_ANCHOR: _tf60_arm_toy,
    _TF60_PREDVAL: _tf60_predval_toy,
    "scripts.audit_velocity_fixtures": _velocity_audit_toy,
    "scripts.validate_cover_shadow_rq1": _pass_scores_toy,
    "scripts.validate_pass_risk_calibration": _pass_scores_toy,
    "scripts.build_skillcorner_s1_event_validity": _s1_toy,
    "scripts.regenerate_gs_et_native_gk": _gs_et_raw_toy,
    "scripts.train_xg": _xg_toy,
    "scripts.validate_xg": _validate_xg_toy,
    "scripts.build_xtgk_cohort": _xtgk_cohort_toy,
    "scripts.validate_xtgk_v2": _xtgk_entry_toy("gradientsports"),
    "scripts.xtgk_v2_kappa_sweep": _xtgk_entry_toy("gradientsports"),
    "scripts.xtgk_v2_keeper_discrimination": _xtgk_entry_toy("gradientsports"),
    "scripts.validate_xtgk_possession_value": _xtgk_entry_toy("gradientsports", "skillcorner"),
    # --- scaffold: toy builders above ---
}

#: Modules whose toy input is a served open-data tree (``toy_session`` starts the server).
TOY_OPEN_DATA: frozenset[str] = frozenset(
    {
        "scripts.validate_territory_counterfactual",
        "scripts.build_sb360_coverage",
        "scripts.build_worldcup_fixture",
        "scripts.validate_match_outcome_calibration",
        "scripts.evolve_xsuccess_features",
        "scripts.train_win_probability",
        "scripts.train_match_outcome_dependence",
        "scripts.train_pass_completion",
        "scripts.train_xsuccess",
        "scripts.build_territory_ranking_census",
        "scripts.validate_shot_goalmouth_sb",
        "scripts.train_xg",
        "scripts.validate_xg",
    }
)


#: A module whose toy run needs an interpreter outside the project venv, by the environment variable that names
#: it: a run without it cannot score its units, so a test that runs the module on its toy skips without it (the job
#: image sets it).
TOY_REQUIRES_ENV: dict[str, str] = {"scripts.validate_das_native_parity": "SK_DAS_REFERENCE_PYTHON"}


#: The campaign inputs a toy DECLARES to its pipeline (`_driver_sources.CAMPAIGN_INPUTS_ENV`): its builder
#: writes the artifact under the data root, and the declaration names it (root, run key, path, sha256).
TOY_CAMPAIGN_INPUTS: dict[str, Callable[[pathlib.Path], list[dict]]] = {
    "scripts.validate_receiver_widening": _receiver_campaign_inputs,
    "scripts._tf23b_g1_compare": _g1_compare_campaign_inputs,
    "scripts.validate_team_coordination": _d1_derivation_campaign_inputs,
    "scripts.calibrate_coordination": _d1_derivation_campaign_inputs,
    COORD_JOINT_TOY: _d1_derivation_campaign_inputs,
    "scripts.check_stage1_argmax": _stage1_argmax_campaign_inputs,
    "scripts.validate_trained_artifact_integrity": _artifact_integrity_campaign_inputs,
    "scripts.hf_jobs.headtohead": _headtohead_campaign_inputs,
    _TF60_ANCHOR: _tf60_arm_campaign_inputs,
    _TF60_PREDVAL: _tf60_predval_campaign_inputs,
    "scripts.validate_cover_shadow_rq1": _pass_scores_campaign_inputs,
    "scripts.validate_pass_risk_calibration": _pass_scores_campaign_inputs,
    "scripts.build_xtgk_cohort": _xtgk_cohort_campaign_inputs,
    "scripts.validate_xg": _validate_xg_campaign_inputs,
    "scripts.validate_xtgk_v2": _xtgk_entry_campaign_inputs("gradientsports"),
    "scripts.xtgk_v2_kappa_sweep": _xtgk_entry_campaign_inputs("gradientsports"),
    "scripts.xtgk_v2_keeper_discrimination": _xtgk_entry_campaign_inputs("gradientsports"),
    "scripts.validate_xtgk_possession_value": _xtgk_entry_campaign_inputs("gradientsports", "skillcorner"),
}


@contextlib.contextmanager
def toy_session(module: str, root: str | pathlib.Path) -> Iterator[tuple[pathlib.Path, dict[str, str]]]:
    """Build ``module``'s toy input under ``root`` and yield ``(data_root, extra_env)`` for its CLI run: the
    campaign inputs the toy declares (`TOY_CAMPAIGN_INPUTS`), and the open-data base URL of an open-data module."""
    data = build_toy_for(module, root)
    env: dict[str, str] = {}
    if module in TOY_CAMPAIGN_INPUTS:
        from scripts._driver_sources import CAMPAIGN_INPUTS_ENV

        env[CAMPAIGN_INPUTS_ENV] = json.dumps(TOY_CAMPAIGN_INPUTS[module](data), sort_keys=True)
    if module not in TOY_OPEN_DATA:
        yield data, {**env, **toy_env(module, data)}
        return
    with serve_open_data(data / _OPEN_DATA_DIR) as url:
        yield data, {**env, "SILLY_KICKS_OPEN_DATA_BASE": url, **toy_env(module, data)}


def build_toy_for(module: str, root: str | pathlib.Path) -> pathlib.Path:
    """Build ``module``'s toy dataset under ``root`` (the ``--data-root``) and return ``root``."""
    if module not in TOY_BUILDERS:
        raise KeyError(f"{module} has no toy builder in scripts/_toy_corpora.TOY_BUILDERS")
    root = pathlib.Path(root)
    root.mkdir(parents=True, exist_ok=True)
    return TOY_BUILDERS[module](root)
