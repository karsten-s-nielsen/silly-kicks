"""Put ``scripts/`` on sys.path for this directory.

pyproject sets ``pythonpath = [".", "tests"]``; the script modules (``_corpus``, ``_paired``,
``_cache``, ``_loader_pining``) are not importable without this. Scoped to ``tests/scripts/`` so
the global config is untouched.
"""

import functools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import _write_confirm

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))


@pytest.fixture(autouse=True)
def _empty_write_journal():
    """Every test under ``tests/scripts/`` starts and ends with an empty write journal.

    ``scripts._write_confirm`` keeps one journal for each process. A job process writes, confirms its writes when
    it ends, and exits. A test process does not exit between tests: a test that writes to a store and never runs
    the job exit leaves its entries there. The job exit of a later test then looks for the files of that test and
    raises ``LostWriteError`` (``test_a_journal_entry_does_not_reach_the_next_test``).
    """
    _write_confirm.clear()
    yield
    _write_confirm.clear()


@pytest.fixture
def one_store(tmp_path, monkeypatch):
    """A declaration and a lock with one store of three matches and its selections ``part`` and ``other``. The value
    writes the lock again with another list: ``one_store(part=[1])``."""
    from scripts._driver_sources import stems_sha256
    from scripts.hf_jobs import datasets as D

    toml, lock_path = tmp_path / "datasets.toml", tmp_path / "datasets.lock.json"
    ids = 'raw = "restricted"\nprovenance = "extended"\n'
    text = f'[datasets.store]\nrepo = "o/store"\nkind = "flat_tc3"\naccess = "mount"\nread_concurrency = 4\n{ids}'
    text += "".join(f'[datasets.{n}]\nof = "store"\n{ids}' for n in ("part", "other"))
    toml.write_text(text, encoding="utf-8")
    units = [{"stem": f"skillcorner__{i}", "source_provider": "skillcorner", "game": str(i)} for i in (1, 2, 3)]

    def write(**lists):
        same = {"identity": {}, "public_ids": None, "recorded_at": "then"}
        lock: dict = {
            "store": same
            | {"repo": "o/store", "revision": "a" * 40, "kind": "flat_tc3", "generation": "g", "home_teams": True}
            | {"units": units, "n_units": 3, "provider_id_kinds": {"skillcorner": "str"}}
        }
        for name, ids in ({"part": [1, 2], "other": [2, 3]} | lists).items():
            stems = [f"skillcorner__{i}" for i in ids]
            own = {"of": "store", "stems": stems, "n_units": len(ids), "stems_sha256": stems_sha256(stems)}
            lock[name] = same | own
        lock_path.write_text(json.dumps(lock), encoding="utf-8")

    write()
    monkeypatch.setattr(D, "DECLARED", toml)
    monkeypatch.setattr(D, "locked", functools.partial(D.locked, path=lock_path))
    return write


_GK = 22  # goalkick type_id


def _synthetic_skillcorner_match():
    """A tiny SkillCorner-shaped match exercising the GK-distribution domain (A1/A2, M3).

    Under the SHIPPED per-provider distrust (SkillCorner goal-kicks distrusted), every native
    goal-kick origin is IMPUTED, so all six resolve in-box -- the ADR-024 "~=100% own-box"
    acceptance -- while the RAW diagnostic still sees a3's broadcast-ball artifact:

    ==  =====  =============  =====================  ==========================  =========================
    a   team   native start   keeper @ frame         RESOLVED (shipped distrust)  raw_native_out_of_region
    ==  =====  =============  =====================  ==========================  =========================
    0   1      (5, 34)        p10 x=4, visible       tracking_gk, in box         False (native in box)
    1   1      NaN            p10 x=4, visible       tracking_gk, in box         False (imputed)
    2   1      (-1, 34)       p10 x=4, visible       tracking_gk, in box         False (gr_x=-1 <= 16.5)
    3   1      (60, 34)       p10 x=4, NOT visible   goalkick_prior, in box      True  (native far downfield)
    4   1      NaN            p10 x=40 (off-pos)     goalkick_prior, in box      False (imputed)
    5   2      (5, 34)        p20 x=101, visible     tracking_gk, in box         False (AWAY team)
    ==  =====  =============  =====================  ==========================  =========================

    a5 is the load-bearing row: an AWAY-team goal-kick. Team 2 DEFENDS x=105 in the frame
    (``team_attacking_direction="rtl"``), so ``resolve_defended_goals`` maps its goal to x=105 -- but
    ``resolve_gk_geometry`` emits the origin in ACTION-LTR (own goal at x=0), where keeper p20 @ frame
    x=101 reprojects to x~=4. A driver that computes ``gr_x`` from the frame goal map (the ADR-028
    defect) would place a5 at gr_x~=101 and call it out-of-box; the correct ``gr_x = origin_x`` keeps
    it in-box. With all six actions on team 1 the two frames agree and the defect is INVISIBLE -- which
    is exactly how it reached real SkillCorner data uncaught (28.6% own-box vs the correct 100%).

    So: origin_source mix tracking_gk/goalkick_prior, in_own_box ~=100%, gated out_of_region ~=0,
    and the raw diagnostic > 0 (a3). Team 1 defends x=0 (keeper mean-x ~11); team 2 defends x=105.
    """
    times = [5.0, 50.0, 100.0, 150.0, 200.0, 250.0]
    actions = pd.DataFrame(
        {
            "game_id": [9] * 6,
            "action_id": [0, 1, 2, 3, 4, 5],
            "team_id": [1, 1, 1, 1, 1, 2],  # a5 AWAY (frame-defends x=105) -> exercises ADR-028
            "player_id": [10, 10, 10, 10, 10, 20],
            "period_id": [1] * 6,
            "time_seconds": times,
            "type_id": [_GK] * 6,
            "start_x": [5.0, np.nan, -1.0, 60.0, np.nan, 5.0],
            "start_y": [34.0, np.nan, 34.0, 34.0, np.nan, 34.0],
            "end_x": [55.0, 60.0, 58.0, 62.0, 57.0, 55.0],
            "end_y": [34.0, 30.0, 34.0, 30.0, 34.0, 34.0],
        }
    )

    keeper_x = [4.0, 4.0, 4.0, 4.0, 40.0, 4.0]  # team-1 keeper; a4 off-position -> goalkick_prior
    keeper_seen = [True, True, True, False, True, True]  # a3 team-1 keeper not detected
    frame_rows = []
    for i, t in enumerate(times):
        fid = 1000 + i
        # team 1 goalkeeper (player 10)
        frame_rows.append(
            dict(
                game_id=9,
                period_id=1,
                frame_id=fid,
                time_seconds=t,
                team_id=1,
                player_id=10,
                is_goalkeeper=True,
                is_ball=False,
                team_attacking_direction="ltr",
                x=keeper_x[i],
                y=33.0,
                source_provider="skillcorner",
                visibility=keeper_seen[i],
            )
        )
        # team 2 goalkeeper (player 20) -- defends x=105
        frame_rows.append(
            dict(
                game_id=9,
                period_id=1,
                frame_id=fid,
                time_seconds=t,
                team_id=2,
                player_id=20,
                is_goalkeeper=True,
                is_ball=False,
                team_attacking_direction="rtl",
                x=101.0,
                y=34.0,
                source_provider="skillcorner",
                visibility=True,
            )
        )
        # ball
        frame_rows.append(
            dict(
                game_id=9,
                period_id=1,
                frame_id=fid,
                time_seconds=t,
                team_id=np.nan,
                player_id=np.nan,
                is_goalkeeper=False,
                is_ball=True,
                team_attacking_direction=np.nan,
                x=keeper_x[i],
                y=34.0,
                source_provider="skillcorner",
                visibility=True,
            )
        )
    frames = pd.DataFrame(frame_rows)
    return "skillcorner", "9", actions, frames, 1


@pytest.fixture
def slim_skillcorner_match():
    """(provider, match_id, actions, frames, home_team_id) for a synthetic GK-distribution match."""
    return _synthetic_skillcorner_match()


def _rq_frame_rows(frame_id: int, t: float, ball_xy: tuple[float, float]) -> list[dict]:
    """One synthetic frame: home (team 1) attacks x=105 ('ltr'), away (team 2) 'rtl'; +ball. vx/vy=0
    present so pitch_control_at_target does not take the velocity-less raise path (mirrors GS)."""
    home = [
        (19, 2.0, 34.0, True),
        (10, 30.0, 34.0, False),
        (11, 58.0, 34.0, False),
        (12, 20.0, 20.0, False),
        (13, 25.0, 50.0, False),
    ]
    away = [(29, 103.0, 34.0, True), (20, 45.0, 34.0, False), (21, 70.0, 25.0, False), (22, 75.0, 45.0, False)]
    rows = []
    for pid, x, y, gk in home:
        rows.append(
            dict(
                game_id=1,
                period_id=1,
                frame_id=frame_id,
                time_seconds=t,
                team_id=1,
                player_id=pid,
                is_goalkeeper=gk,
                is_ball=False,
                team_attacking_direction="ltr",
                x=x,
                y=y,
                vx=0.0,
                vy=0.0,
                speed=0.0,
                source_provider="gradientsports",
            )
        )
    for pid, x, y, gk in away:
        rows.append(
            dict(
                game_id=1,
                period_id=1,
                frame_id=frame_id,
                time_seconds=t,
                team_id=2,
                player_id=pid,
                is_goalkeeper=gk,
                is_ball=False,
                team_attacking_direction="rtl",
                x=x,
                y=y,
                vx=0.0,
                vy=0.0,
                speed=0.0,
                source_provider="gradientsports",
            )
        )
    rows.append(
        dict(
            game_id=1,
            period_id=1,
            frame_id=frame_id,
            time_seconds=t,
            team_id=np.nan,
            player_id=np.nan,
            is_goalkeeper=False,
            is_ball=True,
            team_attacking_direction=np.nan,
            x=ball_xy[0],
            y=ball_xy[1],
            vx=0.0,
            vy=0.0,
            speed=0.0,
            source_provider="gradientsports",
        )
    )
    return rows


def _rq_mini_actions() -> pd.DataFrame:
    """Two home passes: action 0 completed (next same-team touch = player 11 -> receiver);
    action 1 FAILED (-> end_xy target)."""
    from silly_kicks.spadl import config as spc

    p = spc.actiontype_id["pass"]
    s, f = spc.result_id["success"], spc.result_id["fail"]
    return pd.DataFrame(
        {
            "game_id": [1, 1],
            "action_id": [0, 1],
            "period_id": [1, 1],
            "time_seconds": [1.0, 2.0],
            "team_id": [1, 1],
            "player_id": [10, 11],
            "type_id": [p, p],
            "result_id": [s, f],
            "bodypart_id": [0, 0],
            "start_x": [30.0, 60.0],
            "start_y": [34.0, 34.0],
            "end_x": [58.0, 80.0],
            "end_y": [34.0, 34.0],
        }
    )


def _rq_mini_frames() -> pd.DataFrame:
    return pd.DataFrame(_rq_frame_rows(0, 1.0, (30.0, 34.0)) + _rq_frame_rows(1, 2.0, (60.0, 34.0)))


@pytest.fixture
def mini_actions() -> pd.DataFrame:
    return _rq_mini_actions()


@pytest.fixture
def mini_frames() -> pd.DataFrame:
    return _rq_mini_frames()
