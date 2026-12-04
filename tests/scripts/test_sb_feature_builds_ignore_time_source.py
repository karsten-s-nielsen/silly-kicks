"""The StatsBomb-only jobs of ``tf46_refit.toml`` build the same features with and without ``time_source``.

Action-time repair spec section 6: on StatsBomb SPADL every row gets ``time_source == "event"`` and nothing else
changes, so the ``sb_open`` and ``sb360`` jobs (xSuccess, pass completion, win probability, match-outcome dependence,
the territory census, the receiver model) must build equal feature frames from a table with the column and one
without it. Each job is checked through the builder its pipeline calls. The teeth: a shim that makes one builder of
each job read ``time_source`` turns that job's check red.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

_DATE = "2018-06-14"


@pytest.fixture(scope="module")
def sb_game(sb_worldcup_data):
    """One WorldCup 2018 match (StatsBomb SPADL) without and with ``time_source == "event"``."""
    games = sb_worldcup_data["games"]
    gid = int(games["game_id"].iloc[0])
    actions = sb_worldcup_data[f"actions/game_{gid}"].reset_index(drop=True)
    plain = actions.drop(columns=[c for c in ("time_source",) if c in actions.columns])
    assert len(plain) > 100  # non-vacuity
    home = games.loc[games["game_id"] == gid, "home_team_id"].iloc[0]
    xg = np.random.default_rng(0).uniform(0.0, 0.5, len(plain))  # the xG column the match-outcome slice reads
    return {"gid": gid, "home": home, "plain": plain.assign(xg=xg), "with_ts": plain.assign(xg=xg, time_source="event")}


class _ConstCompletion:
    """A duck-typed PassCompletionModel port (ADR-022): a constant completion probability."""

    def predict_completion(self, ox, oy, tx, ty):
        return np.full(np.asarray(tx, dtype=float).shape, 0.6)


def _territory(fn: Callable[..., Any], a: pd.DataFrame, game: dict) -> pd.DataFrame:
    from silly_kicks.territory import CounterfactualParams, TerritoryParams
    from silly_kicks.xthreat import ExpectedThreat

    xt = ExpectedThreat().fit(game["plain"])
    samples, _ = fn(
        a,
        xt=xt,
        method="counterfactual",
        params=TerritoryParams(trim_fraction=1.0),
        completion_model=_ConstCompletion(),
        cf_params=CounterfactualParams.default(),
    )
    return samples


def _receiver(fn: Callable[..., Any], a: pd.DataFrame, game: dict) -> pd.DataFrame:
    from tests.scripts.test_train_receiver_model import _one_pass_match

    actions, frames = _one_pass_match(receiver_in_frame=True)
    if "time_source" in a.columns:
        actions = actions.assign(time_source="event")
    return fn(actions, frames, feature_set="public", labeling_strategy="id")


#: job -> (the builder's module, its name, how the job calls it on one match's actions).
JOBS: dict[str, tuple[str, str, Callable[..., pd.DataFrame]]] = {
    "xsuccess": ("scripts.train_xsuccess", "onball_rows_for_match", lambda fn, a, g: fn(a, g["gid"])),
    "pass_completion": ("scripts.train_pass_completion", "pass_rows_for_match", lambda fn, a, g: fn(a, g["gid"])),
    "win_probability": ("scripts.train_win_probability", "match_shard", lambda fn, a, g: fn(a, g["home"], _DATE)),
    "match_outcome_dependence": (
        "scripts.train_match_outcome_dependence",
        "extract_match_slice",
        lambda fn, a, g: fn(a),
    ),
    "build_territory_ranking_census": ("silly_kicks.territory", "compute_territorial_dominance", _territory),
    "receiver_model": ("scripts.train_receiver_model", "extract_candidate_rows", _receiver),
}


def _build(job: str, actions: pd.DataFrame, game: dict) -> pd.DataFrame:
    module, name, call = JOBS[job]
    return call(getattr(importlib.import_module(module), name), actions, game)


@pytest.fixture
def reads_time_source(monkeypatch):
    """The mutation shim: make one builder of a job read ``time_source`` (its value, or "absent")."""

    def install(job: str) -> None:
        module, name, _call = JOBS[job]
        mod = importlib.import_module(module)
        real = getattr(mod, name)

        def leaky(actions, *args, **kwargs):
            out = real(actions, *args, **kwargs)
            frame = out[0] if isinstance(out, tuple) else out
            seen = actions["time_source"].iloc[0] if "time_source" in actions.columns else "absent"
            frame = frame.assign(_leak=seen)
            return (frame, *out[1:]) if isinstance(out, tuple) else frame

        monkeypatch.setattr(mod, name, leaky)

    return install


def test_every_statsbomb_job_of_the_refit_campaign_is_covered():
    from scripts.hf_jobs.campaign import load_campaign

    c = load_campaign("scripts/hf_jobs/campaigns/tf46_refit.toml")
    assert {j.job for j in c.jobs if j.dataset in ("sb_open", "sb360")} == set(JOBS)


@pytest.mark.parametrize("job", sorted(JOBS))
def test_the_feature_build_ignores_time_source(sb_game, job):
    want = _build(job, sb_game["plain"], sb_game)
    assert len(want) > 0  # non-vacuity
    pd.testing.assert_frame_equal(_build(job, sb_game["with_ts"], sb_game), want)


@pytest.mark.parametrize("job", sorted(JOBS))
def test_the_check_catches_a_builder_that_reads_time_source(sb_game, job, reads_time_source):
    reads_time_source(job)
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(_build(job, sb_game["with_ts"], sb_game), _build(job, sb_game["plain"], sb_game))
