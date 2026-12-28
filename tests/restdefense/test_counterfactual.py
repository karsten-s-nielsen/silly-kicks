"""TF-60 Task 6: build_restdefense_ghost_frames -- PURE, conserving, moves only A's rearguard."""

import numpy as np
import pandas as pd
import pytest

from silly_kicks.restdefense._counterfactual import build_restdefense_ghost_frames
from tests.tracking.test_ghost_gk import _fitted_model
from tests.tracking.test_ghost_outfield_model import _fit_toy


def _carrier(team=1):
    return pd.DataFrame([{"game_id": "G1", "period_id": 1, "frame_id": 1000, "ball_carrier_team_id": team}])


def _committed_frame() -> pd.DataFrame:
    """team 1 in possession, defends x=0, ball at x=60 -> |60-0|=60 >= 52.5 committed-forward."""
    base = dict(
        game_id="G1",
        period_id=1,
        frame_id=1000,
        time_seconds=100.0,
        ball_state="alive",
        source_provider="gradientsports",
        visibility=True,
    )

    def _r(pid, team, x, y, *, gk=False, ball=False):
        return {
            **base,
            "player_id": (pd.NA if ball else pid),
            "team_id": (pd.NA if ball else team),
            "x": float(x),
            "y": float(y),
            "vx": 0.0,
            "vy": 0.0,
            "speed": 0.0,
            "is_ball": ball,
            "is_goalkeeper": gk,
            "team_attacking_direction": None,
        }

    rows = [
        _r("ball", None, 60, 34, ball=True),
        _r("h_gk", 1, 5, 34, gk=True),
        _r("h1", 1, 15, 20),
        _r("h2", 1, 18, 30),
        _r("h3", 1, 20, 40),
        _r("h4", 1, 22, 48),  # rearguard
        _r("h5", 1, 55, 30),
        _r("h6", 1, 58, 40),  # forward
        _r("a_gk", 2, 100, 34, gk=True),
        _r("a1", 2, 80, 20),
        _r("a2", 2, 82, 34),
        _r("a3", 2, 84, 48),
        _r("a4", 2, 86, 30),
    ]
    return pd.DataFrame(rows)


def test_pure_and_conserves():
    model, _ = _fit_toy()
    frames = _committed_frame()
    before = frames.copy(deep=True)
    _cf, _prov, rep = build_restdefense_ghost_frames(
        frames, which="rearguard", model=model, home_team_id=1, carrier=_carrier()
    )
    pd.testing.assert_frame_equal(frames, before)  # PURE
    assert rep.n_frames_scored + sum(rep.drop_reasons.values()) == rep.n_frames_in
    assert rep.n_frames_scored == 1


def test_writeback_moves_only_As_rearguard():
    model, _ = _fit_toy()
    frames = _committed_frame()
    cf, prov, _rep = build_restdefense_ghost_frames(
        frames, which="rearguard", model=model, home_team_id=1, carrier=_carrier()
    )
    scored = prov[prov["drop_reason"].isna()]
    assert len(scored) >= 1
    merged = cf.merge(frames, on=["game_id", "period_id", "frame_id", "player_id"], suffixes=("_cf", ""))
    changed = merged[(merged["x_cf"] != merged["x"]) | (merged["y_cf"] != merged["y"])]
    assert set(changed["player_id"]) == set(scored["player_id"])
    assert set(changed["player_id"]) <= {"h1", "h2", "h3", "h4"}  # team-1 deepest-4 rearguard only
    assert (changed["team_id"] == 1).all()


def test_not_committed_frame_is_dropped_and_counted_not_zero():
    model, _ = _fit_toy()
    frames = _committed_frame()
    frames.loc[frames["is_ball"], "x"] = 20.0  # |20-0|=20 < 52.5 -> not committed-forward
    cf, _prov, rep = build_restdefense_ghost_frames(
        frames, which="rearguard", model=model, home_team_id=1, carrier=_carrier()
    )
    assert rep.n_frames_scored == 0
    assert rep.drop_reasons.get("not_committed_forward", 0) == 1
    pd.testing.assert_frame_equal(cf, frames)  # nothing substituted -> cf == frames


def _rearguard(frames):
    return build_restdefense_ghost_frames(
        frames, which="rearguard", model=_fit_toy()[0], home_team_id=1, carrier=_carrier()
    )


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_a_frame_whose_ball_state_is_not_known_stays_and_is_counted(missing):
    """The source gives no state: the frame is scored as the same frame with a live ball."""
    alive, _, counted = _rearguard(_committed_frame())
    assert counted.n_ball_state_unknown == 0 and counted.n_frames_scored == 1
    frames = _committed_frame().assign(ball_state=pd.Series([missing] * len(_committed_frame()), dtype=object))
    cf, _prov, report = _rearguard(frames)
    assert (report.n_frames_scored, report.drop_reasons, report.n_ball_state_unknown) == (1, {}, 1)
    pd.testing.assert_frame_equal(cf.drop(columns="ball_state"), alive.drop(columns="ball_state"))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda f: f[~f["is_ball"]].reset_index(drop=True), "ball_row_missing"),
        (lambda f: f.assign(ball_state="dead"), "ball_not_alive"),
    ],
)
def test_a_frame_with_no_ball_row_or_a_dead_ball_is_dropped(change, reason):
    _cf, _prov, report = _rearguard(change(_committed_frame()))
    assert (report.drop_reasons, report.n_ball_state_unknown) == ({reason: 1}, 0)


def test_keeper_path_scores_and_moves_only_As_keeper():
    """which='keeper' must SCORE A's committed-forward frame and substitute A's keeper.

    Regression (found at T10): the ghost-GK serve is keyed (frame, gk_team_id) with NO player_id,
    while the provenance/write-back match on player_id -> the served keeper row joined nothing,
    the eligible frame fell to `no_ghost_served`, and the keeper was NEVER substituted (silent).
    """
    model = _fitted_model()[0]
    frames = _committed_frame()
    cf, prov, rep = build_restdefense_ghost_frames(
        frames, which="keeper", model=model, home_team_id=1, carrier=_carrier()
    )
    assert rep.n_frames_scored == 1
    assert rep.drop_reasons.get("no_ghost_served", 0) == 0
    scored = prov[prov["drop_reason"].isna()]
    assert set(scored["player_id"]) == {"h_gk"}  # A's (in-possession) keeper only
    merged = cf.merge(frames, on=["game_id", "period_id", "frame_id", "player_id"], suffixes=("_cf", ""))
    changed = merged[(merged["x_cf"] != merged["x"]) | (merged["y_cf"] != merged["y"])]
    assert set(changed["player_id"]) == {"h_gk"}
    assert (changed["team_id"] == 1).all()


def test_nonfinite_computed_ghost_on_scored_frame_raises(monkeypatch):
    model, _ = _fit_toy()
    frames = _committed_frame()

    def _bad_serve(fr, **kwargs):
        return pd.DataFrame(
            [
                {
                    "game_id": "G1",
                    "period_id": 1,
                    "frame_id": 1000,
                    "team_id": 1,
                    "slot_index": 1.0,
                    "player_id": "h1",
                    "ghost_gr_x": 10.0,
                    "ghost_gr_y": 20.0,
                    "ghost_x": np.nan,
                    "ghost_y": np.nan,
                    "ghost_outfield_source": "computed",
                }
            ]
        )

    import silly_kicks.tracking as tracking

    monkeypatch.setattr(tracking, "serve_ghost_outfield_positions", _bad_serve)
    with pytest.raises(ValueError, match="non-finite"):
        build_restdefense_ghost_frames(frames, which="rearguard", model=model, home_team_id=1, carrier=_carrier())


@pytest.mark.parametrize("which", ["keeper", "rearguard"])
@pytest.mark.parametrize("key", ["game_id", "period_id", "frame_id"])
def test_a_carrier_key_in_another_spelling_keeps_the_frames_key_dtypes(which, key):
    # The provenance is joined back to the frames on its keys, so it keeps the frames' spelling (ADR-019).
    model = _fitted_model()[0] if which == "keeper" else _fit_toy()[0]
    frames, carrier = _committed_frame().assign(game_id=7), _carrier().assign(game_id=7)
    text = carrier.assign(**{key: carrier[key].map(str)})
    assert frames[key].dtype == np.int64 and not pd.api.types.is_numeric_dtype(text[key])  # two spellings

    def run(c):
        return build_restdefense_ghost_frames(frames, which=which, model=model, home_team_id=1, carrier=c)

    want, got = run(carrier), run(text)
    assert want[2].n_frames_scored == 1  # non-vacuity: the frame is scored
    pd.testing.assert_frame_equal(got[0], want[0])
    pd.testing.assert_frame_equal(got[1], want[1])
    assert got[2] == want[2]


# --------------------------------------------------------------------------- #
# ADR-143 point 7: a needed row with no position
# --------------------------------------------------------------------------- #


def _blank_player(frames: pd.DataFrame, pid: str, column: str = "x") -> pd.DataFrame:
    out = frames.copy()
    out.loc[out["player_id"].eq(pid).fillna(False), column] = np.nan
    return out


@pytest.mark.parametrize(
    ("which", "pid", "reason"),
    [
        ("rearguard", "h1", "incomplete_frame"),  # A's field defender: never counted as absent
        ("rearguard", "h6", "incomplete_frame"),  # A's forward is a candidate of the deepest-n too
        ("keeper", "h_gk", "incomplete_frame"),  # A's keeper: never "no_keeper"
    ],
)
def test_a_needed_row_with_no_position_is_dropped_as_incomplete(which, pid, reason):
    model = _fit_toy()[0] if which == "rearguard" else _fitted_model()[0]
    frames = _blank_player(_committed_frame(), pid)
    cf, _prov, rep = build_restdefense_ghost_frames(
        frames, which=which, model=model, home_team_id=1, carrier=_carrier()
    )
    assert rep.n_frames_scored == 0
    assert rep.drop_reasons == {reason: 1}
    pd.testing.assert_frame_equal(cf, frames)  # nothing substituted


def test_a_keeper_path_frame_with_a_blank_field_row_has_no_ghost():
    """The keeper path's domain reads A's keeper only; A's field player with no position reaches the ghost-GK model,
    which reads A's defenders, so the frame has no served ghost (``no_ghost_served``), not ``incomplete_frame``."""
    frames = _blank_player(_committed_frame(), "h1")
    cf, _prov, rep = build_restdefense_ghost_frames(
        frames, which="keeper", model=_fitted_model()[0], home_team_id=1, carrier=_carrier()
    )
    assert rep.drop_reasons == {"no_ghost_served": 1}
    pd.testing.assert_frame_equal(cf, frames)


@pytest.mark.parametrize("which", ["rearguard", "keeper"])
def test_a_ghost_with_no_position_drops_the_frame_never_raises(which):
    """A ghost the serve leaves NaN (an incomplete frame: here the ball has no velocity) drops the whole frame as
    ``no_ghost_served``; the actual player is never kept in the ghost's place (a made Delta of 0)."""
    model = _fit_toy()[0] if which == "rearguard" else _fitted_model()[0]
    frames = _committed_frame()
    frames.loc[frames["is_ball"], ["vx", "vy"]] = np.nan
    cf, _prov, rep = build_restdefense_ghost_frames(
        frames, which=which, model=model, home_team_id=1, carrier=_carrier()
    )
    assert rep.n_frames_scored == 0
    assert rep.drop_reasons == {"no_ghost_served": 1}
    pd.testing.assert_frame_equal(cf, frames)


def test_a_partly_served_rearguard_drops_the_whole_frame(monkeypatch):
    """One slot served NaN beside finite slots: the frame is not scored with the actual player in that slot."""
    import silly_kicks.tracking as tracking

    model, _ = _fit_toy()
    frames = _committed_frame()
    real = tracking.serve_ghost_outfield_positions

    def _partial(fr, **kwargs):
        out = real(fr, **kwargs)
        out.loc[out.index[0], ["ghost_gr_x", "ghost_gr_y", "ghost_x", "ghost_y"]] = np.nan
        out.loc[out.index[0], "ghost_outfield_source"] = "incomplete_frame"
        return out

    monkeypatch.setattr(tracking, "serve_ghost_outfield_positions", _partial)
    cf, _prov, rep = build_restdefense_ghost_frames(
        frames, which="rearguard", model=model, home_team_id=1, carrier=_carrier()
    )
    assert rep.drop_reasons == {"no_ghost_served": 1}
    pd.testing.assert_frame_equal(cf, frames)


@pytest.mark.parametrize(
    ("which", "remove", "reason"),
    [
        ("rearguard", {"h1", "h2", "h3", "h4", "h5", "h6"}, "insufficient_rearguard"),
        ("keeper", {"h_gk"}, "no_keeper"),
    ],
)
def test_a_frame_with_no_row_of_a_keeps_its_released_reason(which, remove, reason):
    """``_count_present``'s ``fillna(0)`` is a frame with no row of A at all: absent, not unknown (no row has no
    position to lose). The other side of ``test_a_needed_row_with_no_position_is_dropped_as_incomplete``."""
    model = _fit_toy()[0] if which == "rearguard" else _fitted_model()[0]
    frames = _committed_frame()
    frames = frames[~frames["player_id"].isin(remove)].reset_index(drop=True)
    cf, _prov, rep = build_restdefense_ghost_frames(
        frames, which=which, model=model, home_team_id=1, carrier=_carrier()
    )
    assert rep.drop_reasons == {reason: 1}
    pd.testing.assert_frame_equal(cf, frames)


@pytest.mark.parametrize(("which", "player"), [("keeper", "h_gk"), ("rearguard", "h2")])
def test_the_provenance_marks_the_player_whose_place_is_an_estimate(which, player):
    model = (_fitted_model() if which == "keeper" else _fit_toy())[0]
    frames = _committed_frame()

    def build(table):
        return build_restdefense_ghost_frames(table, which=which, model=model, home_team_id=1, carrier=_carrier())[:2]

    cf_seen, seen = build(frames)
    frames.loc[frames["player_id"] == player, "visibility"] = False
    cf, prov = build(frames)
    pd.testing.assert_frame_equal(cf_seen.drop(columns="visibility"), cf.drop(columns="visibility"))
    mark = "actual_reads_estimate"
    pd.testing.assert_frame_equal(seen.drop(columns=mark), prov.drop(columns=mark))
    assert prov[mark].dtype == "boolean" and len(prov) and not seen[mark].any()
    assert prov[mark].tolist() == (prov["player_id"] == player).tolist() and prov[mark].any()
