"""The rule of ``max_detection_gap_s``: made players on a sine each, and a camera that hides chosen spans."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import scripts._coordination_thresholds as thr
import scripts.validate_team_coordination as driver
from scripts._coordination_gaps import detection_gap_rule
from silly_kicks.coordination import CoordinationParams, detection_gap_errors

_HZ, _CUTOFF, _HEIGHT = 25.0, 0.9, 12.0


def _match(seconds: float, *, keepers: int = 0, dead: tuple[float, float] | None = None) -> pd.DataFrame:
    """Three outfield players and ``keepers`` more, each on a sine of 90 s; ``dead`` is a time with the ball out."""
    t = np.arange(round(seconds * _HZ)) / _HZ
    parts = []
    for player in range(3 + keepers):
        phase = 2 * np.pi * t / 90.0 + player
        xy = {"x": 52.5 + _HEIGHT * np.sin(phase), "y": 34.0 + _HEIGHT * np.cos(phase)}
        parts.append(pd.DataFrame({"player_id": str(player), "is_goalkeeper": player >= 3, "time_seconds": t, **xy}))
    state = "alive" if dead is None else np.where((t >= dead[0]) & (t < dead[1]), "dead", "alive")
    ball = pd.DataFrame({"player_id": None, "is_goalkeeper": False, "time_seconds": t, "x": 52.5, "y": 34.0})
    out = pd.concat(
        [p.assign(is_ball=p["player_id"].isna(), ball_state=state) for p in (*parts, ball)], ignore_index=True
    )
    out["frame_id"] = np.rint(out["time_seconds"] * _HZ).astype(int)
    return out.assign(game_id="g", period_id=1, team_id="1", frame_rate=_HZ, source_provider="sportec")


def _hide(frames: pd.DataFrame, spans, player: str = "0") -> np.ndarray:
    """What the camera sees: each row but those of ``player`` strictly inside a span, whose ends are seen."""
    t = frames["time_seconds"].to_numpy()
    hidden = np.zeros(len(frames), dtype=bool)
    for start, length in spans:
        hidden |= (t > start + 1e-6) & (t < start + length - 1e-6)
    return ~(hidden & (frames["player_id"] == player).to_numpy())


def _spans(lengths, start: float = 5.0, rest: float = 2.0) -> list[tuple[float, float]]:
    at = start + np.cumsum([0.0, *(n + rest for n in lengths[:-1])])
    return [(float(np.rint(s * _HZ) / _HZ), n) for s, n in zip(at, lengths, strict=True)]


def _bands(frames: pd.DataFrame, seen: np.ndarray) -> pd.DataFrame:
    params = CoordinationParams(butterworth_cutoff_hz=_CUTOFF)
    return detection_gap_errors(frames.assign(seen=seen), params=params, candidates_s=thr.DETECTION_GAP_CANDIDATES)


def _made(
    ratio=lambda candidate, camera, axis, match: 0.1, gaps=lambda *at: 20, cameras=("gradientsports", "skillcorner")
):
    """The bands of seven matches with a swing of 10 m, from the error divided by the swing and the count of gaps."""
    at = [
        (c, cam, axis, str(m))
        for c in thr.DETECTION_GAP_CANDIDATES
        for cam in cameras
        for axis in "xy"
        for m in range(7)
    ]
    out = pd.DataFrame(at, columns=["candidate_s", "camera", "axis", "match_id"])
    return out.assign(error=[10.0 * ratio(*a) for a in at], swing=10.0, n_gaps=[gaps(*a) for a in at])


def test_many_short_gaps_do_not_hide_a_long_one_that_fails(monkeypatch):
    lengths = [n for n in (0.4, 0.8, 1.4, 2.0, 3.0, 4.0) for _ in range(10)] + [0.8] * 200 + [4.8] * 10
    spans = _spans(lengths)
    frames = _match(spans[-1][0] + 12.0)
    t = frames["time_seconds"].to_numpy()
    for start, length in spans[-10:]:  # the player runs away and back while the camera does not see it
        at = (frames["player_id"] == "0").to_numpy() & (t > start) & (t < start + length)
        frames.loc[at, ["x", "y"]] += 9.0 * np.sin(np.pi * (t[at] - start) / length)[:, None]
    seen = _hide(frames, spans)

    def rule() -> dict:
        one = _bands(frames, seen).assign(camera="skillcorner")
        return detection_gap_rule(pd.concat([one.assign(match_id=str(m)) for m in range(7)]), {})

    judged = rule()
    assert judged["max_detection_gap_s"] == 4.0 and "error of" in judged["why"] and "at 5.0 s" in judged["why"]
    monkeypatch.setattr(thr, "DETECTION_GAP_CANDIDATES", (5.0,))  # one pool of all gaps up to 5 s
    assert rule()["max_detection_gap_s"] == 5.0


def test_the_band_of_a_candidate_holds_the_gaps_above_the_one_before():
    frames = _match(60.0)
    assert 32.2 - 31.2 > 1.0  # the last gap lasts 1.0 s, and its times as floats say a little more
    bands = _bands(frames, _hide(frames, [*_spans([1.0, 1.04, 0.48, 0.04]), (31.2, 1.0)]))
    counts = bands[bands["axis"] == "x"].set_index("candidate_s")["n_gaps"]
    assert counts[counts > 0].to_dict() == {0.5: 1, 1.0: 2, 1.5: 1}


def test_a_band_must_pass_on_both_axes_and_with_each_camera():
    assert detection_gap_rule(_made(), {})["max_detection_gap_s"] == 20.0
    for camera, axis in (("gradientsports", "y"), ("skillcorner", "x")):
        bad = _made(lambda c, cam, ax, m, at=(camera, axis): 0.27 if c == 3.0 and (cam, ax) == at else 0.26)
        got = detection_gap_rule(bad, {})
        assert got["max_detection_gap_s"] == 2.0 and f"camera of {camera}, axis {axis}" in got["why"]


def test_a_band_with_fewer_than_five_matches_ends_the_search():
    few = detection_gap_rule(_made(gaps=lambda c, cam, ax, m: 9 if c == 5.0 and int(m) >= 4 else 10), {})
    none = detection_gap_rule(_made(gaps=lambda c, *at: 0 if c == 5.0 else 10), {})
    assert few["max_detection_gap_s"] == none["max_detection_gap_s"] == 4.0
    assert "no estimate" in few["why"] and "no estimate" in none["why"]


def test_a_match_with_no_number_does_not_count():
    """Gaps enough, and no error or no swing. With one such match each other may leave, with three the count is 4."""
    for column in ("error", "swing"):
        for n, answer in ((1, 20.0), (3, 3.0)):
            bands = _made()
            bands.loc[(bands["candidate_s"] == 4.0) & (bands["match_id"].astype(int) < n), column] = np.nan
            got = detection_gap_rule(bands, {})
            assert got["max_detection_gap_s"] == answer
        assert "no estimate at 4.0 s" in got["why"] and "4 matches" in got["why"]


def test_no_band_passes_keeps_half_a_second():
    got = detection_gap_rule(_made(lambda *at: 0.5), {})
    assert got["max_detection_gap_s"] == 0.5 and "at 0.5 s" in got["why"]


def test_a_camera_with_no_width_keeps_half_a_second_for_all():
    got = detection_gap_rule(_made(cameras=("skillcorner",)), {"gradientsports": "share 0.03 below the curve"})
    assert got["max_detection_gap_s"] == 0.5
    assert "gradientsports" in got["why"] and "share 0.03 below the curve" in got["why"]
    assert {b["camera"] for b in got["bands"]} == {"skillcorner"}
    none = detection_gap_rule(pd.DataFrame(), {"gradientsports": "no match with events", "skillcorner": "share 0.9"})
    assert (none["max_detection_gap_s"], none["one_match_out"], none["bands"]) == (0.5, [0.5, 0.5], [])
    assert "no match with events" in none["why"] and "share 0.9" in none["why"]
    alone = detection_gap_rule(pd.DataFrame(), {})  # the run holds no provider with a camera
    assert (alone["max_detection_gap_s"], alone["why"]) == (0.5, "no estimate: no camera")


def test_the_stage_tells_the_rule_which_camera_has_no_width():
    camera = {"skillcorner": {"width_m": 30.0}, "gradientsports": {"width_m": None, "why": "no match with events"}}
    ctx = SimpleNamespace(upstream={"camera": camera}.__getitem__)
    got = driver._gap({"all": _made(cameras=("skillcorner",)), "a camera with no width": pd.DataFrame()}, ctx)
    assert got["max_detection_gap_s"] == 0.5 and "gradientsports: no match with events" in got["why"]


def test_the_shortest_result_with_one_match_out_counts():
    odd = _made(lambda c, cam, ax, m: {4.0: 0.1}.get(c, 0.1) if int(m) < 4 or c != 4.0 else 0.9)
    got = detection_gap_rule(odd, {})  # with all seven the middle is 0.1; without one of the first four it is 0.5
    assert (got["max_detection_gap_s"], got["one_match_out"]) == (3.0, [3.0, 20.0])


def test_the_goalkeeper_and_a_stoppage_do_not_count():
    frames = _match(120.0, keepers=1, dead=(50.0, 80.0))
    spans = _spans([0.8, 1.8])
    plain = _bands(frames, _hide(frames, spans))
    more = _hide(frames, spans) & _hide(frames, _spans([4.8]), player="3") & _hide(frames, [(55.0, 3.0)], player="1")
    assert (~more).sum() > (~_hide(frames, spans)).sum()
    pd.testing.assert_frame_equal(_bands(frames, more), plain)


def test_a_row_with_no_position_splits_its_own_run_alone():
    """The signals never fill or filter across such a row (ADR-143): a gap over it is no gap, and the rest counts."""
    frames = _match(360.0)
    seen = _hide(frames, _spans([0.8, 1.8, 2.8, 2.8]))
    plain = _bands(frames, seen)
    for player, at, lost in (("1", 100.0, {}), ("0", 200.0, {}), ("0", 17.0, {3.0: 1})):  # the last: inside a gap
        row = ((frames["player_id"] == player) & (frames["time_seconds"] == at)).to_numpy()
        assert row.sum() == 1
        got = _bands(frames.assign(x=frames["x"].mask(row), y=frames["y"].mask(row)), seen)
        fewer = plain["n_gaps"] - got["n_gaps"]
        assert {c: n for c, n in zip(got["candidate_s"], fewer, strict=True) if n} == lost
        assert got["swing"].to_numpy() == pytest.approx(plain["swing"].to_numpy(), rel=0.02)
        assert (got["error"].notna() == plain["error"].notna()).all()


def test_candidates_that_do_not_rise_are_refused():
    frames = _match(60.0).assign(seen=True)
    for bad in ((2.0, 0.5), (0.5, 0.5), (0.0, 1.0)):
        with pytest.raises(ValueError, match="candidates_s must be positive and rise"):
            detection_gap_errors(frames, params=CoordinationParams(), candidates_s=bad)


def test_the_swing_of_a_sine_is_its_height():
    frames = _match(360.0)
    assert _bands(frames, np.ones(len(frames), dtype=bool))["swing"].to_numpy() == pytest.approx(_HEIGHT, rel=0.01)
