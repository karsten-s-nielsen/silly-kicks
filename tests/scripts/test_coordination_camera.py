"""The width of the camera of each provider, and the bars that its test gives (one camera for each provider)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts._coordination_derivation import provider_bars
from scripts._coordination_occlusion import camera_width, mean_share, possession_share, reduce_camera

_CURVE = {40.0: 0.5, 45.0: 0.7}


def _share(spans: list[tuple[int, int]], seen: np.ndarray) -> float | None:
    """The share of a match with two outfield players in each of 200 seconds, and ``spans`` as possessions."""
    return possession_share(*_made(spans), np.tile(seen, 2))


def _made(spans: list[tuple[int, int]], keeper: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = np.tile(np.arange(200.0), 2)
    frames = pd.DataFrame({"game_id": "g", "period_id": 1, "time_seconds": t, "is_ball": False})
    windows = pd.DataFrame(spans, columns=["start_time_s", "end_time_s"]).assign(
        game_id="g", period_id=1, window_kind="possession"
    )
    return frames.assign(is_goalkeeper=keeper & (np.arange(400) >= 200)), windows


def test_each_possession_counts_once():
    assert _share([(0, 100), (100, 110)], np.arange(200) < 100) == 0.5


def test_frames_outside_the_possessions_do_not_count():
    assert _share([(0, 100)], np.arange(200) < 100) == 1.0
    assert _share([], np.ones(200, dtype=bool)) is None


def test_the_width_lies_on_a_line_between_two_steps():
    assert camera_width(_CURVE, 0.6) == (pytest.approx(42.5), None)


@pytest.mark.parametrize("share", [0.45, 0.75])
def test_a_share_outside_the_curve_gives_no_width(share):
    width, why = camera_width(_CURVE, share)
    assert width is None and why is not None and str(share) in why


def test_a_provider_with_no_events_has_no_width():
    none, some = mean_share([None, None], [None, None]), mean_share([0.5, 0.7, None], [0.1, 0.2, None])
    assert none == {"share": None, "keeper_share": None, "n_matches": 2, "n_without_events": 2}
    rows = pd.DataFrame({"match_id": "1", "width_m": list(_CURVE), "share": list(_CURVE.values())})
    widths = reduce_camera(rows.assign(keeper_share=[0.1, 0.4]), {"skillcorner": none, "gradientsports": some})
    assert (widths["skillcorner"]["width_m"], widths["skillcorner"]["why"]) == (None, "no match with events")
    assert widths["gradientsports"]["width_m"] == pytest.approx(42.5)
    # the goalkeeper share of the camera at that width, beside the real one: a check that decides nothing
    assert widths["gradientsports"]["keeper_share"] == {"camera": pytest.approx(0.25), "real": pytest.approx(0.15)}
    assert widths["skillcorner"]["keeper_share"] == {"camera": None, "real": None}


def test_the_goalkeeper_has_a_share_of_its_own():
    frames, windows = _made([(0, 100)], keeper=True)
    seen = np.concatenate([np.ones(200, dtype=bool), np.arange(200) < 25])
    assert possession_share(frames, windows, seen) == 1.0
    assert possession_share(frames, windows, seen, keeper=True) == 0.25


_STRETCH, _RATE = "column=coord_rsi_mean_m|axis=x", "column=coord_rsi_switch_rate_per_min|axis=x"


def _judged(**bars: float) -> dict[str, dict]:
    names = {"stretch": _STRETCH, "rate": _RATE}
    return {
        names[k]: {"family": "rsi", "bar": b, "cause": None if b < 1 else "error of a row"} for k, b in bars.items()
    }


def test_the_base_takes_the_higher_bar_of_the_two():
    got = provider_bars(
        {"skillcorner": _judged(stretch=0.3, rate=0.2), "gradientsports": _judged(stretch=0.6, rate=1.0)}
    )
    assert got["base"]["min_observed_fraction_by_construct"] == {_STRETCH: 0.6}  # the rate opens for one provider alone
    assert got["skillcorner"]["min_observed_fraction_by_construct"] == {_STRETCH: 0.3, _RATE: 0.2}


def test_a_provider_with_no_width_gets_no_bar_below_one():
    got = provider_bars({"skillcorner": _judged(stretch=0.3), "gradientsports": {}})
    for name in ("gradientsports", "base"):
        assert set(got[name]["min_observed_fraction"].values()) == {1.0}
        assert got[name]["min_observed_fraction_by_construct"] == {}


def test_the_bar_of_a_family_is_the_highest_of_its_constructs():
    def family(**bars: float) -> float:
        return provider_bars({"skillcorner": _judged(**bars)})["skillcorner"]["min_observed_fraction"]["rsi"]

    assert (family(stretch=0.3, rate=0.8), family(stretch=0.3, rate=1.0)) == (0.8, 1.0)


def test_the_base_takes_the_higher_family_bar():
    got = provider_bars({"skillcorner": _judged(stretch=0.8), "gradientsports": _judged(stretch=0.9)})
    assert {name: own["min_observed_fraction"]["rsi"] for name, own in got.items()} == {
        "base": 0.9,
        "skillcorner": 0.8,
        "gradientsports": 0.9,
    }
