"""``silly_kicks.bridge.to_frames`` against the frames that release 4.157.0 gives for the three committed matches.

Each difference has a rule of ADR-145 or ADR-146 and a count. A difference with no rule fails.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from silly_kicks.id_compat import canonical_id_series
from silly_kicks.tracking.schema import TRACKING_FRAMES_COLUMNS
from tests._typed_matches import PROVIDERS
from tests._typed_matches import frames as typed_frames

_DATA = Path(__file__).parent / "datasets"
_KEY = ["period_id", "frame_id", "who"]

#: The rows that only the bridge has: ball rows with no position, and absent players.
_NEW_ROWS = {"dfl": (0, 0), "skillcorner": (2, 7), "gradientsports": (30, 0)}

#: The columns that differ on a shared row: how many rows, and the rule.
_CHANGES = {
    "dfl": {
        "speed": (17_251, "a speed in km/h is in m/s"),
        "is_goalkeeper_source": (751, "the ball has no keeper source"),
    },
    "skillcorner": {
        "time_seconds": (7_291, "a time is the whole microsecond of the period"),
        "speed": (18_561, "a speed that the file does not have is not derived"),
        "speed_source": (18_561, "a speed that the file does not have is not derived"),
        "ball_state": (18_607, "a ball state that the file does not have is missing"),
        "visibility": (809, "the ball has its detection flag"),
    },
    "gradientsports": {
        "z": (9_680, "a player has no height"),
        "z_source": (10_090, "a height of the ball is an estimate"),
        "speed": (720, "a speed that the file has is kept"),
        "speed_source": (720, "a speed that the file has is kept"),
        "ball_state": (10_090, "a ball state that the file does not have is missing"),
        "visibility": (10_090, "each row has its detection flag"),
        "is_goalkeeper_source": (410, "the ball has no keeper source"),
    },
}

#: What each rule does: the rows it is for, the values that released wrote there (``None``: any), and whether the
#: bridge has a value.
_RULES = {
    "the ball has no keeper source": ("ball", {"native"}, False),
    "a speed that the file does not have is not derived": ("all", None, False),
    "a speed in km/h is in m/s": ("all", None, True),
    "a speed that the file has is kept": ("players", set(), True),
    "a ball state that the file does not have is missing": ("all", {"alive"}, False),
    "the ball has its detection flag": ("ball", set(), True),
    "each row has its detection flag": ("all", set(), True),
    "a player has no height": ("players", {0.0}, False),
    "a height of the ball is an estimate": ("all", {"measured"}, True),
    "a time is the whole microsecond of the period": ("all", None, True),
}


def _keyed(frames):
    ids = canonical_id_series(frames["player_id"]).astype(object)
    return frames.assign(who=ids.where(~frames["is_ball"], "ball"), team_id=canonical_id_series(frames["team_id"]))


@pytest.fixture(scope="module", params=PROVIDERS)
def match(request):
    """The provider, the released frames, the bridged frames, and the rows of both side by side."""
    released = _keyed(pd.read_parquet(_DATA / "bridge" / f"{request.param}.parquet"))
    bridged = _keyed(typed_frames(request.param))
    sides = [f.assign(place=np.arange(len(f))) for f in (released, bridged)]
    rows = sides[0].merge(sides[1], on=_KEY, how="outer", suffixes=("_old", "_new"), indicator="side", validate="1:1")
    return request.param, released, bridged, rows


def test_no_released_row_is_lost_and_each_new_row_has_no_position(match):
    provider, _, _, rows = match
    new = rows[rows["side"].eq("right_only")]
    ball = new["who"].eq("ball")
    assert not rows["side"].eq("left_only").any()
    assert (int(ball.sum()), int((~ball).sum())) == _NEW_ROWS[provider]
    assert new[["x_new", "y_new"]].isna().all(axis=None)


def test_the_rows_of_a_frame_keep_their_order(match):
    _, _, _, rows = match
    places = rows[rows["side"].eq("both")].groupby(["period_id", "frame_id"])[["place_old", "place_new"]].rank()
    assert places["place_old"].equals(places["place_new"])


def test_each_difference_has_its_rule_and_its_count(match):
    """The position is in no rule: it is equal in each bit."""
    provider, _, _, rows = match
    shared = rows[rows["side"].eq("both")]
    found = {}
    for column in [c for c in TRACKING_FRAMES_COLUMNS if c not in ("game_id", "period_id", "frame_id", "player_id")]:
        old, new = shared[f"{column}_old"].astype(object), shared[f"{column}_new"].astype(object)
        differs = ~((old.isna() & new.isna()) | (old == new).fillna(False).astype(bool))
        if not differs.any():
            continue
        _, rule = _CHANGES[provider].get(column, (0, None))
        assert rule, f"{column}: {int(differs.sum())} rows differ and no rule says so"
        found[column] = (int(differs.sum()), rule)
        rows_of_the_rule, made, has_value = _RULES[rule]
        ball = shared.loc[differs, "who"].eq("ball")
        assert {"ball": ball.all(), "players": not ball.any(), "all": True}[rows_of_the_rule], (column, rule)
        assert made is None or set(old[differs].dropna()) == made, (column, rule)
        assert new[differs].notna().eq(has_value).all(), (column, rule)
    assert found == _CHANGES[provider]


def test_a_dfl_speed_is_the_released_value_in_metres_per_second(match):
    provider, _, _, rows = match
    if provider == "dfl":
        np.testing.assert_allclose(rows["speed_new"], rows["speed_old"] / 3.6, rtol=1e-6)


def test_a_skillcorner_time_moves_in_its_last_bits_only(match):
    _, _, _, rows = match
    both = rows[rows["side"].eq("both")]
    np.testing.assert_allclose(both["time_seconds_new"], both["time_seconds_old"], rtol=0, atol=1e-12)


def test_the_counts_above_are_the_counts_of_one_form():
    """Other counts are other frames: give ``FRAMES_FORM`` a new value with them, so that no stored result stays."""
    from scripts._loader_pining import FRAMES_FORM

    assert FRAMES_FORM == "typed-2"


def test_the_match_has_its_text_id(match):
    provider, released, bridged, _ = match
    expected = {"dfl": "DFL-MAT-J03WMX", "skillcorner": "1886347", "gradientsports": "99998"}[provider]
    assert set(bridged["game_id"]) == {expected}
    assert set(released["game_id"].astype(str)) == {expected.removeprefix("DFL-MAT-")}
