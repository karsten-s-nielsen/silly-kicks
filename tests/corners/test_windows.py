"""TF-46 add_corner_windows: TF-79 timing + winner + diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.corners import CORNER_WINDOW_COLUMNS, add_corner_windows


def _corner(source="spadl_corner", t_kick=100.0, period=1):
    return pd.DataFrame(
        {
            "game_id": ["g1"],
            "corner_id": [0],
            "period_id": [period],
            "t_kick": [t_kick],
            "attacking_team_id": ["tA"],
            "corner_side": pd.Series(["left"], dtype="category"),
            "kick_x": [104.5],
            "kick_y": [1.0],
            "corner_kind": pd.Series(["direct"], dtype="category"),
            "corner_source": pd.Series([source], dtype="category"),
        }
    )


def _frames():
    return pd.DataFrame(
        {
            "frame_id": [5, 5],
            "period_id": [1, 1],
            "time_seconds": [100.5, 100.5],
            "player_id": ["pW", "pX"],
            "team_id": ["tW", "tX"],
        }
    )


def _contacts(frame_id=5, t=100.5, player="pW", period=1):
    return pd.DataFrame(
        {
            "period_id": [period],
            "frame_id": [frame_id],
            "time_seconds": [t],
            "player_id": [player],
            "contact_source": pd.Series(["velocity_break"], dtype="object"),
        }
    )


def _no_contacts():
    return pd.DataFrame(
        {
            "period_id": pd.Series([], dtype="int64"),
            "frame_id": pd.Series([], dtype="int64"),
            "time_seconds": pd.Series([], dtype="float64"),
            "player_id": pd.Series([], dtype="object"),
            "contact_source": pd.Series([], dtype="object"),
        }
    )


def test_target_uses_first_contact_plus_lead_when_resolved():
    out = add_corner_windows(_corner(), _frames(), _contacts())
    r = out.iloc[0]
    assert r["target_snapshot_source"] == "first_contact"
    assert r["first_contact_time"] == 100.5
    assert r["t_target"] == min(100.5 + 1.0, 100.0 + 2.0)  # 101.5
    assert r["t_init"] == 98.0
    assert r["t_outcome"] == 106.0


def test_winner_team_resolved_from_frames():
    out = add_corner_windows(_corner(), _frames(), _contacts(player="pW"))
    r = out.iloc[0]
    assert r["winner_player_id"] == "pW"
    assert r["winner_team_id"] == "tW"


def test_winner_team_comes_from_the_corner_s_own_game():
    """Fails when the winner's team comes from another game: two games share frame 5 and player pW, who plays for
    tO in game g2 (listed first) and for tW in game g1, the corner's game."""
    frames = pd.concat(
        [_frames().assign(game_id="g2", team_id=["tO", "tX"]), _frames().assign(game_id="g1")], ignore_index=True
    )
    r = add_corner_windows(_corner(), frames, _contacts()).iloc[0]
    assert r["winner_player_id"] == "pW"
    assert r["winner_team_id"] == "tW"


@pytest.mark.parametrize(
    ("change", "shown"),
    [
        ({}, True),
        ({"period_id": 2}, False),
        ({"game_id": "g2"}, False),
        ({"time_seconds": 99.0}, False),
        ({"time_seconds": 107.0}, False),
    ],
    ids=["shown", "no_frame_of_the_period", "no_frame_of_the_game", "frames_end_before_the_kick", "frames_start_after"],
)
def test_a_corner_that_no_frame_shows_has_no_target(change, shown):
    """The window goes from 100 s to 106 s. Where no frame shows it, nothing shows that no player touched the ball."""
    frames = _frames().assign(**change)
    r = add_corner_windows(_corner(), frames, _no_contacts()).iloc[0]
    assert r["target_snapshot_source"] == ("kick_plus_2s" if shown else "first_contact_not_known")
    assert pd.isna(r["t_target"]) != shown
    # A SkillCorner target is the cap by rule and not by a contact, so it stays.
    r = add_corner_windows(_corner(source="skillcorner_gi"), frames, _no_contacts()).iloc[0]
    assert (r["t_target"], r["target_snapshot_source"]) == (102.0, "kick_plus_2s")


@pytest.mark.parametrize(
    ("corner", "frames"),
    [
        (_corner().assign(period_id=np.nan), _frames()),
        (_corner(), _frames().assign(time_seconds=np.nan)),
        (_corner(), _frames().drop(columns="time_seconds")),
        (_corner(), pd.DataFrame()),
    ],
    ids=["corner_with_no_period", "frames_with_no_time", "no_time_column", "no_frames"],
)
def test_a_window_with_no_time_to_compare_has_no_target(corner, frames):
    r = add_corner_windows(corner, frames, _no_contacts()).iloc[0]
    assert r["target_snapshot_source"] == "first_contact_not_known"
    assert pd.isna(r["t_target"])


def test_fallback_to_kick_plus_2s_when_no_contact():
    out = add_corner_windows(_corner(), _frames(), _no_contacts())
    r = out.iloc[0]
    assert r["target_snapshot_source"] == "kick_plus_2s"
    assert r["t_target"] == 102.0
    assert pd.isna(r["winner_team_id"])  # no GI fallback
    assert pd.isna(r["winner_player_id"])
    assert pd.isna(r["first_contact_time"])


def _pictures(*times, team="tA"):
    """One picture of a player of ``team`` at each time."""
    n = len(times)
    return pd.DataFrame(
        {
            "frame_id": range(n),
            "period_id": [1] * n,
            "time_seconds": times,
            "player_id": [str(i) for i in range(n)],
            "team_id": [team] * n,
        }
    )


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        ((100.0, 101.1, 102.0, 102.9), (100.0, 102.0)),  # the later picture that is nearest to the cap
        ((100.0, 101.0), (100.0, 101.0)),  # exactly 1 s from the cap
        ((100.0,), (100.0, np.nan)),  # the picture of the kick is never read two times
        ((100.0, 100.9, 103.1), (100.0, np.nan)),  # more than 1 s from the cap
        ((99.0, 102.0), (np.nan, 102.0)),  # no picture of the kick
    ],
)
def test_a_statsbomb_corner_has_the_picture_of_the_kick_and_a_later_one_near_the_cap(times, expected):
    frames = pd.concat([_pictures(*times), _pictures(100.0, 102.0, team="tB")], ignore_index=True)
    r = add_corner_windows(_corner(source="sb360_event"), frames, _no_contacts()).iloc[0]
    np.testing.assert_array_equal([r["t_init"], r["t_target"]], expected)
    assert (r["target_snapshot_source"] == "sb360_event") == np.isfinite(expected[1])
    assert pd.isna(r["winner_team_id"]) and pd.isna(r["first_contact_time"])


def test_the_kickers_own_contact_is_the_kick_and_not_the_first_contact():
    corner = _corner().assign(kicker_player_id="pX")
    contacts = pd.concat([_contacts(t=100.1, player="pX"), _contacts(t=100.5, player="pW")], ignore_index=True)
    r = add_corner_windows(corner, _frames(), contacts).iloc[0]
    assert (r["first_contact_time"], r["winner_player_id"]) == (100.5, "pW")
    # a stored table of an earlier release does not name the kicker
    assert add_corner_windows(_corner(), _frames(), contacts).iloc[0]["winner_player_id"] == "pX"
    alone = add_corner_windows(corner, _frames(), contacts.iloc[[0]]).iloc[0]
    assert alone["target_snapshot_source"] == "kick_plus_2s" and pd.isna(alone["winner_player_id"])


@pytest.mark.parametrize("source", ["skillcorner_restart_marker", "skillcorner_gi"])
def test_a_skillcorner_corner_has_the_cap_and_no_winner(source):
    r = add_corner_windows(_corner(source=source), _frames(), _contacts()).iloc[0]
    assert (r["t_target"], r["target_snapshot_source"]) == (102.0, "kick_plus_2s")
    assert pd.isna(r["winner_player_id"]) and pd.isna(r["first_contact_time"])


def _ball(times, places, provider="gradientsports"):
    """The ball at each time, and the players of :func:`_frames`."""
    xy = np.array(places, dtype=float)
    ball = pd.DataFrame({"frame_id": -1, "period_id": 1, "time_seconds": times, "x": xy[:, 0], "y": xy[:, 1]})
    players = _frames().assign(x=99.0, y=30.0)
    rows = pd.concat([players.assign(is_ball=False), ball.assign(is_ball=True)], ignore_index=True)
    return rows.assign(source_provider=provider)


@pytest.mark.parametrize(("lost_at", "known"), [(100.2, False), (99.9, True), (100.6, True)])
def test_a_contact_after_a_frame_with_no_ball_position_is_not_the_first_contact(lost_at, known):
    """Between the kick and the contact, another contact can be in the frame that the ball is missing from: the first
    contact is not known, so the corner has no target time (4.159.0 took the cap)."""
    frames = _ball([99.9, 100.0, 100.2, 100.5, 100.6], [(100.0, 10.0)] * 5)
    frames.loc[frames["time_seconds"].eq(lost_at) & frames["is_ball"], ["x", "y"]] = np.nan
    r = add_corner_windows(_corner(), frames, _contacts()).iloc[0]
    assert r["target_snapshot_source"] == ("first_contact" if known else "first_contact_not_known")
    assert pd.notna(r["winner_player_id"]) == known
    np.testing.assert_array_equal(r["t_target"], 101.5 if known else np.nan)


def test_frames_with_ball_rows_need_their_positions():
    """Frames with no is_ball column hold no ball row, so no ball sample with no position: the released answer. Frames
    with ball rows and no x column are refused: each ball row would have no position, and "no contact" would be a
    made answer."""
    assert add_corner_windows(_corner(), _frames(), _no_contacts()).iloc[0]["target_snapshot_source"] == "kick_plus_2s"
    with pytest.raises(ValueError, match="x"):
        add_corner_windows(_corner(), _ball([100.0], [(100.0, 10.0)]).drop(columns="x"), _no_contacts())


@pytest.mark.parametrize(
    "lost",
    [[100.2], [100.0, 100.2, 100.5, 100.6, 101.0, 102.0, 103.0, 105.0]],
    ids=["one_sample", "no_position_in_the_window"],
)
def test_a_corner_whose_first_contact_is_not_known_has_no_target_time(lost):
    """No contact is found and the ball has no position in the window: the first contact is not known. The corner has
    no target time and no first contact; a missing target time gives a missing run vector."""
    frames = _ball([99.9, 100.0, 100.2, 100.5, 100.6, 101.0, 102.0, 103.0, 105.0], [(100.0, 10.0)] * 9)
    frames.loc[frames["time_seconds"].isin(lost) & frames["is_ball"], ["x", "y"]] = np.nan
    r = add_corner_windows(_corner(), frames, _no_contacts()).iloc[0]
    assert r["target_snapshot_source"] == "first_contact_not_known"
    assert np.isnan(r["t_target"]) and np.isnan(r["first_contact_time"])
    assert pd.isna(r["winner_player_id"]) and pd.isna(r["winner_team_id"])
    assert (r["t_init"], r["t_outcome"]) == (98.0, 106.0)  # the window's start and its outcome stay


@pytest.mark.parametrize(
    ("contacts", "expected"),
    [(_contacts(), ("first_contact", 101.5, 100.5, "pW")), (_no_contacts(), ("kick_plus_2s", 102.0, np.nan, None))],
    ids=["contact", "no_contact"],
)
def test_a_corner_with_a_complete_ball_keeps_its_window(contacts, expected):
    """The ball has a position in each frame: the released answers, the first contact and the cap."""
    frames = _ball([99.9, 100.0, 100.2, 100.5, 100.6, 101.0, 102.0, 103.0, 105.0], [(100.0, 10.0)] * 9)
    r = add_corner_windows(_corner(), frames, contacts).iloc[0]
    source, t_target, t_fc, winner = expected
    assert (r["target_snapshot_source"], r["t_target"]) == (source, t_target)
    np.testing.assert_array_equal(r["first_contact_time"], t_fc)
    assert (r["winner_player_id"] == winner) if winner else pd.isna(r["winner_player_id"])


@pytest.mark.parametrize(
    ("provider", "kick", "expected"),
    [
        ("sportec", 102.0, (100.0, 104.0)),  # the window starts at the kick that the ball shows
        ("sportec", 105.5, (98.0, 102.0)),  # more than 5 s from the event: the time of the event
        ("gradientsports", 102.0, (98.0, 102.0)),  # the coded time is the time of the kick
    ],
)
def test_the_window_of_a_dfl_corner_starts_at_the_kick_of_the_ball(provider, kick, expected):
    times = np.round(np.arange(99.0, 108.0, 0.1), 1)
    way = np.clip((times - kick) * 20.0, 0.0, 30.0)  # at rest at the flag, then 20 m/s toward the goal
    frames = _ball(times, np.column_stack([104.6 - way / 5, 0.4 + way]), provider)
    contacts = _contacts(t=kick, player="pX").assign(contact_x=104.6, contact_y=0.4)
    corner = _corner().assign(kicker_player_id="pX")
    r = add_corner_windows(corner, frames, contacts).iloc[0]
    assert (r["t_init"], r["t_target"]) == pytest.approx(expected)
    assert r["t_outcome"] == 106.0  # the shots of a corner are counted from the event
    np.testing.assert_array_equal(r["t_kick_ball"], kick if expected[0] == 100.0 else np.nan)


def test_a_ball_that_stays_at_the_flag_shows_no_kick():
    frames = _ball(np.arange(99.0, 108.0, 0.5), [(104.6, 0.4)] * 18, "sportec")
    contacts = _contacts(t=102.0, player="pX").assign(contact_x=104.6, contact_y=0.4)
    assert add_corner_windows(_corner().assign(kicker_player_id="pX"), frames, contacts).iloc[0]["t_init"] == 98.0


def test_first_possession_diagnostic_column_emitted():
    out = add_corner_windows(_corner(), _frames(), _contacts())
    assert "first_possession_time" in out.columns


def test_gi_populates_first_possession_time():
    gi = pd.DataFrame({"game_id": ["g1"], "period_id": [1], "time_seconds": [100.0]})
    out = add_corner_windows(_corner(), _frames(), _contacts(), gi=gi)
    assert out.iloc[0]["first_possession_time"] == 100.0


@pytest.mark.parametrize("spelling", [1, "1", 1.0, "1.0"])
def test_a_token_period_in_any_numeric_spelling_matches_its_corner(spelling):
    """Fails when a SkillCorner token whose period is numeric text raises (4.154.0: ``int("1.0")`` raised a
    ``ValueError``) or misses its corner (ADR-141: numeric text is its number)."""
    gi = pd.DataFrame({"game_id": ["g1"], "period_id": pd.Series([spelling], dtype=object), "time_seconds": [100.0]})
    out = add_corner_windows(_corner(), _frames(), _contacts(), gi=gi)
    assert out.iloc[0]["first_possession_time"] == 100.0


def test_all_window_columns_present_and_typed():
    out = add_corner_windows(_corner(), _frames(), _contacts())
    for col in CORNER_WINDOW_COLUMNS:
        assert col in out.columns


def test_pure_does_not_mutate_inputs():
    corners, frames, contacts = _corner(), _frames(), _contacts()
    cb, fb, kb = corners.copy(deep=True), frames.copy(deep=True), contacts.copy(deep=True)
    out = add_corner_windows(corners, frames, contacts)
    pd.testing.assert_frame_equal(corners, cb)
    pd.testing.assert_frame_equal(frames, fb)
    pd.testing.assert_frame_equal(contacts, kb)
    assert out is not corners


_SPELLINGS = ("float_nan", "obj_none", "obj_nan", "ext_na", "obj_pdna")


@pytest.mark.parametrize("how", _SPELLINGS)
@pytest.mark.parametrize("col", ["period_id", "time_seconds"])
def test_a_token_with_no_period_or_time_matches_no_corner(col, how):
    """Fails when a SkillCorner token with no period or time raises (4.154.0: a ValueError or a TypeError, by the
    spelling) or changes the corner's answer (ADR-141: such a token matches no corner)."""
    gi = pd.DataFrame({"game_id": ["g1", "g1"], "period_id": [1, 1], "time_seconds": [100.0, 100.0]})
    s = gi[col].astype("float64" if how == "float_nan" else object)
    if how == "ext_na":
        s = gi[col].astype("Int64" if col == "period_id" else "Float64")
    s.iloc[1] = {"float_nan": np.nan, "obj_none": None, "obj_nan": np.nan, "ext_na": pd.NA, "obj_pdna": pd.NA}[how]
    tokens = gi.assign(**{col: s})
    expected = add_corner_windows(_corner(), _frames(), _contacts(), gi=tokens.drop(index=[1]))
    assert expected.iloc[0]["first_possession_time"] == 100.0, "the complete token must refine the corner"
    pd.testing.assert_frame_equal(add_corner_windows(_corner(), _frames(), _contacts(), gi=tokens), expected)
