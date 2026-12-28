"""``add_detection_coverage``: the share of the players that the camera saw, for the linked frame of each action.

A provider can give a position that no camera saw. Such a row has ``visibility`` False. One toy frame has two teams of
10 outfield players and a keeper, and the ball. The home team is ``1`` and the away team is ``2``.
"""

import numpy as np
import pandas as pd
import pytest

from silly_kicks import tracking
from silly_kicks.tracking import DETECTION_COVERAGE_SOURCE_VALUES, add_detection_coverage, link_actions_to_frames
from silly_kicks.tracking._run_features import _default_families

_SHARES = ["detected_share_own_outfield", "detected_share_opponent_outfield"]
_KEEPERS = ["own_keeper_detected", "opponent_keeper_detected"]
_ANSWERS = [*_SHARES, *_KEEPERS, "actor_detected", "ball_detected"]
_COLUMNS = [*_ANSWERS, "detection_coverage_source"]


def _frame(provider="skillcorner", *, game=1, seen=(10, 10), frame_id=0) -> pd.DataFrame:
    """One frame of a match. ``seen``: how many outfield players of the home team and of the away team the camera saw,
    the first ones. The camera saw both keepers and the ball."""
    rows = [
        {"team_id": team, "player_id": 100 * team + n, "is_goalkeeper": n == 0, "visibility": n <= seen[team - 1]}
        for team in (1, 2)
        for n in range(11)
    ]
    rows.append({"team_id": None, "player_id": None, "is_goalkeeper": False, "visibility": True})
    frame = pd.DataFrame(rows).astype({"team_id": "Int64", "player_id": "Int64", "visibility": "boolean"})
    if provider not in ("skillcorner", "gradientsports"):
        frame["visibility"] = pd.array([None] * len(frame), dtype="boolean")
    return frame.assign(
        game_id=game,
        period_id=1,
        frame_id=frame_id,
        time_seconds=frame_id / 10,
        frame_rate=10.0,
        is_ball=frame["team_id"].isna(),
        x=np.linspace(5.0, 100.0, len(frame)),
        y=34.0,
        source_provider=provider,
    )


def _actions(*teams, game=1, at=0.0) -> pd.DataFrame:
    """One action of each team, by its outfield player 5."""
    return pd.DataFrame(
        {
            "game_id": game,
            "action_id": np.arange(len(teams)),
            "period_id": 1,
            "time_seconds": at,
            "team_id": pd.array(teams, dtype="Int64"),
            "player_id": pd.array([None if team is None else 100 * team + 5 for team in teams], dtype="Int64"),
        }
    )


def _values(out: pd.DataFrame, columns=_ANSWERS) -> list[list]:
    """The rows of ``columns``, with None for a missing value."""
    return [[None if pd.isna(v) else v for v in row] for row in out[columns].astype(object).to_numpy().tolist()]


def test_seven_of_ten_outfield_players_give_a_share_of_0_7_for_each_side():
    """The two sides are those of the acting team, for a home action and for an away action."""
    out = add_detection_coverage(_actions(1, 2), _frame(seen=(7, 4)))
    assert _values(out) == [[0.7, 0.4, True, True, True, True], [0.4, 0.7, True, True, False, True]]
    assert out["detection_coverage_source"].tolist() == ["provider_flag"] * 2


def test_the_columns_come_after_the_actions_with_their_types():
    actions = _actions(1, 2).set_index(pd.Index([7, 3]))
    out = add_detection_coverage(actions, _frame())
    pd.testing.assert_frame_equal(out[actions.columns], actions)
    assert out.columns.tolist() == [*actions.columns, *_COLUMNS]
    assert [str(t) for t in out[_ANSWERS].dtypes] == ["float64"] * 2 + ["boolean"] * 4


@pytest.mark.parametrize(
    ("change", "column"),
    [
        (lambda f: f["player_id"].eq(105), "actor_detected"),
        (lambda f: f["is_ball"], "ball_detected"),
        (lambda f: f["player_id"].eq(100), "own_keeper_detected"),
        (lambda f: f["player_id"].eq(200), "opponent_keeper_detected"),
    ],
)
def test_a_row_with_no_flag_or_with_no_place_is_not_seen(change, column):
    frame = _frame()
    rows = change(frame).fillna(False).astype(bool)
    for unseen in ({"visibility": False}, {"visibility": pd.NA}, {"x": np.nan}, {"y": np.nan}):
        out = add_detection_coverage(
            _actions(1), frame.assign(**{c: frame[c].mask(rows, v) for c, v in unseen.items()})
        )
        share = 0.9 if column == "actor_detected" else 1.0
        expected = dict.fromkeys(_ANSWERS, True) | {_SHARES[0]: share, _SHARES[1]: 1.0, column: False}
        assert _values(out) == [list(expected.values())], unseen


def test_two_keeper_rows_of_a_team_give_a_missing_keeper_and_the_same_share():
    frame = _frame(seen=(7, 10))
    second = frame[frame["player_id"].eq(100).fillna(False)].assign(player_id=199)
    out = add_detection_coverage(_actions(1), pd.concat([frame, second], ignore_index=True))
    assert _values(out) == [[0.7, 1.0, None, True, True, True]]


def test_a_team_with_no_outfield_row_has_a_missing_share():
    frame = _frame()
    own = frame["team_id"].eq(1).fillna(False) & ~frame["is_goalkeeper"]
    assert _values(add_detection_coverage(_actions(1), frame[~own])) == [[None, 1.0, True, True, None, True]]


@pytest.mark.parametrize("provider", ["sportec", "metrica"])
def test_a_provider_that_sees_each_player_gives_all_seen(provider):
    frame = _frame(provider)
    out = add_detection_coverage(_actions(1), frame)
    assert _values(out) == [[1.0, 1.0, True, True, True, True]]
    assert out["detection_coverage_source"].tolist() == ["all_seen"]
    no_place = frame.assign(x=frame["x"].mask(frame["player_id"].eq(103).fillna(False)))
    out = add_detection_coverage(_actions(1), no_place)
    assert _values(out) == [[0.9, 1.0, True, True, True, True]]  # a player with a row and no place


def test_a_picture_of_statsbomb_360_has_no_share_and_says_whom_it_lists():
    picture = _frame("snapshot")
    picture = picture[~picture["player_id"].isin([100, 107]).fillna(False)]
    out = add_detection_coverage(_actions(1), picture)
    assert _values(out) == [[None, None, None, True, True, True]]
    assert out["detection_coverage_source"].tolist() == ["freeze_frame"]


@pytest.mark.parametrize(
    ("provider", "at", "source"),
    [("skillcorner", 60.0, "unlinked"), ("a_new_provider", 0.0, "provider_not_classified")],
)
@pytest.mark.filterwarnings("ignore::UserWarning")  # the linker names the low coverage
def test_with_no_frame_or_with_an_unknown_provider_each_answer_is_missing(provider, at, source):
    out = add_detection_coverage(_actions(1, at=at), _frame(provider))
    assert _values(out) == [[None] * 6]
    assert out["detection_coverage_source"].tolist() == [source]


def test_an_action_with_no_team_keeps_its_answer_for_the_ball_and_the_actor():
    actions = _actions(1, 1).assign(player_id=pd.array([105, None], dtype="Int64"))
    actions["team_id"] = pd.array([None, 1], dtype="Int64")
    out = add_detection_coverage(actions, _frame(seen=(7, 10)))
    assert _values(out) == [[None, None, None, None, True, True], [0.7, 1.0, True, True, None, True]]


def test_each_match_of_a_table_has_the_answer_of_its_own_provider():
    """The two matches have the same ids of frames, players and actions."""
    actions = pd.concat([_actions(1, game=1), _actions(1, game=2), _actions(1, game=3)], ignore_index=True)
    frames = [_frame("gradientsports", game=1, seen=(7, 4)), _frame("sportec", game=2), _frame(game=3, seen=(2, 3))]
    out = add_detection_coverage(actions, pd.concat(frames, ignore_index=True))
    assert _values(out, _SHARES) == [[0.7, 0.4], [1.0, 1.0], [0.2, 0.3]]
    assert out["detection_coverage_source"].tolist() == ["provider_flag", "all_seen", "provider_flag"]


def test_a_flag_that_is_missing_in_every_row_raises():
    frame = _frame().assign(visibility=pd.array([None] * 23, dtype="boolean"))
    with pytest.raises(ValueError, match="the pipeline discarded it"):
        add_detection_coverage(_actions(1), frame)


def test_the_links_of_the_caller_say_which_frame_an_action_reads():
    actions = _actions(1, 1).assign(time_seconds=[0.0, 0.1])
    frames = pd.concat([_frame(seen=(7, 10)), _frame(seen=(2, 10), frame_id=1)], ignore_index=True)
    links, _report = link_actions_to_frames(actions, frames)
    assert _values(add_detection_coverage(actions, frames, links=links), _SHARES[:1]) == [[0.7], [0.2]]
    turned = links.assign(frame_id=links["frame_id"].to_numpy()[::-1])
    assert _values(add_detection_coverage(actions, frames, links=turned), _SHARES[:1]) == [[0.2], [0.7]]


def test_the_producer_runs_it_by_default():
    assert "add_detection_coverage" in _default_families()
    actions, frame = _actions(1), _frame(seen=(7, 4))
    out, report = tracking.run_tracking_features(actions, frame, families=["add_detection_coverage"])
    assert report.family_status == {"add_detection_coverage": "ran"}
    pd.testing.assert_frame_equal(out[_COLUMNS], add_detection_coverage(actions, frame)[_COLUMNS])


def test_the_source_has_a_closed_list_of_words():
    assert DETECTION_COVERAGE_SOURCE_VALUES == (
        "provider_flag",
        "all_seen",
        "freeze_frame",
        "unlinked",
        "provider_not_classified",
    )
