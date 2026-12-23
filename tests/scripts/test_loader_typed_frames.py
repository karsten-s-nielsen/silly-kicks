"""The loader's frames of DFL, SkillCorner and Gradient Sports: the typed tables through the bridge (ADR-145)."""

from __future__ import annotations

import functools
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

import scripts._loader_pining as lp
from scripts._typed_store import STORE_FILE
from silly_kicks.bridge import to_actions, to_frames
from silly_kicks.id_compat import ids_match
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.tracking import GoalkeeperClampWarning, infer_ball_carrier, link_actions_to_frames
from tests._typed_matches import DFL_OFF_PLAYER, FILES, by_event, dfl_slice_with_false_mark, tables

_FRAME = ["period_id", "frame_id"]

_PATHS = {"idsse": FILES["dfl"], **{p: FILES[p] for p in ("skillcorner", "gradientsports")}}
_MATCH = {"idsse": "DFL-MAT-J03WMX", "skillcorner": "1886347", "gradientsports": "99998"}
_PROVIDERS = sorted(_PATHS)


def _build(provider, limit=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lp._build_match(provider, _MATCH[provider], _PATHS[provider], limit)


_built = functools.cache(_build)  # for the tests that only read


def _raw_frames(monkeypatch, provider, limit=None) -> pd.DataFrame:
    """The frames as they go into the smoothing step."""
    monkeypatch.setattr(lp, "_preprocess", lambda frames, *, with_velocity=True: frames)
    return _build(provider, limit)[1]


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_the_ids_of_the_frames_have_the_form_of_the_actions(provider):
    actions, frames, home, *_ = _built(provider)
    assert type(frames["game_id"].iloc[0]) is type(actions["game_id"].iloc[0])
    assert set(frames["game_id"]) == set(actions["game_id"])
    assert frames["game_id"].dtype == object and actions["game_id"].dtype == object  # id form 1 (ADR-146)
    for column in ("team_id", "player_id"):
        of_the_frames, of_the_actions = (set(t[column].dropna()) for t in (frames, actions))
        assert of_the_frames & of_the_actions, column  # equal as values and as types
    assert ids_match(frames["team_id"], home).any()


def test_the_skillcorner_actions_come_from_the_typed_tables_and_read_no_tracking_file():
    """One path for the load with frames and the load of the events alone (ADR-146)."""
    events_alone = {role: path for role, path in _PATHS["skillcorner"].items() if role != "tracking"}
    actions, home = lp._skillcorner_actions(events_alone)
    pd.testing.assert_frame_equal(actions, to_actions(tables("skillcorner")), check_exact=True)
    pd.testing.assert_frame_equal(actions, _built("skillcorner")[0], check_exact=True)
    assert home == _built("skillcorner")[2]


def test_the_skillcorner_actions_of_a_full_load_get_its_frames(monkeypatch):
    """With no frames no restart has the time of its kick, and no table says why. The public slice shows no kick."""
    given = []

    def spy(typed, frames=None):
        given.append(frames)
        return to_actions(typed, frames)

    monkeypatch.setattr("silly_kicks.bridge.to_actions", spy)
    built = _build("skillcorner")
    lp._skillcorner_actions(_PATHS["skillcorner"])
    assert len(given[0]) == len(built[1]) and given[1] is None


@pytest.mark.parametrize("provider", ["skillcorner", "gradientsports"])  # the DFL slice has five such actions
def test_the_actor_of_an_action_joins_the_carrier_of_its_frame_by_value(provider):
    """With ids of two forms, or of two id spaces, no actor is the carrier and no two teams are equal."""
    actions, frames, *_ = _built(provider)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the tracking is a part of the match
        pointers, _ = link_actions_to_frames(actions, frames)
    carrier = infer_ball_carrier(frames)[["period_id", "frame_id", "ball_carrier_player_id", "ball_carrier_team_id"]]
    on_ball = actions[actions["type_id"].isin([spadlconfig.actiontype_id[t] for t in ("pass", "dribble", "shot")])]
    linked = on_ball.merge(pointers[["action_id", "frame_id"]].dropna().astype("int64"), on="action_id")
    linked = linked.merge(carrier, on=["period_id", "frame_id"]).dropna(subset=["ball_carrier_player_id"])
    assert len(linked) > 50
    assert (linked["player_id"].astype(object) == linked["ball_carrier_player_id"].astype(object)).any()
    same_team = linked["team_id"].astype(object) == linked["ball_carrier_team_id"].astype(object)
    assert 0 < same_team.mean() < 1


def test_an_id_column_has_one_form():
    """Integers where each id of the column is one; text in the whole column where one id is not."""
    frames = pd.DataFrame(
        {"game_id": ["7", "7", "7"], "player_id": ["10", "x-11", None], "team_id": ["1", "2", None]}, dtype=object
    ).astype({"team_id": "category"})
    out = lp._with_action_ids(frames)
    assert out["game_id"].tolist() == [7, 7, 7]
    assert out["player_id"].tolist() == ["10", "x-11", None]
    assert str(out["team_id"].dtype) == "category" and out["team_id"].cat.categories.tolist() == [1, 2]
    assert out["team_id"].isna().tolist() == [False, False, True]


@pytest.mark.repo_guard
@pytest.mark.parametrize("provider", _PROVIDERS)
def test_each_player_row_has_a_direction_and_no_converter_is_called(provider):
    _actions, frames, home, *_ = _built(provider)
    players = frames[~frames["is_ball"]]
    at_home = ids_match(players["team_id"], home)
    assert set(players.loc[at_home, "team_attacking_direction"]) == {"ltr"}
    assert set(players.loc[~at_home, "team_attacking_direction"]) == {"rtl"}
    assert "convert_to_frames" not in inspect.getsource(lp)


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_the_limit_takes_the_first_frames_that_hold_a_player_record(monkeypatch, provider):
    whole = _raw_frames(monkeypatch, provider)
    capped = _raw_frames(monkeypatch, provider, limit=50)
    with_players = whole.loc[~whole["is_ball"], _FRAME].drop_duplicates()
    assert len(with_players) > 50  # the limit has something to cut
    expected = whole.merge(with_players.sort_values(_FRAME).head(50), on=_FRAME)
    pd.testing.assert_frame_equal(
        capped.drop(columns=["stoppage_state", "stoppage_source"]),
        expected.drop(columns=["stoppage_state", "stoppage_source"]),
    )


def test_the_limit_does_not_count_a_frame_that_shows_nobody():
    frames = pd.DataFrame({"period_id": 1, "frame_id": [0, 1, 2, 2, 3], "is_ball": [True, True, False, True, False]})
    assert lp._capped(frames, 1)["frame_id"].tolist() == [2, 2]
    assert lp._capped(frames, 9)["frame_id"].tolist() == [2, 2, 3]
    assert lp._capped(frames, None) is frames


@pytest.mark.parametrize(
    ("provider", "source"),
    [("idsse", {"ball_state"}), ("skillcorner", {"events", "period_edge"}), ("gradientsports", {"events"})],
)
def test_the_stoppage_columns_come_from_the_released_source(provider, source):
    frames = _built(provider)[1]
    assert frames["stoppage_state"].notna().all()
    assert set(frames["stoppage_source"]) & source
    assert ("ball_state" in set(frames["stoppage_source"])) == (provider == "idsse")


def test_the_place_of_an_action_is_the_place_of_the_ball_in_its_frame():
    """On a pitch of 104 m: a wrong pitch size, a turned y or a wrong direction makes the distance large."""
    actions, frames, home, *_ = _built("skillcorner")
    links, _report = link_actions_to_frames(actions, frames)
    links = links.dropna(subset=["frame_id"]).astype({"frame_id": "int64"})
    ball = frames.loc[frames["is_ball"], [*_FRAME, "x", "y"]]
    at = links.merge(actions[["action_id", "period_id", "team_id", "start_x", "start_y"]], on="action_id")
    at = at.merge(ball, on=_FRAME).dropna(subset=["x"])
    away = ~ids_match(at["team_id"], home).to_numpy()
    assert 0 < away.sum() < len(at)  # both teams: the frame holds the home team's direction, an action its own
    x, y = np.where(away, 105.0 - at["x"], at["x"]), np.where(away, 68.0 - at["y"], at["y"])
    assert np.median(np.hypot(at["start_x"] - x, at["start_y"] - y)) < 2.0


@pytest.mark.parametrize("cached", [True, False])
def test_the_typed_tables_are_stored_in_the_folder_of_the_match(monkeypatch, tmp_path, cached):
    seen = []
    monkeypatch.setattr(lp, "_download_artifacts", lambda *a, **k: {})
    monkeypatch.setattr(lp, "_build_match", lambda *a, store, **k: seen.append(store))
    cache = tmp_path / "cache" if cached else None
    lp._build_match_with_retry("skillcorner", "7", {}, "token", "url", None, cache_dir=cache)
    assert seen == [tmp_path / "cache" / "skillcorner" / "7" if cached else None]


# --------------------------------------------------------------------------------------
# The geometry gate and the three warnings
# --------------------------------------------------------------------------------------
def _made_frames(*, keepers=("h0", "a0"), **position) -> pd.DataFrame:
    """Two teams of three players and the ball in 1,000 frames, on the pitch; ``position`` changes the ball's x."""
    ids = ["h0", "h1", "h2", "a0", "a1", "a2", None]
    one = pd.DataFrame(
        {
            "player_id": ids,
            "team_id": [None if i is None else i[0] for i in ids],
            "is_ball": [i is None for i in ids],
            "is_goalkeeper": [i in keepers for i in ids],
            "x": [8.0, 30.0, 50.0, 97.0, 70.0, 60.0, 52.5],
            "y": 34.0,
        }
    )
    n = np.repeat(np.arange(1_000), len(ids))
    frames = pd.concat([one] * 1_000, ignore_index=True)
    frames = frames.assign(game_id="7", period_id=1, frame_id=n, time_seconds=n / 10)
    # a keeper moves away from the goal, so that no keeper stands at one distance in many frames
    frames["x"] += np.where(frames["is_goalkeeper"], n * 0.02, 0.0) * np.where(frames["team_id"].eq("h"), 1.0, -1.0)
    for frame_id, x in position.get("ball", {}).items():
        frames.loc[frames["is_ball"] & frames["frame_id"].eq(frame_id), "x"] = x
    return frames


def _load_made(monkeypatch, provider, frames) -> tuple:
    """The frame half of ``provider``'s build on made frames."""
    monkeypatch.setattr(lp, "typed_tables", lambda *a, **k: {})
    monkeypatch.setattr("silly_kicks.bridge.to_frames", lambda tables: frames.copy())
    monkeypatch.setattr(lp, "_preprocess", lambda f, *, with_velocity=True: f)
    for actions_of in ("_idsse_actions", "_gradientsports_actions", "_skillcorner_actions"):
        monkeypatch.setattr(lp, actions_of, lambda *a, **k: (pd.DataFrame(), "h"))
    if provider == "gradientsports":
        return lp._build_gradientsports({}, None)
    if provider == "idsse":
        return lp._build_idsse({}, None)
    return lp._build_skillcorner({}, "7", None)


def test_a_match_over_the_limit_stays_refused_with_ball_rows_of_no_position(monkeypatch):
    """One ball in 1,000 is far off the pitch: over the limit of 0.0005, and under it in a share of all rows."""
    frames = _made_frames(ball={500: 130.0})
    nobody = frames[frames["is_ball"]].assign(x=np.nan, y=np.nan)
    later = [nobody.assign(frame_id=nobody["frame_id"] + 1_000 * k) for k in range(1, 4)]
    reports = []
    for made in (frames, pd.concat([frames, *later], ignore_index=True)):
        with pytest.warns(UserWarning, match="off-pitch"):
            reports.append(_load_made(monkeypatch, "skillcorner", made)[3])
    assert reports[0] == reports[1]
    assert reports[0].geometry_excluded and reports[0].ball_off_pitch_rate == pytest.approx(0.001)
    assert "ball" in reports[0].geometry_reason


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_a_clean_match_gives_no_warning(monkeypatch, provider):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _load_made(monkeypatch, provider, _made_frames())


@pytest.mark.parametrize("provider", _PROVIDERS)
def test_a_team_with_no_keeper_warns_for_each_provider(monkeypatch, provider):
    with pytest.warns(UserWarning, match="keeper count: 1 team"):
        _load_made(monkeypatch, provider, _made_frames(keepers=("h0",)))


def test_a_keeper_held_at_one_distance_warns_on_gradient_sports(monkeypatch):
    frames = _made_frames()
    held = frames["player_id"].eq("h0")
    frames.loc[held, "x"] = frames.loc[held, "x"].add(15.0).clip(upper=27.5)
    with pytest.warns(GoalkeeperClampWarning):
        _load_made(monkeypatch, "gradientsports", frames)


def test_a_capped_dfl_load_gives_the_times_of_the_full_match():
    """The actions take their times from the frames of the whole match, before the cap (ADR-147)."""
    whole, capped = _built("idsse"), _build("idsse", limit=100)
    assert capped[1]["frame_id"].nunique() < whole[1]["frame_id"].nunique()  # the cap cut frames
    pd.testing.assert_frame_equal(capped[0], whole[0], check_exact=True)
    # the other side: the capped frames themselves give other times
    assert not to_actions(tables("dfl"), capped[1])["time_seconds"].equals(whole[0]["time_seconds"])


@pytest.mark.parametrize("built", [False, True], ids=["real_read", "built_false_mark"])
def test_the_library_path_and_the_loader_give_the_same_dfl_times(monkeypatch, built):
    """``to_actions(tables, to_frames(tables))`` is what the loader gives, the DFL ``xg`` of the loader aside: on the
    real read of the slice, and on the built input with a false mark, where the read alone is replaced (ADR-144)."""
    real = _built("idsse")[0]  # before the read is replaced: the cache holds the real read only
    given = dfl_slice_with_false_mark() if built else tables("dfl")
    if built:
        monkeypatch.setattr(lp, "typed_tables", lambda provider, paths, *, store: given)
    loaded = _build("idsse")[0] if built else real
    library = to_actions(given, to_frames(given))
    assert loaded["time_source"].eq("elastic").any()  # non-vacuity
    pd.testing.assert_frame_equal(loaded.drop(columns="xg"), library, check_exact=True)
    if built:  # the built input proves itself: the seam moves a time and a mark of the loader's actions
        for column in ("time_seconds", "time_source"):
            assert by_event(loaded, column) != by_event(real, column), column


def test_the_loader_frames_hold_no_row_that_the_mark_puts_off_the_pitch(monkeypatch):
    """The loader's frames go through ``on_pitch_view`` (ADR-144): a player whom the typed mark puts off the pitch has
    no row in them. ``_frames_of`` gives the frames of each tracking provider; the read alone is replaced."""

    def loaded_frames(typed):
        monkeypatch.setattr(lp, "typed_tables", lambda provider, paths, *, store: typed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return lp._build_idsse(FILES["dfl"], None)[1]

    marked, kept = loaded_frames(dfl_slice_with_false_mark()), loaded_frames(tables("dfl"))
    his = int(ids_match(kept["player_id"], DFL_OFF_PLAYER).sum())
    assert his > 0  # the other side: with no false mark the loader's frames hold the player's rows
    assert not ids_match(marked["player_id"], DFL_OFF_PLAYER).any()
    assert len(kept) - len(marked) == his  # and no other row goes


def test_a_dfl_load_from_a_store_gives_the_actions_of_a_load_without_one(tmp_path):
    """A miss, a hit and no store give the same actions (``_typed_store.py``: no result depends on whether there is a
    store). The slice has positions and no ``FinalWhistle``: the hit reads it from its one read too."""

    def load(store):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return lp._build_match("idsse", _MATCH["idsse"], _PATHS["idsse"], None, store=store)[0]

    miss, hit = load(tmp_path), load(tmp_path)
    assert [file.name for file in tmp_path.iterdir()] == [STORE_FILE]  # the first load stored the tables
    pd.testing.assert_frame_equal(miss, _built("idsse")[0], check_exact=True)
    pd.testing.assert_frame_equal(hit, miss, check_exact=True)
