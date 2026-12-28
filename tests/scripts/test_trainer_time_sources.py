"""A trainer names the time sources that it learns from (``scripts/_time_sources.py``, ``TrainerAdapter.time_sources``).

An action whose source is not named has no time, for the rows of the fit and for the rows of the owner evaluation. A
trainer also names what it does with a position that the provider estimated (``TrainerAdapter.estimated_positions``).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import _time_sources
from scripts import _toy_corpora as toy
from scripts._stages import LocalStore, make_context
from scripts._time_sources import only_named_times, time_source_metrics
from scripts.hf_jobs import registry
from silly_kicks.spadl import config as spadlconfig
from tests.scripts._stage_harness import PROV, params_from_args

#: The marks that the actions of 4.163.0 have.
_RELEASED = ("event", "derived", "kick", "reception", "elastic")
_TYPE = spadlconfig.actiontype_id

#: Per trainer: the arguments of its run beside the dataset, the type of the action that gets another mark, that mark.
_ARMS = ("--arms-json", '{"arms": {"public": ["x"]}}')
_CASES = {
    "ghost_gk": ((), "shot", "kick"),
    "ghost_outfield": ((), "shot", "kick"),
    "xshot_occurrence": (_ARMS, "shot", "kick"),
    "xcross_attempt": (("--probe-dataset", "p", *_ARMS), "cross", "kick"),
    "gk_retention": (("--provider", "skillcorner", "--variant", "skillcorner"), "goalkick", "kick"),
    "corner_routines": ((), "corner_crossed", "kick_estimated"),
}


def _game(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The frames and the actions of one toy match of the trainer."""
    if name == "ghost_gk":
        frames = toy._game_frames("100", "skillcorner", n_frames=40, seed=0, dt=1.0)
        return frames, toy._game_actions("100", n_frames=40, home=1, away=2)
    if name == "ghost_outfield":
        frames = toy.outfield_frames("100", provider="skillcorner", n_frames=25).assign(visibility=True)
        frames["time_seconds"] -= frames["time_seconds"].min()  # the actions start at 0
        return frames, toy._game_actions("100", n_frames=40, home=1, away=2)
    if name == "gk_retention":
        actions, frames = toy.gk_retention_match(100, episodes=20, rng=np.random.default_rng(7))
        return frames, actions
    if name == "corner_routines":
        return toy._corner_game("100", "skillcorner", n_corners=4, seed=0)
    frames, actions = (toy.xshot_game if name == "xshot_occurrence" else toy.xcross_game)(100)
    return frames.assign(source_provider="skillcorner", visibility=True), actions


def _staged(name: str, root):
    """One staged match of the trainer in ``root``: the first action of the case's type has the case's mark."""
    frames, actions = _game(name)
    _args, kind, mark = _CASES[name]
    actions = toy.staged_actions(actions, "skillcorner")
    actions.loc[actions.index[actions["type_id"].eq(_TYPE[kind])][0], "time_source"] = mark
    shard = root / "toy" / "shards" / toy.TOY_GENERATION / "skillcorner__100.parquet"
    actions_dir = root / "toy" / "_actions"
    shard.parent.mkdir(parents=True)
    actions_dir.mkdir()
    toy.staged_frames(frames, "str").to_parquet(shard, index=False)
    actions.to_parquet(actions_dir / shard.name, index=False)
    (root / "toy" / "home_teams.json").write_text(json.dumps({"100": "1"}), encoding="utf-8")
    return shard, actions_dir


def _name(monkeypatch, module, sources) -> None:
    if hasattr(module, "SPEC"):
        monkeypatch.setattr(module, "SPEC", dataclasses.replace(module.SPEC, time_sources=sources))
    else:
        monkeypatch.setattr(module, "TIME_SOURCES", sources)


def _stage(module):
    return next(s for s in module.PIPELINE.stages if s.name in ("extract", "cohort", "snapshots"))


def _extract_rows(module, args, root):
    """The rows that the extract stage gives for the match, the stage's counters, and the run's context."""
    params = params_from_args(module.PIPELINE, ["--dataset", "toy", *args])
    ctx = make_context(module.PIPELINE, params, PROV, store=LocalStore(root / "store"), data_root=root)
    stage = _stage(module)
    (ref,) = stage.refs(ctx)
    item = stage.load(ref, ctx)
    rows = stage.work(item, ctx)
    return rows, stage.counters(item, rows), ctx


def _extract(module, args, root):
    """The number of rows that the extract stage gives for the match, and the stage's counters."""
    rows, counters, _ctx = _extract_rows(module, args, root)
    return 0 if rows is None else len(rows), counters


# ------------------------------------------------------------------------------------------------ the helper
def _marked(*marks) -> pd.DataFrame:
    return pd.DataFrame({"time_seconds": np.arange(len(marks), dtype=float), "time_source": list(marks)})


@pytest.mark.parametrize("name", sorted(_CASES))
def test_a_declaration_blanks_no_action_of_the_base(name):
    actions = _marked(*_RELEASED, None)
    out, counts = only_named_times(actions, registry.adapter_for(name).time_sources or (), provider="skillcorner")
    pd.testing.assert_frame_equal(out, actions)
    assert counts == dict.fromkeys(_RELEASED, 1)


def test_an_action_whose_source_is_not_named_has_no_time():
    actions = _marked("event", "reception", None, "reception")
    out, counts = only_named_times(actions, ("event",), provider="skillcorner")
    np.testing.assert_array_equal(out["time_seconds"], [0.0, np.nan, 2.0, np.nan])
    assert counts == {"event": 1, "reception": 2}
    assert actions["time_seconds"].notna().all()  # the caller's table does not change


@pytest.mark.parametrize("provider", ["skillcorner", "idsse", "sportec"])
def test_a_table_that_should_have_marks_and_has_none_is_refused(provider):
    actions = _marked("event").drop(columns="time_source")
    with pytest.raises(ValueError, match="time_source"):
        only_named_times(actions, _RELEASED, provider=provider)
    out, counts = only_named_times(actions, _RELEASED, provider="gradientsports")
    assert out is actions and counts == {}


# ------------------------------------------------------------------------------------------------ the trainers
@pytest.mark.parametrize("name", sorted(_CASES))
def test_the_fit_and_the_owner_evaluation_leave_out_the_same_source(name, tmp_path, monkeypatch):
    module = importlib.import_module(f"scripts.train_{name}")
    args, _kind, mark = _CASES[name]
    shard, actions_dir = _staged(name, tmp_path)
    score = registry.adapter_for(name).owner_eval
    rows, scored = {}, {}
    for named in (True, False):
        _name(monkeypatch, module, tuple({*_RELEASED, mark} if named else {*_RELEASED} - {mark}))
        rows[named], counts = _extract(module, args, tmp_path)
        assert counts["actions_by_time_source"][mark] == 1
        assert bool(sum(counts["rows_left_out"].values())) is not named
        if score is not None:
            scored[named] = len(score([shard], {"100": "1"}, actions_dir)["features"])
    assert 0 < rows[False] < rows[True]
    assert (score is None) is (name == "corner_routines")
    assert score is None or 0 < scored[False] < scored[True]


@pytest.mark.parametrize("name", sorted(_CASES))
def test_another_declaration_makes_new_shards(name, monkeypatch):
    module = importlib.import_module(f"scripts.train_{name}")
    params = params_from_args(module.PIPELINE, ["--dataset", "toy", *_CASES[name][0]])
    declared = _stage(module).declare(params)
    assert declared["time_sources"] == list(registry.adapter_for(name).time_sources or ())
    _name(monkeypatch, module, ("event",))
    assert _stage(module).declare(params) == {**declared, "time_sources": ["event"]}


def test_the_corner_trainer_leaves_an_estimated_kick_out():
    """How near an estimated kick is to the true one is not measured on SkillCorner."""
    assert registry.adapter_for("corner_routines").time_sources == _RELEASED


def test_the_metrics_name_the_sources_the_actions_and_the_rows_left_out(monkeypatch):
    totals = {"actions_by_time_source": {"kick": 2, "event": 5}, "rows_left_out": {"score": 3, "phase": 4}, "other": 1}
    monkeypatch.setattr("scripts._stages.item_counters", lambda ctx, stage: (totals, 0))
    words = {"keeper": "not_read", "outfield": "learned", "ball": "left_out"}
    named = ("event", "kick"), MappingProxyType(words)
    assert time_source_metrics(None, "extract", *named, left_out_key="n_extract_rows_left_out") == {
        "time_sources": ["event", "kick"],
        "estimated_positions": words,
        "n_actions_by_time_source": {"event": 5, "kick": 2},
        "n_extract_rows_left_out": {"phase": 4, "score": 3},
    }


def test_the_counts_of_a_unit_do_not_reach_the_next_one():
    _time_sources.record_unit({"event": 1}, {"label": 2})
    _time_sources.record_unit({}, {})
    assert _time_sources.unit_counts() == {"actions_by_time_source": {}, "rows_left_out": {}}


# ------------------------------------------------------------------------------------------ an estimated position
def _words(name, variant="default") -> dict[str, str]:
    words = registry.adapter_for(name).estimates_for(variant)
    assert words is not None, name
    return dict(words)


def _fit_rows(name, module, args, root) -> pd.DataFrame:
    """The rows that the fit learns from; for the corner trainer one row for each corner."""
    rows, _counters, ctx = _extract_rows(module, args, root)
    if name == "ghost_gk":  # its extract keeps each row with its mark, and the fit takes the rows of its variant
        fit = SimpleNamespace(tokens={"cache": object()}, params=ctx.params, upstream=lambda _stage: rows)
        return module._corpus(fit)[0]
    return rows.drop_duplicates("corner_id") if name == "corner_routines" else rows


def _with_an_estimate(what: str, name: str, shard, actions_dir, seen: pd.DataFrame) -> None:
    """One position of the match that the camera saw becomes an estimate: a player or the ball in one frame. For the
    corner trainer the ball is the kick of one corner, which then only the estimated ball shows."""
    if (what, name) == ("ball", "corner_routines"):
        path = actions_dir / shard.name
        table = pd.read_parquet(path)
        table.loc[table.index[table["type_id"].eq(_TYPE["corner_crossed"])][0], "time_source"] = "kick_estimated"
    else:
        path, table = shard, pd.read_parquet(shard)
        ball, keeper = (table[c].astype(bool) for c in ("is_ball", "is_goalkeeper"))
        rows = {"ball": ball, "keeper": keeper & ~ball, "outfield": ~keeper & ~ball}[what]
        if name == "ghost_outfield" and what == "outfield":  # a player who is a target
            target = seen.iloc[len(seen) // 2]
            rows &= table["frame_id"].eq(target["frame_id"]) & table["player_id"].eq(target["player_id"])
        at = table.index[rows & table["visibility"].eq(True)]
        table.loc[at[len(at) // 2], "visibility"] = False
    table.to_parquet(path, index=False)


@pytest.mark.parametrize("name", sorted(_CASES))
def test_each_word_says_whether_a_row_with_an_estimate_leaves_the_fit(name, tmp_path):
    """For the first build of each set of words: one estimate in the match takes one row from the fit, or none."""
    module, adapter = importlib.import_module(f"scripts.train_{name}"), registry.adapter_for(name)
    builds = {tuple(_words(name, b.variant).items()): b for b in reversed(adapter.spec.builds)}
    for words, build in builds.items():
        for what, word in words:
            root, args = tmp_path / build.variant / what, (*build.run_args, *_CASES[name][0])
            shard, actions_dir = _staged(name, root)
            if name == "corner_routines":  # the detected ball shows each kick, before the change
                path = actions_dir / shard.name
                pd.read_parquet(path).assign(time_source="kick").to_parquet(path, index=False)
            seen = _fit_rows(name, module, args, root)
            _with_an_estimate(what, name, shard, actions_dir, seen)
            left_out = len(seen) - len(_fit_rows(name, module, args, root))
            assert left_out == (word in ("left_out", "learned_not_as_target")), (build.variant, what, word)


def test_each_trainer_with_an_estimate_in_its_data_has_a_case():
    assert set(_CASES) == {name for name, a in registry.adapters().items() if a.estimated_positions is not None}


def test_the_words_of_the_ghost_keeper_are_those_of_the_rows_that_a_variant_trains_on():
    from scripts import train_ghost_gk

    for build in registry.adapter_for("ghost_gk").spec.builds:
        params = params_from_args(train_ghost_gk.PIPELINE, ["--dataset", "toy", *build.run_args])
        words = _words("ghost_gk", build.variant)
        assert words == _words("ghost_gk", params["variant"])  # what the run writes into its metrics.json
        assert words["keeper"] == ("learned" if train_ghost_gk._trains_unseen_rows(params) else "left_out")


@pytest.mark.parametrize("places", ["all", "detected"])
def test_the_corner_fit_on_detected_places_has_its_own_words(places):
    from scripts.train_corner_routines import estimated_positions

    named = _words("corner_routines")
    other = {**named, "keeper": "left_out", "outfield": "left_out"}
    assert estimated_positions(places) == (named if places == "all" else other) and named != other


# ------------------------------------------------------------------------------- what two trainers need beside it
def test_the_shot_trainer_reads_the_actions_beside_a_shot(tmp_path, monkeypatch):
    """A pass just before and one just after a shot with no time bound its time, so each label is sure. With the shots
    alone the time could be anywhere between two shots."""
    from scripts import train_xshot_occurrence as xs

    _name(monkeypatch, xs, ("event",))
    args, left_out = _CASES["xshot_occurrence"][0], {}
    for passes in (True, False):
        _shard, actions_dir = _staged("xshot_occurrence", tmp_path / str(passes))
        path = actions_dir / "skillcorner__100.parquet"
        actions = pd.read_parquet(path)
        if passes:
            shot = actions[actions["time_source"].eq("kick")].assign(type_id=_TYPE["pass"], time_source="event")
            before, after = (shot.assign(time_seconds=shot["time_seconds"] + s) for s in (-0.05, 0.05))
            pd.concat([before, actions, after], ignore_index=True).to_parquet(path, index=False)
        left_out[passes] = _extract(xs, args, tmp_path / str(passes))[1]["rows_left_out"]
    assert sum(left_out[True].values()) == 0 < sum(left_out[False].values())


def test_a_distribution_with_no_time_of_its_own_is_no_training_row():
    """Its label is sure, because its team shoots inside each window that the kick can have. Its pressure is not known,
    and the fit would fill it with the mean."""
    from scripts.train_gk_retention import prepare_retention_training_data
    from silly_kicks.xtgk import retains

    actions, _frames = toy.gk_retention_match(100, episodes=20, rng=np.random.default_rng(7))
    actions = actions.assign(is_gk_distribution=False, pressure=0.0)
    kicks = actions["type_id"].eq(_TYPE["goalkick"]) & actions["type_id"].shift(-2).eq(_TYPE["shot"])
    kick = actions.index[kicks][1]
    known = prepare_retention_training_data(actions)
    beside = actions.loc[[kick - 1]].assign(
        time_seconds=float(actions["time_seconds"].iloc[kick]) - 1
    )  # a near neighbour
    actions = pd.concat([actions.loc[: kick - 1], beside, actions.loc[kick:]], ignore_index=True)
    actions["action_id"] = range(len(actions))
    actions.loc[kick + 1, "time_seconds"] = np.nan
    assert retains(actions).loc[kick + 1] == 1.0
    X, y, groups, left_out = prepare_retention_training_data(actions, return_left_out=True)
    assert len(X) == len(y) == len(groups) == len(known[0]) - 1
    assert left_out == {"time": 1, "label": 0}


def test_an_open_label_is_counted_and_one_that_the_end_of_the_period_cuts_is_not():
    """The other team has the ball at an unknown moment after the first goal kick, inside its 10 s or not. The second
    goal kick has 5 s of play after it, so its label is missing in a match with all times too."""
    from scripts.train_gk_retention import prepare_retention_training_data
    from silly_kicks.xtgk import retains

    rows = [("goalkick", 1, 0.0), ("pass", 2, np.nan), ("pass", 1, 30.0), ("goalkick", 1, 40.0), ("pass", 1, 45.0)]
    actions = pd.DataFrame(rows, columns=["kind", "team_id", "time_seconds"]).assign(
        game_id=1, period_id=1, action_id=range(5), player_id=1, result_id=spadlconfig.result_id["success"],
        start_x=5.5, start_y=34.0, end_x=45.0, end_y=30.0, is_gk_distribution=False, pressure=0.0,
    )  # fmt: skip
    actions["type_id"] = actions.pop("kind").map(_TYPE)
    assert retains(actions)[actions["type_id"].eq(_TYPE["goalkick"])].isna().all()
    X, _y, _groups, left_out = prepare_retention_training_data(actions, return_left_out=True)
    assert (len(X), left_out) == (0, {"time": 0, "label": 1})
