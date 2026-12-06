"""Oracle of the receiver loops (refit spec 5.8): ``trajectory_weak_labels``, ``receiver_failed_pass_accuracy``,
``_trajectory_winner`` and ``extract_candidate_rows`` without ``iterrows`` equal the reference bit for bit -- frames,
dtypes and dicts -- on the receiver test scenes (intercepted, blocked and out failures; identity and synthetic-id
passes, a receiver off the frame, an ambiguous reception, a ball-less frame), on an all-numeric action table (the
float upcast of an ``iterrows`` row) and on the three provider fixtures, for both labeling strategies. Production
scale: the stage of record (``scripts/oracles/receiver_extract.py``, HF).
"""

from __future__ import annotations

import sys
from typing import Any, cast

import pandas as pd
import pytest

from scripts._receiver_validation import receiver_failed_pass_accuracy, trajectory_weak_labels
from scripts.oracles.compare import first_difference
from scripts.train_receiver_model import extract_candidate_rows
from tests.oracles._family_run import PROVIDERS, provider_inputs
from tests.oracles._reference.receiver_extract import (
    extract_candidate_rows_reference,
    receiver_failed_pass_accuracy_reference,
    trajectory_weak_labels_reference,
)


def _validation_scenes():
    from tests.scripts.test_receiver_validation import _actions, _frame_100, _links

    acts, frame, links = _actions(), _frame_100(), _links()
    yield "scene", acts, frame, links
    yield "all-float", acts.astype("float64"), frame, links  # an iterrows row of this table is all float
    yield "no-links", acts, frame.assign(time_seconds=10.0, source_provider="gradientsports"), None  # the linker runs
    ballless = frame[~frame["is_ball"].astype(bool)]
    yield "ball-less", acts, ballless, links
    for provider in PROVIDERS:
        actions, frames = provider_inputs(provider)
        yield provider, actions, frames, None


def _extract_scenes():
    from scripts._toy_corpora import receiver_match
    from tests.scripts.test_train_receiver_model import _gs_match, _one_pass_match, _traj_match

    actions, frames = receiver_match(1)
    yield "toy-sb360", actions, frames
    _p, _g, actions, frames, _home = cast(tuple, _gs_match(1))
    yield "gs", actions, frames
    yield "gs-all-float", actions.astype("float64"), frames
    for flag in (True, False):
        yield f"one-pass-{flag}", *_one_pass_match(receiver_in_frame=flag)
        yield f"trajectory-{flag}", *_traj_match(receiver_on_ray=flag)
    for provider in PROVIDERS:
        yield provider, *provider_inputs(provider)


@pytest.mark.parametrize(("name", "actions", "frames", "links"), list(_validation_scenes()), ids=lambda v: str(v)[:20])
def test_the_weak_labels_equal_the_reference(name, actions, frames, links):
    old = trajectory_weak_labels_reference(actions, frames, links=links)
    new = trajectory_weak_labels(actions, frames, links=links)
    assert first_difference(old, new) is None and list(old.dtypes) == list(new.dtypes), name


@pytest.mark.parametrize(
    ("name", "actions", "frames", "links"), list(_validation_scenes())[:4], ids=lambda v: str(v)[:20]
)
def test_the_failed_pass_accuracy_equals_the_reference(name, actions, frames, links):
    from tests.scripts.test_receiver_validation import _fitted_model

    model = _fitted_model()
    old = receiver_failed_pass_accuracy_reference(model, actions, frames, links=links)
    new = receiver_failed_pass_accuracy(model, actions, frames, links=links)
    assert first_difference(old, new) is None, name


@pytest.mark.parametrize(("name", "actions", "frames"), list(_extract_scenes()), ids=lambda v: str(v)[:20])
@pytest.mark.parametrize("strategy", ["id", "trajectory"])
def test_the_candidate_rows_equal_the_reference(name, actions, frames, strategy):
    has_velocity = "vx" in frames.columns and frames["vx"].notna().any()
    feature_sets = ["public"] + (["owner"] if has_velocity else [])
    seen = 0
    for feature_set in feature_sets:
        kw: dict[str, Any] = dict(feature_set=feature_set, labeling_strategy=strategy)
        try:
            old = extract_candidate_rows_reference(actions, frames, **kw)
        except Exception as exc:  # the reference's refusal must be the new refusal
            with pytest.raises(type(exc)):
                extract_candidate_rows(actions, frames, **kw)
            continue
        new = extract_candidate_rows(actions, frames, **kw)
        assert first_difference(old, new) is None and list(old.dtypes) == list(new.dtypes), (name, feature_set)
        seen += len(new)
    if name in ("toy-sb360", "gs") and strategy == ("trajectory" if name == "toy-sb360" else "id"):
        assert seen > 0  # non-vacuous


def test_the_failed_pass_accuracy_equals_the_reference_without_a_covered_pass():
    # a completed-only match covers no pass: `labels[labels["covered"]]` then has no columns (the edge the
    # deployment stage meets on every Gradient Sports match of the toy corpus)
    from tests.scripts.test_receiver_validation import _fitted_model
    from tests.scripts.test_train_receiver_model import _gs_match

    _p, _g, actions, frames, _home = cast(tuple, _gs_match(1))
    old = receiver_failed_pass_accuracy_reference(_fitted_model(), actions, frames)
    new = receiver_failed_pass_accuracy(_fitted_model(), actions, frames)
    assert first_difference(old, new) is None and new["n_covered"] == 0


def test_the_receiver_loops_build_no_row_series(monkeypatch):
    from tests.scripts.test_receiver_validation import _actions, _fitted_model, _frame_100, _links
    from tests.scripts.test_train_receiver_model import _gs_match, _traj_match

    real = pd.DataFrame.iterrows

    def refuse(self):  # the two scripts' loops only; the library functions they call are outside this oracle
        if sys._getframe(1).f_code.co_filename.endswith(("_receiver_validation.py", "train_receiver_model.py")):
            raise AssertionError("a receiver loop built a Series per row (iterrows)")
        return real(self)

    monkeypatch.setattr(pd.DataFrame, "iterrows", refuse)
    assert len(trajectory_weak_labels(_actions(), _frame_100(), links=_links())) > 0
    assert receiver_failed_pass_accuracy(_fitted_model(), _actions(), _frame_100(), links=_links())["n_scored"] >= 0
    _p, _g, actions, frames, _home = cast(tuple, _gs_match(1))
    assert len(extract_candidate_rows(actions, frames, feature_set="public", labeling_strategy="id")) > 0
    assert len(extract_candidate_rows(*_traj_match(receiver_on_ray=True), labeling_strategy="trajectory")) > 0


def test_the_oracle_has_teeth():
    from tests.scripts.test_train_receiver_model import _gs_match

    _p, _g, actions, frames, _home = cast(tuple, _gs_match(1))
    old = extract_candidate_rows_reference(actions, frames, feature_set="public", labeling_strategy="id")
    new = extract_candidate_rows(actions, frames, feature_set="public", labeling_strategy="id")
    labels = new["label"].to_numpy().copy()
    labels[0] = 1 - labels[0]
    new["label"] = labels
    assert first_difference(old, new) is not None
