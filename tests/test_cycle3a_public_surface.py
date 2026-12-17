"""The training layer's public ports (cycle 3a; ADR-128): what ``scripts/`` reads from the library, by public path.

Each port is a seam, not a copy: an export IS the private object that it replaces. The ghost-outfield port gives the
frame of the private extraction that it wraps; the receiver port IS the trainer's extraction, moved into the library,
and the trainer delegates to it (its own tests pin the frame). ``ece`` and ``reliability_slope`` are the public module
``silly_kicks.calibration_metrics``, renamed from the private ``_calibration_metrics`` (Q5 (a)).
"""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys

import pandas as pd
import pytest

#: (public module, public name, private module, private name) for every export of an existing object.
_EXPORTS: list[tuple[str, str, str, str]] = [
    # CAP: model and metric capabilities
    (
        "silly_kicks.tracking",
        "ghost_rearguard_coherence",
        "silly_kicks.tracking._ghost_outfield",
        "ghost_rearguard_coherence",
    ),
    ("silly_kicks.tracking", "linked_frame_rows", "silly_kicks.tracking._link_identity", "linked_frame_rows"),
    ("silly_kicks.tracking", "pointers_by_action_row", "silly_kicks.tracking._link_identity", "pointers_by_action_row"),
    ("silly_kicks.tracking", "NoReleaseDirectionError", "silly_kicks.tracking._receiver", "NoReleaseDirectionError"),
    ("silly_kicks.tracking", "geometric_proxy_receiver", "silly_kicks.tracking._receiver", "geometric_proxy_receiver"),
    ("silly_kicks.tracking", "keeper_detection_mask", "silly_kicks.tracking._ghost_gk", "keeper_detection_mask"),
    ("silly_kicks.tracking", "GhostGridSpec", "silly_kicks.tracking._ghost_gk", "GhostGridSpec"),
    ("silly_kicks.tracking", "DEFAULT_GHOST_GRID", "silly_kicks.tracking._ghost_gk", "DEFAULT_GHOST_GRID"),
    ("silly_kicks.tracking", "GHOST_GK_FEATURE_NAMES", "silly_kicks.tracking._ghost_gk", "GHOST_GK_FEATURE_NAMES"),
    ("silly_kicks.spadl", "match_goal_counts", "silly_kicks.spadl._goals", "match_goal_counts"),
    ("silly_kicks.spadl", "in_match_mask", "silly_kicks.spadl._goals", "in_match_mask"),
    ("silly_kicks.spadl", "SHOOTOUT_PERIOD", "silly_kicks.spadl._goals", "SHOOTOUT_PERIOD"),
    ("silly_kicks.coordination", "reliability_kind", "silly_kicks.coordination._columns", "reliability_kind"),
    (
        "silly_kicks.coordination",
        "circular_reliability",
        "silly_kicks.coordination._kernels._circular",
        "circular_reliability",
    ),
    ("silly_kicks.coordination", "rsi_switch_times", "silly_kicks.coordination._compute", "rsi_switch_times"),
    # PLUMB: plumbing, each with its reason in the spec
    ("silly_kicks.tracking", "DEFAULT_CARRIER_PARAMS", "silly_kicks.tracking._ball_carrier", "DEFAULT_CARRIER_PARAMS"),
    (
        "silly_kicks.tracking",
        "DETECTION_AWARE_PROVIDERS",
        "silly_kicks.tracking._provider_visibility",
        "DETECTION_AWARE_PROVIDERS",
    ),
    (
        "silly_kicks.tracking",
        "assert_detection_aware_visibility",
        "silly_kicks.tracking._provider_visibility",
        "assert_detection_aware_visibility",
    ),
    ("silly_kicks.tracking", "validate_provider", "silly_kicks.tracking._provider_visibility", "validate_provider"),
    ("silly_kicks.tracking", "with_stoppage_state", "silly_kicks.tracking._stoppages", "with_stoppage_state"),
    ("silly_kicks.tracking", "event_stoppage_spans", "silly_kicks.tracking._stoppages", "event_stoppage_spans"),
    (
        "silly_kicks.tracking",
        "skillcorner_stoppage_spans",
        "silly_kicks.tracking._stoppages",
        "skillcorner_stoppage_spans",
    ),
    (
        "silly_kicks.tracking",
        "FAMILY_MODEL_REQUIREMENTS",
        "silly_kicks.tracking._run_features",
        "FAMILY_MODEL_REQUIREMENTS",
    ),
]

#: The 3 new objects.
_NEW: list[tuple[str, str]] = [
    ("silly_kicks.tracking", "prepare_ghost_outfield_training_data"),
    ("silly_kicks.tracking", "prepare_receiver_training_data"),
    ("silly_kicks.tracking", "RECEIVER_FEATURE_COLUMNS"),
]


#: Q5 (a): the private ``_calibration_metrics`` module is renamed to this public module (no copy, no alias).
_CALIBRATION_METRICS = ("silly_kicks.calibration_metrics", ("ece", "reliability_slope"))


def test_the_port_count() -> None:
    assert len(_EXPORTS) + len(_NEW) + len(_CALIBRATION_METRICS[1]) == 28  # the spec's 28 public names


def test_calibration_metrics_is_the_public_module_with_no_alias() -> None:
    module = importlib.import_module(_CALIBRATION_METRICS[0])
    assert tuple(module.__all__) == _CALIBRATION_METRICS[1]
    assert all(callable(getattr(module, name)) for name in module.__all__)
    assert importlib.util.find_spec("silly_kicks._calibration_metrics") is None  # a rename: the old path is gone


def test_the_private_provider_set_name_is_deleted() -> None:
    # Ruling 9.8: the detection-aware provider set has one name, the public one; no alias of the private name.
    module = importlib.import_module("silly_kicks.tracking._provider_visibility")
    assert not hasattr(module, "_DETECTION_AWARE_PROVIDERS")
    assert module.DETECTION_AWARE_PROVIDERS == frozenset({"gradientsports", "skillcorner"})


def test_imports_without_the_calibration_extra() -> None:
    # A core install has no ``ruthless`` (it is in the [calibration], [test] and [train] extras only). A ``None`` entry
    # in ``sys.modules`` makes every import of it raise, so the import below proves that the module needs none. A fresh
    # process: nothing is imported already.
    code = (
        "import sys; sys.modules['ruthless'] = None\n"
        "import silly_kicks.calibration_metrics as m\n"
        "assert m.ece([0, 1], [0.0, 1.0]) == 0.0\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)  # noqa: S603 -- fixed argv
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(("public", "name", "private", "private_name"), _EXPORTS, ids=[e[1] for e in _EXPORTS])
def test_each_export_is_its_private_object(public: str, name: str, private: str, private_name: str) -> None:
    module = importlib.import_module(public)
    assert name in module.__all__
    assert getattr(module, name) is getattr(importlib.import_module(private), private_name)


@pytest.mark.parametrize(("public", "name"), _NEW, ids=[n[1] for n in _NEW])
def test_each_new_object_is_exported(public: str, name: str) -> None:
    module = importlib.import_module(public)
    assert name in module.__all__
    assert getattr(module, name) is not None


def test_receiver_feature_columns_are_the_two_feature_sets() -> None:
    from silly_kicks.tracking import RECEIVER_FEATURE_COLUMNS
    from silly_kicks.tracking._receiver import _OWNER_EXTRA_COLS, _PUBLIC_COLS

    assert dict(RECEIVER_FEATURE_COLUMNS) == {
        "public": tuple(_PUBLIC_COLS),
        "owner": tuple(_PUBLIC_COLS + _OWNER_EXTRA_COLS),
    }
    with pytest.raises(TypeError):
        RECEIVER_FEATURE_COLUMNS["public"] = ()  # type: ignore[index]  # read-only


@pytest.mark.parametrize("both_teams", [False, True])
def test_prepare_ghost_outfield_training_data_is_the_private_extract(both_teams: bool) -> None:
    from silly_kicks.tracking import prepare_ghost_outfield_training_data
    from silly_kicks.tracking._ghost_outfield import (
        _extract_all_ghost_outfield_features,
        _outfield_probe_actions,
        _outfield_probe_frame,
    )

    frames, actions = _outfield_probe_frame(), _outfield_probe_actions()
    want = _extract_all_ghost_outfield_features(frames, actions, home_team_id="A", both_teams=both_teams)
    got = prepare_ghost_outfield_training_data(frames, actions, home_team_id="A", both_teams=both_teams)
    assert len(want) > 0
    pd.testing.assert_frame_equal(got, want)


def _receiver_toy(feature_set: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from scripts._toy_corpora import receiver_match

    actions, frames = receiver_match(7, n_passes=4)
    if feature_set == "owner":
        frames = frames.assign(vx=1.0, vy=0.0)  # the owner features need the ball's velocity
    return actions, frames


def test_prepare_receiver_training_data_refuses_an_unknown_labeling_strategy() -> None:
    from silly_kicks.tracking import prepare_receiver_training_data

    actions, frames = _receiver_toy("public")
    with pytest.raises(ValueError, match="labeling_strategy"):
        prepare_receiver_training_data(actions, frames, labeling_strategy="nearest")


def test_prepare_receiver_training_data_refuses_an_unknown_feature_set_up_front() -> None:
    """It refuses before it reads a pass: no pass is completed, and 4.152.0's trainer returned 0 rows and no error."""
    from silly_kicks.tracking import prepare_receiver_training_data

    actions, frames = _receiver_toy("public")
    with pytest.raises(ValueError, match="feature_set"):
        prepare_receiver_training_data(actions.assign(result_id=0), frames, feature_set="private")
