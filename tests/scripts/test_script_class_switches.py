"""The SCRIPT-class switches of the training layer (cycle 3a; the guard on private library imports, ADR-128).

Five scripts read a private library name that has no public twin; each switches to a public seam that must give the
SAME value. Each check below pins today's behaviour, so it is green before and after the switch by design; each was
shown red against a mutant of the line that it pins (planted, run, reverted; the build ledger records the runs).

- ``hf_jobs/liveness.py`` read ``_numba_dispatch.numba_version()``; it reads ``backends.backend_report()``.
- ``_corpus_visibility.py`` and ``_coordination_corpus.py`` formatted ``_detection_discarded_message``; they raise the
  message of ``tracking.assert_detection_aware_visibility``.
- ``_receiver_validation.py`` sorted with ``spadl.utils._sort_actions_chronological_or_action_id`` and
  ``_chronological_order``; it sorts with ``spadl.base.sort_actions_chronologically`` (``action_id`` the tiebreak).
- ``train_ghost_gk.py`` read ``tracking._geometry.GOAL_Y``; it reads the goal centre from ``spadl.config``.
- ``train_ghost_outfield.py`` read ``tracking._ghost_outfield._WEIGHTS_ROOT``; it reads the variant's committed path in
  the job registry.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

#: The detection-discarded message for SkillCorner.
_DISCARDED_SKILLCORNER = (
    "provider 'skillcorner' carries a detection flag, but `visibility` is entirely null -- the pipeline discarded it "
    "(the kloppy gateway hard-codes visibility=None). Build these frames with silly_kicks.ingest.skillcorner and "
    "silly_kicks.bridge.to_frames instead; training on undetected keepers means training on the interpolator (ADR-069)."
)


def test_backend_report_names_the_numba_version() -> None:
    from silly_kicks._numba_dispatch import numba_version
    from silly_kicks.backends import backend_report

    assert backend_report()["numba_version"] == numba_version()


@pytest.mark.parametrize("statistics", [True, False], ids=["parquet_statistics", "whole_file_read"])
def test_corpus_visibility_message_is_unchanged(tmp_path: Path, statistics: bool) -> None:
    from scripts import _corpus_visibility

    path = tmp_path / "skillcorner__m1.parquet"
    pq.write_table(pa.table({"visibility": pa.array([None, None], type=pa.bool_())}), path, write_statistics=statistics)
    with pytest.raises(ValueError) as caught:
        _corpus_visibility.validate_corpus_visibility({path: "skillcorner"})
    assert type(caught.value) is ValueError
    assert str(caught.value) == f"{path.name}: {_DISCARDED_SKILLCORNER}"


def test_coordination_preflight_message_is_unchanged() -> None:
    from scripts._coordination_corpus import visibility_preflight

    ref = SimpleNamespace(provider="skillcorner", key="skillcorner__m1")
    frames = pd.DataFrame({"is_ball": [False, True], "x": [1.0, 2.0]})  # no `visibility` column: the dropped flag
    with pytest.raises(ValueError) as caught:
        visibility_preflight([ref], lambda _ref: SimpleNamespace(frames=frames))
    assert type(caught.value) is ValueError
    assert str(caught.value) == _DISCARDED_SKILLCORNER


def _unsorted_actions() -> pd.DataFrame:
    # two games out of order, a cross-period row, a time tie broken by action_id, and a non-range index
    return pd.DataFrame(
        {
            "game_id": [2, 1, 1, 1, 1],
            "period_id": [1, 2, 1, 1, 1],
            "time_seconds": [5.0, 1.0, 3.0, 3.0, 0.5],
            "action_id": [7, 1, 9, 8, 4],
        },
        index=[40, 41, 42, 43, 44],
    )


def test_receiver_validation_sort_order_is_unchanged() -> None:
    from silly_kicks.spadl.base import sort_actions_chronologically
    from silly_kicks.spadl.utils import _chronological_order, _sort_actions_chronological_or_action_id

    actions = _unsorted_actions()
    old_frame = _sort_actions_chronological_or_action_id(actions).reset_index(drop=True)
    new_frame = sort_actions_chronologically(actions, tiebreak=("action_id",)).reset_index(drop=True)
    pd.testing.assert_frame_equal(new_frame, old_frame)
    # the public sort resets the index, so the permutation is read from a row-position column (the script's form)
    old_order = _chronological_order(actions)
    new_order = sort_actions_chronologically(actions.assign(_row=range(len(actions))), tiebreak=("action_id",))[
        "_row"
    ].to_numpy()
    assert new_order.tolist() == old_order.tolist() == [4, 3, 2, 1, 0]


def test_ghost_gk_cache_token_is_unchanged() -> None:
    # train_ghost_gk read the goal centre as ``tracking._geometry.GOAL_Y``; it reads it from ``spadl.config``
    # (``field_width / 2``). The feature-cache token is the value that the constant feeds, as T derives it.
    from scripts.train_ghost_gk import cache_token

    assert cache_token() == "v3-box13.8400-54.1600-16.5000"


@pytest.mark.repo_guard
@pytest.mark.parametrize("variant", ["default", "position_only"])
def test_ghost_outfield_shipped_metrics_are_unchanged(variant: str) -> None:
    # train_ghost_outfield read the bundled model's metrics under ``tracking._ghost_outfield._WEIGHTS_ROOT``; it reads
    # them at the variant's committed path in the job registry. The file is the one under the library's weights root.
    import json

    import silly_kicks
    from scripts.train_ghost_outfield import _shipped_metrics

    root = Path(silly_kicks.__file__).resolve().parent / "tracking" / "_ghost_outfield_weights"
    assert _shipped_metrics(variant) == json.loads((root / variant / "metrics.json").read_text())
