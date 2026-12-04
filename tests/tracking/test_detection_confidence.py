"""The shared ``detection_confidence`` frame column (refit spec 5.10): one fixed ordered categorical over
``LOW < MEDIUM < HIGH`` on every provider's frames -- ``<NA>`` where the provider has no confidence (every provider but
Gradient Sports) -- so frames of two providers concatenate without the column falling back to ``object``. Only the
converters write it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

from silly_kicks.tracking.schema import (
    DETECTION_CONFIDENCE_DTYPE,
    TRACKING_CATEGORICAL_DOMAINS,
    TRACKING_FRAMES_COLUMNS,
)

_DATA = Path(__file__).resolve().parents[1] / "datasets" / "tracking"


def _skillcorner():
    import silly_kicks.tracking.skillcorner as sk
    from tests.tracking.test_skillcorner_builder import _bronze

    return sk.convert_to_frames(_bronze(), home_team_id="31", output_convention="absolute_frame")[0]


def _metrica():
    import silly_kicks.tracking.metrica as mt
    from tests.tracking.test_metrica_builder import _bronze, _roster

    return mt.convert_to_frames(_bronze(), jersey_to_player_id=_roster(), output_convention="absolute_frame")[0]


def _sportec():
    from silly_kicks.tracking.sportec import convert_to_frames

    raw = pd.read_parquet(_DATA / "sportec" / "tiny.parquet")
    return convert_to_frames(raw, home_team_id="DFL-CLU-0100", home_team_start_left=True)[0]


def _kloppy():
    from datasets.tracking.metrica.generate_synthetic import build_metrica_tracking_dataset

    from silly_kicks.tracking.kloppy import convert_to_frames

    return convert_to_frames(build_metrica_tracking_dataset(n_frames=10))[0]


def _gradientsports():
    from silly_kicks.tracking.gradientsports import convert_to_frames
    from tests.tracking.test_gradientsports_visibility import _raw

    return convert_to_frames(_raw(), home_team_id=100, home_team_start_left=True)[0]


_WITHOUT_CONFIDENCE = {"skillcorner": _skillcorner, "metrica": _metrica, "sportec": _sportec, "kloppy": _kloppy}


def test_detection_confidence_is_in_the_schema_with_the_fixed_dtype():
    assert TRACKING_FRAMES_COLUMNS["detection_confidence"] == "category"
    assert pd.CategoricalDtype(["LOW", "MEDIUM", "HIGH"], ordered=True) == DETECTION_CONFIDENCE_DTYPE
    assert TRACKING_CATEGORICAL_DOMAINS["detection_confidence"] == frozenset({"LOW", "MEDIUM", "HIGH"})


@pytest.mark.parametrize("provider", sorted(_WITHOUT_CONFIDENCE))
def test_detection_confidence_is_na_for_providers_without_it(provider):
    frames = _WITHOUT_CONFIDENCE[provider]()
    assert frames["detection_confidence"].dtype == DETECTION_CONFIDENCE_DTYPE
    assert frames["detection_confidence"].isna().all() and len(frames) > 0


def test_gradientsports_frames_carry_the_fixed_dtype():
    frames = _gradientsports()
    assert frames["detection_confidence"].dtype == DETECTION_CONFIDENCE_DTYPE
    players = ~frames["is_ball"]
    assert frames.loc[players, "detection_confidence"].notna().all()  # GS fills it for every player
    # the raw GS ball object carries no confidence: <NA> on the ball rows (owner ruling 2026-11-22)
    assert frames.loc[~players, "detection_confidence"].isna().all()


def test_the_snapshot_cast_gives_the_fixed_dtype():
    from silly_kicks.tracking._snapshot import _cast_to_declared_schema, _empty_frames

    assert _empty_frames()["detection_confidence"].dtype == DETECTION_CONFIDENCE_DTYPE
    row = {
        "game_id": 1, "period_id": 1, "frame_id": 1, "time_seconds": 0.0, "frame_rate": 25.0,
        "player_id": pd.NA, "team_id": pd.NA, "is_ball": True, "is_goalkeeper": False,
        "x": 1.0, "y": 2.0, "z": float("nan"), "speed": float("nan"), "speed_source": "unavailable",
        "ball_state": "alive", "team_attacking_direction": None, "visibility": None,
        "source_provider": "snapshot", "is_goalkeeper_source": "native", "z_source": "absent",
        "detection_confidence": "HIGH",
    }  # fmt: skip
    cast = _cast_to_declared_schema(pd.DataFrame([row]))
    assert cast["detection_confidence"].dtype == DETECTION_CONFIDENCE_DTYPE
    assert cast["detection_confidence"].tolist() == ["HIGH"]


def test_detection_confidence_survives_concat():
    sc, gs = _skillcorner(), _gradientsports()
    both = pd.concat([sc, gs], ignore_index=True)
    assert both["detection_confidence"].dtype == DETECTION_CONFIDENCE_DTYPE
    assert both["detection_confidence"].isna().sum() == len(sc) + int(gs["is_ball"].sum())  # SC all; GS its ball rows


#: The modules that may write the column: the converters and the snapshot cast.
_WRITERS = {
    "silly_kicks/tracking/skillcorner.py",
    "silly_kicks/tracking/sportec.py",
    "silly_kicks/tracking/metrica.py",
    "silly_kicks/tracking/kloppy.py",
    "silly_kicks/tracking/gradientsports.py",
    "silly_kicks/tracking/_snapshot.py",
}


def _writes_the_column(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        targets = (
            node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AugAssign) else []
        )
        for t in targets:
            if (
                isinstance(t, ast.Subscript)
                and isinstance(t.slice, ast.Constant)
                and t.slice.value == "detection_confidence"
            ):
                return True
        if isinstance(node, ast.Call) and any(k.arg == "detection_confidence" for k in node.keywords):
            return True
    return False


def test_no_reader_writes_detection_confidence():
    root = Path(__file__).resolve().parents[2]
    writers = {
        p.relative_to(root).as_posix()
        for p in (root / "silly_kicks").rglob("*.py")
        if _writes_the_column(ast.parse(p.read_text(encoding="utf-8")))
    }
    assert writers <= _WRITERS, sorted(writers - _WRITERS)
