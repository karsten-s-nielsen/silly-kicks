"""Every test reads the committed idsse fixtures through ``tests/_idsse_fixtures.py``.

The fixtures are BRONZE (the parser's output). The documented path to SPADL is ``parse -> shape_events_to_native ->
convert_to_actions``: the native shaping resolves the team and the player of the set-piece and foul rows from the DFL
qualifiers. A test that gives the bronze straight to the converter tests a path no user takes.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]
#: A path to a committed idsse fixture, in any spelling the tests use.
_IDSSE_PATH = re.compile(
    r"""idsse['"]?\s*/\s*['"]?(?:sample|per_period)_match|idsse/(?:sample|per_period)_match"""
    r"""|_IDSSE\w*\s*/\s*['"](?:sample|per_period)_match"""  # a module's dir constant (_IDSSE_DIR / "...")
)
#: The files that may name the fixture paths: the helper itself, and the generator's byte test (it compares the file
#: it wrote with the committed file; it feeds no converter).
_ALLOWED = {"tests/_idsse_fixtures.py", "tests/scripts/test_build_idsse_per_period_fixture.py", Path(__file__).name}


def _tracked_test_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "tests"], cwd=_ROOT, capture_output=True, text=True, check=True)  # noqa: S607
    return [f for f in out.stdout.splitlines() if f.endswith(".py")]


def test_only_the_helper_reads_the_idsse_fixtures():
    offenders = []
    for rel in _tracked_test_files():
        if rel in _ALLOWED or Path(rel).name in _ALLOWED:
            continue
        text = (_ROOT / rel).read_text(encoding="utf-8")
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        if _IDSSE_PATH.search(code) and "read_parquet" in code:
            offenders.append(rel)
    assert offenders == [], f"read the idsse fixtures through tests/_idsse_fixtures.py: {offenders}"


def test_the_pin_has_teeth():
    assert _IDSSE_PATH.search('pd.read_parquet(_REPO_ROOT / "tests" / "datasets" / "idsse" / "sample_match.parquet")')
    assert _IDSSE_PATH.search('Path("tests/datasets/idsse/per_period_match.parquet")')
    assert _IDSSE_PATH.search('pd.read_parquet(_IDSSE_DIR / "per_period_match.parquet")')  # a module's dir constant
    assert not _IDSSE_PATH.search('pd.read_parquet(_METRICA_DIR / "per_period_match.parquet")')  # another provider
    assert not _IDSSE_PATH.search('_IDSSE_DIR / "paired_tracking.parquet"')  # not a pinned fixture


def test_the_helper_gives_the_native_frame():
    from silly_kicks.providers.sportec import shape_events_to_native
    from tests._idsse_fixtures import idsse_fixture_native, idsse_fixture_path

    for name in ("sample_match", "per_period_match"):
        want = shape_events_to_native(pd.read_parquet(idsse_fixture_path(name)))
        pd.testing.assert_frame_equal(idsse_fixture_native(name), want)


@pytest.mark.parametrize("fixture", ["sample_match", "per_period_match"])
def test_through_native_shaping_no_set_piece_row_has_an_unknown_team(fixture):
    from silly_kicks.spadl import sportec
    from tests._idsse_fixtures import idsse_fixture_native

    actions, _ = sportec.convert_to_actions(
        idsse_fixture_native(fixture), home_team_id="home", home_team_start_left=False
    )
    assert not actions["team_id"].astype(str).eq("unknown").any()


@pytest.mark.parametrize("fixture", ["sample_match", "per_period_match"])
def test_through_native_shaping_every_action_has_a_team_and_a_player(fixture):
    # on the short bronze path 17 / 116 actions had team "unknown" and 17 / 115 no player; the one helper fixes both
    from silly_kicks.spadl import sportec
    from tests._idsse_fixtures import idsse_fixture_native

    actions, _ = sportec.convert_to_actions(
        idsse_fixture_native(fixture), home_team_id="home", home_team_start_left=False
    )
    assert len(actions) > 0  # non-vacuity
    assert int((actions["team_id"].astype(str) == "unknown").sum()) == 0
    assert int(actions["player_id"].isna().sum()) == 0
