"""The idsse full-match fixture is built from the raw public DFL files by this library's parser.

- ``scripts/build_idsse_per_period_fixture.py`` writes the parser's bronze as it is: no step after the parse
  (hermetic test on the committed slice ``tests/datasets/sportec/idsse_slice/``: its ``events.xml`` and the public
  J03WMX match-information file ``info.xml``).
- ``scripts/extract_provider_fixtures.py`` refuses its retired idsse ``per_period`` path at the argument check,
  before any work (it read the lakehouse bronze through Databricks, whose ``Penalty`` rows had no outcome).
- The committed fixture's penalty goes through the native shaping as the home team's scored penalty.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_idsse_per_period_fixture as gen
from scripts import extract_provider_fixtures as old
from silly_kicks.providers.sportec import parse_dfl_events, parse_dfl_match_info

_REPO = Path(__file__).resolve().parents[2]
_SLICE = _REPO / "tests" / "datasets" / "sportec" / "idsse_slice"
_FIXTURE = _REPO / "tests" / "datasets" / "idsse" / "per_period_match.parquet"


def test_generator_writes_the_parsers_bronze_as_it_is(tmp_path: Path) -> None:
    out = tmp_path / "per_period_match.parquet"
    assert (
        gen.main(["--match-info", str(_SLICE / "info.xml"), "--events", str(_SLICE / "events.xml"), "--out", str(out)])
        == 0
    )
    built = pd.read_parquet(out)
    info = parse_dfl_match_info(str(_SLICE / "info.xml"))
    want = parse_dfl_events(str(_SLICE / "events.xml"), match_info=info, match_id="J03WMX")
    assert len(built) > 0  # non-vacuity
    pd.testing.assert_frame_equal(built, want.reset_index(drop=True))  # the parser's bronze, dtypes included
    assert set(built["match_id"]) == {"J03WMX"}  # the parser's form; no step after the parse


def test_generator_refuses_without_the_raw_files(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        gen.main(["--match-info", str(tmp_path / "missing.xml"), "--events", str(_SLICE / "events.xml")])


@pytest.mark.parametrize("provider", ["idsse", "all"])
def test_old_script_refuses_the_idsse_per_period_path_before_any_work(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], provider: str
) -> None:
    def _no_work(*_args, **_kwargs):
        raise AssertionError("the retired path did work")

    monkeypatch.setattr(old, "_extract_idsse", _no_work)
    monkeypatch.setattr(old, "_extract_metrica", _no_work)
    monkeypatch.setattr(
        sys, "argv", ["extract_provider_fixtures.py", "--provider", provider, "--variant", "per_period"]
    )
    with pytest.raises(SystemExit) as exc:
        old.main()
    assert exc.value.code != 0
    assert "build_idsse_per_period_fixture.py" in capsys.readouterr().err  # the refusal names the new generator


def test_committed_fixture_penalty_through_native_shaping_is_the_home_teams_goal() -> None:
    from silly_kicks.providers.sportec import shape_events_to_native
    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.spadl import sportec

    bronze = pd.read_parquet(_FIXTURE)
    home = "home"  # the native shaping keeps the bronze team labels (tests/invariants/_loaders.py does the same)
    native = shape_events_to_native(bronze)
    # Home attacks left in period 1 (tests/invariants/_loaders.py, PR-S23).
    actions, _ = sportec.convert_to_actions(native, home_team_id=home, home_team_start_left=False)
    pen = actions[actions["type_id"] == spadlconfig.actiontype_id["shot_penalty"]]
    assert len(pen) == 1
    row = pen.iloc[0]
    assert row["result_id"] == spadlconfig.result_id["success"]
    assert row["player_id"] == "DFL-OBJ-J01BGM"
    assert row["team_id"] == home
    assert row["start_x"] > spadlconfig.field_length / 2  # the attacked end, in the SPADL action-LTR frame
