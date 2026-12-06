"""SkillCorner SPADL converter e2e tests.

The 20 public A-League sample matches: the staged raw files in the data-test job (owner rulings 72, 79), else the
local sample folder (``SKILLCORNER_SAMPLE_DIR``, downloaded from the pining-for-the-data API).
"""

import json

import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl.schema import SKILLCORNER_SPADL_COLUMNS
from silly_kicks.spadl.skillcorner import convert_to_actions
from tests._skillcorner_sample import MATCH_IDS as _MATCH_IDS
from tests._skillcorner_sample import sample_matches, sample_paths

_ROLES = ("events", "metadata")


def _has_data():
    return bool(sample_matches(_ROLES))


pytestmark = pytest.mark.e2e


@pytest.fixture(params=_MATCH_IDS)
def match_data(request):
    from scripts._raw_build import _read_skillcorner_events

    paths = sample_paths(request.param, _ROLES)
    if paths is None:
        pytest.skip(f"Match {request.param} not available (staged raw files or the local sample)")
    events = _read_skillcorner_events(paths)  # the dynamic-events CSV, or the newer schema's parquet
    with open(paths["metadata"], encoding="utf-8") as f:
        meta = json.load(f)
    return events, meta, request.param


@pytest.mark.skipif(not _has_data(), reason="SkillCorner sample not available (no staged raw files, no local sample)")
class TestSkillcornerE2E:
    def test_no_crash(self, match_data):
        events, meta, _mid = match_data
        actions, _report = convert_to_actions(events, meta)
        assert len(actions) > 0

    def test_schema_matches(self, match_data):
        events, meta, _mid = match_data
        actions, _ = convert_to_actions(events, meta)
        assert set(actions.columns) == set(SKILLCORNER_SPADL_COLUMNS.keys())

    def test_no_unrecognized_events(self, match_data):
        events, meta, mid = match_data
        _, report = convert_to_actions(events, meta)
        assert not report.has_unrecognized, f"Match {mid}: {report.unrecognized_counts}"

    def test_monotonic_time_per_period(self, match_data):
        events, meta, mid = match_data
        actions, _ = convert_to_actions(events, meta)
        for period in actions["period_id"].unique():
            times = actions[actions["period_id"] == period]["time_seconds"].values
            assert all(times[i] <= times[i + 1] for i in range(len(times) - 1)), (
                f"Match {mid}: non-monotonic in period {period}"
            )

    def test_time_is_period_relative_not_continuous_clock(self, match_data):
        # BUG 1 regression guard: time_seconds must be PERIOD-RELATIVE (ADR-017), so each
        # period's first action starts near 0 -- NOT the continuous broadcast clock (which put
        # 2nd-half actions at 2700+ s and broke action<->frame linkage). Monotonicity alone
        # (above) passes on a continuous clock too, which is why this slipped through.
        events, meta, mid = match_data
        actions, _ = convert_to_actions(events, meta)
        for period in actions["period_id"].unique():
            first = actions[actions["period_id"] == period]["time_seconds"].min()
            assert first < 600.0, (
                f"Match {mid}: period {period} first action at {first:.0f}s -- looks like a "
                "continuous match clock, not period-relative (BUG 1)."
            )

    def test_has_interceptions(self, match_data):
        events, meta, mid = match_data
        actions, _ = convert_to_actions(events, meta)
        interceptions = actions[actions["type_id"] == spadlconfig.actiontype_id["interception"]]
        # Every match should have some interceptions (from start_type)
        assert len(interceptions) > 0, f"Match {mid}: no interceptions"

    def test_coordinates_in_range(self, match_data):
        events, meta, mid = match_data
        actions, _ = convert_to_actions(events, meta)
        for col in ["start_x", "end_x"]:
            valid = actions[col].dropna()
            assert (valid >= 0.0).all(), f"Match {mid}: {col} below 0"
            assert (valid <= 105.0).all(), f"Match {mid}: {col} above 105"
        for col in ["start_y", "end_y"]:
            valid = actions[col].dropna()
            assert (valid >= 0.0).all(), f"Match {mid}: {col} below 0"
            assert (valid <= 68.0).all(), f"Match {mid}: {col} above 68"
