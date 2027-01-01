"""Kloppy SPADL converter tests.

Most full-dataset comparison tests require external fixture files and the
removed ``silly_kicks.data`` loaders; those tests are e2e-marked and
skipped in normal CI runs.

The unit tests in ``TestKloppyPreserveNative`` use lightweight mock
EventDataset stubs to validate the ``preserve_native`` API surface
(error paths) without needing real kloppy data.
"""

import json
import warnings as warnings_mod
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl import kloppy as kloppy_mod
from silly_kicks.spadl.schema import KLOPPY_SPADL_COLUMNS
from silly_kicks.typed_ids import require_typed_ids


def _line_ups(events: list[dict]) -> list[dict]:
    """The StatsBomb line-up file of a match, made from its events: each team with each player who is named."""
    teams: dict[int, dict] = {}
    for event in events:
        team = teams.setdefault(
            event["team"]["id"], {"team_id": event["team"]["id"], "team_name": event["team"]["name"], "lineup": {}}
        )
        replacement = event.get("substitution", {}).get("replacement")
        for player in [
            *(q["player"] for q in event.get("tactics", {}).get("lineup", [])),
            event.get("player"),
            replacement,
        ]:
            if player:
                team["lineup"][player["id"]] = {
                    "player_id": player["id"],
                    "player_name": player["name"],
                    "player_nickname": None,
                    "jersey_number": len(team["lineup"]) + 1,
                    "country": {"id": 1, "name": "none"},
                    "cards": [],
                    "positions": [],
                }
    return [{**team, "lineup": list(team["lineup"].values())} for team in teams.values()]


def test_each_team_shoots_at_the_right_goal_in_both_periods(tmp_path):
    """The teams change ends at half time. SPADL has each team from left to right in each period (ADR-006)."""
    statsbomb = pytest.importorskip("kloppy.statsbomb", reason="kloppy required")
    path = Path(__file__).resolve().parents[1] / "datasets" / "statsbomb" / "raw" / "events" / "7584.json"
    line_ups = tmp_path / "line_ups.json"
    line_ups.write_text(json.dumps(_line_ups(json.loads(path.read_text(encoding="utf-8")))), encoding="utf-8")

    actions, _ = kloppy_mod.convert_to_actions(
        statsbomb.load(event_data=str(path), lineup_data=str(line_ups)), game_id=7584
    )
    require_typed_ids("kloppy", actions)  # the game id is a number, and the file has numbers

    shots = actions[actions["type_id"] == spadlconfig.actiontype_id["shot"]]
    start_x = shots.groupby(["team_id", "period_id"])["start_x"].agg(["median", "size"])
    assert len(start_x) == 4 and (start_x["size"] >= 4).all(), "each team needs shots in each period"
    assert (start_x["median"] > 80).all(), start_x


class TestKloppyPreserveNative:
    """Unit tests for the ``preserve_native`` kwarg added in 1.1.0.

    These tests validate the API surface (error paths) without requiring
    real kloppy data. Full round-trip tests are in the e2e suite.
    """

    def test_schema_overlap_raises(self):
        """preserve_native cannot overlap with KLOPPY_SPADL_COLUMNS."""
        dataset = MagicMock()
        dataset.events = []  # empty events; validation triggers on schema overlap before iteration
        with pytest.raises(ValueError, match=r"overlap|already"):
            kloppy_mod.convert_to_actions(dataset, game_id=1, preserve_native=["team_id"])

    def test_missing_field_in_raw_event_raises(self):
        """preserve_native fields must exist on event.raw_event."""
        dataset = MagicMock()
        sample_event = MagicMock()
        sample_event.raw_event = {"present_key": "value"}
        dataset.events = iter([sample_event])
        with pytest.raises(ValueError, match=r"preserve_native|missing"):
            kloppy_mod.convert_to_actions(dataset, game_id=1, preserve_native=["missing_key"])

    def test_non_dict_raw_event_raises(self):
        """preserve_native requires raw_event to be dict-shaped."""
        dataset = MagicMock()
        sample_event = MagicMock()
        sample_event.raw_event = "not_a_dict"
        dataset.events = iter([sample_event])
        with pytest.raises(ValueError, match="dict"):
            kloppy_mod.convert_to_actions(dataset, game_id=1, preserve_native=["something"])

    def test_none_raw_event_raises(self):
        """preserve_native requires raw_event to be present."""
        dataset = MagicMock()
        sample_event = MagicMock()
        sample_event.raw_event = None
        dataset.events = iter([sample_event])
        with pytest.raises(ValueError, match="dict"):
            kloppy_mod.convert_to_actions(dataset, game_id=1, preserve_native=["something"])

    # Note: the "no validation when preserve_native is None or []" code path is
    # the simple ``if preserve_native:`` falsy check at the top of
    # ``convert_to_actions``; it is implicitly covered by every other test in
    # the suite that doesn't pass ``preserve_native`` and proceeds normally.
    # An explicit unit test would require constructing a minimally-functional
    # kloppy ``EventDataset`` mock that survives ``dataset.transform(...)`` —
    # too much mock plumbing for the signal it would provide. Full round-trip
    # coverage lives in the e2e suite.


# ---------------------------------------------------------------------------
# Real-fixture tests (vendored kloppy fixtures under tests/datasets/kloppy/)
# ---------------------------------------------------------------------------

_KLOPPY_FIXTURES_DIR = Path(__file__).parent.parent / "datasets" / "kloppy"


class TestKloppyCoordinateSystemFix:
    """Regression test for the latent _SoccerActionCoordinateSystem bug.

    Pre-fix, ``convert_to_actions`` raised ``TypeError: _SoccerActionCoordinateSystem()
    takes no arguments`` on line 168 the moment a real EventDataset reached
    ``dataset.transform(...)``. The pre-existing mock-based tests never exercised
    this path. This test exists to ensure the bug stays fixed.
    """

    def test_real_dataset_transform_does_not_typeerror(self):
        """convert_to_actions on a real Sportec dataset must not raise TypeError."""
        from kloppy import sportec  # type: ignore[import-not-found]
        from kloppy.domain import Provider  # type: ignore[import-not-found]
        from packaging import version

        ds = sportec.load_event(
            event_data=str(_KLOPPY_FIXTURES_DIR / "sportec_events.xml"),
            meta_data=str(_KLOPPY_FIXTURES_DIR / "sportec_meta.xml"),
        )

        # Whitelist Sportec for this test only (the whitelist add lands in a later task);
        # this isolates the bug-fix coverage from the whitelist add.
        original = dict(kloppy_mod._SUPPORTED_PROVIDERS)
        kloppy_mod._SUPPORTED_PROVIDERS[Provider.SPORTEC] = version.parse("3.15.0")
        try:
            # Must not raise TypeError. The conversion may emit warnings; that's fine.
            actions, _report = kloppy_mod.convert_to_actions(ds, game_id="bug_fix_smoke")
        finally:
            kloppy_mod._SUPPORTED_PROVIDERS.clear()
            kloppy_mod._SUPPORTED_PROVIDERS.update(original)

        assert isinstance(actions, pd.DataFrame)
        assert len(actions) > 0


class TestKloppySportec:
    """End-to-end conversion tests for the Sportec (IDSSE) provider."""

    def test_convert_to_actions_basic(self, sportec_dataset):
        """convert_to_actions returns (DataFrame, ConversionReport) with the canonical
        SPADL schema and at least one row from the Sportec fixture (29 events)."""
        actions, report = kloppy_mod.convert_to_actions(sportec_dataset, game_id="sportec_smoke")

        assert isinstance(actions, pd.DataFrame)
        # Schema check: every canonical column present, in declared order.
        assert list(actions.columns) == list(KLOPPY_SPADL_COLUMNS.keys())
        # Dtype check per schema.
        for col, expected_dtype in KLOPPY_SPADL_COLUMNS.items():
            assert str(actions[col].dtype) == expected_dtype, f"{col}: got {actions[col].dtype}, want {expected_dtype}"
        # Non-empty: the Sportec fixture has 29 events; some are excluded (CARD, GENERIC,
        # BALL_OUT, RECOVERY) so action count is < 29 but > 0.
        assert len(actions) > 0
        # Report shape.
        assert report.provider == "Kloppy"
        assert report.total_events > 0
        assert report.total_actions == len(actions)

    def test_no_unrecognized_event_types(self, sportec_dataset):
        """All Sportec event types are covered by either _MAPPED_EVENT_TYPES or _EXCLUDED_EVENT_TYPES.

        Catches future kloppy versions that introduce new event types we don't handle.
        """
        with warnings_mod.catch_warnings(record=True) as caught:
            warnings_mod.simplefilter("always")
            _, report = kloppy_mod.convert_to_actions(sportec_dataset, game_id="sportec_unrec")

        assert report.unrecognized_counts == {}
        unrec_warnings = [str(w.message) for w in caught if "unrecognized event types" in str(w.message)]
        assert unrec_warnings == [], f"Got unrecognized-event warnings: {unrec_warnings}"

    def test_action_id_unique_and_zero_indexed(self, sportec_dataset):
        """action_id must be range(len(actions)) per game_id."""
        actions, _ = kloppy_mod.convert_to_actions(sportec_dataset, game_id="sportec_aid")
        assert actions["action_id"].tolist() == list(range(len(actions)))

    def test_preserve_native_with_dict_raw_event(self, sportec_dataset):
        """preserve_native surfaces a raw_event field as an extra column."""
        first_event = next(iter(sportec_dataset.events))
        raw_keys = list(first_event.raw_event.keys())
        # Pick a key that doesn't collide with KLOPPY_SPADL_COLUMNS.
        candidate = next((k for k in raw_keys if k not in KLOPPY_SPADL_COLUMNS), None)
        assert candidate is not None, f"Sportec raw_event has no non-schema-overlapping key. Keys: {raw_keys}"

        actions, _ = kloppy_mod.convert_to_actions(sportec_dataset, game_id="sportec_pn", preserve_native=[candidate])
        assert candidate in actions.columns
        # At least the first row should have a non-NaN value for the preserved column
        # (synthetic dribble rows get NaN; the very first action originates from a real event).
        assert actions[candidate].notna().any()

    def test_input_dataset_not_mutated(self, sportec_dataset):
        """convert_to_actions must not mutate the input dataset's metadata or event count."""
        before_provider = sportec_dataset.metadata.provider
        before_coord_sys_id = id(sportec_dataset.metadata.coordinate_system)
        before_event_count = len(sportec_dataset.events)

        _, _ = kloppy_mod.convert_to_actions(sportec_dataset, game_id="sportec_mut")

        assert sportec_dataset.metadata.provider == before_provider
        assert id(sportec_dataset.metadata.coordinate_system) == before_coord_sys_id
        assert len(sportec_dataset.events) == before_event_count


class TestKloppyMetrica:
    """End-to-end conversion tests for the Metrica Sports provider."""

    def test_convert_to_actions_basic(self, metrica_dataset):
        """convert_to_actions returns (DataFrame, ConversionReport) with the canonical
        SPADL schema for the Metrica fixture (3594 events)."""
        actions, report = kloppy_mod.convert_to_actions(metrica_dataset, game_id="metrica_smoke")

        assert isinstance(actions, pd.DataFrame)
        assert list(actions.columns) == list(KLOPPY_SPADL_COLUMNS.keys())
        for col, expected_dtype in KLOPPY_SPADL_COLUMNS.items():
            assert str(actions[col].dtype) == expected_dtype, f"{col}: got {actions[col].dtype}, want {expected_dtype}"
        assert len(actions) > 0
        assert report.provider == "Kloppy"
        assert report.total_events > 0
        assert report.total_actions == len(actions)

    def test_no_unrecognized_event_types(self, metrica_dataset):
        """All Metrica event types are covered by either _MAPPED_EVENT_TYPES or _EXCLUDED_EVENT_TYPES."""
        with warnings_mod.catch_warnings(record=True) as caught:
            warnings_mod.simplefilter("always")
            _, report = kloppy_mod.convert_to_actions(metrica_dataset, game_id="metrica_unrec")

        assert report.unrecognized_counts == {}
        unrec_warnings = [str(w.message) for w in caught if "unrecognized event types" in str(w.message)]
        assert unrec_warnings == [], f"Got unrecognized-event warnings: {unrec_warnings}"

    def test_action_id_unique_and_zero_indexed(self, metrica_dataset):
        """action_id must be range(len(actions)) per game_id."""
        actions, _ = kloppy_mod.convert_to_actions(metrica_dataset, game_id="metrica_aid")
        assert actions["action_id"].tolist() == list(range(len(actions)))

    def test_preserve_native_with_dict_raw_event(self, metrica_dataset):
        """preserve_native surfaces a raw_event field as an extra column."""
        first_event = next(iter(metrica_dataset.events))
        raw_keys = list(first_event.raw_event.keys())
        candidate = next((k for k in raw_keys if k not in KLOPPY_SPADL_COLUMNS), None)
        assert candidate is not None, f"Metrica raw_event has no non-schema-overlapping key. Keys: {raw_keys}"

        actions, _ = kloppy_mod.convert_to_actions(metrica_dataset, game_id="metrica_pn", preserve_native=[candidate])
        assert candidate in actions.columns
        assert actions[candidate].notna().any()

    def test_input_dataset_not_mutated(self, metrica_dataset):
        """convert_to_actions must not mutate the input dataset's metadata or event count."""
        before_provider = metrica_dataset.metadata.provider
        before_coord_sys_id = id(metrica_dataset.metadata.coordinate_system)
        before_event_count = len(metrica_dataset.events)

        _, _ = kloppy_mod.convert_to_actions(metrica_dataset, game_id="metrica_mut")

        assert metrica_dataset.metadata.provider == before_provider
        assert id(metrica_dataset.metadata.coordinate_system) == before_coord_sys_id
        assert len(metrica_dataset.events) == before_event_count


class TestKloppyCoordinateClamping:
    """Output coords must be clamped to [0, field_length] x [0, field_width]
    (105 x 68 m), matching the convention established by StatsBomb / Wyscout / Opta
    converters."""

    @pytest.mark.parametrize("fixture_name", ["sportec_dataset", "metrica_dataset"])
    def test_clamps_to_pitch_bounds(self, request, fixture_name):
        """All start_x, start_y, end_x, end_y values must lie in the SPADL frame."""
        dataset = request.getfixturevalue(fixture_name)
        actions, _ = kloppy_mod.convert_to_actions(dataset, game_id="clamp_test")

        L = spadlconfig.field_length  # 105.0
        W = spadlconfig.field_width  # 68.0

        for col, upper in [("start_x", L), ("end_x", L), ("start_y", W), ("end_y", W)]:
            col_min = actions[col].min()
            col_max = actions[col].max()
            assert col_min >= 0, f"{col}.min()={col_min} (must be >= 0)"
            assert col_max <= upper, f"{col}.max()={col_max} (must be <= {upper})"


class TestKloppyConversionReport:
    """ConversionReport shape and provider-whitelist warning behaviour."""

    @pytest.mark.parametrize(
        "provider_name,fixture_name",
        [
            ("sportec", "sportec_dataset"),
            ("metrica", "metrica_dataset"),
        ],
    )
    def test_no_unrecognized_provider_warning(self, request, provider_name, fixture_name):
        """A whitelisted provider must NOT trigger the 'not yet supported' warning."""
        dataset = request.getfixturevalue(fixture_name)
        with warnings_mod.catch_warnings(record=True) as caught:
            warnings_mod.simplefilter("always")
            _, _ = kloppy_mod.convert_to_actions(dataset, game_id=f"{provider_name}_warn")

        provider_warnings = [str(w.message) for w in caught if "not yet supported" in str(w.message)]
        assert provider_warnings == [], f"{provider_name} should be whitelisted; got warning(s): {provider_warnings}"

    @pytest.mark.parametrize("fixture_name", ["sportec_dataset", "metrica_dataset"])
    def test_report_count_dicts_disjoint(self, request, fixture_name):
        """ConversionReport mapped/excluded/unrecognized count dicts must be pairwise disjoint."""
        dataset = request.getfixturevalue(fixture_name)
        _, report = kloppy_mod.convert_to_actions(dataset, game_id="report_disjoint")

        mapped = set(report.mapped_counts.keys())
        excluded = set(report.excluded_counts.keys())
        unrecognized = set(report.unrecognized_counts.keys())
        assert mapped & excluded == set()
        assert mapped & unrecognized == set()
        assert excluded & unrecognized == set()


class TestKloppyGameIdAutoDerive:
    """When the caller omits ``game_id``, fall back to the kloppy dataset's own
    ``metadata.game_id`` (stringified to match the tracking gateway), so kloppy-gateway
    events and frames share a join-compatible ``game_id`` out of the box. This is the
    library-side fix for the IDSSE/Sportec failure where SPADL actions carried
    ``game_id=None`` and never joined to the tracking frames. A caller-supplied
    ``game_id`` is always respected verbatim (ADR-001).
    """

    def test_derives_game_id_from_metadata_when_omitted(self, sportec_dataset):
        # The vendored Sportec fixture carries metadata.game_id == 'DFL-MAT-003BN1'.
        expected = str(sportec_dataset.metadata.game_id)
        assert expected and expected != "None"
        actions, _ = kloppy_mod.convert_to_actions(sportec_dataset)  # game_id omitted
        assert (actions["game_id"] == expected).all()

    def test_explicit_game_id_overrides_metadata(self, sportec_dataset):
        # A caller value wins over metadata.game_id (no silent override of the caller).
        actions, _ = kloppy_mod.convert_to_actions(sportec_dataset, game_id="explicit_override")
        assert (actions["game_id"] == "explicit_override").all()

    def test_none_metadata_game_id_stays_none(self, metrica_dataset):
        # The Metrica fixture has metadata.game_id == None; with no caller value the
        # column stays NaN/None (graceful — no crash, no fabricated id).
        assert metrica_dataset.metadata.game_id is None
        actions, _ = kloppy_mod.convert_to_actions(metrica_dataset)  # game_id omitted
        assert actions["game_id"].isna().all()


class TestKloppyDirectionOfPlay:
    """The kloppy converter must apply the canonical absolute-frame → SPADL LTR mirror.

    Pre-1.7.0, the kloppy converter stayed in kloppy's HOME_AWAY orientation
    (home plays LTR, away plays RTL) while StatsBomb / Wyscout / Opta all
    flipped away-team coords for canonical "all-actions-LTR" SPADL convention.
    1.7.0 unified the convention via _fix_direction_of_play; 3.0.0 (PR-S22 /
    ADR-006) routed it through the explicit ``to_spadl_ltr`` dispatcher with
    ``input_convention=ABSOLUTE_FRAME_HOME_RIGHT``. Behaviour preserved.
    """

    def test_away_team_actions_have_flipped_coordinates(self, sportec_dataset):
        """Per-event flip detection: known away-team Sportec event has source
        kloppy-normalized x=0.5641, which without flip projects to ~59.3 in
        SPADL coords and post-flip projects to ~45.7. Asserting the post-flip
        value (within 1m tolerance for kloppy's coord-transform rounding)."""
        actions, _ = kloppy_mod.convert_to_actions(sportec_dataset, game_id="dop_test")

        home_team_id = sportec_dataset.metadata.teams[0].team_id
        away_actions = actions[actions["team_id"] != home_team_id]
        assert len(away_actions) > 0

        # All coords must lie in the SPADL frame after clamp.
        assert 0 <= away_actions["start_x"].min()
        assert away_actions["start_x"].max() <= spadlconfig.field_length

        # Find the canonical away-team event by event_id (deterministic in fixture).
        target = actions[actions["original_event_id"] == "17364900000006"]
        assert len(target) == 1, "expected one action for known Sportec away event"
        # Source kloppy x = 0.5641 (normalized [0,1]) on 100m DFL pitch ≈ 59.3 in SPADL.
        # Post-flip: 105 - 59.3 ≈ 45.7. Pre-flip: 59.3. Tolerance: ±2m.
        post_flip_x = target["start_x"].iloc[0]
        assert 43.5 < post_flip_x < 47.5, (
            f"start_x={post_flip_x} — expected ~45.7 (post-flip). "
            f"If you see ~59.3, the SPADL LTR mirror (to_spadl_ltr / ABSOLUTE_FRAME_HOME_RIGHT) "
            f"was NOT applied -- check spadl/kloppy.py."
        )


class TestKloppyBlockDetection:
    """Block-detection columns (TF-51 prereq): shot_blocked from ShotResult.BLOCKED;
    cross_blocked always pd.NA on the kloppy gateway (BD-2)."""

    def test_shot_blocked_true_on_blocked_shot(self, metrica_dataset):
        """The metrica_events.json fixture has 3 blocked shots. shot_blocked must be
        True on exactly those, non-NA on every shot row, and cross_blocked all-NA.

        The sample's ``player`` field is None, so this asserts on the shot_blocked
        count/non-NA contract, not on player_id. The kloppy gateway strict-projects
        to the id schema (no ``type_name`` column), so shots are filtered by
        ``type_id`` over the shot family.
        """
        actions, _ = kloppy_mod.convert_to_actions(metrica_dataset)
        shot_type_ids = {spadlconfig.actiontype_id[t] for t in ("shot", "shot_freekick", "shot_penalty")}
        shots = actions[actions["type_id"].isin(shot_type_ids)]
        assert (shots["shot_blocked"] == True).sum() == 3  # noqa: E712
        assert shots["shot_blocked"].notna().all()
        assert actions["cross_blocked"].isna().all()
