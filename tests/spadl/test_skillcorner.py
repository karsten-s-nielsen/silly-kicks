"""SkillCorner SPADL converter tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl.schema import KLOPPY_SPADL_COLUMNS, SKILLCORNER_SPADL_COLUMNS, ConversionReport

_FIXTURE_DIR = Path(__file__).parent.parent / "datasets" / "skillcorner"
_KEEPERS = {"p5", "p13", "p15"}  # the players of the possessions after the shots with no goal of the two files


class TestSkillcornerSchema:
    """Schema constant structure."""

    def test_extends_kloppy_spadl_columns(self):
        for col, dtype in KLOPPY_SPADL_COLUMNS.items():
            assert col in SKILLCORNER_SPADL_COLUMNS
            assert SKILLCORNER_SPADL_COLUMNS[col] == dtype

    def test_has_action_provenance_column(self):
        assert "action_provenance" in SKILLCORNER_SPADL_COLUMNS
        assert SKILLCORNER_SPADL_COLUMNS["action_provenance"] == "object"

    def test_skillcorner_extra_columns(self):
        # action_provenance (native/derived) + result_source (completion-label tier, D-S8/G1) + time_source (ADR-146)
        extra = set(SKILLCORNER_SPADL_COLUMNS) - set(KLOPPY_SPADL_COLUMNS)
        assert extra == {"action_provenance", "result_source", "time_source"}
        assert SKILLCORNER_SPADL_COLUMNS["result_source"] == "object"


class TestCoordinateTransform:
    """Spec section 5.3: centered meters to SPADL 0-105 x 0-68 frame."""

    def test_center_spot_maps_to_pitch_center(self):
        from silly_kicks.spadl.skillcorner import _transform_coords

        x, y = _transform_coords(
            x=pd.Series([0.0]),
            y=pd.Series([0.0]),
            pitch_length=105,
            pitch_width=68,
        )
        assert abs(x.iloc[0] - 52.5) < 0.01
        assert abs(y.iloc[0] - 34.0) < 0.01

    def test_positive_corner_maps_to_top_right(self):
        from silly_kicks.spadl.skillcorner import _transform_coords

        x, y = _transform_coords(
            x=pd.Series([52.5]),
            y=pd.Series([34.0]),
            pitch_length=105,
            pitch_width=68,
        )
        assert abs(x.iloc[0] - 105.0) < 0.01
        assert abs(y.iloc[0] - 68.0) < 0.01

    def test_negative_corner_maps_to_bottom_left(self):
        from silly_kicks.spadl.skillcorner import _transform_coords

        x, y = _transform_coords(
            x=pd.Series([-52.5]),
            y=pd.Series([-34.0]),
            pitch_length=105,
            pitch_width=68,
        )
        assert abs(x.iloc[0] - 0.0) < 0.01
        assert abs(y.iloc[0] - 0.0) < 0.01

    def test_non_standard_pitch_rescales(self):
        """104m pitch: half_length=52, so x=52 rescales to 105.0."""
        from silly_kicks.spadl.skillcorner import _transform_coords

        x, y = _transform_coords(
            x=pd.Series([52.0]),
            y=pd.Series([34.0]),
            pitch_length=104,
            pitch_width=68,
        )
        assert abs(x.iloc[0] - 105.0) < 0.01
        assert abs(y.iloc[0] - 68.0) < 0.01

    def test_106m_pitch_rescales(self):
        """106m pitch: half_length=53, so x=53 rescales to 105.0."""
        from silly_kicks.spadl.skillcorner import _transform_coords

        x, _y = _transform_coords(
            x=pd.Series([53.0]),
            y=pd.Series([34.0]),
            pitch_length=106,
            pitch_width=68,
        )
        assert abs(x.iloc[0] - 105.0) < 0.01

    def test_nan_propagates(self):
        from silly_kicks.spadl.skillcorner import _transform_coords

        x, y = _transform_coords(
            x=pd.Series([float("nan")]),
            y=pd.Series([float("nan")]),
            pitch_length=105,
            pitch_width=68,
        )
        assert pd.isna(x.iloc[0])
        assert pd.isna(y.iloc[0])


class TestTimeParsing:
    """Spec section 5.5: parse time_start MM:SS.d string."""

    def test_simple_time(self):
        from silly_kicks.spadl.skillcorner import _parse_time_start

        result = _parse_time_start(pd.Series(["00:01.8"]))
        assert abs(result.iloc[0] - 1.8) < 0.01

    def test_multi_minute(self):
        from silly_kicks.spadl.skillcorner import _parse_time_start

        result = _parse_time_start(pd.Series(["12:34.5"]))
        assert abs(result.iloc[0] - (12 * 60 + 34.5)) < 0.01

    def test_zero_fraction(self):
        from silly_kicks.spadl.skillcorner import _parse_time_start

        result = _parse_time_start(pd.Series(["05:00.0"]))
        assert abs(result.iloc[0] - 300.0) < 0.01


class TestBodyPartDispatch:
    """Spec section 7.1.1: is_header -> head, hand_pass -> other, else -> foot."""

    def test_default_is_foot(self):
        from silly_kicks.spadl.skillcorner import _dispatch_bodypart

        result = _dispatch_bodypart(
            is_header=pd.Series([False]),
            hand_pass=pd.Series([False]),
        )
        assert result[0] == spadlconfig.bodypart_id["foot"]

    def test_header(self):
        from silly_kicks.spadl.skillcorner import _dispatch_bodypart

        result = _dispatch_bodypart(
            is_header=pd.Series([True]),
            hand_pass=pd.Series([False]),
        )
        assert result[0] == spadlconfig.bodypart_id["head"]

    def test_hand_pass(self):
        from silly_kicks.spadl.skillcorner import _dispatch_bodypart

        result = _dispatch_bodypart(
            is_header=pd.Series([False]),
            hand_pass=pd.Series([True]),
        )
        assert result[0] == spadlconfig.bodypart_id["other"]

    def test_header_takes_priority_over_hand(self):
        from silly_kicks.spadl.skillcorner import _dispatch_bodypart

        result = _dispatch_bodypart(
            is_header=pd.Series([True]),
            hand_pass=pd.Series([True]),
        )
        assert result[0] == spadlconfig.bodypart_id["head"]


# Cross typing: SkillCorner's own zone rule (_is_cross) is gone (ADR-133). The one geometric delivery rule is
# tested in tests/spadl/test_classify_deliveries.py and wired per converter in tests/spadl/test_converter_deliveries.py.


# --- Fixture loaders ---


def _load_basic_fixture():
    events = pd.read_csv(_FIXTURE_DIR / "basic_possessions.csv")
    with open(_FIXTURE_DIR / "match_metadata.json") as f:
        metadata = json.load(f)
    return events, metadata


def _load_derived_fixture():
    events = pd.read_csv(_FIXTURE_DIR / "derived_actions.csv")
    with open(_FIXTURE_DIR / "match_metadata.json") as f:
        metadata = json.load(f)
    return events, metadata


def test_preserve_native_gives_the_same_actions():
    """The output always has ``original_event_id``, so the option adds no second column of that name."""
    from silly_kicks.spadl import skillcorner

    events, metadata = _load_basic_fixture()
    plain, _ = skillcorner.convert_to_actions(events, metadata, goalkeeper_ids=_KEEPERS)
    kept, _ = skillcorner.convert_to_actions(events, metadata, goalkeeper_ids=_KEEPERS, preserve_native=True)
    assert plain["original_event_id"].notna().any()
    pd.testing.assert_frame_equal(kept, plain)


def test_block_columns_all_na_basic_and_derived():
    # SkillCorner records no shot/cross-block signal (real-data verified) -> both columns all pd.NA.
    # Cover BOTH fixtures: the derived-actions path exercises the `[actions.columns]` merge that
    # would crash if the columns were added to the native dict instead of after the concat.
    from silly_kicks.spadl.skillcorner import convert_to_actions

    for events, meta in (_load_basic_fixture(), _load_derived_fixture()):
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        # cross_native too: SkillCorner has no native cross label (ADR-133).
        for col in ("shot_blocked", "cross_blocked", "cross_native"):
            assert str(actions[col].dtype) == "boolean"
            assert actions[col].isna().all()


# --- Main converter tests ---


class TestConvertToActionsContract:
    """Contract: return shape, schema, dtypes."""

    def test_returns_tuple(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        result = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], pd.DataFrame)
        assert isinstance(result[1], ConversionReport)

    def test_output_schema_matches(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        expected_cols = set(SKILLCORNER_SPADL_COLUMNS.keys())
        assert set(actions.columns) == expected_cols

    def test_dtypes_match_schema(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        for col, expected_dtype in SKILLCORNER_SPADL_COLUMNS.items():
            assert str(actions[col].dtype) == expected_dtype, (
                f"Column {col}: expected {expected_dtype}, got {actions[col].dtype}"
            )

    def test_provenance_values(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        valid = {"native", "derived"}
        assert set(actions["action_provenance"].unique()) <= valid

    def test_conversion_report_provider(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        _, report = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        assert report.provider == "skillcorner"


class TestActionDispatch:
    """Spec section 3.1: end_type + game_interruption_before dispatch."""

    def test_pass_dispatched(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        named = actions.merge(spadlconfig.actiontypes_df(), how="left")
        assert "pass" in named["type_name"].values

    def test_shot_dispatched(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        named = actions.merge(spadlconfig.actiontypes_df(), how="left")
        assert "shot" in named["type_name"].values

    def test_goal_is_success(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        shots = actions[actions["type_id"] == spadlconfig.actiontype_id["shot"]]
        goal_shots = shots[shots["result_id"] == spadlconfig.result_id["success"]]
        assert len(goal_shots) >= 1

    def test_clearance_dispatched(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        named = actions.merge(spadlconfig.actiontypes_df(), how="left")
        assert "clearance" in named["type_name"].values

    def test_goalkick_dispatched(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        named = actions.merge(spadlconfig.actiontypes_df(), how="left")
        assert "goalkick" in named["type_name"].values

    def test_throw_in_dispatched(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        named = actions.merge(spadlconfig.actiontypes_df(), how="left")
        assert "throw_in" in named["type_name"].values

    def test_foul_dispatched(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        named = actions.merge(spadlconfig.actiontypes_df(), how="left")
        assert "foul" in named["type_name"].values

    def test_crosses_start_wide(self):
        # ADR-133: crosses come from the one geometric rule, not the old zone rule. The full rule is checked per
        # converter in tests/spadl/test_converter_deliveries.py; here, every SkillCorner cross starts wide.
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        named = actions.merge(spadlconfig.actiontypes_df(), how="left")
        crosses = named[named["type_name"] == "cross"]
        assert ((crosses["start_y"] < 13.84) | (crosses["start_y"] > 54.16)).all()

    def test_possession_loss_is_non_action(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        named = actions.merge(spadlconfig.actiontypes_df(), how="left")
        assert "non_action" in named["type_name"].values

    def test_header_bodypart(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        head_actions = actions[actions["bodypart_id"] == spadlconfig.bodypart_id["head"]]
        assert len(head_actions) >= 1

    def test_hand_pass_bodypart(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        other_actions = actions[actions["bodypart_id"] == spadlconfig.bodypart_id["other"]]
        assert len(other_actions) >= 1


class TestEndCoordinates:
    """Spec section 5.4: pass uses player_targeted_x_reception, fallback to x_end."""

    def test_pass_with_targeted_reception_uses_reception(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        # Row 1 is a pass with targeted_x_reception=15.0 vs x_end=8.0
        passes = actions[actions["type_id"] == spadlconfig.actiontype_id["pass"]]
        first_pass = passes.iloc[0]
        expected_end_x = (15.0 / 52.5) * 52.5 + 52.5  # = 67.5
        assert abs(first_pass["end_x"] - expected_end_x) < 0.5

    def test_pass_without_targeted_reception_ends_at_the_next_reception(self):
        # ADR-133: x_end is the pass's START (the kick point). ADR-133: a pass
        # without a targeted receiver ends at the next possession's RECEPTION, the ball's destination, not at the
        # next kick.
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_basic_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        row = actions[actions["original_event_id"] == "8_1"].iloc[0]  # no targeted_x_reception
        assert (row["start_x"], row["start_y"]) == pytest.approx((18.0 + 52.5, 12.0 + 34.0))
        # the next possession is 8_2, received at x_start=40, y_start=-30 (and kicked at 42, -28)
        assert (row["end_x"], row["end_y"]) == pytest.approx((40.0 + 52.5, -30.0 + 34.0))


class TestDerivedActions:
    """Spec section 4: dual-action production, start_type interceptions, OBE tackles, keeper saves."""

    def test_interception_with_obe_upgraded_to_tackle(self):
        """Row 2 + OBE row 3: pass_interception + direct_regain -> tackle."""
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_derived_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        tackles = actions[actions["type_id"] == spadlconfig.actiontype_id["tackle"]]
        assert len(tackles) >= 1

    def test_recovery_with_obe_upgraded_to_tackle(self):
        """Row 4 + OBE row 5: recovery + direct_regain -> tackle."""
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_derived_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        tackles = actions[actions["type_id"] == spadlconfig.actiontype_id["tackle"]]
        assert len(tackles) >= 2

    def test_interception_without_obe_stays_interception(self):
        """Rows 8-9: interceptions with no nearby OBE -> interception (not tackle)."""
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_derived_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        interceptions = actions[actions["type_id"] == spadlconfig.actiontype_id["interception"]]
        assert len(interceptions) >= 1

    def test_keeper_save_after_shot(self):
        """Rows 6-7: shot followed by opponent possession -> keeper_save."""
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_derived_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        ks = actions[actions["type_id"] == spadlconfig.actiontype_id["keeper_save"]]
        assert len(ks) >= 1
        assert (ks["action_provenance"] == "derived").all()

    def test_dual_action_interception_before_native(self):
        """Spec section 4 dual-action: derived defensive action ordered before its native action."""
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_derived_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        named = actions.merge(spadlconfig.actiontypes_df(), how="left")

        derived = named[named["action_provenance"] == "derived"]
        defensive = derived[derived["type_name"].isin({"interception", "tackle"})]
        assert len(defensive) >= 1
        # Each derived defensive action must have a later native action in the stream
        for idx in defensive.index:
            pos = actions.index.get_loc(idx)
            remaining = named.iloc[pos + 1 :]  # type: ignore[operator]
            native_after = remaining[remaining["action_provenance"] == "native"]
            assert len(native_after) > 0, f"No native action after defensive at pos {pos}"

    def test_derived_actions_have_provenance(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_derived_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        derived = actions[actions["action_provenance"] == "derived"]
        assert len(derived) >= 3

    def test_dribbles_are_derived(self):
        from silly_kicks.spadl.skillcorner import convert_to_actions

        events, meta = _load_derived_fixture()
        actions, _ = convert_to_actions(events, meta, goalkeeper_ids=_KEEPERS)
        dribbles = actions[actions["type_id"] == spadlconfig.actiontype_id["dribble"]]
        if len(dribbles) > 0:
            assert (dribbles["action_provenance"] == "derived").all()


def test_a_time_column_with_no_text_converts_as_every_time_missing():
    """Fails when a time column that holds no text raises: float64 NaN is the dtype of an empty column read from a
    file, so every time is missing, and the conversion equals that of the same column spelled as text (ADR-141). 4.154.0
    raised an unnamed AttributeError in _parse_time_start."""
    from tests.spadl._converter_cases import CONVERTER_CASES

    cc = CONVERTER_CASES["skillcorner"]
    native = cc.build_input().reset_index(drop=True)
    no_text = pd.Series([np.nan] * len(native), dtype=object)
    want = cc.run(native.assign(time_start=no_text, time_end=no_text))
    got = cc.run(native.assign(time_start=np.nan, time_end=np.nan))
    pd.testing.assert_frame_equal(got, want)
