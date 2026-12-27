"""Tests for ``silly_kicks.atomic.spadl.utils.add_possessions`` (added in 1.5.0).

Atomic-SPADL counterpart to ``silly_kicks.spadl.utils.add_possessions``.

Algorithm parity with the standard helper, with two atomic-specific adaptations:

  - Set-piece restart names match the post-collapse atomic action types:
    ``corner`` / ``freekick`` (NOT ``corner_short`` / ``corner_crossed`` /
    ``freekick_short`` / ``freekick_crossed``) plus ``throw_in`` / ``goalkick``
    which are not collapsed.
  - ``yellow_card`` and ``red_card`` synthetic atomic rows do NOT trigger
    possession boundaries — they inherit the surrounding possession state.
    The carve-out for set-piece-after-foul still fires when the chain is
    ``... → foul → yellow_card → freekick`` (cards appear between foul and
    restart in atomic streams).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from silly_kicks.atomic.spadl import config as atomic_config
from silly_kicks.atomic.spadl import convert_to_atomic
from silly_kicks.atomic.spadl.utils import add_possessions
from tests.atomic._atomic_test_fixtures import (
    _df,
    _make_atomic_action,
    _make_atomic_card,
    _make_atomic_pass_action,
    _make_atomic_receival,
)
from tests.spadl._gk_test_fixtures import _make_action


class TestAddPossessionsContract:
    def test_returns_dataframe(self):
        actions = _df([_make_atomic_action(action_id=0)])
        result = add_possessions(actions)
        assert isinstance(result, pd.DataFrame)

    def test_adds_possession_id_column(self):
        actions = _df([_make_atomic_action(action_id=0)])
        result = add_possessions(actions)
        assert "possession_id" in result.columns

    def test_possession_id_dtype_is_int64(self):
        actions = _df([_make_atomic_action(action_id=0), _make_atomic_action(action_id=1, time_seconds=1.0)])
        result = add_possessions(actions)
        assert result["possession_id"].dtype == np.int64

    def test_preserves_all_input_columns(self):
        actions = _df([_make_atomic_action(action_id=0)])
        actions["custom_col"] = "preserved"
        result = add_possessions(actions)
        assert "custom_col" in result.columns
        assert list(result["custom_col"]) == ["preserved"]

    def test_empty_input_returns_empty_with_possession_id(self):
        actions = _df([_make_atomic_action(action_id=0)]).iloc[0:0]
        result = add_possessions(actions)
        assert "possession_id" in result.columns
        assert len(result) == 0

    def test_does_not_mutate_input(self):
        actions = _df([_make_atomic_action(action_id=0)])
        cols_before = list(actions.columns)
        add_possessions(actions)
        assert list(actions.columns) == cols_before, "input df should not be mutated"

    def test_returns_same_row_count(self):
        actions = _df([_make_atomic_action(action_id=i, time_seconds=float(i)) for i in range(10)])
        result = add_possessions(actions)
        assert len(result) == len(actions)


class TestSameTeamSamePossession:
    def test_two_same_team_passes_share_possession_id(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[0] == result["possession_id"].iloc[1]

    def test_pass_then_receival_same_possession(self):
        actions = _df(
            [
                _make_atomic_pass_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_receival(action_id=1, team_id=100, time_seconds=0.5),
            ]
        )
        result = add_possessions(actions)
        # Pass + receival are both team 100 → same possession.
        assert result["possession_id"].iloc[0] == result["possession_id"].iloc[1]


class TestTeamChangeNewPossession:
    def test_team_change_increments_possession_id(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=200, time_seconds=1.0, type_name="pass"),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 1

    def test_alternating_teams_unique_possession_ids(self):
        actions = _df(
            [_make_atomic_action(action_id=i, team_id=100 + (i % 2) * 100, time_seconds=float(i)) for i in range(6)]
        )
        result = add_possessions(actions)
        assert list(result["possession_id"]) == [0, 1, 2, 3, 4, 5]


class TestPeriodChange:
    def test_period_change_within_game_increments_counter(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, period_id=1, team_id=100, time_seconds=2700.0),
                _make_atomic_action(action_id=1, period_id=2, team_id=100, time_seconds=0.0),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 1


class TestGameChange:
    def test_game_change_resets_counter_to_zero(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, game_id=1, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, game_id=1, team_id=200, time_seconds=1.0),
                _make_atomic_action(action_id=0, game_id=2, team_id=100, time_seconds=0.0),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[2] == 0

    def test_multi_game_counter_independent(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, game_id=1, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, game_id=1, team_id=200, time_seconds=1.0),
                _make_atomic_action(action_id=0, game_id=2, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, game_id=2, team_id=100, time_seconds=1.0),
            ]
        )
        result = add_possessions(actions)
        per_game = result.groupby("game_id")["possession_id"].agg(["min", "max"])
        assert per_game.loc[1, "min"] == 0
        assert per_game.loc[1, "max"] == 1
        assert per_game.loc[2, "min"] == 0
        assert per_game.loc[2, "max"] == 0


class TestMaxGapTimeout:
    def test_long_gap_starts_new_possession_same_team(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=10.0),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[1] == 1

    def test_default_5s_threshold_just_under_keeps_possession(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=4.9),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[0] == result["possession_id"].iloc[1]

    def test_custom_max_gap_seconds(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.5),
            ]
        )
        result = add_possessions(actions, max_gap_seconds=1.0)
        assert result["possession_id"].iloc[0] != result["possession_id"].iloc[1]


class TestSetPieceCarveOut:
    """Set-piece carve-out adapted for atomic's collapsed type names."""

    def test_freekick_after_opposing_foul_retains_possession(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=200, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0, type_name="foul"),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=2.0, type_name="freekick"),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 1
        assert result["possession_id"].iloc[2] == 1, (
            "free kick after opposing-team foul should retain the previous possession"
        )

    def test_corner_after_opposing_foul_retains_possession(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=200, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0, type_name="foul"),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=2.0, type_name="corner"),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[2] == 1

    def test_throw_in_after_foul_retains(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=200, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0, type_name="foul"),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=2.0, type_name="throw_in"),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[2] == 1

    def test_goalkick_after_foul_retains(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=200, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0, type_name="foul"),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=2.0, type_name="goalkick"),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[2] == 1

    def test_carve_out_disabled(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=200, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0, type_name="foul"),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=2.0, type_name="freekick"),
            ]
        )
        result = add_possessions(actions, retain_on_set_pieces=False)
        assert result["possession_id"].iloc[2] == 2

    def test_carve_out_does_not_apply_to_normal_pass(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=200, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0, type_name="foul"),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=2.0, type_name="pass"),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[2] == 2

    def test_corner_after_opposing_clearance_does_not_retain(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=200, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0, type_name="clearance"),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=2.0, type_name="corner"),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[1] == 1
        assert result["possession_id"].iloc[2] == 2


class TestYellowRedCardsBetweenFoulAndRestart:
    """In atomic streams, yellow_card / red_card synthetic rows appear between
    a foul and the resulting set-piece restart. They must NOT break the carve-out."""

    def test_yellow_card_between_foul_and_freekick_carve_out_still_fires(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=200, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0, type_name="foul"),
                _make_atomic_card(action_id=2, card="yellow_card", team_id=100, time_seconds=1.0),
                _make_atomic_action(action_id=3, team_id=200, time_seconds=2.0, type_name="freekick"),
            ]
        )
        result = add_possessions(actions)
        # foul gets a new possession (team change A → fouler), card inherits the foul's id,
        # freekick retains via carve-out (looks past the card to the foul).
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 1  # foul
        assert result["possession_id"].iloc[2] == 1  # yellow_card inherits
        assert result["possession_id"].iloc[3] == 1, (
            "freekick after foul→yellow_card→freekick should still retain via carve-out"
        )

    def test_red_card_between_foul_and_freekick_carve_out_still_fires(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=200, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0, type_name="foul"),
                _make_atomic_card(action_id=2, card="red_card", team_id=100, time_seconds=1.0),
                _make_atomic_action(action_id=3, team_id=200, time_seconds=2.0, type_name="freekick"),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[3] == 1

    def test_yellow_card_alone_does_not_create_boundary(self):
        # Pass(A) → foul(B) → yellow_card(B): yellow_card inherits foul's possession id,
        # does not increment.
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=200, time_seconds=1.0, type_name="foul"),
                _make_atomic_card(action_id=2, card="yellow_card", team_id=200, time_seconds=1.0),
            ]
        )
        result = add_possessions(actions)
        # foul at team-change → possession 1; card inherits → also 1.
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 1
        assert result["possession_id"].iloc[2] == 1, (
            "yellow_card has the fouler's team id but should NOT create its own possession boundary"
        )


class TestMonotonic:
    def test_possession_id_monotonic_within_game(self):
        rng = np.random.default_rng(42)
        rows = []
        teams = [100, 200]
        for i in range(30):
            team = int(teams[rng.integers(0, 2)])
            rows.append(_make_atomic_action(action_id=i, team_id=team, time_seconds=float(i), type_name="pass"))
        actions = _df(rows)
        result = add_possessions(actions)
        ids = result.sort_values(["game_id", "period_id", "action_id"])["possession_id"].to_numpy()
        diffs = np.diff(ids)
        assert (diffs >= 0).all(), f"possession_id must be non-decreasing within game; got diffs {diffs}"

    def test_possession_id_starts_at_zero_per_game(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, game_id=1, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=0, game_id=2, team_id=200, time_seconds=0.0),
            ]
        )
        result = add_possessions(actions)
        per_game_first = (
            result.sort_values(["game_id", "period_id", "action_id"]).groupby("game_id")["possession_id"].first()
        )
        assert per_game_first.loc[1] == 0
        assert per_game_first.loc[2] == 0


class TestCombinedBoundaries:
    def test_period_change_overrides_set_piece_carve_out(self):
        actions = _df(
            [
                _make_atomic_action(
                    action_id=0,
                    period_id=1,
                    team_id=100,
                    time_seconds=2700.0,
                    type_name="foul",
                ),
                _make_atomic_action(action_id=1, period_id=2, team_id=200, time_seconds=0.0, type_name="freekick"),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 1

    def test_long_gap_overrides_set_piece_carve_out(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=200, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0, type_name="foul"),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=10.0, type_name="freekick"),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[2] == 2


class TestSortOrder:
    def test_unsorted_input_is_sorted_internally(self):
        actions = _df(
            [
                _make_atomic_action(action_id=2, team_id=200, time_seconds=2.0),
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=1.0),
            ]
        )
        result = add_possessions(actions).sort_values("action_id").reset_index(drop=True)
        assert result["possession_id"].iloc[0] == result["possession_id"].iloc[1]
        assert result["possession_id"].iloc[2] != result["possession_id"].iloc[0]


class TestErrors:
    def test_missing_required_column_raises(self):
        actions = _df([_make_atomic_action(action_id=0)]).drop(columns=["game_id"])
        with pytest.raises(ValueError, match=r"missing|required"):
            add_possessions(actions)

    def test_negative_max_gap_seconds_raises(self):
        actions = _df([_make_atomic_action(action_id=0)])
        with pytest.raises(ValueError, match="max_gap_seconds"):
            add_possessions(actions, max_gap_seconds=-1.0)


# ---------------------------------------------------------------------------
# Rule 1: brief-opposing-action merge — added in 2.1.0 (atomic mirror)
# ---------------------------------------------------------------------------


class TestAtomicBriefOpposingMerge:
    """Atomic-SPADL counterpart of TestBriefOpposingMerge.

    ``merge_brief_opposing_actions`` + ``brief_window_seconds`` pair —
    both must be > 0 to enable; both 0 to disable.
    """

    def test_aba_within_window_suppresses_boundary(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=200, time_seconds=1.0),
                _make_atomic_action(action_id=2, team_id=100, time_seconds=2.0),
            ]
        )
        result = add_possessions(actions, merge_brief_opposing_actions=1, brief_window_seconds=2.0)
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 0
        assert result["possession_id"].iloc[2] == 0

    def test_aba_outside_window_keeps_boundary(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=200, time_seconds=1.0),
                _make_atomic_action(action_id=2, team_id=100, time_seconds=3.0),
            ]
        )
        result = add_possessions(actions, merge_brief_opposing_actions=1, brief_window_seconds=1.5)
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 1
        assert result["possession_id"].iloc[2] == 2

    def test_abba_within_window_with_n_eq_2_suppresses(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=200, time_seconds=0.5),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=1.0),
                _make_atomic_action(action_id=3, team_id=100, time_seconds=1.5),
            ]
        )
        result = add_possessions(actions, merge_brief_opposing_actions=2, brief_window_seconds=2.0)
        assert result["possession_id"].nunique() == 1

    def test_disabled_when_both_zero(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=200, time_seconds=1.0),
                _make_atomic_action(action_id=2, team_id=100, time_seconds=2.0),
            ]
        )
        with_rule_off = add_possessions(actions, merge_brief_opposing_actions=0, brief_window_seconds=0.0)
        baseline = add_possessions(actions)
        assert (with_rule_off["possession_id"] == baseline["possession_id"]).all()

    def test_partial_config_actions_only_raises(self):
        actions = _df([_make_atomic_action(action_id=0)])
        with pytest.raises(ValueError, match=r"both"):
            add_possessions(actions, merge_brief_opposing_actions=2, brief_window_seconds=0.0)

    def test_partial_config_seconds_only_raises(self):
        actions = _df([_make_atomic_action(action_id=0)])
        with pytest.raises(ValueError, match=r"both"):
            add_possessions(actions, merge_brief_opposing_actions=0, brief_window_seconds=2.0)

    def test_negative_actions_raises(self):
        actions = _df([_make_atomic_action(action_id=0)])
        with pytest.raises(ValueError, match=r"merge_brief_opposing_actions"):
            add_possessions(actions, merge_brief_opposing_actions=-1, brief_window_seconds=2.0)

    def test_negative_seconds_raises(self):
        actions = _df([_make_atomic_action(action_id=0)])
        with pytest.raises(ValueError, match=r"brief_window_seconds"):
            add_possessions(actions, merge_brief_opposing_actions=1, brief_window_seconds=-0.5)

    def test_works_through_card_transparency(self):
        # Atomic-only test: cards between A and B must not interfere with
        # brief-merge look-ahead. A pass at t=0, yellow_card at t=0.5 (transparent),
        # B pass at t=1.0, A pass at t=2.0. With N=1 T=2.0 the rule should still
        # merge A→B→A across the (transparent) card row.
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0, type_name="pass"),
                _make_atomic_card(action_id=1, card="yellow_card", team_id=100, time_seconds=0.5),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=1.0, type_name="pass"),
                _make_atomic_action(action_id=3, team_id=100, time_seconds=2.0, type_name="pass"),
            ]
        )
        result = add_possessions(actions, merge_brief_opposing_actions=1, brief_window_seconds=2.0)
        # The card is transparent; the non-card subset is [pass A, pass B, pass A]
        # which is the canonical ABA brief-merge case. All non-card rows merge to 0;
        # the card inherits via forward-fill.
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 0  # card inherits
        assert result["possession_id"].iloc[2] == 0
        assert result["possession_id"].iloc[3] == 0


# ---------------------------------------------------------------------------
# Rule 2: defensive transitions — added in 2.1.0 (atomic mirror)
# ---------------------------------------------------------------------------


class TestAtomicDefensiveTransitions:
    """Atomic-SPADL counterpart of TestDefensiveTransitions.

    Action types in ``defensive_transition_types`` do NOT trigger team-change
    boundaries on their own. Atomic action vocabulary differs slightly from
    standard (e.g. ``corner`` instead of ``corner_short``), but the canonical
    defensive types (``interception``, ``clearance``, ``tackle``, ``bad_touch``)
    exist in both vocabularies.
    """

    def test_interception_does_not_trigger_boundary(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=200, time_seconds=1.0, type_name="interception"),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=2.0, type_name="pass"),
            ]
        )
        result = add_possessions(actions, defensive_transition_types=("interception",))
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 0
        assert result["possession_id"].iloc[2] == 0

    def test_pass_after_interception_keeps_separate_possession_when_recovered(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=200, time_seconds=1.0, type_name="interception"),
                _make_atomic_action(action_id=2, team_id=100, time_seconds=2.0, type_name="pass"),
            ]
        )
        result = add_possessions(actions, defensive_transition_types=("interception",))
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 0
        assert result["possession_id"].iloc[2] == 1

    def test_unknown_type_raises_value_error(self):
        actions = _df([_make_atomic_action(action_id=0)])
        with pytest.raises(ValueError, match=r"unknown action types"):
            add_possessions(actions, defensive_transition_types=("not_a_type",))

    def test_empty_tuple_no_op(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=200, time_seconds=1.0),
            ]
        )
        with_rule = add_possessions(actions, defensive_transition_types=())
        baseline = add_possessions(actions)
        assert (with_rule["possession_id"] == baseline["possession_id"]).all()

    def test_multi_type_tuple(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0, type_name="pass"),
                _make_atomic_action(action_id=1, team_id=200, time_seconds=1.0, type_name="clearance"),
                _make_atomic_action(action_id=2, team_id=200, time_seconds=2.0, type_name="pass"),
            ]
        )
        result = add_possessions(actions, defensive_transition_types=("interception", "clearance"))
        assert result["possession_id"].iloc[0] == 0
        assert result["possession_id"].iloc[1] == 0
        assert result["possession_id"].iloc[2] == 0


# ---------------------------------------------------------------------------
# max_gap_seconds default change 5.0 → 7.0 — added in 2.1.0 (atomic mirror)
# ---------------------------------------------------------------------------


class TestAtomicMaxGapDefaultIs7Seconds:
    """Atomic ``max_gap_seconds`` default is 7.0 in 2.1.0 (was 5.0)."""

    def test_default_value_is_7(self):
        import inspect

        sig = inspect.signature(add_possessions)
        assert sig.parameters["max_gap_seconds"].default == 7.0

    def test_5_to_6s_gap_no_boundary_at_default(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=6.0),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[0] == result["possession_id"].iloc[1]

    def test_7_to_8s_gap_boundary_at_default(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=7.5),
            ]
        )
        result = add_possessions(actions)
        assert result["possession_id"].iloc[0] != result["possession_id"].iloc[1]

    def test_explicit_5_0_still_works(self):
        actions = _df(
            [
                _make_atomic_action(action_id=0, team_id=100, time_seconds=0.0),
                _make_atomic_action(action_id=1, team_id=100, time_seconds=6.0),
            ]
        )
        result = add_possessions(actions, max_gap_seconds=5.0)
        assert result["possession_id"].iloc[0] != result["possession_id"].iloc[1]


@pytest.mark.parametrize("rules", [{}, {"merge_brief_opposing_actions": 2, "brief_window_seconds": 2.0}])
def test_two_spellings_of_one_team_are_one_team(rules):
    # ADR-019: 100 and "100" are ONE team, so a spelling change is no team change, and team 100 coming back after
    # one brief 200 action is merged as it is for one spelling.
    teams = [100, 100, 200, 100, 100]
    one = _df([_make_atomic_action(action_id=i, time_seconds=float(i), team_id=t) for i, t in enumerate(teams)])
    two = one.astype({"team_id": object})
    two.loc[3, "team_id"] = "100"
    want = add_possessions(one, **rules)["possession_id"].tolist()
    assert add_possessions(two, **rules)["possession_id"].tolist() == want
    assert want == ([0, 0, 1, 2, 2] if not rules else [0, 0, 0, 0, 0])  # the rule is live on this input


@pytest.mark.parametrize("card", [False, True])
@pytest.mark.parametrize("rules", [{}, {"merge_brief_opposing_actions": 2, "brief_window_seconds": 2.0}])
def test_two_spellings_of_one_game_are_one_game(rules, card):
    # ADR-019: 7 and "7" are ONE game, on the card-free path and on the card path (a card inherits its possession).
    rows = [(7, 100), (7, 100), (7, 200), (7, 100), (7, 100), (7, 200), (7, 200), (10, 100), (10, 200)]
    times = [0.0, 1.0, 2.0, 3.0, 4.0, 8.0, 9.0, 10.0, 11.0]  # row 5 changes team 5 s after row 3: no flip-back
    kind = ["pass"] * 6 + ["yellow_card" if card else "pass"] + ["pass"] * 2  # the card is row 6, the "7" row
    one = _df(
        [
            _make_atomic_action(action_id=i, game_id=g, time_seconds=times[i], team_id=t, type_name=kind[i])
            for i, (g, t) in enumerate(rows)
        ]
    )
    two = one.astype({"game_id": object})
    two.loc[6, "game_id"] = "7"  # inside possession 1 of game 7, not its first row
    want, got = add_possessions(one, **rules), add_possessions(two, **rules).sort_values("action_id")
    assert want["possession_id"].tolist() == ([0, 0, 1, 2, 2, 3, 3, 0, 1] if not rules else [0, 0, 0, 0, 0, 1, 1, 0, 1])
    assert got["possession_id"].tolist() == want["possession_id"].tolist()
    assert got["game_id"].tolist() == two["game_id"].tolist()  # each row keeps its own spelling


@pytest.mark.parametrize("rules", [{}, {"merge_brief_opposing_actions": 2, "brief_window_seconds": 2.0}])
def test_one_type_team_ids_take_the_fast_path(monkeypatch, rules):
    # The speed path, as the standard add_possessions: a one-type team_id column computes no ids_equal.
    monkeypatch.setattr("silly_kicks.id_compat.ids_equal", lambda *a: pytest.fail("ids_equal on one-type team ids"))
    teams = [100, 200, 100, 100, 200]
    one = _df([_make_atomic_action(action_id=i, time_seconds=float(i), team_id=t) for i, t in enumerate(teams)])
    for types in ({}, {"team_id": str}, {"team_id": object}, {"team_id": float}):  # int64, str, object ints, float
        add_possessions(one.astype(types), **rules)


_NO_TIME = float("nan")


@pytest.mark.parametrize(
    ("rows", "want"),
    [
        # a card with no time has the possession of the row before it, and it opens nothing
        ([("pass", 1.0), ("yellow_card", _NO_TIME), ("pass", 3.0)], [0, 0, 0]),
        # the gap of 8 s holds a start or none, by the place of the pass with no time: the card beside it is open too
        ([("pass", 1.0), ("pass", _NO_TIME), ("yellow_card", _NO_TIME), ("pass", 9.0)], [0, None, None, None]),
        ([("pass", 1.0), ("yellow_card", 2.0), ("pass", _NO_TIME), ("pass", 9.0)], [0, 0, None, None]),
        # the card at 5 s ends the range of the pass before it, so the gap of 7 s can stand only at the pass at 9 s, and
        # the start at 40 s is sure again
        (
            [
                ("pass", 1.0),
                ("pass", _NO_TIME),
                ("yellow_card", 5.0),
                ("pass", 9.0),
                ("yellow_card", 30.0),
                ("pass", 40.0),
            ],
            [0, 0, 0, None, None, 1],
        ),
    ],
)
def test_a_card_beside_an_action_with_no_time_has_the_possession_of_the_row_before_it(rows, want):
    kinds, times = zip(*rows, strict=True)
    actions = [
        _make_atomic_action(action_id=i, time_seconds=t, type_name=kind)
        for i, (kind, t) in enumerate(zip(kinds, times, strict=True))
    ]
    got = add_possessions(_df(actions))["possession_id"]
    assert [None if pd.isna(v) else int(v) for v in got] == want


def _goal_kick_at(second: float) -> list[tuple[str, int | None]]:
    """The atomic rows of a goal kick between a shot at 0 s and a throw-in of the other team at 40 s."""
    rows = [("shot", 100, 0.0), ("goalkick", 200, second), ("throw_in", 100, 40.0)]
    actions = [
        _make_action(action_id=i, type_name=kind, team_id=team, time_seconds=t, result_name="fail")
        for i, (kind, team, t) in enumerate(rows)
    ]
    out = add_possessions(convert_to_atomic(_df(actions)))
    kinds = [atomic_config.actiontypes[t] for t in out["type_id"]]
    return [(k, None if pd.isna(v) else int(v)) for k, v in zip(kinds, out["possession_id"], strict=True)]


def test_a_goal_kick_with_no_time_has_a_number_and_the_row_made_of_it_has_none():
    """The conversion makes the ``out`` of the goal kick halfway to the throw-in. An early goal kick is more than 7 s
    before it and a late one is less, so the two rows are two possessions or one: one of them can have a number, and not
    both. Fails when the goal kick has none, or when both have one."""
    shot = [("shot", 0), ("out", 0)]
    assert _goal_kick_at(1.0) == [*shot, ("goalkick", 1), ("out", 2), ("throw_in", 3)]
    assert _goal_kick_at(39.0) == [*shot, ("goalkick", 1), ("out", 1), ("throw_in", 2)]
    assert _goal_kick_at(_NO_TIME) == [*shot, ("goalkick", 1), ("out", None), ("throw_in", 2)]
