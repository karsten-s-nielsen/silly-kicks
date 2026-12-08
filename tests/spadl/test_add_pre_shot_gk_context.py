"""Tests for ``silly_kicks.spadl.utils.add_pre_shot_gk_context`` (1.4.0).

For each shot action, look back up to (``lookback_actions`` OR
``lookback_seconds``, smaller wins) within the same ``(game_id, period_id)``
and tag the defending GK's recent activity:

  - ``gk_was_distributing`` — bool, defending GK had a non-keeper action
  - ``gk_was_engaged`` — bool, defending GK had a ``keeper_*`` action
  - ``gk_actions_in_possession`` — int, count of ``keeper_*`` by defending GK
  - ``defending_gk_player_id`` — int (NaN when defending GK absent)

Locked design (Q3.1, Q3.2, Q3.3, Q3.4):

  - Q3.1: defaults to False/0/NaN when defending GK absent in lookback window
  - Q3.2: smaller of (lookback_actions, lookback_seconds) wins
  - Q3.3: independent — no dependency on add_possessions
  - Q3.4: features only populated on shot rows (non-shot rows = defaults)

Note: this is a novel approach — no published OSS / academic equivalent.
The defending GK is identified as the most recent ``keeper_*`` action by a
team OTHER than the shooter's team within the lookback window.
"""

from __future__ import annotations

import pandas as pd
import pytest

from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl.utils import add_pre_shot_gk_context
from tests.spadl._gk_test_fixtures import (
    _df,
    _make_action,
    _make_gk_action,
    _make_pass_action,
    _make_shot_action,
)

# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------


class TestContract:
    def test_returns_dataframe(self):
        actions = _df([_make_action(action_id=0)])
        result = add_pre_shot_gk_context(actions)
        assert isinstance(result, pd.DataFrame)

    def test_adds_four_columns(self):
        actions = _df([_make_action(action_id=0)])
        result = add_pre_shot_gk_context(actions)
        assert "gk_was_distributing" in result.columns
        assert "gk_was_engaged" in result.columns
        assert "gk_actions_in_possession" in result.columns
        assert "defending_gk_player_id" in result.columns

    def test_preserves_input_columns(self):
        actions = _df([_make_action(action_id=0)])
        actions["custom_col"] = "preserved"
        result = add_pre_shot_gk_context(actions)
        assert "custom_col" in result.columns

    def test_does_not_mutate_input(self):
        actions = _df([_make_action(action_id=0)])
        cols_before = list(actions.columns)
        add_pre_shot_gk_context(actions)
        assert list(actions.columns) == cols_before

    def test_empty_input(self):
        actions = _df([_make_action(action_id=0)]).iloc[0:0]
        result = add_pre_shot_gk_context(actions)
        assert "gk_was_distributing" in result.columns
        assert len(result) == 0

    def test_returns_same_row_count(self):
        actions = _df([_make_action(action_id=i, time_seconds=float(i)) for i in range(5)])
        result = add_pre_shot_gk_context(actions)
        assert len(result) == len(actions)


# ---------------------------------------------------------------------------
# Non-shot rows: defaults
# ---------------------------------------------------------------------------


class TestNonShotRows:
    def test_pass_row_has_default_values(self):
        actions = _df([_make_pass_action(action_id=0)])
        result = add_pre_shot_gk_context(actions)
        assert bool(result["gk_was_distributing"].iloc[0]) is False
        assert bool(result["gk_was_engaged"].iloc[0]) is False
        assert int(result["gk_actions_in_possession"].iloc[0]) == 0
        assert pd.isna(result["defending_gk_player_id"].iloc[0])

    def test_keeper_action_row_has_default_values(self):
        actions = _df([_make_gk_action(action_id=0, keeper_action="keeper_save")])
        result = add_pre_shot_gk_context(actions)
        assert bool(result["gk_was_engaged"].iloc[0]) is False
        assert pd.isna(result["defending_gk_player_id"].iloc[0])


# ---------------------------------------------------------------------------
# GK absence (Q3.1) — defaults when defending GK has no actions in lookback
# ---------------------------------------------------------------------------


class TestGkAbsent:
    def test_shot_with_no_gk_history_gets_defaults(self):
        # Just a shot; no preceding actions.
        actions = _df([_make_shot_action(action_id=0)])
        result = add_pre_shot_gk_context(actions)
        assert bool(result["gk_was_distributing"].iloc[0]) is False
        assert bool(result["gk_was_engaged"].iloc[0]) is False
        assert int(result["gk_actions_in_possession"].iloc[0]) == 0
        assert pd.isna(result["defending_gk_player_id"].iloc[0])

    def test_only_outfield_actions_before_shot(self):
        # 3 outfield passes by team 100 → shot by team 200.
        actions = _df(
            [
                _make_pass_action(action_id=0, player_id=200, team_id=100, time_seconds=0.0),
                _make_pass_action(action_id=1, player_id=201, team_id=100, time_seconds=1.0),
                _make_pass_action(action_id=2, player_id=202, team_id=100, time_seconds=2.0),
                _make_shot_action(action_id=3, player_id=700, team_id=200, time_seconds=3.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        # No keeper_* actions anywhere → all defaults on the shot row.
        shot_row = result.iloc[3]
        assert bool(shot_row["gk_was_engaged"]) is False
        assert pd.isna(shot_row["defending_gk_player_id"])


# ---------------------------------------------------------------------------
# Defending GK identification
# ---------------------------------------------------------------------------


class TestDefendingGkIdentification:
    def test_defending_gk_was_engaged_recently(self):
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0),
                _make_pass_action(action_id=1, player_id=200, team_id=100, time_seconds=1.0),
                _make_shot_action(action_id=2, player_id=700, team_id=200, time_seconds=3.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        shot = result.iloc[2]
        assert bool(shot["gk_was_engaged"]) is True
        assert int(shot["defending_gk_player_id"]) == 999
        assert int(shot["gk_actions_in_possession"]) == 1

    def test_defending_gk_was_distributing(self):
        # GK saves, then distributes via a goalkick → opposing shot.
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0),
                _make_pass_action(action_id=1, player_id=999, team_id=100, pass_type="goalkick", time_seconds=2.0),
                _make_shot_action(action_id=2, player_id=700, team_id=200, time_seconds=4.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        shot = result.iloc[2]
        assert bool(shot["gk_was_distributing"]) is True
        assert bool(shot["gk_was_engaged"]) is True
        assert int(shot["defending_gk_player_id"]) == 999

    def test_shooter_team_gk_actions_excluded(self):
        # GK of team 200 (the shooter's own team) has actions; should NOT count.
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=888, team_id=200, time_seconds=0.0),
                _make_shot_action(action_id=1, player_id=700, team_id=200, time_seconds=1.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        shot = result.iloc[1]
        # Defending team is 100, no GK actions by team 100 → defaults.
        assert bool(shot["gk_was_engaged"]) is False
        assert pd.isna(shot["defending_gk_player_id"])

    @pytest.mark.parametrize(("col", "row", "engaged"), [("game_id", 2, False), ("player_id", 1, True)])
    def test_pd_na_in_an_object_id_column_matches_nothing(self, col, row, engaged):
        """A missing id as ``pd.NA`` in an object column matches nothing, as NaN does (ADR-019)."""
        rows = [_make_gk_action(action_id=0, keeper_action="keeper_save"), _make_pass_action(action_id=1)]
        actions = _df([*rows, _make_shot_action(action_id=2)]).astype({col: object})
        actions.loc[row, col] = pd.NA
        assert add_pre_shot_gk_context(actions)["gk_was_engaged"].tolist() == [False, False, engaged]


# ---------------------------------------------------------------------------
# Lookback bounds (Q3.2) — smaller of lookback_actions / lookback_seconds wins
# ---------------------------------------------------------------------------


class TestLookbackBounds:
    def test_action_just_outside_lookback_actions_excluded(self):
        # Default lookback_actions=5; 6 actions back should be excluded.
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0),
                *[
                    _make_pass_action(action_id=i, player_id=200, team_id=100, time_seconds=float(i))
                    for i in range(1, 7)
                ],
                _make_shot_action(action_id=7, player_id=700, team_id=200, time_seconds=7.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        shot = result.iloc[7]
        # GK save was 7 actions back → outside default lookback_actions=5 → defaults.
        assert bool(shot["gk_was_engaged"]) is False

    def test_action_just_inside_lookback_actions_included(self):
        # GK save 5 actions back is at lookback_actions=5 (boundary, included).
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0),
                *[
                    _make_pass_action(action_id=i, player_id=200, team_id=100, time_seconds=float(i))
                    for i in range(1, 5)
                ],
                _make_shot_action(action_id=5, player_id=700, team_id=200, time_seconds=5.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        shot = result.iloc[5]
        # GK save was 5 actions back → at the boundary, included.
        assert bool(shot["gk_was_engaged"]) is True

    def test_action_outside_lookback_seconds_excluded(self):
        # GK save was only 2 actions back BUT >10s ago → excluded.
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0),
                _make_pass_action(action_id=1, player_id=200, team_id=100, time_seconds=5.0),
                _make_shot_action(action_id=2, player_id=700, team_id=200, time_seconds=15.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        # 15s after the GK action → beyond default lookback_seconds=10.0
        assert bool(result.iloc[2]["gk_was_engaged"]) is False

    def test_custom_lookback_actions(self):
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0),
                *[
                    _make_pass_action(action_id=i, player_id=200, team_id=100, time_seconds=float(i))
                    for i in range(1, 4)
                ],
                _make_shot_action(action_id=4, player_id=700, team_id=200, time_seconds=4.0),
            ]
        )
        # With lookback_actions=2, the GK save (4 back) is excluded.
        result = add_pre_shot_gk_context(actions, lookback_actions=2, lookback_seconds=100.0)
        assert bool(result.iloc[4]["gk_was_engaged"]) is False

    def test_custom_lookback_seconds(self):
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0),
                _make_shot_action(action_id=1, player_id=700, team_id=200, time_seconds=3.0),
            ]
        )
        # With lookback_seconds=2.0, the 3s-old GK save is excluded.
        result = add_pre_shot_gk_context(actions, lookback_seconds=2.0, lookback_actions=10)
        assert bool(result.iloc[1]["gk_was_engaged"]) is False


# ---------------------------------------------------------------------------
# Counting GK actions in window
# ---------------------------------------------------------------------------


class TestActionCount:
    def test_multiple_gk_actions_counted(self):
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0),
                _make_gk_action(
                    action_id=1, keeper_action="keeper_pick_up", player_id=999, team_id=100, time_seconds=2.0
                ),
                _make_gk_action(
                    action_id=2, keeper_action="keeper_punch", player_id=999, team_id=100, time_seconds=4.0
                ),
                _make_shot_action(action_id=3, player_id=700, team_id=200, time_seconds=5.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        shot = result.iloc[3]
        assert int(shot["gk_actions_in_possession"]) == 3
        assert int(shot["defending_gk_player_id"]) == 999

    def test_only_defending_gk_actions_counted(self):
        # Both teams' GKs have actions; only the defending team's count.
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=888, team_id=200, time_seconds=0.0),
                _make_gk_action(action_id=1, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=2.0),
                _make_shot_action(action_id=2, player_id=700, team_id=200, time_seconds=3.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        shot = result.iloc[2]
        # Defending team is 100, so only player 999's actions count → 1.
        assert int(shot["gk_actions_in_possession"]) == 1
        assert int(shot["defending_gk_player_id"]) == 999


# ---------------------------------------------------------------------------
# Multi-game / multi-period scoping
# ---------------------------------------------------------------------------


class TestMultiGameScoping:
    def test_lookback_does_not_span_games(self):
        actions = _df(
            [
                _make_gk_action(
                    action_id=0, game_id=1, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0
                ),
                _make_shot_action(action_id=0, game_id=2, player_id=700, team_id=200, time_seconds=1.0),
            ]
        )
        result = add_pre_shot_gk_context(actions).sort_values(["game_id", "action_id"]).reset_index(drop=True)
        # The shot in game 2 must NOT see the GK save from game 1.
        shot_row = result[result["game_id"] == 2].iloc[0]
        assert bool(shot_row["gk_was_engaged"]) is False

    def test_lookback_does_not_span_periods(self):
        actions = _df(
            [
                _make_gk_action(
                    action_id=0,
                    period_id=1,
                    keeper_action="keeper_save",
                    player_id=999,
                    team_id=100,
                    time_seconds=2700.0,
                ),
                _make_shot_action(action_id=1, period_id=2, player_id=700, team_id=200, time_seconds=10.0),
            ]
        )
        result = add_pre_shot_gk_context(actions, lookback_actions=10, lookback_seconds=10000.0)
        # Period change → no carryover.
        assert bool(result.iloc[1]["gk_was_engaged"]) is False


# ---------------------------------------------------------------------------
# Different shot types
# ---------------------------------------------------------------------------


class TestShotTypes:
    def test_shot_freekick_treated_as_shot(self):
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0),
                _make_shot_action(action_id=1, player_id=700, team_id=200, shot_type="shot_freekick", time_seconds=1.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        assert bool(result.iloc[1]["gk_was_engaged"]) is True

    def test_shot_penalty_treated_as_shot(self):
        actions = _df(
            [
                _make_gk_action(action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=0.0),
                _make_shot_action(action_id=1, player_id=700, team_id=200, shot_type="shot_penalty", time_seconds=1.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        assert bool(result.iloc[1]["gk_was_engaged"]) is True


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


class TestErrors:
    def test_missing_required_column_raises(self):
        actions = _df([_make_action(action_id=0)]).drop(columns=["team_id"])
        with pytest.raises(ValueError, match=r"missing|required"):
            add_pre_shot_gk_context(actions)

    def test_negative_lookback_seconds_raises(self):
        actions = _df([_make_action(action_id=0)])
        with pytest.raises(ValueError, match=r"lookback_seconds"):
            add_pre_shot_gk_context(actions, lookback_seconds=-1.0)

    def test_zero_lookback_actions_raises(self):
        actions = _df([_make_action(action_id=0)])
        with pytest.raises(ValueError, match=r"lookback_actions"):
            add_pre_shot_gk_context(actions, lookback_actions=0)


# ---------------------------------------------------------------------------
# Realistic combined scenario
# ---------------------------------------------------------------------------


class TestRealisticScenario:
    def test_save_distribute_attack_shot_sequence(self):
        # Save → distribute → opposing build-up → shot.
        actions = _df(
            [
                _make_gk_action(
                    action_id=0, keeper_action="keeper_save", player_id=999, team_id=100, time_seconds=10.0
                ),
                _make_pass_action(
                    action_id=1, player_id=999, team_id=100, pass_type="goalkick", time_seconds=12.0
                ),  # GK distribution
                _make_pass_action(action_id=2, player_id=200, team_id=100, time_seconds=14.0),  # team 100 transitions
                _make_pass_action(action_id=3, player_id=300, team_id=200, time_seconds=16.0),  # team 200 wins ball
                _make_shot_action(action_id=4, player_id=700, team_id=200, time_seconds=17.0),
            ]
        )
        result = add_pre_shot_gk_context(actions)
        shot = result.iloc[4]
        # Defending team's GK (player 999) was engaged (action 0) AND distributed (action 1).
        # Both within 7-second window from shot at t=17.
        assert bool(shot["gk_was_engaged"]) is True
        assert bool(shot["gk_was_distributing"]) is True
        assert int(shot["defending_gk_player_id"]) == 999
        # 1 keeper_* action by player 999 within window (the save at action 0).
        assert int(shot["gk_actions_in_possession"]) == 1


# ---------------------------------------------------------------------------
# PR-S21 — frames= kwarg backcompat + tracking integration
# ---------------------------------------------------------------------------


def _build_pr_s21_minimal_actions() -> pd.DataFrame:
    """Mirrors the v2.8.0 golden fixture builder. Must stay byte-stable across PR-S21."""
    return _df(
        [
            _make_pass_action(action_id=1, time_seconds=0.0, team_id=200, player_id=701),
            _make_gk_action(
                action_id=2,
                keeper_action="keeper_save",
                time_seconds=2.0,
                team_id=100,
                player_id=999,
                start_x=5.0,
                start_y=34.0,
            ),
            _make_pass_action(action_id=3, time_seconds=4.0, team_id=200, player_id=702),
            _make_pass_action(action_id=4, time_seconds=6.0, team_id=200, player_id=703),
            _make_shot_action(
                action_id=5, time_seconds=8.0, team_id=200, player_id=704, start_x=95.0, start_y=34.0, shot_type="shot"
            ),
            _make_pass_action(action_id=6, time_seconds=12.0, team_id=100, player_id=205),
            _make_shot_action(
                action_id=7,
                time_seconds=14.0,
                team_id=100,
                player_id=206,
                start_x=10.0,
                start_y=34.0,
                shot_type="shot_freekick",
            ),
            _make_action(action_id=8, time_seconds=16.0, team_id=200, player_id=708),
        ]
    )


class TestFramesKwargBackcompat:
    def test_frames_none_bit_identical_to_v280(self):
        """Backward-compat: silly-kicks 2.8.0 behavior pinned by golden fixture."""
        from pathlib import Path

        actions = _build_pr_s21_minimal_actions()
        actual = add_pre_shot_gk_context(actions)
        expected = pd.read_parquet(Path(__file__).parent / "_golden_pre_shot_gk_context_v280.parquet")
        pd.testing.assert_frame_equal(actual, expected, check_dtype=True)

    def test_frames_none_implicit_kwarg_form_unchanged(self):
        """Calling without any kwarg still works — original positional/keyword API preserved."""
        actions = _build_pr_s21_minimal_actions()
        out = add_pre_shot_gk_context(actions, lookback_seconds=10.0, lookback_actions=5)
        assert "gk_was_engaged" in out.columns
        # No tracking-related columns when frames not supplied.
        assert "pre_shot_gk_x" not in out.columns
        assert "frame_id" not in out.columns


class TestFramesKwargWithTracking:
    @staticmethod
    def _build_frames_for_pr_s21_actions() -> pd.DataFrame:
        """One frame at t=8.0 covering shot at action_id=5.
        GK player 999 (team 100) at (104, 34); shooter player 704 (team 200) at (95, 34).
        """
        rows = [
            dict(
                game_id=1,
                period_id=1,
                frame_id=2000,
                time_seconds=8.0,
                frame_rate=25.0,
                player_id=704,
                team_id=200,
                is_ball=False,
                is_goalkeeper=False,
                x=95.0,
                y=34.0,
                z=float("nan"),
                speed=2.0,
                speed_source="native",
                ball_state="alive",
                team_attacking_direction="ltr",
                confidence=None,
                visibility=None,
                source_provider="test",
            ),
            dict(
                game_id=1,
                period_id=1,
                frame_id=2000,
                time_seconds=8.0,
                frame_rate=25.0,
                player_id=999,
                team_id=100,
                is_ball=False,
                is_goalkeeper=True,
                x=104.0,
                y=34.0,
                z=float("nan"),
                speed=0.5,
                speed_source="native",
                ball_state="alive",
                team_attacking_direction="ltr",
                confidence=None,
                visibility=None,
                source_provider="test",
            ),
        ]
        return pd.DataFrame(rows)

    def test_frames_supplied_emits_8_extra_columns(self):
        actions = _build_pr_s21_minimal_actions()
        frames = self._build_frames_for_pr_s21_actions()
        out = add_pre_shot_gk_context(actions, frames=frames)
        expected_extra = {
            "pre_shot_gk_x",
            "pre_shot_gk_y",
            "pre_shot_gk_distance_to_goal",
            "pre_shot_gk_distance_to_shot",
            "frame_id",
            "time_offset_seconds",
            "n_candidate_frames",
            "link_quality_score",
        }
        assert expected_extra.issubset(set(out.columns))

    def test_frames_supplied_populates_gk_position_for_linked_shot(self):
        actions = _build_pr_s21_minimal_actions()
        frames = self._build_frames_for_pr_s21_actions()
        out = add_pre_shot_gk_context(actions, frames=frames)
        # Action 5 (shot at t=8.0) should have GK at (104, 34).
        shot = out[out["action_id"] == 5].iloc[0]
        assert float(shot["pre_shot_gk_x"]) == pytest.approx(104.0)
        assert float(shot["pre_shot_gk_y"]) == pytest.approx(34.0)
        # Distance to goal (105, 34) = 1; distance to shot start (95, 34) = 9.
        assert float(shot["pre_shot_gk_distance_to_goal"]) == pytest.approx(1.0)
        assert float(shot["pre_shot_gk_distance_to_shot"]) == pytest.approx(9.0)

    def test_frames_supplied_non_shot_rows_have_nan_gk_position(self):
        actions = _build_pr_s21_minimal_actions()
        frames = self._build_frames_for_pr_s21_actions()
        out = add_pre_shot_gk_context(actions, frames=frames)
        non_shots = out[
            ~out["type_id"].isin({spadlconfig.actiontype_id[n] for n in ("shot", "shot_freekick", "shot_penalty")})
        ]
        assert non_shots["pre_shot_gk_x"].isna().all()


class TestFramesKwargNoModuleImportCycle:
    @pytest.mark.repo_guard
    def test_no_top_level_tracking_import_in_spadl_utils(self):
        """Lazy-import contract per ADR-005 § 5: silly_kicks.spadl.utils must NOT import
        silly_kicks.tracking.* at module top-level. Static AST inspection — runtime
        ``sys.modules`` manipulation creates duplicate class objects that break
        ``isinstance`` in other tests (cross-module class identity)."""
        import ast
        from pathlib import Path

        import silly_kicks.spadl.utils as _utils

        source = Path(_utils.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        offenders: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("silly_kicks.tracking"):
                        offenders.append(f"top-level `import {alias.name}` at line {node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("silly_kicks.tracking"):
                    offenders.append(f"top-level `from {node.module} import ...` at line {node.lineno}")
            elif isinstance(node, ast.If):
                test = node.test
                is_type_checking = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                    isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
                )
                if is_type_checking:
                    continue
                for stmt in node.body:
                    if (
                        isinstance(stmt, ast.ImportFrom)
                        and stmt.module
                        and stmt.module.startswith("silly_kicks.tracking")
                    ):
                        offenders.append(
                            f"non-TYPE_CHECKING top-level if-block imports {stmt.module} at line {stmt.lineno}"
                        )
        assert not offenders, f"silly_kicks.spadl.utils violates ADR-005 s 5 lazy-import: {offenders}"


class TestFramesKwargNanSafety:
    def test_nan_defending_gk_player_id_path_does_not_crash_with_frames(self):
        """Frame-based GK fallback resolves defending GK when events-based lookback finds nothing."""
        # Only a shot, no keeper actions in window -> events-based lookback
        # produces NaN.  But frame-based fallback finds the opposing team's
        # is_goalkeeper=True player (player 999, team 100 != shooter team 200).
        actions = _df(
            [
                _make_shot_action(
                    action_id=10, time_seconds=10.0, team_id=200, player_id=701, start_x=90.0, start_y=34.0
                ),
            ]
        )
        frames = pd.DataFrame(
            [
                dict(
                    game_id=1,
                    period_id=1,
                    frame_id=3000,
                    time_seconds=10.0,
                    frame_rate=25.0,
                    player_id=999,
                    team_id=100,
                    is_ball=False,
                    is_goalkeeper=True,
                    x=104.0,
                    y=34.0,
                    z=float("nan"),
                    speed=0.5,
                    speed_source="native",
                    ball_state="alive",
                    team_attacking_direction="ltr",
                    confidence=None,
                    visibility=None,
                    source_provider="test",
                ),
                # The ACTING team's row. Not decorative: acting_team_attacks_rtl derives the
                # ADR-028 flip from the ACTING team's team_attacking_direction, so without a
                # team-200 row this frame resolves no direction at all and the helper returns
                # an all-False flip (OrientationUnresolvedWarning) rather than a decided one.
                # Direction/geometry mirror the sibling _build_frames_for_pr_s21_actions
                # fixture; the flip stays False, so every emitted value is unchanged.
                dict(
                    game_id=1,
                    period_id=1,
                    frame_id=3000,
                    time_seconds=10.0,
                    frame_rate=25.0,
                    player_id=701,
                    team_id=200,
                    is_ball=False,
                    is_goalkeeper=False,
                    x=90.0,
                    y=34.0,
                    z=float("nan"),
                    speed=2.0,
                    speed_source="native",
                    ball_state="alive",
                    team_attacking_direction="ltr",
                    confidence=None,
                    visibility=None,
                    source_provider="test",
                ),
            ]
        )
        out = add_pre_shot_gk_context(actions, frames=frames)
        # Frame-based fallback resolves defending GK (player 999).
        assert out["defending_gk_player_id"].iloc[0] == 999
        assert pd.notna(out["pre_shot_gk_x"].iloc[0])
