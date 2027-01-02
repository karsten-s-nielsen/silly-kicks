"""rho loader/trainer GK-distribution domain: self-adapting is_gk_distribution + NULL coalescing."""

import numpy as np
import pandas as pd

from silly_kicks.typed_ids import to_typed_ids


def test_xtgk_cohort_sql_selects_is_gk_distribution_and_xt_gk():
    # PR-S112: the construct-validity harness reads the GK-distribution domain + the stored v1 (c.xt_gk).
    import scripts._loader_databricks as L

    assert "c.is_gk_distribution" in L._XTGK_ACTIONS_SQL
    assert "c.xt_gk" in L._XTGK_ACTIONS_SQL


def test_xtgk_cohort_sql_selects_player_key():
    # W1 (PR-S112/4.45.0): the resolved keeper surrogate (player_id is null for goal-kicks by SPADL design).
    import scripts._loader_databricks as L

    assert "c.player_key" in L._XTGK_ACTIONS_SQL
    assert "s.player_id" in L._XTGK_ACTIONS_SQL  # raw actor still present, but NOT the keeper source for GK dist


def _domain_actions(is_gk_col=None):
    # 6 GK-distribution rows EARLY (3 goalkick + 3 GK-pass by player 1) + outfield filler spanning
    # to t=60 so the early rows' 10s retains() windows are fully observed (finite labels). is_gk_col
    # (when given) marks the 3 GK-passes True; goalkicks are covered by the actor-independent type term.
    n = 31
    type_id = [22, 22, 22, 0, 0, 0] + [0] * (n - 6)  # 3 goalkick, 3 GK-pass, rest outfield pass
    player_id = ["1"] * 6 + ["10"] * (n - 6)
    df = pd.DataFrame(
        {
            "game_id": ["1"] * n,
            "action_id": range(n),
            "period_id": [1] * n,
            "time_seconds": np.arange(n, dtype=float) * 2.0,  # 0..60s
            "team_id": ["5"] * n,
            "player_id": player_id,
            "type_id": type_id,
            "result_id": [1] * n,
            "start_x": np.linspace(5, 50, n),
            "start_y": [34.0] * n,
            "end_x": np.linspace(20, 70, n),
            "end_y": [34.0] * n,
            "pressure": [0.3] * n,
        }
    )
    if is_gk_col is not None:
        marks = [False, False, False, True, True, True] + [False] * (n - 6)
        df["is_gk_distribution"] = pd.Series(marks, dtype=is_gk_col) if isinstance(is_gk_col, str) else marks
    return df


def test_the_cohort_keeps_each_action_when_the_index_repeats():
    """The index of two joined halves holds each value two times. A join on it gave each action two places."""
    from scripts._toy_corpora import gk_retention_match
    from silly_kicks.xtgk import gk_retention_cohort

    actions, frames = map(to_typed_ids, gk_retention_match(1, episodes=4, rng=np.random.default_rng(7)))
    cohort = gk_retention_cohort(actions, frames)
    again = gk_retention_cohort(actions.set_axis([k // 2 for k in range(len(actions))]), frames)
    pd.testing.assert_frame_equal(again.reset_index(drop=True), cohort.reset_index(drop=True))
    assert cohort["xt_gk_origin_x"].notna().sum() == cohort["is_gk_distribution"].sum() == 4


def test_a_goal_kick_starts_at_the_keeper_and_a_pass_gets_no_made_end():
    """A broadcast shows the ball of a goal kick far from the keeper. The shipped model learned from these two rules."""
    from scripts._toy_corpora import gk_retention_match
    from silly_kicks.xtgk import gk_retention_cohort

    actions, frames = map(to_typed_ids, gk_retention_match(1, episodes=4, rng=np.random.default_rng(7)))
    kick = actions["type_id"].eq(22)
    broadcast = actions.assign(start_x=actions["start_x"] + 15 * kick, end_x=actions["end_x"].where(kick))
    rows = gk_retention_cohort(broadcast, frames).loc[lambda t: t["is_gk_distribution"]]
    assert rows["start_x"].tolist() == actions.loc[rows.index, "start_x"].tolist()  # where the frames show the keeper
    assert rows["end_x"].notna().tolist() == kick[rows.index].tolist() == [False, True, True, False]


def test_the_rows_hold_the_label_and_the_match_of_each_goal_kick():
    """Three goal kicks that the team keeps, and in the second match three that it loses at once."""
    from silly_kicks.xtgk import prepare_gk_retention_training_data

    kept = _domain_actions()
    lost = kept.assign(game_id="2", team_id=["5"] * 3 + ["6"] * 28, pressure=0.7)
    actions = pd.concat([kept, lost], ignore_index=True)
    X, y, groups = prepare_gk_retention_training_data(actions)
    assert (y.tolist(), groups.tolist()) == ([1, 1, 1, 0, 0, 0], ["1", "1", "1", "2", "2", "2"])
    other, *_ = prepare_gk_retention_training_data(actions.assign(p=0.1), pressure_column="p")
    assert X["release_pressure"].tolist() == [0.3] * 3 + [0.7] * 3 and other["release_pressure"].eq(0.1).all()


def test_domain_present_nonnull_broadens_beyond_goalkicks():
    from silly_kicks.xtgk import prepare_gk_retention_training_data

    # is_gk_distribution True for the 3 GK-passes -> domain = 3 goalkicks + 3 GK-passes (all early,
    # windows observed). Broader than the 3 goalkicks alone.
    X_full, _, _ = prepare_gk_retention_training_data(_domain_actions("boolean"))
    X_goalkicks, _, _ = prepare_gk_retention_training_data(_domain_actions(None))
    assert len(X_full) > len(X_goalkicks)  # the GK-passes broadened the domain
    assert len(X_full) >= 4


def test_domain_present_null_coalesces_to_false_goalkicks_only():
    from silly_kicks.xtgk import prepare_gk_retention_training_data

    # The rollout population: column exists but is NULL everywhere -> coalesced to False -> goalkicks-only.
    null_actions = _domain_actions(None)
    null_actions["is_gk_distribution"] = pd.Series([pd.NA] * len(null_actions), dtype="boolean")
    X_null, *_ = prepare_gk_retention_training_data(null_actions)
    X_absent, *_ = prepare_gk_retention_training_data(_domain_actions(None))
    assert len(X_null) == len(X_absent)  # NULL == absent (goalkicks-only), NOT dropped/corrupted


def test_dropped_column_is_not_a_feature():
    # Loader-drop safety: removing gk_was_distributing can't break inference (it's a domain input,
    # never a model feature). The invariant is asserted UNCONDITIONALLY against the always-available
    # feature-name list (so a weights-less CI still exercises the guarantee), with the bundled default
    # model as an ADDITIONAL layer when present.
    from silly_kicks.xtgk._retention_features import RETENTION_FEATURE_NAMES

    assert "gk_was_distributing" not in RETENTION_FEATURE_NAMES  # unconditional core guarantee
    assert "is_gk_distribution" not in RETENTION_FEATURE_NAMES

    from silly_kicks.xtgk._retention import GkRetentionModel

    try:
        m = GkRetentionModel.from_variant("default")
    except FileNotFoundError:
        return  # weights not bundled -> the unconditional assertions above still ran
    assert "gk_was_distributing" not in m.feature_names
    assert list(m.feature_names) == RETENTION_FEATURE_NAMES
