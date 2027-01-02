"""Union of derived columns emitted by every default-config producer (run-and-diff), base-normalised.

Nine legs, each running its producers at default config on a real fixture and diffing the columns
they ADD (or, for the ``*_xfns`` / vaep legs whose transformers return a feature-only frame, the
columns they PRODUCE):

1. ``_tracking_add_star_columns`` -- every tracking ``add_*`` aggregator, via the liveness gate's
   ``ENTRIES`` runners (each returns ``(input_df, out)``; added = ``out.columns - input_df.columns``).
2. ``_xfns_columns`` -- every module-level ``*_default_xfns`` list in ``silly_kicks.tracking.features``,
   run as ``(gamestates, frames)`` frame-aware transformers on the liveness scene.
3. ``_spadl_enricher_columns`` -- the public ``add_*`` enrichers in ``silly_kicks.spadl`` (on the
   liveness SPADL scene, with frames for the enrichers that accept them) + their
   ``silly_kicks.atomic.spadl`` mirrors (on a small atomic scene).
4. ``_vaep_columns`` -- ``vaep.base.xfns_default`` + ``vaep.hybrid.hybrid_xfns_default`` on a gamestates
   fixture.
5. ``_restdefense_columns`` -- ``restdefense.compute_rest_defense`` (TF-60) on the restdefense fixture;
   a ``compute_*`` the name-shape discovery misses, so it is run explicitly here.
6. ``_shot_stopping_columns`` -- ``shot_stopping.compute_shot_stopping`` (TF-59 PR2) on a tiny fixture;
   likewise a ``compute_*`` the name-shape discovery misses, run explicitly here.
7. ``_territory_columns`` -- ``territory.compute_territorial_dominance`` (TF-54) on a tiny fixture; a
   ``compute_*`` the name-shape discovery misses, run explicitly here.
8. ``_duel_columns`` -- ``duels.compute_duel_ratings`` (TF-55) on a tiny native fixture; likewise a
   ``compute_*`` the name-shape discovery misses, run explicitly here.
9. ``_gk_decision_columns`` -- ``gk_decision.compute_gk_decision_value`` (TF-62) on a tiny SkillCorner-GI
   option set via the native adapter; likewise a ``compute_*`` the name-shape discovery misses, run here.
10. ``_team_metrics_columns`` -- ``team_metrics.compute_team_kpis`` (TF-52) on a tiny 2-team fixture;
    likewise a ``compute_*`` the name-shape discovery misses, run explicitly here.
11. ``_match_outcome_columns`` -- ``match_outcome.compute_match_outcome`` (TF-53) on a tiny 2-team fixture
    (injected xG); likewise a ``compute_*`` the name-shape discovery misses, run explicitly here.

(TF-54b ``territorial_defense.compute_territorial_defense`` was another leg, removed when the metric was
DEMOTED to experimental in 4.112.0 -- ADR-090 construct-validity -- so it emits no default-config column.)

``emitted_columns`` is the base-normalised union of all eleven legs (the gamestate-slot marker
``_a{i}`` is stripped so the glossary is keyed on the base/semantic name).

COMPLETENESS CEILING (honest): the coverage gate is only as complete as this harness. The per-leg
non-vacuity anchors (``test_each_leg_is_non_vacuous``) catch a fully-STUBBED leg, but NOT a PARTIAL
one -- a leg that collects some of its real columns and drops the rest passes, and the dropped
columns silently never get required. Catching that would need a second independent enumeration (out
of scope). So every leg MUST genuinely run all its default-config producers and diff, not just enough
to clear the anchor.
"""

from __future__ import annotations

import inspect
import re

from silly_kicks.typed_ids import to_typed_ids

# Gamestate-slot marker emitted by lift_to_states (``f"{name}_a{i}"``) and the vaep feature
# functions (``f"{col}_a{i}"``). No base/semantic column name ends in ``_a<digit>``, so the strip
# is loss-free.
_SLOT_SUFFIX = re.compile(r"_a\d+$")


def _base(col: str) -> str:
    """Strip the trailing gamestate-slot marker (``_a0`` / ``_a1`` / ...) from a column name."""
    return _SLOT_SUFFIX.sub("", col)


def _tracking_add_star_columns() -> set[str]:
    """Columns added by every tracking ``add_*`` aggregator (liveness gate ``ENTRIES`` runners)."""
    from tests.tracking.test_aggregator_column_liveness import ENTRIES

    cols: set[str] = set()
    for runner in ENTRIES.values():
        input_df, out = runner()  # type: ignore[operator]
        cols |= set(out.columns) - set(input_df.columns)
    return cols


def _xfns_columns() -> set[str]:
    """Columns produced by every module-level ``*_default_xfns`` list on the liveness scene."""
    from silly_kicks.tracking import features as tracking_features
    from silly_kicks.vaep.feature_framework import is_frame_aware
    from tests.tracking._add_star_catalogue import _actions, _frames

    actions, frames = _actions(), _frames()
    gamestates = [actions]
    cols: set[str] = set()
    for name in dir(tracking_features):
        if not name.endswith("_default_xfns"):
            continue
        xfns = getattr(tracking_features, name)
        if not isinstance(xfns, (list, tuple)):
            continue
        for fn in xfns:
            out = fn(gamestates, frames) if is_frame_aware(fn) else fn(gamestates)
            cols |= set(out.columns)
    return cols


def _public_add_enrichers(module) -> list:
    """Public ``add_*`` functions defined on ``module`` (deduped by name)."""
    found = {}
    for name in dir(module):
        if not name.startswith("add_"):
            continue
        obj = getattr(module, name)
        if inspect.isfunction(obj):
            found[name] = obj
    return list(found.values())


def _run_enricher(fn, actions, frames) -> set[str]:
    """Run one enricher and return the columns it ADDED (frames + require_gk_role wired by signature)."""
    params = inspect.signature(fn).parameters
    kwargs: dict[str, object] = {}
    if frames is not None and "frames" in params:
        kwargs["frames"] = frames
    if "require_gk_role" in params:
        # Emit gk_role itself rather than requiring a pre-chained add_gk_role.
        kwargs["require_gk_role"] = False
    out = fn(actions, **kwargs)
    return set(out.columns) - set(actions.columns)


def _spadl_enricher_columns() -> set[str]:
    """Columns added by the public spadl + atomic.spadl ``add_*`` enrichers."""
    import silly_kicks.atomic.spadl as atomic_spadl
    import silly_kicks.spadl as spadl
    from tests.atomic._atomic_test_fixtures import (
        _df,
        _make_atomic_gk_action,
        _make_atomic_pass_action,
        _make_atomic_receival,
        _make_atomic_shot_action,
    )
    from tests.tracking._add_star_catalogue import _actions, _frames

    cols: set[str] = set()

    # Regular SPADL enrichers on the liveness scene (frames threaded to those that accept them).
    actions, frames = _actions(), _frames()
    for fn in _public_add_enrichers(spadl):
        cols |= _run_enricher(fn, actions, frames)

    # Atomic-SPADL mirror enrichers on a small atomic scene (frame-free: the frame-dependent atomic
    # position columns share base names with the regular leg). The atomic scene lacks type/bodypart
    # names + defending_gk_player_id, so add_names / add_pre_shot_gk_context surface those here.
    atomic_actions = _df(
        [
            _make_atomic_gk_action(action_id=0, keeper_action="keeper_save", time_seconds=1.0),
            _make_atomic_pass_action(action_id=1, pass_type="goalkick", player_id=999, time_seconds=2.0),
            _make_atomic_receival(action_id=2, time_seconds=2.5),
            _make_atomic_shot_action(action_id=3, time_seconds=10.0),
        ]
    )
    for fn in _public_add_enrichers(atomic_spadl):
        cols |= _run_enricher(fn, to_typed_ids(atomic_actions), None)
    return cols


def _vaep_columns() -> set[str]:
    """Columns produced by the default vaep + hybrid-vaep feature lists on a gamestates fixture."""
    from silly_kicks.spadl.utils import add_names
    from silly_kicks.vaep import features as vaep_features
    from silly_kicks.vaep.base import xfns_default
    from silly_kicks.vaep.hybrid import hybrid_xfns_default
    from tests.tracking._add_star_catalogue import _actions

    # The prev-only hybrid features need >= 1 previous action; use the VAEP default depth (3).
    gamestates = vaep_features.gamestates(add_names(to_typed_ids(_actions())), 3)
    cols: set[str] = set()
    for fn in list(xfns_default) + list(hybrid_xfns_default):
        cols |= set(fn(gamestates).columns)
    return cols


def _restdefense_columns() -> set[str]:
    """Derived Layer-1 rest-defense columns emitted by compute_rest_defense (TF-60).

    compute_rest_defense is a ``compute_*`` (not an ``add_*``/``*_xfns``), so the name-shape discovery
    misses it; this leg runs it on the restdefense fixture and returns the DERIVED metric columns (the
    sample keys are subtracted by ``_base_schema_and_provenance``; possession_id / is_possession_loss /
    rd_geometry_source are structural/provenance, not features). A NEW emitted metric appears here and
    fails the coverage gate until documented (the run-and-diff anti-rot property)."""
    from silly_kicks.restdefense._compute import compute_rest_defense, summarize_rest_defense
    from tests.restdefense._fixtures import make_rest_defense_fixture

    actions, frames = make_rest_defense_fixture()
    samples, _report = compute_rest_defense(actions, frames)
    structural = {"possession_id", "is_possession_loss", "rd_geometry_source"}
    marks = {"n_losses_open", "keeper_estimated_share"} & set(summarize_rest_defense(samples).columns)
    return (set(samples.columns) - structural) | marks


def _shot_stopping_columns() -> set[str]:
    """Derived shot-stopping metric columns emitted by compute_shot_stopping (TF-59 PR2).

    compute_shot_stopping is a ``compute_*`` (not an ``add_*``/``*_xfns``), so the name-shape discovery
    misses it; this leg runs it on a tiny fixture and returns the DERIVED metric columns (the sample
    keys game_id/player_id + the structural team_id are not features). A NEW emitted metric appears here
    and fails the coverage gate until documented (the run-and-diff anti-rot property)."""
    import pandas as pd

    from silly_kicks.shot_stopping import SHOT_STOPPING_METRIC_COLUMNS, compute_shot_stopping
    from silly_kicks.spadl import config as spadlconfig

    actions = pd.DataFrame(
        [
            {
                "game_id": 1,
                "period_id": 1,
                "team_id": 10,
                "type_id": spadlconfig.actiontype_id["shot"],
                "result_id": spadlconfig.result_id["fail"],
                "psxg": 0.3,
                "defending_gk_player_id": 99,
                "defending_gk_team_id": 20,
                "shot_blocked": pd.NA,
            }
        ]
    )
    actions["shot_blocked"] = actions["shot_blocked"].astype("boolean")
    actions["defending_gk_player_id"] = actions["defending_gk_player_id"].astype("object")
    actions["defending_gk_team_id"] = actions["defending_gk_team_id"].astype("object")
    samples, _ = compute_shot_stopping(to_typed_ids(actions), psxg_column="psxg")
    return set(SHOT_STOPPING_METRIC_COLUMNS) & set(samples.columns)


def _territory_columns() -> set[str]:
    """Derived territorial-dominance metric columns emitted by compute_territorial_dominance (TF-54/TF-54b).

    compute_territorial_dominance is a ``compute_*`` (not an ``add_*``/``*_xfns``), so the name-shape
    discovery misses it; this leg runs it on a tiny fixture (a defender hull + an opponent pass into it,
    a uniform toy xT) under BOTH ``method`` values and returns the DERIVED metric columns. The default
    ``completed_failed`` (TF-54) emits ``TERRITORY_METRIC_COLUMNS``; ``counterfactual`` (TF-54b, ADR-099)
    ALSO emits the 4 cone metric columns (``territory_expected_threat_faced``,
    ``territory_xt_prevented_above_expectation``, ``territory_passes_aimed_into_hull``,
    ``territory_mean_completion_faced``). The sample keys game_id/player_id + the provenance columns
    territory_hull_source / territory_target_source are NOT features (the latter mirrors the former --
    provenance, never glossaried). A NEW emitted metric appears here and fails the coverage gate until
    documented (the run-and-diff anti-rot property)."""
    import numpy as np
    import pandas as pd

    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.territory import (
        TERRITORY_METRIC_COLUMNS,
        CounterfactualParams,
        TerritoryParams,
        compute_territorial_dominance,
    )
    from silly_kicks.territory._columns import _COUNTERFACTUAL_ONLY_COLUMNS, TR_TARGET_SOURCE
    from silly_kicks.xthreat import ExpectedThreat

    xt = ExpectedThreat()
    xt.xT = np.full(np.asarray(xt.xT).shape, 0.1, dtype=float)
    s = spadlconfig.result_id["success"]
    rows = [
        {
            "game_id": 1,
            "period_id": 1,
            "team_id": 10,
            "player_id": 1,
            "type_id": spadlconfig.actiontype_id["tackle"],
            "result_id": s,
            "start_x": x,
            "start_y": y,
            "end_x": x,
            "end_y": y,
            "time_seconds": 10.0,
        }
        for x, y in [(5, 20), (15, 20), (15, 48), (5, 48)]
    ]
    rows.append(
        {
            "game_id": 1,
            "period_id": 1,
            "team_id": 20,
            "player_id": 99,
            "type_id": spadlconfig.actiontype_id["pass"],
            "result_id": s,
            "start_x": 80,
            "start_y": 40,
            "end_x": 95,
            "end_y": 40,
            "time_seconds": 20.0,
        }
    )
    actions = to_typed_ids(pd.DataFrame(rows))
    actions["action_id"] = range(len(actions))

    cols: set[str] = set()
    samples, _ = compute_territorial_dominance(actions, xt=xt, params=TerritoryParams(trim_fraction=1.0))
    cols |= set(TERRITORY_METRIC_COLUMNS) & set(samples.columns)

    # method="counterfactual" (TF-54b, ADR-099): the 4 cone METRIC columns become required. Injects a
    # toy duck-typed completion model (silly-kicks ships no pass-completion model). TR_TARGET_SOURCE is
    # PROVENANCE (the das_source idiom, mirroring territory_hull_source) -- excluded from the glossary,
    # so the counterfactual-only METRIC set is _COUNTERFACTUAL_ONLY_COLUMNS minus that provenance key.
    class _ConstCompletion:  # duck-typed PassCompletionModel port (ADR-022)
        def predict_completion(self, ox, oy, tx, ty):
            return np.full(np.asarray(tx, dtype=float).shape, 0.6)

    cf_samples, _ = compute_territorial_dominance(
        actions,
        xt=xt,
        method="counterfactual",
        params=TerritoryParams(trim_fraction=1.0),
        completion_model=_ConstCompletion(),  # type: ignore[arg-type]  (duck-typed PassCompletionModel port, ADR-022)
        cf_params=CounterfactualParams.default(),
    )
    cf_metric_cols = set(_COUNTERFACTUAL_ONLY_COLUMNS) - {TR_TARGET_SOURCE}
    # Non-vacuity guard: the & below would pass SILENTLY if the toy hull degenerated (empty cf_samples
    # or a missing column), dropping the 4 cone columns from the required set and disarming the coverage
    # gate. Pin the RED-proven non-degeneracy permanently so a future fixture regression fails HERE.
    cf_emitted = cf_metric_cols & set(cf_samples.columns)
    assert len(cf_emitted) == 4, f"cf toy fixture emitted {sorted(cf_emitted)} != the 4 cone columns -- gate is vacuous"
    cols |= cf_emitted
    return cols


def _duel_columns() -> set[str]:
    """Derived Glicko-2 duel-rating metric columns emitted by compute_duel_ratings (TF-55).

    compute_duel_ratings is a ``compute_*`` (not an ``add_*``/``*_xfns``), so the name-shape discovery
    misses it; this leg runs it on a tiny native fixture (one sportec-style tackle carrying winner/loser)
    and returns the DERIVED metric columns (the sample keys game_id/player_id + the provenance
    duel_winner_source are not features). A NEW emitted metric appears here and fails the coverage gate
    until documented (the run-and-diff anti-rot property)."""
    import pandas as pd

    from silly_kicks.duels import DUEL_METRIC_COLUMNS, compute_duel_ratings

    actions = pd.DataFrame(
        [
            {
                "game_id": 1,
                "period_id": 1,
                "action_id": 0,
                "time_seconds": 5.0,
                "team_id": 10,
                "player_id": 100,
                "type_id": 9,  # tackle
                "result_id": 1,  # success
                "tackle_winner_player_id": 100,
                "tackle_winner_team_id": 10,
                "tackle_loser_player_id": 200,
                "tackle_loser_team_id": 20,
            }
        ]
    )
    samples, _ = compute_duel_ratings(to_typed_ids(actions))
    return set(DUEL_METRIC_COLUMNS) & set(samples.columns)


def _gk_decision_columns() -> set[str]:
    """Derived GK build-up decision-quality metric columns emitted by compute_gk_decision_value (TF-62).

    compute_gk_decision_value is a ``compute_*`` (not an ``add_*``/``*_xfns``), so the name-shape discovery
    misses it; this leg runs it on a tiny SkillCorner-GI-shaped option set (one GK possession, 3 options,
    one chosen) via the native adapter and returns the DERIVED metric columns (the sample keys
    game_id/period_id/decision_id/keeper/keeper_raw/team_id + n_options + provenance option_set_source are
    not features). A NEW emitted metric appears here and fails the coverage gate until documented (the
    run-and-diff anti-rot property)."""
    import pandas as pd

    from silly_kicks.gk_decision import SkillCornerGIOptionSet, compute_gk_decision_value
    from silly_kicks.gk_decision._columns import GK_DECISION_METRIC_COLUMNS

    def _opt(target_player_id, target_x, target_y, is_chosen, completion, opponents_bypassed):
        return dict(
            game_id="1",
            period_id=1,
            decision_id="p1",
            possessor_id="99",
            team_id="10",
            target_player_id=target_player_id,
            target_x=target_x,
            target_y=target_y,
            is_chosen=is_chosen,
            completion=completion,
            opponents_bypassed=opponents_bypassed,
        )

    parsed = pd.DataFrame(
        [
            _opt("11", -20.0, 5.0, False, 0.98, 1.0),
            _opt("12", -6.0, -21.0, True, 0.66, 8.0),
            _opt("13", -40.0, -12.0, False, 0.99, 1.0),
        ]
    )
    samples, _ = compute_gk_decision_value(SkillCornerGIOptionSet(parsed, keeper_ids=["99"]))
    return {*GK_DECISION_METRIC_COLUMNS, "gk_reads_estimate"} & set(samples.columns)


def _team_metrics_columns() -> set[str]:
    """Derived team-KPI metric columns emitted by compute_team_kpis (TF-52).

    compute_team_kpis is a ``compute_*`` (not an ``add_*``/``*_xfns``), so the name-shape discovery
    misses it; this leg runs it on a tiny 2-team fixture (with an injected xG on the shot) and returns
    the DERIVED metric columns (the sample keys game_id/team_id are not features). A NEW emitted metric
    appears here and fails the coverage gate until documented (the run-and-diff anti-rot property)."""
    import pandas as pd

    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.team_metrics import TEAM_KPI_METRIC_COLUMNS, compute_team_kpis

    p = spadlconfig.actiontype_id["pass"]
    shot = spadlconfig.actiontype_id["shot"]
    interception = spadlconfig.actiontype_id["interception"]
    succ = spadlconfig.result_id["success"]

    rows = [
        {"team_id": 10, "type_id": p, "time_seconds": 0.0, "start_x": 30.0, "xg": float("nan")},
        {"team_id": 10, "type_id": shot, "time_seconds": 4.0, "start_x": 95.0, "xg": 0.3},
        {"team_id": 20, "type_id": p, "time_seconds": 8.0, "start_x": 50.0, "xg": float("nan")},
        {"team_id": 20, "type_id": p, "time_seconds": 10.0, "start_x": 50.0, "xg": float("nan")},
        {"team_id": 10, "type_id": interception, "time_seconds": 12.0, "start_x": 40.0, "xg": float("nan")},
    ]
    actions = pd.DataFrame(rows)
    actions["game_id"] = 1
    actions["period_id"] = 1
    actions["result_id"] = succ
    actions["player_id"] = range(len(actions))
    actions["start_y"] = 34.0
    actions["end_x"] = actions["start_x"]
    actions["end_y"] = 34.0
    actions["action_id"] = range(len(actions))
    samples, _ = compute_team_kpis(to_typed_ids(actions), xg_column="xg")
    return {*TEAM_KPI_METRIC_COLUMNS, "n_open_spells"} & set(samples.columns)


def _match_outcome_columns() -> set[str]:
    """Derived match-outcome metric columns emitted by compute_match_outcome (TF-53).

    compute_match_outcome is a ``compute_*`` (not an ``add_*``/``*_xfns``), so the name-shape discovery
    misses it; this leg runs it on a tiny 2-team fixture (injected xG on the shots) and returns the
    DERIVED metric columns (the sample keys game_id/team_id are not features). A NEW emitted metric
    appears here and fails the coverage gate until documented (the run-and-diff anti-rot property)."""
    import pandas as pd

    from silly_kicks.match_outcome import compute_match_outcome
    from silly_kicks.match_outcome._columns import MATCH_OUTCOME_METRIC_COLUMNS
    from silly_kicks.spadl import config as spadlconfig

    p = spadlconfig.actiontype_id["pass"]
    shot = spadlconfig.actiontype_id["shot"]
    succ = spadlconfig.result_id["success"]

    rows = [
        {"team_id": 10, "type_id": shot, "time_seconds": 4.0, "start_x": 95.0, "xg": 0.4},
        {"team_id": 10, "type_id": p, "time_seconds": 6.0, "start_x": 30.0, "xg": float("nan")},
        {"team_id": 20, "type_id": shot, "time_seconds": 8.0, "start_x": 90.0, "xg": 0.2},
    ]
    actions = pd.DataFrame(rows)
    actions["game_id"] = 1
    actions["period_id"] = 1
    actions["result_id"] = succ
    actions["player_id"] = range(len(actions))
    actions["start_y"] = 34.0
    actions["end_x"] = actions["start_x"]
    actions["end_y"] = 34.0
    actions["action_id"] = range(len(actions))
    samples, _ = compute_match_outcome(to_typed_ids(actions), xg_column="xg")
    return {*MATCH_OUTCOME_METRIC_COLUMNS, "n_open_shots"} & set(samples.columns)


def _win_probability_columns() -> set[str]:
    """Derived in-game win-probability columns emitted by compute_win_probability (TF-63).

    compute_win_probability is a ``compute_*`` (not an ``add_*``/``*_xfns``), so the name-shape discovery
    misses it; this leg fits a tiny model on a 2-team fixture (goals across both periods) and runs it.
    ``p_win``/``p_draw``/``p_loss`` share base names with match_outcome (idempotent in the union);
    ``win_prob_leverage`` is new. ``win_prob_source`` is provenance (excluded). ``ximpact`` is a VAEP
    rating-method output (VAEP.rate_ximpact), not a default-emitted feature -- glossary-exempt like
    ``vaep_value``. A NEW emitted metric appears here and fails the coverage gate until documented."""
    import pandas as pd

    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.win_probability import WinProbabilityModel, compute_win_probability

    p = spadlconfig.actiontype_id["pass"]
    shot = spadlconfig.actiontype_id["shot"]
    succ = spadlconfig.result_id["success"]
    fail = spadlconfig.result_id["fail"]
    rows = [
        {"period_id": 1, "team_id": 10, "type_id": shot, "result_id": succ, "time_seconds": 1800.0},  # A goal
        {"period_id": 1, "team_id": 20, "type_id": shot, "result_id": fail, "time_seconds": 1500.0},
        {"period_id": 2, "team_id": 20, "type_id": shot, "result_id": succ, "time_seconds": 900.0},  # B goal
        {"period_id": 2, "team_id": 10, "type_id": p, "result_id": succ, "time_seconds": 2850.0},
    ]
    actions = pd.DataFrame(rows)
    actions["game_id"] = 1
    actions["action_id"] = range(len(actions))
    actions, games = to_typed_ids(actions), to_typed_ids(pd.DataFrame({"game_id": [1], "home_team_id": [10]}))
    model = WinProbabilityModel().fit(actions, games=games)
    samples, _ = compute_win_probability(actions, model=model, games=games)
    metric = {"p_win", "p_draw", "p_loss", "win_prob_leverage"}
    return metric & set(samples.columns)


def _positioning_columns() -> set[str]:
    """Derived positioning-gap metric columns emitted by compute_positioning_gap (TF-56).

    compute_positioning_gap is a ``compute_*`` (not an ``add_*``/``*_xfns``), so the name-shape discovery
    misses it; this leg runs it on a tiny in-domain two-team velocity frame (a defending unit vs an
    in-possession attack, a uniform toy xT, a small iteration budget) and returns the DERIVED metric
    columns (the sample keys game_id/team_id + the count/provenance columns are not features). A NEW
    emitted metric appears here and fails the coverage gate until documented (the run-and-diff anti-rot
    property)."""
    import numpy as np

    from silly_kicks.positioning import POSITIONING_METRIC_COLUMNS, PositioningParams, SAParams, compute_positioning_gap
    from silly_kicks.xthreat import ExpectedThreat
    from tests.tracking._gk_test_helpers import _make_two_team_frame

    xt = ExpectedThreat(l=16, w=12)
    xt.xT = np.tile(np.linspace(0.0, 1.0, 16), (12, 1))
    frame = _make_two_team_frame(
        home_positions=[(12.0, 30.0), (12.0, 38.0), (40.0, 34.0), (46.0, 30.0)],
        away_positions=[(16.0, 30.0), (16.0, 38.0), (24.0, 34.0), (34.0, 44.0)],
        home_gk_pos=(3.0, 34.0),
        away_gk_pos=(100.0, 34.0),
        home_velocities=[(-3.0, 0.0), (-3.0, 0.0), (0.0, 0.0), (0.0, 0.0)],
        away_velocities=[(-2.0, 0.0), (-2.0, 0.0), (-2.0, 0.0), (-2.0, 0.0)],
    )
    ball = frame["is_ball"].astype(bool)
    frame.loc[ball, "x"] = 26.0
    frame.loc[ball, "y"] = 34.0
    frame["ball_state"] = "alive"
    frame["team_in_possession"] = 2
    frame["speed_source"] = "derived"
    frame["speed"] = np.hypot(frame["vx"].astype(float), frame["vy"].astype(float))
    params = PositioningParams(sa=SAParams(num_iterations=10, patience=10))
    samples, _ = compute_positioning_gap(to_typed_ids(frame), xt=xt, params=params)
    return set(POSITIONING_METRIC_COLUMNS) & set(samples.columns)


def _coordination_columns() -> set[str]:
    """Derived TF-58 coordination metric columns emitted by compute_team_coordination (7 family tables).

    compute_team_coordination is a ``compute_*`` (not an ``add_*``/``*_xfns``), so the name-shape discovery
    misses it; this leg runs it on the synthetic fixture and returns every ``*_METRIC_COLUMNS`` value emitted
    across the 7 tables (the column schema is fixed by ``_cast``, so a value is present even when NaN on this
    fixture). A NEW emitted metric appears here and fails the coverage gate until documented (anti-rot)."""
    import dataclasses

    import silly_kicks.coordination as C
    from silly_kicks.coordination import CoordinationParams, compute_team_coordination
    from tests.coordination._fixtures import make_coordination_actions, make_coordination_match

    frames = make_coordination_match(seconds=120.0, hz=10.0, provider="sportec")
    res = compute_team_coordination(
        frames,
        actions=make_coordination_actions(frames),
        params=dataclasses.replace(CoordinationParams(), n_surrogates=0),
    )
    tables = {
        "pair": C.COORDINATION_PAIR_METRIC_COLUMNS,
        "pair_phase": C.COORDINATION_PAIR_PHASE_METRIC_COLUMNS,
        "spectral": C.COORDINATION_SPECTRAL_METRIC_COLUMNS,
        "cluster_team": C.COORDINATION_CLUSTER_TEAM_METRIC_COLUMNS,
        "cluster_player": C.COORDINATION_CLUSTER_PLAYER_METRIC_COLUMNS,
        "team_sync": C.COORDINATION_TEAM_SYNC_METRIC_COLUMNS,
        "rsi": C.COORDINATION_RSI_METRIC_COLUMNS,
    }
    out: set[str] = set()
    for attr, cols in tables.items():
        out |= set(cols) & set(getattr(res, attr).columns)
    return out


def _base_schema_and_provenance() -> set[str]:
    """Base schema + linkage-provenance column names -- EXCLUDED per spec Non-goal 1 (not derived features).

    The glossary documents DERIVED columns only. Some liveness runners take a non-actions ``input_df``
    (``add_sync_score`` -> links, ``add_gradientsports_player_ids`` -> jersey frames) and the vaep
    location/movement/time features re-emit schema-named columns, so the raw union leaks the base
    schema. Subtract the canonical schema constants + the name-form of schema + the idempotent
    linkage-provenance set (documented as provenance, not features, in AGENTS.md).
    """
    from silly_kicks.atomic.spadl.schema import ATOMIC_SPADL_COLUMNS
    from silly_kicks.spadl.schema import SPADL_COLUMNS
    from silly_kicks.tracking.schema import TRACKING_FRAMES_COLUMNS

    schema = set(SPADL_COLUMNS) | set(ATOMIC_SPADL_COLUMNS) | set(TRACKING_FRAMES_COLUMNS)
    schema |= {"type_name", "result_name", "bodypart_name"}  # name-form of schema (add_names)
    schema |= {"frame_id", "link_quality_score", "n_candidate_frames", "time_offset_seconds"}  # linkage provenance
    return schema


def _corners_columns() -> set[str]:
    """Derived chance-quality metric columns emitted by compute_corner_chance_quality (TF-46 Arm 1).

    A ``compute_*`` missed by the name-shape discovery; run on a tiny fixture. The run-encoding and
    routine-feature columns are DATA-DRIVEN width (not fixed names) and the window/identify columns are
    structural, so neither has an entry. Six window/identify columns have one, because they derive when a corner was
    kicked or where it was first touched, and their names do not say how. The chance-quality metrics, the marks of
    the encoding and the keeper columns are documented too."""
    import pandas as pd

    from silly_kicks.corners import (
        CORNER_CHANCE_METRIC_COLUMNS,
        CORNER_GK_COVERAGE_METRIC_COLUMNS,
        compute_corner_chance_quality,
    )
    from silly_kicks.corners._columns import (
        CORNER_ENCODING_MARKS,
        CORNER_GK_COLUMNS,
        CORNER_IDENTIFY_COLUMNS,
        CORNER_WINDOW_COLUMNS,
    )
    from silly_kicks.spadl import config as spadlconfig

    corners = pd.DataFrame(
        {"game_id": ["g"], "corner_id": [0], "period_id": [1], "t_kick": [100.0], "t_outcome": [106.0]}
    )
    actions = pd.DataFrame(
        {
            "game_id": ["g"],
            "period_id": [1],
            "time_seconds": [101.0],
            "type_id": [spadlconfig.actiontype_id["shot"]],
            "result_id": [spadlconfig.result_id["success"]],
            "xg": [0.4],
        }
    )
    samples = compute_corner_chance_quality(corners, actions, xg_column="xg")
    keeper = set(CORNER_GK_COLUMNS) | set(CORNER_GK_COVERAGE_METRIC_COLUMNS)
    kick = {"kick_time_source", "t_kick_earliest", "t_kick_latest", "touch_x", "touch_y", "t_kick_ball"}
    assert kick <= {*CORNER_IDENTIFY_COLUMNS, *CORNER_WINDOW_COLUMNS}
    return set(CORNER_CHANCE_METRIC_COLUMNS) & set(samples.columns) | set(CORNER_ENCODING_MARKS) | keeper | kick


def _registered_enricher_columns() -> set[str]:
    """What each ``add_*`` of the purity gate adds. That gate derives its population, so no new package is left out."""
    import pandas as pd

    from tests.test_add_star_purity import PURITY_ENTRIES

    cols: set[str] = set()
    for variants in PURITY_ENTRIES.values():
        for _, build, invoke in variants:
            inputs = build()
            out = invoke(inputs)
            if isinstance(out, pd.DataFrame):
                cols |= set(out.columns).difference(*(i.columns for i in inputs if isinstance(i, pd.DataFrame)))
    return cols


def no_entry_by_decision() -> set[str]:
    """Columns with no entry: the companions of a visible area (ADR-077, N1), and the structural columns of the corner
    windows (:func:`_corners_columns`)."""
    from silly_kicks.tracking._fov_registry import OBSERVABILITY_REGISTRY

    seen = {e.column for entries in OBSERVABILITY_REGISTRY.values() for e in entries} | {"defensive_credit"}
    windows = {"t_init", "t_target", "t_outcome", "first_possession_time", "target_snapshot_source"}
    companions = {f"{name}_observed_{end}" for name in seen for end in ("fraction", "source")}
    return companions | windows | {"winner_team_id", "winner_player_id"}


def emitted_columns() -> set[str]:
    """Base-normalised union of DERIVED columns emitted by every default-config producer."""
    raw = (
        _tracking_add_star_columns()
        | _xfns_columns()
        | _spadl_enricher_columns()
        | _vaep_columns()
        | _restdefense_columns()
        | _shot_stopping_columns()
        | _territory_columns()
        | _duel_columns()
        | _gk_decision_columns()
        | _team_metrics_columns()
        | _match_outcome_columns()
        | _win_probability_columns()
        | _positioning_columns()
        | _coordination_columns()
        | _corners_columns()
        | _registered_enricher_columns()
        | _shape_graph_batch_columns()
    )
    return {_base(c) for c in raw} - _base_schema_and_provenance() - no_entry_by_decision()


def _shape_graph_batch_columns() -> set[str]:
    """Derived columns of ``tracking.compute_shape_graphs`` (spec 2026-11-08 tracking-batch W5.2/W5.5): the
    ``frames_summary`` metrics and source, and the ``players`` labels and source.

    A ``compute_*`` the name-shape discovery misses; run on a tiny production-shaped fixture. The team-frame keys
    and ``player_id`` are schema columns (subtracted by ``_base_schema_and_provenance``)."""
    from silly_kicks.tracking import compute_shape_graphs
    from tests._prod_fixtures import make_production_frames

    batch = compute_shape_graphs(make_production_frames(n_frames=3, n_periods=1))
    return set(batch.frames_summary.columns) | set(batch.players.columns)
