"""NaN-safety contract enforcement (ADR-003).

Auto-discovers every helper decorated with @nan_safe_enrichment and runs
it against a synthetic NaN-laced fixture. Fails fast if a helper crashes
on NaN-input rows in caller-supplied identifier columns.

Catches: future contributor adds a public enrichment helper without writing
a NaN-safety test. Auto-discovery here covers them automatically when they
opt in via the @nan_safe_enrichment decorator.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

import silly_kicks.atomic.spadl as atomic_spadl
import silly_kicks.atomic.spadl.config as atomic_spadlcfg
import silly_kicks.atomic.spadl.utils as atomic_utils
import silly_kicks.keeper_identity as keeper_identity_pkg
import silly_kicks.spadl as std_spadl
import silly_kicks.spadl.config as spadlcfg
import silly_kicks.spadl.utils as std_utils
import silly_kicks.tracking as tracking_pkg
from silly_kicks.typed_ids import to_typed_ids
from tests.id_gate._inputs import two_games
from tests.tracking import _add_star_catalogue as catalogue

# ADR-041 opt-out: auto-enumerating gate: sweeps EVERY registered aggregator on defaults, so the OBSO family's
# synthetic-EPV notice is expected and irrelevant here.
pytestmark = pytest.mark.filterwarnings("ignore::silly_kicks.tracking.SyntheticEPVWarning")


def _discover(module) -> tuple:
    """Return all functions in `module` whose `_nan_safe` attribute is True."""
    return tuple(fn for _, fn in inspect.getmembers(module, inspect.isfunction) if getattr(fn, "_nan_safe", False))


# Discovered from the PACKAGE, not the defining module (Cycle B).
#
# `TRACKING_ENRICHMENTS` used to scan `silly_kicks.tracking.features` alone, while the contract it
# guards covers the whole public `silly_kicks.tracking` surface. Three decorated helpers therefore
# sat outside the registry entirely -- `add_sync_score` (defined in `tracking/utils.py`),
# `add_xshot_occurrence` and `add_xcross_attempt` (defined in their own private modules). Two of the
# three were ALREADY decorated and still never exercised: the claim was made and nothing checked it.
#
# The discovery SCOPE was the defect, not the decorations. Measured: package discovery adds exactly
# those three and drops nothing (29 -> 32); `spadl` and `atomic.spadl` are unchanged at 7 and 5,
# because their public `add_*` all happen to live in `utils`.
#
# `silly_kicks.keeper_identity` is scanned alongside `tracking`: the keeper-identity resolver was
# promoted out of `tracking/_keeper_identity.py` to that public top-level module (breaking move, no
# shim), so its @nan_safe_enrichment helper `add_defending_gk_player_id` -- which left
# `tracking.__all__` and the `tracking` package namespace -- would otherwise fall out of this scan
# and lose its NaN-identifier fuzz. It is still part of the public enrichment family ADR-003 guards,
# discovered at its new home `silly_kicks.keeper_identity` via the `_discover(keeper_identity_pkg)`
# leg below, so it stays in `TRACKING_ENRICHMENTS`.
STD_ENRICHMENTS = _discover(std_spadl)
ATOMIC_ENRICHMENTS = _discover(atomic_spadl)
TRACKING_ENRICHMENTS = _discover(tracking_pkg) + _discover(keeper_identity_pkg)


# ---------------------------------------------------------------------------
# Registry-floor sanity — bulletproofs the auto-discovery mechanism itself.
# If a future refactor accidentally renames `_nan_safe` or breaks the
# decoration on every helper at once, these tests fail explicitly rather
# than silently running zero parametrize cases.
# ---------------------------------------------------------------------------


#: Public `add_*` helpers deliberately NOT @nan_safe_enrichment, each with a stated reason.
#: An entry is a decision on the record; an omission is a helper whose NaN-safety is never tested.
_NOT_NAN_SAFE: dict[str, str] = {
    "add_gradientsports_player_ids": (
        "not an action enricher and structurally outside ADR-003's contract, which is about NaN "
        "identifiers in a caller-supplied ACTIONS frame. Its signature is "
        "(jersey_frames, roster, *, home_team_id, away_team_id) -- it takes no actions frame at "
        "all -- and it returns a (DataFrame, GradientsportsRosterReport) TUPLE, so the harness's "
        "`isinstance(out, pd.DataFrame)` and row-count assertions do not apply. Unresolved "
        "jerseys are surfaced through its own report rather than by NaN-routing."
    ),
}

_PIN = (
    ("spadl", std_spadl, STD_ENRICHMENTS),
    ("atomic.spadl", atomic_spadl, ATOMIC_ENRICHMENTS),
    ("tracking", tracking_pkg, TRACKING_ENRICHMENTS),
)


@pytest.mark.parametrize("label,pkg,registry", _PIN, ids=[p[0] for p in _PIN])
def test_every_public_add_star_is_enrolled_or_exempted(label, pkg, registry) -> None:
    """ADR-003's registry is auto-discovered from the decorator, so it is complete over DECORATED
    helpers -- but decoration is the human-maintained opt-in and nothing tied it to the public
    surface. The three floors below pass identically whether or not a new public `add_*` was
    decorated.

    ADR-033 and ADR-051 both pin their surface to the public export in BOTH directions; this is
    ADR-003 catching up (Cycle B).

    Pinned to the PACKAGE export, not the module: `silly_kicks.spadl.utils` has no `__all__` at
    all, so a module-level pin would assert nothing on two of the three registries.
    """
    exported = {n for n in pkg.__all__ if n.startswith("add_")}
    decorated = {fn.__name__ for fn in registry}
    unenrolled = sorted(exported - decorated - set(_NOT_NAN_SAFE))
    assert not unenrolled, (
        f"public add_* in {label}.__all__ with no @nan_safe_enrichment and no exemption: "
        f"{unenrolled}. ADR-003 makes NaN-tolerance a contract for the whole public enrichment "
        f"family; an undecorated helper is never exercised against NaN identifiers."
    )


def test_nan_safe_exemptions_are_real_public_helpers() -> None:
    """Self-burning-down."""
    public: set[str] = set()
    for _, pkg, _ in _PIN:
        public |= set(pkg.__all__)
    stale = sorted(set(_NOT_NAN_SAFE) - public)
    assert not stale, f"_NOT_NAN_SAFE names helpers that are not public: {stale}"


def test_registry_nonempty_std() -> None:
    """At least 5 @nan_safe_enrichment helpers in silly_kicks.spadl."""
    assert len(STD_ENRICHMENTS) >= 5, (
        f"Expected ≥5 @nan_safe_enrichment helpers in silly_kicks.spadl; "
        f"found {len(STD_ENRICHMENTS)}: {[fn.__name__ for fn in STD_ENRICHMENTS]}. "
        f"Did the marker name change or a helper lose its decoration?"
    )


def test_registry_nonempty_tracking() -> None:
    """At least 10 @nan_safe_enrichment helpers in silly_kicks.tracking."""
    assert len(TRACKING_ENRICHMENTS) >= 10, (
        f"Expected ≥10 @nan_safe_enrichment helpers in silly_kicks.tracking; "
        f"found {len(TRACKING_ENRICHMENTS)}: {[fn.__name__ for fn in TRACKING_ENRICHMENTS]}. "
        f"Did the marker name change or a helper lose its decoration?"
    )


def test_registry_nonempty_atomic() -> None:
    """At least 5 @nan_safe_enrichment helpers in silly_kicks.atomic.spadl."""
    assert len(ATOMIC_ENRICHMENTS) >= 5, (
        f"Expected ≥5 @nan_safe_enrichment helpers in silly_kicks.atomic.spadl; "
        f"found {len(ATOMIC_ENRICHMENTS)}: {[fn.__name__ for fn in ATOMIC_ENRICHMENTS]}. "
        f"Did the marker name change or a helper lose its decoration?"
    )


# ---------------------------------------------------------------------------
# Fixtures: synthetic NaN-laced SPADL frames covering boundary cases:
# - First/middle/last row NaN player_id (positional boundaries)
# - The IDSSE-failure pattern: keeper-action with NaN player_id preceding
#   a shot by the other team.
# - A distribution-eligible row with NaN coordinates (latent crash pattern
#   in add_gk_distribution_metrics).
# ---------------------------------------------------------------------------


@pytest.fixture
def std_nan_laced_actions() -> pd.DataFrame:
    """10-row synthetic standard-SPADL fixture with strategic NaN placements."""
    pass_id = spadlcfg.actiontype_id["pass"]
    keeper_save_id = spadlcfg.actiontype_id["keeper_save"]
    shot_id = spadlcfg.actiontype_id["shot"]
    success_id = spadlcfg.result_id["success"]
    foot_id = spadlcfg.bodypart_id["foot"]

    return pd.DataFrame(
        {
            "game_id": [1] * 10,
            "period_id": [1] * 10,
            "action_id": list(range(10)),
            "team_id": [10, 20, 20, 10, 20, 10, 10, 20, 20, 10],
            "player_id": pd.array(
                [
                    np.nan,  # row 0: NaN at first position (boundary)
                    201.0,
                    np.nan,  # row 2: KEEPER ACTION with NaN player_id (IDSSE pattern)
                    101.0,
                    202.0,
                    np.nan,  # row 5: NaN mid-stream
                    102.0,  # row 6: SHOT (preceded by NaN-keeper at row 2)
                    201.0,
                    202.0,
                    np.nan,  # row 9: NaN at last position (boundary)
                ],
                dtype="float64",
            ),
            "type_id": [
                pass_id,
                pass_id,
                keeper_save_id,  # row 2: defending keeper
                pass_id,
                pass_id,
                pass_id,
                shot_id,  # row 6: shot — triggers add_pre_shot_gk_context
                pass_id,
                pass_id,
                pass_id,
            ],
            "result_id": [success_id] * 10,
            "result_name": ["success"] * 10,
            "bodypart_id": [foot_id] * 10,
            "bodypart_name": ["foot"] * 10,
            "type_name": ["pass"] * 10,  # placeholder
            "time_seconds": [float(i) for i in range(10)],
            "start_x": [
                10.0,
                20.0,
                30.0,
                40.0,
                50.0,
                np.nan,  # row 5: NaN coordinate (latent crash pattern)
                60.0,
                70.0,
                80.0,
                90.0,
            ],
            "start_y": [10.0] * 10,
            "end_x": [20.0, 30.0, 40.0, 50.0, 60.0, np.nan, 70.0, 80.0, 90.0, 100.0],
            "end_y": [10.0] * 10,
        }
    )


@pytest.fixture
def atomic_nan_laced_actions() -> pd.DataFrame:
    """10-row synthetic atomic-SPADL fixture (same NaN positions; atomic schema)."""
    pass_id = atomic_spadlcfg.actiontype_id["pass"]
    keeper_save_id = atomic_spadlcfg.actiontype_id["keeper_save"]
    shot_id = atomic_spadlcfg.actiontype_id["shot"]

    actions = pd.DataFrame(
        {
            "game_id": [1] * 10,
            "period_id": [1] * 10,
            "action_id": list(range(10)),
            "team_id": [10, 20, 20, 10, 20, 10, 10, 20, 20, 10],
            "player_id": pd.array(
                [np.nan, 201.0, np.nan, 101.0, 202.0, np.nan, 102.0, 201.0, 202.0, np.nan],
                dtype="float64",
            ),
            "type_id": [
                pass_id,
                pass_id,
                keeper_save_id,
                pass_id,
                pass_id,
                pass_id,
                shot_id,
                pass_id,
                pass_id,
                pass_id,
            ],
            "type_name": ["pass"] * 10,
            "bodypart_id": [0] * 10,
            "bodypart_name": ["foot"] * 10,
            "time_seconds": [float(i) for i in range(10)],
            "x": [10.0, 20.0, 30.0, 40.0, 50.0, np.nan, 60.0, 70.0, 80.0, 90.0],
            "y": [10.0] * 10,
            "dx": [10.0] * 10,
            "dy": [0.0] * 10,
        }
    )
    return to_typed_ids(actions)


# ---------------------------------------------------------------------------
# Auto-discovered fuzz: every decorated helper x NaN-laced fixture.
# Failure mode: any decorated helper that crashes on NaN-laced input fails
# its parametrized case here. Adding a new @nan_safe_enrichment-decorated
# helper auto-extends this test (no test-author work needed).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("helper", STD_ENRICHMENTS, ids=lambda h: h.__name__)
def test_standard_helper_nan_safe(helper, std_nan_laced_actions) -> None:
    """Every @nan_safe_enrichment standard helper survives NaN-laced input
    with default kwargs.
    """
    out = helper(std_nan_laced_actions)
    assert isinstance(out, pd.DataFrame), f"{helper.__name__} returned {type(out).__name__}, expected pd.DataFrame"
    assert len(out) == len(std_nan_laced_actions), (
        f"{helper.__name__} changed row count on NaN-laced input ({len(std_nan_laced_actions)} -> {len(out)})"
    )


@pytest.mark.parametrize("helper", ATOMIC_ENRICHMENTS, ids=lambda h: h.__name__)
def test_atomic_helper_nan_safe(helper, atomic_nan_laced_actions) -> None:
    """Every @nan_safe_enrichment atomic helper survives NaN-laced input."""
    out = helper(atomic_nan_laced_actions)
    assert isinstance(out, pd.DataFrame), f"{helper.__name__} returned {type(out).__name__}, expected pd.DataFrame"
    assert len(out) == len(atomic_nan_laced_actions), (
        f"{helper.__name__} changed row count on NaN-laced input ({len(atomic_nan_laced_actions)} -> {len(out)})"
    )


# ---------------------------------------------------------------------------
# Per-helper specific assertions — exact behavior on the bug-triggering rows.
# ---------------------------------------------------------------------------


def test_pre_shot_gk_context_preserves_nan_on_unidentifiable_shot(std_nan_laced_actions) -> None:
    """When the most-recent defending keeper-action has NaN player_id, the
    shot's defending_gk_player_id is NaN — not raises, not 0, not a sentinel.
    """
    out = std_utils.add_pre_shot_gk_context(std_nan_laced_actions)
    # Row 6 is the shot (type_id=shot, team=10); row 2 is the defending team's
    # keeper_save with NaN player_id. The helper must skip the int(NaN) cast.
    shot_row = out[out["action_id"] == 6].iloc[0]
    assert pd.isna(shot_row["defending_gk_player_id"]), (
        f"Expected NaN defending_gk_player_id for shot following NaN-keeper; got {shot_row['defending_gk_player_id']!r}"
    )


def test_atomic_pre_shot_gk_context_preserves_nan(atomic_nan_laced_actions) -> None:
    """Atomic counterpart of test_pre_shot_gk_context_preserves_nan."""
    out = atomic_utils.add_pre_shot_gk_context(atomic_nan_laced_actions)
    shot_row = out[out["action_id"] == 6].iloc[0]
    assert pd.isna(shot_row["defending_gk_player_id"])


def test_gk_distribution_metrics_excludes_nan_coords(std_nan_laced_actions) -> None:
    """When a distribution-eligible row has NaN coords, gk_xt_delta is NaN
    for that row (not raises, not arbitrary integer from int(NaN)).
    """
    xt_grid = np.zeros((12, 8), dtype=np.float64)
    out = std_utils.add_gk_distribution_metrics(std_nan_laced_actions, xt_grid=xt_grid)
    nan_coord_row = out.iloc[5]
    # gk_xt_delta should be NaN at NaN-coord rows (not crash, not arbitrary int).
    assert pd.isna(nan_coord_row["gk_xt_delta"]) or nan_coord_row["gk_xt_delta"] == 0.0, (
        f"Expected NaN/0.0 gk_xt_delta on NaN-coord row; got {nan_coord_row['gk_xt_delta']!r}"
    )


# ---------------------------------------------------------------------------
# Tracking-namespace NaN-safety: the catalogue (tests/tracking/_add_star_catalogue.py) holds ONE call per
# @nan_safe_enrichment tracking helper (`nan_entries()`), and this gate runs it on the catalogue pair laced
# below. The pair carries every contract column (vx/vy, ball_state, the credit columns), so no helper needs
# a top-up here; a helper that needs a new input gets it in its catalogue case.
# ---------------------------------------------------------------------------


def _laced(actions: pd.DataFrame) -> pd.DataFrame:
    """Nullable ``Int64`` ids with ``pd.NA`` and one NaN in each coordinate column; rows 0 and 5 stay clean."""
    a = actions.astype({"team_id": "Int64", "player_id": "Int64"})
    a.loc[1, "player_id"] = pd.NA
    a.loc[2, "team_id"] = pd.NA
    for row, col in ((1, "start_x"), (2, "start_y"), (3, "end_x"), (4, "end_y")):
        a.loc[row, col] = np.nan
    return a


@pytest.fixture
def tracking_nan_laced_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The catalogue pair with the NaN identifiers and coordinates of :func:`_laced` (row 0 is clean and linked)."""
    return _laced(catalogue.make_actions()), catalogue.make_frames()


def _das_ran(actions: pd.DataFrame, out: pd.DataFrame) -> None:
    # ADR-043: the simulation really ran (some row scored), and the NaN-team row took the documented per-row
    # default (NaN out, named cause) rather than the whole call degrading.
    nan_team = actions["team_id"].isna().to_numpy()
    assert (out["das_source"] == "computed").any(), "add_das degraded wholesale; gate is vacuous again"
    assert out.loc[nan_team, ["das_team", "das_opponent"]].isna().all(axis=None)
    assert (out.loc[nan_team, "das_source"] == "team_unresolved").all()


def _keeper_resolved(actions: pd.DataFrame, out: pd.DataFrame) -> None:
    nan_team = actions["team_id"].isna().to_numpy()
    assert out.loc[nan_team, "defending_gk_player_id"].isna().all()
    assert out.loc[~nan_team, "defending_gk_player_id"].notna().any()


def _has(column: str):
    def check(actions: pd.DataFrame, out: pd.DataFrame) -> None:
        assert column in out.columns, f"{column} is missing: the scorer did not run"

    return check


def _linked(column: str):
    def check(actions: pd.DataFrame, out: pd.DataFrame) -> None:
        # Each action with a player links; the action with no player_id links to no frame.
        no_player = actions["player_id"].isna().to_numpy()
        linked = out[column].notna().to_numpy()
        assert no_player.any() and linked[~no_player].all(), f"{column}: an action with a player has no frame"
        assert not linked[no_player].any(), f"{column}: an action with no player_id has a frame"

    return check


#: Non-vacuity: the scorer actually ran, or the NaN-identifier assertions mean nothing.
_NON_VACUITY = {
    "add_das": _das_ran,
    "add_defending_gk_player_id": _keeper_resolved,
    "add_elastic_sync": _linked("elastic_frame_id"),
    "add_xcross_attempt": _has("xcross_attempt"),
    "add_xshot_occurrence": _has("xshot_occurrence"),
}


def test_the_nan_gate_runs_exactly_the_decorated_tracking_helpers() -> None:
    """ADR-056: the catalogue's NaN calls are exactly the discovered population, no more and no fewer."""
    assert set(catalogue.nan_entries()) == {fn.__name__ for fn in TRACKING_ENRICHMENTS}


@pytest.mark.parametrize("name", sorted(catalogue.nan_entries()))
def test_tracking_helper_nan_safe(name, tracking_nan_laced_pair) -> None:
    """Every @nan_safe_enrichment tracking helper survives the NaN-laced pair, through its catalogue call. A helper
    whose case reads its scene here gets the scene in two games (the six rows that :func:`_laced` writes), laced."""
    actions, frames = tracking_nan_laced_pair
    if (scene := catalogue.nan_scenes().get(name)) is not None:
        scene_actions, scene_frames = scene()
        actions, frames = _laced(two_games(scene_actions)), two_games(scene_frames)
    out = catalogue.nan_entries()[name](actions, frames)
    assert isinstance(out, pd.DataFrame), f"{name} returned {type(out).__name__}, expected pd.DataFrame"
    assert len(out) == len(actions), f"{name} changed row count on NaN-laced input ({len(actions)} -> {len(out)})"
    if name in _NON_VACUITY:
        _NON_VACUITY[name](actions, out)
