"""Ghost-GK positioning model (TF-18, GKDV Layer 2).

Predicts where a league-average goalkeeper would position themselves
given the current game state, using RFCDE density estimation over
HistGradientBoostingRegressor leaf assignments.

Input frames MUST be in LTR-normalized convention (home team attacks
right in all periods — the standard silly-kicks tracking output after
play_left_to_right normalization).

See docs/superpowers/specs/2026-05-25-tf18-ghost-gk-design.md.
See NOTICE for full bibliographic citations.
"""

from __future__ import annotations

import ast
import bisect
import dataclasses
import hashlib
import json
import os
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NamedTuple, overload

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from scipy.stats import gaussian_kde

from silly_kicks._flags import _flag
from silly_kicks._missing import (
    by_number,
    float_value,
    float_values,
    frame_key,
    frame_time,
    id_set,
    numeric_key,
    scan_rows,
    time_range,
    whole_micros,
    without_open,
)
from silly_kicks.id_compat import canonical_id, canonical_id_series, ids_match, same_id
from silly_kicks.spadl import config as spadlconfig
from silly_kicks.spadl._goals import scoring_team_keys
from silly_kicks.tracking._feature_contract import REVISION_CONTRACT_KEYS

from . import _geometry as _geo
from . import _provider_visibility as _pv
from ._ball_carrier import DEFAULT_CARRIER_PARAMS, infer_ball_carrier
from ._gk_resolve import GoalMap, resolve_defended_goals
from ._velocity_availability import (
    variant_key_for_velocity as _variant_key_for_velocity,
)
from ._velocity_availability import (
    velocity_availability_is_mixed as _velocity_availability_is_mixed,
)
from ._velocity_availability import (
    velocity_unavailable_by_design as _velocity_unavailable_by_design,
)

# numba acceleration for the boosted-tree leaf traversal (ADR-076; numba is a core dependency,
# HFU spec 13.2): the ``@njit`` kernels are the ADAPTER, the numpy ``_vectorized_leaf_*`` bodies are
# the PORT + parity reference, selected only by ``SILLY_KICKS_GHOST_FORCE_NUMPY=1``. The import is
# LAZY (bound on first use, never at module import) so a bare
# ``import _ghost_gk`` stays dependency-light -- the contract pinned by
# ``test_ghost_gk_does_not_eagerly_import_numba``, mirroring the KDE ``cpu-numba`` path. The
# kernels are bound as MODULE ATTRIBUTES so the dispatch (and test spies) resolve them at call
# time. ``SILLY_KICKS_GHOST_FORCE_NUMPY=1`` forces the numpy path so both adapters run on every
# CI leg.
_HAS_GHOST_NUMBA: bool | None = None  # None = availability not yet probed
#: The KDE backends that run on numpy only; an explicit one never imports numba (HFU spec 13.2).
_NUMPY_KDE_BACKENDS = frozenset({"vectorized", "scipy", "fft", "fft-cic"})
_leaf_values_numba: Any = None
_leaf_indices_numba: Any = None


def _use_ghost_numba() -> bool:
    """True iff the numba leaf kernels should serve (installed AND not force-numpy).

    Lazily imports and binds :func:`_leaf_values_numba` / :func:`_leaf_indices_numba` as module
    attributes on first call; the import is NOT performed at module load (keeps a bare
    ``import _ghost_gk`` numba-free). The ``_HAS_GHOST_NUMBA is None`` guard makes the bind
    happen exactly once, so a test spy that monkeypatches a kernel is never clobbered by a
    re-import.
    """
    global _HAS_GHOST_NUMBA, _leaf_values_numba, _leaf_indices_numba
    from silly_kicks import _numba_dispatch

    # numba is core (HFU spec 13.2): only the explicit switch selects the numpy port; a missing numba raises
    # NumbaUnavailableError here instead of silently running the ~12x slower walk.
    if not _numba_dispatch.use_numba("GHOST"):
        return False
    if _HAS_GHOST_NUMBA is None:
        kernels = _numba_dispatch.import_kernels("silly_kicks.tracking._ghost_gk_numba")
        _leaf_values_numba = kernels._leaf_values_numba
        _leaf_indices_numba = kernels._leaf_indices_numba
        _HAS_GHOST_NUMBA = True
    return True


# ---------------------------------------------------------------------------
# Grid constants (fixed for API stability — see spec Density Grid)
# ---------------------------------------------------------------------------

GRID_X_MIN = 0.0
GRID_X_MAX = 30.0
GRID_Y_MIN = 18.0
GRID_Y_MAX = 50.0
GRID_NX = 60
GRID_NY = 64
GRID_RESOLUTION = 0.5  # meters per cell

# Cell centers
_GRID_X = np.linspace(
    GRID_X_MIN + GRID_RESOLUTION / 2,
    GRID_X_MAX - GRID_RESOLUTION / 2,
    GRID_NX,
)
_GRID_Y = np.linspace(
    GRID_Y_MIN + GRID_RESOLUTION / 2,
    GRID_Y_MAX - GRID_RESOLUTION / 2,
    GRID_NY,
)


@dataclasses.dataclass(frozen=True)
class GhostGridSpec:
    """The ghost-GK label/density grid as a first-class per-model value (TF-60 PR3).

    Historically the grid lived only in the module-level ``GRID_*`` constants, so a
    differently-gridded artifact was silently served on the default 30 m grid. Making it a
    per-model value (restored on :meth:`GhostGkModel.load`) lets the additive ``sweeper`` variant
    carry an EXTENDED label domain (``x_max = 52.5``) while ``default`` stays byte-identical.

    ``nx``/``ny`` are DERIVED (not stored), and :meth:`to_metadata_dict` emits the exact current
    7-key metadata shape so ``default``'s ``metadata.json`` is byte-identical after the refactor.

    Mirrors xthreat's ``GridSpec`` (ADR-021) for the grid-as-dataclass idiom; the save/load-restore
    aspect is new here (``ExpectedThreat`` has no persistence).
    """

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    resolution: float

    @property
    def nx(self) -> int:
        return round((self.x_max - self.x_min) / self.resolution)

    @property
    def ny(self) -> int:
        return round((self.y_max - self.y_min) / self.resolution)

    def to_metadata_dict(self) -> dict:
        """The EXACT current 7-key ``grid_spec`` metadata (order + derived nx/ny).

        A naive ``dataclasses.asdict`` would emit 5 keys and change ``default``'s ``metadata.json``
        SHA. The 7-key shape (with derived ``nx``/``ny``) keeps the byte-identity contract.
        """
        return {
            "x_min": self.x_min,
            "x_max": self.x_max,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "nx": self.nx,
            "ny": self.ny,
            "resolution": self.resolution,
        }


#: The default (30 m) grid — equal to the module ``GRID_*`` constants, so the grid-first-class
#: refactor is a pure no-op for the frozen ``default``/``position_only``/``full`` variants.
DEFAULT_GHOST_GRID = GhostGridSpec(
    x_min=GRID_X_MIN,
    x_max=GRID_X_MAX,
    y_min=GRID_Y_MIN,
    y_max=GRID_Y_MAX,
    resolution=GRID_RESOLUTION,
)


# ---------------------------------------------------------------------------
# Warning categories
# ---------------------------------------------------------------------------


class GhostClampWarning(UserWarning):
    """The served ghost position fell outside the physical pitch and was clamped.

    A dedicated category so a consumer can silence the batch-clamp notice without
    silencing every ``UserWarning`` from ``tracking`` --- it is emitted from two public
    entry points (``compute_ghost_gk`` and ``serve_ghost_gk_positions``).

    A clamp is a signal about the INPUT, not a routine rounding step: the served position
    left the physical pitch, which in practice means the model extrapolated outside its
    trained label hull (ADR-016) after something upstream mis-flagged ``is_goalkeeper`` and
    wrong-footed the goal-side flip. Escalating it is the cheap way to catch that.

    Examples
    --------
    Make a clamp fatal in a batch job, so bad orientation fails loudly instead of
    silently serving a pitch-edge position::

        import warnings
        from silly_kicks.tracking import GhostClampWarning, compute_ghost_gk

        warnings.filterwarnings("error", category=GhostClampWarning)
        ghost = compute_ghost_gk(frames, home_team_id=home_id)
    """


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class GhostGkDensity:
    """Per-frame ghost-GK density prediction.

    Attributes
    ----------
    mode_x : float
        Joint 2D mode x (argmax of probabilities grid), goal-relative.
    mode_y : float
        Joint 2D mode y (argmax of probabilities grid), goal-relative.
    mean_x : float
        Density-weighted mean x.
    mean_y : float
        Density-weighted mean y.
    spread : float
        Effective area (entropy-based measure of density dispersion).
    grid_x : np.ndarray
        Shape (60,) — x-axis cell centers covering [0, 30].
    grid_y : np.ndarray
        Shape (64,) — y-axis cell centers covering [18, 50].
    probabilities : np.ndarray
        Shape (60, 64) — probability mass per cell, sums to ~1.0.
        Read-only (writeable=False).

    A sample with no fitted KDE (fewer than two training samples share its leaves, a grid total of 0 or NaN,
    or a singular covariance) has a missing density: ``probabilities`` is all NaN and every scalar is NaN.

    Examples
    --------
    Inspect the joint 2D mode and total mass of a predicted density::

        density = model.predict_density(features)[0]
        density.mode_x, density.mode_y  # e.g. (5.25, 34.25)
        density.probabilities.sum()  # ~1.0
    """

    mode_x: float
    mode_y: float
    mean_x: float
    mean_y: float
    spread: float
    grid_x: np.ndarray
    grid_y: np.ndarray
    probabilities: np.ndarray

    def __post_init__(self) -> None:
        # Prevent mutation of numpy arrays after construction
        object.__setattr__(self, "grid_x", self.grid_x.copy())
        object.__setattr__(self, "grid_y", self.grid_y.copy())
        object.__setattr__(self, "probabilities", self.probabilities.copy())
        self.grid_x.flags.writeable = False
        self.grid_y.flags.writeable = False
        self.probabilities.flags.writeable = False


def _missing_density() -> GhostGkDensity:
    """The density of a sample with no fitted KDE: every output NaN, the grid shape kept."""
    return GhostGkDensity(
        mode_x=np.nan,
        mode_y=np.nan,
        mean_x=np.nan,
        mean_y=np.nan,
        spread=np.nan,
        grid_x=_GRID_X,
        grid_y=_GRID_Y,
        probabilities=np.full((GRID_NX, GRID_NY), np.nan),
    )


# ---------------------------------------------------------------------------
# Errors + constants
# ---------------------------------------------------------------------------


class IntegrityError(Exception):
    """Raised when artifact SHA-256 verification fails."""


_ENV_VAR = "SILLY_KICKS_GHOST_GK_PATH"
_WEIGHTS_ROOT = Path(__file__).parent / "_ghost_gk_weights"

#: Valid model variant names for the ``model`` parameter.
GhostGkVariant = Literal["default", "full", "position_only", "sweeper", "sweeper_position_only"]


_HF_REPO_ID = "silly-kicks/ghost-gk-v1"

#: Name of the served point estimate, recorded in metadata.json (R3-style provenance)
#: and asserted on load(). "boosted_mean" = the exact sklearn HGBR boosted prediction
#: reconstructed pickle-free (spec 2026-06-04 Option A §3.1); load() fails closed on a
#: conflicting tag (train/serve skew guard).
SERVED_ESTIMATOR = "boosted_mean"


def _resolve_model(model: GhostGkModel | GhostGkVariant | None) -> GhostGkModel:
    """Resolve model parameter with cascade: caller > env > bundled/Hub variant.

    Resolution order:
    1. Caller-supplied ``GhostGkModel`` instance (pass-through)
    2. ``SILLY_KICKS_GHOST_GK_PATH`` env var (custom-trained model path)
    3. Bundled variant by name — ``"default"`` is bundled in the wheel;
       ``"full"`` is downloaded from HuggingFace Hub on first use
       (requires ``pip install silly-kicks[ghost-gk]``).

    Parameters
    ----------
    model : GhostGkModel | "default" | "full" | None
        - ``None`` or ``"default"``: lightweight model (~12 MB, 36 k samples).
          Bundled in the wheel — works offline, no download needed.
        - ``"full"``: high-resolution model (~170 MB, 887 k samples).
          Downloaded from HuggingFace Hub on first use; cached locally.
          Smoother density surfaces at the cost of slower ``predict_density``.
        - ``GhostGkModel``: pre-loaded instance, returned as-is.

    Examples
    --------
    Resolve a model spec to a concrete instance::

        resolved = _resolve_model(None)  # default bundled weights
        resolved = _resolve_model("full")  # download from HuggingFace Hub
        resolved = _resolve_model(my_model)  # pass-through
    """
    if isinstance(model, GhostGkModel):
        return model

    # Check env var override
    env_path = os.environ.get(_ENV_VAR)
    if env_path is not None:
        return GhostGkModel.load(Path(env_path))

    # Resolve variant name
    variant: GhostGkVariant = model if model is not None else "default"

    # Try bundled weights first (default is always bundled; full may be
    # present in a dev checkout but is not shipped in the wheel)
    weights_dir = _WEIGHTS_ROOT / variant
    if (weights_dir / "SHA256SUMS").exists():
        return GhostGkModel.load(weights_dir)

    # For "full" variant, download from HuggingFace Hub
    if variant == "full":
        return GhostGkModel.from_hub(_HF_REPO_ID)

    msg = f"Bundled Ghost-GK weights not found at {weights_dir}"
    raise FileNotFoundError(msg)


def _resolve_ghost_model_for_frames(
    frames: pd.DataFrame, model: GhostGkModel | GhostGkVariant | None
) -> tuple[GhostGkModel | None, str]:
    """Layer B (see the xShot analogue for the full contract): override -> ``(model, "custom")``;
    else velocity-keyed ``from_variant``; declared-unavailable-but-unbundled -> ``(None,
    "position_only")`` + warn (NaN fallback, never default).

    An env-var override (``SILLY_KICKS_GHOST_GK_PATH``) also counts as an explicit override -> the env
    model, keyed ``"custom"`` -- so auto-select fires only when the caller has chosen nothing at all.

    TF-60 PR3: the ``"sweeper"`` FAMILY ROOT is the one exception to "an explicit name is custom" -- it
    velocity-keys WITHIN its family (faithful ``sweeper`` <-> ``sweeper_position_only``), the way the
    None path velocity-keys the default family. This branch is purely ADDITIVE: gkdv passes
    ``None``/``"default"``/an instance and never reaches it, so every frozen-variant path stays
    byte-identical. The env override still wins (guarded below), so ``"sweeper"`` + an env path is the
    env model, unchanged.
    """
    if model == "sweeper" and os.environ.get(_ENV_VAR) is None:
        base = _variant_key_for_velocity(frames)  # "default" | "position_only"
        key = "sweeper_position_only" if base == "position_only" else "sweeper"
        try:
            return GhostGkModel.from_variant(key), key
        except FileNotFoundError:
            if key == "sweeper_position_only":
                # NaN degrade, NEVER the (velocity-invalid) default -- the ADR-067 asymmetry.
                return None, key
            raise

    if model is not None or os.environ.get(_ENV_VAR) is not None:
        return _resolve_model(model), "custom"
    key = _variant_key_for_velocity(frames)
    try:
        return GhostGkModel.from_variant(key), key
    except FileNotFoundError:
        if key == "position_only":
            # No bundled position_only variant: return None so the serve seam raises the degrade
            # signal (ghost_gk_source=velocity_unavailable). No warn -- unlike xShot/xCross (whose
            # compute-NaN is otherwise silent), ghost's degrade IS column-signalled, and every SB360
            # serve would otherwise warn until the variant ships.
            return None, key
        raise


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

_FIELD_LENGTH = spadlconfig.field_length  # 105.0
_FIELD_WIDTH = spadlconfig.field_width  # 68.0
_GOAL_Y = _FIELD_WIDTH / 2.0  # 34.0


# --- Goal-relative transforms (ADR-089: the full 180-degree point reflection) ---
# Module-level and self-inverse, so the extractor, the target-label builder, and
# serve_ghost_gk_positions all share ONE formula and cannot drift (spec 4.3/5.1). `flip`
# is True iff the defended goal is at high x. Both axes flip -- x AND y -- so a scene and
# its point reflection to the other goal produce identical goal-relative coordinates.
def _to_gr_x(x: float, flip: bool) -> float:
    """Goal-relative x under the point reflection (flip iff the defended goal is at high x)."""
    return (_FIELD_LENGTH - x) if flip else x


def _to_gr_y(y: float, flip: bool) -> float:
    """Goal-relative y under the point reflection (BOTH axes flip; ADR-089)."""
    return (_FIELD_WIDTH - y) if flip else y


def _to_gr_vx(vx: float, flip: bool) -> float:
    """The point reflection NEGATES a velocity component."""
    return -vx if flip else vx


def _to_gr_vy(vy: float, flip: bool) -> float:
    """The point reflection NEGATES a velocity component (vy alike)."""
    return -vy if flip else vy


# The penalty-area constants that used to live here (`_PENALTY_AREA_X`, `_PENALTY_AREA_Y_MIN/MAX`,
# a 40.3 m box) are GONE: both the predicate and the contract declaration now read `spadlconfig`
# through `_geo.in_penalty_area_goal_relative_array`. ADR-050 §6 closed.
_VELOCITY_WINDOW_S = 0.5
_SET_PIECE_DECAY_SECONDS = 10.0

# The provider visibility taxonomy (`DETECTION_AWARE_PROVIDERS`, `_FULLY_OBSERVED_PROVIDERS`), the
# `validate_provider` membership rule, and the all-null `assert_detection_aware_visibility` rule live
# in the neutral `_provider_visibility` module (imported above as `_pv`) -- accessed qualified, never
# `from ._provider_visibility import ...`, so those names are NOT re-exported from `_ghost_gk` (a
# transitive re-export would silently keep the old import path alive; single source is the point).


def keeper_detection_mask(visibility: pd.Series, *, provider: str) -> np.ndarray:
    """Rows whose keeper was ACTUALLY DETECTED. Fail-closed on the ambiguous null (spec 4.3).

    Thin keeper-facing wrapper; delegates to the general :func:`._provider_visibility.detected_mask`
    (ADR-109). Kept as a named entry point for its ghost-GK-training consumer; **byte-identical** to
    the pre-ADR-109 body (same ``validate_provider`` -> fully-observed -> assert -> ``fillna(False)``
    order, ``assume_observed`` defaulting off).

    Examples
    --------
    >>> import pandas as pd
    >>> from silly_kicks.tracking import keeper_detection_mask
    >>> keeper_detection_mask(pd.Series([True, False, None]), provider="skillcorner").tolist()
    [True, False, False]
    >>> keeper_detection_mask(pd.Series([None, None]), provider="gradientsports").tolist()  # fully observed
    [True, True]
    """
    return _pv.detected_mask(visibility, provider=provider)


#: Closed vocabulary for the ``ghost_gk_source`` provenance column (the ``DAS_SOURCE_VALUES`` /
#: ``PRESS_COMMITMENT_SOURCE_VALUES`` pattern). Each token is exported so a consumer enum pins to
#: this set rather than to string literals.
GHOST_GK_COMPUTED = "computed"
#: The frame source declares kinematics structurally unavailable (a freeze-frame), so the model
#: cannot be served. NOT a zero-fill: the extractor yields NaN and the HGBR would route it down each
#: split's LEARNED missing-value direction, producing a plausible coordinate with no basis.
GHOST_GK_VELOCITY_UNAVAILABLE = "velocity_unavailable"
#: The action reached a frame, but that frame carried no DEFENDING keeper. Distinct from
#: ``unlinked``: the action did reach a frame, and saying otherwise states something the data
#: refutes.
GHOST_GK_NO_KEEPER = "no_keeper"
#: The action reached no frame at all.
GHOST_GK_UNLINKED = "unlinked"
#: A DEFENDING keeper was present at the linked frame, but the goal map does not resolve which end
#: that keeper defends, so the goal-relative frame the model is fitted in does not exist for this
#: row (ADR-055). Distinct from ``no_keeper`` for the same reason ``no_keeper`` is distinct from
#: ``unlinked``: a keeper WAS there, and saying otherwise states something the data refutes.
#:
#: Before this token the row was reported as ``no_keeper``, which was doubly misleading -- it named
#: the wrong cause AND pointed at the wrong remedy (get keeper detection, rather than get frames
#: whose keeper positions resolve an end).
GHOST_GK_GOAL_END_UNRESOLVED = "goal_end_unresolved"
#: The ghost was computed, but the ACTING team's attacking direction does not resolve from the
#: frames, so the row cannot be emitted in action-LTR (4.80.0). Distinct from
#: ``goal_end_unresolved``, which is about the DEFENDING keeper's end: that one says the model's
#: input frame does not exist, this one says the output frame does not. They also separate on
#: evidence -- the goal map is derived from keeper POSITIONS, the acting direction from the
#: frames' own ``team_attacking_direction`` labels -- so either can resolve while the other does
#: not, and collapsing them would point a reader at the wrong remedy.
GHOST_GK_DIRECTION_UNRESOLVED = "direction_unresolved"
#: A row the ghost needs has no position (an outfield player, the defending keeper, the ball) or the ball has no
#: velocity, so the model is not served: the ghost is NaN, never the booster's learned missing branch (ADR-143
#: point 7). The frame shows which: a null ``x``/``y``, or a null ball ``vx``/``vy``. Distinct from
#: ``velocity_unavailable``, which names a provider or call with no velocity at all.
GHOST_GK_INCOMPLETE_FRAME = "incomplete_frame"
#: The score or the phase at the frame hangs on an action with no time, so the model is not served.
GHOST_GK_CONTEXT_UNKNOWN = "score_or_phase_unknown"
GHOST_GK_SOURCE_VALUES: tuple[str, ...] = (
    GHOST_GK_COMPUTED,
    GHOST_GK_VELOCITY_UNAVAILABLE,
    GHOST_GK_NO_KEEPER,
    GHOST_GK_UNLINKED,
    GHOST_GK_GOAL_END_UNRESOLVED,
    GHOST_GK_DIRECTION_UNRESOLVED,
    GHOST_GK_INCOMPLETE_FRAME,
    GHOST_GK_CONTEXT_UNKNOWN,
)


class _GhostVelocityUnavailableError(Exception):
    """Internal signal: frames declare velocity structurally unavailable.

    Never escapes the module. Each public seam catches it and degrades in the shape its own output
    allows -- NaN rows with provenance for the two column-emitting seams, NO rows for
    ``serve_ghost_gk_positions``, its released shape. Its consumers read a frame with no served row as
    unserved: ``gkdv/_engine.py`` drops and counts it as ``no_ghost_served``. A NaN row from that seam
    means a frame that the model refuses: an incomplete one (ADR-143 point 7), which ``gkdv/_engine.py`` drops
    the same way, never a raise, or one whose score or phase is not known, which needs a caller that gives actions.
    """


GHOST_GK_FEATURE_NAMES: list[str] = [
    "ball_x",
    "ball_y",
    "ball_vx",
    "ball_vy",
    "ball_distance_to_goal",
    "defensive_line_x",
    "defensive_line_depth",
    "defensive_line_width",
    "attackers_in_box",
    "nearest_attacker_to_goal_x",
    "attacker_centroid_x",
    "attacker_centroid_y",
    "defenders_behind_ball",
    "deepest_defender_x",
    "phase",
    "team_in_possession",
    "score_diff",
    "time_seconds",
    "period_id",
    "ball_to_goal_angle",
    "ball_to_nearest_attacker_dist",
    "defending_team_compactness",
    "ball_in_own_half",
    "ball_speed",
    "defensive_line_speed",
    "defending_centroid_vx",
]

GhostFeatureSet = Literal["faithful", "position_only"]
# Position-only variant: drop the 5 velocity-derived features (ball_vx/vy/speed + the two cross-frame
# temporal derivatives that need prev-frame state) so a fitted model scores on a LONE SB360 freeze
# frame with no predecessor. Dropped (shorter vector), never NaN-filled (feature contract, ADR-050).
_GHOST_VELOCITY_FEATURES = ("ball_vx", "ball_vy", "ball_speed", "defensive_line_speed", "defending_centroid_vx")
GHOST_GK_FEATURE_NAMES_POSITION_ONLY = [f for f in GHOST_GK_FEATURE_NAMES if f not in _GHOST_VELOCITY_FEATURES]  # 21


# ---------------------------------------------------------------------------
# Match context resolution
# ---------------------------------------------------------------------------


#: The score changes of a match: the period and the whole microsecond from which each ``home - away`` holds.
_ScoreChanges = tuple[list[tuple[int, float]], list[float]]


def _goal_row_changes(match: pd.DataFrame, home_team_id: int | str) -> _ScoreChanges:
    """The score changes of one match from its goal rows (the library rule, ``spadl/_goals.py``).

    Each goal counts for the team that ``scoring_team_keys`` names (as in ``match_goal_counts``); a goal for the
    home team adds one, any other team's goal subtracts one. Team ids match through ``ids_match`` (ADR-019): a naive
    ``str(t) == str(home_team_id)`` renders a float-backed id as "366.0" against "366", so every goal would fall to the
    away side (a four-goal swing on a 3-goal fixture, measured).
    ``_first`` and ``_last`` are the whole microseconds of ``time_range``, read once by the caller. The score is NaN
    from the first to the last moment of a goal with no time.
    """
    scorer = scoring_team_keys(match)
    hit = scorer.notna().to_numpy()
    if not hit.any():
        return [], []
    goals = match[hit]
    goal = np.where(ids_match(scorer[hit], home_team_id).to_numpy(dtype=bool), 1.0, -1.0)
    # Each goal opens the score at its first moment, and it closes it and counts at its last one.
    period = np.tile(goals["period_id"].astype(float).astype(int), 2)
    at = np.concatenate([goals["_first"], goals["_last"]])
    order = np.lexsort((at, period))
    n_open = np.cumsum(np.repeat([1, -1], len(goal))[order])
    diffs = np.cumsum(np.concatenate([np.zeros(len(goal)), goal])[order])
    return list(zip(period[order].tolist(), at[order].tolist(), strict=True)), np.where(n_open, np.nan, diffs).tolist()


def _build_score_lookup(
    actions: pd.DataFrame,
    home_team_id: int | str,
) -> Callable[[Any, Any, float], float]:
    """Build the ``(game_id, period_id, time_seconds) -> score_diff`` callback (home perspective).

    Returns home score minus away score at that moment of the match: a goal of an earlier period counts, one of the
    same period counts from its time, one of a later period does not (ADR-138). The **caller** must negate for
    away-team GKs. An unknown game scores 0. Each goal counts for the team the library rule names
    (``scoring_team_keys``); a shoot-out row (period 5) is no goal, so a period-5 frame takes the score at the end of
    period 4. A goal with no time counts from the next action with a time. Between the two actions beside it the score
    is NaN.

    Examples
    --------
    Build the score-differential lookup for a match and query it::

        fn = _build_score_lookup(actions, home_team_id=1)
        fn("100", 2, 30.0)  # e.g. 1.0
    """
    lookup: dict[str, _ScoreChanges] = {}
    first, last = time_range(actions)
    actions = actions.assign(_first=whole_micros(first), _last=whole_micros(last))
    for gid, match in actions.groupby(canonical_id_series(actions["game_id"]).to_numpy(), sort=False):
        lookup[str(gid)] = _goal_row_changes(match, home_team_id)

    def _score(game_id: Any, period_id: Any, time_s: float) -> float:
        key = canonical_id(game_id)
        changes = lookup.get(key) if isinstance(key, str) else None  # a missing game id scores 0
        if changes is None:
            return 0.0
        keys, diffs = changes
        i = bisect.bisect_right(keys, (int(float(period_id)), float(whole_micros(time_s))))
        return diffs[i - 1] if i > 0 else 0.0

    return _score


#: Set-piece types of the phase (throw_in excluded: it does not alter GK positioning expectations).
_PHASE_SET_PIECES = ("freekick_crossed", "freekick_short", "corner_crossed", "corner_short")


def _build_phase_lookup(
    actions: pd.DataFrame,
) -> Callable[[Any, int, float], float]:
    """Build the ``(game_id, period_id, time_seconds) -> phase`` callback.

    Returns 0 (open_play), 1 (set_piece), or 2 (goal_kick). A set-piece row opens a window that decays to open play
    after _SET_PIECE_DECAY_SECONDS, inside its own period only (ADR-138); the next set-piece row of the period ends
    it. throw_in is excluded --- it does not alter GK positioning expectations. Beside a set piece with no time the
    phase is NaN, unless each time that it can have gives the same one.

    Examples
    --------
    Build the phase lookup for a match and query it::

        fn = _build_phase_lookup(actions)
        fn("100", 1, 33.0)  # e.g. 1 (set_piece)
    """
    goal_kick = "goalkick"
    first, last = time_range(actions)
    kept = actions.assign(_first=whole_micros(first), _last=whole_micros(last))
    if first is not last:  # a row with no time stands at the time of the row before it, so the order decides
        kept = kept.iloc[scan_rows(actions, first)]
    if "type_name" in kept.columns:
        types = kept["type_name"].to_numpy(dtype=object)
        is_gk = types == goal_kick
        is_sp = np.isin(types, _PHASE_SET_PIECES)
    else:
        type_ids = kept["type_id"].to_numpy()
        is_gk = type_ids == spadlconfig.actiontype_id[goal_kick]
        is_sp = np.isin(type_ids, [spadlconfig.actiontype_id[t] for t in _PHASE_SET_PIECES])
    codes = np.where(is_gk, 2, np.where(is_sp, 1, 0))
    sp = kept.loc[codes > 0, ["game_id", "period_id", "_first", "_last"]].assign(_code=codes[codes > 0])
    sp = sp.assign(_game=canonical_id_series(sp["game_id"]).to_numpy())
    sp = sp.sort_values(["_game", "period_id", "_first"], kind="mergesort")
    lookup: dict[tuple[str, int], tuple[np.ndarray, ...]] = {}
    for (gid, pid), grp in sp.groupby(["_game", "period_id"], sort=False):
        lookup[(str(gid), int(np.asarray(pid).item()))] = tuple(
            grp[column].to_numpy() for column in ("_first", "_last", "_code")
        )
    decay = whole_micros(_SET_PIECE_DECAY_SECONDS)

    def _phase(game_id: Any, period_id: int, time_s: float) -> float:
        key = canonical_id(game_id)
        entry = lookup.get((key, int(period_id))) if isinstance(key, str) else None
        if entry is None:
            return 0
        first, last, phase_codes = entry
        at = whole_micros(time_s)
        # The set pieces that can be the last one before `at`: from the last sure one to the last possible one.
        sure, possible = (int(np.searchsorted(edge, at, side="right")) - 1 for edge in (last, first))
        found = {0} if sure < 0 else set()
        for idx in range(max(sure, 0), possible + 1):
            if not at - min(last[idx], at) > decay:
                found.add(int(phase_codes[idx]))
            if at - first[idx] > decay:
                found.add(0)
        return found.pop() if len(found) == 1 else np.nan

    return _phase


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def _value_range(values: np.ndarray, stored: Any) -> float:
    """``max - min`` of the float64 ``values``, in the column's ``stored`` dtype as pandas'
    ``Series.max() - Series.min()``: a numpy float column subtracts in its own width (float32 storage rounds, as in
    4.153.0); the cast back is exact, since the values were upcast from it. Any other column subtracts in float64.
    The caller passes complete values: a defending team with a row that has no position has no range (ADR-143
    point 7)."""
    if isinstance(stored, np.dtype) and stored.kind == "f":
        values = values.astype(stored)
    return float(np.max(values) - np.min(values))


def _ghost_feature_row(
    *,
    xs: np.ndarray,
    ys: np.ndarray,
    y_stored: Any,
    vxs: np.ndarray | None,
    vys: np.ndarray | None,
    is_ball: np.ndarray,
    is_gk: np.ndarray,
    is_gk_team: np.ndarray,
    period0: Any,
    time0: Any,
    goal_x: float,
    score_diff: float,
    phase: float,
    ball_carrier_team_id: Any,
    gk_team_id: Any,
    prev_defensive_line_x: float | None,
    prev_defending_centroid_x: float | None,
    dt: float,
) -> list:
    """The 26 ghost-GK feature values of ONE frame, in ``GHOST_GK_FEATURE_NAMES`` order: the one computation behind
    ``extract_ghost_gk_features`` and the batch build (H7). The arrays are the frame's rows in frame order,
    ``xs``/``ys`` upcast to float64 at the read (ADR-106), ``y_stored`` the stored dtype of ``y`` (the width subtracts
    in it); the masks are boolean (``is_gk_team``: ``ids_match`` of the row's team with the keeper's). ``time0`` is
    None when the frames carry no ``time_seconds``."""
    # --- Coordinate transform (ADR-089 both-axes; helpers are module-level, shared with serve) ---
    flip = goal_x > 50.0

    # --- Ball: the frame's first ball row ---
    ball_pos = np.flatnonzero(is_ball)
    if len(ball_pos) > 0:
        i = ball_pos[0]
        bx_raw = float(xs[i])
        by_raw = float(ys[i])
        bvx_raw = float(vxs[i]) if vxs is not None else np.nan
        bvy_raw = float(vys[i]) if vys is not None else np.nan
    else:
        bx_raw = by_raw = bvx_raw = bvy_raw = np.nan

    ball_x = _to_gr_x(bx_raw, flip)
    ball_y = _to_gr_y(by_raw, flip)
    ball_vx = _to_gr_vx(bvx_raw, flip)
    ball_vy = _to_gr_vy(bvy_raw, flip)
    ball_speed = float(np.sqrt(bvx_raw**2 + bvy_raw**2)) if not np.isnan(bvx_raw) else np.nan
    ball_dist = float(np.sqrt(ball_x**2 + (ball_y - _GOAL_Y) ** 2)) if not np.isnan(ball_x) else np.nan

    # --- Player splits (the attacking split is `~ids_match`: an NA-team player is attacking, as before) ---
    players = ~is_ball
    defending = players & is_gk_team & ~is_gk
    attacking = players & ~is_gk_team & ~is_gk
    gk_rows = players & is_gk_team & is_gk
    n_def, n_atk = int(defending.sum()), int(attacking.sum())
    # ADR-143 point 7: a defender with no position makes the defending team incomplete; the width, the compactness
    # and the count behind the ball are then missing.
    def_incomplete = False
    if n_def > 0:
        def_x64 = xs[defending]
        def_xs = (_FIELD_LENGTH - def_x64) if flip else def_x64
        def_y64 = ys[defending]
        def_ys = (_FIELD_WIDTH - def_y64) if flip else def_y64
        def_incomplete = bool(np.isnan(def_x64).any() or np.isnan(def_y64).any())
    if n_atk > 0:
        atk_x64 = xs[attacking]
        atk_y64 = ys[attacking]
        atk_xs = (_FIELD_LENGTH - atk_x64) if flip else atk_x64
        atk_ys = (_FIELD_WIDTH - atk_y64) if flip else atk_y64

    # --- Defensive line ---
    # An incomplete defending team has no line, no deepest defender and no width: a NaN sorts last, so
    # the line would be made from the other rows.
    if n_def > 0 and not def_incomplete:
        sorted_xs = np.sort(def_xs)
        n_back = min(4, len(sorted_xs))
        defensive_line_x = float(np.median(sorted_xs[:n_back]))
        deepest_defender_x = float(sorted_xs[0])
        defensive_line_width = _value_range(ys[defending], y_stored)
    else:
        defensive_line_x = deepest_defender_x = defensive_line_width = np.nan

    if gk_rows.any() and not np.isnan(defensive_line_x):
        gk_x_gr = _to_gr_x(float(xs[np.flatnonzero(gk_rows)[0]]), flip)
        defensive_line_depth = abs(defensive_line_x - gk_x_gr)
    else:
        defensive_line_depth = np.nan

    # --- Attacking players ---
    if n_atk > 0:
        nearest_atk_x = float(np.min(atk_xs))
        atk_cx = float(np.mean(atk_xs))
        atk_cy = float(np.mean(atk_ys))
        # atk_xs/atk_ys are goal-relative (both axes, ADR-089), which is what the helper expects.
        in_box = _geo.in_penalty_area_goal_relative_array(atk_xs, atk_ys)
        attackers_in_box = int(np.sum(in_box))
    else:
        nearest_atk_x = atk_cx = atk_cy = np.nan
        attackers_in_box = 0

    # --- Defenders behind ball: a defender or a ball with no position makes the count missing (ADR-143 point 7) ---
    if n_def == 0:
        defenders_behind_ball = 0
    elif def_incomplete or np.isnan(ball_x):
        defenders_behind_ball = np.nan
    else:
        defenders_behind_ball = int(np.sum(def_xs < ball_x))

    # --- Spatial geometry ---
    ball_to_goal_angle = float(np.arctan2(ball_y - _GOAL_Y, ball_x)) if not np.isnan(ball_x) else np.nan

    if n_atk > 0 and not np.isnan(ball_x):
        dists = np.sqrt((atk_xs - ball_x) ** 2 + (atk_ys - ball_y) ** 2)
        ball_to_nearest_atk = float(np.min(dists))
    else:
        ball_to_nearest_atk = np.nan

    if n_def >= 3 and not def_incomplete:
        coords = np.column_stack([def_xs, def_ys])
        try:
            hull = ConvexHull(coords)
            compactness = float(hull.volume)
        except QhullError:
            compactness = np.nan
    else:
        compactness = np.nan

    ball_in_own_half = 1.0 if (not np.isnan(ball_x) and ball_x < _FIELD_LENGTH / 2) else 0.0
    # ADR-019 scalar-vs-scalar seam: `same_id` returns False for None/pd.NA/NaN on either side.
    team_in_poss = 1.0 if same_id(ball_carrier_team_id, gk_team_id) else 0.0
    period_clamped = min(int(period0), 2)
    time_s = float(time0) if time0 is not None else 0.0

    # --- Velocity (actual dt from consecutive frames) ---
    if prev_defensive_line_x is not None and not np.isnan(defensive_line_x):
        def_line_speed = (defensive_line_x - prev_defensive_line_x) / dt
    else:
        def_line_speed = np.nan

    if prev_defending_centroid_x is not None and n_def > 0:
        def_cx = float(np.mean(def_xs))
        def_centroid_vx = (def_cx - prev_defending_centroid_x) / dt
    else:
        def_centroid_vx = np.nan

    return [
        ball_x,
        ball_y,
        ball_vx,
        ball_vy,
        ball_dist,
        defensive_line_x,
        defensive_line_depth,
        defensive_line_width,
        attackers_in_box,
        nearest_atk_x,
        atk_cx,
        atk_cy,
        defenders_behind_ball,
        deepest_defender_x,
        phase,
        team_in_poss,
        score_diff,
        time_s,
        period_clamped,
        ball_to_goal_angle,
        ball_to_nearest_atk,
        compactness,
        ball_in_own_half,
        ball_speed,
        def_line_speed,
        def_centroid_vx,
    ]


def extract_ghost_gk_features(
    frame_data: pd.DataFrame,
    *,
    gk_team_id: float | int | str,
    goal_x: float = 0.0,
    score_diff: float = 0.0,
    phase: int = 0,
    ball_carrier_team_id: float | int | str | None = None,
    prev_defensive_line_x: float | None = None,
    prev_defending_centroid_x: float | None = None,
    dt: float = _VELOCITY_WINDOW_S,
    feature_set: GhostFeatureSet = "faithful",
) -> pd.DataFrame:
    """Extract 26 ghost-GK features from frame data in goal-relative coords.

    Accepts a single frame (one game_id/period_id/frame_id group) and
    returns a single-row DataFrame. Called in a vectorized batch by
    compute_ghost_gk.

    Input frames MUST be in LTR-normalized convention (home attacks right
    in all periods). The goal_x parameter specifies which end the GK
    defends: 0.0 for the home GK, 105.0 for the away GK.

    Parameters
    ----------
    frame_data : pd.DataFrame
        All rows for one frame — players + ball.
    gk_team_id : float | int | str
        Team ID of the GK whose ghost position we predict. ``float`` is admitted
        deliberately, not as a convenience: a float-backed team id is what a merge or an
        NaN-carrying column leaves behind (``infer_ball_carrier`` emits boxed floats, and
        the zero-row serve path types ``gk_team_id`` float64), and ``ids_match`` resolves
        it via ``canonical_id`` -- ``canonical_id(366.0) == canonical_id("366")``. Typing
        it away would have made the ONE dtype this function must survive unrepresentable.
    goal_x : float
        x-coordinate of the defending goal (0.0 or 105.0).
    score_diff : float
        GK's team score minus opponent.
    phase : int
        0 = open_play, 1 = set_piece, 2 = goal_kick.
    ball_carrier_team_id : float | int | str | None
        Team currently in possession. Same id-dtype latitude as ``gk_team_id`` above --
        this is precisely the column ``infer_ball_carrier`` hands over as boxed floats.
    prev_defensive_line_x : float | None
        Previous frame's defensive line x (for velocity).
    prev_defending_centroid_x : float | None
        Previous frame's defending centroid x.
    dt : float
        Time delta for velocity computation.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with 26 columns (GHOST_GK_FEATURE_NAMES).

    Examples
    --------
    Extract the 26-column feature row for a single frame::

        features = extract_ghost_gk_features(frame, gk_team_id=1, goal_x=0.0)
        features.shape  # (1, 26)
    """
    is_ball = _flag(frame_data["is_ball"]).to_numpy()
    players = ~is_ball
    # ADR-019: gk_team_id is a caller-supplied scalar and need NOT share the frames' team_id dtype; `ids_match`
    # (never a raw compare). The split reads the PLAYER rows only, as `is_goalkeeper` may be NA on the ball row.
    is_gk_team = np.zeros(len(frame_data), dtype=bool)
    is_gk = np.zeros(len(frame_data), dtype=bool)
    player_rows = frame_data[players]
    is_gk_team[players] = ids_match(player_rows["team_id"], gk_team_id).to_numpy(dtype=bool)
    is_gk[players] = _flag(player_rows["is_goalkeeper"]).to_numpy()
    row = _ghost_feature_row(
        xs=float_values(frame_data["x"]),
        ys=float_values(frame_data["y"]),
        y_stored=frame_data["y"].dtype,
        vxs=float_values(frame_data["vx"]) if "vx" in frame_data.columns else None,
        vys=float_values(frame_data["vy"]) if "vy" in frame_data.columns else None,
        is_ball=is_ball,
        is_gk=is_gk,
        is_gk_team=is_gk_team,
        period0=float_value(frame_key(frame_data, "extract_ghost_gk_features")[1]),  # any row (ADR-141)
        time0=frame_time(float_values(frame_data["time_seconds"])) if "time_seconds" in frame_data.columns else None,
        goal_x=goal_x,
        score_diff=score_diff,
        phase=phase,
        ball_carrier_team_id=ball_carrier_team_id,
        gk_team_id=gk_team_id,
        prev_defensive_line_x=prev_defensive_line_x,
        prev_defending_centroid_x=prev_defending_centroid_x,
        dt=dt,
    )
    # Feature-set-driven final assembly of ONE computation (DRY): position_only selects the same
    # values minus the 5 velocity features. On a lone freeze frame the dropped velocity features would
    # be NaN (no vx/vy, no predecessor for the cross-frame derivatives) -- but they are not selected,
    # so the 21-vector is finite (the single-frame obligation).
    _values = dict(zip(GHOST_GK_FEATURE_NAMES, row, strict=True))
    _names = GHOST_GK_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else GHOST_GK_FEATURE_NAMES
    return pd.DataFrame([[_values[c] for c in _names]], columns=_names)


# ---------------------------------------------------------------------------
# Shared batch helper
# ---------------------------------------------------------------------------


def _extract_all_ghost_gk_features(
    frames: pd.DataFrame,
    *,
    home_team_id: str | int,
    carrier: pd.DataFrame | None = None,
    score_at_time: Callable[[Any, int, float], float] | None = None,
    phase_at_time: Callable[[Any, int, float], float] | None = None,
    subsample_fps: float | None = None,
    link_frame_ids: set[int] | None = None,
    feature_set: GhostFeatureSet = "faithful",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shared batch helper: iterate frames, extract features for every GK.

    Both compute_ghost_gk (inference) and prepare_ghost_gk_training_data
    (training) call this function. Single source of truth for the
    frame-iteration + velocity-tracking + feature-extraction loop.

    Parameters
    ----------
    frames : pd.DataFrame
        TRACKING_FRAMES_COLUMNS, LTR-normalized, vx/vy present.
    home_team_id : str | int
        Home team (used as fallback; defending goal is inferred per-period
        from mean GK x position to handle LTR data with period flips).
    carrier : pd.DataFrame | None
        Per-frame ball_carrier_team_id (from derive_team_in_possession).
    score_at_time : callable | None
        (game_id, period_id, time_seconds) -> score_diff (home perspective).
    phase_at_time : callable | None
        (game_id, period_id, time_seconds) -> int (0=open, 1=set_piece, 2=goal_kick).
    subsample_fps : float | None
        Thin frames to target fps before extraction.
    link_frame_ids : set[int] | None, default None
        When provided, build a feature row ONLY for frames in this set, but still
        walk every frame to maintain the cross-period one-step velocity state, so
        each linked frame sees its true predecessor (byte-identical velocity to the
        unrestricted pass). The per-period defending-goal mean-x is computed over
        the full frames either way. When None, every frame is extracted. PR-S66 §5.

    Returns
    -------
    features : pd.DataFrame
        (n_samples, len(GHOST_GK_FEATURE_NAMES)).
    meta : pd.DataFrame
        (n_samples, 9): game_id, period_id, frame_id, gk_team_id,
        gk_x_gr, gk_y_gr, gk_player_id, gk_visibility, incomplete. gk_player_id and
        gk_visibility carry the keeper's identity and per-frame detection flag off the SAME
        frames row the label came from (spec 4.3: keeper-grouped CV +
        detected-only targets). ``incomplete`` marks a sample with a needed row that has
        no position or no velocity (ADR-143 point 7); the empty result has the first 8 only.

    Examples
    --------
    Batch-extract features and metadata across all frames of a match::

        features, meta = _extract_all_ghost_gk_features(frames, home_team_id=1)
        features.shape[1]  # 26
    """
    # --- Team ID normalization (§7) ---
    frame_team_dtype = frames["team_id"].dtype
    if frame_team_dtype is object:
        home_team_id = str(home_team_id)
    else:
        try:
            home_team_id = type(frames["team_id"].dropna().iloc[0])(home_team_id)
        except (ValueError, TypeError) as exc:
            raise TypeError(
                f"home_team_id={home_team_id!r} cannot be coerced to frames['team_id'] dtype {frame_team_dtype}"
            ) from exc

    # --- Carrier: one map built once (the MultiIndex lookup stays only for duplicate frame keys). The keys are
    # canonical (ADR-019): a key that one table spells as text and the other as a number names the same frame,
    # and a key with a missing part names no frame. ---
    carrier_map: dict | None = None
    carrier_idx: pd.Series | None = None
    if carrier is not None and "ball_carrier_team_id" in carrier.columns:
        c_canon = [canonical_id_series(carrier[k]).to_numpy() for k in ("game_id", "period_id", "frame_id")]
        known = np.logical_and.reduce([pd.notna(c) for c in c_canon])
        c_keys = list(zip(*(c[known] for c in c_canon), strict=True))
        c_team = carrier["ball_carrier_team_id"].to_numpy()[known]
        if len(set(c_keys)) == len(c_keys):
            carrier_map = dict(zip(c_keys, c_team, strict=True))
        else:
            carrier_idx = pd.Series(c_team, index=pd.MultiIndex.from_tuples(c_keys))

    # --- Subsample ---
    work = frames
    if subsample_fps is not None and "frame_rate" in frames.columns:
        fr = frames["frame_rate"].iloc[0]
        if fr > 0 and subsample_fps > 0:
            step = max(1, round(fr / subsample_fps))
            # Keep every step-th unique frame_id per (game_id, period_id)
            unique_frames = frames[["game_id", "period_id", "frame_id"]].drop_duplicates()
            unique_frames = unique_frames.sort_values(["game_id", "period_id", "frame_id"], key=by_number)
            keep_mask = unique_frames.groupby(["game_id", "period_id"]).cumcount() % step == 0
            keep_keys = unique_frames[keep_mask.values]
            work = frames.merge(keep_keys, on=["game_id", "period_id", "frame_id"])

    # --- Defending goal per (game_id, period_id, team_id), from the pinned seam ---
    # The end comes from the FRAMES, never from team identity: identity-keying is correct
    # only while frames are home-attacks-right, which is a property of the caller's pipeline
    # rather than of this function's inputs. Built from `work` -- the post-subsample /
    # post-link-filter set -- because passing `frames` would change the map whenever
    # `subsample_fps` is set.
    _goal_map = resolve_defended_goals(work)

    # --- One array build (H7): the frames' columns as arrays, each frame's rows by position ---
    # The frames are grouped ONCE (`groupby().indices`, the positions behind `group_rows`, ADR-068) in the sorted key
    # order of the former per-frame loop, each frame's rows in their stored order. x, y, vx and vy are read ONCE through
    # the missing-value reader (ADR-141), the keepers' ids by ONE `iterrows` of the keeper subset; the team split is ONE
    # `ids_match` per keeper team (ADR-019), sliced per frame; the score and phase lookups run once per frame.
    group_keys = ["game_id", "period_id", "frame_id"]
    is_ball_all = _flag(work["is_ball"]).to_numpy()
    is_gk_all = _flag(work["is_goalkeeper"]).to_numpy()
    xs_all = float_values(work["x"])
    ys_all = float_values(work["y"])
    vxs_all = float_values(work["vx"]) if "vx" in work.columns else None
    vys_all = float_values(work["vy"]) if "vy" in work.columns else None
    time_all = float_values(work["time_seconds"]) if "time_seconds" in work.columns else None
    period_all = work["period_id"].to_numpy()
    keeper_sel = is_gk_all & ~is_ball_all
    keeper_rows = dict(
        zip(np.flatnonzero(keeper_sel).tolist(), (r for _, r in work[keeper_sel].iterrows()), strict=True)
    )
    team_masks: dict[Any, np.ndarray] = {}

    def _team_mask(team: Any) -> np.ndarray:
        key = canonical_id(team)
        if key not in team_masks:
            team_masks[key] = ids_match(work["team_id"], team).to_numpy(dtype=bool)
        return team_masks[key]

    grouped = work.groupby(group_keys, sort=True)
    positions = grouped.indices
    feature_values: list[list] = []
    meta_rows: list[dict] = []
    prev_state: dict[tuple, tuple[float, float]] = {}
    prev_timestamps: dict[tuple, float] = {}
    _names = GHOST_GK_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else GHOST_GK_FEATURE_NAMES
    _take = [GHOST_GK_FEATURE_NAMES.index(c) for c in _names]

    frame_keys = grouped.size().index
    if not pd.api.types.is_numeric_dtype(work["frame_id"]):
        # The walk follows the frame numbers (numeric text is a spelling of the number): the velocity state reads each
        # frame's predecessor. A numeric frame_id keeps the groupby's sorted order.
        levels = [pd.Series(frame_keys.get_level_values(i)) for i in range(3)]
        walk = pd.DataFrame({"g": levels[0], "p": levels[1], "f": numeric_key(levels[2])})
        frame_keys = frame_keys[walk.sort_values(["g", "p", "f"], kind="mergesort").index.to_numpy()]
    canon_keys = zip(*(canonical_id_series(pd.Series(frame_keys.get_level_values(i))) for i in range(3)), strict=True)
    # The links and the frames compare by canonical value: any spelling of a frame id meets its frame (ADR-019).
    linked = None if link_frame_ids is None else id_set(link_frame_ids)
    for (gid, pid, fid), canon_key in zip(frame_keys, canon_keys, strict=True):
        pos = np.asarray(positions[(gid, pid, fid)], dtype=np.intp)
        # The frame's one time, from any of its rows (ADR-141). A frame with no time is not served: the model reads the
        # time, and the score and the phase at it (rule B). It has no place in time order, so it sets no velocity state.
        time_s = frame_time(time_all[pos]) if time_all is not None else 0.0
        if np.isnan(time_s):
            continue

        # PR-S66 §5: when link_frame_ids is set, build a feature row only for linked frames, but ALWAYS walk
        # every frame below to update the velocity state so a linked frame's predecessor is its true
        # (cross-period) neighbour rather than the previous *linked* frame.
        fid_linked = linked is None or canon_key[2] in linked
        f_is_ball, f_is_gk = is_ball_all[pos], is_gk_all[pos]
        f_xs, f_ys = xs_all[pos], ys_all[pos]
        f_vxs = vxs_all[pos] if vxs_all is not None else None
        f_vys = vys_all[pos] if vys_all is not None else None
        period = int(period_all[pos[0]])  # the lookups never cross a period end
        frame_score: dict = {}

        for p in pos[keeper_sel[pos]].tolist():
            gk_row = keeper_rows[p]
            gk_team = gk_row["team_id"]
            goal_x = _goal_map.get(gid, pid, gk_team, allow_guess=True)
            if goal_x is None:
                # No usable end -> no ghost (the former identity fallback was wrong for half the cases).
                continue
            flip = goal_x > 50.0
            f_is_gk_team = _team_mask(gk_team)[pos]

            # Cheap defensive-line-x + centroid in goal-relative coords, for EVERY frame, to drive the velocity
            # state: the same split and arithmetic as the feature row (TestExtractionRestriction golden).
            defending = f_is_gk_team & ~f_is_gk & ~f_is_ball
            # ADR-143 point 7: a defending team with a row that has no position leaves no state, so
            # the next frame reads NaN, as a frame with no predecessor. A line or centroid from the other rows is made.
            if defending.any() and not (np.isnan(f_xs[defending]).any() or np.isnan(f_ys[defending]).any()):
                _dxs = f_xs[defending]
                _gr = (_FIELD_LENGTH - _dxs) if flip else _dxs
                _sorted_xs = np.sort(_gr)
                _n_back = min(4, len(_sorted_xs))
                dl_x = float(np.median(_sorted_xs[:_n_back]))
                def_cx = float(np.mean(_gr))
            else:
                dl_x = np.nan
                def_cx = np.nan

            # Velocity state (true predecessor regardless of restriction)
            state_key = (gid, gk_team)
            prev_dl_x, prev_dc_x = prev_state.get(state_key, (None, None))
            prev_ts = prev_timestamps.get(state_key)
            actual_dt = (time_s - prev_ts) if prev_ts is not None and time_s > prev_ts else _VELOCITY_WINDOW_S

            if fid_linked:
                if "score" not in frame_score:
                    frame_score["score"] = score_at_time(gid, period, time_s) if score_at_time is not None else None
                    frame_score["phase"] = phase_at_time(gid, period, time_s) if phase_at_time is not None else 0
                # Score: callback returns home perspective, negate for away
                sd = frame_score["score"]
                if sd is None:
                    sd = 0.0
                elif not same_id(gk_team, home_team_id):
                    sd = -sd
                ph = frame_score["phase"]

                carrier_team = None
                if carrier_map is not None:
                    carrier_team = carrier_map.get(canon_key)
                elif carrier_idx is not None and canon_key in carrier_idx.index:
                    carrier_team = carrier_idx[canon_key]  # type: ignore[call-overload]

                values = _ghost_feature_row(
                    xs=f_xs,
                    ys=f_ys,
                    y_stored=work["y"].dtype,
                    vxs=f_vxs,
                    vys=f_vys,
                    is_ball=f_is_ball,
                    is_gk=f_is_gk,
                    is_gk_team=f_is_gk_team,
                    period0=period_all[pos[0]],
                    time0=time_s if time_all is not None else None,
                    goal_x=goal_x,
                    score_diff=sd,
                    phase=ph,
                    ball_carrier_team_id=carrier_team,
                    gk_team_id=gk_team,
                    prev_defensive_line_x=prev_dl_x,
                    prev_defending_centroid_x=prev_dc_x,
                    dt=actual_dt,
                )
                feature_values.append([values[i] for i in _take])
                # ADR-143 point 7: the sample is incomplete when a row it reads has no position (each outfield
                # player, the defending keeper, the ball; the attacking keeper is not read) or, for a model that
                # reads it, the ball has no velocity. A frame with no ball row keeps its released handling.
                needed = ~f_is_ball & (~f_is_gk | f_is_gk_team)
                ball_at = np.flatnonzero(f_is_ball)[:1]
                ball_cols = [f_xs, f_ys]
                if feature_set != "position_only" and f_vxs is not None and f_vys is not None:
                    ball_cols += [f_vxs, f_vys]
                incomplete = bool(
                    np.isnan(f_xs[needed]).any()
                    or np.isnan(f_ys[needed]).any()
                    or any(np.isnan(c[ball_at]).any() for c in ball_cols)
                )

                # GK position in goal-relative coords for labels (ADR-089: both axes flip, so the target matches
                # the both-axes features and serve_ghost_gk_positions' inverse).
                meta_rows.append(
                    {
                        "game_id": gid,
                        "period_id": pid,
                        "frame_id": fid,
                        "gk_team_id": gk_team,
                        "gk_x_gr": _to_gr_x(float(xs_all[p]), flip),
                        "gk_y_gr": _to_gr_y(float(ys_all[p]), flip),
                        "gk_player_id": gk_row["player_id"],
                        "gk_visibility": gk_row.get("visibility"),
                        "incomplete": incomplete,
                    }
                )

            # Update velocity state (every frame, linked or not)
            prev_state[state_key] = (dl_x, def_cx)
            prev_timestamps[state_key] = time_s

    if not feature_values:
        # feature_set-appropriate empty columns, matching the non-empty concat below (a hardcoded
        # faithful 26-col empty frame would fail the position_only width-check in prepare).
        _empty_names = (
            GHOST_GK_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else GHOST_GK_FEATURE_NAMES
        )
        return (
            pd.DataFrame(columns=_empty_names),
            pd.DataFrame(
                columns=[
                    "game_id",
                    "period_id",
                    "frame_id",
                    "gk_team_id",
                    "gk_x_gr",
                    "gk_y_gr",
                    "gk_player_id",
                    "gk_visibility",
                ]
            ),
        )

    # one frame of all rows: the dtypes the former concat of one-row frames inferred
    features = pd.DataFrame(feature_values, columns=_names)
    meta = pd.DataFrame(meta_rows)
    return features, meta


@overload
def prepare_ghost_gk_training_data(
    frames: pd.DataFrame,
    *,
    home_team_id: str | int,
    actions: pd.DataFrame | None = ...,
    subsample_fps: float | None = ...,
    carrier_params: dict | None = ...,
    feature_set: GhostFeatureSet = ...,
    grid_spec: GhostGridSpec = ...,
    return_meta: Literal[False] = ...,
    return_left_out: Literal[False] = ...,
) -> tuple[pd.DataFrame, pd.DataFrame]: ...


@overload
def prepare_ghost_gk_training_data(
    frames: pd.DataFrame,
    *,
    home_team_id: str | int,
    actions: pd.DataFrame | None = ...,
    subsample_fps: float | None = ...,
    carrier_params: dict | None = ...,
    feature_set: GhostFeatureSet = ...,
    grid_spec: GhostGridSpec = ...,
    return_meta: Literal[True],
    return_left_out: Literal[False] = ...,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: ...


@overload
def prepare_ghost_gk_training_data(
    frames: pd.DataFrame,
    *,
    home_team_id: str | int,
    actions: pd.DataFrame | None = ...,
    subsample_fps: float | None = ...,
    carrier_params: dict | None = ...,
    feature_set: GhostFeatureSet = ...,
    grid_spec: GhostGridSpec = ...,
    return_meta: bool = ...,
    return_left_out: Literal[True],
) -> tuple[Any, ...]: ...


def prepare_ghost_gk_training_data(
    frames: pd.DataFrame,
    *,
    home_team_id: str | int,
    actions: pd.DataFrame | None = None,
    subsample_fps: float | None = 1.0,
    carrier_params: dict | None = None,
    feature_set: GhostFeatureSet = "faithful",
    grid_spec: GhostGridSpec = DEFAULT_GHOST_GRID,
    return_meta: bool = False,
    return_left_out: bool = False,
) -> tuple[Any, ...]:
    """Assemble training features + labels from one game's tracking frames.

    Parameters
    ----------
    frames : pd.DataFrame
        TRACKING_FRAMES_COLUMNS schema, LTR-normalized, with vx/vy
        columns (from smooth_frames + derive_velocities).
    home_team_id : str | int
        Home team ID (attacks right in LTR convention).
    actions : pd.DataFrame | None
        SPADL actions for the same game. Provides score_diff and phase
        context. If None, both default to 0 (valid but less informative).
    subsample_fps : float | None
        Target frame rate for training (default 1.0 Hz). None = no
        subsampling.
    carrier_params : dict | None
        Ball-carrier scoring params (``tolerance_m``/``beta``/``gamma``) used to
        compute the ``team_in_possession`` feature. ``None`` uses the library
        default (:data:`DEFAULT_CARRIER_PARAMS`); the trainer passes the same dict
        here and to :meth:`GhostGkModel.fit` so recorded == used (R3, PR-S81).
    return_meta : bool, default False
        When True, also return the per-row ``meta`` frame (spec 4.3) so callers
        can build keeper-grouped CV (``gk_player_id``) and enforce detected-only
        targets (``gk_visibility`` + :func:`keeper_detection_mask`). ``meta`` is
        filtered by the SAME masks as ``features``/``labels`` so its rows stay
        aligned. Default False keeps the documented ``(features, labels)`` shape
        the four existing call sites depend on.
    return_left_out : bool, default False
        When True, the last element is a dict with the count of the samples left out because their
        ``score`` or their ``phase`` hangs on an action with no time. One warning gives the count too.

    Returns
    -------
    features : pd.DataFrame
        (n_samples, len(GHOST_GK_FEATURE_NAMES)) with GHOST_GK_FEATURE_NAMES
        columns.
    labels : pd.DataFrame
        (n_samples, 2) with columns "gk_x", "gk_y" in goal-relative
        coordinates matching the GhostGkModel training domain
        ([0, 30] x [18, 50]).
    meta : pd.DataFrame, optional
        Only when ``return_meta=True``. Row-aligned with ``features``/``labels``;
        carries ``game_id, period_id, frame_id, gk_team_id, gk_x_gr, gk_y_gr,
        gk_player_id, gk_visibility``.

    Examples
    --------
    Prepare training data from a match and fit a model on it::

        features, labels = prepare_ghost_gk_training_data(
            frames, home_team_id=1, actions=actions, subsample_fps=1.0
        )
        model = GhostGkModel()
        model.fit(features, labels)
    """
    import warnings

    # Build context callbacks
    score_fn = _build_score_lookup(actions, home_team_id) if actions is not None else None
    phase_fn = _build_phase_lookup(actions) if actions is not None else None

    # Carrier (always computed --- only needs frames). carrier_params=None is
    # byte-identical to the historical bare call because DEFAULT_CARRIER_PARAMS
    # equals infer_ball_carrier's signature defaults (PR-S81 / R3 single source).
    cp: dict = dict(carrier_params) if carrier_params else dict(DEFAULT_CARRIER_PARAMS)
    carrier_raw = infer_ball_carrier(frames, **cp)
    carrier_cols = carrier_raw[["game_id", "period_id", "frame_id", "ball_carrier_team_id"]]

    features, meta = _extract_all_ghost_gk_features(
        frames,
        home_team_id=home_team_id,
        carrier=carrier_cols,
        score_at_time=score_fn,
        phase_at_time=phase_fn,
        subsample_fps=subsample_fps,
        feature_set=feature_set,
    )
    # ADR-143 point 7: a sample whose ghost reads a row with no position (or, for a model that reads it, a ball with no
    # velocity) is left out of training, so the booster never learns a missing branch from it. The flag
    # is then dropped: it is not part of the training meta (its 8 released columns).
    if "incomplete" in meta.columns:
        complete = ~meta["incomplete"].to_numpy(dtype=bool)
        features = features[complete].reset_index(drop=True)
        meta = meta[complete].reset_index(drop=True)
    meta = meta.drop(columns="incomplete", errors="ignore")

    if len(meta) == 0:
        empty_features = pd.DataFrame(
            columns=(GHOST_GK_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else GHOST_GK_FEATURE_NAMES)
        )
        empty_labels = pd.DataFrame(columns=["gk_x", "gk_y"])
        # `meta` here is the 8-column empty frame from _extract_all_ghost_gk_features.
        out: tuple[Any, ...] = (empty_features, empty_labels, *([meta] if return_meta else []))
        return (*out, {"score": 0, "phase": 0}) if return_left_out else out

    # Extract labels
    labels = meta[["gk_x_gr", "gk_y_gr"]].rename(columns={"gk_x_gr": "gk_x", "gk_y_gr": "gk_y"})

    # Drop NaN labels (GK not visible). meta MUST be filtered by the same mask so keeper
    # identity (gk_player_id) stays aligned with its row (spec 4.3, Known-risks #2).
    valid = labels["gk_x"].notna() & labels["gk_y"].notna()
    features = features[valid.values].reset_index(drop=True)
    labels = labels[valid.values].reset_index(drop=True)
    meta = meta[valid.values].reset_index(drop=True)

    # Validate feature width against the feature_set-appropriate count (26 faithful / 21
    # position_only) -- a hardcoded 26 would reject a valid position_only matrix.
    _expected_names = GHOST_GK_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else GHOST_GK_FEATURE_NAMES
    if features.shape[1] != len(_expected_names):
        raise ValueError(f"Expected {len(_expected_names)} features, got {features.shape[1]}")

    # Filter label domain to the target grid (TF-60 PR3: `grid_spec`, not the module constants).
    # `default` uses DEFAULT_GHOST_GRID -> byte-identical; the `sweeper` grid (x_max=52.5) RETAINS
    # the high-sweeper labels the 30 m cap used to drop as "rushes". Genuinely off-pitch coordinates
    # still fall outside any real grid and are dropped.
    in_domain = (
        (labels["gk_x"] >= grid_spec.x_min)
        & (labels["gk_x"] <= grid_spec.x_max)
        & (labels["gk_y"] >= grid_spec.y_min)
        & (labels["gk_y"] <= grid_spec.y_max)
    )
    n_out = int((~in_domain).sum())
    if n_out > 0:
        total = len(labels)
        warnings.warn(
            f"Dropped {n_out} of {total} rows with GK outside goal-relative domain (sweeper rushes/artifacts)",
            stacklevel=2,
        )
        features = features[in_domain.values].reset_index(drop=True)
        labels = labels[in_domain.values].reset_index(drop=True)
        meta = meta[in_domain.values].reset_index(drop=True)

    kept, left_out = without_open(
        "prepare_ghost_gk_training_data", score=features["score_diff"].isna(), phase=features["phase"].isna()
    )
    out = tuple(t[kept].reset_index(drop=True) for t in (features, labels, *([meta] if return_meta else [])))
    return (*out, left_out) if return_left_out else out


# ---------------------------------------------------------------------------
# Vectorized tree traversal
# ---------------------------------------------------------------------------


class _FlatTrees(NamedTuple):
    """Trees flattened for the numba kernels: per-tree LOCAL left/right + offsets.

    ``offsets[t]..offsets[t+1]`` is tree ``t``'s node block; ``left``/``right`` stay LOCAL
    (child index within the tree), so the kernel walks ``cur = left[base+cur]`` and accesses
    ``left[base + cur]`` -- remapping to global would double-add ``base``. Derived state,
    never serialized (rebuilt from ``_tree_nodes`` at ``fit``/``load``).
    """

    left: np.ndarray
    right: np.ndarray
    feat: np.ndarray
    thr: np.ndarray
    miss: np.ndarray
    val: np.ndarray
    offsets: np.ndarray


def _flatten_trees(nodes_list: list[np.ndarray]) -> _FlatTrees:
    """Concatenate a list of per-tree structured node arrays into flat, dtype-pinned arrays.

    The ``@njit`` kernels cannot take a Python list of structured arrays, so the six node
    fields are concatenated across trees into 1-D arrays plus an ``offsets`` index (one entry
    per tree + 1). ``left``/``right`` are kept per-tree LOCAL (NOT offset-shifted); see
    :class:`_FlatTrees`.
    """
    offsets = np.zeros(len(nodes_list) + 1, dtype=np.int64)
    for i, t in enumerate(nodes_list):
        offsets[i + 1] = offsets[i] + len(t)

    def cat(field: str, dt: type) -> np.ndarray:
        if not nodes_list:
            return np.zeros(0, dtype=dt)
        return np.concatenate([t[field] for t in nodes_list]).astype(dt)

    return _FlatTrees(
        left=cat("left", np.int64),
        right=cat("right", np.int64),
        feat=cat("feature_idx", np.int64),
        thr=cat("num_threshold", np.float64),
        miss=cat("missing_go_to_left", np.int64),
        val=cat("value", np.float64),
        offsets=offsets,
    )


def _vectorized_leaf_indices(
    nodes_list: list[np.ndarray], X: np.ndarray, *, flat: _FlatTrees | None = None
) -> np.ndarray:
    """Vectorized tree traversal for all trees at once.

    Parameters
    ----------
    nodes_list : list[np.ndarray]
        Each element is a structured array of tree nodes with fields:
        left, right, feature_idx, num_threshold, missing_go_to_left.
    X : np.ndarray
        Feature matrix, shape (n_samples, n_features).
    flat : _FlatTrees | None
        Pre-flattened form of ``nodes_list`` (see :func:`_flatten_trees`). When supplied AND
        ``SILLY_KICKS_GHOST_FORCE_NUMPY`` is unset (numba is a core dependency),
        the traversal dispatches to the bit-identical ``@njit`` adapter. Otherwise the numpy
        body below runs (the reference + fallback).

    Returns
    -------
    np.ndarray
        Shape (n_samples, n_trees) — leaf node index per sample per tree.
    """
    if flat is not None and _use_ghost_numba():
        return _leaf_indices_numba(flat.left, flat.right, flat.feat, flat.thr, flat.miss, flat.val, flat.offsets, X)

    n_samples = X.shape[0]
    n_trees = len(nodes_list)
    leaves = np.zeros((n_samples, n_trees), dtype=np.intp)

    for t_idx, nodes in enumerate(nodes_list):
        current = np.zeros(n_samples, dtype=np.intp)

        for _ in range(100):  # depth bound
            node_data = nodes[current]
            is_leaf = node_data["left"] == 0
            if np.all(is_leaf):
                break

            feature_idx = node_data["feature_idx"]
            thresholds = node_data["num_threshold"]
            go_left_missing = node_data["missing_go_to_left"]

            # Gather feature values for each sample's current split feature
            feat_vals = X[np.arange(n_samples), feature_idx]

            # Decision: NaN handling + threshold comparison
            is_nan = np.isnan(feat_vals)
            go_left = np.where(
                is_nan,
                go_left_missing.astype(bool),
                feat_vals <= thresholds,
            )

            # Advance non-leaf samples
            next_node = np.where(go_left, node_data["left"], node_data["right"])
            current = np.where(is_leaf, current, next_node)

        leaves[:, t_idx] = current

    return leaves


def _vectorized_leaf_values(
    nodes_list: list[np.ndarray], X: np.ndarray, *, flat: _FlatTrees | None = None
) -> np.ndarray:
    """Sum of the reached-leaf ``value`` across all trees — the HGBR raw additive prediction.

    Sibling of :func:`_vectorized_leaf_indices`: identical traversal, but instead of
    returning the reached leaf *index* per tree it accumulates the reached leaf's
    ``value`` field. The HGBR boosted prediction (squared-error loss, identity link)
    is ``baseline + sum_trees leaf_value`` with the learning rate baked into the
    stored leaf ``value``s, so ``baseline + _vectorized_leaf_values(...)`` reconstructs
    ``HistGradientBoostingRegressor.predict`` exactly (parity gate ≤ 1e-6).

    Numeric thresholds only — valid because :meth:`GhostGkModel.fit` trains with no
    categorical features (``categorical_features=None``; spec §3.2), so every split is
    a ``num_threshold`` comparison and no ``raw_left_cat_bitsets`` routing is needed.
    Same NaN / ``missing_go_to_left`` handling as :func:`_vectorized_leaf_indices`.

    Parameters
    ----------
    nodes_list : list[np.ndarray]
        One structured node array per tree (fields: ``left``, ``right``,
        ``feature_idx``, ``num_threshold``, ``missing_go_to_left``, ``value``).
    X : np.ndarray
        Feature matrix, shape (n_samples, n_features); fit-time column order.
    flat : _FlatTrees | None
        Pre-flattened form of ``nodes_list`` (see :func:`_flatten_trees`). When supplied AND
        ``SILLY_KICKS_GHOST_FORCE_NUMPY`` is unset (numba is a core dependency),
        the traversal dispatches to the bit-identical ``@njit`` adapter. Otherwise the numpy
        body below runs (the reference + fallback). Bit-identical either way (``np.array_equal``).

    Returns
    -------
    np.ndarray
        Shape (n_samples,) — summed leaf value per sample.

    Examples
    --------
    >>> # baseline + _vectorized_leaf_values(trees, X) == regressor.predict(X)
    >>> # (see tests/tracking/test_ghost_gk_serve_mean.py parity gate)
    """
    if flat is not None and _use_ghost_numba():
        return _leaf_values_numba(flat.left, flat.right, flat.feat, flat.thr, flat.miss, flat.val, flat.offsets, X)

    n_samples = X.shape[0]
    total = np.zeros(n_samples, dtype=np.float64)

    for nodes in nodes_list:
        current = np.zeros(n_samples, dtype=np.intp)

        for _ in range(100):  # depth bound
            node_data = nodes[current]
            is_leaf = node_data["left"] == 0
            if np.all(is_leaf):
                break

            feat_vals = X[np.arange(n_samples), node_data["feature_idx"]]
            go_left = np.where(
                np.isnan(feat_vals),
                node_data["missing_go_to_left"].astype(bool),
                feat_vals <= node_data["num_threshold"],
            )
            next_node = np.where(go_left, node_data["left"], node_data["right"])
            current = np.where(is_leaf, current, next_node)

        # Convergence guard (raise, NOT assert — `python -O` strips asserts): a tree
        # deeper than the cap would otherwise read an internal node's `value` (garbage).
        if not np.all(nodes[current]["left"] == 0):
            msg = "leaf traversal did not converge within depth cap"
            raise RuntimeError(msg)
        total += nodes[current]["value"]

    return total


def _leaf_match_weights(
    training_leaves: np.ndarray,
    query_leaves: np.ndarray,
    *,
    query_block: int = 64,
) -> np.ndarray:
    """Per-query leaf-match weight = fraction of trees with matching leaf.

    training_leaves : (n_train, n_trees); query_leaves : (n_query, n_trees).
    Returns (n_query, n_train) weights. Streams queries in blocks to bound the
    (qb, n_train, n_trees) broadcast for the 887k-train variant.
    """
    n_train, n_trees = training_leaves.shape
    n_query = query_leaves.shape[0]
    out = np.empty((n_query, n_train), dtype=np.float64)
    for start in range(0, n_query, query_block):
        sl = slice(start, min(start + query_block, n_query))
        eq = training_leaves[None, :, :] == query_leaves[sl][:, None, :]  # (qb, n_train, n_trees)
        out[sl] = eq.sum(axis=2).astype(np.float64) / n_trees
    return out


def _kde_density_scipy(
    gk_x_w: np.ndarray,
    gk_y_w: np.ndarray,
    w: np.ndarray,
    grid_points: np.ndarray,
) -> np.ndarray:
    """Reference per-sample weighted KDE on the fixed grid (scipy oracle).

    gk_x_w, gk_y_w, w : shape (k,) — the sample's nonzero-weight leaf subset.
    grid_points : shape (2, GRID_NX*GRID_NY).
    Returns the UNnormalized density grid (GRID_NX, GRID_NY); callers normalize.
    """
    kde = gaussian_kde(np.vstack([gk_x_w, gk_y_w]), weights=w, bw_method="scott")
    density_vals = kde(grid_points)
    return density_vals.reshape(GRID_NX, GRID_NY)


def _kde_setup(
    gk_x_w: np.ndarray,
    gk_y_w: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float]:
    """Shared closed-form KDE setup for the numpy + numba kernels (Leg-B: identical setup).

    Weighted Scott-bandwidth covariance + Cholesky PD-branch + self-consistent det/norm.
    cho_factor raises np.linalg.LinAlgError on a non-PD covariance (collinear/identical points)
    -- same as scipy's cholesky -- so predict_density's ``except np.linalg.LinAlgError`` gives
    a missing density (the singular boundary is the one of 4.2.0). ``norm`` is DERIVED
    from scipy's normalization 1/((2*pi)^(d/2) * sqrt(det(H))): sqrt(det(H)) = exp(0.5*log_det),
    so norm = exp(-0.5*(log_det + d*log(2*pi))). ``det`` is derived from the SAME factor as
    log_det/norm (det(H) = det(L)^2 = (L00*L11)^2, chol[0] holding L on its diagonal for
    lower=True), keeping the whitening (1/det) and normalization self-consistent in the
    near-singular zone and avoiding the catastrophic cancellation of an independently-rounded
    h11*h22 - h12^2 as det -> 0.

    Returns (data, w, h11, h12, h22, det, norm): data (2, k) float64, w normalized.
    """
    from scipy.linalg import cho_factor

    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    data = np.vstack([np.asarray(gk_x_w, np.float64), np.asarray(gk_y_w, np.float64)])  # (2, k)
    d = 2
    neff = 1.0 / np.sum(w**2)
    factor = neff ** (-1.0 / (d + 4))
    covariance = np.atleast_2d(np.cov(data, rowvar=True, bias=False, aweights=w)) * factor**2
    chol = cho_factor(covariance, lower=True)
    log_det = 2.0 * np.sum(np.log(np.diag(chol[0])))
    norm = np.exp(-0.5 * (log_det + d * np.log(2.0 * np.pi)))
    det = (chol[0][0, 0] * chol[0][1, 1]) ** 2
    return data, w, covariance[0, 0], covariance[0, 1], covariance[1, 1], det, norm


def _kde_density_vectorized(
    gk_x_w: np.ndarray,
    gk_y_w: np.ndarray,
    w: np.ndarray,
    grid_points: np.ndarray,
    *,
    train_block: int = 1024,
) -> np.ndarray:
    """Vectorized weighted Gaussian KDE on the fixed grid (closed-form 2x2 whitening).

    Reuses ``_kde_setup`` (shared with the cpu-numba backend) for the weighted covariance +
    Cholesky PD-branch + det/norm, then streams the training subset in blocks of ``train_block``,
    computing the closed-form 2x2 Mahalanobis energy directly from dx,dy. H = covariance is 2x2
    PD (cho_factor succeeded), so H^-1 = (1/det)[[h22,-h12],[-h12,h11]] and
    ``energy = 0.5/det * (h22*dx^2 - 2*h12*dx*dy + h11*dy^2)`` -- no (2,kb,m) diff/tdiff
    temporaries. Returns the norm-scaled density grid (GRID_NX, GRID_NY).

    Default ``train_block=1024`` is the conservative serverless choice: with grid m=3840, the
    largest transient ``(kb, m)`` dx/dy/energy is ~150 MB/block, safe under the Databricks 1 GB
    ``applyInPandas`` cap. The 12 MB "default" model's per-sample nonzero leaf subsets are small
    (k often < 1024 -> chunking rarely binds), so 1024 costs ~nothing there; the local benchmark
    can raise it for the in-memory "full" model.
    """
    data, w, h11, h12, h22, det, norm = _kde_setup(gk_x_w, gk_y_w, w)
    inv_det = 1.0 / det
    gx = grid_points[0]  # (m,)
    gy = grid_points[1]  # (m,)
    m = grid_points.shape[1]
    out = np.zeros(m, dtype=np.float64)
    k = data.shape[1]
    for start in range(0, k, train_block):
        sl = slice(start, min(start + train_block, k))
        dx = gx[None, :] - data[0, sl][:, None]  # (kb, m)
        dy = gy[None, :] - data[1, sl][:, None]  # (kb, m)
        energy = 0.5 * inv_det * (h22 * dx * dx - 2.0 * h12 * dx * dy + h11 * dy * dy)  # (kb, m)
        out += np.einsum("k,km->m", w[sl], np.exp(-energy))
    out *= norm
    return out.reshape(GRID_NX, GRID_NY)


def _kde_density_numba(
    gk_x_w: np.ndarray,
    gk_y_w: np.ndarray,
    w: np.ndarray,
    grid_points: np.ndarray,
) -> np.ndarray:
    """cpu-numba KDE: numpy ``_kde_setup`` (cho_factor branch + det/norm) + the @njit fused loop.

    No ``train_block`` chunking is needed -- the numba loop has no ``(k, m)`` temporaries. The
    numba module is imported lazily here so ``import silly_kicks.tracking._ghost_gk`` stays
    numba-free (numba is only required when the cpu-numba backend is actually selected).
    """
    from ._ghost_gk_numba import _kde_numba_loop

    data, w, h11, h12, h22, det, norm = _kde_setup(gk_x_w, gk_y_w, w)
    out = _kde_numba_loop(grid_points[0], grid_points[1], data[0], data[1], w, h11, h12, h22, 1.0 / det, norm)
    return out.reshape(GRID_NX, GRID_NY)


def _bin_ngp(gk_x_w: np.ndarray, gk_y_w: np.ndarray, w_norm: np.ndarray) -> np.ndarray:
    """Nearest-grid-point (NGP) binning of weighted points onto the fixed grid.

    Each point is snapped to its single nearest cell (uniform, cell-centered grid: idx =
    round((p - p0)/res)); out-of-grid points clip to the edge cell. Mass is conserved
    (field.sum() == w_norm.sum()): every point contributes its full weight to exactly one cell.
    """
    ix = np.clip(np.rint((gk_x_w - _GRID_X[0]) / GRID_RESOLUTION).astype(np.int64), 0, GRID_NX - 1)
    iy = np.clip(np.rint((gk_y_w - _GRID_Y[0]) / GRID_RESOLUTION).astype(np.int64), 0, GRID_NY - 1)
    field = np.zeros((GRID_NX, GRID_NY), dtype=np.float64)
    np.add.at(field, (ix, iy), w_norm)
    return field


def _bin_cic(gk_x_w: np.ndarray, gk_y_w: np.ndarray, w_norm: np.ndarray) -> np.ndarray:
    """Cloud-in-cell (CIC / bilinear) binning of weighted points onto the fixed grid.

    Each weighted point is spread bilinearly over its 4 surrounding cells with weights
    (1-tx)(1-ty), tx(1-ty), (1-tx)ty, tx*ty (summing to 1), instead of snapped to the single
    nearest cell (NGP). On a near-tie MULTIMODAL grid this preserves the relative peak masses, so
    the emitted mode (argmax) flips ~76% less than NGP (real data: 21/97 -> 5/97; ADR-014). Mass
    is conserved including for out-of-grid points: clip collapses indices to an edge cell but
    np.add.at still accumulates all 4 contributions, so field.sum() == w_norm.sum().
    """
    fx = (gk_x_w - _GRID_X[0]) / GRID_RESOLUTION
    fy = (gk_y_w - _GRID_Y[0]) / GRID_RESOLUTION
    i0 = np.floor(fx).astype(np.int64)
    j0 = np.floor(fy).astype(np.int64)
    tx, ty = fx - i0, fy - j0
    field = np.zeros((GRID_NX, GRID_NY), dtype=np.float64)
    for di, wx in ((0, 1.0 - tx), (1, tx)):
        ii = np.clip(i0 + di, 0, GRID_NX - 1)
        for dj, wy in ((0, 1.0 - ty), (1, ty)):
            jj = np.clip(j0 + dj, 0, GRID_NY - 1)
            np.add.at(field, (ii, jj), w_norm * wx * wy)
    return field


def _fft_convolve_field(field: np.ndarray, h11: float, h12: float, h22: float, det: float, norm: float) -> np.ndarray:
    """Shared FFT-convolution tail for the fft / fft-cic backends.

    ``field`` is the binned weighted-point grid (GRID_NX, GRID_NY). Builds the full-extent analytic
    anisotropic Gaussian kernel (identical energy form to _kde_density_vectorized) and returns the
    UNnormalized density via one zero-padded linear fftconvolve = sum_j w_j K(grid - point_j) in
    O(m log m). Binning is the SOLE per-backend difference; this tail is identical across fft /
    fft-cic (predict_density divides by .sum(), so ``norm`` cancels).
    """
    # NB: this lazy (function-scope) import is LOAD-BEARING for the k-independence spy guard
    # (test_fft*_is_k_independent_one_convolution) -- it resolves the patched scipy.signal attr at
    # call time. Do NOT hoist to module level or the spy goes blind.
    from scipy.signal import fftconvolve

    inv_det = 1.0 / det
    dx = (np.arange(-(GRID_NX - 1), GRID_NX) * GRID_RESOLUTION)[:, None]
    dy = (np.arange(-(GRID_NY - 1), GRID_NY) * GRID_RESOLUTION)[None, :]
    kernel = norm * np.exp(-0.5 * inv_det * (h22 * dx * dx - 2.0 * h12 * dx * dy + h11 * dy * dy))
    return fftconvolve(field, kernel, mode="same")


def _kde_density_fft(
    gk_x_w: np.ndarray,
    gk_y_w: np.ndarray,
    w: np.ndarray,
    grid_points: np.ndarray,  # unused: signature parity with the brute-force backends; uses the module grid
) -> np.ndarray:
    """Binned-convolution weighted Gaussian KDE on the fixed grid. O(k + m log m).

    Reuses the EXACT ``_kde_setup`` kernel as the brute-force backends (same weighted Scott
    covariance + Cholesky PD-branch + det/norm), so the convolution kernel is the identical
    anisotropic Gaussian; the SOLE approximation is snapping each training point to its nearest
    grid cell (NGP binning). Then one linear (zero-padded) FFT convolution gives
    ``sum_j w_j K(grid - point_j)`` in O(m log m), independent of the point count k -- versus the
    O(k*m) brute force (k = full training set, ~36k, on every ghost-GK prediction).

    Faithful on mean/spread always, and on the mode for UNIMODAL grids. On near-tie MULTIMODAL
    grids the NGP snap can flip which peak is the argmax, shifting the emitted mode by several
    metres (real data: up to ~6 m on ~22% of actions) -- use ``fft-cic`` (bilinear binning, ~76%
    fewer flips) or ``vectorized`` when the mode matters on multimodal distributions. NOT
    bit-faithful on the raw per-cell ``probabilities`` grid (binning quantizes per-cell mass;
    ~1.5% typical / up to ~65% on near-zero tail cells). Consumers reading the raw grid should use
    ``"vectorized"``. See ADR-014 (amended).

    ``_kde_setup`` raises ``np.linalg.LinAlgError`` on a singular covariance exactly as the other
    backends, so predict_density's missing density applies unchanged. Returns the UNnormalized
    density grid (GRID_NX, GRID_NY); predict_density divides by ``.sum()`` so ``norm`` cancels.

    Shares ``_kde_setup`` + ``_fft_convolve_field`` verbatim with ``fft-cic``; the two differ only
    in the binning step (this one ``_bin_ngp``, fft-cic ``_bin_cic``).
    """
    _data, w_n, h11, h12, h22, det, norm = _kde_setup(gk_x_w, gk_y_w, w)
    field = _bin_ngp(gk_x_w, gk_y_w, w_n)
    return _fft_convolve_field(field, h11, h12, h22, det, norm)


def _kde_density_fft_cic(
    gk_x_w: np.ndarray,
    gk_y_w: np.ndarray,
    w: np.ndarray,
    grid_points: np.ndarray,  # unused: signature parity with the brute-force backends
) -> np.ndarray:
    """Binned-convolution weighted Gaussian KDE with CIC (bilinear) binning. O(k + m log m).

    Identical to ``_kde_density_fft`` except each weighted training point is spread BILINEARLY over
    its 4 surrounding grid cells (``_bin_cic``) instead of snapped to the single nearest cell
    (``_bin_ngp``). The ``_kde_setup`` kernel build and the ``_fft_convolve_field`` convolution are
    shared verbatim. On near-tie MULTIMODAL grids CIC preserves the relative peak masses, so the
    emitted mode (argmax) flips ~76% less than NGP (real data: 21/97 -> 5/97 actions). ~2x the NGP
    bin cost, still ~1195x over ``vectorized``. Faithful on mean/spread; the raw per-cell grid is
    tighter than NGP (~5.7e-3 vs 1.5e-2 median rel-err) but still approximate -- exact-grid
    consumers use ``vectorized`` / ``cpu-numba``. ``_kde_setup`` raises ``np.linalg.LinAlgError`` on
    a singular covariance exactly as the other backends. See ADR-014 (amended).
    """
    _data, w_n, h11, h12, h22, det, norm = _kde_setup(gk_x_w, gk_y_w, w)
    field = _bin_cic(gk_x_w, gk_y_w, w_n)
    return _fft_convolve_field(field, h11, h12, h22, det, norm)


# ---------------------------------------------------------------------------
# Model class
# ---------------------------------------------------------------------------


def _chirality_block(model: GhostGkModel) -> dict:
    """Behavioral chirality fingerprint (ADR-037): the model's own extractor + served mean
    on the canonical y-asymmetric probe frame. Emitted into save() metadata; a y-mirrored
    artifact cannot reproduce it (the 4.18.0-weights class of bug). Sparse-frame NaN
    features are fine --- the booster treats NaN as missing and the served (x, y) is
    deterministic, which is all the fingerprint needs."""
    from silly_kicks.tracking._chirality import chirality_fingerprint

    def _predict(frame):
        feats = extract_ghost_gk_features(
            frame,
            gk_team_id="B",
            goal_x=105.0,
            score_diff=0.0,
            phase=0,
            ball_carrier_team_id="A",
            feature_set=model.feature_set,
        )
        return model.predict_mean(feats)

    return chirality_fingerprint(_predict)


def _feature_contract_block(feature_set: GhostFeatureSet = "faithful") -> dict:
    """Feature contract (ADR-050): this model's FEATURE VECTOR on the fixed probe frame, plus the
    geometry constants its extractor consumes. Mirror of the xS/xCross blocks. ``feature_set`` selects
    the extractor's vector (r2): a position_only artifact fingerprints its 21-feature vector, not 26.

    Ghost's declared half-width is the canonical 20.16, and its predicate reads the same source --
    ADR-050 §6 closed. It previously declared **20.15** against a 40.3 m box because the bundled
    weights were fit on it; recording that divergence is what made ``load()`` raise on an
    unaccompanied flip, and the re-fit discharged it. VALUES, not merely key names, are pinned by
    ``tests/tracking/test_declared_constant_values.py`` -- the enumeration gate only ever compared
    NAMES, which is how a 20.15 declaration survived against a 20.16 extractor.
    """
    from silly_kicks.tracking._feature_contract import contract_probe_frame, feature_contract

    def _vec():
        return (
            extract_ghost_gk_features(
                contract_probe_frame(),
                gk_team_id="B",
                goal_x=105.0,
                score_diff=1,
                phase=0,
                ball_carrier_team_id="A",
                prev_defensive_line_x=90.0,
                prev_defending_centroid_x=94.0,
                dt=0.04,
                feature_set=feature_set,
            )[list(GHOST_GK_FEATURE_NAMES_POSITION_ONLY if feature_set == "position_only" else GHOST_GK_FEATURE_NAMES)]
            .iloc[0]
            .to_numpy(dtype=float)
        )

    return feature_contract(
        _vec,
        constants={
            # Declared from the SAME source the predicate consumes. Deriving these independently is
            # how an artifact comes to declare a constant it was not fit on -- ghost declared 20.15
            # against a 20.16 extractor and every key-name gate stayed green.
            "penalty_area_half_width": float(spadlconfig.penalty_area_half_width),
            "penalty_area_depth": float(spadlconfig.penalty_area_depth),
            "match_context_revision": REVISION_CONTRACT_KEYS["match_context_revision"],
        },
    )


class GhostGkModel:
    """League-average GK positioning model using RFCDE density estimation.

    Uses HistGradientBoostingRegressor leaf-assignment (NaN-tolerant)
    + weighted 2D KDE for joint density estimation. The regressor is
    trained on gk_x as a proxy target — its role is purely to partition
    feature space into regions of similar game state.

    Thread-safe for concurrent predict/predict_density calls after fit/load.

    Examples
    --------
    Fit the model then predict positions and densities::

        model = GhostGkModel()
        model.fit(X_train, labels_train)
        positions = model.predict(X_test)  # shape (n, 2)
        densities = model.predict_density(X_test)  # list[GhostGkDensity]

    See NOTICE for full bibliographic citations.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 500,
        max_depth: int = 8,
        verbose: int = 0,
        feature_set: GhostFeatureSet = "faithful",
        grid_spec: GhostGridSpec = DEFAULT_GHOST_GRID,
    ):
        self.feature_set: GhostFeatureSet = feature_set
        # First-class per-model grid (TF-60 PR3). `default` uses DEFAULT_GHOST_GRID (the module
        # constants), so the refactor is byte-identical for the frozen variants; the additive
        # `sweeper` variant carries an extended label domain (x_max=52.5).
        self.grid_spec: GhostGridSpec = grid_spec
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._verbose = verbose
        self._tree_nodes: list[np.ndarray] | None = None
        self._tree_nodes_y: list[np.ndarray] | None = None
        # Derived state: the two ensembles flattened for the numba leaf kernels, cached at
        # fit()/load() (never serialized — rebuilt from _tree_nodes). See _flatten_trees.
        self._flat_trees: _FlatTrees | None = None
        self._flat_trees_y: _FlatTrees | None = None
        self._baseline_x: float | None = None
        self._baseline_y: float | None = None
        self._training_gk_x: np.ndarray | None = None
        self._training_gk_y: np.ndarray | None = None
        self._training_leaves: np.ndarray | None = None
        # Recorded training-time sklearn version (preserved across load->save so a
        # parameters-only migration does not launder provenance; spec 2026-07-20 §4).
        self._sklearn_version: str | None = None
        # Optional aggregate corpus provenance (providers / n_games / n_rows), recorded
        # in metadata.json when set; None on a pre-provenance or mechanically-migrated
        # artifact (spec 2026-07-20 §6). Never a per-match id list, never a visibility split.
        self.corpus_provenance: dict | None = None
        # Transient sklearn regressors kept after fit() for the parity gate only
        # (NOT serialized — load() reconstructs from the stored tree node arrays).
        self._sk_reg_x = None
        self._sk_reg_y = None
        # R3 (PR-S81): carrier params used to compute the training team_in_possession,
        # recorded in metadata so serve resolves possession identically. Provenance
        # fields are populated by the trainer before save().
        self.carrier_params: dict = dict(DEFAULT_CARRIER_PARAMS)
        self.training_commit: str | None = None
        self.training_platform: str | None = None

    def _feature_names(self) -> list[str]:
        """The model's feature columns for its ``feature_set`` (26 faithful / 21 position_only).

        The single source for every positional column select on the fit/predict/save path -- fit and
        predict_mean/_density index ``X[:, feature_idx]`` positionally, so a hardcoded FAITHFUL list
        would ``KeyError: ['ball_vx', ...]`` on a position_only model (the shape the xShot train smoke
        caught for ``prepare_*``). ``feature_set`` is faithful/position_only by construction.
        """
        return GHOST_GK_FEATURE_NAMES_POSITION_ONLY if self.feature_set == "position_only" else GHOST_GK_FEATURE_NAMES

    def fit(
        self,
        features: pd.DataFrame,
        labels: pd.DataFrame,
        *,
        carrier_params: dict | None = None,
    ) -> GhostGkModel:
        """Train on feature matrix + (gk_x, gk_y) labels.

        Parameters
        ----------
        features : pd.DataFrame
            Shape (n_samples, 26).
        labels : pd.DataFrame
            Columns "gk_x", "gk_y" — actual GK positions (goal-relative).
        carrier_params : dict | None
            Ball-carrier scoring params (``tolerance_m``/``beta``/``gamma``) that the
            caller used to compute the training ``team_in_possession`` feature. Recorded
            in metadata (R3) so serve resolves possession identically. ``None`` records
            the library default (:data:`DEFAULT_CARRIER_PARAMS`).

        Examples
        --------
        Fit the model on prepared training features and labels::

            model = GhostGkModel()
            model.fit(X_train, labels_train)
        """
        self.carrier_params = dict(carrier_params) if carrier_params else dict(DEFAULT_CARRIER_PARAMS)
        from sklearn.ensemble import HistGradientBoostingRegressor

        # Canonical fit-time column order (predict_mean / predict_density index X
        # positionally by feature_idx, so reorder here once at the source).
        X = features[self._feature_names()].values.astype(np.float64)
        y_x = labels["gk_x"].values.astype(np.float64)
        y_y = labels["gk_y"].values.astype(np.float64)

        # phase-NUMERIC (spec §3.2): train all features numerically — every split is a
        # num_threshold comparison, so the pickle-free numeric leaf traversal matches
        # sklearn .predict() EXACTLY (no un-serialized categorical routing bitsets), and
        # the latent KDE categorical-routing capability gap is closed by construction.
        def _make_regressor() -> HistGradientBoostingRegressor:
            return HistGradientBoostingRegressor(
                max_iter=self._n_estimators,
                max_depth=self._max_depth,
                categorical_features=None,  # type: ignore[arg-type]  # sklearn stub types this str; None = all-numeric
                random_state=42,
                verbose=self._verbose,
            )

        regressor = _make_regressor()
        regressor.fit(X, y_x)
        regressor_y = _make_regressor()
        regressor_y.fit(X, y_y)

        # Fail-fast on a future sklearn private-API rename (raise, NOT assert — `python -O`
        # strips asserts, which would silently reintroduce the risk this guard prevents).
        # The parity test (test_ghost_gk_serve_mean.py) is the real correctness guard.
        for reg in (regressor, regressor_y):
            if not hasattr(reg, "_predictors") or reg._baseline_prediction.size != 1:
                msg = "sklearn HistGradientBoostingRegressor private API changed — reconstruction needs review"
                raise RuntimeError(msg)

        # Extract tree node arrays for serialization + pickle-free inference (both ensembles).
        self._tree_nodes = [tree_list[0].nodes.copy() for tree_list in regressor._predictors]
        self._tree_nodes_y = [tree_list[0].nodes.copy() for tree_list in regressor_y._predictors]

        # Flatten once for the numba leaf kernels (derived state; predict_mean / predict_density /
        # the training leaf-match below all dispatch through these). Bit-identical to the numpy path.
        self._flat_trees = _flatten_trees(self._tree_nodes)
        self._flat_trees_y = _flatten_trees(self._tree_nodes_y)

        # Per-regressor additive baseline (numpy-2 safe: shape (1,1), bare float(ndarray)
        # warns/raises under numpy>=2 — go through .item()).
        self._baseline_x = float(regressor._baseline_prediction.item())
        self._baseline_y = float(regressor_y._baseline_prediction.item())

        # Keep training leaves + labels — the KDE / predict_density still needs them
        # (the gk_x leaf partition + the joint (gk_x, gk_y) labels for the density/mode/spread).
        self._training_leaves = _vectorized_leaf_indices(self._tree_nodes, X, flat=self._flat_trees)
        self._training_gk_x = np.array(y_x, copy=True)
        self._training_gk_y = np.asarray(y_y, dtype=np.float64).copy()

        # Transient — retained for the parity gate, never serialized (load() reconstructs).
        self._sk_reg_x = regressor
        self._sk_reg_y = regressor_y

        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Predict the served estimate (x, y) for each sample — the exact boosted HGBR mean.

        Returns the same value the library writes into ``ghost_gk_x/ghost_gk_y``
        (the exact sklearn ``HistGradientBoostingRegressor`` boosted prediction;
        see :meth:`predict_mean`). **Changed in 4.14.0:** previously returned the KDE
        joint *mode*; the mode is now reachable only via
        ``predict_density(...).mode_x/mode_y``. spec (2026-06-04 Option A) §3.4.

        Returns shape (n_samples, 2).

        Examples
        --------
        Predict served keeper positions for a batch of feature rows::

            model.predict(X_test).shape  # e.g. (100, 2)
        """
        return self.predict_mean(features)

    def predict_mean(self, features: pd.DataFrame) -> np.ndarray:
        """Served estimate: the exact sklearn HGBR boosted prediction, pickle-free + load-safe.

        ``predict = baseline + sum_trees leaf_value`` (squared-error loss, identity link;
        the learning rate is baked into the stored leaf ``value``s). Reconstructed from
        the serialized tree node arrays + baselines via :func:`_vectorized_leaf_values`,
        so it is deterministic, sklearn-version-independent at inference, and identical
        after :meth:`fit` and :meth:`load`. Cheap — pure leaf traversal, no leaf-match,
        no grid KDE; numba-accelerated (bit-identical; numba is a core dependency), the numpy reference only
        under the ``SILLY_KICKS_GHOST_FORCE_NUMPY`` switch (via the cached :attr:`_flat_trees`).

        Returns shape (n_samples, 2) — served (x, y).

        Examples
        --------
        Compute the served mean estimate for a batch of feature rows::

            model.predict_mean(X_test).shape  # e.g. (100, 2)
        """
        if (
            self._tree_nodes is None
            or self._tree_nodes_y is None
            or self._baseline_x is None
            or self._baseline_y is None
        ):
            msg = "Model not fitted. Call .fit() or .load() first."
            raise RuntimeError(msg)

        # Reindex to the canonical fit-time column order (Hyrum guard): the reconstruction
        # indexes X[:, feature_idx] positionally — a reordered DataFrame would silently
        # mis-predict.
        X = features[self._feature_names()].values.astype(np.float64)
        out = np.empty((len(X), 2), dtype=np.float64)
        out[:, 0] = self._baseline_x + _vectorized_leaf_values(self._tree_nodes, X, flat=self._flat_trees)
        out[:, 1] = self._baseline_y + _vectorized_leaf_values(self._tree_nodes_y, X, flat=self._flat_trees_y)
        return out

    def predict_density(self, features: pd.DataFrame, *, kde_backend: str = "auto") -> list[GhostGkDensity]:
        """Full density prediction per sample.

        Computes leaf co-occurrence weights, weighted 2D KDE, grid evaluation.

        Parameters
        ----------
        kde_backend : {"auto", "vectorized", "scipy", "cpu-numba", "fft", "fft-cic"}, default "auto"
            KDE kernel. "auto" (the default) resolves to the fastest EXACT backend: "cpu-numba"
            unless the ``SILLY_KICKS_GHOST_FORCE_NUMPY`` switch is set (numba is a core dependency),
            else "vectorized". "cpu-numba" is exact within ~1e-9 of "vectorized"/"scipy"
            (numba ``exp`` vs numpy ``exp``; the KDE golden already runs "cpu-numba"), so the
            default is exact-arithmetic -- a caller relying on the previous implicit "vectorized"
            default now gets "cpu-numba"; pass ``kde_backend="vectorized"`` to pin the exact numpy
            raw grid. "vectorized" (cpu-numpy) is the closed-form path; "scipy" is the reference
            oracle; "cpu-numba" runs the serial @njit fused loop (~10x the hot loop) and requires
            numba (a core dependency; ``NumbaUnavailableError`` on a broken install); "fft" is the
            binned-convolution backend (O(k + m log m); ~2000x
            on the full-k production regime) -- faithful on mean/spread and on the mode for UNIMODAL
            grids, but on near-tie MULTIMODAL grids the NGP snap can flip the emitted mode by
            several metres, and it is NOT bit-faithful on the raw ``probabilities`` grid. "fft-cic"
            adds CIC (bilinear) binning: ~76% fewer multimodal mode flips + tighter raw grid than
            "fft" (NGP) at ~2x the bin cost. "fft"/"fft-cic" stay an explicit opt-in (approximate on
            the raw grid -- the gold-standard default stays exact). PREFER "fft-cic" over "fft" for
            new FFT consumers unless you need NGP's extra speed on known-unimodal data; use
            "auto"/"vectorized"/"cpu-numba" for an exact raw grid. See ADR-014.

        Examples
        --------
        Compute the full KDE densities for a batch of feature rows::

            densities = model.predict_density(X_test)
            densities[0].probabilities.sum()  # ~1.0
        """
        if kde_backend == "cpu-numba":  # an explicit numba request requires numba (HFU spec 13.2), first
            from silly_kicks import _numba_dispatch

            _numba_dispatch.require_numba()
        # TF-60 PR3: the KDE density grid is still the module-global DEFAULT_GHOST_GRID; an
        # extended-grid variant (e.g. `sweeper`) would be scored on the wrong 30 m grid. Fail LOUD
        # (never a silently-wrong density). This guard is on predict_density ONLY -- the mean path
        # (predict_mean / serve_ghost_gk_positions / compute_ghost_gk) is grid-independent and works
        # on the extended grid. See spec 2026-08-30 §4.2.
        if self.grid_spec != DEFAULT_GHOST_GRID:
            raise ValueError(
                "predict_density: extended-grid density is not supported (the KDE grid is the "
                "default 30 m grid). Use predict_mean / serve_ghost_gk_positions for a non-default "
                "grid variant; the density path stays on DEFAULT_GHOST_GRID (spec 2026-08-30 §4.2)."
            )
        if self._tree_nodes is None or self._tree_nodes_y is None:
            msg = "Model not fitted. Call .fit() or .load() first."
            raise RuntimeError(msg)
        if self._training_leaves is None or self._training_gk_x is None or self._training_gk_y is None:
            msg = (
                "predict_density is not available on a parameters-only artifact "
                "(distributed artifacts store learned parameters only, not per-sample "
                "training data; spec 2026-07-20). Fit the model locally with .fit() to "
                "use the density path."
            )
            raise RuntimeError(msg)

        # Resolve "auto" to the fastest EXACT backend: cpu-numba if numba is usable, else the
        # numpy closed-form. fft stays an explicit opt-in (approximate on the raw grid).
        if kde_backend == "auto":
            kde_backend = "cpu-numba" if _use_ghost_numba() else "vectorized"

        training_gk_x = self._training_gk_x
        training_gk_y = self._training_gk_y

        # Reindex to the canonical fit-time column order (same positional guard as
        # predict_mean): the leaf traversal indexes X[:, feature_idx] positionally.
        X = features[self._feature_names()].values.astype(np.float64)
        # An explicit numpy-side KDE backend never imports numba (HFU spec 13.2), so its leaf walk is the numpy
        # reference too (bit-identical, ADR-076). "auto" resolves to "vectorized" only under the GHOST switch.
        flat = None if kde_backend in _NUMPY_KDE_BACKENDS else self._flat_trees
        query_leaves = _vectorized_leaf_indices(self._tree_nodes, X, flat=flat)

        # Precompute grid mesh
        grid_xx, grid_yy = np.meshgrid(_GRID_X, _GRID_Y, indexing="ij")
        grid_points = np.vstack([grid_xx.ravel(), grid_yy.ravel()])

        # Vectorized leaf-match weights for all query samples at once (block-streamed).
        all_weights = _leaf_match_weights(self._training_leaves, query_leaves)

        results: list[GhostGkDensity] = []
        for i in range(len(X)):
            weights = all_weights[i]

            nonzero = weights > 0
            w = weights[nonzero]
            gk_x_w = training_gk_x[nonzero]
            gk_y_w = training_gk_y[nonzero]

            # The owner's decision of 2026-12-13: with no fitted KDE (fewer than 2 weighted samples, a total of 0 or
            # NaN, a singular covariance) the density is missing, never the uniform grid.
            probs: np.ndarray | None = None
            if len(w) >= 2:
                try:
                    if kde_backend == "scipy":
                        probs = _kde_density_scipy(gk_x_w, gk_y_w, w, grid_points)
                    elif kde_backend == "vectorized":
                        probs = _kde_density_vectorized(gk_x_w, gk_y_w, w, grid_points)
                    elif kde_backend == "cpu-numba":
                        probs = _kde_density_numba(gk_x_w, gk_y_w, w, grid_points)
                    elif kde_backend == "fft":
                        probs = _kde_density_fft(gk_x_w, gk_y_w, w, grid_points)
                    elif kde_backend == "fft-cic":
                        probs = _kde_density_fft_cic(gk_x_w, gk_y_w, w, grid_points)
                    else:
                        msg = f"Unknown kde_backend: {kde_backend!r}"
                        raise ValueError(msg)
                    total = probs.sum()
                    probs = probs / total if total > 0 else None
                except np.linalg.LinAlgError:
                    probs = None
            if probs is None:
                results.append(_missing_density())
                continue

            # Joint 2D mode
            flat_idx = int(np.argmax(probs))
            ix, iy = np.unravel_index(flat_idx, probs.shape)
            mode_x = float(_GRID_X[ix])
            mode_y = float(_GRID_Y[iy])

            # Mean
            mean_x = float(np.sum(probs * grid_xx))
            mean_y = float(np.sum(probs * grid_yy))

            # Spread (entropy)
            nz = probs[probs > 0]
            entropy = float(-np.sum(nz * np.log(nz)))
            spread = float(np.exp(entropy) * GRID_RESOLUTION**2)

            results.append(
                GhostGkDensity(
                    mode_x=mode_x,
                    mode_y=mode_y,
                    mean_x=mean_x,
                    mean_y=mean_y,
                    spread=spread,
                    grid_x=_GRID_X,
                    grid_y=_GRID_Y,
                    probabilities=probs,
                )
            )

        return results

    def save(self, path: Path) -> None:
        """Serialize to npz + metadata.json + SHA256SUMS (no pickle).

        Artifact structure:
        - rfcde_weights.npz: gk_x + gk_y tree_nodes_* arrays + baselines +
          training_gk_x/y + training_leaves
        - metadata.json: feature_names, grid_spec, hyperparams, serve_estimator, version
        - SHA256SUMS: per-file integrity hashes

        Option A (4.14.0) format: the npz additionally carries the gk_y tree ensemble
        (``tree_nodes_y_*`` / ``n_trees_y``) and both regressors' additive baselines
        (``baseline_x`` / ``baseline_y``) so :meth:`predict_mean` reconstructs the exact
        boosted prediction after :meth:`load`. ``metadata["version"] == "1.2.0"``.

        Examples
        --------
        Serialize a fitted model to a directory::

            model.save(Path("models/ghost_gk_v1"))
        """
        if (
            self._tree_nodes is None
            or self._tree_nodes_y is None
            or self._baseline_x is None
            or self._baseline_y is None
        ):
            msg = "Model not fitted. Call .fit() first."
            raise RuntimeError(msg)

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # 1. Weights npz — parameters only (spec 2026-07-20 §2.1). The per-sample training
        # arrays (training_gk_x/y, training_leaves) are STRUCTURALLY never persisted: a
        # distributed artifact carries learned parameters, not the training corpus. The
        # density path (predict_density) needs them and so is available only on a locally
        # fit() model, never a loaded one.
        save_dict: dict[str, np.ndarray] = {
            "n_trees": np.array([len(self._tree_nodes)]),
            # Option A: gk_y ensemble + both additive baselines for the boosted reconstruction.
            "n_trees_y": np.array([len(self._tree_nodes_y)]),
            "baseline_x": np.array([self._baseline_x], dtype=np.float64),
            "baseline_y": np.array([self._baseline_y], dtype=np.float64),
        }
        for i, nodes in enumerate(self._tree_nodes):
            save_dict[f"tree_nodes_{i}"] = nodes.view(np.uint8)
            save_dict[f"tree_dtype_{i}"] = np.array([str(nodes.dtype)], dtype="U2000")
        for i, nodes in enumerate(self._tree_nodes_y):
            save_dict[f"tree_nodes_y_{i}"] = nodes.view(np.uint8)
            save_dict[f"tree_dtype_y_{i}"] = np.array([str(nodes.dtype)], dtype="U2000")

        npz_path = path / "rfcde_weights.npz"
        np.savez_compressed(str(npz_path), **save_dict)  # type: ignore[arg-type]

        # 2. Metadata
        import sklearn

        metadata = {
            # feature_set-appropriate (21 for position_only): the recorded names must match the
            # trees actually fitted, not the faithful 26 (mirrors the xShot/xCross save fix).
            "feature_names": self._feature_names(),
            # Per-model grid (TF-60 PR3). `to_metadata_dict()` emits the EXACT current 7-key shape
            # with derived nx/ny, so `default` (DEFAULT_GHOST_GRID) is byte-identical.
            "grid_spec": self.grid_spec.to_metadata_dict(),
            "n_estimators": self._n_estimators,
            "max_depth": self._max_depth,
            "carrier_params": self.carrier_params,
            # Preserve the recorded training-time version across a load->save migration;
            # only stamp the runtime version for a genuinely fresh fit (spec §4).
            "sklearn_version": self._sklearn_version or sklearn.__version__,
            "training_commit": self.training_commit,
            "training_platform": self.training_platform,
            "corpus_provenance": self.corpus_provenance,
            "serve_estimator": SERVED_ESTIMATOR,
            "version": "1.3.0",
            "stores_training_data": False,
            # Coordinate/units template. xS and xCross have recorded these since their first
            # release; ghost did not, so a pitch-dimension change could shift every goal-relative
            # feature with no signal. Added alongside the feature contract (ADR-050).
            "pitch_length": _geo.PITCH_LENGTH,
            "pitch_width": _geo.PITCH_WIDTH,
            "feature_set": self.feature_set,
            "chirality": _chirality_block(self),
            "feature_contract": _feature_contract_block(self.feature_set),
        }
        meta_path = path / "metadata.json"
        with open(meta_path, "w", newline="\n") as f:
            json.dump(metadata, f, indent=2)

        # 3. SHA-256
        sums_path = path / "SHA256SUMS"
        with open(sums_path, "w", newline="\n") as f:
            for fname in ["rfcde_weights.npz", "metadata.json"]:
                raw = (path / fname).read_bytes()
                # Normalize CRLF→LF for text files so hash is platform-independent
                if fname.endswith(".json"):
                    raw = raw.replace(b"\r\n", b"\n")
                h = hashlib.sha256(raw).hexdigest()
                f.write(f"{h}  {fname}\n")

    @classmethod
    def load(cls, path: Path, *, legacy_override: bool = False) -> GhostGkModel:
        """Load from local directory with SHA-256 verification.

        No sklearn or onnxruntime needed — tree traversal uses stored
        node arrays with numpy.

        A behavioral chirality fingerprint is enforced (ADR-037 § 9, TF-19 PR-2): a
        pre-PR-2 artifact with no fingerprint is REFUSED unless ``legacy_override=True``
        (which warns), and an output/probe-frame mismatch raises. See ``_chirality``.

        Examples
        --------
        Load a previously saved model from disk::

            model = GhostGkModel.load(Path("models/ghost_gk_v1"))
        """
        path = Path(path)

        # Verify integrity
        sums_path = path / "SHA256SUMS"
        if not sums_path.exists():
            raise IntegrityError(f"SHA256SUMS not found in {path}")

        with open(sums_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                expected_hash, fname = line.split("  ", 1)
                raw = (path / fname).read_bytes()
                # Normalize CRLF→LF for text files so hash is platform-independent
                if fname.endswith(".json"):
                    raw = raw.replace(b"\r\n", b"\n")
                actual_hash = hashlib.sha256(raw).hexdigest()
                if actual_hash != expected_hash:
                    raise IntegrityError(
                        f"Integrity check failed for {fname}: expected {expected_hash}, got {actual_hash}"
                    )

        # Load metadata
        with open(path / "metadata.json") as f:
            metadata = json.load(f)

        # R3 fail-closed: an explicit, conflicting served-estimator tag must not be
        # silently served with this code's read-out. Absent → default (back-compat).
        recorded_estimator = metadata.get("serve_estimator", SERVED_ESTIMATOR)
        if recorded_estimator != SERVED_ESTIMATOR:
            raise IntegrityError(
                f"Model metadata serve_estimator={recorded_estimator!r} != "
                f"code SERVED_ESTIMATOR={SERVED_ESTIMATOR!r}; refusing to serve a "
                f"mismatched estimator (train/serve skew guard)."
            )

        def _load_ensemble(data, nodes_prefix: str, dtype_prefix: str, count_key: str) -> list[np.ndarray]:
            nodes_list = []
            for i in range(int(data[count_key][0])):
                raw_bytes = np.array(data[f"{nodes_prefix}{i}"])
                # ast.literal_eval safely parses the dtype descriptor (list of tuples)
                dtype = np.dtype(ast.literal_eval(str(data[f"{dtype_prefix}{i}"][0])))
                nodes_list.append(raw_bytes.view(dtype))
            return nodes_list

        # Load npz (use context manager to release file handle on Windows)
        with np.load(path / "rfcde_weights.npz", allow_pickle=False) as data:
            # Fail-closed on pre-Option-A artifacts: predict_mean reconstructs the boosted
            # prediction from the gk_y ensemble + baselines, which old (<=4.12) weights lack.
            # Raise a clear "re-fit required" error rather than a cryptic KeyError downstream.
            if "n_trees_y" not in data.files or "baseline_x" not in data.files:
                msg = (
                    "Ghost-GK artifact predates Option A (4.14.0): it lacks the gk_y tree "
                    "ensemble + baselines that predict_mean reconstructs. Re-fit required "
                    "(scripts/train_ghost_gk.py)."
                )
                raise IntegrityError(msg)

            tree_nodes = _load_ensemble(data, "tree_nodes_", "tree_dtype_", "n_trees")
            tree_nodes_y = _load_ensemble(data, "tree_nodes_y_", "tree_dtype_y_", "n_trees_y")
            baseline_x = float(data["baseline_x"][0])
            baseline_y = float(data["baseline_y"][0])

            # Parameters-only artifacts (v1.3.0+) omit the per-sample arrays; a loaded
            # model then has no density path (predict_density raises). Older artifacts
            # still carry them and load unchanged (spec 2026-07-20 §2.2).
            training_gk_x = np.array(data["training_gk_x"]) if "training_gk_x" in data.files else None
            training_gk_y = np.array(data["training_gk_y"]) if "training_gk_y" in data.files else None
            training_leaves = np.array(data["training_leaves"]) if "training_leaves" in data.files else None

        model = cls(
            n_estimators=metadata.get("n_estimators", 500),
            max_depth=metadata.get("max_depth", 8),
            feature_set=metadata.get("feature_set", "faithful"),
        )
        model._tree_nodes = tree_nodes
        model._tree_nodes_y = tree_nodes_y
        # Rebuild the flat-tree cache (derived state, not serialized) for the numba leaf kernels.
        model._flat_trees = _flatten_trees(tree_nodes)
        model._flat_trees_y = _flatten_trees(tree_nodes_y)
        model._baseline_x = baseline_x
        model._baseline_y = baseline_y
        model._training_gk_x = training_gk_x
        model._training_gk_y = training_gk_y
        model._training_leaves = training_leaves

        # R3 (PR-S81): consume recorded carrier params; old (v1.0.0) artifacts
        # without the field fall back to the library default.
        model.carrier_params = metadata.get("carrier_params", dict(DEFAULT_CARRIER_PARAMS))
        model.training_commit = metadata.get("training_commit")
        model.training_platform = metadata.get("training_platform")
        model._sklearn_version = metadata.get("sklearn_version")
        model.corpus_provenance = metadata.get("corpus_provenance")

        # Restore the per-model grid (TF-60 PR3). Back-compat: a pre-refactor artifact has no
        # `grid_spec` key -> DEFAULT_GHOST_GRID (the old module-constant behaviour). nx/ny are
        # DERIVED, so any recorded nx/ny is ignored.
        gs = metadata.get("grid_spec")
        if gs is None:
            model.grid_spec = DEFAULT_GHOST_GRID
        else:
            model.grid_spec = GhostGridSpec(
                x_min=gs["x_min"],
                x_max=gs["x_max"],
                y_min=gs["y_min"],
                y_max=gs["y_max"],
                resolution=gs["resolution"],
            )

        # Informational provenance only (NOT a correctness guard): inference is
        # sklearn-version-independent — it reads stored npz dtype arrays and imports no
        # sklearn (coupling is fit/extract-time only, spec §3.5). A mismatch flags a
        # re-fit-under-a-new-sklearn for the maintainer's awareness; the parity gate on
        # the fresh fit (Task 12) is the actual guard.
        import sklearn

        recorded_sklearn = metadata.get("sklearn_version")
        if recorded_sklearn is not None and recorded_sklearn != sklearn.__version__:
            warnings.warn(
                f"Ghost-GK artifact fit under sklearn {recorded_sklearn}; runtime is "
                f"{sklearn.__version__}. Inference is sklearn-version-independent (numpy "
                f"reconstruction), so this is informational provenance, not a correctness "
                f"issue. Re-validate parity if re-fitting.",
                stacklevel=2,
            )

        # Coordinate-change guard, mirroring xS: a pitch-dimension mismatch genuinely skews every
        # goal-relative feature -> FAIL CLOSED. Guarded on `rec_len is not None` so pre-ADR-050
        # artifacts (which recorded no dims) are unaffected.
        rec_len = metadata.get("pitch_length")
        rec_wid = metadata.get("pitch_width")
        if rec_len is not None and (rec_len != _geo.PITCH_LENGTH or rec_wid != _geo.PITCH_WIDTH):
            raise IntegrityError(
                f"Pitch-dimension mismatch: model trained on {rec_len}x{rec_wid} m, library is "
                f"{_geo.PITCH_LENGTH}x{_geo.PITCH_WIDTH} m. Goal-relative features would be "
                "skewed; refusing to load (retrain required)."
            )

        from silly_kicks.tracking._chirality import verify_chirality

        verify_chirality(
            _chirality_block(model),
            metadata.get("chirality"),
            legacy_override=legacy_override,
            model_name="GhostGk",
            error_cls=IntegrityError,  # ghost's own type, so load()'s integrity taxonomy is consistent
        )

        from silly_kicks.tracking._feature_contract import verify_feature_contract

        verify_feature_contract(
            _feature_contract_block(model.feature_set),
            metadata.get("feature_contract"),
            legacy_override=legacy_override,
            model_name="GhostGk",
            error_cls=IntegrityError,
        )
        return model

    @classmethod
    def from_variant(cls, variant: GhostGkVariant = "default") -> GhostGkModel:
        """Load a model variant by name.

        ``"default"`` is bundled in the wheel. ``"full"`` is downloaded
        from HuggingFace Hub on first use (requires ``[ghost-gk]`` extra).

        Parameters
        ----------
        variant : "default" | "full"
            ``"default"``: lightweight model (~1.0 MB, 36 k training samples).
            ``"full"``: high-resolution model (~2.4 MB, the full 179-match corpus).

        Both sizes are PARAMETERS-ONLY. The figures here read ~12 MB and ~170 MB until the ghost
        re-fit; those predate the ADR-044 migration that stripped the per-sample density arrays,
        and were wrong by more than an order of magnitude for two releases.

        **Both variants now carry a feature contract (ADR-050) and load clean.** ``"full"`` was
        Hub-hosted and pre-contract, so it used to emit :class:`MissingFeatureContractWarning` and
        raise for any consumer escalating that category; the box-constant re-fit re-uploaded it with
        a contract, which discharged that. The warning still fires for any OTHER artifact lacking a
        contract, and the reading is unchanged: an artifact whose extractor cannot be verified
        should not be served silently.

        Examples
        --------
        Load the bundled default::

            model = GhostGkModel.from_variant("default")

        Load the Hub-hosted full variant (network)::

            model = GhostGkModel.from_variant("full")
        """
        weights_dir = _WEIGHTS_ROOT / variant
        if (weights_dir / "SHA256SUMS").exists():
            return cls.load(weights_dir)
        if variant == "full":
            return cls.from_hub(_HF_REPO_ID)
        msg = f"Bundled Ghost-GK weights not found at {weights_dir}"
        raise FileNotFoundError(msg)

    @classmethod
    def from_hub(cls, repo_id: str = _HF_REPO_ID, *, revision: str | None = None) -> GhostGkModel:
        """Download from HuggingFace Hub and load.

        Requires ``pip install silly-kicks[ghost-gk]``.

        A repository of :data:`silly_kicks._hub_revisions.HUB_REVISIONS` is read at the commit that this release was
        tested with; ``revision`` reads another commit, branch or tag.

        The Hub artifact CARRIES a feature contract (ADR-050) as of the box-constant re-fit, so
        this path no longer emits :class:`MissingFeatureContractWarning` and no longer raises for
        callers escalating that category. It did both for two releases: the hosted artifact
        predated the contract and could not be re-uploaded while the disclosure work was held.
        ``scripts/publish_ghost_gk.py`` is what keeps this true -- it refuses to publish an
        artifact whose ``metadata.json`` has no contract, and asserts the round-tripped model loads
        without the warning.

        Examples
        --------
        Requires network access::

            model = GhostGkModel.from_hub()
        """
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
        except ImportError:
            msg = "Ghost GK full model requires: pip install silly-kicks[ghost-gk]"
            raise ImportError(msg) from None

        from silly_kicks._hub_revisions import revision_for

        local_dir = snapshot_download(repo_id=repo_id, revision=revision_for(repo_id, revision))
        return cls.load(Path(local_dir))


# ---------------------------------------------------------------------------
# Per-frame primitive
# ---------------------------------------------------------------------------


def compute_ghost_gk(
    frames: pd.DataFrame,
    *,
    model: GhostGkModel | GhostGkVariant | None = None,
    home_team_id: int | str,
    actions: pd.DataFrame | None = None,
    carrier: pd.DataFrame | None = None,
    link_frame_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Per-frame ghost-GK primitive (batched).

    Adds ghost_gk_x, ghost_gk_y columns.
    One prediction per (frame, GK team). Results written to GK rows.

    ``ghost_gk_x/y`` are the served boosted-mean position (the exact sklearn HGBR
    prediction via :meth:`GhostGkModel.predict_mean`), in goal-relative coordinates
    (x = distance from the defended goal line), clamped to the physical pitch
    (x in [0, 105], y in [0, 68]; 4.22.1 -- garbage input, e.g. a mis-flagged
    ``is_goalkeeper``, can push the regressor outside its trained domain; a clamp
    emits a warning and only ever fires on such rows). The served position is a pure
    leaf-value tree traversal (no KDE, no per-sample data), so it works on any loaded
    parameters-only artifact. The density-dispersion read-out (``predict_density``)
    was retired from this per-frame surface with the per-sample arrays
    (spec 2026-07-20 §3.1); it survives only on a locally ``fit()`` model.

    Input frames MUST be in LTR-normalized convention (home team attacks
    right in all periods --- standard silly-kicks tracking output).

    Parameters
    ----------
    frames : pd.DataFrame
        Tracking frames (TRACKING_FRAMES_COLUMNS schema, LTR-normalized).
    model : GhostGkModel | "default" | "full" | None
        ``"default"`` / ``None``: bundled lightweight model (~12 MB).
        ``"full"``: high-resolution model (~170 MB, downloaded from HF Hub).
        Or a pre-loaded ``GhostGkModel`` instance.
    home_team_id : int | str
        Home team ID (attacks right -> defends at x=0).
    actions : pd.DataFrame | None
        SPADL actions for score_diff and phase context. If None, both
        default to 0 (backward-compatible with 3.19.0 behaviour).
    carrier : pd.DataFrame | None, default None
        Optional precomputed carrier --- the
        ``["game_id","period_id","frame_id","ball_carrier_team_id"]`` projection of
        ``infer_ball_carrier(frames, **model.carrier_params)`` on the FULL frames.
        When None, computed internally. Supply it to avoid recomputation across
        repeated ghost-GK calls or across families that also resolve possession
        (mirrors ``links``). Must be computed on full frames with the model's
        carrier_params for the byte-identical frame-restriction invariant to hold.
    link_frame_ids : set[int] | None, default None
        When provided, restrict the served predictions to GK samples whose
        ``frame_id`` is in this set. Feature extraction still runs over the FULL
        frames, so the per-period defending-goal mean-x and the cross-period
        one-step velocity state are preserved exactly --- predictions are per-sample
        independent, so the restricted result is byte-identical to the unrestricted
        one for the kept frames. When None, every sample is predicted
        (backward-compatible). See PR-S66 spec sections 2-3.

    Returns
    -------
    pd.DataFrame
        Copy of frames with ghost_gk_x, ghost_gk_y added.

    Examples
    --------
    Add ghost-GK columns to a match's frames::

        from silly_kicks.tracking._ghost_gk import compute_ghost_gk
        result = compute_ghost_gk(frames, home_team_id=1)
    """
    out = frames.copy()
    out["ghost_gk_x"] = np.nan
    out["ghost_gk_y"] = np.nan
    out["ghost_gk_source"] = GHOST_GK_COMPUTED

    try:
        _resolved, meta, _batch_features, positions, _clamped = _serve_positions_core(
            frames,
            model=model,
            home_team_id=home_team_id,
            actions=actions,
            carrier=carrier,
            link_frame_ids=link_frame_ids,
        )
    except _GhostVelocityUnavailableError:
        out["ghost_gk_source"] = GHOST_GK_VELOCITY_UNAVAILABLE
        return out

    if len(positions) == 0:
        return out

    # Build result DataFrame from predictions (single merge, not O(n*m) loop)
    result_df = pd.DataFrame(
        {
            "game_id": meta["game_id"].values,
            "period_id": meta["period_id"].values,
            "frame_id": meta["frame_id"].values,
            "team_id": meta["gk_team_id"].values,
            "ghost_gk_x": positions[:, 0],
            "ghost_gk_y": positions[:, 1],
            "source": meta["source"].values,
        }
    )

    # Merge into GK rows via single join
    gk_mask = _flag(out["is_goalkeeper"]) & ~_flag(out["is_ball"])
    gk_rows_df = out.loc[gk_mask, ["game_id", "period_id", "frame_id", "team_id"]].copy()
    gk_rows_df = gk_rows_df.merge(
        result_df,
        on=["game_id", "period_id", "frame_id", "team_id"],
        how="left",
    )
    out.loc[gk_mask, "ghost_gk_x"] = gk_rows_df["ghost_gk_x"].values
    out.loc[gk_mask, "ghost_gk_y"] = gk_rows_df["ghost_gk_y"].values
    # By position, never by label: frames joined with pd.concat repeat their labels, and a numpy boolean mask in .loc
    # selects by position.
    out.loc[gk_mask.to_numpy(dtype=bool), "ghost_gk_source"] = gk_rows_df["source"].fillna(GHOST_GK_COMPUTED).to_numpy()

    return out


def _serve_positions_core(
    frames: pd.DataFrame,
    *,
    model: GhostGkModel | GhostGkVariant | None,
    home_team_id: int | str,
    actions: pd.DataFrame | None,
    carrier: pd.DataFrame | None,
    link_frame_ids: set[int] | None,
) -> tuple[GhostGkModel, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Shared serve: ``(resolved, meta, batch_features, positions, clamped_mask)``.

    Single-sources model resolution, context callbacks, feature extraction, the 4.12.1
    duplicate-(frame, gk_team) collapse, ``predict_mean`` and the 4.22.1 physical-pitch
    clamp. Returns the goal-relative positions AND the per-row clamp mask captured
    BEFORE ``np.clip`` --- the information ``compute_ghost_gk`` discards.

    The resolved model rides along so the caller can serve positions without
    re-resolving. ``batch_features`` is also returned for callers that need the
    extracted feature set (historically the retired ``predict_density`` pass); the
    positions themselves come from ``predict_mean(batch_features)`` inside this core.
    """
    # Velocity contract. This is the SHARED serving seam -- add_ghost_gk, compute_ghost_gk and
    # serve_ghost_gk_positions all funnel through here -- so a guard placed at any ONE of them
    # would leave the other two fabricating. The 4.22.1 physical-pitch clamp lives here for the
    # same reason: policy at the edge, and this function IS the edge.
    #
    # The model is an HGBR: absent velocity features are NOT zero-filled, they are routed down
    # each split's LEARNED missing-value direction, fitted where NaN meant an occasional dropped
    # measurement. On a freeze-frame 5 of 26 features are absent on 100% of rows, so the output is
    # a plausible coordinate with no basis. So on a declared-unavailable freeze frame, serve the
    # POSITION-ONLY ghost variant (auto-selected below) instead -- it drops the 5 velocity features;
    # only if that variant is not bundled do we refuse (raise the degrade signal).
    #
    # MIXED availability -> caller error (would fabricate on the marked rows, M3).
    if _velocity_availability_is_mixed(frames):
        raise ValueError(
            "compute_ghost_gk: mixed velocity-availability -- some rows declare speed_source "
            "unavailable and some do not. Pass a single-availability frame set."
        )
    # UNDECLARED missing vx/vy (NOT the declared freeze-frame shape): forgot derive_velocities().
    if not _velocity_unavailable_by_design(frames) and ("vx" not in frames.columns or "vy" not in frames.columns):
        raise ValueError(
            "compute_ghost_gk requires vx/vy on frames (call derive_velocities() first), or "
            "declare speed_source unavailable. See the velocity-availability contract."
        )

    # Layer B: override/env -> "custom"; declared-unavailable -> position_only ghost (or None if
    # unbundled); else default. A None resolution raises the degrade signal, so the entry points still
    # emit the honest velocity-unavailable degrade (ghost_gk_source / zero rows) they did before.
    resolved, _variant = _resolve_ghost_model_for_frames(frames, model)
    if resolved is None:
        raise _GhostVelocityUnavailableError

    # Build context callbacks from actions
    score_fn = _build_score_lookup(actions, home_team_id) if actions is not None else None
    phase_fn = _build_phase_lookup(actions) if actions is not None else None

    # PR-S81 serve-carrier consistency: compute the carrier on FULL frames with the
    # model's recorded carrier_params (R3) so team_in_possession matches training. The
    # carrier lookup in _extract_one_frame is per-(game,period,frame) independent, so
    # restricting extraction to link_frame_ids stays byte-identical for kept frames
    # (mirrors xS _xshot_occurrence.py). A caller may supply a precomputed `carrier`
    # (computed on full frames with this model's carrier_params) to skip the internal
    # inference (N5 cache convention; mirrors `links`).
    if carrier is None:
        carrier_raw = infer_ball_carrier(frames, **resolved.carrier_params)
        carrier = carrier_raw[["game_id", "period_id", "frame_id", "ball_carrier_team_id"]]

    # PR-S66 §5: restrict the heavy feature extraction to the action-linked frames.
    # _extract_all_ghost_gk_features still walks every frame to maintain the
    # cross-period one-step velocity state and computes the per-period defending-goal
    # mean-x over the full frames, so the linked-frame features --- and the per-sample
    # predict_mean, which has zero cross-sample coupling --- are byte-identical to the
    # unrestricted compute. See TestExtractionRestriction.
    batch_features, meta = _extract_all_ghost_gk_features(
        frames,
        home_team_id=home_team_id,
        carrier=carrier,
        score_at_time=score_fn,
        phase_at_time=phase_fn,
        link_frame_ids=link_frame_ids,
        feature_set=resolved.feature_set,
    )

    if len(batch_features) == 0:
        return resolved, meta, batch_features, np.empty((0, 2), dtype=float), np.empty(0, dtype=bool)

    # Collapse duplicate (frame, gk_team) inference samples (4.12.1 fix). Two same-team
    # is_goalkeeper rows in one frame (a rostered backup keeper carried on-pitch
    # alongside the starter, or a GK-substitution overlap frame) make
    # _extract_all_ghost_gk_features emit one sample per GK row, all keyed on
    # (game, period, frame, gk_team_id). The features are byte-identical per
    # (frame, gk_team) — only the per-GK-row label differs, and labels are unused
    # here — so collapsing to one sample keeps the prediction single-pass AND keeps the
    # downstream left-merge 1:1 with the GK rows (duplicate result_df keys would
    # inflate the merge and length-mismatch the positional assignment below). The
    # training builder keeps per-GK-row samples (distinct labels) untouched.
    _key_cols = ["game_id", "period_id", "frame_id", "gk_team_id"]
    _keep = ~meta.duplicated(subset=_key_cols, keep="first")
    if not _keep.all():
        keep_mask = _keep.to_numpy()
        meta = meta[keep_mask].reset_index(drop=True)
        batch_features = batch_features[keep_mask].reset_index(drop=True)

    # Batch predict: position = served boosted mean (cheap leaf-value traversal). An incomplete sample is NaN, never
    # the booster's learned missing branch (ADR-143 point 7); NaN compares False, so the clamp below never marks it.
    # So is a sample whose score or phase is not known.
    positions = resolved.predict_mean(batch_features)
    unknown = batch_features[["score_diff", "phase"]].isna().any(axis=1)
    meta["source"] = np.select(
        [meta["incomplete"].to_numpy(dtype=bool), unknown.to_numpy()],
        [GHOST_GK_INCOMPLETE_FRAME, GHOST_GK_CONTEXT_UNKNOWN],
        GHOST_GK_COMPUTED,
    )
    positions[meta["source"].ne(GHOST_GK_COMPUTED).to_numpy()] = np.nan

    # 4.22.1 (lakehouse report 2026-06-11 item 2): clamp the served position to the
    # PHYSICAL pitch in goal-relative coords (x = distance from the defended goal
    # line). Garbage input (e.g. a mis-flagged is_goalkeeper upstream) can wrong-foot
    # the per-period goal-side flip and push the boosted regressor far outside its
    # trained label domain -- a keeper served behind the goal line is never physically
    # meaningful. Physical bounds, NOT the trained grid domain: healthy extrapolation
    # slightly past GRID_X_MAX (a sweeper rush) must stay byte-unchanged. The clamp
    # lives at this serving seam so GhostGkModel.predict_mean keeps its exact-boosted
    # parity contract (ADR-016).
    _lo = np.array([0.0, 0.0])
    _hi = np.array([_FIELD_LENGTH, _FIELD_WIDTH])
    # Captured BEFORE np.clip -- after clipping the per-row information is
    # unrecoverable, and the probe contract requires a non-null per-row boolean.
    clamped = np.asarray(((positions < _lo) | (positions > _hi)).any(axis=1), dtype=bool)
    if bool(clamped.any()):
        # P7: stacklevel is 3, NOT the original 2. The warning has moved one frame deeper
        # (user -> compute_ghost_gk -> _serve_positions_core -> warn), so stacklevel=2
        # would now point at library internals instead of the caller. 3 is correct for
        # BOTH public entry points, since serve_ghost_gk_positions sits at the same depth.
        # P8: category added while re-homing. The message is UNCHANGED (Chesterton), but
        # the warning is now emitted from a SECOND public entry point, and a consumer
        # wanting to silence the batch-clamp notice should not have to silence every
        # UserWarning from tracking.
        warnings.warn(
            "ghost-GK: one or more served positions fell outside the physical pitch and "
            "were clamped; suspect upstream tracking quality (e.g. a mis-flagged "
            "is_goalkeeper).",
            GhostClampWarning,
            stacklevel=3,
        )
        positions = np.clip(positions, _lo, _hi)
    return resolved, meta, batch_features, positions, clamped


def serve_ghost_gk_positions(
    frames: pd.DataFrame,
    *,
    model: GhostGkModel | GhostGkVariant | None = None,
    home_team_id: int | str,
    actions: pd.DataFrame | None = None,
    carrier: pd.DataFrame | None = None,
    link_frame_ids: set[int] | None = None,
    goal_map: GoalMap | None = None,
) -> pd.DataFrame:
    """Serve ghost-GK positions ONLY, with per-row clamp / out-of-training-box provenance.

    Positions-only sibling of :func:`compute_ghost_gk`: it skips the KDE density pass
    (the entire cost driver) and, unlike ``compute_ghost_gk``, returns the per-row
    ``ghost_clamped`` mask instead of collapsing it into one batch warning. Coordinates
    are GOAL-RELATIVE (``x`` = distance from the defended goal line) --- the caller does
    the write-back to frame coordinates.

    ``ghost_out_of_box`` marks positions beyond the ghost's trained label hull
    (``GRID_X_MAX`` = 30 m) and is evaluated on goal-relative ``x`` BEFORE any flip.

    The goal-relative contract above is prose; the gate that enforces it is
    ``tests/gkdv/test_engine.py::test_out_of_box_flag_keys_on_GOAL_RELATIVE_x_and_survives_writeback``.

    Parameters
    ----------
    frames : pd.DataFrame
        LTR-normalized tracking frames (see :func:`compute_ghost_gk`).
    model, home_team_id, actions, carrier, link_frame_ids
        As :func:`compute_ghost_gk`.
    goal_map : GoalMap, optional
        Precomputed :func:`resolve_defended_goals` output used ONLY for the goal-relative ->
        frame-coordinate flip (``ghost_x`` is mirrored iff the defended goal is at high x). Inject
        the whole-unit map when scoring frame windows so the flip does not drift with a per-window
        mean-GK-x estimate; when omitted it is resolved here from ``frames`` (byte-identical for a
        caller that passes the whole unit).

    Returns
    -------
    pd.DataFrame
        One row per ``(game_id, period_id, frame_id, gk_team_id)`` with ``ghost_gr_x``,
        ``ghost_gr_y``, ``ghost_clamped``, ``ghost_out_of_box``.

    Examples
    --------
    >>> out = serve_ghost_gk_positions(frames, home_team_id=1)  # doctest: +SKIP
    >>> bool(out["ghost_clamped"].notna().all())  # doctest: +SKIP
    True
    """
    try:
        _resolved, meta, _batch_features, positions, clamped = _serve_positions_core(
            frames,
            model=model,
            home_team_id=home_team_id,
            actions=actions,
            carrier=carrier,
            link_frame_ids=link_frame_ids,
        )
    except _GhostVelocityUnavailableError:
        # NO rows, not NaN rows: gkdv RAISES on a non-finite ghost on a SCORED frame, so NaN here
        # would break TF-19 rather than degrade it. Returning nothing routes into its existing
        # counted-drop path instead.
        #
        # Reuse the len(positions) == 0 branch below rather than building a second empty frame --
        # its join-key dtypes are DERIVED FROM THE INPUT for a measured reason (see that branch).
        # Only `positions` is read by it; meta/clamped are set for shape consistency and are inert.
        meta = frames.iloc[:0]
        positions = np.empty((0, 2), dtype=float)
        clamped = np.zeros(0, dtype=bool)

    if len(positions) == 0:
        # The empty frame's join-key dtypes MUST match the populated path's, or a
        # pd.concat across a per-match loop where one match has no detected GK silently
        # degrades period_id/frame_id from int64 to object -- and the caller joins on
        # exactly these columns (ADR-019 class defect).
        #
        # The four join keys are therefore DERIVED FROM THE INPUT, not hard-coded: they
        # are not fixed by any schema. `game_id`/`team_id` are int64 for a native provider
        # and object for the kloppy-family ones, so a hard-coded pair is only ever right
        # for the provider it was written against. It was measured wrong on both:
        # `game_id` was pinned object while the populated path yields pandas 3's `str`,
        # and `gk_team_id` was pinned float64 for every provider whose team ids are not.
        #
        # The derivation goes through ONE REAL VALUE rather than a zero-row column slice,
        # because the populated path builds from python scalars (`pd.DataFrame(meta_rows)`)
        # and that INFERENCE is not always the source column's own dtype: pandas 3 infers
        # `str` from an object-dtype string column. Round-tripping a single non-null value
        # through the same construction reproduces the populated dtype by definition; a
        # slice would silently re-introduce the very mismatch this branch exists to avoid.
        def _empty_join_key(column: str, fallback: str) -> pd.Series:
            if column not in frames.columns:
                return pd.Series(dtype=fallback)
            observed = frames[column].dropna()
            if observed.empty:
                # Nothing to infer from -- the column slice is the closest available truth.
                return frames[column].iloc[:0].reset_index(drop=True)
            return pd.DataFrame([{column: observed.iloc[0]}])[column].iloc[:0].reset_index(drop=True)

        return pd.DataFrame(
            {
                "game_id": _empty_join_key("game_id", "object"),
                "period_id": _empty_join_key("period_id", "int64"),
                "frame_id": _empty_join_key("frame_id", "int64"),
                # The GK's team id comes off the frames' `team_id` column in the
                # populated path (`meta["gk_team_id"]` is filled from `gk_row["team_id"]`).
                "gk_team_id": _empty_join_key("team_id", "float64"),
                "ghost_gr_x": pd.Series(dtype=float),
                "ghost_gr_y": pd.Series(dtype=float),
                "ghost_x": pd.Series(dtype=float),
                "ghost_y": pd.Series(dtype=float),
                "ghost_clamped": pd.Series(dtype=bool),
                "ghost_out_of_box": pd.Series(dtype=bool),
            }
        )
    # Frame coordinates from the model's OWN goal-relative inverse (ADR-089 both axes), so no
    # consumer re-derives orientation (spec 4). The defended-goal end per (game, period, gk_team)
    # comes from the SAME resolve_defended_goals seam the extractor's target labels used; flip iff
    # the defended goal is at high x. np.where is the vectorized _to_gr_x/_to_gr_y (a per-row flip
    # cannot use the scalar-flip helper); test_serve_emits_frame_coords_matching_the_inverse pins the
    # equivalence. A row whose end is unresolvable (served but guess-only miss) -> NaN, never a guess.
    _gr_x = positions[:, 0]
    _gr_y = positions[:, 1]
    _goal_map = goal_map if goal_map is not None else resolve_defended_goals(frames)
    _defended = np.array(
        [
            (np.nan if (_e := _goal_map.get(g, p, t, allow_guess=True)) is None else float(_e))
            for g, p, t in zip(
                meta["game_id"].to_numpy(),
                meta["period_id"].to_numpy(),
                meta["gk_team_id"].to_numpy(),
                strict=True,
            )
        ],
        dtype=float,
    )
    _flip = _defended > 50.0
    _ghost_x = np.where(np.isnan(_defended), np.nan, np.where(_flip, _FIELD_LENGTH - _gr_x, _gr_x))
    _ghost_y = np.where(np.isnan(_defended), np.nan, np.where(_flip, _FIELD_WIDTH - _gr_y, _gr_y))
    return pd.DataFrame(
        {
            "game_id": meta["game_id"].to_numpy(),
            "period_id": meta["period_id"].to_numpy(),
            "frame_id": meta["frame_id"].to_numpy(),
            "gk_team_id": meta["gk_team_id"].to_numpy(),
            "ghost_gr_x": _gr_x,
            "ghost_gr_y": _gr_y,
            "ghost_x": _ghost_x,
            "ghost_y": _ghost_y,
            "ghost_clamped": clamped.astype(bool),
            # Variant-relative ceiling (TF-60 PR3): the sweeper variant's trained hull is 52.5 m, so
            # a 40 m sweeper is IN-box for it while out-of-box for `default` (30 m). `_resolved` is
            # the model _serve_positions_core resolved and returned.
            "ghost_out_of_box": (positions[:, 0] > _resolved.grid_spec.x_max),
        }
    )
