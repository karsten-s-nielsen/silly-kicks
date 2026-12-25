"""``add_*`` input-purity gate (ADR-033).

Every public ``add_*`` enrichment must be PURE: it must not mutate any
caller-supplied DataFrame / Series / ndarray, and — since every ``add_*`` adds
columns — it must return a NEW object (never the caller's input). This closes
the in-place-mutation class motivated by ``add_gk_distribution_metrics`` (which,
when ``gk_role`` was already present, assigned its four columns straight onto
the caller's frame).

Design (ADR-033):

* **Auto-enumerating + single-source.** One canonical ``PURITY_ENTRIES``
  registry keyed by ``"<package>:<add_name>"``; the parametrization, the
  per-package registered subsets, ``_resolve_fn``, and the heuristic's
  variant-count all derive from it. A new ``add_*`` that isn't registered — or
  that mutates — fails CI (two meta-assertions pin the surface to ``__all__``).
* **Build inputs ONCE and hold the reference.** The liveness gate's ``_std``
  rebuilds the input and caches ``_frames`` (so the object the function gets is
  not the one the test holds) — unusable for a mutation check. Here every
  ``build_inputs`` returns the exact objects passed to ``invoke``, and the
  harness snapshots THOSE references.
* **Per-function variants.** A helper that branches on column presence (e.g.
  ``if "gk_role" not in actions.columns``) gets one variant per branch — the
  gate otherwise only closes the default path. A best-effort AST heuristic
  nudges toward this; the real backstop is the contributor contract (AGENTS.md).

See ADR-033 + ``docs/superpowers/specs/2026-06-16-add-star-purity-gate-design.md``.
"""

from __future__ import annotations

import ast
import importlib
import inspect

import numpy as np
import pandas as pd
import pytest

import silly_kicks.spadl as sp
from silly_kicks.atomic import spadl as asp
from silly_kicks.bridge import on_pitch_view, to_estimated_corner_kicks
from silly_kicks.corners import add_corner_gk, add_corner_windows
from silly_kicks.tracking import features as F
from silly_kicks.xg import add_xg

# The tracking and atomic tracking entries come from the catalogue (tests/tracking/_add_star_catalogue.py),
# whose builders return NEW objects at each call: a cached object passed to a mutating helper would poison
# the shared cache (cross-test contamination + a nondeterministic purity result).
from tests.corners.test_keeper import corner_table, keeper_frames
from tests.invariants.glossary_discovery import exported_add_stars
from tests.tracking._add_star_catalogue import _atomic_actions, make_actions, make_frames, purity_entries
from tests.xg.test_xg import KEEPER, fitted_model, made_actions, made_frame

# ADR-041 opt-out: auto-enumerating gate -- it sweeps EVERY registered aggregator on defaults, so the OBSO
# family's synthetic-EPV notice is expected here and unrelated to what this gate asserts.
pytestmark = pytest.mark.filterwarnings("ignore::silly_kicks.tracking.SyntheticEPVWarning")


# ---------------------------------------------------------------------------
# The purity assertion
# ---------------------------------------------------------------------------
def _assert_pure(name, variant, inputs, invoke):
    # Split by type so each .equals() call is type-narrowed (DataFrame.equals wants a DataFrame, etc.).
    df_snaps = [(x, x.copy(deep=True)) for x in inputs if isinstance(x, pd.DataFrame)]
    sr_snaps = [(x, x.copy(deep=True)) for x in inputs if isinstance(x, pd.Series)]
    arr_snaps = [(x, x.copy()) for x in inputs if isinstance(x, np.ndarray)]
    out = invoke(inputs)
    for orig, snap in df_snaps:
        assert snap.equals(orig), f"{name}[{variant}] MUTATED a caller DataFrame in place"
    for orig, snap in sr_snaps:
        assert snap.equals(orig), f"{name}[{variant}] MUTATED a caller Series in place"
    for orig, snap in arr_snaps:
        # equal_nan requires an inexact dtype; int/object ndarrays raise -> guard it.
        eq = (
            np.array_equal(snap, orig, equal_nan=True)
            if np.issubdtype(orig.dtype, np.inexact)
            else np.array_equal(snap, orig)
        )
        assert eq, f"{name}[{variant}] MUTATED a caller ndarray in place"
    for x in inputs:
        assert out is not x, f"{name}[{variant}] returned the SAME object as an input (must return a copy)"


# ---------------------------------------------------------------------------
# Fresh, OWNED input builders
# ---------------------------------------------------------------------------


def _spadl_actions(*, with_gk_role):
    """Standard SPADL actions; optionally carrying a pre-computed ``gk_role`` column."""
    df = make_actions()
    if with_gk_role:
        # Use REAL category members ("none" is not one -> would coerce to NaN).
        roles = (["distribution", "shot_stopping"] + ["distribution"] * 10)[: len(df)]
        df["gk_role"] = pd.Categorical(roles, categories=list(sp.utils._GK_ROLE_CATEGORIES))
    return df


def _defending_gk_map():
    """A resolved keeper map covering the make_actions/make_frames teams (home 5, opponent 6)."""
    from silly_kicks.id_compat import canonical_id
    from silly_kicks.keeper_identity import KeeperIdentity

    return {
        (canonical_id(1), 1, canonical_id(5)): KeeperIdentity(gk_id=901, source="roster", conflict=False),
        (canonical_id(1), 1, canonical_id(6)): KeeperIdentity(gk_id=902, source="roster", conflict=False),
    }


def _defending_gk_inputs():
    """`add_defending_gk_player_id(actions, keeper_map)` inputs. Actions carry no pre-populated
    `defending_gk_player_id` so the helper STAMPS a new column; the keeper_map dict is the second
    input (not a DataFrame/Series/ndarray, so it is not snapshotted, but the `out is not input` check
    still applies to it)."""
    return [make_actions().drop(columns=["defending_gk_player_id"]), _defending_gk_map()]


def _defending_gk_invoke(inputs):
    from silly_kicks.keeper_identity import add_defending_gk_player_id

    return add_defending_gk_player_id(inputs[0], inputs[1])


def _view_inputs(provider):
    """New frames of a typed match and its tables: the inputs of ``on_pitch_view(frames, tables)``."""
    from silly_kicks.bridge import to_frames
    from tests._typed_matches import tables, typed_match_with_false_mark

    typed = tables(provider) if provider == "statsbomb" else typed_match_with_false_mark(provider)
    return [to_frames(typed), typed]


def _estimate_inputs():
    """The tables of a made match and its frames, with a rest at the flag that only the estimated ball shows."""
    from tests.spadl.test_restart_kicks import _GAP, _frames, _tables

    return [_tables(_GAP), _frames({(150, 180): (104.6, 0.4)}, undetected=range(150, 181))]


# ---------------------------------------------------------------------------
# The ONE canonical registry. Key = "<package>:<add_name>".
# Variant = (variant_name, build_inputs: () -> list, invoke: (inputs) -> result_df).
# ---------------------------------------------------------------------------
def _one(build, invoke):
    return [("default", build, invoke)]


PURITY_ENTRIES: dict[str, list[tuple]] = {
    # ---- spadl --------------------------------------------------------------
    # add_game_state branches on input FORMAT (`type_name`/`result_name` vs `type_id`/`result_id`); both
    # branches must return a copy -> a variant per input shape (also clears the AST heuristic's flag).
    "spadl:add_game_state": [
        ("with_names", lambda: [make_actions()], lambda i: sp.add_game_state(i[0])),
        (
            "ids_only",
            lambda: [make_actions().drop(columns=["type_name", "result_name", "bodypart_name"])],
            lambda i: sp.add_game_state(i[0]),
        ),
    ],
    "spadl:add_gk_role": _one(lambda: [make_actions()], lambda i: sp.add_gk_role(i[0])),
    "spadl:add_names": _one(lambda: [make_actions()], lambda i: sp.add_names(i[0])),
    "spadl:add_possessions": _one(lambda: [make_actions()], lambda i: sp.add_possessions(i[0])),
    "spadl:add_pre_shot_gk_context": _one(
        lambda: [make_actions(), make_frames()],
        lambda i: sp.add_pre_shot_gk_context(i[0], frames=i[1]),
    ),
    "spadl:add_restart_coordinates": [
        (
            "with_time_seconds",
            lambda: [make_actions(), make_frames()],
            lambda i: sp.add_restart_coordinates(i[0], frames=i[1]),
        ),
        (
            # Exercises the `time_seconds`-absent sort-key fallback branch (ADR-065 §3d) for purity.
            "without_time_seconds",
            lambda: [make_actions().drop(columns=["time_seconds"])],
            lambda i: sp.add_restart_coordinates(i[0]),
        ),
    ],
    "spadl:add_gk_distribution_metrics": [
        (
            "gk_role_present",
            lambda: [_spadl_actions(with_gk_role=True)],
            lambda i: sp.add_gk_distribution_metrics(i[0]),
        ),
        (
            "gk_role_absent",
            lambda: [_spadl_actions(with_gk_role=False)],
            lambda i: sp.add_gk_distribution_metrics(i[0]),
        ),
    ],
    # ---- atomic.spadl -------------------------------------------------------
    "atomic.spadl:add_gk_role": _one(lambda: [_atomic_actions(with_gk_role=False)], lambda i: asp.add_gk_role(i[0])),
    "atomic.spadl:add_names": _one(lambda: [_atomic_actions(with_gk_role=False)], lambda i: asp.add_names(i[0])),
    "atomic.spadl:add_possessions": _one(
        lambda: [_atomic_actions(with_gk_role=False)], lambda i: asp.add_possessions(i[0])
    ),
    "atomic.spadl:add_pre_shot_gk_context": _one(
        lambda: [_atomic_actions(with_gk_role=False)], lambda i: asp.add_pre_shot_gk_context(i[0])
    ),
    "atomic.spadl:add_gk_distribution_metrics": [
        (
            "gk_role_present",
            lambda: [_atomic_actions(with_gk_role=True)],
            lambda i: asp.add_gk_distribution_metrics(i[0]),
        ),
        (
            "gk_role_absent",
            lambda: [_atomic_actions(with_gk_role=False)],
            lambda i: asp.add_gk_distribution_metrics(i[0]),
        ),
    ],
    # ---- tracking -----------------------------------------------------------
    "keeper_identity:add_defending_gk_player_id": _one(_defending_gk_inputs, _defending_gk_invoke),
    # ---- bridge -------------------------------------------------------------
    # on_pitch_view is no add_*: it drops the rows that the typed mark puts off the pitch, and it must return a new
    # frame and change neither input all the same. One variant per branch: a match with a false mark, and tables
    # whose tracking table has no row (StatsBomb 360).
    "bridge:on_pitch_view": [
        ("with_marks", lambda: _view_inputs("gradientsports"), lambda i: on_pitch_view(i[0], i[1])),
        ("no_tracking_rows", lambda: _view_inputs("statsbomb"), lambda i: on_pitch_view(i[0], i[1])),
    ],
    # It assigns columns to the frames that it is given, for a second search on each ball row.
    "bridge:to_estimated_corner_kicks": _one(_estimate_inputs, lambda i: to_estimated_corner_kicks(i[0], i[1])),
    "xg:add_xg": [
        ("place", lambda: [made_actions({})], lambda i: add_xg(i[0], model=fitted_model("place"))),
        (
            "players",
            lambda: [made_actions({}), made_frame(KEEPER)],
            lambda i: add_xg(i[0], i[1], model=fitted_model("players")),
        ),
    ],
    # TF-46 corners: add_corner_windows(corners, frames, contacts). Two variants -- the TF-79
    # contact-resolved branch and the no-contact fallback branch (conditional VALUES, not columns).
    "corners:add_corner_gk": [
        ("detected_and_hidden", lambda: [corner_table(), keeper_frames()], lambda i: add_corner_gk(i[0], i[1])),
        (
            "one_picture",
            lambda: [
                corner_table().assign(original_event_id="corner"),
                keeper_frames().query("frame_id == 100").assign(source_provider="snapshot", original_event_id="corner"),
            ],
            lambda i: add_corner_gk(i[0], i[1]),
        ),
    ],
    "corners:add_corner_windows": [
        (
            "contact_resolved",
            lambda: [
                pd.DataFrame(
                    {
                        "game_id": ["g1"],
                        "corner_id": [0],
                        "period_id": [1],
                        "t_kick": [100.0],
                        "attacking_team_id": ["tA"],
                        "corner_side": pd.Series(["left"], dtype="category"),
                        "kick_x": [104.5],
                        "kick_y": [1.0],
                        "corner_kind": pd.Series(["direct"], dtype="category"),
                        "corner_source": pd.Series(["spadl_corner"], dtype="category"),
                    }
                ),
                pd.DataFrame(
                    {
                        "frame_id": [5],
                        "period_id": [1],
                        "time_seconds": [100.5],
                        "player_id": ["pW"],
                        "team_id": ["tW"],
                    }
                ),
                pd.DataFrame(
                    {
                        "period_id": [1],
                        "frame_id": [5],
                        "time_seconds": [100.5],
                        "player_id": ["pW"],
                        "contact_source": pd.Series(["velocity_break"], dtype="object"),
                    }
                ),
            ],
            lambda i: add_corner_windows(i[0], i[1], i[2]),
        ),
        (
            "no_contact",
            lambda: [
                pd.DataFrame(
                    {
                        "game_id": ["g1"],
                        "corner_id": [0],
                        "period_id": [1],
                        "t_kick": [100.0],
                        "attacking_team_id": ["tA"],
                        "corner_side": pd.Series(["left"], dtype="category"),
                        "kick_x": [104.5],
                        "kick_y": [1.0],
                        "corner_kind": pd.Series(["direct"], dtype="category"),
                        "corner_source": pd.Series(["spadl_corner"], dtype="category"),
                    }
                ),
                pd.DataFrame(
                    {
                        "frame_id": [5],
                        "period_id": [1],
                        "time_seconds": [100.5],
                        "player_id": ["pW"],
                        "team_id": ["tW"],
                    }
                ),
                pd.DataFrame(
                    {
                        "period_id": pd.Series([], dtype="int64"),
                        "frame_id": pd.Series([], dtype="int64"),
                        "time_seconds": pd.Series([], dtype="float64"),
                        "player_id": pd.Series([], dtype="object"),
                        "contact_source": pd.Series([], dtype="object"),
                    }
                ),
            ],
            lambda i: add_corner_windows(i[0], i[1], i[2]),
        ),
    ],
    # tracking + atomic.tracking: computed from the catalogue
    **purity_entries(),
}

REGISTERED_NAMES = set(PURITY_ENTRIES)

_PKG_MOD = {
    "spadl": "silly_kicks.spadl",
    "atomic.spadl": "silly_kicks.atomic.spadl",
    "tracking": "silly_kicks.tracking",
    "atomic.tracking": "silly_kicks.atomic.tracking",
    # The keeper-identity resolver was promoted to this public top-level module (breaking move, no
    # shim): `add_defending_gk_player_id` lives here, NOT in `tracking`, so its purity coverage is
    # re-homed to a `keeper_identity:` prefix rather than dropped.
    "keeper_identity": "silly_kicks.keeper_identity",
    # TF-46: corners is a tracking-CONSUMING compute family (not in tracking.__all__); its one public
    # add_* (add_corner_windows) is purity-gated here under its own prefix.
    "corners": "silly_kicks.corners",
    "xg": "silly_kicks.xg",
    # The seam of the bridge: a public function that is no add_* and that must be pure all the same.
    "bridge": "silly_kicks.bridge",
}


def _registered_for(prefix: str) -> set[str]:
    return {k.split(":", 1)[1] for k in PURITY_ENTRIES if k.split(":", 1)[0] == prefix}


SPADL_REGISTERED = _registered_for("spadl")
ATOMIC_SPADL_REGISTERED = _registered_for("atomic.spadl")
TRACKING_REGISTERED = _registered_for("tracking")
ATOMIC_TRACKING_REGISTERED = _registered_for("atomic.tracking")
KEEPER_IDENTITY_REGISTERED = _registered_for("keeper_identity")
CORNERS_REGISTERED = _registered_for("corners")


def _exported_add_surface(prefix: str) -> set[str]:
    """The public ``add_*`` surface for a package prefix: its ``__all__`` UNION its ``.features``
    submodule's ``__all__`` (atomic.tracking exports ``add_sync_score`` at the package level but its 15
    feature mirrors only via ``atomic.tracking.features.__all__``)."""
    pkg = importlib.import_module(_PKG_MOD[prefix])
    names = {n for n in getattr(pkg, "__all__", ()) if n.startswith("add_")}
    feat = getattr(pkg, "features", None)
    if feat is not None:
        names |= {n for n in getattr(feat, "__all__", ()) if n.startswith("add_")}
    return names


def _resolve_fn(qkey: str):
    """Resolve a registered add_* by NAME via getattr on its package, falling back to the package's
    ``.features`` submodule (the atomic.tracking mirrors live there, not at the package level). The
    registry's ``invoke`` is an OPAQUE closure, NOT the bound fn, so it can't yield the source."""
    prefix, name = qkey.split(":", 1)
    pkg = importlib.import_module(_PKG_MOD[prefix])
    fn = getattr(pkg, name, None)
    if fn is None:
        feat = getattr(pkg, "features", None)
        fn = getattr(feat, name, None) if feat is not None else None
    assert fn is not None, f"{qkey} registered but not resolvable on {_PKG_MOD[prefix]} or its .features"
    return fn


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("qkey,variant_name", [(q, v[0]) for q, vs in PURITY_ENTRIES.items() for v in vs])
def test_add_star_does_not_mutate_input(qkey, variant_name):
    variant = next(v for v in PURITY_ENTRIES[qkey] if v[0] == variant_name)
    _vname, build_inputs, invoke = variant
    _assert_pure(qkey, variant_name, build_inputs(), invoke)


# ---------------------------------------------------------------------------
# Meta-assertions: pin the gate surface to the public __all__ (review #1).
# ---------------------------------------------------------------------------
def _defined_add_defs(submodule) -> set[str]:
    return {
        n
        for n, o in inspect.getmembers(submodule, inspect.isfunction)
        if n.startswith("add_") and o.__module__ == submodule.__name__ and not n.startswith("_")
    }


def test_meta_registration_complete_per_package():
    """Per package: the purity-gate's registered add_* subset == the package's public add_* surface
    (``__all__`` UNION ``.features.__all__``). Mirrors the proven liveness pattern
    (test_aggregator_column_liveness.py::test_meta_surface_complete) but over the full export surface,
    so the 15 atomic.tracking.features mirrors are required to be wired."""
    for prefix, registered_subset in (
        ("spadl", SPADL_REGISTERED),
        ("atomic.spadl", ATOMIC_SPADL_REGISTERED),
        ("tracking", TRACKING_REGISTERED),
        ("atomic.tracking", ATOMIC_TRACKING_REGISTERED),
        ("keeper_identity", KEEPER_IDENTITY_REGISTERED),
        ("corners", CORNERS_REGISTERED),
        ("xg", _registered_for("xg")),
    ):
        exported = _exported_add_surface(prefix)
        assert exported == registered_subset, (
            f"{prefix}: purity-gate surface != public add_* exports "
            f"(unwired: {exported - registered_subset}, stale: {registered_subset - exported})"
        )


def test_meta_every_exported_add_star_is_registered():
    """Also in a package that ``_PKG_MOD`` does not name yet."""
    registered = {inspect.unwrap(_resolve_fn(key)) for key in PURITY_ENTRIES}
    missing = sorted(name for fn, name in exported_add_stars().items() if fn not in registered)
    assert not missing, f"public add_* with no purity entry: {missing}"


def test_meta_all_public_add_defs_are_exported():
    """Every public ``def add_*`` in the DEFINING submodules is exported by its owning package's public
    surface (``__all__`` UNION ``.features.__all__``) -- catches a public def added but forgotten from
    the export surface. ``o.__module__ == submodule.__name__`` is the valid discovery filter only inside
    the defining submodule (not at the re-export package)."""
    import silly_kicks.atomic.spadl.utils
    import silly_kicks.atomic.tracking.features
    import silly_kicks.keeper_identity
    import silly_kicks.spadl.utils
    import silly_kicks.tracking.features

    for submod, prefix in (
        (silly_kicks.spadl.utils, "spadl"),
        (silly_kicks.tracking.features, "tracking"),
        (silly_kicks.atomic.spadl.utils, "atomic.spadl"),
        (silly_kicks.atomic.tracking.features, "atomic.tracking"),
        (silly_kicks.keeper_identity, "keeper_identity"),
    ):
        missing = _defined_add_defs(submod) - _exported_add_surface(prefix)
        assert not missing, f"{submod.__name__}: public add_* defs missing from {prefix} export surface: {missing}"


# ---------------------------------------------------------------------------
# Best-effort branch-conditional heuristic (review #6: a NUDGE, not a guarantee).
# ---------------------------------------------------------------------------
def _branches_on_column_presence(fn) -> bool:
    """True iff fn has an ``if``-statement whose test compares a STRING-LITERAL column name (In/NotIn)
    against a ``*.columns`` Attribute AND whose body does something other than ``raise`` -- the
    branch-conditional-mutation shape (``if "gk_role" not in actions.columns: out = add_gk_role(out)``).
    Three discriminators keep it precise (NOT a proof -- best-effort):

    * literal-left operand -> fires on the bug shape, NOT on the idempotency provenance-skip guard
      ``if not any(c in out.columns for c in provenance_cols):`` (a ``Name``-left compare in a genexp);
    * ``ast.If`` only -> excludes validation list-comps (a ``comprehension``);
    * body is not purely ``raise`` -> excludes input-validation guards
      (``if "defending_gk_player_id" not in actions.columns: raise ValueError(...)``), which can't mutate."""
    fn = inspect.unwrap(fn)  # getsource on a DECORATED fn returns the wrapper, not the body
    try:
        tree = ast.parse(inspect.getsource(fn))
    except (OSError, TypeError):
        # dynamically-created / C-level / source-less helper -> cannot inspect; skip (don't crash).
        return False
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        if node.body and all(isinstance(stmt, ast.Raise) for stmt in node.body):
            continue  # input-validation guard, not a conditional-mutation branch
        for cmp in ast.walk(node.test):
            if not (isinstance(cmp, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in cmp.ops)):
                continue
            if not isinstance(cmp.left, ast.Constant):  # literal column name -> the bug shape
                continue
            if any(isinstance(c, ast.Attribute) and c.attr == "columns" for c in cmp.comparators):
                return True
    return False


@pytest.mark.repo_guard
def test_meta_column_branching_helpers_have_multiple_variants():
    """BEST-EFFORT nudge (review #6), NOT a guarantee. The AST heuristic only recognizes the ONE shape
    the motivating bug took (``if <col> [not] in <df>.columns:``); a helper that branches a different
    way (a ``.get``, a try/except, a precomputed-mask flag) and mutates on one branch is NOT flagged.
    The real guarantee is per-variant coverage in PURITY_ENTRIES. Contributor contract (AGENTS.md): any
    add_* that conditionally adds columns MUST register >=2 purity variants (present AND absent branch)."""
    _SINGLE_VARIANT_OK: dict[str, str] = {}  # qkey: reason (justified single-variant; e.g. non-mutating branch)
    for qkey, variants in PURITY_ENTRIES.items():
        if qkey in _SINGLE_VARIANT_OK or len(variants) >= 2:
            continue
        if _branches_on_column_presence(_resolve_fn(qkey)):
            raise AssertionError(
                f"{qkey} has an `if ... in <df>.columns` branch but <2 purity variants -- register the "
                f"branch's variant (the gate closes default-path mutation only), or allowlist with a reason"
            )


# ---------------------------------------------------------------------------
# Doc-accuracy: for helpers whose docstring claims an EXHAUSTIVE column list (Part C), the gate-observed
# emitted set must equal an explicit pinned set, and the docstring must NAME every column (review #4 +
# #5). Explicit frozensets (NOT a docstring-backtick parse -- parsing is fragile): the literal IS the
# contract a doc edit must keep in sync. Provenance (the 4 shared linkage columns) is subtracted.
# ---------------------------------------------------------------------------
_PROVENANCE = frozenset({"frame_id", "time_offset_seconds", "n_candidate_frames", "link_quality_score"})

# (qkey, variant_name) -> the feature columns the helper's docstring exhaustively claims.
_EXHAUSTIVE_EMITTED: dict[tuple[str, str], frozenset[str]] = {
    ("spadl:add_gk_distribution_metrics", "gk_role_present"): frozenset(
        {"gk_pass_length_m", "gk_pass_length_class", "is_launch", "gk_xt_delta"}
    ),
    ("tracking:add_off_ball_run_values", "internal_link"): frozenset(
        {
            "run_value_target",
            "n_disruptive_runs",
            "run_value_disruptive_sum",
            "n_valued_disruptive_runs",
            "run_value_enabled_pass",
        }
    ),
    ("tracking:add_shot_goalmouth", "default"): frozenset(
        {
            "shot_crossing_y",
            "shot_crossing_z",
            "shot_speed",
            "shot_time_to_goal_line",
            "shot_on_target_derived",
            "shot_crossing_source",
            "shot_crossing_confidence",
            "shot_fit_n_frames",
            "shot_fit_rmse",
            "shot_fit_end_reason",
            "shot_z_profile",
        }
    ),
    ("tracking:add_off_ball_context", "default"): frozenset(
        {
            "n_off_ball_runners_pre_window",
            "max_off_ball_run_displacement_pre_window",
            "mean_off_ball_run_speed_pre_window",
            "n_off_ball_runners_toward_goal_pre_window",
            "line_break",
            "n_attackers_behind_line",
        }
    ),
}


@pytest.mark.parametrize("key", sorted(_EXHAUSTIVE_EMITTED))
def test_exhaustive_docstrings_match_emitted_columns(key):
    qkey, variant_name = key
    expected = _EXHAUSTIVE_EMITTED[key]
    variant = next(v for v in PURITY_ENTRIES[qkey] if v[0] == variant_name)
    _vname, build_inputs, invoke = variant
    inputs = build_inputs()
    out = invoke(inputs)
    emitted = (set(out.columns) - set(inputs[0].columns)) - _PROVENANCE
    assert emitted == expected, (
        f"{qkey}: gate-observed emitted feature columns {sorted(emitted)} != pinned exhaustive set "
        f"{sorted(expected)} (missing: {sorted(expected - emitted)}, extra: {sorted(emitted - expected)})"
    )
    doc = _resolve_fn(qkey).__doc__ or ""
    undocumented = {c for c in expected if c not in doc}
    assert not undocumented, f"{qkey}: docstring claims exhaustiveness but omits columns: {sorted(undocumented)}"


# ---------------------------------------------------------------------------
# Chain-purity: the real enrichment chain a consumer runs must leave the ORIGINAL inputs byte-unchanged
# (review #5 -- starts from built actions+frames, NOT a converter). Per-function purity implies chain
# purity; this documents the chained consumer contract the lakehouse exercises.
# ---------------------------------------------------------------------------
def test_enrichment_chain_does_not_mutate_original_inputs():
    actions, frames = make_actions(), make_frames()
    actions_before, frames_before = actions.copy(deep=True), frames.copy(deep=True)
    a = sp.add_gk_role(actions)
    a = sp.add_gk_distribution_metrics(a)
    a = F.add_off_ball_context(a, frames)
    a = F.add_shot_goalmouth(a, frames)
    assert actions_before.equals(actions), "chain mutated the original actions frame"
    assert frames_before.equals(frames), "chain mutated the original frames frame"
    assert len(a.columns) > len(actions.columns)  # the chain did real work
