#!/usr/bin/env python
"""D2 (Tier C, spec 8.4): gated sensitivity calibration of the coordination Tier-B parameters.

A pre-registered, one-at-a-time (OAT) grid on ruthless ``GridSearchStrategy`` (0.7.0). Each swept parameter has a
short discrete set of levels RELATIVE to each provider's own Tier-B value. Everything computes with D1's
``derivation.json``, a declared campaign input (the artifact handoff, the owner's ruling of 2026-10-02): never the
in-package module, and the artifact's sha256 keys every stage. An ADR-128 pipeline over the staged TF-58 corpus
(refit 4.144.0; group E spec docs/superpowers/specs/2026-11-23-group-e-map-side-projection-design.md):

  ``a_<level>``  one ItemStage per PREPARATION level (7 + 5 - 1 shared baseline = 11): build signals and score every
        match with ``match_tables`` (n_surrogates=0), each unit ONE blob; the baseline also carries every
        POST-preparation level as a reused-signals variant (spec 8.4). Its reduce writes one MEMBER per variant: the
        objective's tables, the fold population and the hypotheses' projections (`PROJECTIONS`), as one blob.
  ``oat``  the OAT selection on ruthless: ``CoordinationReliabilityObjective`` reads the deviating level's member,
        returns held-out team-discrimination reliability (ICC(1), match-CV), and ``select_recommended_point`` moves a
        parameter only when the gain clears the effect-size floor AND the paired SE (ADR-060).
  ``joint``  the joint confirmation point's preparation pass when the joint moves >= 2 parameters -- the combination
        is precomputed nowhere else; no unit otherwise.
  ``confirm``  evaluate the JOINT selected point; the gate is ``Selection.moved AND gated_pass(evaluate_hypotheses)``.
        Writes ``calibration.json`` and ``_provider_params_generated.py`` =
        ``render_generated_params(derivation, calibration_moves(calibration))``: the moved selections applied to the
        pooled base AND every provider (A3) when the gate clears, else exactly D1's module (the Tier-B values stand,
        the fallback and its reason are recorded). Never the package: commit 2 copies both in.

Every level, baseline and point is a native Python ``float`` (spec 8.4). Reliability CV uses
``silly_kicks.calibration`` (`match_cv_splits`/`cv_standard_error`) and the ADR-060 selection
(`select_recommended_point`/`exceeds_noise_floor`). Requires ruthless-efficiency >= 0.7.0.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

# ruthless 0.7.0 re-exports these dynamically; pyright cannot see them, but they resolve at runtime (tested).
from ruthless import (
    Choice,
    Direction,
    GridConfig,  # pyright: ignore[reportAttributeAccessIssue]
    GridSearchStrategy,  # pyright: ignore[reportAttributeAccessIssue]
    InProcessBackend,
)
from ruthless.config import ParamSpec, StoreConfig
from ruthless.errors import FatalEvaluationError
from ruthless.guards import penalty_metrics
from ruthless.result import Candidate

from scripts import _coordination_projection as cp
from scripts._coordination_corpus import (
    ARTIFACT_SELECTION,
    CORPUS_SELECTION,
    StageTimer,
    corpus_params,
    declared_artifact,
    match_tables,
    preflight_stage,
    staged_load_match,
    staged_refs,
    with_unit_timing,
)
from scripts._coordination_hypotheses import evaluate_hypotheses, gated_pass
from scripts._coordination_params_codegen import (
    apply_move,
    calibration_moves,
    params_from_artifacts,
    render_generated_params,
)
from scripts._provenance import dirty_suffix
from scripts._reliability import icc1
from scripts._stages import FileSet, ItemStage, Pipeline, Stage, main
from silly_kicks.calibration import (
    MIN_EFFECT_SIZE,
    PointScore,
    Selection,
    cv_standard_error,
    match_cv_splits,
    select_recommended_point,
)
from silly_kicks.coordination import CoordinationParams
from silly_kicks.coordination._columns import CIRCULAR_MEAN_COLUMNS, COORD_METHOD_FAMILIES
from silly_kicks.coordination._kernels._circular import circular_reliability
from silly_kicks.tracking._geometry import GEOMETRY_VERSION

#: Swept parameters and their levels RELATIVE to each provider's Tier-B value (C26). Cutoff/gap/welch/vc are
#: multipliers; min_observed_fraction is an additive offset clipped to [0, 1]. Each set includes its baseline.
SWEEP: dict[str, tuple[float, ...]] = {
    "butterworth_cutoff_hz": (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0),
    "max_detection_gap_s": (0.5, 0.75, 1.0, 1.5, 2.0),
    "min_observed_fraction": (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3),
    "welch_segment_s": (0.5, 0.75, 1.0, 1.5, 2.0),
    "vc_epsilon": (0.5, 0.75, 1.0, 1.5, 2.0),
}
BASELINE: dict[str, float] = {
    "butterworth_cutoff_hz": 1.0,
    "max_detection_gap_s": 1.0,
    "min_observed_fraction": 0.0,
    "welch_segment_s": 1.0,
    "vc_epsilon": 1.0,
}
PREPARATION_PARAMS = ("butterworth_cutoff_hz", "max_detection_gap_s")
POST_PREPARATION_PARAMS = ("min_observed_fraction", "welch_segment_s", "vc_epsilon")
AFFECTED_FAMILIES: dict[str, tuple[str, ...]] = {
    "butterworth_cutoff_hz": COORD_METHOD_FAMILIES,
    "max_detection_gap_s": COORD_METHOD_FAMILIES,
    "min_observed_fraction": COORD_METHOD_FAMILIES,
    "welch_segment_s": ("coherence",),
    "vc_epsilon": ("vector_coding",),
}
#: Each family's primary team-discrimination metric columns + the melted ``table`` they live in and the team key.
#: Pairwise families (team_sync, rsi) have no single-team grouping, so they contribute no ICC column.
_FAMILY_COLUMNS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "relative_phase": ("pair", "team_a_id", ("coord_rp_resultant_length", "coord_rp_pct_near_in_phase")),
    "cross_correlation": ("pair", "team_a_id", ("coord_xc_max_abs_r",)),
    "vector_coding": ("pair", "team_a_id", ("coord_vc_pct_in_phase", "coord_vc_pct_anti_phase")),
    "coherence": ("pair", "team_a_id", ("coord_coh_band_mean",)),
    "spectral": ("spectral", "team_id", ("coord_median_freq_cpm",)),
    "cluster": ("cluster_team", "team_id", ("coord_rho_group_mean",)),
    "team_sync": ("team_sync", "", ()),
    "rsi": ("rsi", "", ()),
}
#: Bump when the reliability objective's ARITHMETIC changes in a way the structural inputs (``SWEEP``, ``BASELINE``,
#: ``_FAMILY_COLUMNS``, ``AFFECTED_FAMILIES``) do not capture -- the match-CV fold scheme (``match_cv_splits``) or the
#: provider-weighted per-construct estimator in :func:`_reliability_weighted_over_providers`. It rides in the C27
#: store id and the ``input_contract`` so an objective edit never resumes a store under the old definition (A-33).
OBJECTIVE_VERSION = "3"  # A-34 folds + A-35 circular estimator + m7 join-key CV + ADR-114 NA-entity exclusion
#: The mark of an OAT record whose level the corpus cannot score (owner ruling 57): its affected families give no
#: finite value in any fold. The record holds the grid library's penalty score (`ruthless.guards`: a degenerate
#: candidate, not a broken evaluation) and its NaN folds; the selection never takes a marked record. The rule adds an
#: outcome where version 3 had none (a fatal error) and changes no score version 3 gave, so the version stays.
UNSCOREABLE = "unscoreable"
#: The generated-module file name the confirm writes beside calibration.json (commit 2 copies it into the package).
GENERATED_ARTIFACT = "_provider_params_generated.py"
_SHARD_SCHEMA_VERSION = "tf58-d2-4"  # tf58-d2-4: a unit result is one blob (Group E, spec 4.1)
BASELINE_LEVEL = "baseline"
#: The joint confirmation point's preparation pass, as calibration.json names it.
JOINT_PREP = "joint_prep"
#: A level member's pseudo-table of the fold population: every (provider, match) pair of the variant's rows.
POPULATION_TABLE = "_population"


def levels_are_floats() -> bool:
    """True iff every SWEEP level, baseline and derived point is a native ``float`` (spec 8.4 level types)."""
    return all(type(v) is float for levels in SWEEP.values() for v in levels) and all(
        type(v) is float for v in BASELINE.values()
    )


def oat_param_space() -> dict[str, ParamSpec]:
    """The ruthless ``param_space`` for the OAT grid: one ``Choice`` of native-float levels per swept parameter."""
    return {p: Choice(kind="choice", choices=tuple(float(v) for v in levels)) for p, levels in SWEEP.items()}


def oat_config(store_path: str, objective_id: str) -> GridConfig:
    """The one-at-a-time ``GridConfig`` maximising held-out reliability around the Tier-B baseline (spec 8.4)."""
    return GridConfig(
        kind="grid",
        metric="reliability",
        direction=Direction.MAXIMIZE,
        design="one_at_a_time",
        baseline=dict(BASELINE),
        param_space=oat_param_space(),
        # objective_id is a required 0.7.0 StoreConfig field (Amendment A1); the PYRIGHT-specific ignore suppresses only
        # the reportCallIssue from ruthless-efficiency 0.7.0's StoreConfig stub (which omits objective_id) -- a bare
        # `# type: ignore[call-arg]` is a mypy code that pyright reads as suppress-ALL for the line, so it could hide an
        # unrelated error (review B m4; the deterministic dep pin + keep/remove is owner-ruled).
        store=StoreConfig(kind="sqlite", path=store_path, objective_id=objective_id),  # pyright: ignore[reportCallIssue]
    )


def variant_label(param: str, value: float) -> str:
    """The ``match_tables`` variant name for a post-preparation level, e.g. ``"welch_segment_s=1.5"``."""
    return f"{param}={float(value)}"


def deviating_param(params: Mapping[str, float]) -> tuple[str | None, float]:
    """The single parameter whose value differs from the OAT baseline (the deviating one), or (None, nan)."""
    for p, v in params.items():
        if not np.isclose(float(v), BASELINE[p]):
            return p, float(v)
    return None, float("nan")


def apply_level(base: CoordinationParams, param: str, value: float) -> CoordinationParams:
    """Apply one relative sweep level to a provider's Tier-B params (multiplier, or additive+clip for min_obs)."""
    # the codegen's own move function, so a scored level is exactly what the generated module renders (review A-15)
    if param == "min_observed_fraction":  # an additive offset (C26)
        return dataclasses.replace(base, **{param: apply_move(param, base.min_observed_fraction, offset=value)})
    return dataclasses.replace(base, **{param: apply_move(param, getattr(base, param), multiplier=value)})


# --------------------------------------------------------------------------- reliability objective (layer b)
def _affected_columns(families) -> list[tuple[str, str, str]]:
    """(table, team_key, column) triples with a usable team grouping for the affected families."""
    out: list[tuple[str, str, str]] = []
    for fam in families:
        table, team_key, cols = _FAMILY_COLUMNS[fam]
        if not team_key:
            continue
        out.extend((table, team_key, col) for col in cols)
    return out


def _join_keys(frame: pd.DataFrame) -> np.ndarray:
    """The provider-qualified match keys for CV folds (m7): a bare ``match_id`` collides across providers."""
    join = frame["provider"].astype(str) + "||" + frame["match_id"].astype(str)
    return np.array(sorted(pd.unique(join)))


def _reliability_weighted_over_providers(sub: pd.DataFrame, team_key: str, col: str) -> float:
    """Team-discrimination reliability of ``col`` pooled over provider strata, weighted by each stratum's match count.

    A-35: a circular-mean column uses rotation-invariant circular reliability (never a linear ICC on a circular
    mean); every other column uses linear ICC(1). (D2's swept params touch only linear columns today, but the branch
    keeps selection and the D3 report on the SAME per-construct estimator.)"""
    is_circular = col in CIRCULAR_MEAN_COLUMNS
    vals_list, weights = [], []
    for _prov, g in sub.groupby("provider", sort=True, observed=True):
        vals = g[col].to_numpy(dtype=np.float64)
        groups = g[team_key].to_numpy()
        # ADR-114: drop rows whose team key is NA before the team-discrimination ICC, exactly as D3 does
        # (``_coordination_reliability.py`` ``dropna(subset=["value", "entity"])``). A teamless unit -- the Moura-2013
        # ``possession`` spectral signal carries ``team_id`` NA by construction -- cannot enter a per-team ICC, and
        # a mixed ``str``/``float`` group array would otherwise crash ``np.unique``. Restores the A-35 "same
        # per-construct estimator" contract between the D2 objective and the D3 report.
        finite = np.isfinite(vals) & pd.notna(groups)
        if finite.sum() < 2 or len(np.unique(groups[finite])) < 2:
            continue
        rel = (
            circular_reliability(vals[finite], groups[finite])[0] if is_circular else icc1(vals[finite], groups[finite])
        )
        if np.isfinite(rel):
            vals_list.append(rel)
            weights.append(float(g["match_id"].nunique()))
    if not vals_list:
        return float("nan")
    return float(np.average(vals_list, weights=weights))


def reliability_over_folds(frame: pd.DataFrame, families, splits) -> tuple[float, tuple[float, ...]]:
    """Mean held-out team-discrimination reliability over the affected families' columns, one value per match-CV fold
    (spec 8.4). A-34: the returned per-fold vector is keyed by fold INDEX -- an unscoreable fold contributes NaN
    (kept, never dropped) so the vectors align across candidates for the paired selection; the mean is NaN-aware."""
    cols = _affected_columns(families)
    keys = _join_keys(frame)
    join = frame["provider"].astype(str) + "||" + frame["match_id"].astype(str)
    fold_vals: list[float] = []
    for _train, test in splits:
        test_keys = set(keys[test])
        sub = frame[join.isin(test_keys)]
        col_rels = []
        for table, team_key, col in cols:
            t = sub[sub["table"] == table]
            if col not in t.columns or not len(t):
                continue
            rel = _reliability_weighted_over_providers(t, team_key, col)
            if np.isfinite(rel):
                col_rels.append(rel)
        fold_vals.append(float(np.mean(col_rels)) if col_rels else float("nan"))
    finite = [v for v in fold_vals if np.isfinite(v)]
    mean = float(np.mean(finite)) if finite else float("nan")
    return mean, tuple(fold_vals)


class CoordinationReliabilityObjective:
    """A ruthless ``Objective``: score an OAT candidate by held-out team-discrimination reliability (spec 8.4).

    Reads the level member of the candidate's single deviating level (a preparation level's ``base``; a
    post-preparation level is a variant of the baseline), ``{level: {variant: member}}``. A missing member raises
    ``FatalEvaluationError`` -- the sweep never runs on a partial corpus (spec 8.4). A level with no finite fold is
    marked :data:`UNSCOREABLE` and scores the penalty (owner ruling 57); the baseline without one stays fatal.
    """

    def __init__(self, members: Mapping[str, Mapping[str, bytes]]) -> None:
        self._members = members

    def _frame_for(self, param: str | None, value: float) -> tuple[pd.DataFrame, tuple[str, ...]]:
        if param is None:
            return self._read(BASELINE_LEVEL, "base"), COORD_METHOD_FAMILIES
        if param in PREPARATION_PARAMS:
            return self._read(_level_key(param, value), "base"), AFFECTED_FAMILIES[param]
        return self._read(BASELINE_LEVEL, variant_label(param, value)), AFFECTED_FAMILIES[param]

    def _read(self, level: str, variant: str) -> pd.DataFrame:
        member = self._members.get(level, {}).get(variant)
        if member is None:
            raise FatalEvaluationError(f"no layer-a member for {level} / {variant} (spec 8.4)")
        return objective_frame(member)

    def evaluate(self, candidate: Candidate) -> dict[str, float]:
        param, value = deviating_param(dict(candidate.params))
        frame, families = self._frame_for(param, value)
        keys = _join_keys(frame)  # m7: provider-qualified, so a shared match_id never collides across providers
        if keys.size == 0:
            raise FatalEvaluationError(f"layer-a members for {param}={value} carry no matches (spec 8.4)")
        mean, folds = reliability_over_folds(frame, families, match_cv_splits(keys))
        finite_folds = [v for v in folds if np.isfinite(v)]  # A-34: NaN folds are kept in the vector, dropped for SE
        se = cv_standard_error(finite_folds) if finite_folds else float("nan")
        metrics = {"reliability": mean, "reliability_se": se}
        metrics.update({f"fold_{i:02d}": v for i, v in enumerate(folds)})
        if not finite_folds:
            if param is None:
                raise FatalEvaluationError("the baseline has no finite fold: no level can be compared with it")
            metrics.update(penalty_metrics("reliability", Direction.MAXIMIZE))  # recorded, never selected
            metrics[UNSCOREABLE] = 1.0
        return metrics


# --------------------------------------------------------------------------- selection (layer b) + confirm
def unscoreable_levels(history) -> dict[str, list[float]]:
    """The swept levels the corpus cannot score, per parameter in sweep order (owner ruling 57)."""
    out: dict[str, list[float]] = {}
    for ev in history:
        if ev.metrics.get(UNSCOREABLE):
            param, value = deviating_param(dict(ev.candidate.params))
            out.setdefault(str(param), []).append(value)
    return out


def _point_scores(history) -> dict[tuple[str, float], PointScore]:
    """Each evaluated OAT candidate as a ``PointScore`` keyed by its (deviating param, value); baseline is ("", 0.0)."""
    out: dict[tuple[str, float], PointScore] = {}
    for ev in history:
        if ev.metrics.get(UNSCOREABLE):
            continue  # owner ruling 57: a level the corpus cannot score is never a candidate
        params = dict(ev.candidate.params)
        param, value = deviating_param(params)
        folds = tuple(v for k, v in sorted(ev.metrics.items()) if k.startswith("fold_"))
        key = (param or "", value if param else 0.0)
        out[key] = PointScore(
            label=f"{param}={value}" if param else BASELINE_LEVEL,
            params=params,
            per_fold=folds,
            mean=ev.metrics["reliability"],
        )
    return out


def select_per_parameter(history) -> dict[str, Selection]:
    """Per swept parameter, ``select_recommended_point`` of its off-baseline levels against the shared baseline."""
    scores = _point_scores(history)
    baseline = scores[("", 0.0)]
    selections: dict[str, Selection] = {}
    for param, levels in SWEEP.items():
        candidates = [
            scores[(param, float(v))]
            for v in levels
            if not np.isclose(v, BASELINE[param]) and (param, float(v)) in scores
        ]
        if candidates:
            selections[param] = select_recommended_point(
                incumbent=baseline, candidates=candidates, min_effect_size=MIN_EFFECT_SIZE
            )
    return selections


def joint_point(selections: Mapping[str, Selection]) -> dict[str, float]:
    """The baseline with every MOVED parameter set to its selected level (spec 8.4 confirmation point)."""
    point = dict(BASELINE)
    for param, sel in selections.items():
        if sel.moved:
            point[param] = float(sel.selected.params[param])
    return point


def calibration_multipliers(selections: Mapping[str, Selection]) -> dict[str, dict[str, float]]:
    """The MOVED selections as codegen ``{param: {multiplier|offset}}`` (min_observed is an offset; others multiply)."""
    out: dict[str, dict[str, float]] = {}
    for param, sel in selections.items():
        if not sel.moved:
            continue
        value = float(sel.selected.params[param])
        out[param] = {"offset": value} if param == "min_observed_fraction" else {"multiplier": value}
    return out


# --------------------------------------------------------------------------- levels + C27 objective identity
def _level_key(param: str, value: float) -> str:
    return f"{param}={float(value)}"


def preparation_levels() -> tuple[str, ...]:
    """The layer-a passes: the baseline + every off-baseline PREPARATION level (7 + 5 - 1 = 11, plan Task 22)."""
    return (
        BASELINE_LEVEL,
        *(_level_key(p, v) for p in PREPARATION_PARAMS for v in SWEEP[p] if not np.isclose(v, BASELINE[p])),
    )


def _parse_level(level: str) -> tuple[str, float]:
    """``<param>=<value>`` as the off-baseline PREPARATION level it names (the grid's own float), or refuse."""
    param, _, text = level.partition("=")
    if param not in PREPARATION_PARAMS:
        raise SystemExit(
            f"level {level!r}: layer a runs 'baseline' or a preparation level of {list(PREPARATION_PARAMS)}; "
            "post-preparation levels are variants of the baseline pass (spec 8.4)"
        )
    try:
        value = float(text)
    except ValueError:
        raise SystemExit(f"level {level!r}: {text!r} is not a number") from None
    on_grid = [v for v in SWEEP[param] if np.isclose(v, value) and not np.isclose(v, BASELINE[param])]
    if not on_grid:
        raise SystemExit(f"level {level!r}: {value} is not an off-baseline level of {param} {SWEEP[param]}")
    return param, float(on_grid[0])


def _objective_fingerprint() -> str:
    """A stable digest of the reliability objective's DEFINITION: which columns it reads (``_FAMILY_COLUMNS``), the
    swept families (``AFFECTED_FAMILIES``), and ``OBJECTIVE_VERSION`` (the fold scheme + ICC weighting, bumped by hand).
    Folded into the C27 store id and the ``input_contract`` so an edit to the objective -- not just to the shards it
    reads -- moves the identity and never resumes stale scores (review A-33)."""
    payload = json.dumps(
        {
            "family_columns": {k: [v[0], v[1], list(v[2])] for k, v in _FAMILY_COLUMNS.items()},
            "affected_families": {k: list(v) for k, v in AFFECTED_FAMILIES.items()},
            "version": OBJECTIVE_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def objective_id_for(generation_tokens, *, prov: Mapping[str, object] | None = None) -> str:
    """The objective's identity is the digest of the tokens of what it reads (spec 8.4) AND of the objective's
    own DEFINITION (:func:`_objective_fingerprint`, review A-33); a regenerated shard set OR an objective edit changes
    it and ruthless refuses to resume from stale scores. On a tree that is not clean the D21 dirty nonce is appended
    (C4: one identity rule for every store), so :func:`store_path_for` opens a fresh store."""
    joined = "|".join([*sorted(generation_tokens), "objective:" + _objective_fingerprint()])
    oid = "calibrate_coordination:" + hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
    return oid + (dirty_suffix(prov) if prov is not None else "")


def _member_tokens(members: Mapping[str, Mapping[str, bytes]]) -> list[str]:
    """The member tokens in the pipeline: each member's content digest (``<level>/<variant>:<sha256>``), so any change
    to what an objective reads moves its store identity."""
    return [
        f"{level}/{v}:{hashlib.sha256(b).hexdigest()[:16]}"
        for level, vs in sorted(members.items())
        for v, b in sorted(vs.items())
    ]


# --------------------------------------------------------------------------- level members (group E, spec 4.3)
def _member_reads() -> dict[str, tuple[dict | None, tuple[str, ...]]]:
    """Per table, what a level member keeps: the union of the objective's and the hypotheses' projections
    (`PROJECTIONS`; every row of a table the objective reads), the ``variant`` the member is cut by and the ``table``
    each of its rows belongs to."""
    obj, hyp = cp.PROJECTIONS["d2_objective"], cp.PROJECTIONS["hypotheses"]
    return {
        t: (None if t in obj else hyp[t][0],
            tuple(dict.fromkeys(["variant", "table", *obj.get(t, (None, ()))[1], *hyp.get(t, (None, ()))[1]])))
        for t in dict.fromkeys([*obj, *hyp])
    }  # fmt: skip


def level_members(blobs):
    """Each variant's member of a level, ``(variant, member)``, the units decoded ONCE (spec 4.3): its objective
    tables, its fold population and its hypothesis projections as ONE blob, each categorical with the level's merged
    categories (main read the level's combined table)."""
    reads = {**_member_reads(), None: (None, ("provider", "match_id", "variant"))}  # None: every table's rows
    for variant, tables in cp.read_split(blobs, reads, "variant"):
        pairs = tables.pop(None)
        population = pairs.drop_duplicates(["provider", "match_id"]).assign(table=POPULATION_TABLE)
        parts = [p for p in [*tables.values(), population] if len(p)]
        frame = pd.concat(parts, ignore_index=True)
        for part in parts:  # a column some parts lack comes back object: its level categories again
            for c in part.columns:
                dtype = part[c].dtype
                if c != "table" and isinstance(dtype, pd.CategoricalDtype) and frame[c].dtype != dtype:
                    frame[c] = pd.Categorical(frame[c].astype(object), dtype=dtype)
        del tables, pairs, population, parts  # the member's frame alone is held while it is written (spec 4.4)
        yield variant, bytes(cp.blob_unit(frame)[cp.BLOB_COLUMN].iloc[0])


def objective_frame(member: bytes) -> pd.DataFrame:
    """The objective's read of a member: each of its tables with ITS declared columns (`PROJECTIONS["d2_objective"]`)
    and the fold population, as one frame (each table's rows in main's order)."""
    parts = [cp.read_table([member], t, cols, rows) for t, (rows, cols) in cp.PROJECTIONS["d2_objective"].items()]
    parts.append(cp.read_frame([member], ["provider", "match_id", "table"], {"table": (POPULATION_TABLE,)}))
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def hypothesis_tables(member: bytes | None) -> dict[str, pd.DataFrame]:
    """The hypotheses' tables of a member, each read through its Tier B projection (spec 4.2)."""
    hyp = cp.PROJECTIONS["hypotheses"]
    return {t: cp.read_table([member], t, cols, rows) for t, (rows, cols) in hyp.items()} if member else {}


def _stage_name(level: str) -> str:
    """The ItemStage of a layer-a level: ``a_baseline``, ``a_butterworth_cutoff_hz_0p5``, ..."""
    return "a_" + level.replace("=", "_").replace(".", "p")


def _member_name(variant: str) -> str:
    return variant.replace("=", "_").replace(".", "p") + ".parquet"


def _members_reduce(results, ctx) -> FileSet:
    """A level's reduce: ONE member per variant, and its units' pairs and stage seconds (``units.json``)."""
    blobs = cp.unit_blobs(results)
    files = {_member_name(v): member for v, member in level_members(blobs)}  # each unit decoded once
    files["units.json"] = json.dumps(cp.unit_record(blobs), sort_keys=True).encode("utf-8")
    return FileSet(files)


def _members_of(ctx, stage: str, variants) -> dict[str, bytes]:
    files = ctx.upstream(stage).files
    return {v: files[_member_name(v)] for v in variants if _member_name(v) in files}


def _level_members(ctx) -> dict[str, dict[str, bytes]]:
    """Every level's members: the baseline's one per post-preparation variant, each preparation level's ``base``."""
    baseline = sorted(_post_preparation_variants(CoordinationParams()))
    return {
        level: _members_of(ctx, _stage_name(level), baseline if level == BASELINE_LEVEL else ["base"])
        for level in preparation_levels()
    }


# --------------------------------------------------------------------------- stages


def _artifact_base(derivation: Mapping) -> Callable[[str], CoordinationParams]:
    """Each provider's Tier-B params from the D1 artifact -- exactly what commit 2's module will hold (M-5)."""
    return lambda provider: params_from_artifacts(provider, derivation, None)


def _post_preparation_variants(base: CoordinationParams) -> dict[str, CoordinationParams]:
    """Every off-baseline post-preparation level as a reused-signals ``match_tables`` variant (spec 8.4)."""
    variants = {"base": base}
    for param in POST_PREPARATION_PARAMS:
        for value in SWEEP[param]:
            if np.isclose(value, BASELINE[param]):
                continue
            variants[variant_label(param, value)] = apply_level(base, param, float(value))
    return variants


def needs_joint_pass(joint: Mapping[str, float]) -> bool:
    """True when the joint moves >= 2 parameters (any mix): only a single deviation is precomputed by layer a."""
    return sum(not np.isclose(joint[p], BASELINE[p]) for p in SWEEP) >= 2


def _derivation(key, ctx) -> dict:
    """D1's declared ``derivation.json`` (the artifact handoff) and its sha256; refused when it is not declared."""
    derivation, sha = declared_artifact("derivation.json")
    return {"derivation": derivation, "sha256": sha}


def _tables_unit(loaded, prep: CoordinationParams, variants=None) -> pd.DataFrame:
    """A unit: the match's tables (``match_tables`` at n_surrogates=0) as ONE blob, with its stage seconds."""
    timer = StageTimer()
    with timer("corpus"):
        table = match_tables(loaded, prep, n_surrogates=0, variants=variants, include_switch_events=True, timer=timer)
    return cp.blob_unit(with_unit_timing(table, timer))


def _level_work(level: str) -> Callable:
    def work(loaded, ctx) -> pd.DataFrame:
        base = _artifact_base(ctx.upstream("derivation")["derivation"])(loaded.provider)
        if level == BASELINE_LEVEL:
            return _tables_unit(loaded, base, _post_preparation_variants(base))
        return _tables_unit(loaded, apply_level(base, *_parse_level(level)))

    return work


def _joint_work(loaded, ctx) -> pd.DataFrame:
    """The joint point's preparation pass: its preparation moves, its post-preparation moves a variant."""
    joint = ctx.upstream("oat")["joint_point"]
    prep = _artifact_base(ctx.upstream("derivation")["derivation"])(loaded.provider)
    for p in PREPARATION_PARAMS:
        if not np.isclose(joint[p], BASELINE[p]):
            prep = apply_level(prep, p, joint[p])
    full = prep
    for p in POST_PREPARATION_PARAMS:
        if not np.isclose(joint[p], BASELINE[p]):
            full = apply_level(full, p, joint[p])
    return _tables_unit(loaded, prep, {"joint": full})


def _corpus_stage(name: str, work: Callable, needs=(), refs=None, **declared) -> ItemStage:
    """A corpus pass: an ItemStage over the selected staged units, blob units, its members as the reduce."""
    return ItemStage(
        name=name,
        refs=refs or (lambda ctx: staged_refs(ctx)),
        key=lambda ref: ref.key,
        load=staged_load_match,
        work=work,
        needs=("derivation", "preflight", *needs),
        reduce=_members_reduce,
        params=CORPUS_SELECTION,
        declare=lambda p: {
            "schema": _SHARD_SCHEMA_VERSION,
            "geometry_version": GEOMETRY_VERSION,
            "input_contract": input_contract()["digest"],
            **declared,
        },
        uses_dataset=True,
    )


def _history(records) -> list:
    """Stored OAT evaluations as the ruthless history the selection reads."""
    return [SimpleNamespace(candidate=SimpleNamespace(params=r["params"]), metrics=r["metrics"]) for r in records]


def _oat(key, ctx) -> dict:
    """The OAT grid on ruthless over the level members, selected per parameter (spec 8.4). Its store is the unit's
    own (the stage store resumes); the members' content digests key it."""
    members = _level_members(ctx)
    oid = objective_id_for(_member_tokens(members), prov=ctx.prov)
    with tempfile.TemporaryDirectory() as tmp:
        config = oat_config(str(Path(tmp) / "grid_oat.db"), oid)
        result = GridSearchStrategy(config).run(CoordinationReliabilityObjective(members), backend=InProcessBackend())
    history = [{"params": dict(ev.candidate.params), "metrics": dict(ev.metrics)} for ev in result.history]
    selections = select_per_parameter(_history(history))
    joint = joint_point(selections)
    print(json.dumps({p: {"moved": s.moved, "reason": s.reason} for p, s in selections.items()}, indent=2))
    return {"objective_id": oid, "history": history, "joint_point": joint, "needs_joint_pass": needs_joint_pass(joint)}


def _joint_member(joint: Mapping[str, float], members, ctx) -> bytes | None:
    """The member the joint point reads: >= 2 moved -> the joint pass's; one moved preparation parameter -> its
    level's ``base``; one moved post-preparation parameter -> its baseline variant; none -> the baseline's ``base``."""
    if needs_joint_pass(joint):
        return _members_of(ctx, "joint", ["joint"]).get("joint")
    prep = [p for p in PREPARATION_PARAMS if not np.isclose(joint[p], BASELINE[p])]
    post = [p for p in POST_PREPARATION_PARAMS if not np.isclose(joint[p], BASELINE[p])]
    if prep:
        return members.get(_level_key(prep[0], joint[prep[0]]), {}).get("base")
    return members[BASELINE_LEVEL].get(variant_label(post[0], joint[post[0]]) if post else "base")


def _population(summary: Mapping) -> dict:
    return {"n_attempted": summary["n_units"], "n_failed": summary["n_failed"], "n_excluded": summary["n_excluded"]}


def _confirm(key, ctx) -> FileSet:
    derivation, oat = ctx.upstream("derivation"), ctx.upstream("oat")
    history = _history(oat["history"])
    selections = select_per_parameter(history)
    joint = joint_point(selections)
    moved = {p: s for p, s in selections.items() if s.moved}
    members = _level_members(ctx)
    joint_member = _joint_member(joint, members, ctx)
    stages = {level: _stage_name(level) for level in preparation_levels()}
    if needs_joint_pass(joint):
        stages[JOINT_PREP] = "joint"
    joint_tokens = [f"joint:{hashlib.sha256(joint_member).hexdigest()[:16]}"] if joint_member else []
    confirm_id = objective_id_for([*_member_tokens(members), *joint_tokens, "confirm"], prov=ctx.prov)
    joint_moved = False
    # Confirm the joint point: it must beat the baseline (moved) AND clear the hypotheses (spec 8.5).
    joint_frame = objective_frame(joint_member) if joint_member else pd.DataFrame()
    if moved and len(joint_frame):
        with tempfile.TemporaryDirectory() as tmp:
            joint_score = _joint_point_score(joint, joint_frame, str(Path(tmp) / "grid_confirm.db"), confirm_id)
        incumbent = _point_scores(history)[("", 0.0)]
        joint_moved = select_recommended_point(
            incumbent=incumbent, candidates=[joint_score], min_effect_size=MIN_EFFECT_SIZE
        ).moved
    hypotheses = evaluate_hypotheses(hypothesis_tables(joint_member))  # the pre-registered H7 seed
    gate = _confirm_gate(joint_moved, hypotheses)
    units = {level: json.loads(ctx.upstream(stage).files["units.json"]) for level, stage in stages.items()}
    calibration = {
        "selections": {p: _selection_dict(s) for p, s in selections.items()},
        "unscoreable": unscoreable_levels(history),  # owner ruling 57: recorded, never selected
        "joint_point": joint,
        "confirmation": {"moved": joint_moved, "hypotheses_pass": gated_pass(hypotheses), "gate_cleared": gate},
        "hypotheses": dict(hypotheses),
        "objective_ids": {"oat": oat["objective_id"], "confirm": confirm_id},
        "moved_multipliers": calibration_multipliers(selections),
        "fallback_reason": _fallback_reason(bool(moved), joint_moved, hypotheses, gate),
        "derivation_sha256": derivation["sha256"],
        "population": {level: _population(ctx.summary(stage)) for level, stage in stages.items()},
        "stage_seconds": {level: u["seconds"] for level, u in units.items()},  # the per-level timers
        "corpus_visibility": ctx.params["corpus_visibility"],  # ADR-038: the launcher's label (owner ruling 74)
        "input_contract": input_contract(),
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "run_tree_state": ctx.prov.get("tree_state"),
    }
    # The artifact handoff: both outputs are the run's, never the package or docs/research (commit 2 copies them in,
    # where the codegen test pins the module to derivation.json + calibration.json).
    module = render_generated_params(derivation["derivation"], calibration_moves(calibration))
    print(json.dumps({"gate_cleared": gate, "joint_point": joint}, indent=2, default=str))
    return FileSet(
        {
            "calibration.json": json.dumps(calibration, indent=2, default=str).encode("utf-8"),
            GENERATED_ARTIFACT: module.encode("utf-8"),
        }
    )


def _joint_point_score(
    joint: Mapping[str, float], joint_frame: pd.DataFrame, store: str, objective_id: str
) -> PointScore:
    """Score the joint point via a one-point ruthless grid over its own store (spec 8.4), reading the joint frame."""
    config = GridConfig(
        kind="grid",
        metric="reliability",
        direction=Direction.MAXIMIZE,
        design="points",
        param_space=oat_param_space(),
        points=[dict(joint)],
        store=StoreConfig(  # objective_id stub lag (ruthless-efficiency 0.7.0); see the first StoreConfig above
            kind="sqlite",
            path=store,
            objective_id=objective_id,  # pyright: ignore[reportCallIssue]  # B m4: pyright-specific, not suppress-all
        ),
    )
    result = GridSearchStrategy(config).run(_JointObjective(joint_frame), backend=InProcessBackend())
    ev = result.history[0]
    folds = tuple(v for k, v in sorted(ev.metrics.items()) if k.startswith("fold_"))
    return PointScore(label="joint", params=dict(joint), per_fold=folds, mean=ev.metrics["reliability"])


class _JointObjective:
    """Scores ONE pre-built joint frame (the confirmation point), over every family, for the ruthless points-grid.

    Unlike the OAT objective it does not map a candidate to a level -- the joint may move several parameters at once,
    so its tables are supplied directly (from :func:`_joint_source`)."""

    def __init__(self, joint_frame: pd.DataFrame) -> None:
        self._frame = joint_frame

    def evaluate(self, candidate: Candidate) -> dict[str, float]:
        keys = _join_keys(self._frame) if len(self._frame) else np.array([])  # m7: provider-qualified CV keys
        if keys.size == 0:
            raise FatalEvaluationError("joint confirmation frame carries no matches (spec 8.4)")
        mean, folds = reliability_over_folds(self._frame, COORD_METHOD_FAMILIES, match_cv_splits(keys))
        finite_folds = [v for v in folds if np.isfinite(v)]  # NaN folds kept in the vector, dropped for SE
        se = cv_standard_error(finite_folds) if finite_folds else float("nan")
        metrics = {"reliability": mean, "reliability_se": se}
        metrics.update({f"fold_{i:02d}": v for i, v in enumerate(folds)})
        return metrics


def _confirm_gate(joint_moved: bool, hypotheses: Mapping[str, dict]) -> bool:
    """Spec 8.4 confirmation gate: the joint point beats the baseline (moved) AND clears the hypotheses (spec 8.5)."""
    return bool(joint_moved and gated_pass(hypotheses))


def _fallback_reason(
    any_level_moved: bool, joint_moved: bool, hypotheses: Mapping[str, dict], gate: bool
) -> str | None:
    """Why Tier-B stands when the gate did not clear -- the ACTUAL cause, not a blanket "gate not cleared" (review
    A-56): no OAT level improved at all (nothing to confirm), the joint candidate did not beat the baseline, or the
    hypotheses gate did not pass. ``None`` when the gate cleared."""
    if gate:
        return None
    if not any_level_moved:
        return "no OAT level improved the objective; Tier-B values stand"
    if not joint_moved:
        return "the joint candidate did not beat the baseline; Tier-B values stand"
    return "the hypotheses gate did not pass; Tier-B values stand"


def _selection_dict(sel: Selection) -> dict:
    """Serialise one ADR-060 ``Selection`` for ``calibration.json`` (generic over the swept parameter; the shared
    ``build_selection_artifact`` is xt-bandwidth-specific -- it hardcodes ``beta``/``gamma`` -- so not reused here)."""
    return {
        "moved": bool(sel.moved),
        "reason": sel.reason,
        "effect_size": sel.effect_size,
        "paired_se": sel.paired_se,
        "selected": {"label": sel.selected.label, "params": dict(sel.selected.params), "mean": sel.selected.mean},
        "incumbent": {"label": sel.incumbent.label, "mean": sel.incumbent.mean},
    }


# --------------------------------------------------------------------------- provenance / input contract
def input_contract() -> dict:
    from scripts._input_contract import declare_inputs

    return declare_inputs(
        driver="calibrate_coordination",
        sweep={k: list(v) for k, v in SWEEP.items()},
        baseline=dict(BASELINE),
        affected_families={k: list(v) for k, v in AFFECTED_FAMILIES.items()},
        # A-33: the objective DEFINITION, not only the swept params -- which columns define reliability and the
        # arithmetic version, so an objective edit is a different input contract.
        family_columns={k: [v[0], v[1], list(v[2])] for k, v in _FAMILY_COLUMNS.items()},
        objective_version=OBJECTIVE_VERSION,
        min_effect_size=MIN_EFFECT_SIZE,
        geometry_version=GEOMETRY_VERSION,
    )


def _single(name: str, work: Callable, needs=(), **kw) -> Stage:
    return Stage(name=name, units=lambda ctx: ["only"], work=work, needs=needs, reduce=lambda r, ctx: r["only"], **kw)


PIPELINE = Pipeline(
    name="calibrate_coordination",
    module="scripts.calibrate_coordination",
    params=corpus_params(),
    stages=(
        _single("derivation", _derivation),
        preflight_stage(),
        *(_corpus_stage(_stage_name(level), _level_work(level), level=level) for level in preparation_levels()),
        _single("oat", _oat, tuple(_stage_name(level) for level in preparation_levels())),
        _corpus_stage(
            "joint",
            _joint_work,
            needs=("oat",),
            refs=lambda ctx: staged_refs(ctx) if ctx.upstream("oat")["needs_joint_pass"] else [],
        ),
        _single(
            "confirm",
            _confirm,
            ("derivation", "oat", "joint", *(_stage_name(level) for level in preparation_levels())),
            params=ARTIFACT_SELECTION,
        ),
    ),
    output="confirm",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
