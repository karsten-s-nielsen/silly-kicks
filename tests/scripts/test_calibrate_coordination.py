"""TF-58 Task 22 (D2, §8.4): the gated Tier-C calibration driver.

All fixtures are synthetic layer-a units (blobs) reduced by the pipeline's own level reduce; nothing touches the
corpus. The ruthless OAT/confirm grid, the reliability objective over the level members, the ADR-060 selection, the
confirmation gate, the joint point's member, the artifact handoff and the store identity are exercised directly
(the stage runner, the toy run against main's golden and the W1N1-vs-W2N2 parity are their own tests).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Mapping
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest
from ruthless import Direction, GridSearchStrategy, InProcessBackend
from ruthless.errors import FatalEvaluationError
from ruthless.guards import penalty_metrics
from ruthless.result import Candidate

import scripts._coordination_params_codegen as cg
import scripts.calibrate_coordination as d
from scripts import _coordination_projection as cp
from scripts._provenance import store_path_for
from scripts._stages import FileSet, ItemStage, RunContext
from tests.scripts._projection_mutations import invisible_drops

_CLEAN = {"commit": "0" * 40, "dirty": False, "tree_state": "clean"}
_DIRTY = {"commit": "0" * 40, "dirty": True, "tree_state": "dirty"}


# --------------------------------------------------------------------------- constants (C26)
def test_levels_are_native_floats_and_include_baseline():
    assert d.levels_are_floats()
    for param, baseline in d.BASELINE.items():
        assert any(np.isclose(v, baseline) for v in d.SWEEP[param]), f"{param} sweep omits its baseline"


def test_level_counts_match_spec():
    counts = {p: len(v) for p, v in d.SWEEP.items()}
    assert counts == {
        "butterworth_cutoff_hz": 7,
        "max_detection_gap_s": 5,
        "min_observed_fraction": 6,
        "welch_segment_s": 5,
        "vc_epsilon": 5,
    }


def test_preparation_levels_are_the_eleven_layer_a_stages():
    # plan Task 22: 7 + 5 - 1 shared baseline = 11 layer-a passes; post-preparation levels ride the baseline pass.
    levels = d.preparation_levels()
    assert len(levels) == 11 and levels[0] == d.BASELINE_LEVEL
    names = [s.name for s in d.PIPELINE.stages]
    assert [n for n in names if n.startswith("a_")] == [d._stage_name(level) for level in levels]
    assert names[-1] == "confirm" and d.PIPELINE.output == "confirm"


def test_a_level_names_an_off_baseline_preparation_level_or_is_refused():
    assert d._parse_level("butterworth_cutoff_hz=0.50") == ("butterworth_cutoff_hz", 0.5)
    with pytest.raises(SystemExit, match="variants of the baseline"):
        d._parse_level("welch_segment_s=1.5")  # a post-preparation level is a variant, never its own pass
    with pytest.raises(SystemExit, match="not an off-baseline level"):
        d._parse_level("butterworth_cutoff_hz=0.6")  # off the pre-registered grid
    with pytest.raises(SystemExit, match="not an off-baseline level"):
        d._parse_level("butterworth_cutoff_hz=1.0")  # the baseline is the 'baseline' pass


class _ConstObjective:
    def __init__(self):
        self.calls = 0

    def evaluate(self, candidate: Candidate) -> dict[str, float]:
        self.calls += 1
        return {"reliability": 0.5, "reliability_se": 0.01, "fold_00": 0.5}


def test_oat_config_constructs_and_enumerates_1_plus_sum_levels_minus_1(tmp_path):
    cfg = d.oat_config(str(tmp_path / "oat.db"), "obj-1")
    obj = _ConstObjective()
    result = GridSearchStrategy(cfg).run(obj, backend=InProcessBackend())
    expected = 1 + sum(len(v) - 1 for v in d.SWEEP.values())  # baseline + each param's off-baseline levels
    assert expected == 24
    assert result.diagnostics["n_unique"] == expected


# --------------------------------------------------------------------------- reliability objective
def _pair_frame(provider, n_matches, variant, sep, seed=0):
    """A melted pair-table metric frame whose team-discrimination ICC rises with ``sep`` (team means split)."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        for team, base in ((1, 0.5), (2, 0.5 + sep)):
            val = base + rng.normal(0, 0.02)
            rows.append(
                {
                    "provider": provider,
                    "match_id": f"{provider}-{m}",
                    "variant": variant,
                    "table": "pair",
                    "team_a_id": team,
                    "team_b_id": 3 - team,
                    "coord_rp_resultant_length": val,
                    "coord_rp_pct_near_in_phase": val,
                    "coord_xc_max_abs_r": val,
                    "coord_vc_pct_in_phase": val,
                    "coord_vc_pct_anti_phase": 0.1,
                    "coord_coh_band_mean": val,
                }
            )
    return pd.DataFrame(rows)


def _spectral_frame(provider, n_matches, *, with_possession, seed=1):
    """A melted SPECTRAL metric frame. The 12 per-team signals carry a resolved ``team_id``; the Moura-2013
    ``possession`` signal is teamless by construction (``team_id`` = NA). ``team_id`` is a categorical with a
    missing category, so ``.to_numpy()`` yields an object array mixing ``str`` ids and ``float`` NaN -- exactly
    the full-corpus layer-b shape that crashed ``np.unique`` (ADR-114)."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        for team, base in (("t1", 0.5), ("t2", 1.1)):  # separated team means -> a finite, positive ICC
            rows.append(
                {
                    "provider": provider,
                    "match_id": f"{provider}-{m}",
                    "variant": "base",
                    "table": "spectral",
                    "team_id": team,
                    "signal": "centroid_x",
                    "coord_median_freq_cpm": base + rng.normal(0, 0.02),
                }
            )
        if with_possession:  # a SCORED possession row: finite value, NA team -> must be excluded from the team ICC
            rows.append(
                {
                    "provider": provider,
                    "match_id": f"{provider}-{m}",
                    "variant": "base",
                    "table": "spectral",
                    "team_id": pd.NA,
                    "signal": "possession",
                    "coord_median_freq_cpm": 0.8 + rng.normal(0, 0.02),
                }
            )
    frame = pd.DataFrame(rows)
    frame["team_id"] = frame["team_id"].astype("category")  # the ADR-112 combine stores team_id categorical
    return frame


def test_reliability_excludes_the_teamless_possession_signal_parity_with_d3(tmp_path):
    """ADR-114: the spectral ``possession`` signal is teamless (``team_id`` NA). The per-team reliability must
    exclude it exactly as D3 does (``_coordination_reliability.dropna(subset=["value","entity"])``) -- NOT crash
    on the mixed ``str``/``float`` group array, and NOT let a teamless unit perturb the team ICC. RED before the fix:
    ``np.unique`` raises ``TypeError: '<' not supported between instances of 'float' and 'str'``."""
    with_poss = _spectral_frame("skillcorner", 8, with_possession=True)
    # `without` is `with` minus its possession rows -- the SAME team rows, so the ICC must be bit-for-bit identical
    # (building a separate frame would offset the rng stream and perturb the team values, a fixture artifact).
    without_poss = with_poss[with_poss["signal"] != "possession"].copy()
    rel_with = d._reliability_weighted_over_providers(with_poss, "team_id", "coord_median_freq_cpm")
    rel_without = d._reliability_weighted_over_providers(without_poss, "team_id", "coord_median_freq_cpm")
    assert np.isfinite(rel_with), "the teamless possession rows must be dropped, not crash the ICC"
    # excluding the teamless rows == they were never there: the team ICC is identical with or without them.
    assert rel_with == rel_without


def test_reliability_over_folds_survives_spectral_possession_rows(tmp_path):
    """ADR-114 end-to-end: the objective's fold loop (the actual crash site via ``evaluate``) runs clean on a
    spectral frame carrying teamless possession rows across multiple providers."""
    frame = pd.concat(
        [_spectral_frame(p, 6, with_possession=True) for p in ("skillcorner", "gradientsports")],
        ignore_index=True,
    )
    frame["team_id"] = frame["team_id"].astype("category")
    keys = d._join_keys(frame)
    mean, folds = d.reliability_over_folds(frame, ("spectral",), d.match_cv_splits(keys))
    assert np.isfinite(mean) and len(folds) >= 1


def _unit(frame: pd.DataFrame) -> pd.DataFrame:
    """A layer-a unit's result as the pipeline stores it: the long frame as one blob, with its stage seconds."""
    return cp.blob_unit(frame.assign(_unit_stage_seconds='{"corpus": 1.0}'))


def _members(level_key: str, frames: list[pd.DataFrame]) -> dict[str, dict[str, bytes]]:
    """A level's members ``{level: {variant: member}}``, through the pipeline's level reduce."""
    frame = pd.concat(frames, ignore_index=True)
    files = d._members_reduce({"u": _unit(frame)}, None).files
    return {level_key: {v: files[d._member_name(v)] for v in frame["variant"].unique()}}


def test_a_level_member_holds_the_objective_tables_and_every_tables_fold_population():
    """Spec 4.3: a variant's member holds the objective's tables as main's frame held them and the fold population of
    EVERY table's rows -- a match with no family rows (here: a windows row only) still enters the folds."""
    pairs = _pair_frame("skillcorner", 6, "base", sep=0.3)
    lone = pd.DataFrame({"provider": ["skillcorner"], "match_id": ["skillcorner-lone"], "variant": ["base"],
                         "table": ["windows"], "window_kind": ["period"]})  # fmt: skip
    frame = pd.concat([pairs, lone], ignore_index=True)
    got = d.objective_frame(_members(d.BASELINE_LEVEL, [frame])[d.BASELINE_LEVEL]["base"])
    assert list(d._join_keys(got)) == list(d._join_keys(frame))
    rows = got[(got["table"] == "pair").to_numpy()]
    for c in ("coord_rp_resultant_length", "coord_rp_pct_near_in_phase"):
        np.testing.assert_array_equal(rows[c].to_numpy(dtype=float), pairs[c].to_numpy(dtype=float))


def _objective_tables(n_matches: int = 6) -> pd.DataFrame:
    """Every table and column the objective reads, each column with its own team separation (so each moves the
    score), two providers, and a match with no family row (a windows row only: it still enters the folds)."""
    rng = np.random.default_rng(7)
    rows = []
    for provider in ("skillcorner", "idsse"):
        for m in range(n_matches):
            for table, (_rows, cols) in cp.PROJECTIONS["d2_objective"].items():
                team = "team_a_id" if "team_a_id" in cols else "team_id"
                metrics = [c for c in cols if c.startswith("coord_")]
                for t in (1, 2):
                    values = {c: 0.5 + 0.1 * k * t + rng.normal(0, 0.05) for k, c in enumerate(metrics, 1)}
                    rows.append({"provider": provider, "match_id": f"{provider}-{m}", "variant": "base",
                                 "table": table, team: str(t), **values})  # fmt: skip
    rows.append({"provider": "idsse", "match_id": "idsse-lone", "variant": "base", "table": "windows"})
    return pd.DataFrame(rows)


def test_the_objective_reads_exactly_mains_frame_and_every_declared_column_matters():
    """Spec 6's oracle and mutation test for D2's objective projection: the member's read scores exactly what main
    scored on its combined level table; dropping any declared column changes the score (or fails the read)."""
    from scripts._coordination_corpus import concat_categorical

    frame = _objective_tables()

    def score(f: pd.DataFrame) -> str:
        mean, folds = d.reliability_over_folds(f, d.COORD_METHOD_FAMILIES, d.match_cv_splits(d._join_keys(f)))
        return json.dumps([mean, list(folds)])

    def run() -> str:
        return score(d.objective_frame(_members(d.BASELINE_LEVEL, [frame])[d.BASELINE_LEVEL]["base"]))

    assert invisible_drops("d2_objective", run, score(concat_categorical([frame]))) == set()


def test_a_level_reduce_decodes_each_unit_once_for_its_members(monkeypatch):
    """Spec 4.3: a level's reduce reads its units' blobs ONCE for every variant's member (not once per variant and
    table); the units' pairs and seconds are their own small reads."""
    decodes = []
    real = cp.table_from_parquet_bytes
    monkeypatch.setattr(cp, "table_from_parquet_bytes", lambda b, *a, **kw: decodes.append(a) or real(b, *a, **kw))
    frames = [_level_frame(d.BASELINE_LEVEL, None, n_matches=2).assign(match_id=f"m{i}") for i in range(3)]
    d._members_reduce({f"u{i}": _unit(f) for i, f in enumerate(frames)}, None)
    assert sum(1 for a in decodes if a and "table" in a[0]) == 3  # one member decode per unit, 14 variants


def test_the_joint_unit_applies_every_move_of_the_joint_point(monkeypatch):
    """Owner ruling 47: the joint pass prepares the match at the joint point's preparation moves and builds its ONE
    variant at its post-preparation moves on top -- the joint golden compares only what the confirmation records, so
    this pins the construction itself (a dropped post-preparation move once left the golden green)."""
    base, seen = d.CoordinationParams(), {}
    joint = {**d.BASELINE, "butterworth_cutoff_hz": 0.67, "welch_segment_s": 1.5}
    ctx = SimpleNamespace(upstream=lambda s: {"oat": {"joint_point": joint}, "derivation": {"derivation": {}}}[s])
    monkeypatch.setattr(d, "_artifact_base", lambda derivation: lambda provider: base)
    monkeypatch.setattr(
        d, "_tables_unit", lambda loaded, prep, variants=None: seen.update(prep=prep, variants=variants)
    )
    d._joint_work(SimpleNamespace(provider="idsse"), ctx)
    prep = d.apply_level(base, "butterworth_cutoff_hz", 0.67)
    assert seen == {"prep": prep, "variants": {"joint": d.apply_level(prep, "welch_segment_s", 1.5)}}
    assert prep != base and seen["variants"]["joint"] != prep  # both moves move something


def test_a_level_member_is_written_with_its_frame_alone(monkeypatch):
    """Spec 4.4: `level_members` drops a variant's per-table frames before it writes the member, so only the member's
    frame is held while it is written."""
    import weakref

    frames = [_level_frame(d.BASELINE_LEVEL, None, n_matches=2).assign(match_id=f"m{i}") for i in range(2)]
    blobs = cp.unit_blobs({f"u{i}": _unit(f) for i, f in enumerate(frames)})
    refs, alive, real_combine, real_blob = [], [], cp._combine, cp.blob_unit

    def combine(*a, **kw):  # the per-table frames that read_split yields
        out = real_combine(*a, **kw)
        refs.append(weakref.ref(out))
        return out

    def blob(frame):
        alive.append(sum(r() is not None for r in refs))
        return real_blob(frame)

    monkeypatch.setattr(cp, "_combine", combine)
    monkeypatch.setattr(cp, "blob_unit", blob)
    members = [variant for variant, _member in d.level_members(blobs)]
    assert len(alive) == len(members) > 1 and not any(alive)


def _candidate(param, value):
    params = dict(d.BASELINE)
    if param is not None:
        params[param] = float(value)
    return Candidate(id="c", params=params, program=None)


def test_objective_reads_the_deviating_level():
    # baseline level: low team separation; the cutoff=0.5 preparation level: high separation -> higher ICC.
    members = {
        **_members(d.BASELINE_LEVEL, [_pair_frame("skillcorner", 10, "base", sep=0.02)]),
        **_members("butterworth_cutoff_hz=0.5", [_pair_frame("skillcorner", 10, "base", sep=0.6)]),
    }
    obj = d.CoordinationReliabilityObjective(members)
    base_rel = obj.evaluate(_candidate(None, 0.0))["reliability"]
    dev_rel = obj.evaluate(_candidate("butterworth_cutoff_hz", 0.5))["reliability"]
    assert np.isfinite(base_rel) and np.isfinite(dev_rel)
    assert dev_rel > base_rel  # the deviating level's member -- higher separation -> higher ICC


def test_objective_reads_a_post_preparation_variant():
    # a post-preparation level is a variant of the BASELINE level, not its own level.
    base = _pair_frame("skillcorner", 10, "base", sep=0.02)
    wide = _pair_frame("skillcorner", 10, d.variant_label("welch_segment_s", 1.5), sep=0.6)
    obj = d.CoordinationReliabilityObjective(_members(d.BASELINE_LEVEL, [base, wide]))
    assert (
        obj.evaluate(_candidate("welch_segment_s", 1.5))["reliability"]
        > obj.evaluate(_candidate(None, 0.0))["reliability"]
    )


def test_a_missing_member_raises_fatal():
    obj = d.CoordinationReliabilityObjective(_members(d.BASELINE_LEVEL, [_pair_frame("skillcorner", 10, "base", 0.3)]))
    with pytest.raises(FatalEvaluationError, match="no layer-a member"):
        obj.evaluate(_candidate("butterworth_cutoff_hz", 0.5))  # no member for this preparation level


# --------------------------------------------------------------------------- an unscoreable level (owner ruling 57)
def _without_coherence(frame: pd.DataFrame, variant: str) -> pd.DataFrame:
    """``frame`` with no finite coherence value in ``variant``'s rows: the Welch levels cannot be scored there (the
    full corpus at step 6: no window holds a segment of 1.5 x the derived length)."""
    out = frame.copy()
    out.loc[out["variant"] == variant, "coord_coh_band_mean"] = np.nan
    return out


def test_an_unscoreable_level_scores_the_grid_librarys_penalty_and_keeps_its_nan_folds():
    """Owner ruling 57: a level whose affected families give no finite value in any fold is a degenerate candidate,
    not a broken evaluation. Its recorded score is `ruthless.guards`' penalty, its folds stay NaN, and the record
    carries the mark."""
    variant = d.variant_label("welch_segment_s", 1.5)
    wide = _without_coherence(_pair_frame("skillcorner", 10, variant, sep=0.6), variant)
    obj = d.CoordinationReliabilityObjective(
        _members(d.BASELINE_LEVEL, [_pair_frame("skillcorner", 10, "base", sep=0.3), wide])
    )
    metrics = obj.evaluate(_candidate("welch_segment_s", 1.5))
    folds = [v for k, v in metrics.items() if k.startswith("fold_")]
    assert metrics["reliability"] == penalty_metrics("reliability", Direction.MAXIMIZE)["reliability"]
    assert folds and np.isnan(folds).all() and metrics[d.UNSCOREABLE] == 1.0
    scored = obj.evaluate(_candidate(None, 0.0))  # non-vacuity: the baseline of the same members has a score
    assert np.isfinite(scored["reliability"]) and d.UNSCOREABLE not in scored


def test_an_unscoreable_baseline_stays_a_fatal_evaluation():
    """Every level is compared with the baseline: without a baseline score the sweep has no meaning."""
    base = _pair_frame("skillcorner", 10, "base", sep=0.3)
    base[[c for c in base.columns if c.startswith("coord_")]] = np.nan
    obj = d.CoordinationReliabilityObjective(_members(d.BASELINE_LEVEL, [base]))
    with pytest.raises(FatalEvaluationError, match="the baseline has no finite fold"):
        obj.evaluate(_candidate(None, 0.0))


def test_a_marked_level_is_never_a_selection_candidate():
    """The mark, not the size of the penalty, keeps the level out: a marked record with the best score of its
    parameter is still not selected."""
    history = _history("welch_segment_s", moved_gain=0.20)
    assert d.select_per_parameter(history)["welch_segment_s"].moved is True  # non-vacuity: unmarked, it moves
    history[-1].metrics[d.UNSCOREABLE] = 1.0
    selection = d.select_per_parameter(history)["welch_segment_s"]
    assert selection.moved is False
    assert d.unscoreable_levels(history) == {"welch_segment_s": [float(d.SWEEP["welch_segment_s"][-1])]}


# --------------------------------------------------------------------------- selection (ADR-060)
def _history(param, moved_gain):
    base = SimpleNamespace(
        candidate=SimpleNamespace(params=dict(d.BASELINE)),
        metrics={"reliability": 0.5, **{f"fold_{i:02d}": 0.5 for i in range(5)}},
    )
    hist = [base]
    for value in d.SWEEP[param]:
        if np.isclose(value, d.BASELINE[param]):
            continue
        params = dict(d.BASELINE)
        params[param] = float(value)
        gain = moved_gain if np.isclose(value, d.SWEEP[param][-1]) else 0.0
        hist.append(
            SimpleNamespace(
                candidate=SimpleNamespace(params=params),
                metrics={"reliability": 0.5 + gain, **{f"fold_{i:02d}": 0.5 + gain for i in range(5)}},
            )
        )
    return hist


def test_selection_moves_only_beyond_noise_floor():
    moved = d.select_per_parameter(_history("welch_segment_s", moved_gain=0.20))["welch_segment_s"]
    assert moved.moved is True  # a clear, tight gain clears the effect floor and the paired SE
    stuck = d.select_per_parameter(_history("welch_segment_s", moved_gain=0.0005))["welch_segment_s"]
    assert stuck.moved is False  # a gain below MIN_EFFECT_SIZE does not move


# --------------------------------------------------------------------------- confirmation gate
def test_confirmation_gate_requires_both_reliability_and_hypotheses():
    all_pass = {h: {"pass": True} for h in ("H1", "H2", "H3", "H4", "H5", "H7")}
    one_fail = {**all_pass, "H4": {"pass": False}}
    assert d._confirm_gate(True, all_pass) is True
    assert d._confirm_gate(True, one_fail) is False  # hypotheses fail
    assert d._confirm_gate(False, all_pass) is False  # not moved
    assert d._confirm_gate(False, one_fail) is False


# --------------------------------------------------------------------------- C27 objective identity + stores
def test_objective_id_changes_when_any_generation_changes():
    a = d.objective_id_for(["layer_a__baseline.parquet", "layer_a__x.parquet"])
    b = d.objective_id_for(["layer_a__baseline.parquet", "layer_a__y.parquet"])
    assert a != b and a.startswith("calibrate_coordination:")
    assert d.objective_id_for(["b", "a"]) == d.objective_id_for(["a", "b"])  # order-insensitive


def test_objective_id_and_contract_track_the_objective_DEFINITION(monkeypatch):
    # A-33: the C27 store id and the input_contract must move when the objective's DEFINITION changes -- the columns it
    # reads (_FAMILY_COLUMNS) or its arithmetic (the fold scheme / ICC weighting, carried by OBJECTIVE_VERSION) -- or an
    # objective edit silently resumes a store scored under the old definition (the generation tokens would not notice).
    toks = ["layer_a__baseline.parquet"]
    base_id = d.objective_id_for(toks)
    base_ic = d.input_contract()["digest"]
    assert base_id.startswith("calibrate_coordination:")

    monkeypatch.setattr(d, "OBJECTIVE_VERSION", d.OBJECTIVE_VERSION + "-edit")
    assert d.objective_id_for(toks) != base_id
    assert d.input_contract()["digest"] != base_ic
    monkeypatch.undo()

    edited = {**d._FAMILY_COLUMNS, "relative_phase": ("pair", "team_a_id", ("coord_rp_resultant_length",))}
    monkeypatch.setattr(d, "_FAMILY_COLUMNS", edited)
    assert d.objective_id_for(toks) != base_id  # an edit to which columns define reliability moves the id
    assert d.input_contract()["digest"] != base_ic


def test_dirty_tree_oat_id_never_resumes(tmp_path):
    # C4 (the one D21 identity rule): a dirty-tree id carries a per-call nonce and opens a FRESH store.
    clean = d.objective_id_for(["t"], prov=_CLEAN)
    one, two = d.objective_id_for(["t"], prov=_DIRTY), d.objective_id_for(["t"], prov=_DIRTY)
    assert clean == d.objective_id_for(["t"]) and one != two and one.startswith(clean)
    assert store_path_for(tmp_path / "grid_oat.db", clean) == str(tmp_path / "grid_oat.db")
    assert store_path_for(tmp_path / "grid_oat.db", one) != store_path_for(tmp_path / "grid_oat.db", two)


def test_oat_and_confirm_use_different_store_paths(tmp_path):
    store = d.oat_config(str(tmp_path / "grid_oat.db"), "id").store
    assert store is not None
    oat = store.path
    # _joint_point_score builds a grid_confirm.db store; assert the two paths differ.
    assert oat.endswith("grid_oat.db")
    assert str(tmp_path / "grid_confirm.db") != oat


def test_resume_from_store_skips_evaluated_points(tmp_path):
    cfg = d.oat_config(str(tmp_path / "resume.db"), "same-id")
    GridSearchStrategy(cfg).run(_ConstObjective(), backend=InProcessBackend())
    second = GridSearchStrategy(cfg).run(_ConstObjective(), backend=InProcessBackend())
    assert second.diagnostics["n_from_store"] == second.diagnostics["n_unique"]  # everything replayed from the store


# --------------------------------------------------------------------------- the stages over planted members
def _level_frame(level: str, high_variant: str | None, n_matches: int = 10) -> pd.DataFrame:
    """One layer-a level's metric table: the baseline carries every post-preparation variant (spec 8.4)."""
    if level != d.BASELINE_LEVEL:
        return _pair_frame("skillcorner", n_matches, "base", sep=(0.6 if level == high_variant else 0.05))
    variants = ["base"] + [
        d.variant_label(p, float(v))
        for p in d.POST_PREPARATION_PARAMS
        for v in d.SWEEP[p]
        if not np.isclose(v, d.BASELINE[p])
    ]
    return pd.concat(
        [_pair_frame("skillcorner", n_matches, var, sep=(0.6 if var == high_variant else 0.05)) for var in variants],
        ignore_index=True,
    )


class _Ctx:
    """What `_oat` and `_confirm` read of the stage runner: upstream results, unit summaries, provenance and the
    corpus label the launcher gave (`--corpus-visibility`, owner ruling 74)."""

    def __init__(self, upstream: dict, prov=_CLEAN) -> None:
        self._up, self.prov = upstream, prov
        self.params = {"corpus_visibility": "public"}

    def upstream(self, name):
        return self._up[name]

    def summary(self, name) -> dict:
        return {"n_units": 10, "n_failed": 0, "n_excluded": 0}


_DERIVATION = {"pooled": dict(cg.INTERIM_BASE), "providers": {"skillcorner": dict(cg.INTERIM_BASE)}}


def _run(high_variant: str | None = None, without_coherence: str | None = None) -> Mapping[str, bytes]:
    """Every level's reduce over planted units, then the stages ``oat`` and ``confirm``: the confirm's files.
    ``without_coherence``: a baseline variant whose rows hold no finite coherence value."""
    frames = {level: _level_frame(level, high_variant) for level in d.preparation_levels()}
    if without_coherence is not None:
        frames[d.BASELINE_LEVEL] = _without_coherence(frames[d.BASELINE_LEVEL], without_coherence)
    up: dict = {d._stage_name(level): d._members_reduce({"u": _unit(frame)}, None) for level, frame in frames.items()}
    up["derivation"] = {"derivation": _DERIVATION, "sha256": "d" * 64}
    ctx = _Ctx(up)
    up["oat"] = d._oat("only", ctx)
    up["joint"] = d._members_reduce({}, None)  # no unit: the joint is a precomputed level
    return d._confirm("only", ctx).files


def test_calibration_artifact_fields_and_fallback():
    files = _run(high_variant=None)  # no level clearly beats baseline -> no move -> fallback
    art = json.loads(files["calibration.json"])
    assert set(art) >= {
        "selections",
        "joint_point",
        "confirmation",
        "hypotheses",
        "objective_ids",
        "moved_multipliers",
        "fallback_reason",
        "input_contract",
        "run_commit",
        "derivation_sha256",
        "population",
        "stage_seconds",
        "corpus_visibility",
    }
    assert art["corpus_visibility"] == "public"  # ADR-038: the label the launcher computed, stamped (ruling 74)
    assert art["confirmation"]["gate_cleared"] is False and art["fallback_reason"]  # Tier-B stands, reason recorded
    assert art["derivation_sha256"] == "d" * 64 and set(art["population"]) == set(d.preparation_levels())
    # on a fallback the generated module is exactly D1's (the Tier-B values stand)
    assert files[d.GENERATED_ARTIFACT].decode("utf-8") == cg.render_generated_params(_DERIVATION, None)


def test_the_sweep_finishes_past_an_unscoreable_level_and_lists_it():
    """Owner ruling 57: the stages ``oat`` and ``confirm`` finish (main stopped with a fatal error), calibration.json
    lists the level under ``unscoreable``, and the parameter does not move to it. Without such a level the list is
    empty, and the key is there."""
    art = json.loads(_run(without_coherence=d.variant_label("welch_segment_s", 1.5))["calibration.json"])
    assert art["unscoreable"] == {"welch_segment_s": [1.5]}
    assert art["selections"]["welch_segment_s"]["selected"]["params"]["welch_segment_s"] != 1.5
    assert art["joint_point"]["welch_segment_s"] == d.BASELINE["welch_segment_s"]
    assert json.loads(_run()["calibration.json"])["unscoreable"] == {}


def test_confirm_regenerates_params_when_gate_clears(monkeypatch):
    # unit-isolate the reliability leg of the confirm gate from the hypothesis leg
    monkeypatch.setattr(d, "gated_pass", lambda results: True)
    files = _run(high_variant=d.variant_label("welch_segment_s", 1.5))  # welch=1.5 clearly wins
    art = json.loads(files["calibration.json"])
    assert art["confirmation"]["gate_cleared"] is True
    assert art["moved_multipliers"] == {"welch_segment_s": {"multiplier": 1.5}}
    generated = files[d.GENERATED_ARTIFACT].decode("utf-8")
    assert generated == cg.render_generated_params(_DERIVATION, art["moved_multipliers"])
    assert generated != cg.render_generated_params(_DERIVATION, None)  # non-vacuity: the move reached the module


def test_the_toy_derivation_hashes_as_the_golden_records_it_on_every_os(tmp_path):
    """D2's golden records the sha256 of the toy's derivation.json (``derivation_sha256``): the toy writes it with LF
    on every OS, so the golden holds on Windows too (text mode wrote CRLF there). Not a golden
    test: every CI leg, Windows included, runs it."""
    from scripts import _toy_corpora as toys

    toys._calibration_toy(tmp_path)
    raw = (tmp_path / "_campaign" / toys.COORD_TOY_D1_RUN / "derivation.json").read_bytes()
    golden = pathlib.Path(__file__).parent / "goldens" / "calibrate_coordination" / "calibration.json"
    assert hashlib.sha256(raw).hexdigest() == json.loads(golden.read_text(encoding="utf-8"))["derivation_sha256"]


def test_the_derivation_stage_refuses_without_the_declared_artifact(monkeypatch):
    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV

    monkeypatch.delenv(CAMPAIGN_INPUTS_ENV, raising=False)
    with pytest.raises(SystemExit, match=r"derivation\.json"):
        d._derivation("only", None)


def test_the_oat_id_moves_when_any_members_content_changes():
    # the id digests what the stores READ, so a regenerated member can never resume stale scores.
    members = {d.BASELINE_LEVEL: {"base": b"a", "v": b"b"}, "x": {"base": b"c"}}
    first = d.objective_id_for(d._member_tokens(members))
    assert d.objective_id_for(d._member_tokens({k: dict(v) for k, v in members.items()})) == first  # stable
    assert d.objective_id_for(d._member_tokens({**members, "x": {"base": b"C"}})) != first


def test_the_joint_point_reads_its_precomputed_member_or_the_joint_pass():
    members = {level: {"base": level.encode()} for level in d.preparation_levels()}
    members[d.BASELINE_LEVEL] = {"base": b"base", d.variant_label("welch_segment_s", 1.5): b"welch"}
    ctx = _Ctx({"joint": FileSet({d._member_name("joint"): b"joint", "units.json": b"{}"})})
    point = dict(d.BASELINE)
    assert d._joint_member(point, members, ctx) == b"base"  # nothing moved: the baseline
    assert d._joint_member({**point, "welch_segment_s": 1.5}, members, ctx) == b"welch"  # one post-prep: a variant
    assert d._joint_member({**point, "butterworth_cutoff_hz": 0.5}, members, ctx) == b"butterworth_cutoff_hz=0.5"
    two = {**point, "butterworth_cutoff_hz": 0.5, "welch_segment_s": 1.5}
    assert d._joint_member(two, members, ctx) == b"joint"  # >= 2 moved: the joint pass


def test_the_joint_pass_lists_units_only_when_the_joint_moves_two_or_more(monkeypatch):
    joint = next(s for s in d.PIPELINE.stages if s.name == "joint")
    assert isinstance(joint, ItemStage)
    monkeypatch.setattr(d, "staged_refs", lambda ctx: ["ref"])
    assert joint.refs(cast("RunContext", _Ctx({"oat": {"needs_joint_pass": False}}))) == []
    assert joint.refs(cast("RunContext", _Ctx({"oat": {"needs_joint_pass": True}}))) == ["ref"]


def test_input_contract_declared_and_written():
    ic = d.input_contract()
    assert ic["driver"] == "calibrate_coordination" and len(ic["digest"]) == 64


def test_fallback_reason_names_the_actual_cause():
    # A-56: the fallback reason must distinguish WHY Tier-B stands, not blanket "gate not cleared".
    passing = {"H1": {"pass": True}}
    failing = {"H1": {"pass": False}}
    assert d._fallback_reason(True, True, passing, gate=True) is None  # gate cleared
    assert "no OAT level improved" in (d._fallback_reason(False, False, failing, gate=False) or "")  # nothing moved
    assert "joint candidate did not beat" in (d._fallback_reason(True, False, passing, gate=False) or "")  # joint lost
    assert "hypotheses gate did not pass" in (
        d._fallback_reason(True, True, failing, gate=False) or ""
    )  # hypotheses failed
