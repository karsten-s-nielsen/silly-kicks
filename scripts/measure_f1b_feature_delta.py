"""Measure the F1b float32-storage feature delta, per bundled frame-geometry model.

ADR-106 stores tracking-frame coordinates as float32 and computes in float64 (every kernel
upcasts the coord slice at its boundary). The storage rounding is a deterministic ~1e-5 m error
that is far below sensor precision but ABOVE the trained-model feature contract's atol=1e-6 -- so
it is a real feature-value change and a real retrain trigger. This driver measures that change.

For each frame-geometry model it runs the model's shared train/serve feature extractor on the SAME
real match twice -- once with float64 coordinates, once with the coordinates rounded to float32
storage -- and reports, per feature, the max and mean absolute delta plus the fraction of rows whose
delta exceeds atol=1e-6. It answers three questions the F1b retrain decision needs numbers for:

1. The drift is BOUNDED at storage-eps (a sanity check on the float32-storage/float64-compute design).
2. The drift EXCEEDS atol=1e-6 (which is what makes the retrain necessary, not optional).
3. gk_completion was FRAME-GEOMETRY, not action-only (its `dest_defender_density` read frame positions): the
   committed 179-match result settled that. gk_completion left with the xT-GK v1 retirement (ADR-121), so this
   driver measures the five frame-geometry models of `_MODEL_ADAPTERS` and no longer that one.

THE FRAMES (owner ruling 17, refit 4.144.0). The measurement needs frames STORED as float64: a float32-stored corpus
cannot expose the rounding (its baseline arm is already rounded), and the staged tracking corpus is float32 since
ADR-106. So each unit builds its match from the staged RAW idsse files (``raw_provider``) with the loader's own
`_build_match`, inside `float64_frame_storage`: a measurement-only patch of the library's ONE frame storage value
(``schema.FRAME_FLOAT_STORAGE_DTYPE``), in this process only, for the build only. The float32 arm then casts the
library's float storage columns (``schema.FRAME_FLOAT_STORAGE_COLUMNS``) to the unpatched value. The corpus is the 7
public IDSSE matches the dataset holds -- not the 179 matches of three providers behind the committed result
(``docs/research/f1b_float32/metrics.json``, commit b62c1f24), which stays the record of the retrain decision; the
output says so (``corpus``).

The two arms are aligned by a stable per-row KEY (each adapter returns ``(features, keys)``), matched
by inner join -- NOT by row position. The coord-selection-sensitive models (xshot/xcross via the
attacking-third gate, receiver via link_actions_to_frames) can select slightly different frame SETS
under float32 vs float64; a positional comparison would then subtract different frames and report a
spurious delta. The per-feature delta is measured over the COMMON keys; rows present in only one arm
are reported separately as ``selection_instability`` (they are a domain-filter flip, not a
feature-value change).

An ADR-128 pipeline (refit 4.144.0, the HF move): one unit per idsse match with all its build files; the unit's
result is its LONG-format rows -- one ``status="selection"`` row per model carrying the only-in-one-arm counts, then
one ``status="ok"`` row per (model, feature); the report sums them (``f1b_feature_delta.parquet``, ``metrics.json``).
Only the FAITHFUL (superset) feature set is measured per model: a position_only set drops one velocity feature and
shares every other feature's delta exactly, so measuring the superset covers both.

    python -m scripts.measure_f1b_feature_delta --dataset raw_provider --run-all --out <dir>
"""

from __future__ import annotations

import contextlib
import io
import json
from collections.abc import Iterator

import numpy as np
import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

#: The trained-model feature-contract tolerance (silly_kicks/tracking/_feature_contract.py). A per-row
#: delta above this is a contract-relevant change; the fraction above it justifies the retrain.
_ATOL = 1e-6

#: SPADL shot action type names xShot labels/curates on (build_xshot_labels default).
_SHOT_TYPES = ("shot", "shot_penalty", "shot_freekick")

#: The raw idsse files a unit builds its match from (`_raw_build._build_match`).
_ROLES = ("events", "metadata", "tracking")


@contextlib.contextmanager
def float64_frame_storage() -> Iterator[None]:
    """Measurement-only (owner ruling 17): the library's ONE frame storage value set to float64 for the duration, in
    this process. Every storage cast reads ``schema.FRAME_FLOAT_STORAGE_DTYPE`` at call time, so frames built inside
    are float64 throughout; the library ships no switch, and the value is restored on exit."""
    from silly_kicks.tracking import schema

    stored = schema.FRAME_FLOAT_STORAGE_DTYPE
    schema.FRAME_FLOAT_STORAGE_DTYPE = "float64"
    try:
        yield
    finally:
        schema.FRAME_FLOAT_STORAGE_DTYPE = stored


def _assert_float64_coords(frames: pd.DataFrame, key: str) -> None:
    """A float32-stored frame cannot expose the rounding -- its baseline arm is already rounded. Every storage column
    the build holds (``schema.FRAME_FLOAT_STORAGE_COLUMNS``) must be float64."""
    from silly_kicks.tracking.schema import FRAME_FLOAT_STORAGE_COLUMNS

    for c in sorted(FRAME_FLOAT_STORAGE_COLUMNS):
        if c in frames.columns and frames[c].dtype != np.float64:
            raise RuntimeError(
                f"{key}: coordinate '{c}' is {frames[c].dtype}, not float64: the float64 storage patch did not reach "
                "the build (a storage cast that does not read schema.FRAME_FLOAT_STORAGE_DTYPE)"
            )


def _subsample_frames(frames: pd.DataFrame, fps: float = 1.0) -> pd.DataFrame:
    """Keep every step-th unique frame_id per (game_id, period_id), step = round(frame_rate/fps).

    The ghost models train on frames subsampled to ~1 fps (`prepare_ghost_gk_training_data` does this
    internally; `train_ghost_outfield` does it before extraction). Measuring the delta at full fps would
    (a) cost ~25x and (b) score frames the model never trains on. The keep is by frame_id, so the float64
    and float32 arms select the SAME frames and align row-for-row.
    """
    if fps <= 0 or "frame_rate" not in frames.columns or not len(frames):
        return frames
    fr = float(frames["frame_rate"].iloc[0])
    if fr <= 0:
        return frames
    step = max(1, round(fr / fps))
    if step == 1:
        return frames
    uniq = (
        frames[["game_id", "period_id", "frame_id"]].drop_duplicates().sort_values(["game_id", "period_id", "frame_id"])
    )
    keep = uniq[(uniq.groupby(["game_id", "period_id"]).cumcount() % step == 0).to_numpy()]
    return frames.merge(keep, on=["game_id", "period_id", "frame_id"], how="inner")


def _arm(frames: pd.DataFrame, dtype: str) -> pd.DataFrame:
    """A copy of `frames` with the library's float storage columns (``schema.FRAME_FLOAT_STORAGE_COLUMNS``) cast to
    `dtype`.

    The float32 arm mirrors F1b storage; every extractor then upcasts the slice to float64 at its
    kernel boundary (ADR-106), so the measured delta is exactly the storage-rounding effect.
    """
    from silly_kicks.tracking.schema import FRAME_FLOAT_STORAGE_COLUMNS

    target = np.dtype(dtype)  # a DtypeObj; bare `str` is not an astype overload under pandas-stubs
    out = frames.copy()
    for c in sorted(FRAME_FLOAT_STORAGE_COLUMNS):
        if c in out.columns:
            out[c] = out[c].astype(target)
    return out


# --------------------------------------------------------------------------------------------
# Per-model feature adapters: each returns ``(features, keys)`` for one match's frames + actions, or
# None. ``keys`` is a per-row identity DataFrame ROW-ALIGNED to ``features``. The driver compares the
# two arms by KEY (inner-join), NOT by row position: the coord-selection-sensitive models (xshot /
# xcross via the attacking-third gate; receiver via link_actions_to_frames) can select slightly
# different frame SETS under float32 vs float64, so a positional row-for-row comparison would subtract
# DIFFERENT frames and report a spurious delta (the float32-storage feature delta is measured on the
# COMMON keys; rows present in only one arm are counted separately as selection-instability).


def _feat_xshot(frames, actions, home_team_id):
    from silly_kicks.tracking._xshot_occurrence import XSHOT_FEATURE_NAMES_FAITHFUL, prepare_xshot_training_data

    if actions is None:
        return None
    feats, _y, _g, keys = prepare_xshot_training_data(
        frames, actions, home_team_id=home_team_id, feature_set="faithful", return_keys=True
    )
    if len(feats) == 0:
        return None
    return feats[list(XSHOT_FEATURE_NAMES_FAITHFUL)], keys[["game_id", "period_id", "frame_id"]]


def _feat_xcross(frames, actions, home_team_id):
    from silly_kicks.tracking._xcross_attempt import XCROSS_FEATURE_NAMES_FAITHFUL, prepare_xcross_training_data

    if actions is None:
        return None
    # return_meta=True surfaces the row-aligned frame index (game_id/period_id/frame_id); the box-detail
    # columns it also carries are ignored -- only the selected-frame key is needed here.
    feats, _y, _g, meta = prepare_xcross_training_data(
        frames, actions, home_team_id=home_team_id, feature_set="faithful", return_meta=True
    )
    if len(feats) == 0:
        return None
    return feats[list(XCROSS_FEATURE_NAMES_FAITHFUL)], meta[["game_id", "period_id", "frame_id"]]


def _feat_ghost_gk(frames, actions, home_team_id):
    from silly_kicks.tracking._ghost_gk import GHOST_GK_FEATURE_NAMES, prepare_ghost_gk_training_data

    # The DEFAULT return is (features, labels); only return_meta=True appends the row-aligned `meta`
    # carrying the identity columns. Unpacking the 2-tuple as (feats, meta) made `meta` the labels
    # frame -> KeyError on every match, recorded as a status row (combined-cycle Phase B).
    feats, _labels, meta = prepare_ghost_gk_training_data(
        frames, home_team_id=home_team_id, actions=actions, feature_set="faithful", return_meta=True
    )
    if len(feats) == 0:
        return None
    return feats[list(GHOST_GK_FEATURE_NAMES)], meta[["game_id", "period_id", "frame_id", "gk_team_id"]]


def _feat_ghost_outfield(frames, actions, home_team_id):
    from silly_kicks.tracking._ball_carrier import DEFAULT_CARRIER_PARAMS, infer_ball_carrier
    from silly_kicks.tracking._ghost_outfield import GHOST_OUTFIELD_FEATURE_NAMES, _extract_all_ghost_outfield_features

    if actions is None:
        return None
    frames = _subsample_frames(frames, fps=1.0)  # the training regime; infer_ball_carrier on full fps is ~25x cost
    carrier = None
    if "team_in_possession" not in frames.columns:
        c = infer_ball_carrier(frames, **dict(DEFAULT_CARRIER_PARAMS))  # type: ignore[arg-type]  # kwargs unpack of the carrier-params dict
        carrier = c[["game_id", "period_id", "frame_id", "ball_carrier_team_id"]]
    data = _extract_all_ghost_outfield_features(
        frames, actions, home_team_id=home_team_id, feature_set="faithful", carrier=carrier, both_teams=True
    )
    if len(data) == 0:
        return None
    key_cols = [c for c in ("game_id", "period_id", "frame_id", "team_id", "player_id") if c in data.columns]
    keys = data[key_cols].copy()
    # A slot can be empty (player_id NaN) or otherwise repeat; a per-key cumcount makes the identity unique.
    keys["_slot"] = keys.groupby(key_cols, dropna=False).cumcount()
    return data[list(GHOST_OUTFIELD_FEATURE_NAMES)], keys


def _feat_receiver(frames, actions, home_team_id):
    """One row per (pass, teammate): the public positions-only receiver features, keyed by
    ``(action_id, candidate_id)``.

    Passes are linked to their pre-pass frame via `link_actions_to_frames`; the per-pass extractor is
    the shared serve/train entry (`receiver_candidate_features`), so this is the model's real feature.
    """
    from silly_kicks.tracking._receiver import _PUBLIC_COLS, receiver_candidate_features
    from silly_kicks.tracking.utils import link_actions_to_frames

    if actions is None:
        return None
    passes = actions[actions.get("type_name", pd.Series(index=actions.index, dtype=object)) == "pass"]
    if len(passes) == 0:
        return None
    from silly_kicks.tracking._link_identity import linked_frame_rows

    links, _report = link_actions_to_frames(passes, frames, on_low_coverage="ignore")
    # each pass reads its OWN game's frame BY POSITION (spec 2026-11-08 tracking-batch section 4.9 W9.4, R8)
    frames_of = linked_frame_rows(passes, frames, links)
    feat_rows = []
    key_rows = []
    for row, (_, action) in enumerate(passes.iterrows()):
        frame = frames_of[row]
        if frame.empty:
            continue
        feats = receiver_candidate_features(action, frame, feature_set="public")
        if len(feats):
            feat_rows.append(feats[list(_PUBLIC_COLS)])
            key_rows.append(
                pd.DataFrame({"action_id": action["action_id"], "candidate_id": feats["candidate_id"].to_numpy()})
            )
    if not feat_rows:
        return None
    return pd.concat(feat_rows, ignore_index=True), pd.concat(key_rows, ignore_index=True)


_MODEL_ADAPTERS = {
    "xshot": _feat_xshot,
    "xcross": _feat_xcross,
    "ghost_gk": _feat_ghost_gk,
    "ghost_outfield": _feat_ghost_outfield,
    "receiver": _feat_receiver,
}

_SHARD_SCHEMA_VERSION = "f1b-feature-delta-2"  # bumped: key-aligned comparison + selection-instability counts
_EMITTED_SHARD_COLUMNS = (
    "match_key",
    "model",
    "feature",
    "status",
    "n_rows",
    "sum_abs",
    "max_abs",
    "n_gt_atol",
    "n_only_f64",
    "n_only_f32",
)


def _delta_rows(match_key: str, model: str, adapter, frames_f64, frames_f32, actions, home) -> list[dict]:
    """Per-feature delta rows for one (match, model), KEY-ALIGNED across the two arms.

    Each adapter returns ``(features, keys)``; the two arms are matched by an inner join on ``keys``,
    not by row position, so a coord-driven selection flip cannot masquerade as a feature delta. Emits
    one ``status="selection"`` row carrying the only-in-one-arm counts (``n_only_f64``/``n_only_f32``),
    then one ``status="ok"`` row per feature with the delta over the COMMON keys. Single status row on
    empty / error / duplicate-or-mismatched keys.
    """

    def _status(status: str) -> list[dict]:
        return [
            dict(
                match_key=match_key,
                model=model,
                feature="",
                status=status,
                n_rows=0,
                sum_abs=0.0,
                max_abs=0.0,
                n_gt_atol=0,
                n_only_f64=0,
                n_only_f32=0,
            )
        ]

    try:
        r64 = adapter(frames_f64, actions, home)
        r32 = adapter(frames_f32, actions, home)
    except Exception as exc:  # a per-model extractor failure must not abort the corpus pass
        return _status(f"error:{type(exc).__name__}")
    if r64 is None or r32 is None:
        return _status("empty")
    f64, k64 = r64
    f32, k32 = r32
    if len(f64) == 0 or len(f32) == 0:
        return _status("empty")
    if list(k64.columns) != list(k32.columns):
        return _status("key_schema_mismatch")

    # Per-row identity tuples. NaN is filled to a sentinel so an empty-slot key (e.g. ghost_outfield's
    # NaN player_id) self-matches across arms; ids are NOT cast between arms, so identical keys give
    # identical tuples. Match by KEY, not by row position (works for any key width, incl. 1 column).
    kk64 = k64.reset_index(drop=True).fillna("__NA__")
    kk32 = k32.reset_index(drop=True).fillna("__NA__")
    key64 = [tuple(r) for r in kk64.to_numpy()]
    key32 = [tuple(r) for r in kk32.to_numpy()]
    if len(set(key64)) != len(key64) or len(set(key32)) != len(key32):
        return _status("dup_keys")  # a non-unique key would make the join ambiguous -- fail honestly
    set32 = set(key32)
    pos32 = {k: i for i, k in enumerate(key32)}
    sel_f64 = [i for i, k in enumerate(key64) if k in set32]  # common keys, in f64 order
    n_only_f64 = len(key64) - len(sel_f64)
    n_only_f32 = len(key32) - len(sel_f64)
    if not sel_f64:
        return _status("no_common_keys")
    n_common = len(sel_f64)
    a = f64.reset_index(drop=True).iloc[sel_f64].reset_index(drop=True)
    b = f32.reset_index(drop=True).iloc[[pos32[key64[i]] for i in sel_f64]].reset_index(drop=True)

    out: list[dict] = [
        dict(
            match_key=match_key,
            model=model,
            feature="",
            status="selection",
            n_rows=n_common,
            sum_abs=0.0,
            max_abs=0.0,
            n_gt_atol=0,
            n_only_f64=n_only_f64,
            n_only_f32=n_only_f32,
        )
    ]
    for col in f64.columns:
        av = a[col].to_numpy(dtype="float64")
        bv = b[col].to_numpy(dtype="float64")
        both_finite = np.isfinite(av) & np.isfinite(bv)
        d = np.abs(av[both_finite] - bv[both_finite])
        out.append(
            dict(
                match_key=match_key,
                model=model,
                feature=str(col),
                status="ok",
                n_rows=int(d.size),
                sum_abs=float(d.sum()),
                max_abs=float(d.max()) if d.size else 0.0,
                n_gt_atol=int((d > _ATOL).sum()),
                n_only_f64=0,
                n_only_f32=0,
            )
        )
    return out


def _with_type_name(actions: pd.DataFrame | None) -> pd.DataFrame | None:
    """Restore the canonical SPADL ``type_name`` column from ``type_id`` when absent.

    tc3 shards store ``type_id`` only (space), but the extractors' domain filters key on
    ``type_name`` (shot/cross/pass/goalkick). The mapping is the single-sourced spadl config table.
    """
    if actions is None or "type_name" in actions.columns or "type_id" not in actions.columns:
        return actions
    import silly_kicks.spadl.config as spadlconfig

    names = dict(spadlconfig.actiontypes_df().itertuples(index=False, name=None))
    out = actions.copy()
    out["type_name"] = out["type_id"].map(names)
    return out


def _aggregate(combined: pd.DataFrame) -> dict:
    """Corpus per-(model, feature) rollup from summed counts (a mean of per-match means is wrong)."""
    ok = combined[combined["status"] == "ok"]
    models: dict[str, dict] = {}
    for model in sorted(combined["model"].unique()):
        m_ok = ok[ok["model"] == model]
        features: dict[str, dict] = {}
        for feat in sorted(m_ok["feature"].unique()):
            f = m_ok[m_ok["feature"] == feat]
            n = int(f["n_rows"].sum())
            features[feat] = {
                "n_rows": n,
                "mean_abs_delta": float(f["sum_abs"].sum() / n) if n else 0.0,
                "max_abs_delta": float(f["max_abs"].max()) if len(f) else 0.0,
                "frac_gt_atol": float(f["n_gt_atol"].sum() / n) if n else 0.0,
                "n_gt_atol": int(f["n_gt_atol"].sum()),
            }
        max_over_features = max((v["max_abs_delta"] for v in features.values()), default=0.0)
        moved = sorted(k for k, v in features.items() if v["max_abs_delta"] > _ATOL)
        unmoved = sorted(k for k, v in features.items() if v["max_abs_delta"] <= _ATOL)
        m_all = combined[combined["model"] == model]
        statuses = m_all["status"].value_counts().to_dict()
        # Selection-instability: rows selected in only ONE arm (a float32-driven domain-filter flip),
        # summed over the per-match `selection` rows. Kept SEPARATE from the per-feature delta so an
        # alignment artifact can never inflate a feature's max|delta| (the reason this driver was fixed).
        sel = m_all[m_all["status"] == "selection"]
        only_f64 = int(sel["n_only_f64"].sum())
        only_f32 = int(sel["n_only_f32"].sum())
        n_common = int(sel["n_rows"].sum())
        denom = only_f64 + only_f32 + n_common
        models[model] = {
            "max_abs_delta_over_features": max_over_features,
            "moved_features": moved,
            "unmoved_features": unmoved,
            "features": features,
            "match_status_counts": {str(k): int(v) for k, v in statuses.items()},
            "selection_instability": {
                "n_only_f64": only_f64,
                "n_only_f32": only_f32,
                "n_common": n_common,
                "frac": float((only_f64 + only_f32) / denom) if denom else 0.0,
            },
        }
    return models


def _refuse_unmeasured_models(models: dict) -> None:
    """Refuse an artifact in which some model ERRORED on every match it was run on.

    A per-match extractor failure is recorded as a status row so one bad match cannot cost the corpus
    pass, which also lets a model that fails EVERYWHERE pass silently: MEASURED (combined-cycle Phase B)
    ghost_gk recorded `error:KeyError` on all 179 matches while the run reported `n_failed 0` and a
    metrics.json describing six models. A model with any non-error status (ok, selection, empty) was
    measured or legitimately empty and is kept.
    """
    unmeasured = {
        name: m["match_status_counts"]
        for name, m in models.items()
        if m["match_status_counts"] and all(s.startswith("error:") for s in m["match_status_counts"])
    }
    if unmeasured:
        raise SystemExit(
            f"model(s) errored on every match, so they were never measured: {unmeasured}. Fix the extractor "
            "and re-run; the shards persist (the reduce resumes)."
        )


def _refs(ctx):
    """The idsse matches of the raw dataset that have all their build files: a match without its tracking has no
    frames, so it is no match of a frame corpus (the current main's corpus held frames only)."""
    from scripts._driver_sources import staged_raw_refs
    from scripts._raw_build import raw_role_files

    refs = staged_raw_refs(ctx.data_root, ctx.params["dataset"], provider="idsse", roles=_ROLES)
    return [
        r
        for r in refs
        if len(raw_role_files(r.provider, [f.rsplit("/", 1)[1] for f in r.files], _ROLES)) == len(_ROLES)
    ]


def _load(ref, ctx):
    """The match built from its raw files with float64 frame storage: ``(match key, actions, frames, home team)``; the
    match key is the unit's stem (``idsse__<match>``), the key of the current main's rows."""
    from scripts._driver_sources import raw_build_paths
    from scripts._raw_build import _build_match

    paths = raw_build_paths(ctx.data_root, ctx.params["dataset"], ref, roles=_ROLES)
    with float64_frame_storage():
        actions, frames, home, _area, _report = _build_match("idsse", ref.game, paths, None)
    _assert_float64_coords(frames, ref.stem)
    return ref.stem, _with_type_name(actions), frames, home


def _work(item, ctx) -> pd.DataFrame:
    """One match's rows: the float64 frames against the same frames stored at the library's float32 value."""
    from silly_kicks.tracking.schema import FRAME_FLOAT_STORAGE_DTYPE

    key, actions, frames_f64, home = item
    frames_f32 = _arm(frames_f64, FRAME_FLOAT_STORAGE_DTYPE)
    rows: list[dict] = []
    for model, adapter in _MODEL_ADAPTERS.items():
        rows.extend(_delta_rows(key, model, adapter, frames_f64, frames_f32, actions, home))
    df = pd.DataFrame(rows, columns=list(_EMITTED_SHARD_COLUMNS))
    if set(df.columns) != set(_EMITTED_SHARD_COLUMNS):
        raise AssertionError(f"row schema drift: {sorted(set(df.columns) ^ set(_EMITTED_SHARD_COLUMNS))}")
    return df


def _concat(results, ctx) -> pd.DataFrame:
    """The matches' rows in sorted-key order (the legacy reconcile order), empties dropped."""
    parts = [results[k] for k in sorted(results) if len(results[k])]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))


def _report(key, ctx) -> FileSet:
    """The per-row table and the rollup: one schema with the current main's output, plus ``corpus``."""
    combined = ctx.upstream("matches")
    if not len(combined):
        raise SystemExit("every match was empty -- the corpus yielded no measurable frames.")
    models = _aggregate(combined)
    _refuse_unmeasured_models(models)
    stage = ctx.summary("matches")
    n_matches = stage["n_units"] - stage["n_excluded"]
    out: dict[str, object] = {"atol": _ATOL, "n_matches": n_matches, "models": models}
    out.update(
        {
            "generation": ctx.tokens["matches"],
            "n_attempted": stage["n_units"],
            "n_failed": stage["n_failed"],
            "n_counters_unrecorded": 0,  # a pipeline unit's result is stored with its checksum: nothing to replay
            "n_excluded": stage["n_excluded"],
            "n_accounted": stage["n_units"] - stage["n_failed"],  # units with a result or an exclusion
            "corpus": (
                f"{n_matches} idsse match(es) of the staged raw dataset {ctx.params['dataset']!r}, built with float64 "
                "frame storage (owner ruling 17) -- not the 179 matches of three providers behind "
                "docs/research/f1b_float32/metrics.json (commit b62c1f24), which stays the record of the F1b retrain "
                "decision"
            ),
            "run_commit": ctx.prov["commit"],
            "run_tree_dirty": ctx.prov["dirty"],
        }
    )
    buf = io.BytesIO()
    combined.to_parquet(buf, index=False)
    print(json.dumps(out, indent=2))
    return FileSet(
        {
            "metrics.json": (json.dumps(out, indent=2) + "\n").encode("utf-8"),
            "f1b_feature_delta.parquet": buf.getvalue(),
        }
    )


PIPELINE = Pipeline(
    name="measure_f1b_feature_delta",
    module="scripts.measure_f1b_feature_delta",
    params=(Param("dataset", str, "raw_provider", help="the staged raw provider files (the idsse matches)"),),
    stages=(
        ItemStage(
            name="matches",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            reduce=_concat,
            declare=lambda p: {"metric": "f1b_feature_delta", "schema": _SHARD_SCHEMA_VERSION, "atol": _ATOL},
            uses_dataset=True,
            max_failures=None,  # the legacy for_each recorded a failed match and went on
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report,
            needs=("matches",),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
