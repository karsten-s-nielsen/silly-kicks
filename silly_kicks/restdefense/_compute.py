"""compute_rest_defense / summarize_rest_defense (TF-60, ADR-080).

The orchestrator: build the ``GoalMap`` once (ADR-055), select the action-grid samples (``_windows``),
compute ``compute_defensive_line`` / ``compute_team_shape`` ONCE per match (only for teams whose end
resolves -- ``compute_defensive_line`` raises on an unresolved end, so those teams' samples are
emitted as honest-NaN ``rd_geometry_source="unresolved"`` rows instead), then score each sample once
via a single ``group_rows`` pass (ADR-068; scale-guarded, ADR-073). Pure: caller inputs are never
mutated. Nullable dtypes (counts ``Int64``, metrics ``float64``); NA on unscoreable rows, never a 0.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from silly_kicks._flags import _flag
from silly_kicks._frame_index import RowGroups, group_rows
from silly_kicks._missing import missing_rows
from silly_kicks.id_compat import align_join_keys, canonical_id, canonical_id_series
from silly_kicks.tracking import (
    GoalEndUnresolvedError,
    compute_defensive_line,
    compute_team_shape,
    resolve_defended_goals,
    zero_velocity_if_unavailable,
)
from silly_kicks.tracking.pitch_control import PitchControlCache

from ._columns import (
    RD_ARM_COLUMNS,
    RD_FRAME_KEYS,
    RD_GEOMETRY_SOURCE,
    RD_GK_DETER_READS_ESTIMATE,
    RD_GK_READS_ESTIMATE,
    RD_METRIC_COLUMNS,
    RD_NUM_SUPERIORITY,
    RD_NUM_SUPERIORITY_GK,
    RD_SAMPLE_KEYS,
    RD_SHAPE_STAGGER,
    RD_ZONE_OCCUPANCY,
)
from ._config import RestDefenseParams
from ._danger import _resolve_a_keeper_id, _zone, batch_threat_values, layer2_metrics
from ._fov import append_fov_companions
from ._report import RestDefenseReport
from ._structure import SampleContext, layer1_metrics
from ._windows import _GOAL_UNRESOLVED, select_rest_defense_samples

_COUNT_COLS = [RD_NUM_SUPERIORITY, RD_NUM_SUPERIORITY_GK, RD_ZONE_OCCUPANCY]
_FLOAT_METRIC_COLS = [c for c in RD_METRIC_COLUMNS if c not in _COUNT_COLS and c != RD_SHAPE_STAGGER]
_SAMPLE_META = ["possession_id", "is_possession_loss"]
_OUTPUT_COLS = [*RD_SAMPLE_KEYS, *_SAMPLE_META, *RD_METRIC_COLUMNS, RD_GEOMETRY_SOURCE, RD_GK_READS_ESTIMATE]
# The engine columns (compute_defensive_line / compute_team_shape names) threaded into each
# SampleContext -- NOT the RD_* output names (e.g. rd_compactness_x IS compute_defensive_line's
# compactness_x, but the emitted column is renamed).
_DL_COLS = ["defensive_line_x", "compactness_x", "lateral_width"]
_TS_COLS = ["team_length"]

#: Shared frozen default (immutable, so one singleton is safe; avoids a B008 call-in-default).
_DEFAULT_PARAMS = RestDefenseParams()


def _resolved_team_keys(frames: pd.DataFrame, goal_map) -> set:
    """Canonical ``(game, period, team)`` keys whose defended end resolves (else NaN geometry)."""
    teams = frames.loc[frames["team_id"].notna(), ["game_id", "period_id", "team_id"]].drop_duplicates()
    resolved = set()
    for g, p, t in teams.itertuples(index=False):
        if goal_map.get(g, p, t, allow_guess=True) is not None:
            resolved.add((canonical_id(g), canonical_id(p), canonical_id(t)))
    return resolved


def _engine_tables(frames: pd.DataFrame, goal_map, params: RestDefenseParams):
    """``(defensive_line, team_shape)`` for the resolvable teams only (ADR-055 build-once)."""
    resolved = _resolved_team_keys(frames, goal_map)
    if not resolved:
        return None, None
    gk = canonical_id_series(frames["game_id"])
    pk = canonical_id_series(frames["period_id"])
    tk = canonical_id_series(frames["team_id"])
    keymask = np.array([(g, p, t) in resolved for g, p, t in zip(gk, pk, tk, strict=True)])
    rframes = frames[_flag(frames["is_ball"]).to_numpy() | keymask]
    dl = compute_defensive_line(rframes, goal_map=goal_map, n=params.n_rearguard)
    team_ids = rframes.loc[rframes["team_id"].notna(), "team_id"].dropna().unique()
    ts = pd.concat([compute_team_shape(rframes, team_id=t) for t in team_ids], ignore_index=True)
    return dl, ts


def _geometry_source_by_key(keep: pd.DataFrame, goal_map) -> dict:
    """``{(canon game, canon period, canon team): "resolved"|"guessed"|"unresolved"}`` (IMPL-02).

    "resolved" = a GoalMap end from clear GK evidence (``allow_guess=False``); "guessed" = only an
    ``allow_guess=True`` fallback resolves it (an inference that matters on FOV-cropped SB360);
    "unresolved" = no end at all. Only the ``(game, period, team)`` triples present in ``keep`` are
    resolved (a small set)."""
    out: dict = {}
    keys = keep[["game_id", "period_id", "team_id"]].drop_duplicates()
    for g, p, t in keys.itertuples(index=False):
        if goal_map.get(g, p, t, allow_guess=False) is not None:
            src = "resolved"
        elif goal_map.get(g, p, t, allow_guess=True) is not None:
            src = "guessed"
        else:
            src = "unresolved"
        out[(canonical_id(g), canonical_id(p), canonical_id(t))] = src
    return out


def _opponent_map(frames: pd.DataFrame) -> dict:
    """``{(canonical game, canonical team): opponent_id}`` for two-team games (else absent)."""
    out: dict = {}
    by_game = frames.loc[frames["team_id"].notna()].groupby("game_id")["team_id"].unique()
    for game, teamlist in by_game.items():
        teams = list(teamlist)
        if len(teams) == 2:
            out[(canonical_id(game), canonical_id(teams[0]))] = teams[1]
            out[(canonical_id(game), canonical_id(teams[1]))] = teams[0]
    return out


def _merge_engine_cols(keep: pd.DataFrame, dl, ts) -> pd.DataFrame:
    merge_keys = [*RD_FRAME_KEYS, "team_id"]
    out = keep
    for table, cols in ((dl, _DL_COLS), (ts, _TS_COLS)):
        if table is None:
            for c in cols:
                out[c] = np.nan
            continue
        sel = table[[*merge_keys, *cols]]
        left, right = align_join_keys(out, sel, merge_keys)
        out = left.merge(right, on=merge_keys, how="left")
    return out


#: Default Layer-2 chunk size (ADR-105 Task 2/4, VKS-PLAN-07): score in bounded chunks so a unit's
#: pitch control is batched but peak memory stays O(chunk) surfaces, never O(all ~250 samples). Bounded
#: BY DEFAULT (the flip is gated on the batch-size byte-identity invariance test, VKS-PLAN-03);
#: ``batch_size=None`` restores the whole-loop (all-at-once) path for a caller who wants it.
_DEFAULT_LAYER2_BATCH = 64


def _make_context(row, opp_map) -> SampleContext:
    return SampleContext(
        team_id=row.team_id,
        opponent_id=opp_map.get((canonical_id(row.game_id), canonical_id(row.team_id)), pd.NA),
        ball_x=_f(row.ball_x),
        own_goal_x=_f(row.own_goal_x),
        attacked_goal_x=_f(row.attacked_goal_x),
        defensive_line_x=_f(row.defensive_line_x),
        compactness_x=_f(row.compactness_x),
        lateral_width=_f(row.lateral_width),
        team_length=_f(row.team_length),
    )


def _score_samples(
    keep: pd.DataFrame,
    frames: pd.DataFrame,
    opp_map: dict,
    params: RestDefenseParams,
    *,
    groups: RowGroups | None = None,
    geom_src: dict | None = None,
    xt=None,
    goal_map=None,
    pitch_control_cache=None,
    batch_size: int | None = _DEFAULT_LAYER2_BATCH,
) -> pd.DataFrame:
    """Per-sample Layer-1 + Layer-2 metrics (one ``group_rows`` pass; ADR-068/073). NaN row for
    unresolved geometry.

    Scored samples are processed in bounded CHUNKS of ``batch_size`` (ADR-105 Task 2): each chunk batches
    its Layer-2 pitch control -- the two ``compute_threat_pc`` legs via :func:`compute_threat_pc_batch`,
    and the canonical surf_a (@team) + gk_influence (@opponent) surfaces via a warmed
    ``PitchControlCache`` -- and releases them before the next chunk (VKS-PLAN-07: peak = O(chunk), never
    O(unit)). Output is BYTE-IDENTICAL for any ``batch_size`` (the loop body is per-sample independent);
    ``batch_size=None`` scores every sample in one chunk (the whole-loop path).

    ``geom_src`` (from :func:`_geometry_source_by_key`) labels each scored row "resolved" vs "guessed"
    (IMPL-02); absent -> "resolved". ``xt`` / ``goal_map`` / ``pitch_control_cache`` feed Layer 2 (all
    NaN when ``xt`` is None; P2-02)."""
    if groups is None:
        groups = group_rows(frames, tuple(RD_FRAME_KEYS))
    gsrc = geom_src or {}
    keep_list = list(keep.itertuples(index=False))
    rows: list[dict | None] = [None] * len(keep_list)

    scored_positions: list[int] = []
    for i, row in enumerate(keep_list):
        if pd.isna(row.gate_drop_reason):  # scored (own goal resolved-or-guessed + committed forward)
            scored_positions.append(i)
        else:  # goal_end_unresolved -> honest-NaN row (ADR-055)
            m: dict[str, object] = {c: pd.NA for c in [*RD_METRIC_COLUMNS, RD_GK_READS_ESTIMATE]}
            m[RD_GEOMETRY_SOURCE] = "unresolved"
            rows[i] = m

    bs = batch_size if (batch_size and batch_size > 0) else (len(scored_positions) or 1)
    for start in range(0, len(scored_positions), bs):
        chunk = scored_positions[start : start + bs]
        _score_chunk(chunk, keep_list, rows, frames, groups, opp_map, params, xt, goal_map, pitch_control_cache, gsrc)

    return pd.DataFrame(rows, index=keep.index)


def _score_chunk(chunk, keep_list, rows, frames, groups, opp_map, params, xt, goal_map, caller_cache, gsrc) -> None:
    """Score one bounded chunk of already-identified SCORED samples (writes into ``rows`` by position).

    Batches the chunk's pitch control: the two threat legs via :func:`batch_threat_values`, and surf_a
    (@team) + gk_influence (@opponent, keeper samples only) via a warmed cache. All byte-identical to the
    per-sample direct path (which is the fallback whenever ``batch_threat_values`` returns None)."""
    prepared: list = []  # (i, key, ctx, frame_rows, frame_key)
    for i in chunk:
        row = keep_list[i]
        key = (canonical_id(row.game_id), canonical_id(row.period_id), canonical_id(row.team_id))
        frame_rows = groups.get(row.game_id, row.period_id, row.frame_id)
        ctx = _make_context(row, opp_map)
        prepared.append((i, key, ctx, frame_rows, (row.game_id, row.period_id, row.frame_id)))

    chunk_cache = None
    threat_by_pos = None
    if xt is not None:
        # A per-chunk cache (fresh, or the caller's if it owns the maxsize bound). Warm the canonical
        # surf_a (@team) + gk_influence (@opponent, keeper samples) surfaces; these HIT byte-identically
        # in layer2_metrics / compute_gk_influence (same frame_id key, same spearman surface).
        chunk_cache = caller_cache if caller_cache is not None else PitchControlCache()
        warm_reqs: list = []
        for _i, _key, ctx, frame_rows, fkey in prepared:
            if _zone(ctx, params) is None or pd.isna(ctx.opponent_id) or pd.isna(ctx.team_id):
                continue
            warm_reqs.append((fkey, ctx.team_id, True))
            if _resolve_a_keeper_id(frame_rows, ctx.team_id) is not None:
                warm_reqs.append((fkey, ctx.opponent_id, True))
        if warm_reqs:
            # Warm on the ZERO-VELOCITY frames (ADR-063): layer2_metrics / compute_gk_influence score on
            # `zero_velocity_if_unavailable(frame_rows)`, so a velocity-less (declared-unavailable, SB360)
            # frame set gets vx/vy=0 here too -- else the spearman vx/vy-required guard would raise where
            # the direct path worked. Same object (no copy) on velocity-present providers -> byte-identical.
            chunk_cache.warm(zero_velocity_if_unavailable(frames, method="spearman"), warm_reqs, method="spearman")
        threat_by_pos = batch_threat_values(
            [(fr, ctx) for _i, _key, ctx, fr, _fk in prepared], xt=xt, goal_map=goal_map, params=params
        )

    for pos, (i, key, ctx, frame_rows, _fkey) in enumerate(prepared):
        m = layer1_metrics(frame_rows, ctx, params=params)
        tv = threat_by_pos[pos] if threat_by_pos is not None else None
        m.update(
            layer2_metrics(
                frame_rows,
                ctx,
                xt=xt,
                goal_map=goal_map,
                params=params,
                pitch_control_cache=chunk_cache,
                threat_values=tv,
            )
        )
        m[RD_GEOMETRY_SOURCE] = gsrc.get(key, "resolved")  # "resolved" or "guessed" (IMPL-02)
        rows[i] = m


def _f(v) -> float:
    """Scalar -> float, mapping NA to NaN (for the SampleContext float fields)."""
    return float("nan") if pd.isna(v) else float(v)


def compute_rest_defense(
    actions: pd.DataFrame,
    frames: pd.DataFrame,
    *,
    xt=None,
    goal_map=None,
    links: pd.DataFrame | None = None,
    pitch_control_cache=None,
    visible_area: pd.DataFrame | None = None,
    batch_size: int | None = _DEFAULT_LAYER2_BATCH,
    params: RestDefenseParams = _DEFAULT_PARAMS,
) -> tuple[pd.DataFrame, RestDefenseReport]:
    """Per-sample Layer-1 rest-defense structure metrics + a conserving report (spec §5.3 / §14).

    The samples table has one row per in-possession on-ball action that passed the committed-forward
    gate, with ``rd_geometry_source`` in ``{"resolved", "guessed"}`` (a clear-GK end vs a GoalMap
    ``allow_guess`` inference; IMPL-02), plus any that passed but whose goal end did not resolve at all
    (``"unresolved"``, honest-NaN metrics). Every other action is dropped-and-counted in the report;
    ``not_in_possession`` counts also each action whose possession, or the owner of it, is not known because of an
    action with no time.

    ``rd_gk_reads_estimate`` is true where the provider placed the keeper of the team in possession and no camera
    saw them (ADR-109). That keeper is far from the ball, so it is nearly always true: a camera saw them at 11 of
    21,964 samples of SkillCorner and at 0 of 5,734 of Gradient Sports. Gradient Sports holds a keeper at 27.5 m
    from the goal line (ADR-083), so there ``rd_gk_line_height`` 27.5 is a lower bound.

    When ``visible_area`` (an ``action_id`` -> polygon table) is supplied, each count/region column
    gains an opt-in ``<col>_observed_fraction`` / ``_observed_source`` FOV companion (ADR-077); the
    primary columns are BYTE-IDENTICAL with and without it (additive -- no VAEP change, ADR-062).

    Examples
    --------
    Given a match's SPADL ``actions`` and LTR-normalised tracking ``frames`` (native GK), score the
    Layer-1 rest-defense structure at each in-possession on-ball action and check drop-conservation::

        samples, report = compute_rest_defense(actions, frames)
        samples[["team_id", "action_id", "rd_num_superiority", "rd_gk_to_line_distance"]].head()
        assert report.n_frames_scored + sum(report.drop_reasons.values()) == report.n_frames_in
    """
    if goal_map is None:
        goal_map = resolve_defended_goals(frames)
    windows = select_rest_defense_samples(actions, frames, goal_map=goal_map, params=params, links=links)

    reason = windows["gate_drop_reason"]
    scored_mask = reason.isna()
    keep = windows[scored_mask | reason.eq(_GOAL_UNRESOLVED)].reset_index(drop=True)

    # No sample survived the gate (e.g. a match with no committed-forward possession). Return an empty
    # table carrying the declared columns + a conserving report, never a crash: the metric-column cast
    # loop below assumes >=1 scored sample, and a corpus driver WILL meet a zero-committed match (a
    # crash there kills the whole pass). "Ran, produced nothing" stays representable (ADR-052).
    if not len(keep):
        report = RestDefenseReport(
            params=params,
            n_frames_in=len(windows),
            n_frames_scored=0,
            drop_reasons={str(k): int(v) for k, v in reason.dropna().value_counts().items()},
            n_frame_rows_left_out=int(missing_rows(frames, "period_id").sum()),
        )
        return pd.DataFrame(columns=_OUTPUT_COLS), report

    # ADR-055 build-once. _engine_tables pre-filters to resolvable teams because
    # compute_defensive_line raises GoalEndUnresolvedError per-CALL (all teams), not per-sample, so a
    # naive edge-catch would lose EVERY team's line when one is unresolved -- the pre-filter degrades
    # per-team instead. The try/except is the spec-§15 safety net for the residual case (a team the
    # pre-filter admitted as resolvable that compute_defensive_line still refuses): degrade to
    # all-unresolved NaN rows rather than crash (IMPL-03).
    try:
        dl, ts = _engine_tables(frames, goal_map, params)
    except GoalEndUnresolvedError:
        dl, ts = None, None
    keep = _merge_engine_cols(keep, dl, ts)
    geom_src = _geometry_source_by_key(keep, goal_map)
    metrics = _score_samples(
        keep,
        frames,
        _opponent_map(frames),
        params,
        geom_src=geom_src,
        xt=xt,
        goal_map=goal_map,
        pitch_control_cache=pitch_control_cache,
        batch_size=batch_size,
    ).reset_index(drop=True)

    base = keep[[*RD_SAMPLE_KEYS, *_SAMPLE_META]].reset_index(drop=True)
    samples = pd.concat([base, metrics], axis=1)
    for c in _COUNT_COLS:
        samples[c] = samples[c].astype("Int64")
    for c in _FLOAT_METRIC_COLS:
        samples[c] = pd.to_numeric(samples[c], errors="coerce").astype("float64")
    samples[RD_SHAPE_STAGGER] = samples[RD_SHAPE_STAGGER].astype("object")
    samples[RD_GK_READS_ESTIMATE] = samples[RD_GK_READS_ESTIMATE].astype("boolean")
    loss = samples["is_possession_loss"]
    samples["is_possession_loss"] = loss.astype("boolean" if loss.isna().any() else bool)
    samples = samples[_OUTPUT_COLS]

    if visible_area is not None:
        samples = append_fov_companions(samples, keep, visible_area=visible_area, params=params)

    report = RestDefenseReport(
        params=params,
        n_frames_in=len(windows),
        n_frames_scored=int(scored_mask.sum()),
        drop_reasons={str(k): int(v) for k, v in reason.dropna().value_counts().items()},
        n_frame_rows_left_out=int(missing_rows(frames, "period_id").sum()),
    )
    return samples, report


def summarize_rest_defense(samples: pd.DataFrame, *, by: Literal["possession", "match"] = "possession") -> pd.DataFrame:
    """Pure per-group reduction of the samples table -- the coach-facing rollup (spec §5.3).

    Every numeric Layer-1 metric is MEANED over the group's RESOLVED samples (matching how the source
    KPIs are reported -- e.g. Forcher's mean numerical superiority; a summed count would scale with
    sample count and be uninterpretable). ``n_samples`` counts the resolved samples; a group with no
    resolved sample is honest-NaN (``min_count=1``), never a fabricated 0. The mean of a count column leaves
    out a resolved sample whose count is ``pd.NA`` (a counted row with no position, ADR-143 point 7), so
    ``n_samples`` is not the denominator of that mean. The moment-of-loss snapshot
    is not duplicated here -- it is a row in the samples table (``is_possession_loss``), which keeps the
    rollup a pure reduction the consumer can re-aggregate with its own policy. ``n_losses`` counts each sample that is
    a loss or can be one, and ``n_losses_open`` those of them that can be none (a possession whose end hangs on an
    action with no time). The lowest number of losses is the first less the second.

    ``keeper_estimated_share`` is the share of the samples with a mark whose keeper is an estimate, by
    ``rd_gk_reads_estimate`` or by the mark of a merged keeper arm (ADR-109). A table with neither mark gives no
    such column.

    With ``by="possession"`` the samples of one game, period and team that have no ``possession_id`` stand in one row.

    Examples
    --------
    Reduce the per-sample table to the coach-facing per-``(team, game)`` rollup (one row per group)::

        samples, _report = compute_rest_defense(actions, frames)
        per_match = summarize_rest_defense(samples, by="match")
        per_match[["team_id", "rd_num_superiority", "n_samples"]]
    """
    if by == "possession":
        keys = ["game_id", "period_id", "team_id", "possession_id"]
    elif by == "match":
        keys = ["game_id", "team_id"]
    else:  # pragma: no cover -- Literal guards the public surface
        raise ValueError(f"by must be 'possession' or 'match', got {by!r}")

    resolved = samples[samples[RD_GEOMETRY_SOURCE] == "resolved"]
    lost = resolved["is_possession_loss"].fillna(True).astype(bool)  # a sample that can be a loss counts as one
    resolved = resolved.assign(is_possession_loss=lost, n_losses_open=resolved["is_possession_loss"].isna())
    numeric = [*_COUNT_COLS, *_FLOAT_METRIC_COLS]
    # TF-60 Layer-3: also mean any arm columns present in a merged table (spec 6.4). "if present" so a
    # Layer-1/2-only samples table (no arm columns) is byte-identical to PR1/PR2.
    numeric += [c for c in RD_ARM_COLUMNS if c in samples.columns]
    marks = [c for c in (RD_GK_READS_ESTIMATE, RD_GK_DETER_READS_ESTIMATE) if c in samples.columns]
    if marks:
        estimated = resolved[marks].astype("Float64").max(axis=1).astype("float64")
        resolved, numeric = resolved.assign(keeper_estimated_share=estimated), [*numeric, "keeper_estimated_share"]
    grouped = resolved.groupby(keys, dropna=False, sort=False)
    agg = grouped[numeric].mean(numeric_only=True)
    agg["n_samples"] = grouped.size()
    agg["n_losses"] = grouped["is_possession_loss"].sum(min_count=1)
    agg["n_losses_open"] = grouped["n_losses_open"].sum(min_count=1)
    return agg.reset_index()
