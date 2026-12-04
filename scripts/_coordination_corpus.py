"""Shared per-match plumbing for the TF-58 coordination pipelines D1/D2/D3 and the numerics no-flip gate (spec 8.3).

One place owns the per-stage wall-clock counters (``StageTimer``), the per-match metric-table builder every pass
melts (``match_tables``) and its split (``split_tables``), the params resolution (the artifact handoff), and the ADR-128
corpus seam the four pipelines share: the staged refs and loads, the pre-flight stage, the campaign params and the
corpus label. Keeping it here -- rather than in each driver -- is what lets the drivers reuse ONE corpus walk and ONE
table schema (ADR-052 shared-driver discipline). Refit 4.144.0 (group E) retired the worker-partition machinery the
stage runner replaced.

Imports of the heavy corpus machinery stay INSIDE the functions that need them, the ``_driver`` house pattern: those
modules pull pandas/network deps that the pure helpers here (and the unit tests that import them) must not require.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pandas as pd

from silly_kicks.coordination import (
    COORD_WINDOW_COLUMNS,
    COORDINATION_CLUSTER_PLAYER_COLUMNS,
    COORDINATION_CLUSTER_TEAM_COLUMNS,
    COORDINATION_PAIR_COLUMNS,
    COORDINATION_PAIR_PHASE_COLUMNS,
    COORDINATION_RSI_COLUMNS,
    COORDINATION_SPECTRAL_COLUMNS,
    COORDINATION_TEAM_SYNC_COLUMNS,
    CoordinationParams,
    build_coordination_signals,
    period_windows,
    possession_windows_from_actions,
    possession_windows_from_frames,
)
from silly_kicks.coordination._compute import _result_from_signals, rsi_switch_times
from silly_kicks.id_compat import canonical_id_series

#: The TF-58 tracking corpus: SkillCorner (909), GradientSports (64), IDSSE (7) ~= 980 matches (spec 8.3).
TF58_PROVIDERS = ("skillcorner", "gradientsports", "idsse")

#: The CoordinationResult tables melted into every shard, in a fixed order. ``windows`` is carried so the
#: possession-terminal / period columns are available to the D3 hypothesis reducers (H3/H5) at reduce time.
RESULT_TABLES = ("windows", "pair", "pair_phase", "spectral", "cluster_team", "cluster_player", "team_sync", "rsi")

#: The id columns of a long ``match_tables`` frame that carry the STAGED id type (integers for Gradient Sports,
#: strings for the other providers). The library emits every other id column as a canonical string.
STAGED_TYPE_IDS = ("game_id", "attacking_team_id", "terminal_team_id")
#: The leading tags every block of a long ``match_tables`` frame carries.
LEAD_COLUMNS = ("provider", "match_id", "variant", "table")
#: The H7 switch-event blocks' own columns (``rsi_switch_times`` / ``possession_change_times``).
RSI_SWITCH_COLUMNS = ("game_id", "period_id", "axis", "time")
POSSESSION_CHANGE_COLUMNS = ("game_id", "period_id", "time")
#: Each table of a long ``match_tables`` frame and its OWN columns -- the schema it was melted from.
TABLE_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "windows": tuple(COORD_WINDOW_COLUMNS),
    "pair": tuple(COORDINATION_PAIR_COLUMNS),
    "pair_phase": tuple(COORDINATION_PAIR_PHASE_COLUMNS),
    "spectral": tuple(COORDINATION_SPECTRAL_COLUMNS),
    "cluster_team": tuple(COORDINATION_CLUSTER_TEAM_COLUMNS),
    "cluster_player": tuple(COORDINATION_CLUSTER_PLAYER_COLUMNS),
    "team_sync": tuple(COORDINATION_TEAM_SYNC_COLUMNS),
    "rsi": tuple(COORDINATION_RSI_COLUMNS),
    "rsi_switch_times": RSI_SWITCH_COLUMNS,
    "possession_changes": POSSESSION_CHANGE_COLUMNS,
}


def split_tables(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """A long ``match_tables`` frame split into per-``table`` frames, each carrying ONLY the lead tags and its own
    schema's columns (:data:`TABLE_COLUMNS`).

    The long frame is an outer union: every table's rows carry every other table's columns as NaN. A reducer that
    merged or filtered on such a foreign column met the windows' ``attacking_team_id`` twice (a ``KeyError`` in
    H3/H5) or read a pair slice through spectral's all-NaN ``team_id`` (empty reliability samples) -- review A-03.
    An unknown table is refused: a reducer must never guess another table's columns. The one splitter every driver
    uses (D2's confirm, D3's reduce).
    """
    if not len(frame) or "table" not in frame.columns:
        return {}
    out: dict[str, pd.DataFrame] = {}
    for table in pd.unique(frame["table"]):
        own = TABLE_COLUMNS.get(str(table))
        if own is None:
            raise ValueError(f"unknown table {table!r} in a match_tables frame (known: {sorted(TABLE_COLUMNS)})")
        keep = [c for c in (*LEAD_COLUMNS, *own) if c in frame.columns]
        out[str(table)] = pd.DataFrame(frame.loc[frame["table"] == table, keep]).reset_index(drop=True)
    return out


def _split_providers(text: str) -> tuple[str, ...]:
    """``"skillcorner,idsse"`` -> ``("skillcorner", "idsse")`` (the ``--providers`` argparse type)."""
    return tuple(part.strip() for part in text.split(",") if part.strip())


# --------------------------------------------------------------------------- params, labels, exclusions (spec 8.3)


def params_token(providers, params_for: Callable[[str], CoordinationParams] = CoordinationParams.for_provider) -> str:
    """A digest of the per-provider :class:`CoordinationParams` a pass computes with -- in its ``token_inputs`` so a
    parameter change re-runs the shards (M-4: a token carries the VALUES the work consumes, not only their source)."""
    blob = {
        str(p): {
            f.name: (dict(v) if isinstance(v, Mapping) else v)
            for f in dataclasses.fields(params)
            if f.compare
            for v in (getattr(params, f.name),)
        }
        for p in sorted(providers)
        for params in (params_for(p),)
    }
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def read_artifact(args, name: str, *, hint: str = "") -> tuple[dict, str]:
    """The upstream artifact ``--<name>`` as ``(content, sha256 of its bytes)`` -- refused when absent.

    The artifact handoff (owner ruling M-5, 2026-10-02): a downstream driver computes with the D1/D2 artifact the
    chain hands it, never the in-package module, and records the digest in its shard tokens and manifests.
    """
    path = getattr(args, name, None)
    if not path:
        raise SystemExit(f"this pass needs --{name} (the artifact it computes with; owner ruling M-5).{hint}")
    data = Path(path).read_bytes()
    return json.loads(data.decode("utf-8")), hashlib.sha256(data).hexdigest()


#: The manifest fields naming where a pass's params came from; every combine requires the workers to agree on them.
PARAMS_PROVENANCE_FIELDS = ("params_source", "derivation_sha256", "calibration_sha256")
_IN_PACKAGE_HINT = " Pass --in-package-params for a dev run on the committed module instead."


def params_resolver(args) -> tuple[Callable[[str], CoordinationParams], dict]:
    """Where a FINAL-params pass gets each provider's params, plus the provenance its token, manifest and artifact
    carry (:data:`PARAMS_PROVENANCE_FIELDS`).

    By default from the D1/D2 ARTIFACTS (``scripts._coordination_params_codegen.params_from_artifacts``: exactly the
    values commit 2 will commit), so the DGX chain never rewrites the package; ``--in-package-params`` uses the
    committed ``CoordinationParams.for_provider`` (a dev run) and says so. The one resolver D3's passes and the
    numerics gate share (review A-16 / R2-2: the gate once certified the interim in-package values).
    """
    from scripts._coordination_params_codegen import params_from_artifacts

    if getattr(args, "in_package_params", False):
        return CoordinationParams.for_provider, {"params_source": "in_package"}
    derivation, derivation_sha = read_artifact(args, "derivation", hint=_IN_PACKAGE_HINT)
    calibration, calibration_sha = read_artifact(args, "calibration", hint=_IN_PACKAGE_HINT)
    provenance = {
        "params_source": "artifacts",
        "derivation_sha256": derivation_sha,
        "calibration_sha256": calibration_sha,
    }
    return (lambda provider: params_from_artifacts(provider, derivation, calibration)), provenance


def visibility_preflight(refs, load, *, attempts: int = 3) -> None:
    """ADR-069 Layer 2 for a raw-artifact corpus (spec 8.3; owner ruling 2026-10-03), run by every corpus pass BEFORE
    any compute: load one match of each detection-aware provider in ``refs`` through the pass's own ``load`` and
    refuse -- with the ADR-069 native-rebuild remedy -- if its ``visibility`` flag was discarded (all null, or the
    column dropped). A loader path that throws the flag away is caught at the start of the pass, never deep in it.

    A match that fails to load for any other reason is a per-match problem the pass itself records, so the next match
    of that provider is tried (up to ``attempts``). The per-match ``detected_mask`` trap still refuses a single
    match's hole during the pass, and every combine refuses the failed key.
    """
    from silly_kicks.tracking._provider_visibility import (
        _DETECTION_AWARE_PROVIDERS,
        _detection_discarded_message,
        assert_detection_aware_visibility,
    )

    tried: dict[str, int] = {}
    checked: set[str] = set()
    for ref in refs:
        provider = ref.provider
        if provider not in _DETECTION_AWARE_PROVIDERS or provider in checked or tried.get(provider, 0) >= attempts:
            continue
        tried[provider] = tried.get(provider, 0) + 1
        try:
            frames = load(ref).frames
        except Exception as exc:  # a per-match load failure is the pass's to record: try the provider's next match
            print(f"visibility pre-flight: {ref.key} did not load ({exc!r}); trying {provider}'s next match")
            continue
        if frames is None:
            continue
        if "visibility" not in frames.columns:
            raise ValueError(_detection_discarded_message(provider))
        players = frames.loc[~frames["is_ball"].to_numpy(dtype=bool), "visibility"]
        assert_detection_aware_visibility(players, provider=provider)
        checked.add(provider)
    # A detection-aware provider that was probed but never verified (every probed match failed to load or carried no
    # frames) is a GAP, not a pass: record it with a warning rather than only the per-match prints (review nit). The
    # per-match detected_mask trap and the combine's failed-key refusal still apply during the pass.
    unverified = sorted(set(tried) - checked)
    if unverified:
        warnings.warn(
            f"visibility pre-flight could not verify {unverified}: every probed match (up to {attempts}) failed to "
            "load or carried no frames, so these providers' visibility flag was NOT checked at the pass boundary.",
            stacklevel=2,
        )


#: The CLOSED vocabulary of reasons a corpus match may be DECLARED excluded with (exclusions nit). An exclusion for any
#: other reason -- or an UNDECLARED exclusion -- fails the gate: a PASS must cover (scored union declared_excluded) ==
#: corpus, never a silent subset. The owner ratifies / extends this set.
#:   * ``no_tracking``          -- the match carries no tracking frames to score.
#:   * ``empty_after_filter``   -- nothing survives the per-match filtering.
#:   * ``geometry_rate_gate``   -- the SkillCorner loader's spec-4.4 geometry admission gate excluded the match at load
#:     (``silly_kicks.tracking.skillcorner.geometry_rate_gate``: player/ball off-pitch RATE beyond the public-10 noise
#:     floor -- i.e. coordinate corruption, not football). Uniform across every TF-58 driver (ADR-115).
COORD_EXCLUSION_REASONS = frozenset({"no_tracking", "empty_after_filter", "geometry_rate_gate"})


def read_declared_exclusions(path: str | None) -> dict[str, str]:
    """The DECLARED exclusions ``{joined_key: reason}`` from ``path`` (a JSON input, the authority -- NOT the run's own
    ``.excluded.json`` output, which would be circular). ``None`` -> empty (the strictest default: any exclusion fails
    until declared). Every reason must be in :data:`COORD_EXCLUSION_REASONS`."""
    if not path:
        return {}
    declared = {str(k): str(v) for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}
    bad = sorted(k for k, r in declared.items() if r not in COORD_EXCLUSION_REASONS)
    if bad:
        raise SystemExit(
            f"--declared-excluded uses a reason outside {sorted(COORD_EXCLUSION_REASONS)}: "
            f"{[(k, declared[k]) for k in bad]}"
        )
    return declared


def assert_exclusions_declared(excluded_keys, declared: Mapping[str, str]) -> dict[str, str]:
    """Refuse unless every actually-excluded key is DECLARED with a vocabulary reason; return the ``{key: reason}`` map
    of the exclusions in play (for the verdict). An undeclared exclusion is a silent-subset PASS -- the R2-1 class."""
    undeclared = sorted(set(excluded_keys) - set(declared))
    if undeclared:
        raise SystemExit(
            f"refusing a PASS over a subset: {len(undeclared)} excluded key(s) are not DECLARED "
            f"(e.g. {undeclared[:5]}). Add them to --declared-excluded with a reason, or re-run so they are scored."
        )
    return {k: declared[k] for k in sorted(excluded_keys)}


class StageTimer:
    """Accumulate wall-clock seconds per named stage; fold them into the manifest (R8).

    Use as a context-manager factory -- ``with timer("load"): ...`` -- so a driver can time its stages
    (load, windows, signals, families, reduce) without threading counters by hand. Times for repeated
    stages accumulate, so a per-match loop reports total time in each stage across the corpus.

    Examples
    --------
    >>> timer = StageTimer()
    >>> with timer("windows"):
    ...     _ = 1 + 1
    >>> "windows" in timer.as_dict()
    True
    """

    def __init__(self) -> None:
        self._seconds: dict[str, float] = {}

    @contextlib.contextmanager
    def __call__(self, stage: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._seconds[stage] = self._seconds.get(stage, 0.0) + (time.perf_counter() - t0)

    def as_dict(self) -> dict[str, float]:
        """A copy of the accumulated per-stage seconds."""
        return dict(self._seconds)

    def manifest(self) -> dict[str, dict[str, float]]:
        """The ``stage_seconds`` block a driver merges into its manifest."""
        return {"stage_seconds": dict(self._seconds)}


def build_windows(frames: pd.DataFrame, actions: pd.DataFrame | None, params: CoordinationParams) -> pd.DataFrame:
    """Period windows plus possession windows (from events when present, else frames) -- built ONCE (spec 8.3)."""
    built = [period_windows(frames)]
    if actions is not None and len(actions):
        built.append(possession_windows_from_actions(actions, frames, n_phases=params.n_phases))
    else:
        built.append(possession_windows_from_frames(frames, n_phases=params.n_phases, params=params))
    return pd.concat(built, ignore_index=True)


def match_tables(
    loaded,
    params: CoordinationParams,
    *,
    n_surrogates: int,
    stoppage_evidence: Literal["auto", "ball_state", "events", "none"] = "auto",
    detection: Literal["auto", "detection_aware", "fully_observed"] = "auto",
    variants: Mapping[str, CoordinationParams] | None = None,
    include_switch_events: bool = False,
    timer: StageTimer | None = None,
) -> pd.DataFrame:
    """One match's coordination metric tables as a long, JSON-able frame (spec 8.3).

    Builds the windows and the filtered/resampled/oriented signals ONCE, then runs all seven families per
    ``params`` variant. Post-preparation variants (Welch segment, vector-coding epsilon, surrogate shift,
    analysis band) reuse the prepared signals via ``dataclasses.replace(signals, params=v)`` -- the D2 sweep
    reuse (spec 8.4). Variants that change a *preparation* parameter (Butterworth cutoff, resample rate) must NOT
    be passed here; D2 runs a separate corpus pass per preparation level so their signals are rebuilt.

    ``n_surrogates`` is forced on every variant (0 for the heavy D2 layer-a passes; 199 for D3). The result
    has ``provider``, ``match_id``, ``variant`` and ``table`` leading columns, then that table's own columns;
    rows from tables with different schemas coexist with NaN-filled absent columns (outer union).

    With ``include_switch_events`` (D2-confirm + D3, for H7), each variant also emits ``rsi_switch_times`` and
    ``possession_changes`` blocks -- the RSI sign-switch times and the attacking-team-change times H7 tests -- so
    the reducer never needs the raw signals at reduce/confirm time (spec 8.5).

    ``timer`` (the driver's ``StageTimer``) receives the per-stage breakdown (R8): ``windows``, ``signals``, one
    ``family.<name>`` counter per coordination family plus ``family.combine``, ``melt`` and ``switch_events``. The
    returned frame never depends on it.
    """
    frames = loaded.frames
    if frames is None or not len(frames):
        raise ValueError(f"match_tables needs tracking frames; {loaded.provider}/{loaded.match_id} has none")
    stage = timer if timer is not None else _untimed
    actions = loaded.actions
    base = dataclasses.replace(params, n_surrogates=n_surrogates)
    with stage("windows"):
        windows = build_windows(frames, actions, base)
    with stage("signals"):
        signals = build_coordination_signals(
            frames,
            windows=windows,
            params=base,
            actions=actions,
            stoppage_evidence=stoppage_evidence,
            detection=detection,
        )
    variant_params = (
        {"base": base}
        if variants is None
        else {name: dataclasses.replace(vp, n_surrogates=n_surrogates) for name, vp in variants.items()}
    )
    changes = None
    if include_switch_events:
        with stage("switch_events"):
            changes = possession_change_times(windows)
    parts: list[pd.DataFrame] = []
    for name, vp in variant_params.items():
        vsignals = signals if vp == base else dataclasses.replace(signals, params=vp)
        result = _result_from_signals(vsignals, on_stage=lambda family: stage(f"family.{family}"))
        with stage("melt"):
            parts.append(_melt_result(result, loaded.provider, loaded.match_id, name))
        if include_switch_events:
            with stage("switch_events"):
                parts.append(_switch_event_blocks(vsignals, changes, loaded.provider, loaded.match_id, name))
    with stage("melt"):
        return _canonical_ids(pd.concat(parts, ignore_index=True)) if parts else _empty_long_frame()


def _canonical_ids(long_frame: pd.DataFrame) -> pd.DataFrame:
    """``long_frame`` with each id of `STAGED_TYPE_IDS` as its canonical string (`id_compat`; a null stays null),
    in place. A provider that stages integer ids then emits what the string-id providers emit. The corpus combine
    makes ONE categorical of a string column and nulls every other value: it kept no Gradient Sports id of these
    columns beside the other providers' strings (owner ruling 40)."""
    for c in STAGED_TYPE_IDS:
        if c in long_frame.columns:
            ids = canonical_id_series(long_frame[c])
            long_frame[c] = ids.where(ids.notna(), float("nan"))
    return long_frame


def _untimed(_stage: str) -> contextlib.AbstractContextManager[None]:
    """The ``StageTimer`` stand-in when a caller passes no timer: every stage is a no-op context."""
    return contextlib.nullcontext()


def possession_change_times(windows: pd.DataFrame) -> pd.DataFrame:
    """Per (game, period), the start times of possession windows where the attacking team changes (H7, spec 8.5)."""
    poss = windows[windows["window_kind"] == "possession"].sort_values(["game_id", "period_id", "start_time_s"])
    rows: list[dict[str, object]] = []
    for _key, g in poss.groupby(["game_id", "period_id"], sort=True, observed=True):
        att = g["attacking_team_id"].to_numpy()
        times = g["start_time_s"].to_numpy(dtype=float)
        game = g["game_id"].iloc[0]
        period = int(g["period_id"].iloc[0])
        for i in range(1, len(att)):
            if not pd.isna(att[i]) and not pd.isna(att[i - 1]) and att[i] != att[i - 1]:
                rows.append({"game_id": game, "period_id": period, "time": float(times[i])})
    return pd.DataFrame(rows, columns=list(POSSESSION_CHANGE_COLUMNS))


def _switch_event_blocks(
    vsignals, changes: pd.DataFrame | None, provider: object, match_id: object, variant: str
) -> pd.DataFrame:
    """The ``rsi_switch_times`` + ``possession_changes`` melted blocks for one variant (H7 inputs)."""

    def _tag(block: pd.DataFrame, table: str) -> pd.DataFrame:
        n = len(block)
        lead = pd.DataFrame(
            {"provider": [provider] * n, "match_id": [match_id] * n, "variant": [variant] * n, "table": [table] * n}
        )
        return pd.concat([lead, block.reset_index(drop=True)], axis=1)

    switches = _tag(rsi_switch_times(vsignals), "rsi_switch_times")
    poss = _tag(
        changes if changes is not None else pd.DataFrame(columns=["game_id", "period_id", "time"]),
        "possession_changes",
    )
    return pd.concat([switches, poss], ignore_index=True)


def _melt_result(result, provider: object, match_id: object, variant: str) -> pd.DataFrame:
    """Stack a CoordinationResult's tables into one long frame, tagged (provider, match_id, variant, table)."""
    parts: list[pd.DataFrame] = []
    for table in RESULT_TABLES:
        tbl = getattr(result, table)
        if tbl is None or not len(tbl):
            continue
        block = tbl.copy()
        block.insert(0, "table", table)
        block.insert(0, "variant", variant)
        block.insert(0, "match_id", match_id)
        block.insert(0, "provider", provider)
        parts.append(block)
    if not parts:
        out = _empty_long_frame()
        out["match_id"] = pd.Series([match_id] * 0)
        return out
    return pd.concat(parts, ignore_index=True)


def _empty_long_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["provider", "match_id", "variant", "table"])


# =============================================================================== the ADR-128 corpus seam
# Refit 4.144.0 (the HF move): a coordination driver is an ADR-128 pipeline over the staged tracking
# corpus. The stage runner gives what the partitioned passes' worker machinery gave (spec 8.3): one generation and
# commit, no failed unit (max_failures=0), every listed unit accounted, and the listing IS the corpus.

#: The parameters that choose WHICH matches a coordination pipeline walks (every ItemStage digests them).
CORPUS_SELECTION = ("providers", "max_matches", "match_ids_json")
#: The parameters of the stage that writes a coordination artifact: the selection and the corpus label it stamps.
ARTIFACT_SELECTION = (*CORPUS_SELECTION, "corpus_visibility")
#: The D1 / D2 artifacts a FINAL-params pass computes with, as declared campaign inputs, by file name.
PARAMS_ARTIFACTS = ("derivation.json", "calibration.json")
_REPO = Path(__file__).resolve().parent.parent


def corpus_params() -> tuple:
    """The corpus parameters every coordination pipeline shares."""
    from scripts._stages import Param

    return (
        Param("dataset", str, "tracking_corpus", help="the staged tracking corpus (the TF-58 providers)"),
        Param("providers", str, ",".join(TF58_PROVIDERS), help="comma-separated providers (default: the TF-58 corpus)"),
        Param("max_matches", int, None, help="cap matches per provider (dev)"),
        Param("match_ids_json", str, None, help='a checkout file {"skillcorner": ["id", ...], ...} pinning matches'),
        Param(
            "corpus_visibility",
            str,
            None,
            required=True,
            choices=("public", "sc_extended"),
            help="the corpus label (ADR-038, ADR-132) the launcher computed from the staged units (owner ruling 74)",
        ),
    )


def selection_from_args(args: Sequence[str]) -> dict:
    """The staged selection a coordination job's arguments make (`corpus_params`: its providers, its pinned match ids,
    the per-provider cap), as `_driver_sources.select_matches` takes it: the launcher labels the job's corpus from it
    (ADR-123 Amendment B, owner ruling 74)."""
    import argparse

    from scripts._stages import Param

    ap = argparse.ArgumentParser(add_help=False)
    for p in corpus_params():
        if isinstance(p, Param) and p.name in CORPUS_SELECTION:
            ap.add_argument(p.cli, dest=p.name, type=p.type, default=p.default)
    params = vars(ap.parse_known_args(list(args))[0])
    return {
        "providers": _split_providers(params["providers"]),
        "match_ids": pinned_match_ids(params),
        "max_per_provider": params["max_matches"],
    }


def params_param():
    """The FINAL-params switch of every pass that computes with them (the artifact handoff)."""
    from scripts._stages import Param

    return Param(
        "in_package_params",
        flag=True,
        help="dev run: compute with the committed CoordinationParams.for_provider, not the declared D1/D2 artifacts",
    )


def checkout_path(path: str) -> Path:
    q = Path(path)
    return q if q.is_absolute() else _REPO / q


def pinned_match_ids(params) -> dict[str, Sequence[str]] | None:
    """The ``--match-ids-json`` mapping (provider -> ids), or ``None`` for the whole corpus."""
    if not params["match_ids_json"]:
        return None
    return json.loads(checkout_path(params["match_ids_json"]).read_text(encoding="utf-8"))


def staged_refs(ctx, providers: tuple[str, ...] | None = None) -> list:
    """The staged units of the selected providers (or of ``providers``: a pass's own subset), pinned, the first
    ``--max-matches`` per provider."""
    from scripts._driver_sources import staged_source

    p = ctx.params
    return staged_source(
        ctx.data_root,
        p["dataset"],
        providers=providers if providers is not None else _split_providers(p["providers"]),
        match_ids=pinned_match_ids(p),
        max_per_provider=p["max_matches"],
    )[0]


def staged_load_match(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref)


def staged_excluded_keys(ctx) -> list[str]:
    """The keys (``provider__match``) of the selected matches the staging EXCLUDED (the S1 geometry gate; the corpus's
    ``exclusions.json``): a PASS must declare each (spec 8.3). Under ``--max-matches`` (a dev cap) none."""
    from scripts._driver_sources import staged_exclusions

    p = ctx.params
    if p["max_matches"] is not None:
        return []
    providers, pinned = set(_split_providers(p["providers"])), pinned_match_ids(p)
    out = []
    for stem in sorted(staged_exclusions(ctx.data_root, p["dataset"])):
        provider, _, match = stem.partition("__")
        if provider in providers and (pinned is None or match in {str(m) for m in pinned.get(provider, ())}):
            out.append(stem)
    return out


def params_provenance(src: Mapping) -> dict:
    """A run's params provenance in the legacy shape: every field of :data:`PARAMS_PROVENANCE_FIELDS`, ``None`` where
    the source has none (``in_package`` carries no digest)."""
    return {f: src.get(f) for f in PARAMS_PROVENANCE_FIELDS}


def campaign_params(params) -> tuple[Callable[[str], CoordinationParams], dict]:
    """`params_resolver` for a pipeline: the committed module under ``--in-package-params`` (a dev run), else the D1
    ``derivation.json`` and D2 ``calibration.json`` the job DECLARES as campaign inputs (by file name, each read
    whole and sha256-checked by `read_campaign_artifact`): the artifact handoff."""
    if params["in_package_params"]:
        return params_resolver(SimpleNamespace(in_package_params=True))
    from scripts._driver_sources import declared_campaign_inputs, read_campaign_artifact

    by_name = {Path(d["path"]).name: d for d in declared_campaign_inputs()}
    missing = [n for n in PARAMS_ARTIFACTS if n not in by_name]
    if missing:
        raise SystemExit(
            f"this pass needs the declared campaign inputs {missing} (the artifacts it computes with, by the artifact "
            f"handoff).{_IN_PACKAGE_HINT}"
        )
    paths = {
        n: read_campaign_artifact(by_name[n]["run_key"], by_name[n]["path"], sha256=by_name[n]["sha256"])
        for n in PARAMS_ARTIFACTS
    }
    return params_resolver(
        SimpleNamespace(
            in_package_params=False,
            derivation=str(paths["derivation.json"]),
            calibration=str(paths["calibration.json"]),
        )
    )


def preflight_refs(refs, *, attempts: int = 3) -> list:
    """The units `visibility_preflight` may load: the first ``attempts`` of each detection-aware provider."""
    from silly_kicks.tracking._provider_visibility import _DETECTION_AWARE_PROVIDERS

    seen: dict[str, int] = {}
    out = []
    for ref in refs:
        if ref.provider in _DETECTION_AWARE_PROVIDERS and seen.get(ref.provider, 0) < attempts:
            seen[ref.provider] = seen.get(ref.provider, 0) + 1
            out.append(ref)
    return out


def preflight_stage():
    """The ADR-069 Layer 2 pre-flight as a stage, run before any compute (`visibility_preflight`)."""
    from scripts._stages import Stage

    def work(key, ctx) -> dict:
        refs = staged_refs(ctx)
        visibility_preflight(preflight_refs(refs), lambda ref: staged_load_match(ref, ctx))
        return {"checked": len(preflight_refs(refs))}

    return Stage(
        name="preflight",
        units=lambda ctx: ["only"],
        work=work,
        reduce=lambda r, ctx: r["only"],
        params=CORPUS_SELECTION,
        uses_dataset=True,
        dataset_files=lambda ctx: sorted({f for r in preflight_refs(staged_refs(ctx)) for f in r.files}),
    )


def pass_providers(params, allowed: tuple[str, ...]) -> tuple[str, ...]:
    """A pass's providers: the selected ones it can take, or all of ``allowed`` when the selection names none of them
    (the legacy ``_stoppage_args`` / ``_occlusion_args``)."""
    return tuple(prov for prov in _split_providers(params["providers"]) if prov in allowed) or allowed


def declared_artifact(name: str) -> tuple[dict, str]:
    """A declared campaign input by file name as ``(content, sha256)``, read whole and sha256-checked; refused
    when the job declares none (the artifact handoff)."""
    from scripts._driver_sources import declared_campaign_inputs, read_campaign_artifact

    match = [d for d in declared_campaign_inputs() if Path(d["path"]).name == name]
    if len(match) != 1:
        raise SystemExit(
            f"this pass needs ONE declared campaign input {name} (the artifact handoff); found {len(match)}"
        )
    d = match[0]
    data = read_campaign_artifact(d["run_key"], d["path"], sha256=d["sha256"]).read_bytes()
    return json.loads(data.decode("utf-8")), hashlib.sha256(data).hexdigest()


def is_string_column(s: pd.Series) -> bool:
    """A column of strings (or all missing) as main's legacy share read saw it: a parquet string column, whatever its
    pandas dtype -- object, or pandas 3's default ``str`` (a `pd.StringDtype`)."""
    stringlike = s.dtype == object or isinstance(s.dtype, pd.StringDtype)
    return stringlike and pd.api.types.infer_dtype(s, skipna=True) in ("string", "empty")


def concat_categorical(frames) -> pd.DataFrame:
    """The units' tables combined exactly as the current main's unpartitioned combine did (the units in ONE share,
    read by the legacy one-share read, now the test oracle `tests/oracles/_reference/
    coordination_read_concat_categorical.py`): the stage reduces' in-memory twin, dtypes and category ORDER included.

    - A string column, and a categorical whose categories DIFFER between units (``match_tables``' per-match signal
      sets), becomes ONE categorical whose categories are the values in FIRST-APPEARANCE order over the units in the
      given order: the legacy share held them as strings, read them back dictionary-encoded (appearance order), and
      its sorted re-cast was a no-op (pandas treats unordered dtypes with the same category set as equal). A unit
      where the column is all None takes part (the share was string-typed as a whole).
    - A categorical with ONE dtype in every unit keeps it (the legacy read left a dictionary column alone).

    The category order sets ``groupby``/``sort_values`` order downstream (the construct order of ``metrics.json``);
    the callers pass the units in sorted key order, so it is the same for any W and N (ADR-128)."""
    frames = [f.copy() for f in frames if len(f)]
    if not frames:
        return pd.DataFrame()
    dtypes_seen: dict[str, set] = {}
    for df in frames:
        for c in df.columns:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                dtypes_seen.setdefault(c, set()).add((tuple(df[c].cat.categories), df[c].cat.ordered))
    native = {c for c, seen in dtypes_seen.items() if len(seen) == 1}
    order: dict[str, dict] = {}  # column -> its values in first-appearance order (a dict keeps insertion order)
    for df in frames:
        for c in df.columns:
            s = df[c]
            if c in native:
                continue
            if isinstance(s.dtype, pd.CategoricalDtype):
                values = s.astype(object)
            elif is_string_column(s):
                values = s
            else:
                continue
            seen = order.setdefault(c, {})
            for v in pd.unique(values.dropna()):
                seen.setdefault(v, None)
    for c, seen in list(order.items()):
        if not seen:  # all None in every unit: no string column to encode
            del order[c]
    for df in frames:
        for c, seen in order.items():
            if c in df.columns:
                values, categories = df[c].astype(object), list(seen)
                values = values.where(values.isin(categories))  # a value outside the categories is null (main's cast)
                df[c] = pd.Categorical(values, categories=categories, ordered=False)
    return pd.concat(frames, ignore_index=True)


#: The column a unit's stage seconds ride on (the per-stage wall clock), JSON, one value per unit.
UNIT_TIMING = "_unit_stage_seconds"


def with_unit_timing(table: pd.DataFrame, timer: StageTimer) -> pd.DataFrame:
    """A unit's table with its stage seconds (``timer``) on every row."""
    return table.assign(**{UNIT_TIMING: json.dumps(timer.as_dict(), sort_keys=True)})


def split_unit_timing(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """``(table without the timing column, the stage seconds summed over its units)``: one value per unit (its first
    row per ``(provider, match_id)``)."""
    if UNIT_TIMING not in table.columns:
        return table, {}
    keys = [c for c in ("provider", "match_id", "game_id") if c in table.columns][:2]
    per_unit = table.drop_duplicates(keys)[UNIT_TIMING] if keys else table[UNIT_TIMING].iloc[:1]
    total: dict[str, float] = {}
    for blob in per_unit.astype(str):
        for stage, seconds in json.loads(blob).items():
            total[stage] = total.get(stage, 0.0) + float(seconds)
    return table.drop(columns=[UNIT_TIMING]), total
