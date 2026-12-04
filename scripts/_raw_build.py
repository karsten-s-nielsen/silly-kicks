"""The raw-file build path of a match: provider dispatch from the local raw files to ``(actions, frames, home team,
visible area, report)`` (refit 4.144.0; ADR-123 Amendment B severance).

MOVED verbatim out of ``scripts/_loader_pining.py``, which re-exports every name (docs/PRIVATE_CONSUMERS.md): the
build path is the loader's conversion step and reads only local files, while fetching them is pining's. An HF job
that builds matches from the staged raw files (the ``raw_provider`` dataset) imports this module and never reaches
the pining client (the I1 visibility-blind gate walks every HF job's import closure).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from scripts._parquet_bytes import read_parquet_file

#: The cache file-name suffixes of each provider's build roles (the pining cache layout, read on the DGX
#: 2026-11-22; `_loader_pining._dest_name` keeps each artifact's extension). A role with two suffixes lists them in
#: the loader's reader order (the SkillCorner events parquet before the open-data CSV). The raw stager copies these
#: files (`scripts/stage_raw_provider.py`); a job that builds from them resolves its ``paths`` by role.
RAW_SUFFIXES: dict[tuple[str, str], tuple[str, ...]] = {
    ("skillcorner", "events"): ("_events.parquet", "_dynamic_events.csv"),
    ("skillcorner", "metadata"): ("_metadata.json", "_match.json"),
    ("skillcorner", "tracking"): ("_tracking.parquet", "_tracking.json.gz", "_tracking_extrapolated.jsonl"),
    ("idsse", "events"): ("_events.xml",),
    ("idsse", "metadata"): ("_metadata.xml",),
    ("idsse", "tracking"): ("_tracking.xml",),
    ("gradientsports", "events"): ("_events.json",),
    ("gradientsports", "metadata"): ("_metadata.json",),
    ("gradientsports", "roster"): ("_roster.json",),
    ("gradientsports", "tracking"): ("_tracking.jsonl.bz2",),
}


def raw_role(provider: str, name: str) -> str | None:
    """The build role (``events`` / ``metadata`` / ``roster`` / ``tracking``) of ``provider``'s raw file ``name``
    (``<provider>_<match><suffix>``), or None when it is no build file of that provider."""
    if not name.startswith(f"{provider}_"):
        return None
    for (prov, role), suffixes in RAW_SUFFIXES.items():
        if prov == provider and name.endswith(suffixes):
            return role
    return None


def raw_role_files(provider: str, names, roles) -> dict[str, str]:
    """``{role: file name}`` for each of ``roles`` that ``names`` (one match's raw files) holds: a role with more
    than one file takes the first suffix of `RAW_SUFFIXES` (the loader's reader order)."""
    out: dict[str, str] = {}
    for role in roles:
        for suffix in RAW_SUFFIXES.get((provider, role), ()):
            hit = sorted(n for n in names if n.startswith(f"{provider}_") and n.endswith(suffix))
            if hit:
                out[role] = hit[0]
                break
    return out


def _apply_et_direction(frames: pd.DataFrame, et_value, *, label: str):
    """Resolve the extra-time start-direction for a per-period-absolute converter.

    Per-period-absolute converters (Gradient Sports, Sportec, Metrica --- tracking
    and events) RAISE on ET (period 3/4) without ``home_team_start_left_extratime``
    (silly-kicks 4.0.0, ADR-010). This loader stays correct AND crash-free for
    calibration sampling:

    * ``et_value`` present (from ``homeTeamStartLeftExtraTime``) -> pass it through
      (returns ``bool`` + ET frames untouched).
    * ``et_value`` None but ET periods (3/4) present -> drop the ET frames with a
      warning, via the public :func:`silly_kicks.tracking.filter_extratime_frames`.
      Calibration samples regular time; never guess the ET orientation, never crash.
    * No ET periods -> no-op (param stays ``None``).

    **Calibration only** --- AC-1 production sources ``home_team_start_left_extratime``
    via ``MatchMeta`` (lakehouse Phase A) and NEVER filters ET.

    Returns ``(frames, et_param)``.
    """
    from silly_kicks.tracking.utils import filter_extratime_frames

    et_param = bool(et_value) if et_value is not None else None
    if et_param is None:
        frames = filter_extratime_frames(frames, label=label)
    return frames, et_param


def _build_match(provider, match_id, paths, tracking_limit, *, with_velocity: bool = True):
    """Provider dispatch: parse artifacts into ``(actions, frames, home_team_id, visible_area, report)``.

    ``visible_area`` is the per-action SB360 freeze-frame polygon table (``action_id``/``polygon``)
    for statsbomb, and ``None`` for the tracking providers, which carry no per-action visible area.
    ``report`` is the tracking ``TrackingConversionReport`` for skillcorner (whose native builder
    runs the S1 geometry rate-gate, spec 4.4); ``None`` for providers with no native gate.
    ``load_matches`` reads ``report.geometry_excluded`` to DROP a geometrically-broken skillcorner
    match. The 5-tuple arity is uniform across providers so the retry wrapper + caller unpack cleanly.
    """
    # ADR-130: every tracking provider's frames leave here with `stoppage_state` / `stoppage_source`. IDSSE frames
    # record the dead ball (`ball_state`); SkillCorner and Gradient Sports frames do not, so their spans come from
    # the SkillCorner game-interruption markers and the Gradient Sports restart and goal actions.
    from silly_kicks.tracking._action_time import skillcorner_kick_map, sync_action_times
    from silly_kicks.tracking._stoppages import event_stoppage_spans, skillcorner_stoppage_spans, with_stoppage_state

    # ADR-135: the time step runs once per match with frames, after the frames are built and before the spans. The
    # events-only build stops before it (section 4.10 of the action-time repair spec).
    if provider == "idsse":
        actions, frames, home = _build_idsse(paths, match_id, tracking_limit, with_velocity=with_velocity)
        return sync_action_times(actions, frames), with_stoppage_state(frames, spans=None), home, None, None
    if provider == "skillcorner":
        actions, frames, home, report = _build_skillcorner(paths, match_id, tracking_limit, with_velocity=with_velocity)
        stepped = sync_action_times(actions, frames)
        events = _read_skillcorner_events(paths)
        kicks, outside = skillcorner_kick_map(actions, stepped, frames, events)
        if outside:
            raise RuntimeError(
                f"skillcorner match {match_id}: {outside} kick(s) outside their gap (ADR-135, spec 4.9: a defect)"
            )
        last = frames.groupby("period_id")["frame_id"].max()  # a period-end penalty's span ends at its period's end
        period_last = {int(p): int(f) for p, f in zip(last.index.to_numpy(), last.to_numpy(), strict=True)}
        spans = skillcorner_stoppage_spans(events, kicks=kicks, period_last_frame=period_last)
        return stepped, with_stoppage_state(frames, spans=spans), home, None, report
    if provider == "gradientsports":
        actions, frames, home = _build_gradientsports(paths, tracking_limit, with_velocity=with_velocity)
        actions = sync_action_times(actions, frames)  # no "event" row: ELASTIC is skipped; the order rule holds
        return actions, with_stoppage_state(frames, spans=event_stoppage_spans(actions)), home, None, None
    if provider == "statsbomb":
        # SB360 freeze-frames carry no per-player temporal history, so `tracking_limit` (a frame
        # cap for continuous tracking) is inapplicable and deliberately ignored.
        return build_statsbomb_match(paths, match_id)
    raise ValueError(f"unknown pining provider {provider!r}")


#: The build roles `_build_match_actions` reads (no tracking-side file), per provider with staged raw files.
_EVENTS_ONLY_ROLES: dict[str, tuple[str, ...]] = {
    "skillcorner": ("events", "metadata"),
    "idsse": ("events", "metadata"),
    "gradientsports": ("events", "metadata", "roster"),
}


def events_only_roles(provider: str) -> tuple[str, ...]:
    """The build roles of ``provider``'s events-only build (`_build_match_actions`)."""
    if provider not in _EVENTS_ONLY_ROLES:
        raise ValueError(f"no raw events-only build for provider {provider!r}")
    return _EVENTS_ONLY_ROLES[provider]


def _build_match_actions(provider, match_id, paths):
    """Events-only provider dispatch: ``(actions, home_team_id)`` without touching ``paths["tracking"]``.

    Each provider's ACTIONS half is the same function its full builder calls, so the events-only actions are the
    full build's actions BEFORE the time step (ADR-135; action-time repair spec section 4.10): ``_build_match``
    applies ``sync_action_times`` to them once the frames exist. The stable key between the two builds is
    ``(game_id, original_event_id, action_provenance, restart_kind(type_id))`` (spec section 4.18).
    """
    if provider == "idsse":
        actions, match_info, _hsl, _hsl_et = _idsse_actions(paths, match_id)
        return actions, match_info.home_team_id
    if provider == "skillcorner":
        return _skillcorner_actions(paths)
    if provider == "gradientsports":
        actions, match = _gradientsports_actions(paths)
        return actions, str(match.home_team_id)
    if provider == "statsbomb":
        actions, home, _xy = _statsbomb_actions(paths, match_id)
        return actions, home
    raise ValueError(f"unknown pining provider {provider!r}")


def _read_json(path):
    """Decode a pining JSON artifact, transparently gunzipping a ``.json.gz`` file."""
    import gzip

    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def _attach_roster_identity(actions: pd.DataFrame, roster: dict[int, dict]) -> pd.DataFrame:
    """Add ``player_name``/``player_position``/``player_jersey`` to ``actions`` by SPADL ``player_id``.

    NaN-tolerant: SPADL ``player_id`` is null for goal-kicks by design, and any unmatched id maps to
    NaN identity (never a crash). Returns a NEW frame; ``actions`` is not mutated.
    """
    from silly_kicks.id_compat import canonical_id

    out = actions.copy()
    keyed = {canonical_id(pid): rec for pid, rec in roster.items()}

    def _field(pid, field):
        rec = keyed.get(canonical_id(pid)) if pd.notna(pid) else None
        return rec.get(field) if rec is not None else None

    out["player_name"] = [_field(p, "name") for p in out["player_id"]]
    out["player_position"] = [_field(p, "position") for p in out["player_id"]]
    out["player_jersey"] = [_field(p, "jersey") for p in out["player_id"]]
    return out


def _normalize_native_xg(actions: pd.DataFrame, native_col: str) -> pd.DataFrame:
    """Rename a preserved provider-native shot-xG column to the uniform ``xg`` (float, NaN off-shot).

    The library ships the xG logic and no fitted weights (ADR-136; ADR-085 injected PSxG) -- an xG is a
    consumer-injected column. The pining corpus surfaces each provider's OWN shot xG as ``xg`` so the
    TF-46 corner chance-quality memo can read a per-provider, variance-reduced companion to the
    model-free n_goals / n_shots. Per-provider by construction (statsbomb ``statsbomb_xg``, sportec
    ``shot_x_g``) -- these are different xG models and are NEVER pooled across providers. No-op when the
    native column is absent (e.g. SkillCorner has no clean shot xG -> honest-NaN sum_xg downstream).
    """
    if native_col in actions.columns:
        actions = actions.copy()
        actions["xg"] = pd.to_numeric(actions.pop(native_col), errors="coerce")
    return actions


def _sb_shot_xg_column(flat: pd.DataFrame) -> pd.Series:
    """Per-event StatsBomb shot xG, pulled from the nested ``extra['shot']['statsbomb_xg']``.

    ``flatten_events`` keeps every non-top-level key inside the ``extra`` dict, so the shot xG is not a
    top-level ``surface_native`` key -- extract it here, then pass as a ``preserve_native`` column so it
    rides the converter's filter/sort/dribble transforms onto the shot action rows (NaN elsewhere)."""
    return pd.Series(
        [(ex.get("shot") or {}).get("statsbomb_xg") if isinstance(ex, dict) else None for ex in flat["extra"]],
        index=flat.index,
    )


def _statsbomb_actions(paths, match_id):
    """The actions half of :func:`build_statsbomb_match` -- events + metadata + roster identity,
    NEVER ``freeze_frames``.

    Single-sourced so an events-only StatsBomb load is byte-identical to the full build's returned
    actions (the contract every provider's events-only path holds). Returns
    ``(actions, home_team_id, xy_fidelity_version)`` -- the fidelity feeds the full build's snapshots.
    """
    from scripts._sb_raw import flatten_events, parse_metadata, parse_roster
    from silly_kicks.spadl.statsbomb import convert_to_actions

    events = _read_json(paths["events"])
    if isinstance(events, dict):
        events = list(events.values())

    home = xy_fidelity = shot_fidelity = None
    if paths.get("metadata") is not None:
        md = parse_metadata(_read_json(paths["metadata"]))
        home, xy_fidelity, shot_fidelity = (
            md["home_team_id"],
            md["xy_fidelity_version"],
            md["shot_fidelity_version"],
        )

    flat = flatten_events(events, match_id)
    if home is None:
        home = int(flat["team_id"].dropna().iloc[0])

    flat = flat.copy()
    flat["_sk_shot_xg"] = _sb_shot_xg_column(flat)  # native SB360 shot xG -> preserved onto shot actions
    actions, _report = convert_to_actions(
        flat,
        home_team_id=home,
        xy_fidelity_version=xy_fidelity,
        shot_fidelity_version=shot_fidelity,
        preserve_native=["_sk_shot_xg"],
    )
    actions = _normalize_native_xg(actions, "_sk_shot_xg")
    if paths.get("roster") is not None:
        actions = _attach_roster_identity(actions, parse_roster(_read_json(paths["roster"])))
    return actions, home, xy_fidelity


def build_statsbomb_match(paths, match_id):
    """Build one SB360 match from its pining artifacts into the widened 5-tuple.

    ``paths`` maps the normalised roles ``events`` and ``freeze_frames`` (required) plus ``metadata``
    and ``roster`` (optional) to files -- ``.json`` or ``.json.gz``. Metadata supplies
    ``home_team_id`` and the fidelity versions (threaded into ``convert_to_actions`` and
    ``shape_snapshots``); absent, ``home_team_id`` is derived from the events and fidelity is
    inferred. Roster, when present, adds identity columns to ``actions``.

    Returns ``(actions, frames, home_team_id, visible_area, report=None)``. ``_preprocess`` is NOT
    run -- freeze-frames have no velocity to derive (``speed_source == "unavailable"``).
    """
    from scripts._sb_raw import parse_freeze_frames
    from silly_kicks.providers.statsbomb import shape_snapshots
    from silly_kicks.tracking import snapshot_to_tracking_frames

    actions, home, xy_fidelity = _statsbomb_actions(paths, match_id)
    frames_raw = parse_freeze_frames(_read_json(paths["freeze_frames"]))
    snapshots, visible_area, _join = shape_snapshots(frames_raw, actions, fidelity_version=xy_fidelity or 1)
    frames, _links = snapshot_to_tracking_frames(snapshots, actions)
    return actions, frames, home, visible_area, None


def _preprocess(frames: pd.DataFrame, *, with_velocity: bool = True) -> pd.DataFrame:
    """Smooth positions, and (default) derive velocities (vx/vy) so bekkers_pi + velocity-aware
    carrier inference work.

    ``with_velocity=False`` keeps the position smoothing but SKIPS ``derive_velocities``. Position
    smoothing is ~1 s/match; velocity derivation is ~32 s/match (Savitzky-Golay over every player
    track), and consumers that read x/y only -- e.g. the TF-46 corner pipeline, whose
    ``detect_ball_contacts`` derives its own ball velocity -- pay that cost for columns they never
    read. The flag is opt-in; every existing caller keeps full velocity (default True)."""
    from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames

    smoothed = smooth_frames(frames)
    return derive_velocities(smoothed) if with_velocity else smoothed


def _sc_timestamp_seconds(ts) -> float:
    """Parse a SkillCorner V3 frame ``timestamp`` into continuous-clock SECONDS (float).

    The raw feed ships ``timestamp`` as a broadcast-clock STRING (``"MM:SS.s"`` or
    ``"H:MM:SS.s"``), NOT seconds -- and it is CONTINUOUS across periods (P2 starts at 45:00 =
    2700 s), exactly what the native builder expects: it subtracts ``_PERIOD_START_SECONDS`` itself
    to reach the period-relative clock. Mirrors kloppy's ``_timestamp_from_timestring`` (minus that
    period subtraction). Numeric input passes through (so float fixtures work); ``None`` -> NaN.
    """
    if ts is None:
        return float("nan")
    if isinstance(ts, (int, float)):
        return float(ts)
    parts = str(ts).split(":")
    if len(parts) == 2:
        m, s = parts
        return 60.0 * float(m) + float(s)
    if len(parts) == 3:
        h, m, s = parts
        return 3600.0 * float(h) + 60.0 * float(m) + float(s)
    raise ValueError(f"unrecognized SkillCorner timestamp format: {ts!r}")


def _head_with_player_data(raw: list[dict], limit: int) -> list[dict]:
    """The first ``limit`` records that CARRY player data.

    A SkillCorner feed opens with a pre-match prefix whose records have ``period: null`` and an
    EMPTY ``player_data``. Its LENGTH varies by orders of magnitude across the pining corpus --
    measured 19 records on match 1886347 but **12,559** on 2011166 and **13,459** on 2013725 --
    so a raw head slice at the harness's ``tracking_limit=50`` lands entirely inside the prefix on
    the long ones. ``_skillcorner_bronze`` then emits ZERO rows, and because ``pd.DataFrame([])``
    has no columns at all, ``convert_to_frames`` reports it as ``bronze missing column(s)`` listing
    EVERY column -- which reads as a corrupt download rather than an empty slice. Three consecutive
    held-out matches failed that way and tripped ``for_each``'s consecutive-failure abort, taking
    down a Stage-2 run before it fit anything.

    ``tracking_limit`` exists to BOUND WORK, so it must count records that carry work. The filter
    cannot change any value the xT corpus reads: that path consumes ``actions``, built from the
    events CSV independently of this argument, and DISCARDS ``frames``.
    """
    out: list[dict] = []
    for rec in raw:
        if not rec.get("player_data"):
            continue
        out.append(rec)
        if len(out) >= limit:
            break
    return out


def _skillcorner_bronze(raw_frames: list[dict], meta: dict, *, match_id: str) -> pd.DataFrame:
    """Shape SkillCorner V3 tracking into the native builder's EXPECTED_INPUT_COLUMNS bronze.

    Replaces the kloppy gateway on the pining path (spec 3.3): kloppy hard-codes
    ``visibility=None`` (so ``is_detected`` -- which exists in the feed -- is lost), discards
    ``ball_z``, and scales x on a pitch length that disagrees with our own events converter.
    """
    roster = {
        int(p["id"]): (
            str(p.get("team_id")),
            str((p.get("player_role") or {}).get("acronym", "")).upper() == "GK",
        )
        for p in meta.get("players", [])
    }
    rows = []
    for rec in raw_frames:
        bd = rec.get("ball_data") or {}
        for p in rec.get("player_data") or []:
            if p.get("x") is None:
                continue
            pid = int(p["player_id"])
            if pid not in roster:
                # Not on the team-sheet (referee / tracking artifact). The old kloppy path filtered
                # to the roster; keeping such a row would fabricate a `"None"`-team player and
                # corrupt every team-based feature (nearest-defender, pitch control, ...).
                continue
            team_id, is_gk = roster[pid]
            rows.append(
                {
                    "match_id": match_id,
                    "period": rec["period"],
                    "frame": rec["frame"],
                    "timestamp": _sc_timestamp_seconds(rec["timestamp"]),
                    "player_id": str(p["player_id"]),
                    "team_id": team_id,
                    "is_goalkeeper": is_gk,
                    "x": float(p["x"]),
                    "y": float(p["y"]),
                    "ball_x": bd.get("x"),
                    "ball_y": bd.get("y"),
                    "ball_z": bd.get("z"),
                    # refit 4.144.0: the ball's own detection flag, required by the converter
                    "ball_is_detected": bd.get("is_detected"),
                    "is_visible": p.get("is_detected"),
                    "frame_rate": 10.0,  # SkillCorner V3 is exactly 10.000 fps (measured)
                    "pitch_length": float(meta["pitch_length"]),
                    "pitch_width": float(meta["pitch_width"]),
                }
            )
    if not rows:
        # Fail loudly and ACCURATELY. `pd.DataFrame([])` has no columns at all, so returning it sends
        # `convert_to_frames` down its missing-column branch, which reports EVERY expected column as
        # absent -- indistinguishable from a corrupt download or a schema break, and it cost a
        # Stage-2 run to diagnose. Naming the real cause here is the whole repair; the empty-prefix
        # case (`_head_with_player_data`) was only the most common route to it.
        #
        # It RAISES rather than returning a correctly-columned empty frame on purpose: an empty frame
        # set converts to zero frames and a match silently loses its tracking, which is the
        # silent-null class this repo has been bitten by repeatedly. Loud and truthful, not quiet.
        raise ValueError(
            f"skillcorner match {match_id}: no player rows built from {len(raw_frames)} raw record(s) "
            f"(roster={len(roster)} players). Every record either carried no `player_data`, held no "
            f"`x`, or named a player absent from the team sheet. If a `tracking_limit` was applied, "
            f"it may have sliced a pre-match `period: null` prefix -- see `_head_with_player_data`."
        )
    return pd.DataFrame(rows)


def build_skillcorner_frames(paths, match_id, tracking_limit, *, with_velocity: bool = True):
    """Preprocessed silly-kicks frames from SkillCorner artifacts via the NATIVE builder.

    Was: the kloppy gateway (``visibility=None``, no ``ball_z``, and a pitch scale that disagrees
    with our own events converter by ~0.26 m on a 104 m pitch). Now: the TF-23/ADR-034 native
    builder, which single-sources the coordinate transform with ``spadl.skillcorner`` (spec 3.3/3.4).

    ``match_id`` is PASSED IN, never parsed from a path -- it becomes ``game_id``, the CV grouping
    key. Returns ``(frames, TrackingConversionReport)``; the report carries the S1 geometry rate-gate
    that ``load_matches`` reads to DROP a geometrically-broken match. Reused by both
    ``_build_skillcorner`` (calibration) and the TF-27 GK-roster e2e.
    """
    import gzip

    from silly_kicks.tracking import skillcorner as tracking_sk

    with open(paths["metadata"], encoding="utf-8") as fh:
        meta = json.load(fh)
    home_team_id = str(meta["home_team"]["id"])  # required kw-only arg below

    tpath = str(paths["tracking"])
    if tpath.endswith(".parquet"):
        # SkillCorner's newer artifact schema ships tracking as a PARQUET table (one row per frame,
        # nested `ball_data`/`player_data` struct+list columns) instead of the older
        # `_tracking_extrapolated.jsonl`. Read it into the SAME list-of-records shape the bronze
        # builder consumes -- the per-frame dicts carry identical keys (`frame`, `period`,
        # `timestamp`, `ball_data`, `player_data` with `x`/`y`/`player_id`/`is_detected`). pyarrow
        # returns the list-of-struct `player_data` as a NUMPY object array, which the builder's
        # `rec.get("player_data") or []` and `_head_with_player_data`'s `if not rec.get("player_data")`
        # cannot evaluate (numpy truth-value is ambiguous), so coerce it to a plain list.
        raw = read_parquet_file(tpath).to_dict("records")
        for rec in raw:
            pdata = rec.get("player_data")
            if pdata is not None and not isinstance(pdata, list):
                rec["player_data"] = list(pdata)
    else:
        opener = gzip.open if tpath.endswith(".gz") else open
        with opener(tpath, "rt", encoding="utf-8") as fh:  # type: ignore[operator]
            first = fh.read(1)
            fh.seek(0)
            raw = json.load(fh) if first == "[" else [json.loads(line) for line in fh if line.strip()]

    if tracking_limit:
        raw = _head_with_player_data(raw, tracking_limit)

    bronze = _skillcorner_bronze(raw, meta, match_id=str(match_id))
    # ADR-028 RC4 (spec section 3.4): this forced ``output_convention="absolute_frame"``, which leaves
    # ``team_attacking_direction`` NULL on every row. ``acting_team_attacks_rtl`` then resolves
    # nothing, returns an all-False flip, and the ENTIRE per-action re-projection layer silently
    # no-ops -- so every away-team action in the research corpus carried mixed-convention geometry
    # while looking healthy. MEASURED pre-fix on match 1886347: unlabelled 1.0000, flip 0.0000, one
    # OrientationUnresolvedWarning (docs/research/adr028_rc4_orientation/prefix_measurement.json);
    # post-fix on the same match: unlabelled 0.0000, flip 0.4728 (566 of 1197 actions), zero warnings.
    #
    # The converter's own default is "ltr"; forcing absolute here was an override, never a decision.
    # No ``home_team_start_left`` is available on this path and none is needed -- the "ltr" branch
    # falls back to ``orient_frames_to_ltr_by_geometry`` (ADR-035), anchored on the per-period
    # home-GK median x.
    #
    # SKILLCORNER ONLY. ``_build_idsse`` is NOT affected and must NOT be "fixed" to match: sportec
    # calls ``finalize_orientation`` UNCONDITIONALLY before its own convention branch, so IDSSE
    # frames are already labelled. Measured in the same run: unlabelled 0.0000, flip 0.5268 (718 of
    # 1363 actions), zero warnings -- i.e. identical before and after. A previous cycle changed it
    # anyway on an assumed (never measured) premise; spec section 11.1 records that.
    frames, report = tracking_sk.convert_to_frames(bronze, home_team_id=home_team_id, output_convention="ltr")
    return _preprocess(frames, with_velocity=with_velocity), report


def _skillcorner_actions(paths):
    """The ACTIONS half of :func:`_build_skillcorner`: ``(actions, home_team_id)``.

    SkillCorner dynamic-events CSV (or parquet) + match.json -> the silly-kicks SkillCorner SPADL
    converter. Reads no tracking, so the events-only load and the full build share it.
    """
    from silly_kicks.spadl import skillcorner as sk_spadl

    with open(paths["metadata"], encoding="utf-8") as fh:
        meta = json.load(fh)
    home_team_id = str(meta["home_team"]["id"])  # authoritative; matches native tracking team ids
    events = _read_skillcorner_events(paths)
    # The running score of each possession (ADR-135, spec section 4.15), carried on the native rows. The score
    # lookups read the goal rows (ADR-138); they do not read these fields.
    scores = [c for c in ("team_score", "opponent_team_score") if c in events.columns]
    actions, _evt_report = sk_spadl.convert_to_actions(events, meta, preserve_native=scores or False)
    return actions, home_team_id


def _read_skillcorner_events(paths) -> pd.DataFrame:
    """The SkillCorner dynamic-events table (CSV, or parquet in the newer artifact schema)."""
    ev_path = paths["events"]
    if str(ev_path).endswith(".parquet"):
        return read_parquet_file(ev_path)
    return pd.read_csv(ev_path, low_memory=False)


def _build_skillcorner(paths, match_id, tracking_limit, *, with_velocity: bool = True):
    """SkillCorner: NATIVE tracking builder + silly-kicks SkillCorner events converter.

    Returns ``(actions, frames, home_team_id, report)``. ``report`` is the tracking
    ``TrackingConversionReport`` from the native ``tracking.skillcorner`` builder (which runs the S1
    geometry rate-gate, spec 4.4); ``load_matches`` reads ``report.geometry_excluded`` to DROP a
    geometrically-broken match. Task 7 rerouted the frame path off the kloppy gateway (which
    hard-coded ``visibility=None``, discarded ``ball_z``, and used a pitch scale disagreeing with the
    events converter) onto the native builder, so this report is now REAL (was ``None`` -- the
    exclusion was DORMANT). The actions come from :func:`_skillcorner_actions`, which the
    events-only load shares.
    """
    frames, report = build_skillcorner_frames(paths, match_id, tracking_limit, with_velocity=with_velocity)
    actions, home_team_id = _skillcorner_actions(paths)
    return actions, frames, home_team_id, report


def _idsse_actions(paths, match_id):
    """The ACTIONS half of :func:`_build_idsse`: ``(actions, match_info, hsl, hsl_et)``.

    Parses the DFL match info + events XML only (never the positions file) -> native SPADL, with
    ``home_team_start_left`` (+ extra time) derived from the DFL ``<KickOff>`` events (authoritative)
    and returned, so the frame build reuses the same direction of play.
    """
    from silly_kicks.providers.sportec import (
        derive_idsse_home_team_start_left,
        derive_idsse_home_team_start_left_extratime,
        parse_dfl_events,
        parse_dfl_match_info,
        shape_events_to_native,
    )
    from silly_kicks.spadl import sportec as sportec_spadl

    bare_id = str(match_id).removeprefix("DFL-MAT-")  # parser expects the bare DFL MatchId
    mi = parse_dfl_match_info(str(paths["metadata"]))

    # Events: parse -> shape -> derive direction-of-play from the DFL KickOff -> native SPADL.
    native_evt = shape_events_to_native(parse_dfl_events(str(paths["events"]), match_info=mi, match_id=bare_id))
    hsl = derive_idsse_home_team_start_left(native_evt, mi.home_team_id)
    hsl_et = derive_idsse_home_team_start_left_extratime(native_evt, mi.home_team_id)
    # Surface the DFL native shot xG (``shot_x_g``) as the uniform ``xg`` where present (older bronze
    # may omit it) -- the TF-46 corner memo's per-provider xG companion; see _normalize_native_xg.
    preserve = ["shot_x_g"] if "shot_x_g" in native_evt.columns else None
    actions, _evt_report = sportec_spadl.convert_to_actions(
        native_evt,
        home_team_id="home",  # native_evt.team carries the 'home'/'away' label, not the CLU id
        home_team_start_left=hsl,
        home_team_start_left_extratime=hsl_et,
        preserve_native=preserve,
    )
    actions = _normalize_native_xg(actions, "shot_x_g")
    # The native converter echoes the 'home'/'away' label as the SPADL team_id, but the tracking
    # frames key team by the DFL CLU id. The ADR-028 per-action LTR re-projection joins actions to
    # frames on team_id, so they MUST share a namespace -- the retired kloppy path used CLU on both
    # sides. Remap the action team_id back to the CLU id so away-team tracking geometry re-projects
    # correctly ('unknown'-team rows keep their label and produce NaN geometry, as before).
    actions["team_id"] = (
        actions["team_id"].map({"home": mi.home_team_id, "away": mi.away_team_id}).fillna(actions["team_id"])
    )
    return actions, mi, hsl, hsl_et


def _build_idsse(paths, match_id, tracking_limit, *, with_velocity: bool = True):
    """IDSSE (DFL/Sportec XML) via the silly-kicks DFL parse+shape port (ADR-031 T3).

    Single-sources the DFL parser: ``providers.sportec.parse_dfl_*`` (bytes -> RAW bronze) ->
    ``shape_*_to_native`` -> the NATIVE silly-kicks ``spadl.sportec`` / ``tracking.sportec``
    converters. This replaces the former kloppy event + loader-local kloppy tracking path
    (``_kloppy_tracking_to_frames``), which produced y-INVERTED frames (ADR-031 / the
    kloppy-tracking-y bug). ``home_team_start_left`` is derived from the DFL ``<KickOff>``
    events (authoritative). Tracking frames are emitted ``absolute_frame`` (matching the prior
    harness convention) then preprocessed (smooth + velocities) consumer-side. The actions come
    from :func:`_idsse_actions`, which the events-only load shares.
    """
    from silly_kicks.providers.sportec import parse_dfl_tracking, shape_tracking_to_native
    from silly_kicks.tracking import sportec as sportec_tracking

    actions, mi, hsl, hsl_et = _idsse_actions(paths, match_id)
    bare_id = str(match_id).removeprefix("DFL-MAT-")  # parser expects the bare DFL MatchId

    # Tracking: parse -> shape -> native frames. The port parses the FULL positions XML; honour
    # the dev-loop ``tracking_limit`` by capping to the first N distinct frames AFTER parse (the
    # whole-file parse is the cost of single-sourcing the DFL parser; the kloppy path capped at
    # read time). game_id flows from match_id through both native converters, so the prior
    # game_id-None stamp is no longer needed.
    native_trk = shape_tracking_to_native(parse_dfl_tracking(str(paths["tracking"]), match_info=mi, match_id=bare_id))
    if tracking_limit:
        keep = sorted(native_trk["frame_id"].unique())[:tracking_limit]
        native_trk = native_trk[native_trk["frame_id"].isin(keep)].reset_index(drop=True)
    frames, _trk_report = sportec_tracking.convert_to_frames(
        native_trk,
        home_team_id=mi.home_team_id,  # native_trk.team_id carries the DFL CLU id
        home_team_start_left=hsl,
        home_team_start_left_extratime=hsl_et,
        output_convention="absolute_frame",
    )
    return actions, _preprocess(frames, with_velocity=with_velocity), mi.home_team_id


_GS_EVENT_FIELD_MAP = {
    # possessionEvents.<key> -> flat column
    "possession_event_type": "possessionEventType",
    "body_type": "bodyType",
    "ball_height_type": "ballHeightType",
    "pass_outcome_type": "passOutcomeType",
    "pass_type": "passType",
    "incompletion_reason_type": "incompletionReasonType",
    "cross_outcome_type": "crossOutcomeType",
    "cross_type": "crossType",
    "cross_zone_type": "crossZoneType",
    "shot_outcome_type": "shotOutcomeType",
    "nonEvent": "nonEvent",
    "shot_type": "shotType",
    "shot_nature_type": "shotNatureType",
    "shot_initial_height_type": "shotInitialHeightType",
    "save_height_type": "saveHeightType",
    "save_rebound_type": "saveReboundType",
    "carry_type": "carryType",
    "ball_carry_outcome": "ballCarryOutcome",
    "carry_intent": "carryIntent",
    "carry_defender_player_id": "carryDefenderPlayerId",
    "challenge_type": "challengeType",
    "challenge_outcome_type": "challengeOutcomeType",
    "challenger_player_id": "challengerPlayerId",
    "challenge_winner_player_id": "challengeWinnerPlayerId",
    "tackle_attempt_type": "tackleAttemptType",
    "clearance_outcome_type": "clearanceOutcomeType",
    "rebound_outcome_type": "reboundOutcomeType",
    "keeper_touch_type": "keeperTouchType",
    "touch_outcome_type": "touchOutcomeType",
    "touch_type": "touchType",
}


def _gs_flatten_events(events_json: list[dict], roster: pd.DataFrame) -> pd.DataFrame:
    """Flatten raw GS gameEvents/possessionEvents JSON -> spadl.gradientsports EXPECTED_INPUT_COLUMNS.

    Ports tests/spadl/test_gradientsports.py::_load_synthetic_events, with the real roster used to
    fill challenger/winner team ids (player_id -> team_id).
    """
    pid_to_team = dict(zip(roster["player_id"], roster["team_id"], strict=False))
    rows = []
    for ev in events_json:
        ge = ev.get("gameEvents") or {}
        pe = ev.get("possessionEvents") or {}
        f0 = ev.get("fouls") or {}
        ball = (ev.get("ball") or [{}])[0] if ev.get("ball") else {}
        row = {
            "game_id": ev["gameId"],
            "event_id": ev["gameEventId"],
            "possession_event_id": ev.get("possessionEventId"),
            "period_id": ge.get("period"),
            # The converter no longer reads time_seconds (ADR-133): it times each action as
            # event_time minus its period's kickoff start_time. startGameClock stays in the flat frame.
            "time_seconds": ge.get("startGameClock"),
            # The game event's start video time: the kickoff anchor and the first sort tiebreak.
            "start_time": ev.get("startTime"),
            # The possession event's own video time: the source of the action's time_seconds.
            "event_time": ev.get("eventTime"),
            "team_id": ge.get("teamId"),
            "player_id": ge.get("playerId"),
            "game_event_type": ge.get("gameEventType"),
            "set_piece_type": ge.get("setpieceType"),
            "ball_x": ball.get("x"),
            "ball_y": ball.get("y"),
            "foul_type": f0.get("foulType"),
            "on_field_offense_type": f0.get("onFieldOffenseType"),
            "final_offense_type": f0.get("finalOffenseType"),
            "on_field_foul_outcome_type": f0.get("onFieldFoulOutcomeType"),
            "final_foul_outcome_type": f0.get("finalFoulOutcomeType"),
            "challenger_team_id": None,
            "challenge_winner_team_id": None,
        }
        for col, key in _GS_EVENT_FIELD_MAP.items():
            row[col] = pe.get(key)
        rows.append(row)
    df = pd.DataFrame(rows)

    def _team_for(pid):
        if pid is None or pd.isna(pid):
            return pd.NA
        return pid_to_team.get(int(pid), pd.NA)

    df["challenger_team_id"] = df["challenger_player_id"].map(_team_for)
    df["challenge_winner_team_id"] = df["challenge_winner_player_id"].map(_team_for)
    for col in (
        "possession_event_id",
        "player_id",
        "team_id",
        "carry_defender_player_id",
        "challenger_player_id",
        "challenger_team_id",
        "challenge_winner_player_id",
        "challenge_winner_team_id",
    ):
        df[col] = df[col].astype("Int64")
    df["game_id"] = df["game_id"].astype("int64")
    df["event_id"] = df["event_id"].astype("int64")
    df["period_id"] = df["period_id"].astype("int64")
    df["time_seconds"] = df["time_seconds"].astype("float64")
    df["start_time"] = df["start_time"].astype("float64")
    df["event_time"] = df["event_time"].astype("float64")
    df["ball_x"] = df["ball_x"].astype("float64")
    df["ball_y"] = df["ball_y"].astype("float64")
    return df


def _dedupe_gs_frame_records(frames_json: list[dict]) -> list[dict]:
    """Drop duplicate Gradient Sports frame records, keep-first per ``(period, frameNum)``.

    Some GS tracking exports ship the SAME ``(period, frameNum)`` record multiple times — observed
    up to 16 content-divergent copies of a single frame (overlapping data chunks). Left in, each
    duplicate fans out one row per entity at that frame key, so an action linked to such a frame
    sees N x the players + N ball rows. That crashes ``bekkers_pi`` (a 3-D ``ball_pos`` broadcast
    error) and silently inflates the inputs to pitch-control / DAS / team-shape. Keeping the first
    occurrence restores the ADR-004 contract of one row per ``(period, frame, player)``.
    """
    seen: set[tuple] = set()
    out: list[dict] = []
    for fr in frames_json:
        key = (fr["period"], fr["frameNum"])
        if key in seen:
            continue
        seen.add(key)
        out.append(fr)
    return out


class _GsMatch(NamedTuple):
    """What the Gradient Sports frame build needs from the metadata / roster / events half."""

    game_id: int
    home_team_id: int
    away_team_id: int
    home_team_start_left: bool
    home_team_start_left_extratime: bool | None  # as RESOLVED on the events (see _gradientsports_actions)
    roster: pd.DataFrame


def _gradientsports_actions(paths):
    """The ACTIONS half of :func:`_build_gradientsports`: ``(actions, match)`` from the metadata,
    roster and gameEvents JSON only -- never the tracking file.

    The extra-time direction is resolved HERE, on the events, and handed to the frame build in
    ``match``: ``_apply_et_direction`` is idempotent on a concrete flag, and on a missing one it drops
    extra time from both tables, so actions and frames stay ET-consistent exactly as when the frame
    block resolved it first.
    """
    from silly_kicks.spadl import gradientsports as gs_spadl

    with open(paths["metadata"], encoding="utf-8") as fh:
        meta = json.load(fh)
    meta = meta[0] if isinstance(meta, list) else meta  # GS metadata is a 1-element list (PR-A)
    home_team_id = int(meta["homeTeam"]["id"])
    away_team_id = int(meta["awayTeam"]["id"])
    home_start_left = bool(meta.get("homeTeamStartLeft", True))
    home_start_left_et = meta.get("homeTeamStartLeftExtraTime")

    with open(paths["roster"], encoding="utf-8") as fh:
        roster_raw = json.load(fh)
    roster = pd.DataFrame(
        {
            "team_id": [int(r["team"]["id"]) for r in roster_raw],
            "shirt_number": [str(r["shirtNumber"]) for r in roster_raw],
            "player_id": [int(r["player"]["id"]) for r in roster_raw],
            "position_group_type": [r.get("positionGroupType") for r in roster_raw],
        }
    )
    game_id = int(meta.get("id", meta.get("gameId", 0)) or 0)

    with open(paths["events"], encoding="utf-8") as fh:
        events_json = json.load(fh)
    events_df = _gs_flatten_events(events_json, roster)
    # Both converters are per-period-absolute (each raises on ET without the flag). Resolve the flag
    # here and hand the SAME value to the frame build, so actions + frames stay ET-consistent.
    events_df, home_start_left_et = _apply_et_direction(
        events_df, home_start_left_et, label=f"gradientsports {game_id} events"
    )
    actions, _r2 = gs_spadl.convert_to_actions(
        events_df,
        home_team_id=home_team_id,
        home_team_start_left=home_start_left,
        home_team_start_left_extratime=home_start_left_et,
    )
    return actions, _GsMatch(game_id, home_team_id, away_team_id, home_start_left, home_start_left_et, roster)


def _build_gradientsports(paths, tracking_limit=None, *, with_velocity: bool = True):
    """Gradient Sports: flatten JSONL tracking + roster -> add_gradientsports_player_ids -> frames;
    flatten gameEvents JSON -> SPADL via spadl.gradientsports. Ports the PR-A e2e + GS SPADL test.

    The actions and the resolved extra-time direction come from :func:`_gradientsports_actions`,
    which the events-only load shares.
    """
    import bz2

    from silly_kicks.tracking.gradientsports import add_gradientsports_player_ids, convert_to_frames

    actions, match = _gradientsports_actions(paths)
    game_id, home_team_id, away_team_id, home_start_left, home_start_left_et, roster = match

    raw = Path(paths["tracking"]).read_bytes()
    text = bz2.decompress(raw).decode("utf-8") if raw[:2] == b"BZ" else raw.decode("utf-8")
    frames_json = [json.loads(line) for line in text.splitlines() if line.strip()]
    frames_json = _dedupe_gs_frame_records(frames_json)  # GS ships some (period, frame) records 2-16x
    if tracking_limit:
        frames_json = frames_json[:tracking_limit]
    jersey_frames = pd.DataFrame(_gs_frame_rows(frames_json, game_id))
    resolved, _rep = add_gradientsports_player_ids(
        jersey_frames, roster, home_team_id=home_team_id, away_team_id=away_team_id
    )
    # Extra time needs the ET start direction; the GS converter raises without it. The flag was
    # resolved on the events above (idempotent here); a missing one drops ET frames as it drops ET events.
    resolved, home_start_left_et = _apply_et_direction(resolved, home_start_left_et, label=f"gradientsports {game_id}")
    frames, _r = convert_to_frames(
        resolved,
        home_team_id=home_team_id,
        home_team_start_left=home_start_left,
        home_team_start_left_extratime=home_start_left_et,
    )
    return actions, _preprocess(frames, with_velocity=with_velocity), str(home_team_id)


def _gs_frame_rows(frames_json: list[dict], game_id) -> list[dict]:
    """One row per player and ball object of each Gradient Sports frame record (before the jersey -> id resolution).

    Each object's RAW per-object flags ride along (refit 4.144.0): ``visibility`` -> ``visibility_native`` and
    ``confidence`` -> ``confidence_native`` of ``homePlayers`` / ``awayPlayers`` / ``balls`` -- never the
    ``*Smoothed`` copies, whose flags describe the provider's smoothed track. A record with no ball object has no
    ball row.
    """
    rows = []
    for fr in frames_json:
        base = dict(
            game_id=game_id,
            period_id=int(fr["period"]),
            frame_id=int(fr["frameNum"]),
            # Period-relative (ADR-017; tracking/gradientsports.py:70), the clock the GS events use
            # (ADR-133). periodGameClockTime is the match clock: periodElapsedTime + 0/2700/5400/6300 s.
            time_seconds=float(fr.get("periodElapsedTime", 0.0)),
            frame_rate=29.97,
            z=0.0,
            speed_native=float("nan"),
            ball_state="alive",
        )
        for side, key in (("home", "homePlayers"), ("away", "awayPlayers")):
            for p in fr.get(key, []):
                rows.append(
                    {
                        **base,
                        "team_side": side,
                        "jersey_number": str(p["jerseyNum"]),
                        "is_ball": False,
                        "x_centered": float(p["x"]),
                        "y_centered": float(p["y"]),
                        "visibility_native": p.get("visibility"),
                        "confidence_native": p.get("confidence"),
                    }
                )
        for b in fr.get("balls", []):
            ball_z = b.get("z")
            rows.append(
                {
                    **base,
                    "team_side": None,
                    "jersey_number": None,
                    "is_ball": True,
                    "x_centered": float(b["x"]),
                    "y_centered": float(b["y"]),
                    # ball z IS in the raw GS feed (probe 2026-06-10: present on 100% of
                    # ball records); the old base z=0.0 silently flattened it. Players
                    # keep z=0.0 (no z in GS player records). TF-48 depends on real ball z.
                    "z": float(ball_z) if ball_z is not None else float("nan"),
                    "visibility_native": b.get("visibility"),
                    "confidence_native": b.get("confidence"),
                }
            )
    return rows
