"""pining-for-the-data loader for the TF-24 calibration harness.

Provider-agnostic fetch from the gated mock provider API (two-step Bearer -> 302 -> presigned
S3). Serves SkillCorner (public), IDSSE (public), Gradient Sports (owner). The artifact formats +
key names differ per provider, so conversion dispatches on provider.

No local paths, no committed data — token from PINING_FOR_THE_DATA_TOKEN (owner) or the public
default; base URL from PINING_API_URL.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
import warnings
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Literal, cast, overload

import pandas as pd

from scripts._driver_sources import (  # noqa: F401 -- re-exported (docs/PRIVATE_CONSUMERS.md)
    CORPUS_CACHE_ENV,
    LoadedMatch,
    resolve_cache_dir,
)
from scripts._item_outcome import ItemExcluded  # leaf module; MatchExcluded subclasses it
from scripts._raw_build import (  # noqa: F401 -- MOVED verbatim; re-exported (docs/PRIVATE_CONSUMERS.md)
    _GS_EVENT_FIELD_MAP,
    _apply_et_direction,
    _attach_roster_identity,
    _build_gradientsports,
    _build_idsse,
    _build_match,
    _build_match_actions,
    _build_skillcorner,
    _dedupe_gs_frame_records,
    _gradientsports_actions,
    _gs_flatten_events,
    _gs_frame_rows,
    _GsMatch,
    _head_with_player_data,
    _idsse_actions,
    _normalize_native_xg,
    _preprocess,
    _read_json,
    _read_skillcorner_events,
    _sb_shot_xg_column,
    _sc_timestamp_seconds,
    _skillcorner_actions,
    _skillcorner_bronze,
    _statsbomb_actions,
    build_skillcorner_frames,
    build_statsbomb_match,
)

_DEFAULT_BASE_URL = "https://ozqgk9a3ji.execute-api.us-east-1.amazonaws.com/v1"
_PUBLIC_TOKEN = "test-token-pining-for-the-data"  # noqa: S105  # documented PUBLIC token, not a secret


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # surface the 302 as an HTTPError so we can read Location ourselves


def _base_url() -> str:
    return os.environ.get("PINING_API_URL", _DEFAULT_BASE_URL).rstrip("/")


def _resolve_token(token: str | None) -> str:
    # Owner token enables GS; otherwise the public token (SkillCorner + IDSSE).
    return token or os.environ.get("PINING_FOR_THE_DATA_TOKEN") or _PUBLIC_TOKEN


#: Offline manifest dir. When set, ``_list_matches`` reads ``<dir>/<provider>/matches.json`` (a staged
#: copy of the API's ``/{provider}/matches`` response) instead of the network, so an air-gapped run
#: (e.g. an HF Job over a staged corpus) enumerates matches with NO token and NO pining network. The
#: per-match artifacts still resolve from the local cache (``cache_dir``), so the whole load is offline.
PINING_MANIFEST_ENV = "SILLY_KICKS_PINING_MANIFEST_DIR"


def _list_matches(provider: str, token: str, base_url: str) -> list[dict]:
    """GET /{provider}/matches -> the matches list (id + artifacts map).

    Offline mode: when ``$SILLY_KICKS_PINING_MANIFEST_DIR`` is set, read the staged
    ``<dir>/<provider>/matches.json`` instead of the network (no token, no pining API) -- the air-gapped
    path for a staged corpus. Fail-loud if the staged manifest for ``provider`` is absent.
    """
    offline = os.environ.get(PINING_MANIFEST_ENV, "").strip()
    if offline:
        staged = Path(offline) / provider / "matches.json"
        if not staged.exists():
            raise FileNotFoundError(
                f"offline pining manifest for {provider!r} not found at {staged} "
                f"(unset {PINING_MANIFEST_ENV} to use the API, or stage the manifest there)"
            )
        return json.loads(staged.read_text()).get("matches", [])
    req = urllib.request.Request(  # noqa: S310
        f"{base_url}/{provider}/matches", headers={"Authorization": f"Bearer {token}"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
        return json.loads(resp.read()).get("matches", [])


def match_visibility(
    providers: list[str], *, token: str | None = None, base_url: str | None = None
) -> dict[tuple[str, str], str]:
    """Map (provider, match_id) -> "public" | "private" from the pining manifest (spec 3.2).

    FAIL-CLOSED: a match whose manifest omits ``visibility`` is treated as **private**. A new
    match can never silently enter the public training arm (the licensing control -- public-vs-
    owner is keyed on this field, never on the provider name).
    """
    tok = _resolve_token(token)
    base = base_url or _base_url()
    out: dict[tuple[str, str], str] = {}
    for provider in providers:
        for m in _list_matches(provider, tok, base):
            out[(provider, str(m["id"]))] = str(m.get("visibility", "private"))
    return out


def _partial_path(dest: Path) -> Path:
    """A per-call temp name beside ``dest``: two processes fetching the same artifact never interleave
    writes into one file; each atomically replaces ``dest`` with identical bytes (spec 0.12)."""
    return dest.with_name(f"{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.partial")


def _download_to_temp(
    provider: str,
    match_id: str,
    artifact_key: str,
    token: str,
    base_url: str,
    dest_dir: Path,
    *,
    use_cache: bool = False,
    filename: str | None = None,
) -> Path:
    """Two-step: bearer GET -> 302 Location -> presigned GET (no bearer) -> stream to a file.

    Streams so the ~419 MB IDSSE tracking.xml never sits fully in memory. When ``use_cache`` and a
    non-empty ``dest`` already exists, returns it WITHOUT re-fetching (the cache hit — re-runs over
    the same corpus skip every download). Writes go to a ``.partial`` sibling that is atomically
    renamed into place only on a complete stream, so a crashed/retried download never leaves a
    corrupt cache entry (a partial is simply re-fetched on the next attempt).
    """
    dest = dest_dir / (
        _dest_name(provider, match_id, artifact_key, filename)
        if filename is not None
        else f"{provider}_{match_id}_{artifact_key}"
    )
    if use_cache and dest.exists() and dest.stat().st_size > 0:
        return dest  # cache hit — no network
    opener = urllib.request.build_opener(_NoRedirect)
    url = f"{base_url}/{provider}/matches/{match_id}/{artifact_key}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})  # noqa: S310
    location = None
    try:
        opener.open(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307):
            location = exc.headers.get("Location")
        else:
            raise
    if not location:
        raise RuntimeError(f"pining {provider}/{match_id}/{artifact_key}: expected a 302 redirect")
    partial = _partial_path(dest)
    with urllib.request.urlopen(location, timeout=600) as resp, open(partial, "wb") as fh:  # noqa: S310
        while True:
            chunk = resp.read(1 << 20)  # 1 MiB
            if not chunk:
                break
            fh.write(chunk)
    partial.replace(dest)  # atomic — no partial cache entry on a mid-stream crash
    return dest


def _artifact_key(artifacts: dict, *, suffix: str, role: str) -> str:
    """Resolve an artifact KEY by filename suffix (canonical schema) or by ROLE (2026-07 schema).

    The canonical SkillCorner open-data matches key artifacts by match-id-prefixed filename
    (``1886347_match.json``); the owner-tier matches added in 2026-07 key them by role
    (``metadata`` -> ``metadata.json``). Try the suffix first, then the role.
    """
    for key, filename in artifacts.items():
        if str(filename).endswith(suffix):
            return key
    if role in artifacts:
        return role
    raise KeyError(f"no artifact ending with {suffix!r} and no role {role!r} in {sorted(artifacts)}")


def _dest_name(provider: str, match_id: str, artifact_key: str, filename: str) -> str:
    """Temp-file name that PRESERVES the artifact's extension.

    kloppy's ``identify_data_version`` sniffs the first byte: a gzipped tracking file under an
    extensionless name is seen as binary garbage and raises DeserializationError. The manifest's
    filename carries the extension, so use it. (Safe for IDSSE/GS, which magic-sniff -- but it
    CHANGES cache keys, so a pre-existing artifact cache is re-downloaded once.)
    """
    ext = "".join(Path(str(filename)).suffixes)
    return f"{provider}_{match_id}_{artifact_key}{ext}"


def _wanted_for_provider(
    manifest_ids: list[str],
    provider: str,
    match_ids: dict[str, list[str]] | None,
    max_per_provider: int | None,
) -> list[str]:
    """The match ids requested for one provider: explicit allowlist else the whole manifest, capped.

    Extracted so :func:`load_matches` and :func:`select_match_ids` cannot disagree about what the
    corpus IS -- a corpus fingerprint computed by a second copy of this rule would drift from the
    extraction it is supposed to describe.
    """
    wanted = (match_ids.get(provider) if match_ids else None) or list(manifest_ids)
    return wanted[:max_per_provider] if max_per_provider is not None else wanted


@dataclasses.dataclass(frozen=True)
class MatchRef:
    """A cheap, loadable reference to one corpus match (ADR-052 D14).

    ``artifacts`` is the manifest entry's artifact map, already fetched by the listing, so loading a
    ref needs no second manifest call. It is excluded from equality, hashing and repr: a ref IS its
    key. ``for_each`` computes ``key(ref)`` and its resume/exclusion checks BEFORE ``load_match(ref)``,
    which is what makes resume-before-load possible.
    """

    provider: str
    match_id: str
    artifacts: Mapping[str, str] = dataclasses.field(default_factory=dict, compare=False, hash=False, repr=False)

    @property
    def key(self) -> tuple[str, str]:
        return (self.provider, self.match_id)


def list_match_refs(
    *,
    providers: list[str],
    match_ids: dict[str, list[str]] | None = None,
    max_per_provider: int | None = None,
    token: str | None = None,
    base_url: str | None = None,
) -> list[MatchRef]:
    """The matches a pass will ATTEMPT, as references -- each provider's manifest listed ONCE.

    Deliberately the *requested* corpus, not the *extracted* one: a match that ``load_match`` later
    EXCLUDES (the S1 geometry gate) is still listed, which is what lets ``for_each`` key it, persist
    its exclusion, and skip it on resume without loading it. Selection is ``_wanted_for_provider``, the
    rule the stream wrappers and ``select_match_ids`` share, so a fingerprint and an extraction cannot
    drift.
    """
    tok = _resolve_token(token)
    base = base_url or _base_url()
    refs: list[MatchRef] = []
    for provider in providers:
        manifest = {str(m["id"]): m for m in _list_matches(provider, tok, base)}
        for mid in _wanted_for_provider(list(manifest), provider, match_ids, max_per_provider):
            refs.append(MatchRef(provider, str(mid), dict(manifest[str(mid)]["artifacts"])))
    return refs


def select_match_ids(
    *,
    providers: list[str],
    match_ids: dict[str, list[str]] | None = None,
    max_per_provider: int | None = None,
    token: str | None = None,
    base_url: str | None = None,
) -> list[tuple[str, str]]:
    """The ``(provider, match_id)`` pairs a pass will ATTEMPT, in order -- ``list_match_refs``' keys.

    Deliberately the *requested* corpus, not the *extracted* one: a match may be excluded at load time
    (the S1 geometry gate), and a fingerprint keyed on the extracted set would then never match on a
    re-run -- a permanent cache miss for any corpus containing an excluded match.
    """
    return [
        r.key
        for r in list_match_refs(
            providers=providers, match_ids=match_ids, max_per_provider=max_per_provider, token=token, base_url=base_url
        )
    ]


class MatchExcluded(ItemExcluded):
    """``load_match`` excluded this match by a deterministic gate (ADR-052 D13).

    Raised for the SkillCorner S1 geometry gate on a TRACKING load (``details`` carries both measured
    off-pitch rates), and by the events-only admission layer (``scripts/_events_admission.py``) for an
    events-only SkillCorner load it does not admit.
    """


def load_match(
    ref: MatchRef,
    *,
    events_only: bool,
    tracking_limit: int | None = None,
    cache_dir: str | Path | None = None,
    token: str | None = None,
    base_url: str | None = None,
    with_velocity: bool = True,
) -> LoadedMatch:
    """Download (or read from the cache) and build ONE match (ADR-052 D14).

    ``events_only`` is keyword-only with NO default: every call site states which it wants, and the CI
    gate (Rule B) relies on it. ``events_only=True`` never requests the tracking artifact (nor the
    SB360 ``freeze_frames``) and never builds frames; the actions are byte-identical to the full
    build's, because each provider's actions half is the function its full builder calls.

    A PURE loader: it consults no admission artifact. The S1 geometry gate is part of building
    SkillCorner TRACKING, so a full SkillCorner load raises ``MatchExcluded`` (reason + both measured
    rates in ``details``) instead of returning geometrically-broken frames. An events-only SkillCorner
    load cannot run S1; admitting it is policy, and policy lives at the edge
    (``scripts._events_admission.events_only_loader``, CI Rule D).

    ``tracking_limit`` caps frames AFTER the provider's tracking parse (every native builder parses the
    whole file first), so it bounds memory, never parse time.
    """
    tok = _resolve_token(token)
    base = base_url or _base_url()
    actions, frames, home, visible_area, report = _build_match_with_retry(
        ref.provider,
        ref.match_id,
        ref.artifacts,
        tok,
        base,
        tracking_limit,
        cache_dir=resolve_cache_dir(cache_dir),
        events_only=events_only,
        with_velocity=with_velocity,
    )
    if not events_only and ref.provider == "skillcorner" and getattr(report, "geometry_excluded", False):
        # S1 geometry rate-gate (spec 4.4): a geometrically-broken SkillCorner match's tracking is
        # inadmissible. Rates go out as plain floats -- `ItemExcluded` requires JSON-safe details, and
        # the native builder hands back numpy scalars (interp 1/2).
        raise MatchExcluded(
            str(getattr(report, "geometry_reason", "")) or "S1 geometry gate",
            details={
                "player_off_pitch_rate": float(getattr(report, "player_off_pitch_rate", float("nan"))),
                "ball_off_pitch_rate": float(getattr(report, "ball_off_pitch_rate", float("nan"))),
            },
        )
    return LoadedMatch(
        ref.provider, ref.match_id, actions, frames, home, cast("pd.DataFrame | None", visible_area), report
    )


def pining_source(
    providers: list[str],
    *,
    match_ids: dict[str, list[str]] | None = None,
    max_per_provider: int | None = None,
    tracking_limit: int | None = None,
    cache_dir: str | Path | None = None,
    token: str | None = None,
    base_url: str | None = None,
    with_velocity: bool = True,
) -> tuple[list[MatchRef], Callable[[MatchRef], LoadedMatch]]:
    """The tracking source factory: ``(refs, load)`` for ``for_each`` (ADR-052 D14, reuse of the
    S-migration recipe's source step, owner-ratified 2026-09-23).

    ``refs`` is exactly ``list_match_refs`` (the requested corpus); ``load(ref)`` is exactly
    ``load_match(ref, events_only=False, …)`` with the cache dir resolved ONCE here (arg beats
    ``$SILLY_KICKS_CORPUS_CACHE_DIR`` beats unset). Gate-clean: it lists refs and loads one full match,
    so it is neither a stream loader (Rule A) nor a loading loop (Rule C). The events-only mode has its
    own factory (``scripts._events_admission.events_only_loader``), so the surface is symmetric.
    """
    cd = resolve_cache_dir(cache_dir)
    refs = list_match_refs(
        providers=providers, match_ids=match_ids, max_per_provider=max_per_provider, token=token, base_url=base_url
    )

    def load(ref: MatchRef) -> LoadedMatch:
        return load_match(
            ref,
            events_only=False,
            tracking_limit=tracking_limit,
            cache_dir=cd,
            token=token,
            base_url=base_url,
            with_velocity=with_velocity,
        )

    return refs, load


def load_matches(
    *,
    providers: list[str],
    match_ids: dict[str, list[str]] | None = None,
    token: str | None = None,
    tracking_limit: int | None = None,
    max_per_provider: int | None = None,
    cache_dir: str | Path | None = None,
) -> Iterator[tuple[str, str, pd.DataFrame, pd.DataFrame, object]]:
    """Yield (provider, match_id, actions, frames, home_team_id) for each requested match.

    A THIN, tracking-only wrapper over ``list_match_refs`` + ``load_match(events_only=False)`` (ADR-052
    D14): it keeps its ``4ac26d0`` 5-tuple, the ``EXCLUDED ...`` stderr line and the ``excluded n/m``
    summary, so e2e tests and ad-hoc callers are unchanged. Corpus DRIVERS must not call it (CI Rule
    A): its stream re-downloads every finished match on resume, the defect this cycle removes. It
    carries no ``events_only`` keyword (CDLS-SPEC-29) -- an events-only pass goes through the admitted
    ``scripts._events_admission.events_only_loader``.

    ``tracking_limit`` caps frames per match (bounds memory for the ~419 MB IDSSE file); ``cache_dir``
    (or ``$SILLY_KICKS_CORPUS_CACHE_DIR``) persists raw artifacts under ``<root>/<provider>/<match_id>/``.
    """
    refs = list_match_refs(providers=providers, match_ids=match_ids, max_per_provider=max_per_provider, token=token)
    n_total = n_excluded = 0
    for ref in refs:
        n_total += 1
        try:
            m = load_match(ref, events_only=False, tracking_limit=tracking_limit, cache_dir=cache_dir, token=token)
        except MatchExcluded as exc:
            print(f"  EXCLUDED {ref.provider}/{ref.match_id}: {exc.reason}", file=sys.stderr)
            n_excluded += 1
            continue
        # events_only=False always builds frames (tracking-only wrapper), so frames is never None;
        # the cast keeps the 4ac26d0 non-optional 5-tuple its consumers were typed against.
        yield m.provider, m.match_id, m.actions, cast("pd.DataFrame", m.frames), m.home_team_id
    print(f"excluded {n_excluded}/{n_total} matches", file=sys.stderr)


def load_statsbomb_matches(
    *,
    match_ids: list[str] | None = None,
    token: str | None = None,
    max_matches: int | None = None,
    cache_dir: str | Path | None = None,
) -> Iterator[tuple[str, str, pd.DataFrame, pd.DataFrame, object, object]]:
    """Yield ``(provider, match_id, actions, frames, home_team_id, visible_area)`` for SB360 matches.

    The SB360 sibling of :func:`load_matches` -- a byte-identical, tracking-only wrapper over
    ``list_match_refs`` + ``load_match`` that also carries the per-action ``visible_area`` polygon the
    tracking providers have no analogue for. Corpus drivers must not call it (CI Rule A).
    """
    refs = list_match_refs(
        providers=["statsbomb"],
        match_ids={"statsbomb": match_ids} if match_ids else None,
        max_per_provider=max_matches,
        token=token,
    )
    for ref in refs:
        m = load_match(ref, events_only=False, cache_dir=cache_dir, token=token)
        yield "statsbomb", m.match_id, m.actions, cast("pd.DataFrame", m.frames), m.home_team_id, m.visible_area


@overload
def _build_match_with_retry(
    provider,
    match_id,
    artifacts,
    tok,
    base_url,
    tracking_limit,
    *,
    cache_dir=None,
    events_only: Literal[False] = False,
    with_velocity: bool = True,
    attempts: int = 3,
    backoff: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame, object, object, object]: ...


@overload
def _build_match_with_retry(
    provider,
    match_id,
    artifacts,
    tok,
    base_url,
    tracking_limit,
    *,
    cache_dir=None,
    events_only: Literal[True],
    with_velocity: bool = True,
    attempts: int = 3,
    backoff: float = 3.0,
) -> tuple[pd.DataFrame, None, object, None, None]: ...


def _build_match_with_retry(
    provider,
    match_id,
    artifacts,
    tok,
    base_url,
    tracking_limit,
    *,
    cache_dir=None,
    events_only: bool = False,
    with_velocity: bool = True,
    attempts: int = 3,
    backoff: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame | None, object, object, object]:
    """Download + build one match, retrying transient network/IO failures with a fresh temp dir.

    The pining fetch (Bearer -> 302 -> presigned S3) and kloppy's subsequent file reads can blip
    transiently — an empty/partial download surfaces as ``kloppy ... InputNotFoundError``, an S3 or
    DNS hiccup as ``urllib``/``OSError``. The TF-24 sweep re-downloads ~140 matches across its four
    fold-loads (2 phases x Stage 1 + Stage 2); a single un-retried blip would crash a whole stage,
    losing hours of Stage-2 enrichment. Retry with a fresh temp dir + linear backoff, then fail loud
    only if a match is genuinely unfetchable after ``attempts`` tries.

    ``events_only`` downloads no tracking artifact and builds the actions alone (``frames``,
    ``visible_area`` and ``report`` are ``None``); the full build is never reached.
    """
    import tempfile

    def _build(paths):
        if events_only:
            actions, home = _build_match_actions(provider, match_id, paths)
            return actions, None, home, None, None
        return _build_match(provider, match_id, paths, tracking_limit, with_velocity=with_velocity)

    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            if cache_dir is not None:
                # Persistent per-match cache dir (NOT a temp dir) — artifacts survive the call so
                # subsequent runs over the same corpus skip every download (cache hit in
                # _download_to_temp). The kloppy/build parse still re-runs; only the network is saved.
                dl_dir = Path(cache_dir) / provider / str(match_id)
                dl_dir.mkdir(parents=True, exist_ok=True)
                paths = _download_artifacts(
                    provider, match_id, artifacts, tok, base_url, dl_dir, use_cache=True, events_only=events_only
                )
                return _build(paths)
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                paths = _download_artifacts(
                    provider, match_id, artifacts, tok, base_url, tmp_dir, events_only=events_only
                )
                return _build(paths)
        except Exception as exc:  # transient network/IO (any source) — retried, then re-raised loud
            last_exc = exc
            if attempt < attempts:
                warnings.warn(
                    f"{provider} match {match_id}: load attempt {attempt}/{attempts} failed "
                    f"({type(exc).__name__}: {exc}); retrying in {backoff * attempt:.0f}s",
                    UserWarning,
                    stacklevel=2,
                )
                time.sleep(backoff * attempt)
    raise RuntimeError(
        f"{provider} match {match_id}: failed to load after {attempts} attempts (last error above)"
    ) from last_exc


def _artifact_roles(provider: str, artifacts: dict, *, events_only: bool = False) -> dict[str, str]:
    """``{normalised role: artifact key}`` a build of ``provider`` downloads.

    ``events_only`` drops the tracking-side role -- and never RESOLVES its key, so a match whose
    manifest lists no tracking artifact still yields its events. For StatsBomb the tracking-side role
    is ``freeze_frames`` (its own artifact, which the actions never read), so an events-only StatsBomb
    load drops it exactly as the tracking providers drop ``tracking`` (spec §4.1, CDLS-SPEC-03).
    """
    if provider == "idsse":
        roles = {"events": "events", "metadata": "metadata", "tracking": "tracking"}
    elif provider == "statsbomb":
        # SB360: freeze-frames are the tracking-side artifact; the actions half never reads them.
        roles = {"events": "events", "metadata": "metadata", "roster": "roster"}
        if not events_only:
            roles["freeze_frames"] = "freeze_frames"
    elif provider == "gradientsports":
        roles = {"events": "events", "metadata": "metadata", "roster": "roster", "tracking": "tracking"}
    elif provider == "skillcorner":
        roles = {
            "events": _artifact_key(artifacts, suffix="_dynamic_events.csv", role="events"),
            "metadata": _artifact_key(artifacts, suffix="_match.json", role="metadata"),
        }
        if not events_only:
            roles["tracking"] = _artifact_key(artifacts, suffix="_tracking_extrapolated.jsonl", role="tracking")
    else:
        raise ValueError(f"unknown pining provider {provider!r}")
    if events_only:
        roles.pop("tracking", None)  # skillcorner never added it (its key is not even resolved)
    return roles


def _download_artifacts(
    provider, match_id, artifacts, token, base_url, tmp_dir, *, use_cache: bool = False, events_only: bool = False
) -> dict[str, Path]:
    """Download the artifacts each provider needs, keyed by a NORMALISED role name."""
    roles = _artifact_roles(provider, artifacts, events_only=events_only)
    out: dict[str, Path] = {}
    for role, key in roles.items():
        artifact_key = key if key in artifacts else role
        out[role] = _download_to_temp(
            provider,
            match_id,
            artifact_key,
            token,
            base_url,
            tmp_dir,
            use_cache=use_cache,
            filename=artifacts.get(artifact_key),
        )
    return out
