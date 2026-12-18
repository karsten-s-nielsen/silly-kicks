"""pining-for-the-data loader for the TF-24 calibration harness.

Provider-agnostic fetch from the gated mock provider API (two-step Bearer -> 302 -> presigned
S3). Serves SkillCorner (public), IDSSE (public), Gradient Sports (owner). The artifact formats +
key names differ per provider, so conversion dispatches on provider.

No local paths, no committed data — token from PINING_FOR_THE_DATA_TOKEN (owner) or the public
default; base URL from PINING_API_URL.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
import warnings
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Literal, cast, overload

import numpy as np
import pandas as pd

from scripts._driver_sources import (  # noqa: F401 -- re-exported (docs/PRIVATE_CONSUMERS.md)
    CORPUS_CACHE_ENV,
    LoadedMatch,
    resolve_cache_dir,
)
from scripts._item_outcome import (
    ItemExcluded,  # leaf module; MatchExcluded subclasses it
    Load,
)
from scripts._parquet_bytes import read_parquet_file
from scripts._typed_store import typed_tables

#: The form of the frames that this loader gives. It is in the token of each stored result that comes from them
#: (``_driver.for_each`` checks it). A change that gives other frames needs a new value: a change of the bridge, of a
#: typed reader or of the steps after them (ADR-145).
FRAMES_FORM = "typed-2"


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


def read_match_list(path: str | Path | None) -> tuple[dict[str, list[str]] | None, str | None]:
    """The list of a ``--match-ids-json`` file, ``{"<provider>": ["<id>", ...]}``, and the sha256 of the file. A fit
    writes the hash into its result, so the result shows which matches it read. ``None`` twice with no file."""
    if path is None:
        return None, None
    raw = Path(path).read_bytes()
    match_ids = json.loads(raw)
    if not match_ids:
        raise ValueError(f"{path}: the list of matches names no provider")
    return match_ids, hashlib.sha256(raw).hexdigest()


def _wanted_for_provider(
    manifest_ids: list[str],
    provider: str,
    match_ids: dict[str, list[str]] | None,
    max_per_provider: int | None,
) -> list[str]:
    """The match ids requested for one provider: the list's, else (with no list) the whole manifest, capped.

    A list that names no match of the provider is refused. An absent entry once meant each match of the manifest, so a
    run read matches outside its list and said nothing. ``_partition.providers_for_slice`` drops such providers.

    Extracted so :func:`load_matches` and :func:`select_match_ids` cannot disagree about what the
    corpus IS -- a corpus fingerprint computed by a second copy of this rule would drift from the
    extraction it is supposed to describe.
    """
    if match_ids and not match_ids.get(provider):
        raise ValueError(f"the list of matches names no match of {provider!r}: leave that provider out of the run")
    wanted = list(match_ids[provider] if match_ids else manifest_ids)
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
) -> tuple[list[MatchRef], Load[LoadedMatch]]:
    """The tracking source factory: ``(refs, load)`` for ``for_each`` (ADR-052 D14, reuse of the
    S-migration recipe's source step, owner-ratified 2026-09-23).

    ``refs`` is exactly ``list_match_refs`` (the requested corpus); ``load(ref)`` is exactly
    ``load_match(ref, events_only=False, …)`` with the cache dir resolved ONCE here (arg beats
    ``$SILLY_KICKS_CORPUS_CACHE_DIR`` beats unset). Gate-clean: it lists refs and loads one full match,
    so it is neither a stream loader (Rule A) nor a loading loop (Rule C). The events-only mode has its
    own factory (``scripts._events_admission.events_only_loader``), so the surface is symmetric. ``load``
    has the form of its frames, :data:`FRAMES_FORM`.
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

    return refs, Load(load, FRAMES_FORM)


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

    def _build(paths, store=None):
        if events_only:
            actions, home = _build_match_actions(provider, match_id, paths)
            return actions, None, home, None, None
        return _build_match(provider, match_id, paths, tracking_limit, with_velocity=with_velocity, store=store)

    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            if cache_dir is not None:
                # Persistent per-match cache dir (NOT a temp dir) — artifacts survive the call so
                # subsequent runs over the same corpus skip every download (cache hit in
                # _download_to_temp). The folder also keeps the typed tables of the match (`_typed_store`).
                dl_dir = Path(cache_dir) / provider / str(match_id)
                dl_dir.mkdir(parents=True, exist_ok=True)
                paths = _download_artifacts(
                    provider, match_id, artifacts, tok, base_url, dl_dir, use_cache=True, events_only=events_only
                )
                return _build(paths, dl_dir)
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


def _build_match(provider, match_id, paths, tracking_limit, *, with_velocity: bool = True, store=None):
    """Provider dispatch: parse artifacts into ``(actions, frames, home_team_id, visible_area, report)``.

    ``visible_area`` is the per-action SB360 freeze-frame polygon table (``action_id``/``polygon``)
    for statsbomb, and ``None`` for the tracking providers, which carry no per-action visible area.
    ``report`` is the ``GeometryGateReport`` for skillcorner; ``None`` for providers with no geometry gate.
    ``store`` is the folder that keeps the typed tables of the match, or ``None`` (``_typed_store``).
    ``load_matches`` reads ``report.geometry_excluded`` to DROP a geometrically-broken skillcorner
    match. The 5-tuple arity is uniform across providers so the retry wrapper + caller unpack cleanly.
    """
    # ADR-130: every tracking provider's frames leave here with `stoppage_state` / `stoppage_source`. IDSSE frames
    # record the dead ball (`ball_state`); SkillCorner and Gradient Sports frames do not, so their spans come from
    # the SkillCorner game-interruption markers and the Gradient Sports restart and goal actions.
    from silly_kicks.tracking import event_stoppage_spans, skillcorner_stoppage_spans, with_stoppage_state

    if provider == "idsse":
        actions, frames, home = _build_idsse(paths, match_id, tracking_limit, with_velocity=with_velocity, store=store)
        return actions, with_stoppage_state(frames, spans=None), home, None, None
    if provider == "skillcorner":
        actions, frames, home, report = _build_skillcorner(
            paths, match_id, tracking_limit, with_velocity=with_velocity, store=store
        )
        spans = skillcorner_stoppage_spans(_read_skillcorner_events(paths))
        return actions, with_stoppage_state(frames, spans=spans), home, None, report
    if provider == "gradientsports":
        actions, frames, home = _build_gradientsports(paths, tracking_limit, with_velocity=with_velocity, store=store)
        return actions, with_stoppage_state(frames, spans=event_stoppage_spans(actions)), home, None, None
    if provider == "statsbomb":
        # SB360 freeze-frames carry no per-player temporal history, so `tracking_limit` (a frame
        # cap for continuous tracking) is inapplicable and deliberately ignored.
        return build_statsbomb_match(paths, match_id)
    raise ValueError(f"unknown pining provider {provider!r}")


def _build_match_actions(provider, match_id, paths):
    """Events-only provider dispatch: ``(actions, home_team_id)`` without touching ``paths["tracking"]``.

    Each provider's ACTIONS half is the same function its full builder calls, so the events-only
    actions are the full build's actions by construction (and test-pinned byte-identical).
    """
    if provider == "idsse":
        return _idsse_actions(paths, match_id)
    if provider == "skillcorner":
        return _skillcorner_actions(paths)
    if provider == "gradientsports":
        return _gradientsports_actions(paths)
    if provider == "statsbomb":
        actions, home = _statsbomb_actions(paths, match_id)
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

    silly-kicks ships NO xG model by design (ADR-110 raw primitives; ADR-085 injected PSxG) -- xG is a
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
    actions (the contract every provider's events-only path holds). Returns ``(actions, home_team_id)``.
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
    return actions, home


def build_statsbomb_match(paths, match_id):
    """Build one SB360 match from its pining artifacts into the widened 5-tuple.

    ``paths`` maps the normalised roles ``events``, ``freeze_frames`` and ``metadata`` (required) plus
    ``roster`` (optional) to files -- ``.json`` or ``.json.gz``. The frames and the seen areas come from the
    typed tables (ADR-146). Roster, when present, adds identity columns to ``actions``.

    Returns ``(actions, frames, home_team_id, visible_area, report=None)``. The frames show the home team to
    the right, and each area the acting team. ``_preprocess`` is NOT
    run -- freeze-frames have no velocity to derive (``speed_source == "unavailable"``).
    """
    from silly_kicks.bridge import to_frames, to_visible_area

    actions, home = _statsbomb_actions(paths, match_id)
    tables = typed_tables("statsbomb", paths, store=None)
    return actions, _with_action_ids(to_frames(tables)), home, to_visible_area(tables, actions), None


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


def _typed_frames(provider, paths, *, store) -> pd.DataFrame:
    """The frames of one whole match from its typed tables (ADR-145), and the warning on its keepers."""
    from silly_kicks.bridge import to_frames
    from silly_kicks.tracking.frame_checks import validate_keeper_count

    frames = to_frames(typed_tables(provider, paths, store=store))
    validate_keeper_count(frames)
    return frames


def _with_action_ids(frames: pd.DataFrame, game_id: str | None = None) -> pd.DataFrame:
    """``frames`` (changed in place) with the ids as the actions of the match have them: ``game_id``, or integers.

    The ids of the typed tables are text. With no ``game_id``, each id column becomes an integer column, as the Gradient
    Sports actions have it. A column has ONE form: an id that is no integer keeps its whole column as text.
    """
    if game_id is not None:
        frames["game_id"] = pd.Series(game_id, index=frames.index, dtype=object)  # an array becomes `str` on pandas 3
        return frames
    nullable = pd.Int64Dtype()
    for column, dtype in (("game_id", np.dtype("int64")), ("player_id", nullable), ("team_id", nullable)):
        if all(text.isdigit() for text in frames[column].dropna().unique()):
            frames[column] = pd.to_numeric(frames[column]).astype(dtype)
    frames["team_id"] = frames["team_id"].astype("category")
    return frames


def _capped(frames: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """The first ``limit`` frames, by period and frame, that hold a player record; all of them with no limit.

    The limit bounds the work after the read. A feed can open with thousands of frames that show nobody (a
    SkillCorner pre-match prefix), so a frame with no player does not count.
    """
    if not limit:
        return frames
    keys = ["period_id", "frame_id"]
    first = frames.loc[~frames["is_ball"], keys].drop_duplicates().head(limit)
    return frames.merge(first, on=keys)


def build_skillcorner_frames(paths, match_id, tracking_limit, *, with_velocity: bool = True, store=None):
    """The preprocessed frames of one SkillCorner match, and the report of its geometry gate.

    ``match_id`` is PASSED IN, never parsed from a path -- it becomes ``game_id``, the CV grouping
    key. Returns ``(frames, GeometryGateReport)``; ``load_match`` reads the report to DROP a
    geometrically-broken match. Reused by ``_build_skillcorner`` (calibration), the shape-graph
    driver and the TF-27 GK-roster e2e.
    """
    from silly_kicks.tracking.frame_checks import geometry_rate_gate, validate_off_pitch_rows

    frames = _with_action_ids(_typed_frames("skillcorner", paths, store=store), str(match_id))
    validate_off_pitch_rows(frames)
    report = geometry_rate_gate(frames)
    return _preprocess(_capped(frames, tracking_limit), with_velocity=with_velocity), report


def _skillcorner_actions(paths, frames=None):
    """The ACTIONS half of :func:`_build_skillcorner`: ``(actions, home_team_id)``.

    The typed tables of the match file and the events file through the bridge (ADR-146). The events-only load has no
    ``frames``, so no restart has the time of its kick there.
    """
    from silly_kicks.bridge import to_actions

    tables = typed_tables("skillcorner", {role: paths[role] for role in ("metadata", "events")}, store=None)
    return to_actions(tables, frames), tables["metadata"].to_pylist()[0]["home_team_id"]


def _read_skillcorner_events(paths) -> pd.DataFrame:
    """The SkillCorner dynamic-events table (CSV, or parquet in the newer artifact schema)."""
    ev_path = paths["events"]
    if str(ev_path).endswith(".parquet"):
        return read_parquet_file(ev_path)
    return pd.read_csv(ev_path, low_memory=False)


def _build_skillcorner(paths, match_id, tracking_limit, *, with_velocity: bool = True, store=None):
    """SkillCorner: frames and actions from the typed tables.

    Returns ``(actions, frames, home_team_id, report)``. ``report`` is the ``GeometryGateReport``;
    ``load_match`` reads ``report.geometry_excluded`` to DROP a geometrically-broken match. The
    actions come from :func:`_skillcorner_actions`, which the events-only load shares.
    """
    frames, report = build_skillcorner_frames(paths, match_id, tracking_limit, with_velocity=with_velocity, store=store)
    actions, home_team_id = _skillcorner_actions(paths, frames)
    return actions, frames, home_team_id, report


def _idsse_actions(paths, match_id):
    """The ACTIONS half of :func:`_build_idsse`: ``(actions, home_team_id)``.

    Parses the DFL match info + events XML only (never the positions file) -> native SPADL, with
    ``home_team_start_left`` (+ extra time) derived from the DFL ``<KickOff>`` events (authoritative).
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
    return actions, mi.home_team_id


def _build_idsse(paths, match_id, tracking_limit, *, with_velocity: bool = True, store=None):
    """IDSSE (DFL/Sportec XML): frames from the typed tables, then preprocessed (smooth + velocities).

    The actions come from :func:`_idsse_actions`, which the events-only load shares. The frames have
    its ``game_id``: the bare DFL MatchId.
    """
    actions, home_team_id = _idsse_actions(paths, match_id)
    frames = _with_action_ids(_typed_frames("idsse", paths, store=store), str(match_id).removeprefix("DFL-MAT-"))
    return actions, _preprocess(_capped(frames, tracking_limit), with_velocity=with_velocity), home_team_id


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


def _gradientsports_actions(paths):
    """The ACTIONS half of :func:`_build_gradientsports`: ``(actions, home_team_id)`` from the metadata,
    roster and gameEvents JSON only -- never the tracking file.

    With no extra-time direction in the metadata, ``_apply_et_direction`` drops the events of extra time.
    The frames of those periods stay: the typed reader takes their direction from the keepers.
    """
    from silly_kicks.spadl import gradientsports as gs_spadl

    with open(paths["metadata"], encoding="utf-8") as fh:
        meta = json.load(fh)
    meta = meta[0] if isinstance(meta, list) else meta  # GS metadata is a 1-element list (PR-A)
    home_team_id = int(meta["homeTeam"]["id"])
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
    events_df, home_start_left_et = _apply_et_direction(
        events_df, home_start_left_et, label=f"gradientsports {game_id} events"
    )
    actions, _r2 = gs_spadl.convert_to_actions(
        events_df,
        home_team_id=home_team_id,
        home_team_start_left=home_start_left,
        home_team_start_left_extratime=home_start_left_et,
    )
    return actions, str(home_team_id)


def _build_gradientsports(paths, tracking_limit=None, *, with_velocity: bool = True, store=None):
    """Gradient Sports: frames from the typed tables; flatten gameEvents JSON -> SPADL via spadl.gradientsports.

    The actions come from :func:`_gradientsports_actions`, which the events-only load shares. The frames
    have their integer ids.
    """
    from silly_kicks.tracking import validate_gk_position_clamp

    actions, home_team_id = _gradientsports_actions(paths)
    frames = _with_action_ids(_typed_frames("gradientsports", paths, store=store))
    validate_gk_position_clamp(frames)
    return actions, _preprocess(_capped(frames, tracking_limit), with_velocity=with_velocity), home_team_id
