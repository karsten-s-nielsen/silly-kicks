"""StatsBomb OPEN-DATA loader for the TF-54b bundled model + validation (public, redistributable).

The pining ``statsbomb`` provider is a private women's-soccer corpus; the bundled pass-completion
model and the construct-validity battery want the PUBLIC men's FIFA World Cup 2022 open data (the
corpus the spec + the ``@e2e`` test use, and the corpus the locked elite-defender prior matches).
StatsBomb open data is redistributable (github.com/statsbomb/open-data), so a model trained on it is
publicly reproducible.

Yields the same ``(provider, match_id, actions, frames, home_team_id)`` 5-tuple as
``scripts._loader_pining.load_matches`` so the ``for_each`` drivers consume it unchanged. Event-only:
``frames`` is an empty DataFrame (the counterfactual metric + the completion model never read frames).
``player_name`` is attached from the raw events (each carries ``player.{id, name}``) so the elite-prior
name resolution has real names to match, mirroring the pining path's roster join.

``statsbombpy`` is an optional ``scripts/`` dependency (network-gated); import is function-local.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import pandas as pd

from scripts._driver_sources import LoadedMatch, resolve_cache_dir

#: FIFA World Cup 2022 (male) -- the spec's corpus; the locked elite-defender prior matches it.
WORLD_CUP_2022 = (43, 106)

#: ADR-128 decision P6: the statsbomb/open-data COMMIT every open-data read uses. Set by the HF launcher in
#: every open-data job (and by `datasets record sb_open`); unset, open data floats on `master` as before.
OPEN_DATA_REVISION_ENV = "SILLY_KICKS_OPEN_DATA_REVISION"
#: TEST-ONLY: point statsbombpy at a local http server mirroring the open-data tree (never set in a job).
OPEN_DATA_BASE_ENV = "SILLY_KICKS_OPEN_DATA_BASE"
#: ``<repo>@<revision>`` of the staged open-data snapshot (HFU spec 14.7). Off-HF (verify's public builders) a
#: cache miss downloads that one file from the snapshot, never from GitHub. A job mounts the snapshot instead.
OPEN_DATA_SNAPSHOT_ENV = "SILLY_KICKS_OPEN_DATA_SNAPSHOT"


class OpenDataSnapshotMissError(RuntimeError):
    """An HF job asked for an open-data file its snapshot does not hold; a job never falls back to GitHub."""


_SHA = re.compile(r"^[0-9a-f]{40}$")

#: The attribute of ``statsbombpy.config`` that keeps statsbombpy's own URLs, read before the first pin. Every pin
#: renders from them, so the URLs are a function of the environment at each call (an in-place edit outlives the
#: variable that made it, and so did an earlier pin). The state lives with the dict the pin edits, not in this module.
_PRISTINE_ATTR = "_silly_kicks_pristine_paths"


def pin_open_data_revision(revision: str | None = None) -> str | None:
    """Pin every statsbombpy open-data URL to ONE commit of statsbomb/open-data (ADR-128, decision P6).

    statsbombpy formats ``config.OPEN_DATA_PATHS`` (``.../open-data/master/data/...``) on every call and
    ``statsbombpy.public`` binds that same dict, so the edit is in place and pins every later call in this process.
    ``revision`` defaults to ``$SILLY_KICKS_OPEN_DATA_REVISION``. ``$SILLY_KICKS_OPEN_DATA_BASE`` (tests) replaces
    the whole host+revision prefix instead. With neither, the URLs are statsbombpy's own (``master``) again.
    """
    from statsbombpy import config  # type: ignore[import-not-found]  # optional network dep

    base = os.environ.get(OPEN_DATA_BASE_ENV)
    rev = revision or os.environ.get(OPEN_DATA_REVISION_ENV)
    if rev and not base and not _SHA.match(rev):
        raise ValueError(f"open-data revision must be a 40-hex commit SHA, got {rev!r}")
    pristine: dict[str, str] | None = getattr(config, _PRISTINE_ATTR, None)
    if pristine is None:
        pristine = dict(config.OPEN_DATA_PATHS)
        setattr(config, _PRISTINE_ATTR, pristine)
    if base:
        paths = {k: re.sub(r"^https?://.+?/data/", base.rstrip("/") + "/data/", u) for k, u in pristine.items()}
    elif rev:
        paths = {k: re.sub(r"/open-data/[^/]+/data/", f"/open-data/{rev}/data/", u) for k, u in pristine.items()}
    else:
        paths = dict(pristine)
    config.OPEN_DATA_PATHS.clear()
    config.OPEN_DATA_PATHS.update(paths)
    return rev


def assert_statsbomb_open_data_mode() -> None:
    """Fail-closed public-only guard: refuse to run if StatsBomb CREDENTIALS are configured.

    ``statsbombpy`` reads from the redistributable OPEN-data repo (github.com/statsbomb/open-data)
    ONLY when no credentials are set; with ``SB_USERNAME`` / ``SB_PASSWORD`` present it pulls the
    PRIVATE API, whose matches are NOT redistributable. A public, reproducible artifact must never be
    built from that -- so this raises rather than silently stamp private data as ``public``.
    """
    if os.environ.get("SB_USERNAME") or os.environ.get("SB_PASSWORD"):
        raise SystemExit(
            "StatsBomb credentials (SB_USERNAME/SB_PASSWORD) are set -> statsbombpy would pull the "
            "PRIVATE API. This reliability artifact is public-only (open data, reproducible by "
            "anyone); refusing to run. Unset the credentials to use the open-data corpus."
        )
    # Every open-data consumer calls this guard first, so it is the ONE place the revision pin (P6)
    # applies: with $SILLY_KICKS_OPEN_DATA_REVISION (or the test base) set, or after an earlier pin (which it undoes
    # when neither is set any more); otherwise it does not touch statsbombpy at all.
    # The pin state lives on the config of the statsbombpy that an import returns NOW: a stand-in statsbombpy without
    # that config (a test's fake module) is not the pinned one, so the guard leaves it alone.
    config = sys.modules.get("statsbombpy.config")
    pinned = hasattr(config, _PRISTINE_ATTR) and getattr(sys.modules.get("statsbombpy"), "config", None) is config
    if os.environ.get(OPEN_DATA_REVISION_ENV) or os.environ.get(OPEN_DATA_BASE_ENV) or pinned:
        pin_open_data_revision()


def all_open_competitions() -> list[tuple[int, int]]:
    """Every ``(competition_id, season_id)`` in the StatsBomb OPEN-data manifest (fail-closed public).

    In open-data mode ``sb.competitions()`` returns exactly the redistributable public releases (WC
    2018/2022, the Euros, the Women's World Cup, FA WSL, La Liga, UCL finals, NWSL, ...) -- thousands
    of matches. This is the broad default corpus for the reliability study (a single tournament is far
    too thin for a team-discrimination ICC / split-half); ``assert_statsbomb_open_data_mode`` guards
    that the manifest is the OPEN one.
    """
    assert_statsbomb_open_data_mode()
    comps = _open_competitions(resolve_cache_dir(None))
    return sorted({(int(c["competition_id"]), int(c["season_id"])) for c in comps})


def _values(payload) -> list:
    """statsbombpy returns a dict-keyed-by-id (``fmt="dict"``) or a list depending on version.

    The untyped ``payload`` is deliberate: the return type depends on the runtime ``fmt`` string,
    which statsbombpy does not model in-type.
    """
    return list(payload.values()) if isinstance(payload, dict) else list(payload)


def _player_id_to_name(events: list[dict]) -> dict[int, str]:
    """``player_id -> player_name`` from the raw StatsBomb events (each event carries ``player``)."""
    out: dict[int, str] = {}
    for e in events:
        p = e.get("player")
        if isinstance(p, dict) and p.get("id") is not None:
            out[int(p["id"])] = str(p.get("name")) if p.get("name") is not None else None  # type: ignore[assignment]
    return out


def _event_id_to_xg(events: list[dict]) -> dict[str, float]:
    """``event_id -> shot.statsbomb_xg`` for every shot event (StatsBomb's own pre-shot xG).

    Nested (``e["shot"]["statsbomb_xg"]``), so it is NOT reachable via ``flatten_events``'s top-level
    ``surface_native``; the loader joins it onto SPADL actions by ``original_event_id`` instead.
    """
    out: dict[str, float] = {}
    for e in events:
        shot = e.get("shot")
        if isinstance(shot, dict) and shot.get("statsbomb_xg") is not None and e.get("id") is not None:
            out[str(e["id"])] = float(shot["statsbomb_xg"])
    return out


@dataclasses.dataclass(frozen=True)
class OpenDataRef:
    """A cheap reference to one StatsBomb open-data match (ADR-052 D14).

    ``home_team_id``, ``match_date`` and the two team names come from the competition manifest the listing already
    fetched, so loading a ref needs no second manifest call. A ref IS its key (``match_date`` and the names are
    excluded from equality) and the key is ``("statsbomb", match_id)`` -- the key every open-data driver already
    uses. The names feed the xG trainer's run-time hold-out (the library xG spec, section 5.4); ``""`` when the
    manifest gives none.
    """

    competition_id: int
    season_id: int
    match_id: str
    home_team_id: int
    match_date: str = dataclasses.field(default="", compare=False)
    home_team_name: str = dataclasses.field(default="", compare=False)
    away_team_name: str = dataclasses.field(default="", compare=False)

    @property
    def key(self) -> tuple[str, str]:
        return ("statsbomb", self.match_id)


def list_open_data_refs(
    competitions, *, match_ids: list[str] | None = None, max_matches: int | None = None
) -> list[OpenDataRef]:
    """Every requested open-data match, as references: the ONE multi-competition walk (spec §4.2).

    ``competitions`` is an ordered iterable of ``(competition_id, season_id)``; each manifest is listed
    once, in order, keeping manifest order within it. ``match_ids`` (string ids) filters across all
    competitions; ``max_matches`` is a GLOBAL cap -- the walk stops, without listing further
    competitions, once it is reached. Fail-closed public-only first.
    """
    assert_statsbomb_open_data_mode()
    wanted = None if match_ids is None else {str(m) for m in match_ids}
    root = resolve_cache_dir(None)
    refs: list[OpenDataRef] = []
    for competition_id, season_id in competitions:
        manifest = _open_matches(int(competition_id), int(season_id), root)
        for raw_id, m in manifest.items():
            mid = str(raw_id)
            if wanted is not None and mid not in wanted:
                continue
            if max_matches is not None and len(refs) >= max_matches:
                return refs
            refs.append(
                OpenDataRef(
                    int(competition_id),
                    int(season_id),
                    mid,
                    int(m["home_team"]["home_team_id"]),
                    str(m.get("match_date", "")),
                    str(m["home_team"].get("home_team_name", "")),
                    str((m.get("away_team") or {}).get("away_team_name", "")),
                )
            )
    return refs


def _cached_json(root: Path | None, rel: str, fetch) -> list:
    """``fetch()`` through the JSON cache file ``<root>/<rel>``: read it when present, else fetch and write it
    atomically.

    With no root this fetches every time (today's behaviour). The first fetch is written atomically
    (temp + ``os.replace``) so a killed run never leaves a torn cache entry; the JSON round-trip of
    a JSON-parsed StatsBomb payload is the identity, so a cached load builds what a fetched one does.
    In an HF job the root is the read-only snapshot mount: a miss raises :class:`OpenDataSnapshotMissError`.
    Off-HF with ``$SILLY_KICKS_OPEN_DATA_SNAPSHOT`` set, a miss downloads the file from the snapshot.
    """
    path = None if root is None else Path(root) / rel
    if path is not None and path.is_file() and path.stat().st_size > 0:
        return json.loads(path.read_text(encoding="utf-8"))
    if path is not None and os.environ.get("SILLY_KICKS_IN_HF_JOB"):
        raise OpenDataSnapshotMissError(f"{rel}: not in the open-data snapshot at {root} (a job never fetches)")
    snapshot = os.environ.get(OPEN_DATA_SNAPSHOT_ENV)
    if path is not None and snapshot:
        import huggingface_hub

        repo, _, rev = snapshot.partition("@")
        got = huggingface_hub.hf_hub_download(repo, rel, repo_type="dataset", revision=rev, local_dir=root)
        return json.loads(Path(got).read_text(encoding="utf-8"))
    payload = fetch()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.partial")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)
    return payload


def _open_events(match_id: str, cache_root: Path | None) -> list[dict]:
    """The raw events of one match -- from ``<root>/statsbomb_open/<match_id>.json`` when cached."""
    from statsbombpy import sb  # type: ignore[import-not-found]

    return _cached_json(
        cache_root, f"statsbomb_open/{match_id}.json", lambda: _values(sb.events(match_id=int(match_id), fmt="dict"))
    )


def _open_frames(match_id: str, cache_root: Path | None) -> list[dict]:
    """The raw 360 freeze-frames of one match -- ``<root>/statsbomb_open/<match_id>.360.json`` when
    cached (a distinct filename from the events, so the two never collide in one cache dir)."""
    from statsbombpy import sb  # type: ignore[import-not-found]

    return _cached_json(
        cache_root,
        f"statsbomb_open/{match_id}.360.json",
        lambda: _values(sb.frames(match_id=int(match_id), fmt="dict")),
    )


def _cached_pairs(root: Path | None, rel: str, fetch) -> dict:
    """A statsbombpy ``fmt="dict"`` payload (keyed by int ids) through the cache as ``[key, value]`` pairs, a
    form a JSON round-trip keeps (a JSON object would turn the int keys into strings)."""
    return {k: v for k, v in _cached_json(root, rel, lambda: [[k, v] for k, v in fetch().items()])}


def _open_competitions(cache_root: Path | None) -> list[dict]:
    """The open-data competition manifest -- ``<root>/statsbomb_open/competitions.json`` when cached."""
    from statsbombpy import sb  # type: ignore[import-not-found]

    return _cached_json(cache_root, "statsbomb_open/competitions.json", lambda: _values(sb.competitions(fmt="dict")))


def _open_matches(competition_id: int, season_id: int, cache_root: Path | None) -> dict:
    """One competition's match manifest ``{match_id: match}`` -- ``statsbomb_open/matches/<c>_<s>.json``."""
    from statsbombpy import sb  # type: ignore[import-not-found]

    return _cached_pairs(
        cache_root,
        f"statsbomb_open/matches/{competition_id}_{season_id}.json",
        lambda: sb.matches(competition_id=competition_id, season_id=season_id, fmt="dict"),
    )


def open_lineups(match_id: str, cache_root: Path | None) -> dict:
    """One match's lineups (the ``sb.lineups(fmt="dict")`` payload) -- ``statsbomb_open/lineups/<id>.json``."""
    from statsbombpy import sb  # type: ignore[import-not-found]

    return _cached_pairs(
        cache_root, f"statsbomb_open/lineups/{match_id}.json", lambda: sb.lineups(match_id=int(match_id), fmt="dict")
    )


def fetch_open_360_raw(match_id, *, cache_dir=None) -> tuple[list[dict], list[dict]]:
    """Raw ``(events, freeze_frames)`` of one open-data match, each JSON-cached under ``cache_dir``
    (else ``$SILLY_KICKS_CORPUS_CACHE_DIR``, else fetched every time). The raw-360 coverage driver
    (``scripts/build_sb360_coverage.py``) consumes both lists; fail-closed public-only before any fetch.
    """
    assert_statsbomb_open_data_mode()
    root = resolve_cache_dir(cache_dir)
    return _open_events(str(match_id), root), _open_frames(str(match_id), root)


def load_open_data_events(ref: OpenDataRef, *, cache_dir=None) -> list[dict]:
    """The raw events of ONE open-data match, cached as `load_open_data_match` caches them (the xG trainer reads the
    shot freeze frames from them). Fail-closed public-only before any fetch."""
    assert_statsbomb_open_data_mode()
    return _open_events(ref.match_id, resolve_cache_dir(cache_dir))


def load_open_data_match(ref: OpenDataRef, *, preserve_native: tuple[str, ...] = (), cache_dir=None) -> LoadedMatch:
    """Load ONE open-data match: SPADL actions + ``player_name`` + StatsBomb's own shot ``xg``.

    Inherently event-only: ``frames`` is the empty DataFrame it always was. The raw events are cached
    under ``cache_dir`` (else ``$SILLY_KICKS_CORPUS_CACHE_DIR``, else not at all) so resumes and repeat
    battery runs stop re-fetching from GitHub. Fail-closed public-only before any fetch.
    """
    events = load_open_data_events(ref, cache_dir=cache_dir)
    actions = open_data_actions(events, ref.match_id, ref.home_team_id, preserve_native=preserve_native)
    return LoadedMatch("statsbomb", str(ref.match_id), actions, pd.DataFrame(), ref.home_team_id, None, None)


def open_data_actions(
    events: list[dict], match_id, home_team_id: int, *, preserve_native: tuple[str, ...] = ()
) -> pd.DataFrame:
    """One match's SPADL actions from its raw open-data events: the converter output plus ``player_name`` and
    StatsBomb's own pre-shot ``xg`` (the body `load_open_data_match` runs on the cached events)."""
    from scripts._sb_raw import flatten_events
    from silly_kicks.spadl import statsbomb as sb_convert

    id2name = _player_id_to_name(events)
    flat = flatten_events(events, int(match_id), surface_native=preserve_native)
    actions, _report = sb_convert.convert_to_actions(
        flat, home_team_id=home_team_id, preserve_native=list(preserve_native) or None
    )
    actions = actions.copy()
    pid = actions["player_id"]
    actions["player_name"] = [id2name.get(int(x)) if pd.notna(x) else None for x in pid]
    # StatsBomb's own pre-shot xG, joined onto shot rows by original_event_id (NaN elsewhere) so a
    # consumer can pass xg_column="xg" -- e.g. the reliability study's high_opportunity_shots KPI.
    id2xg = _event_id_to_xg(events)
    actions["xg"] = actions["original_event_id"].astype(str).map(id2xg).astype("float64")
    return actions


def open_data_source(
    competitions,
    *,
    match_ids: list[str] | None = None,
    max_matches: int | None = None,
    preserve_native: tuple[str, ...] = (),
    cache_dir=None,
) -> tuple[list[OpenDataRef], Callable[[OpenDataRef], LoadedMatch]]:
    """The open-data source factory: ``(refs, load)`` for ``for_each`` (ADR-052 D14, owner-ratified
    reuse 2026-09-23).

    ``refs`` is exactly ``list_open_data_refs(competitions, …)`` (the ONE multi-competition walk);
    ``load(ref)`` is exactly ``load_open_data_match(ref, …)`` with the cache dir resolved ONCE here.
    Gate-clean: it lists refs and loads one match, so it is neither a stream loader (Rule A) nor a
    loading loop (Rule C). Symmetric with ``scripts._loader_pining.pining_source``.
    """
    cd = resolve_cache_dir(cache_dir)
    refs = list_open_data_refs(competitions, match_ids=match_ids, max_matches=max_matches)

    def load(ref: OpenDataRef) -> LoadedMatch:
        return load_open_data_match(ref, preserve_native=preserve_native, cache_dir=cd)

    return refs, load


def load_open_data_matches(
    *,
    competition_id: int,
    season_id: int,
    match_ids: list[str] | None = None,
    max_matches: int | None = None,
    preserve_native: tuple[str, ...] = (),
) -> Iterator[tuple[str, str, pd.DataFrame, pd.DataFrame, int]]:
    """Yield ``(provider, match_id, actions, frames, home_team_id)`` for one open-data competition.

    A byte-identical wrapper over ``list_open_data_refs`` + ``load_open_data_match`` (ADR-052 D14).
    ``actions`` are SPADL with a ``player_name`` column and an ``xg`` column (StatsBomb's own pre-shot
    xG on shots, NaN elsewhere); ``frames`` is empty (event-only). Corpus drivers must not call it (CI
    Rule A); they list refs and load one match per ``for_each`` item.
    """
    for ref in list_open_data_refs([(competition_id, season_id)], match_ids=match_ids, max_matches=max_matches):
        m = load_open_data_match(ref, preserve_native=preserve_native)
        yield m.provider, m.match_id, m.actions, cast("pd.DataFrame", m.frames), ref.home_team_id
