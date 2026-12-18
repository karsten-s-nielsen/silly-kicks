"""Measure real StatsBomb 360 freeze-frame coverage across the three-cell design.

Layer B of the SB360 coverage audit. Layer A establishes what the CODE does on freeze-frames;
this establishes what real freeze-frames CONTAIN -- the keeper-visibility rate that decides
whether the GK surface is usable at all.

Corpus pass, so it adopts the ADR-052 seam (``for_each``, per-match shards, resumable) and the
ADR-037 provenance rule (``require_clean_tree`` in ``main()``, before any corpus work).

``statsbombpy`` is imported LAZILY inside the work functions so ``--help`` and the unit tests
never need the optional dependency.

Spec: docs/superpowers/specs/2026-08-04-sb360-coverage-audit-design.md
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import pathlib
import sys
import warnings
from typing import cast

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from scripts._driver import for_each
from scripts._item_outcome import Load
from scripts._provenance import git_provenance, require_clean_tree
from scripts._sb_raw import flatten_events
from silly_kicks.providers.statsbomb import (
    acting_side_gk_visible,
    defending_gk_visible,
    observed_pitch_fraction,
)
from silly_kicks.providers.statsbomb.parse import picture_teams
from silly_kicks.spadl import _sb_coordinates as _sb_coords

#: (competition_id, season_id) -> expected name. Asserted at run time: prose verification does
#: not survive an upstream renumber, and a silently-wrong sample is worse than a crash.
EXPECTED_NAMES = {
    (72, 107): "Women's World Cup",
    (43, 106): "FIFA World Cup",
    (44, 107): "Major League Soccer",
}

#: SPADL type names where the DEFENDING keeper is the metric's subject.
#:
#: These are SPADL names and are matched against REAL SPADL actions produced by the converter,
#: never against StatsBomb's own taxonomy -- which contains none of them. StatsBomb has no
#: `Cross` type (it is `pass_cross == True`), no `Goal Kick` type (it is
#: `pass_type == "Goal Kick"`), and its keeper type is `"Goal Keeper"`. Matching this constant
#: against StatsBomb names would reduce `is_gk_domain` to "pass or shot" -- most of the match --
#: while goal kicks, the spec's named GK-domain event, folded into `Pass` and were never
#: flagged.
GK_DOMAIN_TYPES = ("shot", "shot_penalty", "shot_freekick", "cross", "goalkick", "keeper_save")

#: The columns ``measure_match`` emits, and the shard-generation token they are pinned to.
#: These two MUST move together: the ``for_each`` fingerprint digests ``token_inputs`` only,
#: never the source, so changing the columns while leaving the token resolves to the SAME
#: generation directory, skips every existing shard as already-done, and combines the OLD
#: schema while reporting a clean pass. ``tests/scripts/test_build_sb360_coverage.py`` pins the
#: pair, so a column change with a stale token fails CI instead of silently serving old numbers.
_SHARD_SCHEMA_VERSION = "sb360-coverage-4"  # -4: the keepers of a record with another event's picture
_EMITTED_SHARD_COLUMNS = (
    "competition_id",
    "season_id",
    "match_id",
    "action_type",
    "n_events",
    "n_defending_gk_visible",
    "defending_gk_visible_rate",
    "n_acting_side_gk_visible",
    "acting_side_gk_visible_rate",
    "mean_players_visible",
    "n_with_polygon",
    "mean_observed_pitch_fraction",
    "n_actions",
    "n_actions_with_frame",
    "frame_existence_rate",
    "is_gk_domain",
    "match_join_rate",
)

#: Default shard root. TOP-LEVEL and ending in ``_shards`` so the anchored ``/*_shards/`` glob
#: at .gitignore:90 covers it. A nested path such as ``docs/research/.../_shards`` is NOT
#: covered -- the anchor is deliberate, so an unanchored glob cannot silence tracked paths at
#: depth -- and would dirty the tree on every run.
DEFAULT_SHARD_ROOT = "sb360_coverage_shards"

#: StatsBomb's pitch. `visible_area` is delivered in THIS frame, not SPADL's 105x68; dividing
#: by 105*68 yields ~1.34 for a fully-visible frame, i.e. a "fraction" above 1.
# Re-exported from the port so the script and the library cannot disagree about the SB grid.
SB_PITCH_LENGTH = _sb_coords.SB_FIELD_LENGTH
SB_PITCH_WIDTH = _sb_coords.SB_FIELD_WIDTH


class CompetitionMismatchError(ValueError):
    """A competition id resolved to the wrong name, or to nothing.

    A raise rather than an ``assert``: this validates EXTERNAL data, and an assert disappears
    under ``python -O`` -- taking the guard with it precisely when a run is being optimised.
    """


@functools.cache
def _type_id_to_name() -> dict[int, str]:
    """SPADL ``type_id`` -> ``type_name``, read from the library's own config table."""
    import silly_kicks.spadl as spadl

    df = spadl.actiontypes_df()
    return {int(i): str(n) for i, n in zip(df["type_id"], df["type_name"], strict=True)}


def _retry(fn, attempts: int = 4, base_sleep: float = 5.0):
    """Ride out transient network blips (DNS, resets) on the SB open-data calls.

    Mirrors ``scripts/validate_shot_goalmouth_sb.py::_retry``, which found this necessary at
    ~17 calls. This driver makes roughly three per match, so a full three-cell run at eight
    matches per cell is ~72 -- and ``for_each`` records a failure rather than losing the pass,
    but a match lost to one failed DNS lookup is still a match re-fetched later for no reason.
    """
    import time

    for k in range(attempts):
        try:
            return fn()
        except Exception:
            if k == attempts - 1:
                raise
            time.sleep(base_sleep * (2**k))
    raise AssertionError("unreachable: the final attempt either returned or raised")


def _values(payload) -> list[dict]:
    """statsbombpy returns dict-keyed-by-id or a list depending on call and version.

    Both shapes yield event/frame/match/competition DICTS at runtime; the cast states that contract
    so consumers (``.get`` / ``[...]``) type-check, since statsbombpy models neither ``fmt`` in-type.
    """
    return cast("list[dict]", list(payload.values()) if isinstance(payload, dict) else list(payload))


def resolve_competition(comp_id: int, season_id: int, *, catalogue, expect_name: str) -> dict:
    """Resolve one competition/season and assert its NAME, not just its id."""
    for row in catalogue:
        if row["competition_id"] == comp_id and row["season_id"] == season_id:
            actual = row["competition_name"]
            if actual != expect_name:
                raise CompetitionMismatchError(
                    f"competition {comp_id}/{season_id} resolved to {actual!r}, expected "
                    f"{expect_name!r} -- upstream ids have drifted and sampling would be silent"
                )
            return row
    raise CompetitionMismatchError(f"competition {comp_id}/{season_id} not found in catalogue")


def _ids_for_cell(override, comp_id: int, season_id: int) -> tuple[bool, list | None]:
    """Return ``(drop_this_cell, ids)``; ``ids is None`` means "take the default".

    A partition naming NO ids for a cell must DROP it. An empty list and an absent key are BOTH
    falsy, and conflating them with "unpartitioned" makes every worker load the entire unsliced
    manifest -- ADR-052's measured defect. Returned as an explicit pair rather than a sentinel
    so the three states are distinguishable to a reader and to a type checker.
    """
    if override is None:
        return (False, None)
    ids = override.get(f"{comp_id}:{season_id}")
    if not ids:
        return (True, None)
    return (False, list(ids))


def _load_catalogue() -> list[dict]:
    from statsbombpy import sb  # type: ignore[import-not-found]

    from scripts._sb_open_data import assert_statsbomb_open_data_mode

    assert_statsbomb_open_data_mode()  # ADR-128 P6: read at the pinned open-data commit, never the private API
    return _values(_retry(lambda: sb.competitions(fmt="dict")))


def measure_match(item):
    """One match -> tidy per-(SPADL action_type) coverage rows. Rates carry denominators.

    ``item`` is ``(ref, events, frames_raw)`` from :func:`load_match_raw`: the events + 360
    freeze-frames are fetched (and JSON-cached) by the LOAD step, BEHIND for_each's resume check, so
    a resumed run never re-fetches a finished match (ADR-052 D14). ``measure_match`` itself does no
    network I/O.
    """
    import pandas as pd

    from silly_kicks.spadl.statsbomb import convert_to_actions

    ref, events, frames_raw = item
    comp_id, season_id, match_id, home_team_id = (
        ref.competition_id,
        ref.season_id,
        int(ref.match_id),  # int, matching the pre-migration match_id dtype in the emitted rows
        ref.home_team_id,
    )

    # Frame records carry event_uuid, visible_area and freeze_frame -- NOT the event type.
    # The join runs through the REAL converter for two reasons: the spec asks for coverage
    # "per SPADL action type" and StatsBomb's taxonomy cannot express those types; and it
    # exercises the converter -- the path NWSL data will take -- for the same reason Leg A of
    # the synthetic fixture is built by the real producer.
    actions, _report = convert_to_actions(flatten_events(events, match_id), home_team_id)
    # SPADL emits `type_id`, NOT `type_name` -- the name is a config-table lookup, and
    # `SPADL_COLUMNS` has no `type_name` at all. The synthetic Layer A fixture carries
    # `type_name` as a CONVENIENCE column alongside the schema, and writing this against that
    # shape raised `KeyError: 'type_name'` on the first real match. A fixture's convenience is
    # not a contract.
    id_to_name = _type_id_to_name()
    # statsbomb.py:235 sets original_event_id = events.event_id.astype(str).
    type_by_uuid = {
        str(uuid): id_to_name.get(int(tid), "unknown_type")
        for uuid, tid in zip(actions["original_event_id"].astype(str), actions["type_id"], strict=True)
    }

    # FRAME-EXISTENCE, counted from the ACTION side. The per-frame metrics below can only
    # describe frames that exist; they are structurally blind to an action that got no frame at
    # all. Measured across 9 matches: only 30/129 goal kicks (23.3%) carry a 360 frame, with a
    # per-match range of 0-50% -- and goal kicks are xT-GK's core distribution domain. Reporting
    # only within-frame keeper visibility would have described a quarter of the domain as if it
    # were the whole of it.
    frame_uuids = {str(f.get("event_uuid")) for f in frames_raw}
    actions_per_type: dict[str, dict[str, int]] = {}
    for uuid, tid in zip(actions["original_event_id"].astype(str), actions["type_id"], strict=True):
        name = id_to_name.get(int(tid), "unknown_type")
        b = actions_per_type.setdefault(name, {"n_actions": 0, "n_with_frame": 0})
        b["n_actions"] += 1
        b["n_with_frame"] += int(str(uuid) in frame_uuids)

    # JOIN INTEGRITY. Measured on the first real pass: 3 of 22 open matches (all MLS 2023) ship
    # a 360 file whose `event_uuid`s have ZERO overlap with their own events file, while
    # correctly claiming the same `match_id`. That is an upstream inconsistency, not a converter
    # or join defect -- verified against the RAW events, not just the SPADL actions.
    #
    # It must be COUNTED, not silently averaged over. Such a match previously produced a
    # one-row shard whose single bucket was `unmapped`, indistinguishable at a glance from a
    # quiet match, and it would have diluted every aggregate it entered.
    mapped = sum(1 for f in frames_raw if str(f.get("event_uuid")) in type_by_uuid)
    join_rate = mapped / len(frames_raw) if frames_raw else float("nan")
    if frames_raw and mapped == 0:
        warnings.warn(
            f"match {match_id}: {len(frames_raw)} freeze-frames and NONE join to an event "
            f"(`event_uuid` has zero overlap with the events file). Upstream data "
            f"inconsistency -- rows are emitted with match_join_rate=0.0 so a consumer can "
            f"exclude and COUNT them.",
            stacklevel=2,
        )

    teams = picture_teams(frames_raw, events)
    team_of = {str(e["id"]): e["team"]["id"] for e in events if e.get("team")}
    per_type: dict[str, dict[str, float]] = {}
    for ff in frames_raw:
        players = ff.get("freeze_frame") or []
        uuid = str(ff.get("event_uuid"))
        if players and uuid in team_of and uuid not in teams:
            continue  # its direction is not known, so no reader gets a frame from it (ADR-146)
        # "unmapped" rather than "unknown": a frame whose event the converter dropped as a
        # non_action is a REAL category, and conflating it with a failed lookup would hide a
        # broken join inside a legitimate bucket.
        type_name = type_by_uuid.get(uuid, "unmapped")
        bucket = per_type.setdefault(
            type_name,
            {
                "n_events": 0,
                "n_defending_gk_visible": 0,
                "n_acting_side_gk_visible": 0,
                "sum_visible": 0.0,
                "sum_area": 0.0,
                "n_with_polygon": 0,
            },
        )
        bucket["n_events"] += 1
        defending, acting = defending_gk_visible(players), acting_side_gk_visible(players)
        if uuid in teams and teams[uuid][1] != team_of[uuid]:  # the marks are of the other team
            defending, acting = acting, defending
        bucket["n_defending_gk_visible"] += int(defending)
        bucket["n_acting_side_gk_visible"] += int(acting)
        bucket["sum_visible"] += len(players)
        # ADR-042: a coverage DENOMINATOR must never masquerade as a signal. Only events that
        # actually carry a polygon enter the mean, and the count of them travels with the rate.
        # `observed_pitch_fraction` now returns NaN (not 0.0) when nothing was published, so the
        # old unconditional `sum_area +=` would poison the whole bucket to NaN -- and BEFORE the
        # rename it silently averaged in a 0.0 for every event with no 360 record, reporting
        # "the camera saw none of the pitch" where the truth is "nobody said". With only 32.6% of
        # goal kicks carrying a freeze-frame, that is most of the bucket.
        _frac = observed_pitch_fraction(ff.get("visible_area") or [])
        if math.isfinite(_frac):
            bucket["sum_area"] += _frac
            bucket["n_with_polygon"] += 1

    rows = []
    for type_name, b in per_type.items():
        n = b["n_events"]
        rows.append(
            {
                "competition_id": comp_id,
                "season_id": season_id,
                "match_id": match_id,
                "action_type": type_name,
                # Denominators travel WITH every rate: a rate alone invites a reader to treat
                # an 8-event cell as an 800-event one.
                "n_events": n,
                "n_defending_gk_visible": b["n_defending_gk_visible"],
                "defending_gk_visible_rate": b["n_defending_gk_visible"] / n if n else float("nan"),
                # The acting side's keeper -- the relevant one for GK distribution and
                # saves, where the defending rate is 0 by construction.
                "n_acting_side_gk_visible": b["n_acting_side_gk_visible"],
                "acting_side_gk_visible_rate": (b["n_acting_side_gk_visible"] / n if n else float("nan")),
                # Roster completeness -- the honest quantity where a feature's support is
                # defined by the visible players themselves, since a coverage fraction there is
                # circular (the hull over visible players is 100% observed by construction).
                "mean_players_visible": b["sum_visible"] / n if n else float("nan"),
                # Denominator is n_with_polygon, NOT n_events -- and it is REPORTED, so a
                # reader can see how much of the bucket the mean actually rests on.
                "n_with_polygon": b["n_with_polygon"],
                "mean_observed_pitch_fraction": (
                    b["sum_area"] / b["n_with_polygon"] if b["n_with_polygon"] else float("nan")
                ),
                # How many SPADL actions of this type EXIST, and how many got a frame.
                # NaN rather than 0 where the type produced no actions -- an "unmapped" bucket
                # has frames but no actions by definition, and 0/0 is not a rate of zero.
                "n_actions": actions_per_type.get(type_name, {}).get("n_actions", 0),
                "n_actions_with_frame": actions_per_type.get(type_name, {}).get("n_with_frame", 0),
                "frame_existence_rate": (
                    actions_per_type[type_name]["n_with_frame"] / actions_per_type[type_name]["n_actions"]
                    if actions_per_type.get(type_name, {}).get("n_actions")
                    else float("nan")
                ),
                "is_gk_domain": type_name.lower() in GK_DOMAIN_TYPES,
                # Fraction of this match's frames that resolved to an action at all.
                # 0.0 marks an upstream uuid mismatch: exclude, and count the exclusion.
                "match_join_rate": join_rate,
            }
        )
    # Compare the keys the rows ACTUALLY carry -- never `pd.DataFrame(rows, columns=...)`,
    # which SELECTS to the declaration and makes the check trivially true (a dropped key
    # vanishes, a missing one arrives as NaN, and the guard certifies both).
    if rows and tuple(rows[0]) != _EMITTED_SHARD_COLUMNS:
        raise AssertionError(
            f"shard columns drifted from _EMITTED_SHARD_COLUMNS; bump _SHARD_SCHEMA_VERSION "
            f"(currently {_SHARD_SCHEMA_VERSION!r}) or the next run reuses stale shards. "
            f"emitted={tuple(rows[0])}"
        )
    # An empty result still carries the declared columns: "ran, produced nothing" must stay
    # distinguishable from "not yet run" (ADR-052).
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(_EMITTED_SHARD_COLUMNS))


def _list_match_refs(selected, args):
    """The matches this pass will ATTEMPT, as ``OpenDataRef``s -- WITHOUT fetching events or 360.

    A cheap manifest listing per cell (``sb.matches``), so ``for_each`` can key/skip a ref BEFORE the
    expensive events+360 load (ADR-052 D14); the load happens in :func:`load_match_raw`. Selection
    mirrors the streamed predecessor: per-cell ``matches_per_cell`` cap, and a partition naming no ids
    for a cell DROPS it (an empty list and an absent key are both falsy -- `_ids_for_cell`
    distinguishes them). ``home_team_id`` rides along from the manifest the listing already fetched.
    """
    from statsbombpy import sb  # type: ignore[import-not-found]

    from scripts._sb_open_data import OpenDataRef, assert_statsbomb_open_data_mode

    assert_statsbomb_open_data_mode()  # ADR-128 P6: read at the pinned open-data commit, never the private API

    override = json.loads(args.match_ids_json.read_text()) if args.match_ids_json else None
    refs: list = []
    for row in selected:
        c, s = row["competition_id"], row["season_id"]
        drop, ids = _ids_for_cell(override, c, s)
        if drop:
            continue
        # Loop variables bound as defaults: `_retry` happens to invoke immediately, so a
        # late-binding capture would work by luck rather than by construction (ruff B023).
        raw = _retry(lambda c=c, s=s: sb.matches(competition_id=c, season_id=s, fmt="dict"))
        matches = {m["match_id"]: m for m in _values(raw)}
        if ids is None:
            ids = sorted(matches)[: args.matches_per_cell]
        for mid in ids:
            home = matches[mid].get("home_team") or {}
            home_id = home.get("home_team_id", home.get("id")) if isinstance(home, dict) else home
            if home_id is None:
                raise CompetitionMismatchError(f"match {mid} in {c}/{s}: manifest carries no home_team_id")
            refs.append(OpenDataRef(int(c), int(s), str(mid), int(home_id)))
    return refs


def load_match_raw(ref, *, cache_dir):
    """Fetch (and JSON-cache) ONE ref's events + 360 freeze-frames -> ``(ref, events, frames_raw)``.

    The per-item load behind for_each's resume check: a resumed run whose shard exists never reaches
    it, so the expensive events+360 pull is paid once (ADR-052 D14). ``--cache-dir`` persists the raw
    JSON so even a first pass over the same corpus twice is a disk read.
    """
    from scripts._sb_open_data import fetch_open_360_raw

    events, frames_raw = fetch_open_360_raw(ref.match_id, cache_dir=cache_dir)
    return ref, events, frames_raw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    # Top-level `*_shards/`, matching the seven sibling drivers and the ANCHORED `/*_shards/`
    # glob at .gitignore:90. Not a tidiness choice: an un-ignored shard root makes the NEXT
    # artifact-writing run refuse on its predecessor's own scratch, and the likely operator
    # response is `--allow-dirty`, which stamps `run_tree_dirty: true` onto a run whose CODE was
    # clean -- laundering the exact fact ADR-052 wired the gate to preserve. Verified with
    # `git check-ignore`: `sb360_coverage_shards/` is covered, `docs/research/.../_shards/` is
    # NOT, because the glob is anchored to the repo root on purpose.
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path(DEFAULT_SHARD_ROOT))
    ap.add_argument("--competitions", nargs="+", default=["72:107", "43:106", "44:107"])
    ap.add_argument("--matches-per-cell", type=int, default=8)
    ap.add_argument("--match-ids-json", type=pathlib.Path, default=None)
    ap.add_argument(
        "--cache-dir",
        default=None,
        help="persist each match's raw events+360 JSON here (else $SILLY_KICKS_CORPUS_CACHE_DIR) so "
        "a resume -- or a second pass over the same corpus -- is a disk read, not a re-fetch.",
    )
    ap.add_argument("--list-matches", action="store_true")
    ap.add_argument("--tag", default="all")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    # FIRST, before any corpus work: `git rev-parse HEAD` returns the same SHA whether or not
    # the tree is modified, so a driver stamping the bare SHA records a commit that does not
    # describe the code that ran (ADR-037).
    prov = git_provenance()
    require_clean_tree(prov, allow_dirty=args.allow_dirty)

    cells = [tuple(int(p) for p in c.split(":")) for c in args.competitions]
    catalogue = _load_catalogue()
    selected = [resolve_competition(c, s, catalogue=catalogue, expect_name=EXPECTED_NAMES[(c, s)]) for c, s in cells]

    if args.list_matches:
        # Manifest-only (no events/360 fetch): the old path streamed the same listing to print ids.
        print(json.dumps([r.match_id for r in _list_match_refs(selected, args)]))
        return

    res = for_each(
        _list_match_refs(selected, args),
        key=lambda r: f"{r.competition_id}_{r.season_id}_{r.match_id}",
        load=Load(lambda r: load_match_raw(r, cache_dir=args.cache_dir), frames_form=None),
        work=measure_match,
        shard_root=args.out,
        token_inputs={
            "competitions": sorted(f"{c}:{s}" for c, s in cells),
            "matches_per_cell": args.matches_per_cell,
            # Moves with `_EMITTED_SHARD_COLUMNS`; see the constant for why an un-bumped token
            # silently serves the previous schema. Measured on the -2 -> -3 move: 22 stale
            # shards carrying `mean_visible_pitch_fraction` would have been combined in place
            # of the ADR-042 denominator, with the pass reporting success.
            "schema": _SHARD_SCHEMA_VERSION,
        },
        tag=args.tag,
        label="match",
    )
    (args.out / f"manifest_{args.tag}.json").write_text(
        json.dumps({**res.manifest(), **prov}, indent=2), encoding="utf-8"
    )
    # `processed` = shards written THIS run = (all keys with a shard) minus the ones skipped as
    # already-done. NOT `attempted - skipped - failed`: `res.attempted` already EXCLUDES skips
    # (_driver.py), so subtracting them again under-counts by the skip total.
    print(
        f"attempted={res.attempted} processed={len(res.shard_keys) - res.skipped} "
        f"skipped={res.skipped} failed={res.failed}"
    )


if __name__ == "__main__":
    main()
