"""Materialize pining-loaded tracking frames into the TC3 layout the ghost trainer reads.

`_loader_pining.load_matches(cache_dir=...)` caches RAW provider artifacts under
`cache_dir/{provider}/{match_id}/` and parses frames in memory; it never writes them (verified: no
`to_parquet` anywhere in that module). The ghost trainer globs `**/frames.parquet` and exits
otherwise. The directory SHAPE coincides and the CONTENTS do not, so pointing `--data-dir` at the
pining cache finds nothing.

**Relationship to `_loader_pining_to_cache.py`, which does the same job and came first (PR-S81).**
That script is the ESTABLISHED pipeline -- it produced the input the currently-bundled ghost weights
were fit on -- and it writes the TC3 tree `{provider}/{match_id}/frames.parquet` + `meta.json`, plus
actions under `_actions/`. This driver exists for ONE reason: that one has no resume, so a crash at
match 150 of 179 loses the pass, which is the failure ADR-052 was written for. It is NOT a
replacement parse: both consume the SAME `load_matches` generator and write the yielded frames
unchanged.

**That shared parse is also the honest limit of `assert_frames_parity`.** Since both pipelines share
their parse, the assertion cannot detect a divergent PARSE -- there is only one. What it does check
is the WRITE path: schema, row count, dtypes and a full-content checksum surviving the parquet
round-trip. Worth running, and worth not overclaiming: the design note that motivated it said "the
trainer's established input comes from a different pipeline", and that is not the case.

The trainer needs more than frames, and a `for_each` generation cannot carry it: `--home-teams` (or
a `meta.json` beside each parquet, which flat shards do not have) and `--actions-dir`. Both are
emitted here as item-keyed side artifacts; see `_SHARD_SCHEMA_VERSION` for why that forces a token
bump even though no shard column changed.

**The matches** come from the staging lock (``--dataset``), from a roster (``--match-ids-json``) or from the listing.
**The work in parts:** ``--workers`` starts this script once for each part (``--worker IofN``) and then does the last
pass over the whole list. All parts fill one generation. The last pass alone writes the home map and the manifest.

    python -m scripts.materialize_tc3_frames --dataset tracking --cache-dir <the raw files> --out <folder> --workers 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from scripts._driver import KEY_SEPARATOR, for_each, generation_dir, join_key, shard_path, shard_select
from scripts._driver_sources import stems_sha256
from scripts._mem_cap import detect_backend
from scripts._parquet_bytes import read_parquet_file
from scripts._provenance import git_provenance, require_clean_tree
from silly_kicks.tracking import DETECTION_AWARE_PROVIDERS, assert_detection_aware_visibility

#: The memory of one worker, and what stays free beside all of them. The largest worker over 1,293 matches had 9.11 GiB.
WORKER_PEAK = 10 * 1024**3
HEADROOM = 10 * 1024**3

#: Identity columns -- used to ORDER rows deterministically, never to restrict what is hashed.
_KEY_COLUMNS = ("game_id", "period_id", "frame_id", "player_id", "x", "y", "team_id")

#: Bump whenever the SHAPE of a shard changes (columns added/renamed/dropped). Pinned into
#: `token_inputs` so a schema change lands in a NEW generation instead of silently combining with
#: stale shards -- the 4.77.1 defect, where 22 stale shards were skipped as already-done.
#:
#: `-2` bumps for a reason the "shape of a shard" wording does NOT cover, and the wording is the
#: narrower of the two: the shard COLUMNS are unchanged, but this driver now emits per-item SIDE
#: artifacts (`_home/`, `_actions/`) that the trainer requires. `for_each` resumes by skipping items
#: whose SHARD exists, so a `-1` generation -- shards present, side artifacts absent -- would skip
#: every item, emit an EMPTY home map, and report a conserved pass. Exactly the 4.77.1 shape with a
#: different trigger. **The real invariant is "bump when a resumed pass would produce something
#: different", not "when a column changed".**
# tc3-frames-3: TF-65 dense-grid preprocess adds accel_x/accel_y/accel + pos_var/vel_var/accel_var
# and moves vx/vy/x_smoothed (shape + content change -> a new generation).
# tc3-frames-4: the stoppage columns (ADR-130).
# tc3-frames-5: the exact filter weights (ADR-153), and `kinematics_removed`.
_SHARD_SCHEMA_VERSION = "tc3-frames-6"  # the keeper actions of Gradient Sports and SkillCorner (ADR-154)


def _checksum(df: pd.DataFrame) -> str:
    """Hash EVERY column, ordered deterministically.

    Restricting the hash to `_KEY_COLUMNS` loses the content this gate exists to protect. Measured:
    with only those hashed, a parse that gets positions right and drifts `vx` from 0.5 to 99.0
    passes -- while ghost's extractor consumes velocity (`to_gr_vx`, `_VELOCITY_WINDOW_S`) and
    `infer_ball_carrier` consumes `vx`/`vy` for its `beta` term.

    `+ 0.0` normalises `-0.0` to `0.0`: they hash differently otherwise, and negative zero is
    reachable through the velocity NEGATION (`-vx` where `vx == 0.0`); subtraction of equal operands
    gives `+0.0`, so positions are not the source.

    Sorting on ALL columns, not just the identity ones: two rows tying on every identity column but
    differing on `vx` hash differently when reordered, because `sort_values` leaves ties in input
    order. GS duplicate frames make that reachable. With every column in the key, remaining ties are
    fully identical rows, whose order cannot affect the hash.
    """
    ordered = df.reindex(sorted(df.columns), axis=1)
    float_cols = [c for c in ordered.columns if pd.api.types.is_float_dtype(ordered[c])]
    for c in float_cols:
        ordered[c] = ordered[c] + 0.0
    ordered = ordered.sort_values(list(ordered.columns), kind="mergesort").reset_index(drop=True)
    hashed = np.asarray(pd.util.hash_pandas_object(ordered, index=False))
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def assert_frames_parity(produced: pd.DataFrame, reference: pd.DataFrame, *, match_id: str) -> None:
    """Raise unless `produced` matches `reference` in schema, row count, dtypes and content.

    Raises `AssertionError` EXPLICITLY rather than using bare `assert`: this is a guard whose whole
    job is to stop a corpus run, and `python -O` strips `assert` statements. (ruff's S101 forbids
    them under `scripts/` for exactly that reason.)
    """
    missing = set(reference.columns) - set(produced.columns)
    if missing:
        raise AssertionError(f"{match_id}: produced frames missing column(s) {sorted(missing)}")
    if len(produced) != len(reference):
        raise AssertionError(f"{match_id}: row count {len(produced)} != reference {len(reference)}")
    for col in reference.columns:
        if produced[col].dtype != reference[col].dtype:
            raise AssertionError(f"{match_id}: dtype drift on {col}: {produced[col].dtype} != {reference[col].dtype}")
    if _checksum(produced) != _checksum(reference):
        raise AssertionError(
            f"{match_id}: content checksum differs despite matching schema -- the trainer would fit "
            f"on different data than the established pipeline produces"
        )


def preflight_reference_parity(
    reference_path: pathlib.Path, *, cache_dir: pathlib.Path | None, list_match_refs, load_match
) -> str:
    """Assert parity against the ONE match the reference came from, BEFORE any corpus work.

    **This ran INSIDE the loop, on "the first match processed", and that was wrong twice over --
    both failure modes measured on a two-match smoke, not reasoned about.**

    1. `for_each` RESUMES by skipping items whose shard exists, so on any resumed pass the true
       first match never reaches `work` and the check fires against a DIFFERENT match. Observed:
       `FAILED 1899585: row count 935663 != reference 999534` -- two different matches, correctly
       reported as unequal, meaning nothing.
    2. `for_each` records a failing item and CONTINUES (up to `max_consecutive_failures`). So a
       genuine parity breach would not have stopped the pass, while the design intent -- and the
       plan's operator instruction -- is that parity failure is a STOP.

    Both dissolve by checking before the loop instead of inside it. The match is identified from the
    reference ITSELF (`source_provider` column + the `{provider}/{match_id}/` path the established
    `_loader_pining_to_cache.py` writes), so there is no new flag and no ordering assumption left to
    break.
    """
    reference = read_parquet_file(reference_path)
    if "source_provider" not in reference.columns:
        raise SystemExit(f"{reference_path}: no `source_provider` column; cannot identify its match")
    provider = str(reference["source_provider"].dropna().iloc[0])
    # The path, not `game_id`: the loader's allowlist keys on MATCH id, and a provider's `game_id`
    # need not equal it (SkillCorner's can be a kloppy hash). `game_id` is used to verify the loader
    # handed back the match we asked for, which is a different question.
    match_id = reference_path.parent.name
    want_games = {str(g) for g in reference["game_id"].dropna().unique()}

    print(f"pre-flight parity: {provider}/{match_id} vs {reference_path}", flush=True)
    # ONE direct load, not a loop (spec section 4.5): a single ref, loaded once. An unlisted or
    # excluded reference is a hard STOP (SystemExit), the same intent the in-loop version had.
    from scripts._loader_pining import MatchExcluded

    refs = list_match_refs(providers=[provider], match_ids={provider: [match_id]})
    if not refs:
        raise SystemExit(f"pre-flight: no listed match for {provider}/{match_id}")
    try:
        loaded = load_match(refs[0], events_only=False, cache_dir=cache_dir)
    except MatchExcluded as exc:
        raise SystemExit(f"pre-flight: {provider}/{match_id} is excluded by the loader gate: {exc.reason}") from exc
    frames, got_id = loaded.frames, loaded.match_id
    got_games = {str(g) for g in frames["game_id"].dropna().unique()}
    if not (got_games & want_games):
        raise SystemExit(
            f"pre-flight loaded {provider}/{got_id} with game_ids {sorted(got_games)}, which do "
            f"not intersect the reference's {sorted(want_games)}. Refusing to compare two "
            f"different matches -- that is what made the in-loop check meaningless."
        )
    assert_frames_parity(frames, reference, match_id=str(got_id))
    print(f"parity OK against {reference_path}", flush=True)
    return str(got_id)


def collect_home_team_map(home_dir: pathlib.Path, keys, *, made_by: Mapping | None = None) -> dict[str, str]:
    """Assemble the trainer's `--home-teams` map from per-item sidecars, or RAISE.

    `train_ghost_gk.py` reads home teams ONLY from the staged dataset's `home_teams.json` (ADR-128,
    decision P17: the tc3 `meta.json` discovery is gone), and a `for_each` generation has no per-match
    directory to hold a `meta.json` anyway. Without a map the trainer's `validate` stage refuses,
    AFTER the corpus pass has been paid for.

    **Completeness is the point, not the file.** A shard whose sidecar is missing -- a generation
    predating the side artifacts, or a kill between the two writes -- would otherwise drop that game
    from the map, and the trainer prints `SKIP game <id>: no home_team_id` per game and fits on a
    SHORTER corpus while reporting success. That is a quiet corpus truncation, so it raises here.

    Keyed by the `game_id` the FRAMES carry, never the match id: SkillCorner's `game_id` is a kloppy
    hash unrelated to its match id, and the trainer looks the map up as
    `home_team_map.get(str(game_id))`.

    `made_by` is the provenance of this pass. A folder holds the work of one commit, so a match that names another
    commit or another state of the tree raises too: the manifest names one commit for all of them.
    """
    # Materialized ONCE. `keys` is annotated loosely and a generator would be exhausted by the loop
    # below, making the error message report "N of 0 shards" -- a diagnostic that misstates the
    # corpus size at exactly the moment someone is trying to work out what went missing.
    all_keys = list(keys)
    home_map: dict[str, str] = {}
    missing = []
    n_games = n_other = 0
    for key in all_keys:
        path = home_dir / f"{join_key(key)}.json"
        if not path.exists():
            missing.append(join_key(key))
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        n_games += len(rec["game_ids"])
        for gid in rec["game_ids"]:
            home_map[str(gid)] = str(rec["home_team_id"])
        if made_by is not None:
            n_other += (rec.get("run_commit"), rec.get("run_tree_dirty")) != (made_by["commit"], made_by["dirty"])
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(all_keys)} shards have no home-team sidecar "
            f"(first: {missing[:3]}). The trainer would skip those games and fit on a shorter "
            f"corpus while reporting success. Re-run those items, or delete the generation."
        )
    if n_other:
        raise SystemExit(
            f"{n_other} of {len(all_keys)} matches come from another commit or another state of the tree, and the "
            f"manifest names one commit for all of them: give a new --out"
        )
    if n_games != len(home_map):
        raise SystemExit(
            f"{n_games - len(home_map)} of {n_games} game ids stand in two matches. The map has one home key for them, "
            f"so one of the two would get the home team of the other"
        )
    return home_map


def _guard_provider_frames(frames: pd.DataFrame, provider: str) -> None:
    """Build-time (shift-left) visibility guard for a detection-aware provider (ADR: detection-aware
    visibility guardrails; Layer 1).

    A detection-aware provider whose materialized frames carry no USABLE ``visibility``
    must fail HERE -- when the shard is written -- not an hour into a downstream training pass via the
    per-frame ``keeper_detection_mask``. Two checks, both discarding regressions this guard exists to
    catch: the column must be PRESENT (M2 -- a dropped column is a discarded flag too), and it must not
    be entirely null (the shared rule). No-op for a fully-observed provider, so the native path (which
    always carries a real ``visibility``) is unaffected -- this fires only on a future revert to a
    detection-discarding builder (e.g. the kloppy gateway's ``visibility=None``).
    """
    if provider not in DETECTION_AWARE_PROVIDERS:
        return
    if "visibility" not in frames.columns:
        raise ValueError(
            f"provider {provider!r} carries a detection flag, but the materialized frames have NO "
            "`visibility` column -- the pipeline dropped it. Build these frames with "
            f"silly_kicks.ingest.{provider} and silly_kicks.bridge.to_frames instead; training on undetected "
            "keepers means training on the interpolator (ADR-069)."
        )
    assert_detection_aware_visibility(frames["visibility"], provider=provider)


def dataset_match_ids(names: Sequence[str]) -> dict[str, list[str]]:
    """The matches of the named staged data sets by provider, from the lock: their union, each match once."""
    from scripts.hf_jobs import datasets

    ids: dict[str, set[str]] = {}
    for name in names:
        for unit in datasets.locked(name)["units"]:
            stem = unit["stem"]
            # a unit of the layout `pergame` has the name of its folder: `<provider>-<match>`
            provider, _, match_id = stem.partition(KEY_SEPARATOR if KEY_SEPARATOR in stem else "-")
            ids.setdefault(provider, set()).add(match_id)
    return {provider: sorted(ids[provider]) for provider in sorted(ids)}


def parse_worker(text: str) -> tuple[int, int]:
    """``IofN`` as ``(I, N)``, with ``0 <= I < N``."""
    from scripts._stages import _parse_shard

    return _parse_shard(text.replace("of", "/"))


def _at_least_one(text: str) -> int:
    if int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text} is less than 1")
    return int(text)


def parts_that_fit(most: int, *, available: int, nproc: int) -> int:
    """The number of parts: at most ``most``, and no more than run at the same time in the free memory."""
    from scripts._parallel_launch import size_workers

    return min(most, size_workers(WORKER_PEAK, available, nproc, HEADROOM))


def worker_command(args: argparse.Namespace) -> list[str]:
    """This script on the same list and the same folder, for one part. The launcher puts the part in."""
    command = [sys.executable, "-m", "scripts.materialize_tc3_frames"]
    for option in ("cache_dir", "out", "dataset", "match_ids_json", "providers", "max_per_provider"):
        value = getattr(args, option)
        if value is not None:
            command += [f"--{option.replace('_', '-')}", *map(str, value if isinstance(value, list) else [value])]
    return [*command, *(["--allow-dirty"] if args.allow_dirty else []), "--worker", "{worker}"]


def run_parts(
    subsets: Mapping[str, Sequence[str]],
    command: Sequence[str],
    shard_root: pathlib.Path,
    done_marker: Callable[[str], pathlib.Path],
    backend: str,
) -> None:
    """One worker for each part. A worker that dies starts again and goes on with what is left. One that does not fit
    in the free memory waits."""
    from scripts._mem_cap import preflight
    from scripts._parallel_launch import run_parallel

    cap = WORKER_PEAK * 13 // 10
    preflight(backend, cap_bytes=cap)
    run_parallel(
        cmd_template=command,
        subsets=subsets,
        cap_bytes=cap,
        backend=backend,
        peak_rss_bytes=WORKER_PEAK,
        headroom_bytes=0,  # the number of parts holds it
        done_marker=done_marker,
        shard_root=shard_root,
        nproc=len(subsets),
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Materialize pining frames into a resumable corpus cache.")
    ap.add_argument("--cache-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument(
        "--dataset",
        nargs="+",
        default=None,
        metavar="NAME",
        help="The matches of these staged data sets, from the lock: their union. In place of --providers.",
    )
    ap.add_argument("--providers", nargs="+", default=None)
    ap.add_argument(
        "--reference-parquet",
        type=pathlib.Path,
        default=None,
        help="An existing TC3 frames.parquet. Parity is asserted PRE-FLIGHT against the match it "
        "came from (identified from the file itself), before any corpus work.",
    )
    ap.add_argument("--max-per-provider", type=int, default=None)
    ap.add_argument(
        "--match-ids-json",
        type=pathlib.Path,
        default=None,
        help="JSON {provider: [match_id, ...]} constraining the corpus to a roster (e.g. the F1b "
        "179-match training corpus). Omit = the full pining catalog. Recorded in token_inputs as a "
        "roster hash so a constrained corpus lands its own generation.",
    )
    ap.add_argument("--allow-dirty", action="store_true")
    parts = ap.add_mutually_exclusive_group()
    parts.add_argument(
        "--workers",
        type=_at_least_one,
        default=None,
        metavar="N",
        help="Do the work in at most N parts at the same time (no more than fit in memory), then the last pass.",
    )
    parts.add_argument(
        "--worker", type=parse_worker, default=None, metavar="IofN", help="Do one part alone, with no last pass."
    )
    return ap


def main(argv: Sequence[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.dataset and (args.providers or args.match_ids_json or args.max_per_provider is not None):
        ap.error("--dataset gives the list: leave out --providers, --match-ids-json and --max-per-provider")
    if not (args.dataset or args.providers):
        ap.error("give --dataset or --providers")
    match_ids = json.loads(args.match_ids_json.read_text()) if args.match_ids_json else None
    if args.dataset:
        match_ids = dataset_match_ids(args.dataset)
    providers = args.providers or sorted(match_ids or {})

    prov = git_provenance()
    require_clean_tree(prov, allow_dirty=args.allow_dirty)

    from scripts._driver_sources import mark_frames_form
    from scripts._loader_pining import FRAMES_FORM, list_match_refs, load_match, pining_source, resolve_cache_dir

    cache_dir = resolve_cache_dir(args.cache_dir)

    # BEFORE the loop, and before any corpus work is paid for: a parity breach must STOP the pass,
    # and `for_each` would only record it as one failed item and carry on. See
    # `preflight_reference_parity` for the two measured failure modes of the in-loop version.
    checked_match = (
        preflight_reference_parity(
            args.reference_parquet, cache_dir=cache_dir, list_match_refs=list_match_refs, load_match=load_match
        )
        if args.reference_parquet
        else None
    )

    home_dir = args.out / "_home"
    actions_dir = args.out / "_actions"

    def _work(item):
        provider, match_id, actions, frames, home, *_ = item
        # Shift-left (ADR: detection-aware visibility guardrails, Layer 1): refuse a detection-aware
        # shard whose `visibility` was discarded BEFORE writing any sidecar, so a poisoned item leaves
        # nothing on disk (no orphan `_home`/`_actions`) and never becomes a shard the trainer aborts on.
        _guard_provider_frames(frames, str(provider))
        # `home` and `actions` are TRAINER INPUTS, not decoration, and neither can ride the
        # `for_each` contract: `work` returns one tidy frame, and a `{game_id: team_id}` counter
        # dict is DROPPED by `aggregate_manifests` (`_partition.py:88` merges a dict counter only
        # when every value is numeric). So they are persisted as item-keyed FILES, which gives them
        # the same durability model as the shard: a resumed pass finds them already on disk.
        #
        # `join_key` rather than a local f-string, so a sidecar sits next to the shard it belongs to
        # and inherits that function's injectivity guarantee -- two providers sharing a `match_id`
        # must not overwrite each other here either.
        stem = join_key((str(provider), str(match_id)))
        home_dir.mkdir(parents=True, exist_ok=True)
        (home_dir / f"{stem}.json").write_text(
            json.dumps(
                {
                    "home_team_id": str(home),
                    # Keyed by the game_id the FRAMES carry, never the directory or match id:
                    # SkillCorner's `game_id` is a kloppy hash unrelated to its match id, and the
                    # trainer looks the map up as `home_team_map.get(str(game_id))`.
                    "game_ids": sorted({str(g) for g in frames["game_id"].dropna().unique()}),
                    "run_commit": prov["commit"],
                    "run_tree_dirty": prov["dirty"],
                },
                default=str,
            ),
            encoding="utf-8",
        )
        if actions is not None and len(actions) > 0:
            actions_dir.mkdir(parents=True, exist_ok=True)
            actions.to_parquet(actions_dir / f"{stem}.parquet")
        return frames

    # ADR-052: this walks a corpus and each item costs minutes, so it MUST persist per item.
    # Materializing 179 matches with a naive loop loses everything on a crash at match 150 -- the
    # exact failure that seam exists to prevent. The shards ARE the deliverable here: `--out` becomes a
    # `flat_tc3` staged dataset (`shards/<generation>/` + `_actions/` + `home_teams.json`), the layout the
    # ADR-128 trainers read with `--dataset`.
    refs, load = pining_source(
        providers,
        match_ids=match_ids,
        max_per_provider=args.max_per_provider,
        cache_dir=cache_dir,
    )
    mark_frames_form(args.out, FRAMES_FORM)
    # What determines the CONTENT of a materialized frame set: which providers were requested
    # and the parse that produced them. `--reference-parquet` is deliberately absent -- it is a
    # verification switch, not an input, so toggling it must not orphan a generation. `--worker` is
    # absent too: all parts fill the generation of the whole list.
    token_inputs = {
        "providers": sorted(providers),
        "schema": _SHARD_SCHEMA_VERSION,
        "frames_form": load.frames_form,
        # A roster constrains WHICH matches; record its hash so a constrained corpus (e.g. the
        # F1b 179) lands its own generation, distinct from the full-catalog run.
        **(
            {
                "roster_sha": hashlib.sha256(
                    # Canonicalize BOTH axes: sort_keys orders the providers, the comprehension
                    # sorts each id list, so a reordered-but-equivalent roster hashes identically.
                    json.dumps({p: sorted(ids) for p, ids in match_ids.items()}, sort_keys=True).encode()
                ).hexdigest()[:16]
            }
            if match_ids
            else {}
        ),
    }
    if args.workers:
        from scripts._parallel_launch import available_cpus, available_ram_bytes

        n = parts_that_fit(args.workers, available=available_ram_bytes(), nproc=available_cpus())
        print(f"{len(refs)} matches in {n} parts at the same time (--workers {args.workers})", flush=True)
        generation = generation_dir(args.out / "shards", token_inputs=token_inputs)
        run_parts(
            {f"{i}of{n}": [join_key(ref.key) for ref in shard_select(refs, i, n)] for i in range(n)},
            worker_command(args),
            args.out,
            lambda key: shard_path(generation, key),
            detect_backend(),
        )
    res = for_each(
        shard_select(refs, *args.worker) if args.worker else refs,
        key=lambda ref: ref.key,
        load=load,
        work=_work,
        shard_root=args.out / "shards",
        token_inputs=token_inputs,
        label="match",
    )
    if args.worker:
        print(f"part {args.worker[0]} of {args.worker[1]}: {len(res.shard_keys)} of {len(res.keys)} matches have files")
        return
    if match_ids:
        asked = {join_key((p, str(m))) for p in providers for m in match_ids[p][: args.max_per_provider]}
        left_out = asked - set(res.shard_keys)
        if left_out:
            raise SystemExit(
                f"{len(left_out)} of {len(asked)} matches of the list have no files: the reader left them out, they "
                f"failed, or the provider does not list them. This run wrote no home map and no manifest"
            )
    # Write the manifest beside the shards. Every other `for_each` adopter does, and here it is what
    # gives the corpus CACHE its provenance: a consumer that trains on these frames can check which
    # commit produced them and whether the pass conserved, rather than trusting a directory.
    # `res.manifest()`, never a hand-written `manifest_fields(...)` -- only the method threads
    # `counters_unrecorded`, so a hand-rolled call silently defaults it to 0 and a resumed pass
    # reports a complete corpus it never walked.
    args.out.mkdir(parents=True, exist_ok=True)

    # --- assemble the trainer's home-team map, and REFUSE a partial one -------------------------
    #
    # `train_ghost_gk.py` reads home teams ONLY from the staged dataset's `home_teams.json` (ADR-128,
    # decision P17), and a `for_each` generation has no per-match directory to hold a `meta.json`.
    # Without this file the trainer's `validate` stage refuses, AFTER the corpus pass has been paid for.
    #
    # The completeness check is the point, not the file: a shard whose sidecar is missing (a
    # pre-`-2` generation, or a kill between the two writes) would otherwise silently drop that
    # game from the map, and the trainer would print `SKIP game <id>: no home_team_id` per game and
    # fit on a SHORTER corpus while reporting success. Fail here instead.
    home_map = collect_home_team_map(home_dir, res.shard_keys, made_by=prov)
    (args.out / "home_teams.json").write_text(json.dumps(home_map, indent=2, sort_keys=True), encoding="utf-8")

    (args.out / "manifest_all.json").write_text(
        json.dumps(
            {
                **res.manifest(),
                "run_commit": prov["commit"],
                "run_tree_dirty": prov["dirty"],
                "providers": sorted(providers),
                "stems_sha256": stems_sha256(res.shard_keys),
                "parity_checked_against": str(args.reference_parquet) if args.reference_parquet else None,
                "parity_checked_match": checked_match,
                "n_home_team_entries": len(home_map),
                "n_action_shards": len(sorted(actions_dir.glob("*.parquet"))) if actions_dir.exists() else 0,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"materialized {len(res.shard_keys)} matches; shards at {res.shard_dir}")
    print(f"home map: {len(home_map)} games -> {args.out / 'home_teams.json'}")
    print(f"{args.out} is a flat_tc3 staged dataset (shards/<generation>/ + _actions/ + home_teams.json):")
    print("declare it in scripts/hf_jobs/datasets.toml, add the keeper inputs with scripts/stage_corner_gk_inputs.py,")
    print("then `python -m scripts.hf_jobs datasets upload <name> --from <this folder>`")


if __name__ == "__main__":
    main()
