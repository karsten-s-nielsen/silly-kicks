"""Put staged data into a private HF dataset once, so an HF job reads it with no pining token and no network.
ZERO Databricks.

The staged shape is NEUTRAL parquet that the in-job trainer reads through a plain data path (ADR-123 Amendment B: no
pining token, manifest or ``_loader_pining`` reaches HF): ``shards/<generation>/*.parquet``, ``_actions/``,
``home_teams.json``, and the keeper inputs ``_corner_gk/`` and ``seasons.json``. ``materialize_tc3_frames.py`` and
``stage_corner_gk_inputs.py`` make them where the raw data lives, and :func:`upload_store` uploads them:

    python -m scripts.hf_jobs datasets upload <name> --from <folder> --i-have-owner-approval <repo>

Staging ENDS with ``python -m scripts.hf_jobs datasets record <name>`` (ADR-128): it measures the staged
dataset and writes its pinned revision, unit list and expected corpus identity into
``scripts/hf_jobs/datasets.lock.json``. A campaign reads only recorded datasets, and ``adopt`` verifies
every artifact against that record (INV-9).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import time
from collections.abc import Sequence
from typing import Any

from scripts.hf_jobs.datasets import LOCK

#: What the store takes of a staged folder. Everything else in it is a working file.
STORE_FILES = (
    "shards/{generation}/*.parquet",
    "_actions/*.parquet",
    "home_teams.json",
    "_corner_gk/*.parquet",
    "seasons.json",
)


def _json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def store_files(folder: pathlib.Path) -> tuple[str, str, list[str]]:
    """The commit that made a staged folder, its generation, and its files for the store. A folder that is not whole, or
    that is not the work of one commit on a clean tree, is refused."""
    from scripts._driver_sources import CORNER_GK_RECORD, stems_sha256
    from scripts.materialize_tc3_frames import collect_home_team_map
    from scripts.validate_corner_gk import SEASONS, SIDE, SIDE_PROVIDERS

    def stems(part: str) -> set[str]:
        return {p.stem for p in (folder / part).glob("*.parquet")}

    generations = [p.name for p in folder.glob("shards/*") if p.is_dir()]
    if len(generations) != 1:
        raise SystemExit(f"{folder} holds {len(generations)} generations of frames, and the store takes one")
    frames, manifest = stems(f"shards/{generations[0]}"), _json(folder / "manifest_all.json")
    if not manifest:
        raise SystemExit(f"{folder} has no manifest_all.json, so its last pass has not ended: start the writer again")
    commit = manifest["run_commit"]
    made_by = {"run_commit": commit, "run_tree_dirty": False, "stems_sha256": stems_sha256(frames)}
    home_map = collect_home_team_map(folder / "_home", sorted(frames), made_by={"commit": commit, "dirty": False})
    whole = {
        "the manifest names a clean tree and the list of the frames": manifest == {**manifest, **made_by},
        "the home teams are those of the frames": _json(folder / "home_teams.json") == home_map,
        "each match has its actions": stems("_actions") == frames,
        "each match has its season": set(_json(folder / SEASONS)) == frames,
        "each match has its keeper input": stems(SIDE) == {s for s in frames if s.split("__")[0] in SIDE_PROVIDERS},
        "the keeper inputs have the commit and the list of the frames": _json(folder / CORNER_GK_RECORD) == made_by,
    }
    if not all(whole.values()):
        raise SystemExit(f"{folder}: not true: {'; '.join(what for what, ok in whole.items() if not ok)}")
    paths = [p for pattern in STORE_FILES for p in folder.glob(pattern.format(generation=generations[0]))]
    return commit, generations[0], sorted(p.relative_to(folder).as_posix() for p in paths)


def _on_the_hub(api: Any, repo: str, revision: str) -> dict[str, Any]:
    """The files of a dataset repository by path, less the one that the Hub writes itself."""
    tree = api.list_repo_tree(repo, recursive=True, repo_type="dataset", revision=revision)
    return {f.path: f for f in tree if hasattr(f, "blob_id") and f.path != ".gitattributes"}


def _is_equal(path: pathlib.Path, sha256: str, remote: Any) -> bool:
    """The Hub names a large file by its sha256 and a small one by its git blob id."""
    if remote.lfs:
        return remote.lfs.sha256 == sha256
    data = path.read_bytes()
    return remote.blob_id == hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def upload_store(
    name: str,
    folder: pathlib.Path,
    *,
    approved: Sequence[str],
    api: Any,
    lock_path: pathlib.Path = LOCK,
    say=print,
) -> dict:
    """Make the repository of the store ``name`` hold exactly the files of a staged ``folder``, in ONE commit.

    With no approval of the repository it changes nothing and gives what would go in and out. A try starts from three
    states alone: the head of the lock, an empty repository with no lock entry, and a head that this command made from
    this place. The record beside the folder holds each try, and the message of a commit holds the hash of its list.
    So a second try after a stop at any point needs no delete. The result names each file of the new head that is
    unequal, too many or missing (``unequal``).
    """
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    from scripts._driver import _write_bytes_atomically
    from scripts._typed_store import _sha256
    from scripts.hf_jobs.datasets import _read_lock, declared, require_private

    folder = pathlib.Path(folder).resolve()
    repo = declared()[name].repo
    run_commit, generation, files = store_files(folder)
    record = folder.parent / f"uploaded_{name}.json"
    tries = _json(record) if record.exists() else []
    in_lock = _read_lock(lock_path).get(name, {}).get("revision")
    head, there, message = None, {}, ""
    if api.repo_exists(repo, repo_type="dataset"):
        require_private(repo, api=api)
        head = api.dataset_info(repo).sha
        there = _on_the_hub(api, repo, head)
        message = api.list_repo_commits(repo, repo_type="dataset", revision=head)[0].title
    known = head == in_lock if in_lock else not there
    if not known and not any(one["list_sha256"] in message for one in tries):
        raise SystemExit(
            f"{repo}: the head is {head}. An upload starts from the revision of the lock ({in_lock}), from an empty "
            f"repository with no lock entry, or from a head that the record {record.name} knows"
        )
    leave = sorted(set(there) - set(files))
    if repo not in approved:
        size = sum((folder / f).stat().st_size for f in files)
        plan = {"repo": repo, "run_commit": run_commit, "would_upload": len(files), "would_leave": leave, "bytes": size}
        say(f"nothing is uploaded: there is no approval of {repo}")
        return plan

    listed = {f: _sha256(folder / f) for f in files}
    digest = hashlib.sha256(json.dumps(listed, sort_keys=True).encode()).hexdigest()
    if head is None:
        api.create_repo(repo, repo_type="dataset", private=True)
        head = api.dataset_info(repo).sha
    this = {"repo": repo, "before": head, "run_commit": run_commit, "generation": generation}
    this |= {"list_sha256": digest, "files": listed}
    tries.append(this)
    _write_bytes_atomically(record, json.dumps(tries, indent=1).encode())
    say(f"{repo}: {len(files)} files of {run_commit} in, {len(leave)} out, on the head {head}")
    done = api.create_commit(
        repo,
        [
            *(CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(folder / f)) for f in files),
            *(CommitOperationDelete(path_in_repo=f, is_folder=False) for f in leave),
        ],
        commit_message=f"store {name}: {digest}",
        repo_type="dataset",
        parent_commit=head,
    )
    after = api.dataset_info(repo).sha
    if after != done.oid:
        raise SystemExit(f"{repo}: the head is {after}, and this upload made {done.oid}: there is another writer")
    there = _on_the_hub(api, repo, after)
    equal = {f for f in files if f in there and _is_equal(folder / f, listed[f], there[f])}
    this |= {"revision": after, "unequal": sorted((set(files) | set(there)) - equal)}
    _write_bytes_atomically(record, json.dumps(tries, indent=1).encode())
    return this


#: Fetch attempts per match in `stage_open_data` (a large raw file can arrive truncated).
_ATTEMPTS = 3


def stage_open_data(revision: str, out_dir, *, workers: int = 32) -> dict:
    """Fill ``out_dir`` with the open-data snapshot of ``revision`` (HFU spec 14.7): the consumer cache, built by
    the SAME fetch functions with the pin set, so a cache hit returns what a fetch returns. Every competition's
    manifest, every match's events and lineups, and the 360 frames where the manifest marks them available.
    The matches are fetched over ``workers`` threads (the fetches are latency-bound; each file is written
    atomically by the cache, so the snapshot does not depend on the order), and a rerun resumes: a file already
    present is a cache hit. Each file is fetched up to ``_ATTEMPTS`` times with backoff. A file that never parses
    is an upstream defect (StatsBomb's ``three-sixty/3845506.json`` at the pin holds NUL bytes): it is recorded in
    ``unreadable`` and staging goes on, since a direct fetch of it fails too. A network failure raises, and no
    snapshot record is written. Writes ``_snapshot.json`` ``{source_revision, n_files, bytes, unreadable}`` (over
    the cache files) and returns it. Off-HF only: the upload and the ``datasets record`` that follow are owner-gated.
    """
    import concurrent.futures
    import threading

    import requests

    import scripts._sb_open_data as sbod

    out = pathlib.Path(out_dir)
    sbod.pin_open_data_revision(revision)
    sbod.assert_statsbomb_open_data_mode()
    comps = sorted({(int(c["competition_id"]), int(c["season_id"])) for c in sbod._open_competitions(out)})
    matches = [
        (str(match_id), match.get("match_status_360") == "available")
        for competition_id, season_id in comps
        for match_id, match in sbod._open_matches(competition_id, season_id, out).items()
    ]
    unreadable: dict[str, str] = {}
    guard = threading.Lock()

    def _file(rel: str, fetch) -> None:
        for attempt in range(1, _ATTEMPTS + 1):
            try:
                fetch()
                return
            except requests.exceptions.JSONDecodeError as exc:  # the payload does not parse
                if attempt == _ATTEMPTS:
                    with guard:
                        unreadable[rel] = str(exc)
                    return
            except requests.exceptions.RequestException:
                if attempt == _ATTEMPTS:
                    raise
            time.sleep(2.0**attempt)

    def _match(item: tuple[str, bool]) -> None:
        match_id, has_360 = item
        _file(f"statsbomb_open/{match_id}.json", lambda: sbod._open_events(match_id, out))
        _file(f"statsbomb_open/lineups/{match_id}.json", lambda: sbod.open_lineups(match_id, out))
        if has_360:
            _file(f"statsbomb_open/{match_id}.360.json", lambda: sbod._open_frames(match_id, out))

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for _ in pool.map(_match, matches):  # re-raises the first network failure
            pass
    files = sorted(f for f in out.rglob("*") if f.is_file() and f.name != "_snapshot.json")
    meta = {
        "source_revision": revision,
        "n_files": len(files),
        "bytes": sum(f.stat().st_size for f in files),
        "unreadable": dict(sorted(unreadable.items())),
    }
    (out / "_snapshot.json").write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
    return meta
