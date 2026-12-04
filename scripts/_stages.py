"""The stage/unit compute contract (ADR-128).

WHY THIS EXISTS. The 4.138.0 re-fit campaign ran 5-9 hour jobs on one of eight vCPUs, from uncommitted
scratchpad orchestration, because the per-trainer phase flags (ADR-123) had untested real-HF paths. This
module is the ONE contract every heavy trainer and corpus driver declares instead: a static DAG of
stages, each a set of independent, keyed, single-threaded units plus an optional reducer. The executor
(`scripts/hf_jobs/executor.py`) places units as W worker processes per job x N jobs, and every output is
byte-identical for every (W, N) (INV-1) because:

1. a unit is single-threaded (the executor starts workers with `_thread_pin.deterministic_env`);
2. a unit writes ONE result file per key, atomically, with a checksum sidecar written first;
3. every reduction receives results in a declared total order of keys, never completion order
   (floating-point addition is not associative, so this rule is load-bearing);
4. a token digests the code identity, the stage's declared parameters, the dataset identity and the
   upstream tokens, so a stale or foreign result is never reused.

Resume (INV-3): a result is trusted only when its checksum matches; a kill loses at most the units in
flight. ADR-052's `for_each` is the implementation of an `ItemStage`, so its shards, exclusion markers,
counters sidecars, conservation and injectivity apply unchanged.

Vocabulary (spec section 3, one meaning each): unit, stage, pipeline, worker, job, store.

Stdlib only at import; pandas is imported inside the functions that need it (the `_driver` rule).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import io
import json
import os
import pathlib
import re
import sys
import threading
import time
import warnings
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Protocol

from scripts._driver import _token, _write_bytes_atomically, format_failure_traceback, join_key
from scripts._item_outcome import ItemExcluded

#: Numeric key components are zero-padded to this width, so lexicographic key order == numeric order.
KEY_WIDTH = 4
_RESULT_SUFFIXES = (".parquet", ".json", ".fileset.json")
_OUTPUT = "_output"
MISSING = object()
#: The memory-deferral threshold: a unit whose last failure was the memory cap and that has failed fewer than
#: this many times is DEFERRED -- it waits for an escalation job (W=1, the whole box), so it neither fails its
#: stage nor lets it reduce. The HF campaign driver passes no memory cap, so it records no memory failure; its
#: own per-unit bound is `campaign.attempts` (ADR-128 amendment 2026-11-02).
UNIT_ATTEMPTS = 2


class StageIncompleteError(RuntimeError):
    """A reduce was requested while units are pending, or failures exceed the stage's tolerance."""


class UpstreamNotReducedError(RuntimeError):
    """A stage read an upstream stage whose output does not exist yet."""


def int_key(i: int) -> str:
    """A zero-padded key component for an integer (folds, replicates): ``int_key(3) == "0003"``."""
    if i < 0:
        raise ValueError(f"key components are non-negative, got {i}")
    return f"{i:0{KEY_WIDTH}d}"


@dataclasses.dataclass(frozen=True)
class FileSet:
    """A result made of named files (e.g. a model artifact, or a persisted study-input directory).

    Names are RELATIVE POSIX paths (``"model.json"``, ``"corpus/X.npy"``): no absolute path, no ``..``,
    no backslash, no component starting with ``.``. A model artifact uses flat names only (ADR-088's
    top-level-files rule is enforced again at publish)."""

    files: Mapping[str, bytes]

    def __post_init__(self) -> None:
        for name in self.files:
            parts = pathlib.PurePosixPath(name).parts
            if (
                not name
                or "\\" in name
                or name.startswith("/")
                or not parts
                or any(p in ("..", "") or p.startswith(".") for p in parts)
            ):
                raise ValueError(f"FileSet names must be relative POSIX paths without dot-components, got {name!r}")


@dataclasses.dataclass(frozen=True)
class Param:
    """One pipeline parameter; its CLI flag is ``--`` + ``name`` with ``_`` -> ``-``."""

    name: str
    type: Callable[[str], Any] = str
    default: Any = None
    required: bool = False
    choices: tuple[Any, ...] | None = None
    flag: bool = False
    help: str = ""

    @property
    def cli(self) -> str:
        return "--" + self.name.replace("_", "-")


@dataclasses.dataclass(frozen=True)
class Stage:
    """A set of keyed units plus an optional reducer (spec 5.1).

    ``units(ctx)`` enumerates the keys deterministically (it may read upstream outputs).
    ``work(key, ctx)`` is pure, deterministic and single-threaded and returns ONE result: a DataFrame,
    a JSON-native value or a ``FileSet``. ``reduce(results, ctx)`` receives ``{key: result}`` in
    ``reduce_order`` order (default: sorted keys) and returns the stage output. An ``inner_parallel``
    unit runs alone at the top level of a job and receives ``ctx.pool`` (an ``InnerPool``); every
    combination of inner results MUST iterate ``ordered_values`` (sorted inner keys).

    ``params`` names the pipeline parameters the stage's numbers depend on; ``declare(params)`` adds
    any further declared inputs (the ADR-052 rule: a token closes silent omission, not mis-declaration).
    ``cross_commit_version`` opts the stage into resume across commits (decision P9); default None
    means the run commit is part of the token. ``max_failures`` (None = unlimited) is the failed-unit
    tolerance, a reduce-time rule (`exceeds_tolerance`): the reduce refuses over it; a run job does not
    abort. ``abort_first_k``: the executor aborts when the first k units that complete in this job have all
    failed (systematic bug).
    """

    name: str
    units: Callable[[RunContext], Sequence[str]]
    work: Callable[[str, RunContext], Any]
    needs: tuple[str, ...] = ()
    reduce: Callable[[dict[str, Any], RunContext], Any] | None = None
    params: tuple[str, ...] = ()
    declare: Callable[[Mapping[str, Any]], Mapping[str, object]] | None = None
    cross_commit_version: str | None = None
    inner_parallel: bool = False
    reduce_order: Callable[[str], Any] | None = None
    max_failures: int | None = 0
    abort_first_k: int = 3
    uses_dataset: bool = False
    #: The parameter naming the dataset this stage reads (``uses_dataset``); its identity keys the token.
    dataset_param: str = "dataset"
    #: Further dataset parameters a ``uses_dataset`` stage reads for the SAME unit (refit 4.144.0, the action-time
    #: checks: a match's staged frames and its raw provider tracking); each identity keys the token too. Each must be
    #: mounted (a download job fetches only the files of ``dataset_param``; `datasets.fetch_patterns` refuses an extra).
    extra_datasets: tuple[str, ...] = ()
    #: An inner_parallel stage's inner key count (e.g. 5 CV folds): the planner never asks for more
    #: inner workers than there are inner keys. Ignored when ``inner_parallel`` is False.
    inner_width: int = 1
    #: The HF job limit of this stage's jobs in seconds; ``None`` is the campaign default (HFU spec 15.7).
    timeout_s: int | None = None
    #: A ``uses_dataset`` stage's declared files: ``dataset_files(ctx)`` returns the dataset-relative
    #: paths (or fnmatch patterns) its units read; ``()`` declares that it reads none (open data over
    #: HTTP). A ``download`` job fetches exactly these (`datasets.fetch`); the read-audit gate proves the
    #: declaration covers every read. Required when ``uses_dataset`` (`Pipeline.validate`). An
    #: ItemStage declares through its refs' ``files`` instead.
    dataset_files: Callable[[RunContext], Sequence[str]] | None = None
    #: A SHARED stage (refit spec 5.2): its output lives under one campaign-wide store path keyed by its
    #: token (``--shared-store``), so the instances whose tokens are equal read one output and the driver launches
    #: it once. Without ``--shared-store`` it is an ordinary stage of the instance's store.
    shared: bool = False


@dataclasses.dataclass(frozen=True)
class ItemStage:
    """A stage whose units are corpus ITEMS, executed through `_driver.for_each` (ADR-052).

    ``refs(ctx)`` returns cheap references; ``key(ref)`` the ADR-052 shard key (keys stay the
    pre-migration keys, `_KEY_EXCEPTIONS`); ``load(ref, ctx)`` the item (resume-before-load);
    ``work(item, ctx)`` one tidy DataFrame or None ("ran, produced nothing"). Exclusions
    (`ItemExcluded`), counters sidecars and conservation are `for_each`'s.
    """

    name: str
    refs: Callable[[RunContext], Sequence[Any]]
    key: Callable[[Any], Any]
    work: Callable[[Any, RunContext], Any]
    load: Callable[[Any, RunContext], Any] | None = None
    counters: Callable[[Any, Any], Mapping[str, object]] | None = None
    needs: tuple[str, ...] = ()
    reduce: Callable[[dict[str, Any], RunContext], Any] | None = None
    params: tuple[str, ...] = ()
    declare: Callable[[Mapping[str, Any]], Mapping[str, object]] | None = None
    cross_commit_version: str | None = None
    reduce_order: Callable[[str], Any] | None = None
    max_failures: int | None = 0
    abort_first_k: int = 3
    uses_dataset: bool = False
    #: The parameter naming the dataset this stage reads (``uses_dataset``); its identity keys the token.
    dataset_param: str = "dataset"
    #: Further dataset parameters a ``uses_dataset`` stage reads for the SAME unit (refit 4.144.0, the action-time
    #: checks: a match's staged frames and its raw provider tracking); each identity keys the token too. Each must be
    #: mounted (a download job fetches only the files of ``dataset_param``; `datasets.fetch_patterns` refuses an extra).
    extra_datasets: tuple[str, ...] = ()
    #: A SHARED stage (refit spec 5.2): its output lives under one campaign-wide store path keyed by its
    #: token (``--shared-store``), so the instances whose tokens are equal read one output and the driver launches
    #: it once. Without ``--shared-store`` it is an ordinary stage of the instance's store.
    shared: bool = False
    inner_parallel: bool = dataclasses.field(default=False, init=False)

    def units(self, ctx: RunContext) -> list[str]:
        return [join_key(self.key(r)) for r in self.refs(ctx)]

    def ref_map(self, ctx: RunContext) -> dict[str, Any]:
        return {join_key(self.key(r)): r for r in self.refs(ctx)}


AnyStage = Stage | ItemStage


@dataclasses.dataclass(frozen=True)
class Pipeline:
    """A static DAG of stages. Declaration order IS the topological order (validated)."""

    name: str
    module: str
    stages: tuple[AnyStage, ...]
    params: tuple[Param, ...] = ()
    output: str | None = None

    def stage(self, name: str) -> AnyStage:
        for st in self.stages:
            if st.name == name:
                return st
        raise KeyError(f"{self.name}: no stage {name!r} (stages: {[s.name for s in self.stages]})")

    def validate(self) -> None:
        names = [st.name for st in self.stages]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: duplicate stage names {names}")
        declared = {p.name for p in self.params}
        seen: set[str] = set()
        for st in self.stages:
            if not st.name or st.name.startswith("_") or "/" in st.name or "__" in st.name:
                raise ValueError(f"{self.name}: invalid stage name {st.name!r}")
            for need in st.needs:
                if need not in seen:
                    raise ValueError(f"{self.name}: {st.name} needs {need!r}, which is not declared BEFORE it")
            for p in st.params:
                if p not in declared:
                    raise ValueError(f"{self.name}: stage {st.name} names undeclared param {p!r}")
            for p in st.extra_datasets:
                if p not in declared:
                    raise ValueError(f"{self.name}: stage {st.name} names undeclared extra dataset param {p!r}")
            if isinstance(st, Stage) and st.uses_dataset and st.dataset_files is None:
                raise ValueError(
                    f"{self.name}: dataset stage {st.name} must declare dataset_files (the files its units read; "
                    "() for none): a download job fetches exactly these"
                )
            seen.add(st.name)
        if self.output is not None and self.output not in seen:
            raise ValueError(f"{self.name}: output stage {self.output!r} is not declared")


#: A store read of this many bytes or more prints a `[read]` line with its size and rate (HFU spec 13.3, F5: a slow
#: and a hung 388 MB read looked the same in launch 2's logs).
READ_LOG_BYTES = 8 * 1024 * 1024
#: ``done_results``: its reader threads and its progress-line interval (HFU spec 15.5).
_READ_THREADS = 8
_READ_PROGRESS_S = 60.0
READ_CHUNK_BYTES = 8 * 1024 * 1024
#: A logged read that takes longer prints a progress line at this interval.
READ_PROGRESS_S = 60.0
#: The executor sets this to a job-local directory; `materialize_fileset` then reads each FileSet from the store
#: once per job and the job's other processes copy the local cache (HFU spec 13.3, F2).
FILESET_CACHE_ENV = "SILLY_KICKS_FILESET_CACHE"


def _read_logged(f, rel: str, size: int) -> bytes:
    """Read an open file in chunks; print progress every READ_PROGRESS_S and one rate line at the end."""
    mb = size / 1e6
    chunks: list[bytes] = []
    done = 0
    t0 = last = time.monotonic()
    while True:
        chunk = f.read(READ_CHUNK_BYTES)
        if not chunk:
            break
        chunks.append(chunk)
        done += len(chunk)
        now = time.monotonic()
        if now - last >= READ_PROGRESS_S and done < size:
            print(f"[read] {rel} {done / 1e6:.1f}/{mb:.1f} MB after {now - t0:.0f} s", file=sys.stderr, flush=True)
            last = now
    secs = time.monotonic() - t0
    rate = mb / secs if secs > 0 else float("inf")
    print(f"[read] {rel} {mb:.1f} MB in {secs:.1f} s ({rate:.1f} MB/s)", file=sys.stderr, flush=True)
    return b"".join(chunks)


class Store(Protocol):
    """POSIX-relative byte store. `LocalStore` executes; `hf_jobs.store.BucketStore` only reads."""

    def read_bytes(self, rel: str) -> bytes | None: ...
    def write_bytes(self, rel: str, data: bytes) -> None: ...
    def names(self, rel_dir: str) -> set[str]: ...
    def delete(self, rel: str) -> None: ...
    def local_path(self, rel: str) -> pathlib.Path | None: ...


@dataclasses.dataclass(frozen=True)
class LocalStore:
    root: pathlib.Path

    def _p(self, rel: str) -> pathlib.Path:
        return pathlib.Path(self.root) / pathlib.PurePosixPath(rel)

    def read_bytes(self, rel: str) -> bytes | None:
        # Open directly: a stat before every read doubles the per-file cost on the HF bucket mount (~42 ms
        # each, HFU spec E5-E6). The result is the old `is_file()` rule: None for a missing path or a directory,
        # and a real I/O error on a real file still raises. The size comes from `fstat` on the open fd (no extra
        # path stat); a read of READ_LOG_BYTES or more logs its size and rate (HFU spec 13.3).
        p = self._p(rel)
        try:
            with open(p, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                if size < READ_LOG_BYTES:
                    return f.read()
                return _read_logged(f, rel, size)
        except OSError:
            if p.is_file():
                raise
            return None

    def write_bytes(self, rel: str, data: bytes) -> None:
        p = self._p(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        _write_bytes_atomically(p, data)

    def names(self, rel_dir: str) -> set[str]:
        # `scandir` returns the entry type with the listing, so a file test needs no stat per entry.
        try:
            with os.scandir(self._p(rel_dir)) as it:
                return {e.name for e in it if e.is_file()}
        except (FileNotFoundError, NotADirectoryError):
            return set()

    def delete(self, rel: str) -> None:
        from scripts._write_confirm import forget

        self._p(rel).unlink(missing_ok=True)
        forget(self._p(rel))  # no longer expected: the end-of-process confirm must not look for it (HFU spec §12)

    def local_path(self, rel: str) -> pathlib.Path | None:
        return self._p(rel)


class RoutingStore:
    """An instance's store that keeps the paths of its SHARED stages in the campaign-wide store (refit spec 5.2): one
    output per token for every instance of the campaign. Every other path is the instance's own."""

    def __init__(self, own: Store, shared: Store, *, prefixes: Sequence[str]) -> None:
        self.own, self.shared = own, shared
        self.prefixes = tuple(p.rstrip("/") + "/" for p in prefixes)

    def _of(self, rel: str) -> Store:
        return self.shared if (rel.rstrip("/") + "/").startswith(self.prefixes) else self.own

    def read_bytes(self, rel: str) -> bytes | None:
        return self._of(rel).read_bytes(rel)

    def write_bytes(self, rel: str, data: bytes) -> None:
        self._of(rel).write_bytes(rel, data)

    def names(self, rel_dir: str) -> set[str]:
        return self._of(rel_dir).names(rel_dir)

    def delete(self, rel: str) -> None:
        self._of(rel).delete(rel)

    def local_path(self, rel: str) -> pathlib.Path | None:
        return self._of(rel).local_path(rel)


def shared_stage_dirs(pipeline: Pipeline) -> tuple[str, ...]:
    """The store directories of the pipeline's shared stages (``<pipeline>/<stage>``)."""
    return tuple(f"{pipeline.name}/{st.name}" for st in pipeline.stages if getattr(st, "shared", False))


def open_store(uri: str | os.PathLike) -> Store:
    """``hf://buckets/<ns>/<bucket>/<prefix>`` -> read-only BucketStore; anything else -> LocalStore."""
    text = str(uri)
    if text.startswith("hf://buckets/"):
        from scripts.hf_jobs.hub_client import install_timeouts
        from scripts.hf_jobs.store import BucketStore

        install_timeouts()  # every Hub call of a `--plan` read is bounded (HFU spec 13.4)
        return BucketStore.from_uri(text)
    return LocalStore(pathlib.Path(text))


#: Seconds before the `--plan` deadline at which the plan process dumps its stacks (HFU spec 13.4).
PLAN_DUMP_LEAD_S = 30


def arm_plan_deadline(env: Mapping[str, str] = os.environ) -> bool:
    """When the driver set ``SILLY_KICKS_PLAN_DEADLINE_S`` (``campaign.read_plan``), print every thread's stack
    ``PLAN_DUMP_LEAD_S`` before it (1 s at the least), so a plan read the driver kills leaves its stack in the
    driver's report. The dump is the job watch's (`liveness.stack_dump`, from a Python thread): the `faulthandler`
    watchdog can end the process it dumps (ADR-128 amendment 2026-11-10, item 47). Returns True when armed; a
    missing or malformed value arms nothing."""
    try:
        deadline = float(env["SILLY_KICKS_PLAN_DEADLINE_S"])
    except (KeyError, ValueError):
        return False
    from scripts.hf_jobs.liveness import start_dump_thread

    start_dump_thread("plan", max(1.0, deadline - PLAN_DUMP_LEAD_S))
    return True


@dataclasses.dataclass
class RunContext:
    pipeline: Pipeline
    params: Mapping[str, Any]
    prov: Mapping[str, Any]
    store: Store
    data_root: pathlib.Path | None
    token_inputs: Mapping[str, Mapping[str, object]]
    tokens: Mapping[str, str]
    pool: Any = None

    def stage_dir(self, stage: str) -> str:
        return f"{self.pipeline.name}/{stage}"

    def generation(self, stage: str) -> str:
        return f"{self.stage_dir(stage)}/{self.tokens[stage]}"

    def upstream(self, stage: str) -> Any:
        out = read_result(self.store, f"{self.generation(stage)}/{_OUTPUT}")
        if out is MISSING:
            raise UpstreamNotReducedError(f"{self.pipeline.name}: upstream stage {stage!r} has no output yet")
        return out

    def summary(self, stage: str) -> dict:
        raw = self.store.read_bytes(f"{self.generation(stage)}/_summary.json")
        if raw is None:
            raise UpstreamNotReducedError(f"{self.pipeline.name}: stage {stage!r} has no summary yet")
        return json.loads(raw)


def _canon_json(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=True) + "\n").encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _declared_campaign_inputs() -> list[dict]:
    """The job's declared campaign artifacts (`scripts._driver_sources.CAMPAIGN_INPUTS_ENV`)."""
    from scripts._driver_sources import declared_campaign_inputs

    return declared_campaign_inputs()


def compute_tokens(
    pipeline: Pipeline,
    params: Mapping[str, Any],
    code_id: str,
    dataset_identity: Mapping[str, object] | None,
    *,
    dataset_identities: Mapping[str, Mapping[str, object] | None] | None = None,
    campaign_inputs: Sequence[Mapping[str, str]] = (),
) -> tuple[dict[str, dict], dict[str, str]]:
    """The declared token inputs and the token (generation name) of every stage, in DAG order.

    ``dataset_identity`` is the ``--dataset`` identity; ``dataset_identities`` maps any OTHER dataset
    parameter a stage reads (`Stage.dataset_param`, e.g. ``probe_dataset``) to its identity. ``campaign_inputs``
    are the job's declared campaign artifacts (refit 4.144.0): each one's run key, path and sha256 key every
    stage; none leaves every token as it was."""
    declared = sorted((str(c["run_key"]), str(c["path"]), str(c["sha256"])) for c in campaign_inputs)
    inputs: dict[str, dict] = {}
    tokens: dict[str, str] = {}
    for st in pipeline.stages:
        d: dict[str, object] = {
            "pipeline": pipeline.name,
            "stage": st.name,
            "code": st.cross_commit_version or code_id,
            "params": {
                p: (params[p].as_posix() if isinstance(params[p], pathlib.PurePath) else params[p]) for p in st.params
            },
            "upstream": {n: tokens[n] for n in sorted(st.needs)},
        }
        if st.declare is not None:
            d["declared"] = dict(st.declare(params))
        if declared:
            d["campaign_inputs"] = [list(c) for c in declared]
        if st.uses_dataset:
            ident = (
                dataset_identity if st.dataset_param == "dataset" else (dataset_identities or {}).get(st.dataset_param)
            )
            d["dataset"] = dict(ident) if ident is not None else None
            if st.extra_datasets:  # only a stage that declares extras gains the key: every other token is unchanged
                extra = {p: (dataset_identities or {}).get(p) for p in st.extra_datasets}
                d["extra_datasets"] = {p: dict(v) if v is not None else None for p, v in sorted(extra.items())}
        # JSON-canonical BEFORE digesting: `ruthless.fingerprint` is type-tagged (a tuple and a list
        # digest differently), and the inputs reach workers through JSON (`context_to_json`). Without
        # this, a declared tuple would give the parent and the worker two different generations.
        d = json.loads(json.dumps(d, sort_keys=True))
        inputs[st.name] = d
        tokens[st.name] = _token(d, None)
    return inputs, tokens


#: A local corpus file at or below this size enters the dataset identity by CONTENT digest (small
#: metadata such as ``home_teams.json`` can change without changing size); a larger file by name + size.
_CONTENT_DIGEST_MAX_BYTES = 1 << 20


def _listing_row(root: pathlib.Path, p: pathlib.Path) -> list:
    size = p.stat().st_size
    digest = _sha(p.read_bytes()) if size <= _CONTENT_DIGEST_MAX_BYTES else None
    return [p.relative_to(root).as_posix(), size, digest]


def _dataset_identity(
    params: Mapping[str, Any], data_root: pathlib.Path | None, *, param: str = "dataset"
) -> dict | None:
    """``{"name", "repo", "revision"}`` from ``datasets.lock.json`` for a declared dataset; for a local
    dev/test corpus (no lock record), a digest of the corpus file listing: every file's name and size,
    plus the content digest of every file up to ``_CONTENT_DIGEST_MAX_BYTES``."""
    name = params.get(param)
    if not name and param != "dataset":
        return None  # an optional second dataset left unset reads nothing (never the whole data root)
    if name:
        from scripts.hf_jobs.datasets import locked

        try:
            rec = locked(str(name))
            ident = {"name": str(name), "repo": rec.get("repo"), "revision": rec["revision"]}
            if rec.get("snapshot"):  # the staged copy a job reads (HFU spec 14.7)
                ident["snapshot"] = rec["snapshot"]["revision"]
            return ident
        except KeyError:
            if os.environ.get("SILLY_KICKS_IN_HF_JOB"):  # in a job every dataset is recorded; never guess
                raise
    if data_root is None:
        return None
    root = pathlib.Path(data_root) / str(name) if name else pathlib.Path(data_root)
    rows = sorted(_listing_row(root, p) for p in root.rglob("*") if p.is_file())
    return {"name": str(name or "local"), "listing_sha256": _sha(_canon_json(rows))}


def make_context(
    pipeline: Pipeline,
    params: Mapping[str, Any],
    prov: Mapping[str, Any],
    *,
    store: Store,
    data_root,
    shared_store: Store | None = None,
) -> RunContext:
    pipeline.validate()
    code_id = str(prov.get("code_identity") or prov["commit"])
    others = sorted(
        {st.dataset_param for st in pipeline.stages if st.uses_dataset and st.dataset_param != "dataset"}
        | {p for st in pipeline.stages if st.uses_dataset for p in st.extra_datasets if p != "dataset"}
    )
    inputs, tokens = compute_tokens(
        pipeline,
        params,
        code_id,
        _dataset_identity(params, data_root),
        dataset_identities={name: _dataset_identity(params, data_root, param=name) for name in others},
        campaign_inputs=_declared_campaign_inputs(),
    )
    dirs = shared_stage_dirs(pipeline)
    if shared_store is not None and dirs:  # the shared stages read and write the campaign-wide store (refit spec 5.2)
        store = RoutingStore(store, shared_store, prefixes=dirs)
    return RunContext(pipeline, dict(params), dict(prov), store, data_root, inputs, tokens)


def _encode(result: Any) -> tuple[str, bytes, dict[str, bytes]]:
    if isinstance(result, FileSet):
        manifest = {"files": {n: _sha(b) for n, b in sorted(result.files.items())}}
        return ".fileset.json", _canon_json(manifest), dict(result.files)
    if hasattr(result, "to_parquet"):
        assert_storable(result)
        buf = io.BytesIO()
        result.to_parquet(buf, index=False)
        return ".parquet", buf.getvalue(), {}
    if result is None:
        import pandas as pd

        buf = io.BytesIO()
        pd.DataFrame().to_parquet(buf, index=False)
        return ".parquet", buf.getvalue(), {}
    # NOT `_canon_json`: a JSON result keeps its key order (deterministic code builds it in a deterministic
    # order), so a value read back equals the value written -- order included. Sorting here reordered every
    # downstream dict (a model's params, a metrics block) away from the legacy bytes.
    return ".json", (json.dumps(result, separators=(",", ":"), allow_nan=True) + "\n").encode("utf-8"), {}


def write_result(store: Store, base: str, result: Any) -> str:
    """Persist one result at ``base`` (+ suffix). Checksum sidecar FIRST, primary bytes LAST."""
    suffix, data, extra = _encode(result)
    for other in _RESULT_SUFFIXES:
        if other != suffix:
            store.delete(base + other)
    for name, payload in sorted(extra.items()):
        store.write_bytes(f"{base}.files/{name}", payload)
    digest = _sha(data)
    store.write_bytes(base + ".sha256", f"{digest}\n".encode("ascii"))
    store.write_bytes(base + suffix, data)
    return digest


def _present_suffix(names: Collection[str], stem: str) -> str | None:
    hits = [sfx for sfx in _RESULT_SUFFIXES if f"{stem}{sfx}" in names]
    return hits[0] if hits else None


def _load_verified(store: Store, base: str, suffix: str) -> tuple[bytes, dict[str, bytes]] | None:
    """THE INV-3 check: the payload, its ``.sha256`` and (for a FileSet) every member, each read ONCE and
    verified in memory. Returns ``(payload, members)``, or None when anything is absent or fails its hash."""
    data = store.read_bytes(base + suffix)
    side = store.read_bytes(base + ".sha256")
    if data is None or side is None or _sha(data) != side.decode("ascii").strip():
        return None
    members: dict[str, bytes] = {}
    if suffix == ".fileset.json":
        for name, want in json.loads(data)["files"].items():
            payload = store.read_bytes(f"{base}.files/{name}")
            if payload is None or _sha(payload) != want:
                return None
            members[name] = payload
    return data, members


def _verified(store: Store, base: str, suffix: str) -> bool:
    return _load_verified(store, base, suffix) is not None


def read_listed(store: Store, rel_dir: str, key: str, names: Collection[str]) -> Any:
    """The verified result of ``key`` in ``rel_dir``, or ``MISSING`` (absent or failing its checksum).

    ``names`` is the caller's ONE listing of ``rel_dir``: a reduce site lists its generation once and reads
    each file once (HFU spec §3). Never lists, never deletes; decodes from the bytes it verified."""
    suffix = _present_suffix(names, key)
    if suffix is None:
        return MISSING
    loaded = _load_verified(store, f"{rel_dir}/{key}", suffix)
    if loaded is None:
        return MISSING
    data, members = loaded
    if suffix == ".parquet":
        from scripts._parquet_bytes import frame_from_parquet_bytes

        return frame_from_parquet_bytes(data)  # from an Arrow-owned copy: a job may exit right after its last read
    if suffix == ".json":
        return json.loads(data)
    return FileSet(members)


def read_result(store: Store, base: str) -> Any:
    """The verified result at ``base``, or ``MISSING`` (absent or failing its checksum). One listing per
    call: a loop over unit keys lists once and calls `read_listed` instead (`done_results`)."""
    rel_dir, _, stem = base.rpartition("/")
    return read_listed(store, rel_dir, stem, store.names(rel_dir))


#: A joined key is a file stem: letters, digits, '_' and '-' only. No '.', so `<key>.json` (a result) can
#: never collide with another key's `<key>.counters.json` / `.ledger.json` / `.failed.json` sidecar.
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")


def sorted_units(ctx: RunContext, st: AnyStage) -> list[str]:
    keys = [join_key(k) for k in st.units(ctx)]
    bad = [k for k in keys if k.startswith("_")]
    if bad:
        raise ValueError(f"{st.name}: keys {bad[:3]} start with '_', which is reserved for stage files")
    odd = [k for k in keys if not _KEY_RE.match(k)]
    if odd:
        raise ValueError(f"{st.name}: keys {odd[:3]} contain characters outside [A-Za-z0-9_-]")
    if len(set(keys)) != len(keys):
        raise ValueError(f"{st.name}: units() is not injective")
    return sorted(keys)


def profile_sample(keys: Sequence[str], k: int | None) -> list[str]:
    """The K evenly spaced units a profile job runs (spec 5.5), single-sourced: the executor runs exactly
    these and a ``download`` job fetches exactly these (`datasets.fetch`)."""
    if not keys:
        return []
    k = max(1, min(int(k or 1), len(keys)))
    return sorted({keys[(i * len(keys)) // k] for i in range(k)})


def unit_states(
    ctx: RunContext, st: AnyStage, keys: Sequence[str], *, verify: bool, names: Collection[str] | None = None
) -> dict[str, str]:
    """``done`` | ``excluded`` | ``failed`` | ``pending`` per key. ``verify`` re-hashes every present
    result (the in-job resume check, INV-3); a failing one is deleted with a warning and is pending.
    Without ``verify`` (the controller's plan) presence of result + sidecar counts as done. ``names`` is
    the caller's listing of the generation; given, this lists nothing."""
    gen = ctx.generation(st.name)
    if names is None:
        names = ctx.store.names(gen)
    out: dict[str, str] = {}
    for k in keys:
        suffix = _present_suffix(names, k)
        if suffix is not None and f"{k}.sha256" in names:
            if not verify or _verified(ctx.store, f"{gen}/{k}", suffix):
                out[k] = "done"
                continue
            warnings.warn(f"checksum failure for {gen}/{k}{suffix}; deleting it and redoing the unit", stacklevel=2)
            for sfx in (suffix, ".sha256"):
                ctx.store.delete(f"{gen}/{k}{sfx}")
        if f"{k}.excluded.json" in names:
            out[k] = "excluded"
        elif f"{k}.failed.json" in names:
            out[k] = "failed"
        else:
            out[k] = "pending"
    return out


def _reset_peak_rss() -> bool:
    """Reset the kernel's peak-RSS high-water mark for this process (Linux ``clear_refs``)."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as fh:
            fh.write("5")
        return True
    except OSError:
        return False


def _peak_rss(reset_ok: bool) -> tuple[int | None, str]:
    """(bytes, scope): ``unit`` after a successful reset, else ``process`` (a monotone upper bound)."""
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024, ("unit" if reset_ok else "process")
    except OSError:
        pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # type: ignore[attr-defined]
        return int(ru * (1 if sys.platform == "darwin" else 1024)), "process"
    except (ImportError, AttributeError):
        return None, "unavailable"


def _previous_attempts(store: Store, base: str) -> int:
    """The unit's attempts so far: its ledger record, or its failure record when a kill came before any
    ledger write (a worker killed over its memory cap), whichever counts more."""
    counts = [0]
    for suffix in (".ledger.json", ".failed.json"):
        raw = store.read_bytes(base + suffix)
        if raw:
            counts.append(int(json.loads(raw).get("attempt", 0)))
    return max(counts)


def record_memory_failure(store: Store, gen: str, key: str, reason: str) -> int:
    """Record unit ``key`` as FAILED for memory (its worker was killed over its cap, so the unit could
    write nothing itself). The controller escalates such a unit to a job of its own with the whole box.
    Returns the attempt number recorded."""
    base = f"{gen}/{key}"
    attempt = _previous_attempts(store, base) + 1
    store.write_bytes(
        base + ".failed.json", _canon_json({"error": f"MemoryError: {reason}", "attempt": attempt, "memory": True})
    )
    return attempt


def deferred_memory_units(ctx: RunContext, st: AnyStage, keys: Sequence[str]) -> set[str]:
    """The ``keys`` whose last failure was the memory cap and that have failed fewer than
    `UNIT_ATTEMPTS` times: they wait for an ``--escalate`` job (Reviewer B CCHC-IMPL-12)."""
    gen = ctx.generation(st.name)
    out = set()
    for k, v in unit_states(ctx, st, keys, verify=False).items():
        if v != "failed":
            continue
        rec = _failure_record(ctx.store, gen, k)
        if rec.get("memory") and rec["attempt"] < UNIT_ATTEMPTS:
            out.add(k)
    return out


#: `pandas.api.types.infer_dtype` labels of an object column that MAY mix value types (an int-and-float mix,
#: ``mixed-integer-float``, stores as double). "mixed" also covers nested lists / arrays / dicts, which parquet
#: stores fine, so a candidate is confirmed by the conversion parquet itself runs.
_MIXED = frozenset({"mixed", "mixed-integer"})


def _mixes_types(s: Any) -> bool:
    """True for an object column parquet cannot store because its values mix types (e.g. int and str ids).
    Exact: a column `infer_dtype` flags is converted the way `to_parquet` converts it."""
    import pandas as pd

    if s.dtype != object or pd.api.types.infer_dtype(s, skipna=True) not in _MIXED:
        return False
    import pyarrow as pa

    try:
        pa.array(s, from_pandas=True)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
        return True
    return False


def storable_id_column(s: Any) -> Any:
    """An id column a parquet result can store. Unchanged when its values share one type; when they mix
    (gradientsports int ids with idsse / skillcorner str ids in one corpus), the canonical strings of
    `silly_kicks.id_compat.canonical_id_series` (missing stays missing) -- exactly what the legacy
    in-memory combines grouped on (``np.array(ids.tolist())`` and ``astype(str)`` both give ``'10502'``)."""
    if not _mixes_types(s):
        return s
    from silly_kicks.id_compat import canonical_id_series

    return canonical_id_series(s)


def assert_storable(frame: Any) -> None:
    """Refuse a stage result whose columns mix value types, BY NAME, before parquet fails with an opaque
    ``ArrowInvalid`` -- in the reduce, after every unit ran (real HF, Cycle 1)."""
    mixed = [str(c) for c in frame.columns if _mixes_types(frame[c])]
    if mixed:
        raise TypeError(
            f"stage result column(s) {mixed} mix value types (e.g. int and str ids from different providers), "
            "which parquet cannot store: combine unit frames with `_stages.combine_frames(ids=...)` naming the id "
            "columns, and fix any other column at its producer"
        )


def combine_frames(parts: Sequence[Any], *, ids: Sequence[str]) -> Any:
    """THE combine of unit frames into a stage output (ADR-128). Concatenated in the given order; every
    declared id column present is made storable (`storable_id_column`); any other column that mixes types
    refuses by name (`assert_storable`). A multi-provider corpus mixes int and str ids, so every reduce that
    concatenates unit frames goes through here. No part: an empty frame."""
    import pandas as pd

    if not parts:
        return pd.DataFrame()
    out = pd.concat(list(parts), ignore_index=True)
    for c in ids:
        if c in out.columns:
            out[c] = storable_id_column(out[c])
    assert_storable(out)
    return out


def _run_item(ctx: RunContext, st: ItemStage, key: str, ref: Any) -> tuple[str, str | None, str | None]:
    """Run ONE ItemStage unit through `for_each`: (outcome, error, traceback)."""
    from scripts._driver import for_each

    root = ctx.store.local_path(ctx.stage_dir(st.name))
    if root is None:
        raise RuntimeError("an ItemStage executes only on a local (or mounted) store")
    loader = st.load
    load = (lambda r: loader(r, ctx)) if loader is not None else None
    res = for_each(
        [ref],
        key=st.key,
        load=load,
        work=lambda item: st.work(item, ctx),
        counters=st.counters,
        shard_root=root,
        token_inputs=ctx.token_inputs[st.name],
        tag=st.name,
        label=st.name,
        max_consecutive_failures=2,  # one item per call: a failure is recorded, never an abort
    )
    if res.shard_dir.name != ctx.tokens[st.name]:
        raise RuntimeError(f"{st.name}: for_each generation {res.shard_dir.name} != stage token {ctx.tokens[st.name]}")
    if res.failures:
        return "failed", str(next(iter(res.failures.values()))), next(iter(res.tracebacks.values()), None)
    if res.exclusions:
        return "excluded", None, None
    return "done", None, None


#: The units this process runs now, by thread: (stage, key, `time.monotonic()` at its start). Set and cleared by
#: `run_unit` only; the job-liveness thread (`scripts.hf_jobs.liveness`) only reads it (HFU spec §11.2). Packed units
#: (refit spec 5.1) run on several threads at once.
_RUNNING_UNITS: dict[int, tuple[str, str, float]] = {}
_RUNNING_LOCK = threading.Lock()


def current_unit() -> tuple[str, str, float] | None:
    """The oldest unit this process runs now (stage, key, monotonic start), or None between units."""
    with _RUNNING_LOCK:
        return min(_RUNNING_UNITS.values(), key=lambda u: u[2], default=None)


def run_unit(
    ctx: RunContext,
    st: AnyStage,
    key: str,
    *,
    worker: str,
    pool: Any = None,
    ref: Any = None,
    packed: bool = False,
) -> str:
    """Run ONE unit, persist its result (or exclusion / failure) and its ledger record. Returns the outcome.

    ``packed`` (refit spec 5.1): other units run on other threads of this process at the same time, so the ledger's
    CPU time and peak RSS are the shared process's, and the unit does not reset the peak-RSS mark that the others
    read."""
    t0 = time.monotonic()
    me = threading.get_ident()
    with _RUNNING_LOCK:
        _RUNNING_UNITS[me] = (st.name, key, t0)
    # The unit's log trail (HFU spec 13.6): the driver's 2-timeout rule reads the start lines without an end line.
    print(f"[unit] {st.name}/{key} start", file=sys.stderr, flush=True)
    try:
        outcome = _run_unit(ctx, st, key, worker=worker, pool=pool, ref=ref, packed=packed)
    finally:
        with _RUNNING_LOCK:
            _RUNNING_UNITS.pop(me, None)
    print(f"[unit] {st.name}/{key} {outcome} in {time.monotonic() - t0:.1f} s", file=sys.stderr, flush=True)
    return outcome


def _run_unit(ctx: RunContext, st: AnyStage, key: str, *, worker: str, pool: Any, ref: Any, packed: bool) -> str:
    gen = ctx.generation(st.name)
    base = f"{gen}/{key}"
    attempt = _previous_attempts(ctx.store, base) + 1
    reset_ok = False if packed else _reset_peak_rss()
    cpu0 = os.times()  # this process only: an inner pool's children are not in it (`cpu_scope`)
    started = time.time_ns()
    outcome, error, tb = "done", None, None
    unit_ctx = dataclasses.replace(ctx, pool=pool)
    try:
        if isinstance(st, ItemStage):
            outcome, error, tb = _run_item(unit_ctx, st, key, ref)
        else:
            write_result(ctx.store, base, st.work(key, unit_ctx))
    except ItemExcluded as exc:
        from scripts._driver import write_exclusion

        local = ctx.store.local_path(gen)
        if local is None:
            raise
        local.mkdir(parents=True, exist_ok=True)
        write_exclusion(local, key, exc)
        outcome = "excluded"
    except MemoryError as exc:
        outcome, error, tb = "failed", "MemoryError: unit exceeded its memory cap", format_failure_traceback(exc)
    except Exception as exc:  # broad BY DESIGN: recorded per unit, never swallowed (the for_each rule)
        outcome, error, tb = "failed", f"{type(exc).__name__}: {exc}", format_failure_traceback(exc)
    finished = time.time_ns()
    cpu1 = os.times()
    if outcome == "failed":
        failure = {"error": error, "attempt": attempt}
        if tb is not None:  # WHERE it failed (HFU spec §4.3): additive; `error` keeps its exact format
            failure["traceback"] = tb
        ctx.store.write_bytes(base + ".failed.json", _canon_json(failure))
    else:
        ctx.store.delete(base + ".failed.json")
    peak, scope = _peak_rss(reset_ok)
    if packed:
        scope = "process_shared"
    record = {
        "stage": st.name,
        "key": key,
        "outcome": outcome,
        "error": error,
        "worker": worker,
        "attempt": attempt,
        "job_label": os.environ.get("SILLY_KICKS_JOB_LABEL"),
        "started_ns": started,
        "finished_ns": finished,
        "wall_s": (finished - started) / 1e9,
        # HFU launch top-up spec §5: the CPU time of the unit's process beside its wall time.
        "cpu_user_s": float(cpu1.user - cpu0.user),
        "cpu_sys_s": float(cpu1.system - cpu0.system),
        "cpu_scope": "process_shared" if packed else "process",
        "peak_rss_bytes": peak,
        "rss_scope": scope,
        "inner_workers": getattr(pool, "workers", None),
        "inner_completion": list(getattr(pool, "drain_log", lambda: [])()),
        # refit spec 8 b: each inner task's run time, in completion order (the fold times of the packing)
        "inner_seconds": [[k, round(s, 3)] for k, s in getattr(pool, "drain_seconds", lambda: [])()],
    }
    ctx.store.write_bytes(base + ".ledger.json", _canon_json(record))
    return outcome


def output_present(ctx: RunContext, name: str, *, verify: bool) -> bool:
    gen = ctx.generation(name)
    suffix = _present_suffix(ctx.store.names(gen), _OUTPUT)
    if suffix is None:
        return False
    return (not verify) or _verified(ctx.store, f"{gen}/{_OUTPUT}", suffix)


def exceeds_tolerance(max_failures: int | None, n_failed: int) -> bool:
    """THE failed-unit tolerance rule (``None`` = unlimited). A REDUCE-time rule only (HFU spec §4.1): a run
    job records a unit failure and goes on; the reduce, the reduce trigger and the driver refuse over it."""
    return max_failures is not None and n_failed > max_failures


def reduce_stage(ctx: RunContext, name: str) -> None:
    """Write the stage output from every unit result, in ``reduce_order``. Idempotent and atomic, so
    two jobs that both see a complete stage may both reduce: they write identical bytes."""
    t0 = time.monotonic()
    st = ctx.pipeline.stage(name)
    keys = sorted_units(ctx, st)
    gen = ctx.generation(name)
    names = ctx.store.names(gen)  # the ONE listing of this reduce (HFU spec §3): every read below uses it
    states = unit_states(ctx, st, keys, verify=False, names=names)
    pending = [k for k, v in states.items() if v == "pending"]
    failed = [k for k, v in states.items() if v == "failed"]
    if pending:
        raise StageIncompleteError(f"{ctx.pipeline.name}/{name}: {len(pending)} unit(s) pending, e.g. {pending[:3]}")
    if exceeds_tolerance(st.max_failures, len(failed)):
        raise StageIncompleteError(
            f"{ctx.pipeline.name}/{name}: {len(failed)} unit(s) failed (tolerance {st.max_failures}): {failed[:5]}"
        )
    done = sorted((k for k, v in states.items() if v == "done"), key=st.reduce_order or (lambda k: k))
    # INV-3 before anything is written: each done unit is read and verified ONCE; a unit failing its
    # checksum is deleted (it reruns) and the reduce refuses, as the in-job resume check does.
    results = _read_all(ctx.store, gen, done, names, name)
    bad = [k for k, v in results.items() if v is MISSING]
    if bad:
        for k in bad:
            suffix = _present_suffix(names, k)
            warnings.warn(f"checksum failure for {gen}/{k}{suffix}; deleting it and redoing the unit", stacklevel=2)
            for sfx in (suffix, ".sha256"):
                ctx.store.delete(f"{gen}/{k}{sfx}")
        raise StageIncompleteError(f"{ctx.pipeline.name}/{name}: {len(bad)} unit(s) pending, e.g. {bad[:3]}")
    excluded = {}
    for k in keys:
        if states[k] == "excluded":
            raw = ctx.store.read_bytes(f"{gen}/{k}.excluded.json")
            excluded[k] = json.loads(raw)["reason"] if raw else "unknown"
    summary = {
        "stage": name,
        "token": ctx.tokens[name],
        "n_units": len(keys),
        "n_done": len(done),
        "n_excluded": len(excluded),
        "n_failed": len(failed),
        "failed_keys": failed,
        "excluded": excluded,
    }
    ctx.store.write_bytes(f"{gen}/_summary.json", _canon_json(summary))
    # The job's own record of WHAT it read (dataset name/repo/revision, params, upstream tokens): `adopt`
    # checks the recorded dataset revision against the pin (ADR-128 spec 5.7 step 4). Never a unit key.
    ctx.store.write_bytes(f"{gen}/_inputs.json", _canon_json(ctx.token_inputs[name]))
    output = st.reduce(results, ctx) if st.reduce is not None else summary
    write_result(ctx.store, f"{gen}/{_OUTPUT}", output)
    print(f"[reduce] {name} done in {time.monotonic() - t0:.1f} s", file=sys.stderr, flush=True)  # HFU spec 14.8


def done_results(ctx: RunContext, stage: str) -> dict[str, Any]:
    """The done units' verified results of ``stage``, in sorted key order, from ONE listing of its
    generation (HFU spec §3): the read for a unit work that loops over another stage's unit keys.
    A value is ``MISSING`` when its unit fails its checksum (as `read_result` gives)."""
    st = ctx.pipeline.stage(stage)
    gen = ctx.generation(stage)
    names = ctx.store.names(gen)
    states = unit_states(ctx, st, sorted_units(ctx, st), verify=False, names=names)
    return _read_all(ctx.store, gen, [k for k, v in states.items() if v == "done"], names, stage)


def _read_all(store: Store, gen: str, keys: Sequence[str], names: Collection[str], stage: str) -> dict[str, Any]:
    """``read_listed`` of every key, over threads, kept in the CALLER's order (``done_results``: sorted;
    ``reduce_stage``: the stage's ``reduce_order``). A long read reports its progress (HFU spec 15.5, 16.3)."""
    import concurrent.futures

    t0 = last = time.monotonic()
    out: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=_READ_THREADS) as pool:
        for i, value in enumerate(pool.map(lambda k: read_listed(store, gen, k, names), keys), start=1):
            out[keys[i - 1]] = value
            now = time.monotonic()
            if now - last >= _READ_PROGRESS_S or (i == len(keys) and len(keys) >= 100):
                print(f"[read] {stage} results {i}/{len(keys)} in {now - t0:.1f} s", file=sys.stderr, flush=True)
                last = now
    return out


def ordered_values(results: Mapping[str, Any]) -> list:
    """Values in sorted-key order -- the ONLY way an inner combination may iterate pool results."""
    return [results[k] for k in sorted(results)]


def materialize_fileset(ctx: RunContext, stage: str, key: str, dest: pathlib.Path) -> pathlib.Path:
    """Copy a verified FileSet (unit ``key``, or the stage output when ``key == "_output"``) to local
    ``dest`` -- e.g. so a worker can memory-map a persisted design matrix. Returns ``dest``.

    With ``FILESET_CACHE_ENV`` set (the executor sets it for its workers), the FileSet is read from the store ONCE
    per job: the first process materializes it into the job-local cache under a file lock, and every other process
    copies that cache (HFU spec 13.3, F2)."""
    rel = f"{ctx.generation(stage)}/{key}"
    cache_root = os.environ.get(FILESET_CACHE_ENV)
    if cache_root:
        import shutil

        src = _cached_fileset(ctx.store, rel, f"{stage}/{key}", pathlib.Path(cache_root))
        shutil.copytree(src, dest, dirs_exist_ok=True)
        return pathlib.Path(dest)
    _write_fileset_files(_read_fileset(ctx.store, rel, f"{stage}/{key}"), pathlib.Path(dest))
    return pathlib.Path(dest)


def _read_fileset(store: Store, rel: str, label: str) -> FileSet:
    res = read_result(store, rel)
    if not isinstance(res, FileSet):
        raise TypeError(f"{label} is not a FileSet result")
    return res


def _write_fileset_files(res: FileSet, dest: pathlib.Path) -> None:
    for name, data in res.files.items():
        p = dest / pathlib.PurePosixPath(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def _cached_fileset(store: Store, rel: str, label: str, cache_root: pathlib.Path) -> pathlib.Path:
    """The job-local copy of FileSet ``rel`` (the generation token is in ``rel``, so a new generation is a new
    entry). One process reads it from the store under an OS file lock (released when its holder dies), writes it to
    ``<entry>.part-<pid>`` and renames that into place, so no reader sees a partial set; a dead holder's part is
    removed by the next holder."""
    import shutil

    from filelock import FileLock

    entry = cache_root / pathlib.PurePosixPath(rel)
    entry.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(entry) + ".lock"):
        if entry.is_dir():
            return entry
        for stale in entry.parent.glob(entry.name + ".part-*"):
            shutil.rmtree(stale, ignore_errors=True)
        part = entry.parent / f"{entry.name}.part-{os.getpid()}"
        _write_fileset_files(_read_fileset(store, rel, label), part)
        os.replace(part, entry)
    return entry


def item_counters(ctx: RunContext, stage: str) -> tuple[dict, int]:
    """An ItemStage's ADR-052 counters merged in sorted key order (the `_driver._merge_counters` rule),
    and the number of done units whose sidecar is missing (`n_counters_unrecorded`)."""
    from scripts._driver import _merge_counters

    st = ctx.pipeline.stage(stage)
    gen = ctx.generation(stage)
    totals: dict = {}
    missing = 0
    for key, state in unit_states(ctx, st, sorted_units(ctx, st), verify=False).items():
        if state != "done":
            continue
        raw = ctx.store.read_bytes(f"{gen}/{key}.counters.json")
        if raw is None:
            missing += 1
            continue
        _merge_counters(totals, json.loads(raw), key)
    return totals, missing


def _history_key(token_inputs: Mapping) -> str:
    """Decision P14 (the plan JSON's per-stage ``history_key``): costs are keyed by WHAT a stage computes,
    never by the commit or the upstream tokens."""
    keep = {k: token_inputs.get(k) for k in ("pipeline", "stage", "params", "declared", "dataset")}
    return _sha(json.dumps(keep, sort_keys=True).encode("utf-8"))[:16]


def failed_units(ctx: RunContext, stage: str) -> dict[str, str]:
    """``{key: error}`` of the units of a REDUCED ``stage`` that failed, in sorted key order: what a downstream
    unit records when the stage's tolerance (``max_failures``) let it reduce with failures."""
    gen = ctx.generation(stage)
    return {
        k: str(_failure_record(ctx.store, gen, k).get("error", "")) for k in sorted(ctx.summary(stage)["failed_keys"])
    }


def _failure_record(store: Store, gen: str, key: str) -> dict:
    raw = store.read_bytes(f"{gen}/{key}.failed.json")
    rec = dict(json.loads(raw)) if raw else {}
    rec["attempt"] = int(rec.get("attempt", 1))
    return rec


def _fileset_members_present(store: Store, gen: str, stem: str) -> bool:
    """True when every member that the ``<stem>.fileset.json`` marker names is LISTED under ``<stem>.files/``.

    The controller's presence rule for a `FileSet` result (HFU fit-units spec C4). Over the org storage limit the
    bucket mount accepted writes locally, the small marker landed and the large members were lost: the result
    then read as done, and a downstream unit failed on it. A marker that is absent, unreadable or not valid JSON
    (a part upload) counts as lost. A listing check only: no member is read, and a member that is present and
    corrupt is NOT found here (the in-job verified read finds it)."""
    raw = store.read_bytes(f"{gen}/{stem}.fileset.json")
    if raw is None:
        return False
    try:
        members = list(json.loads(raw)["files"])
    except (ValueError, KeyError, TypeError):
        return False
    listed: dict[str, set[str]] = {}
    for member in members:
        sub, _, base = str(member).rpartition("/")
        rel = f"{gen}/{stem}.files" + (f"/{sub}" if sub else "")
        if rel not in listed:
            listed[rel] = set(store.names(rel))
        if base not in listed[rel]:
            return False
    return True


#: Units of one ``inner_parallel`` stage that a job runs at once on its one pool (refit spec 5.1): 2 until
#: the cost record measures the stage's packing.
DEFAULT_PACKING = 2


def plan(ctx: RunContext) -> dict:
    """The JSON the launcher reads (spec 5.1): per stage token, unit counts, done/pending, readiness.

    A `FileSet` result (a unit result or the stage output) counts as present only with every member listed
    (`_fileset_members_present`): a unit that lost its members is ``pending`` and named in ``lost_units``; an
    output that lost its members sets ``lost_output``; either makes the stage not ``reduced``, and ``ready``
    follows the same rule for each needed stage. This is the CONTROLLER's rule: `unit_states` and
    `output_present`, which in-job code uses, are unchanged (a writer's own mount always shows its files)."""
    stages = []
    reduced_by_name: dict[str, bool] = {}
    for st in ctx.pipeline.stages:
        gen = ctx.generation(st.name)
        names = ctx.store.names(gen)
        lost_output = _present_suffix(names, _OUTPUT) == ".fileset.json" and not _fileset_members_present(
            ctx.store, gen, _OUTPUT
        )
        rec: dict[str, Any] = {
            "name": st.name,
            "needs": list(st.needs),
            "token": ctx.tokens[st.name],
            "generation": gen,
            "inner_parallel": st.inner_parallel,
            "inner_width": getattr(st, "inner_width", 1),
            "packing": DEFAULT_PACKING if st.inner_parallel else 1,
            "shared": bool(getattr(st, "shared", False)),
            "timeout_s": getattr(st, "timeout_s", None),
            "history_key": _history_key(ctx.token_inputs[st.name]),
            "item_stage": isinstance(st, ItemStage),
            "ready": all(reduced_by_name[n] for n in st.needs),
            "reduced": output_present(ctx, st.name, verify=False) and not lost_output,
            # FileSet results whose members are not all listed (HFU fit-units spec C4)
            "lost_units": [],
            "lost_output": lost_output,
            "n_units": None,
            "done": 0,
            "excluded": 0,
            "failed": 0,
            "pending": None,
            "units": None,
            "pending_units": None,
            "failed_units": None,
            "memory_units": None,
            # the stage's declared failure tolerance (None = unlimited): spent failures within it reduce
            "max_failures": st.max_failures,
        }
        try:
            keys = sorted_units(ctx, st)
        except UpstreamNotReducedError:
            keys = None
        if keys is not None:
            states = unit_states(ctx, st, keys, verify=False, names=names)
            lost = sorted(
                k
                for k, v in states.items()
                if v == "done"
                and _present_suffix(names, k) == ".fileset.json"
                and not _fileset_members_present(ctx.store, gen, k)
            )
            for k in lost:
                states[k] = "pending"  # the driver reruns it, as any pending unit
            rec["lost_units"] = lost
            rec["reduced"] = rec["reduced"] and not lost
            failed = {k: _failure_record(ctx.store, gen, k) for k in keys if states[k] == "failed"}
            rec.update(
                n_units=len(keys),
                done=sum(v == "done" for v in states.values()),
                excluded=sum(v == "excluded" for v in states.values()),
                failed=sum(v == "failed" for v in states.values()),
                pending=sum(v == "pending" for v in states.values()),
                units=keys,
                # the controller schedules THESE (canonical order), never the first `pending` of `units`
                pending_units=[k for k in keys if states[k] == "pending"],
                # {key: recorded attempts}: the controller retries a failed unit below its attempt limit
                failed_units={k: rec.get("attempt", 1) for k, rec in failed.items()},
                # failed units whose LAST failure was the memory cap: escalated to a job of their own
                memory_units=[k for k, rec in failed.items() if rec.get("memory")],
            )
        reduced_by_name[st.name] = bool(rec["reduced"])
        stages.append(rec)
    return {
        "pipeline": ctx.pipeline.name,
        "module": ctx.pipeline.module,
        "output": ctx.pipeline.output,
        "params": {k: (str(v) if isinstance(v, pathlib.PurePath) else v) for k, v in ctx.params.items()},
        "code_identity": ctx.prov.get("code_identity"),
        "stages": stages,
    }


def export_output(ctx: RunContext, dest: pathlib.Path) -> None:
    """Write the pipeline output (a FileSet) into ``dest`` (``--run-all --out``)."""
    if ctx.pipeline.output is None:
        raise ValueError(f"{ctx.pipeline.name} declares no output stage")
    out = ctx.upstream(ctx.pipeline.output)
    if not isinstance(out, FileSet):
        raise TypeError(f"{ctx.pipeline.name}: output stage must return a FileSet, got {type(out).__name__}")
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in out.files.items():
        (dest / name).parent.mkdir(parents=True, exist_ok=True)  # a nested FileSet name ("corpus/X.npy")
        _write_bytes_atomically(dest / name, data)


def _jsonable(params: Mapping[str, Any]) -> dict:
    return {k: (str(v) if isinstance(v, pathlib.PurePath) else v) for k, v in params.items()}


def context_to_json(ctx: RunContext) -> str:
    own = ctx.store.own if isinstance(ctx.store, RoutingStore) else ctx.store
    root = own.local_path("")
    shared_root = ctx.store.shared.local_path("") if isinstance(ctx.store, RoutingStore) else None
    if root is None or (isinstance(ctx.store, RoutingStore) and shared_root is None):
        raise ValueError("only a local store can be handed to workers")
    return json.dumps(
        {
            "module": ctx.pipeline.module,
            "params": _jsonable(ctx.params),
            "prov": ctx.prov,
            "store_root": str(root),
            "shared_store_root": None if shared_root is None else str(shared_root),
            "data_root": None if ctx.data_root is None else str(ctx.data_root),
            "token_inputs": ctx.token_inputs,
            "tokens": ctx.tokens,
        },
        sort_keys=True,
    )


def context_from_json(text: str) -> RunContext:
    d = json.loads(text)
    pipeline = importlib.import_module(d["module"]).PIPELINE
    params = dict(d["params"])
    for p in pipeline.params:  # restore declared types (argparse already converted them once)
        if params.get(p.name) is not None and p.type is pathlib.Path:
            params[p.name] = pathlib.Path(params[p.name])
    data_root = None if d["data_root"] is None else pathlib.Path(d["data_root"])
    store: Store = LocalStore(pathlib.Path(d["store_root"]))
    if d.get("shared_store_root"):
        store = RoutingStore(
            store, LocalStore(pathlib.Path(d["shared_store_root"])), prefixes=shared_stage_dirs(pipeline)
        )
    return RunContext(
        pipeline,
        params,
        d["prov"],
        store,
        data_root,
        d["token_inputs"],
        d["tokens"],
    )


def build_parser(pipeline: Pipeline) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=f"python -m {pipeline.module}",
        description=f"{pipeline.name}: ADR-128 stage-contract pipeline ({', '.join(s.name for s in pipeline.stages)}).",
    )
    for p in pipeline.params:
        if p.flag:
            ap.add_argument(p.cli, dest=p.name, action="store_true", help=p.help)
        else:
            ap.add_argument(
                p.cli, dest=p.name, type=p.type, default=p.default, required=p.required, choices=p.choices, help=p.help
            )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="print the plan JSON (stages, tokens, unit counts) and exit")
    mode.add_argument("--stages", help="comma-separated stages to run in order; only the first may be sharded")
    mode.add_argument("--run-all", action="store_true", help="run the whole DAG locally (the serial parity reference)")
    ap.add_argument(
        "--store", required=True, help="store root: a directory, or hf://buckets/<ns>/<b>/<prefix> (--plan only)"
    )
    ap.add_argument("--data-root", type=pathlib.Path, default=None, help="where the dataset is mounted or unpacked")
    ap.add_argument(
        "--shared-store",
        default=None,
        help="the campaign-wide store of the shared stages (refit spec 5.2): a directory or hf://",
    )
    ap.add_argument("--shard", default="0/1", help="I/N: this job's disjoint slice of the first stage's units")
    ap.add_argument(
        "--shard-keys",
        type=pathlib.Path,
        default=None,
        help="JSON list of unit keys: this job runs exactly these units of its ONE stage (planner LPT part)",
    )
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--escalate",
        action="store_true",
        help="also run units deferred by a memory failure (the controller's W=1, whole-box escalation job)",
    )
    ap.add_argument("--inner-workers", type=int, default=1, help="pool size for an inner_parallel stage")
    ap.add_argument("--packing", type=int, default=1, help="units of an inner_parallel stage run at once on one pool")
    ap.add_argument("--cap-bytes", type=int, default=None, help="per-worker memory cap (planner)")
    ap.add_argument("--peak-rss-bytes", type=int, default=None, help="per-unit peak RSS hint for worker sizing")
    ap.add_argument(
        "--profile", type=int, default=None, help="profile mode: run K evenly spaced units at W=1 then W=max"
    )
    ap.add_argument("--out", type=pathlib.Path, default=None, help="--run-all only: write the output FileSet here")
    ap.add_argument(
        "--allow-dirty", action="store_true", help="permit a dirty tree (dev only; recorded, never laundered)"
    )
    ap.add_argument(
        "--calibration-source",
        default=None,
        help="a measurement job (refit spec 8 b): the mounted calibration dataset; the calibration runs before and "
        "after the stages and its record is written to the store's _calibration/ folder",
    )
    ap.add_argument(
        "--candidate-source",
        default=None,
        help="a candidate launch (refit spec 8 h): the mounted candidates/<commit 1>/ folder of the cycle's bucket",
    )
    ap.add_argument("--candidate-commit", default=None, help="a candidate launch: commit 1")
    ap.add_argument("--candidate-manifest", default=None, help="a candidate launch: the launch's manifest sha256")
    return ap


def _parse_shard(text: str) -> tuple[int, int]:
    i, _, n = text.partition("/")
    shard = (int(i), int(n))
    if shard[1] < 1 or not (0 <= shard[0] < shard[1]):
        raise ValueError(f"--shard must be I/N with 0 <= I < N, got {text!r}")
    return shard


def main(pipeline: Pipeline, argv: Sequence[str] | None = None) -> int:
    """The uniform CLI every migrated trainer and driver exposes (spec 5.1)."""
    from scripts.hf_jobs.liveness import start_job_watch

    start_job_watch("main")  # in an HF job only (HFU spec §11): first, so a hang in any later step shows
    args = build_parser(pipeline).parse_args(argv)
    if args.plan:
        arm_plan_deadline()  # a plan read past the driver's deadline leaves its stack (HFU spec 13.4)
    params = {p.name: getattr(args, p.name) for p in pipeline.params}
    from scripts._provenance import code_identity, env_provenance, git_provenance, require_clean_tree

    git = git_provenance()
    if not args.plan:
        require_clean_tree(git, allow_dirty=args.allow_dirty)
    prov = {**git, "env": env_provenance(), "code_identity": code_identity(git)}
    if args.candidate_source is not None:  # every record checked against the launch's manifest before any read
        from scripts.hf_jobs.candidates import LocalStore, job_check

        if not (args.candidate_commit and args.candidate_manifest):
            raise SystemExit("--candidate-source needs --candidate-commit and --candidate-manifest")
        # the mounted folder is candidates/<commit>/ itself: the store root is two levels up
        root = pathlib.Path(args.candidate_source).parent.parent
        prov.update(job_check(LocalStore(root), args.candidate_commit, manifest_sha256=args.candidate_manifest))

    def context() -> RunContext:
        shared = open_store(args.shared_store) if args.shared_store else None
        return make_context(
            pipeline, params, prov, store=open_store(args.store), data_root=args.data_root, shared_store=shared
        )

    if args.plan:
        from scripts.hf_jobs.hub_client import plan_requests_line

        try:
            print(json.dumps(plan(context()), sort_keys=True))
        finally:  # also when the read fails (a 429): the driver counts the requests that this process sent
            line = plan_requests_line()  # a bucket store only: the driver adds the count to its step line
            if line is not None:
                print(line, file=sys.stderr, flush=True)
        return 0

    def run_job() -> int:
        ctx = context()
        from scripts._resources import RefusalError
        from scripts.hf_jobs.executor import ExecutorConfig, LocalExecutor, StageFailedError

        ex = LocalExecutor(
            ExecutorConfig(
                workers=args.workers,
                inner_workers=args.inner_workers,
                packing=args.packing,
                cap_bytes=args.cap_bytes,
                peak_rss_bytes=args.peak_rss_bytes,
                profile_units=args.profile,
                escalate=args.escalate,
            )
        )
        from scripts import _write_confirm

        reports: list[Any] = []
        t0 = time.monotonic()
        rc: int | None = None
        try:
            if args.run_all:
                for st in pipeline.stages:
                    reports.append(ex.run_stage(ctx, st.name, shard=(0, 1)))
                    ex.require_reduced(ctx, st.name)
                if args.out is not None:
                    export_output(ctx, args.out)
                _write_confirm.confirm_job_writes()  # this process's own writes (HFU spec §12)
                rc = 0
                return 0
            names = [n for n in args.stages.split(",") if n]
            shard = _parse_shard(args.shard)
            if len(names) > 1 and shard[1] != 1:
                raise SystemExit(
                    "--stages with more than one stage requires --shard 0/1 (only a single stage fans out)"
                )
            keys = None
            if args.shard_keys is not None:
                if len(names) != 1 or shard != (0, 1):
                    raise SystemExit("--shard-keys runs exactly ONE stage and excludes --shard (it IS the job's slice)")
                keys = json.loads(args.shard_keys.read_text(encoding="utf-8"))
            for i, name in enumerate(names):
                reports.append(
                    ex.run_stage(ctx, name, shard=shard if i == 0 else (0, 1), keys=keys if i == 0 else None)
                )
                ex.try_reduce(ctx, name)
            _write_confirm.confirm_job_writes()  # this process's own writes (HFU spec §12)
            rc = 0
            return 0
        except RefusalError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            rc = 2
            return 2
        except (StageFailedError, StageIncompleteError) as exc:
            print(f"STAGE FAILED: {exc}", file=sys.stderr)
            partial = getattr(exc, "report", None)
            if partial is not None:  # the stopped stage's counts
                reports.append(partial)
            rc = 3
            return 3
        finally:
            _print_job_summary(reports, rc, time.monotonic() - t0)

    if args.calibration_source is None:
        return run_job()
    return _run_calibrated(run_job, args)


def _run_calibrated(run_job: Callable[[], int], args: argparse.Namespace) -> int:
    """A measurement job (refit spec 8 b): the calibration work before and after ``run_job`` (`executor.run_measured`),
    then the record of both readings at ``_calibration/<job label>.json`` in the store, one file per job."""
    import os
    import tempfile

    from scripts import _write_confirm
    from scripts.hf_jobs import calibrate
    from scripts.hf_jobs.executor import run_measured

    if not args.stages:
        raise SystemExit("--calibration-source measures a --stages job")
    work = pathlib.Path(tempfile.gettempdir()) / "calibration"
    source = pathlib.Path(args.calibration_source)
    names = [n for n in args.stages.split(",") if n]
    label = os.environ.get("SILLY_KICKS_JOB_LABEL") or f"{'-'.join(names)}.{args.shard.replace('/', 'of')}"
    store = open_store(args.store)

    def write(record: dict) -> None:
        store.write_bytes(f"_calibration/{label}.json", json.dumps(record, sort_keys=True).encode("utf-8"))
        _write_confirm.confirm_job_writes()

    def started(reading: Any) -> None:  # a job cancelled during its stages keeps this record (the HPO, spec 8 b)
        write({"start": dataclasses.asdict(reading), "stages": names, "label": label, "verdict": "started"})

    rc, record = run_measured(
        run_job, calibrate=lambda: calibrate.run_calibration(work, source_root=source), on_start=started
    )
    write({**record, "stages": names, "label": label})
    return rc


def _print_job_summary(reports: Sequence[Any], rc: int | None, secs: float) -> None:
    """One `[job]` line at every exit of a run (HFU spec 13.6); `exit error` when an exception escapes."""
    done = sum(r.n_done for r in reports)
    units = sum(r.n_mine for r in reports)
    failed = sum(r.n_failed for r in reports)
    code = "error" if rc is None else str(rc)
    print(f"[job] {done}/{units} done, {failed} failed, exit {code}, {secs:.0f} s", file=sys.stderr, flush=True)
