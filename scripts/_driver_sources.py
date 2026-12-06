"""The NEUTRAL loader port for stage-contract drivers and trainers (ADR-052 D14, ADR-128 spec 5.8 item 4).

A pipeline that runs on HF reads STAGED NEUTRAL datasets through a data path (INV-5, ADR-123 Amendment B):
it never reaches the pining client and never carries a public/private concept. This module is that data
path: cheap per-unit references (``StagedRef``) over the two staged layouts, plus the two neutral helpers
the open-data adapter shares with the pining adapter (``LoadedMatch``, ``resolve_cache_dir``).

The three adapters of the port are: pining (``scripts._loader_pining.pining_source``, owner, DGX only),
staged-neutral (this module, HF), and StatsBomb open data (``scripts._sb_open_data.open_data_source``,
public). The I1 import-closure gate (``tests/scripts/hf_jobs/test_visibility_blind_gate.py``) asserts that
no module a campaign launches reaches a visibility symbol; this module imports neither ``_loader_pining``
nor ``_corpus``.

Unit references read the staging lock (``scripts/hf_jobs/datasets.lock.json``) when the dataset is
recorded there (an HF job, where the dataset may be mounted lazily), else the local tree (a dev or toy
corpus). Dot-directories are never units (the ``hf download`` ``.cache/`` crash of 4.138.0).
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import pandas as pd

#: The one raw-artifact cache env var, in the repo's ``SILLY_KICKS_*`` convention (spec §4.1).
CORPUS_CACHE_ENV = "SILLY_KICKS_CORPUS_CACHE_DIR"

#: The campaign artifacts a job may read (refit 4.144.0): a JSON list of
#: ``{"run_key", "path", "sha256", "root"}``, written by the launcher from the job's ``[[jobs.campaign_inputs]]``
#: (``root`` is where the source campaign's bucket is mounted read-only).
CAMPAIGN_INPUTS_ENV = "SILLY_KICKS_CAMPAIGN_INPUTS"


class ArtifactIntegrityError(RuntimeError):
    """A campaign artifact whose bytes do not have its declared sha256."""


class UndeclaredCampaignArtifactError(PermissionError):
    """A campaign artifact the job did not declare (run key, path and sha256)."""


def resolve_cache_dir(cache_dir: str | Path | None) -> Path | None:
    """The raw-artifact cache root: the ARGUMENT, else ``$SILLY_KICKS_CORPUS_CACHE_DIR``, else ``None``.

    ``None`` is today's behaviour -- a temp dir per match, nothing persisted. Pining artifacts live
    under ``<root>/<provider>/<match_id>/``, the layout ``cache_dir`` always had, so an existing cache
    directory works unchanged when pointed at. A blank env value reads as unset: it is a typo, and
    treating it as the working directory would scatter artifact trees wherever a driver ran.
    """
    if cache_dir is not None:
        return Path(cache_dir)
    env = os.environ.get(CORPUS_CACHE_ENV, "").strip()
    return Path(env) if env else None


class LoadedMatch(NamedTuple):
    """One loaded match. ``frames`` is ``None`` iff ``events_only`` (pining); an empty DataFrame for
    open data. ``visible_area`` is the SB360 per-action polygon table (statsbomb full loads only), and
    ``report`` is the SkillCorner ``TrackingConversionReport`` on a full load (it carries the S1 rates
    Task 0 records), else ``None`` (interp 2)."""

    provider: str
    match_id: str
    actions: pd.DataFrame
    frames: pd.DataFrame | None
    home_team_id: object
    visible_area: pd.DataFrame | None
    report: object | None


@dataclasses.dataclass(frozen=True)
class StagedRef:
    """A cheap reference to ONE unit of a staged neutral dataset (ADR-123 Amendment B, ADR-128).

    ``files`` are the dataset-relative paths the unit reads, so a job fetches only its own units
    (resume-before-download, spec 5.3 item 3). ``source_provider`` comes from the staging lock (HF) or
    from the shard's first row group (a local dev/toy tree)."""

    provider: str
    game: str
    stem: str
    source_provider: str
    files: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str]:
        return (self.provider, self.game)


def dataset_dir(data_root, dataset: str | None) -> Path:
    root = Path(data_root)
    return root / dataset if dataset else root


#: Dataset-level files every unit of a staged dataset may read (an ItemStage's declared files are its
#: unit refs' ``files`` plus these; `datasets.stage_files`).
DATASET_METADATA: tuple[str, ...] = ("home_teams.json",)


# ---- reads (ADR-128, the dataset read gate) ---------------------------------------------------------
# Every read of a staged-dataset file goes through these: ONE whole-file sequential read under the job's
# read gate (`scripts._dataset_reads`), parsed from memory. Never pyarrow directly on a mounted path: on
# real HF that pattern stalled for minutes per file and failed with EIO at 8 workers. The read-audit gate
# (`tests/scripts/test_dataset_read_audit.py`) runs every pipeline and refuses a direct read.


def declared_campaign_inputs() -> list[dict]:
    """The job's declared campaign artifacts (`CAMPAIGN_INPUTS_ENV`); none outside a job that declares some."""
    raw = os.environ.get(CAMPAIGN_INPUTS_ENV)
    return list(json.loads(raw)) if raw else []


def read_campaign_artifact(run_key: str, rel_path: str, *, sha256: str) -> Path:
    """A declared artifact of a finished campaign: read whole under the dataset read gate from the source
    campaign's bucket mount, its sha256 checked, and copied to a local file whose path is returned (a model loader
    then reads the local copy). Raises `UndeclaredCampaignArtifactError` before any read when the job did not
    declare exactly this (run key, path, sha256), and `ArtifactIntegrityError` when the bytes differ."""
    match = [
        d for d in declared_campaign_inputs() if (d["run_key"], d["path"], d["sha256"]) == (run_key, rel_path, sha256)
    ]
    if not match:
        raise UndeclaredCampaignArtifactError(
            f"campaign artifact {run_key}/{rel_path} (sha256 {sha256}) is not declared by this job's "
            "[[jobs.campaign_inputs]]"
        )
    return _campaign_copy(match[0]["root"], run_key, rel_path, sha256)


def _campaign_copy(root: str, run_key: str, rel_path: str, sha256: str) -> Path:
    """Read ``<root>/<run_key>/<rel_path>`` whole under the read gate, check its sha256 and return a local copy.

    Every worker of a job, and every unit that asks again, gets ONE local path, so the copy is never written in
    place: a copy that already holds the artifact's bytes stays as it is, and a new one is written beside its place
    and moved in (`os.replace`: a reader sees the old whole file or the new whole file, never a part of one)."""
    import hashlib
    import tempfile
    import uuid

    from scripts._dataset_reads import read_bytes

    data = read_bytes(Path(root) / run_key / rel_path)
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise ArtifactIntegrityError(f"campaign artifact {run_key}/{rel_path}: sha256 {got} != the declared {sha256}")
    local = Path(tempfile.gettempdir()) / "campaign_inputs" / run_key / rel_path
    if _holds(local, data):
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    beside = local.with_name(f".{local.name}.{uuid.uuid4().hex}.tmp")
    beside.write_bytes(data)
    try:
        os.replace(beside, local)
    except PermissionError:  # Windows: another worker has its own copy of the same artifact open at this instant
        beside.unlink(missing_ok=True)
        if not _holds(local, data):
            raise
    return local


def _holds(path: Path, data: bytes) -> bool:
    """True when ``path`` is a readable file with exactly ``data``."""
    try:
        return path.read_bytes() == data
    except OSError:
        return False


def declared_run_files(names: Sequence[str], *, producer: str) -> dict[str, Path]:
    """Local copies of the job's declared campaign inputs when they are EXACTLY the files ``names`` of ONE
    ``producer`` run (one run key, one folder): ``{name: local path}``, each read whole with its sha256 checked.
    Any other declaration is refused: a table without its manifest is unprovenanced, and two files of two runs do
    not describe one upstream."""
    from pathlib import PurePosixPath

    declared = declared_campaign_inputs()
    by_name = {PurePosixPath(d["path"]).name: d for d in declared}
    one_run = len({(d["run_key"], str(PurePosixPath(d["path"]).parent)) for d in declared}) == 1
    if len(declared) != len(names) or set(by_name) != set(names) or not one_run:
        raise ValueError(
            f"the job must declare exactly {len(names)} campaign inputs, the {' and '.join(names)} of ONE "
            f"{producer} run; it declares {[(d['run_key'], d['path']) for d in declared]}"
        )
    return {
        n: read_campaign_artifact(by_name[n]["run_key"], by_name[n]["path"], sha256=by_name[n]["sha256"]) for n in names
    }


def read_indexed_campaign_artifact(index: Mapping[str, str], rel_path: str, *, sha256: str) -> Path:
    """An artifact that a DECLARED campaign artifact names (a frames file that a declared dump index lists): read
    from the SAME run of the SAME bucket as ``index`` (one of the job's declarations), whole under the read gate,
    with the sha256 the index gives, and copied to a local file. The trust runs from the campaign file (which pins
    the index's sha256) through the index to each file. Refuses an ``index`` the job did not declare, and a path
    that leaves the run."""
    from pathlib import PurePosixPath

    triple = (index.get("run_key"), index.get("path"), index.get("sha256"))
    match = [d for d in declared_campaign_inputs() if (d["run_key"], d["path"], d["sha256"]) == triple]
    if not match:
        raise UndeclaredCampaignArtifactError(
            f"campaign artifact {triple[0]}/{triple[1]} is not declared by this job's [[jobs.campaign_inputs]]"
        )
    parts = PurePosixPath(rel_path).parts
    if not parts or PurePosixPath(rel_path).is_absolute() or ".." in parts or "\\" in rel_path:
        raise UndeclaredCampaignArtifactError(f"{rel_path!r} leaves the run {triple[0]} of its index")
    return _campaign_copy(match[0]["root"], str(triple[0]), rel_path, sha256)


def read_dataset_parquet(path: str | os.PathLike) -> pd.DataFrame:
    """A staged parquet file as a DataFrame: read whole under the read gate, parsed from memory on the calling
    thread (`_parquet_bytes`)."""
    from scripts._dataset_reads import read_bytes
    from scripts._parquet_bytes import frame_from_parquet_bytes

    return frame_from_parquet_bytes(read_bytes(path))


def read_dataset_json(path: str | os.PathLike):
    """A staged JSON file (e.g. ``home_teams.json``), read whole under the read gate."""
    from scripts._dataset_reads import read_bytes

    return json.loads(read_bytes(path))


def read_dataset_bytes(path: str | os.PathLike) -> bytes:
    """A staged raw file (a provider's XML, JSON or CSV in ``raw_provider``), read whole under the read gate."""
    from scripts._dataset_reads import read_bytes

    return read_bytes(path)


def local_dataset_copy(path: str | os.PathLike) -> Path:
    """A local copy of a staged file for a parser that takes a PATH (the DFL XML parsers): the file is read whole
    under the read gate and written under the temp dir with the same name; the mounted file is never opened again."""
    import hashlib
    import tempfile

    from scripts._dataset_reads import read_bytes

    src = Path(path)
    data = read_bytes(src)
    local = (
        Path(tempfile.gettempdir()) / "dataset_copies" / hashlib.sha256(str(src).encode()).hexdigest()[:16] / src.name
    )
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(data)
    return local


def read_dataset_table(path: str | os.PathLike, columns: Sequence[str] | None = None):
    """A staged parquet file as an arrow Table (nested columns kept, e.g. the SkillCorner ``ball_data`` struct):
    read whole under the read gate, decoded from an Arrow-owned copy in memory (`_parquet_bytes`), ``columns`` only."""
    from scripts._dataset_reads import read_bytes
    from scripts._parquet_bytes import table_from_parquet_bytes

    return table_from_parquet_bytes(read_bytes(path), columns)


def read_dataset_schema(path: str | os.PathLike):
    """A staged parquet file's arrow schema: a footer read under the read gate (no data pages)."""
    import pyarrow.parquet as pq

    from scripts._dataset_reads import read_slot

    with read_slot():
        return pq.read_schema(path)


def _lock_units(dataset: str | None) -> dict | None:
    if not dataset:
        return None
    try:
        from scripts.hf_jobs.datasets import locked

        return locked(dataset)
    except KeyError:
        if os.environ.get("SILLY_KICKS_IN_HF_JOB"):  # in-job: an unrecorded dataset is a hard error
            raise
        return None


def _first_provider(path: Path) -> str:
    import pyarrow.parquet as pq

    from scripts._dataset_reads import read_slot

    with read_slot():
        pf = pq.ParquetFile(path)
        if "source_provider" not in pf.schema_arrow.names or pf.num_row_groups == 0:
            return "unknown"
        col = pf.read_row_group(0, columns=["source_provider"])["source_provider"]
    return str(col[0].as_py()) if len(col) else "unknown"


def staged_flat_refs(data_root, dataset: str | None) -> list[StagedRef]:
    """Units of a ``flat_tc3`` dataset: ``shards/<gen>/<provider>__<game>.parquet`` + ``_actions/``."""
    rec = _lock_units(dataset)
    if rec is not None:
        gen = rec["generation"]
        units = [(u["stem"], u["source_provider"]) for u in rec["units"]]
    else:
        root = dataset_dir(data_root, dataset)
        gens = sorted(p.name for p in (root / "shards").iterdir() if p.is_dir() and not p.name.startswith("."))
        if len(gens) != 1:
            raise ValueError(f"{root}: expected ONE shards/<generation>/ directory, found {gens}")
        gen = gens[0]
        units = [(p.stem, _first_provider(p)) for p in sorted((root / "shards" / gen).glob("*.parquet"))]
    refs = []
    for stem, src in sorted(units):
        provider, _, game = stem.partition("__")
        files = (f"shards/{gen}/{stem}.parquet", f"_actions/{stem}.parquet")
        refs.append(StagedRef(provider, game, stem, src, files))
    return refs


_REPORTS: dict[str, dict] = {}


def _reports(root: Path) -> dict:
    """``{stem: row}`` of a tracking corpus's ``reports.parquet`` (read once per process; none when absent)."""
    key = str(root)
    if key not in _REPORTS:
        p = root / "reports.parquet"
        rows = read_dataset_parquet(p).to_dict("records") if p.is_file() else []
        _REPORTS[key] = {r["stem"]: r for r in rows}
    return _REPORTS[key]


def cap_frames(frames, tracking_limit: int | None):
    """The first ``tracking_limit`` frames of a match (frame_id order): the staged form of the pining loader's
    per-match frame cap (dev-smoke only; None = the full match). The loader capped the raw tracking before its
    kinematics; a staged frame already carries them, so the cap selects frames and recomputes nothing."""
    import numpy as np

    if tracking_limit is None:
        return frames
    keep = np.sort(frames["frame_id"].unique())[:tracking_limit]
    return frames[frames["frame_id"].isin(keep)]


def encode_visible_area(area):
    """The SB360 visible-area table as parquet stores it: each ``polygon`` (the loader's ``(n_vertices, 2)`` float64
    array, which parquet cannot hold) as a list of ``[x, y]`` pairs. `decode_visible_area` restores it."""
    import numpy as np

    out = area.copy()
    out["polygon"] = [np.asarray(p, dtype=np.float64).tolist() for p in area["polygon"]]
    return out


def decode_visible_area(area):
    """The staged visible-area table as the loader gives it: each ``polygon`` back to a ``(n_vertices, 2)`` float64
    array (parquet reads a list of pairs as nested object arrays)."""
    import numpy as np

    out = area.copy()
    out["polygon"] = [np.array([list(v) for v in p], dtype=np.float64).reshape(-1, 2) for p in area["polygon"]]
    return out


def staged_reports(data_root, dataset: str | None) -> dict:
    """``{stem: row}`` of a tracking corpus's ``reports.parquet``: the SkillCorner conversion report of each match
    whose tracking loaded (its S1 off-pitch rates included); `_tracking_reports.report_from_row` rebuilds one."""
    return dict(_reports(dataset_dir(data_root, dataset)))


def staged_exclusions(data_root, dataset: str | None) -> dict:
    """``{stem: {"reason", "details"}}``: the matches the tracking load EXCLUDED when the corpus was staged (the S1
    geometry gate, with its rates), from the corpus's ``exclusions.json`` (`stage_tracking_corpus --assemble`), read
    whole under the read gate. A corpus without the table refuses: "no exclusions" is a recorded fact, never a guess."""
    p = dataset_dir(data_root, dataset) / "exclusions.json"
    if not p.is_file():
        raise FileNotFoundError(f"{p}: the staged tracking corpus has no exclusion table (stage it with --assemble)")
    return read_dataset_json(p)


def _has_visible_area(data_root, dataset: str | None) -> bool:
    """Whether each unit of a staged match dataset has a visible-area table (``_visible_area/<stem>.parquet``, the
    SB360 corpus): the lock record's ``visible_area`` in a job (no file is read to enumerate), else the local tree."""
    rec = _lock_units(dataset)
    if rec is not None:
        return bool(rec.get("visible_area"))
    return (dataset_dir(data_root, dataset) / "_visible_area").is_dir()


def staged_match_meta(data_root, dataset: str | None, stem: str) -> dict[str, str] | None:
    """The match date and the two team names a staged tracking unit's ``_home/<stem>.json`` carries
    (``match_date``, ``home_team_name``, ``away_team_name``; `stage_tracking_corpus`), read whole under the read gate;
    ``None`` when the staging recorded none."""
    rec = read_dataset_json(dataset_dir(data_root, dataset) / "_home" / f"{stem}.json")
    meta = {k: rec[k] for k in ("match_date", "home_team_name", "away_team_name") if k in rec}
    return meta or None


def staged_load(
    data_root, dataset: str | None, ref: StagedRef, *, events_only: bool = False, tracking_limit: int | None = None
) -> LoadedMatch:
    """The `LoadedMatch` of one unit of a staged match dataset (see `staged_source`); every file read whole under the
    read gate. ``tracking_limit`` caps the frames (`cap_frames`)."""
    from scripts._tracking_reports import report_from_row

    root = dataset_dir(data_root, dataset)
    home_file = root / "_home" / f"{ref.stem}.json"
    if not home_file.is_file():
        raise FileNotFoundError(f"{home_file}: the staged unit has no home-team record")
    home = read_dataset_json(home_file)["home_team_id"]
    if events_only:
        return LoadedMatch(ref.provider, ref.game, read_dataset_parquet(root / ref.files[0]), None, home, None, None)
    frames = cap_frames(read_dataset_parquet(root / ref.files[0]), tracking_limit)
    actions = read_dataset_parquet(root / ref.files[1])
    area = None
    area_name = f"_visible_area/{ref.stem}.parquet"
    if area_name in ref.files:  # only a DECLARED file is read: a job fetches the files its refs declare
        if not (root / area_name).is_file():
            raise FileNotFoundError(f"{root / area_name}: the staged unit has no visible-area record")
        area = decode_visible_area(read_dataset_parquet(root / area_name))
    row = _reports(root).get(ref.stem)
    return LoadedMatch(ref.provider, ref.game, actions, frames, home, area, report_from_row(row) if row else None)


def select_matches(
    keys: Sequence[tuple[str, str]],
    *,
    providers: Sequence[str] | None = None,
    match_ids: Mapping[str, Sequence[str]] | None = None,
    max_per_provider: int | None = None,
) -> list[int]:
    """The positions of ``keys`` (each staged unit's ``(provider, game)``, in stem order) that a selection keeps: the
    ``providers``, the ``match_ids`` per provider, then the first ``max_per_provider`` per provider. One rule for the
    job (`staged_source`) and for the launcher's corpus label (`arm_policy.corpus_label`; owner ruling 74)."""
    kept = list(range(len(keys)))
    if providers is not None:
        wanted = set(providers)
        kept = [i for i in kept if keys[i][0] in wanted]
    if match_ids is not None:
        kept = [i for i in kept if keys[i][1] in {str(m) for m in match_ids.get(keys[i][0], ())}]
    if max_per_provider is not None:
        seen: dict[str, int] = {}
        capped = []
        for i in kept:
            provider = keys[i][0]
            if seen.get(provider, 0) < max_per_provider:
                capped.append(i)
                seen[provider] = seen.get(provider, 0) + 1
        kept = capped
    return kept


def staged_source(
    data_root,
    dataset: str | None,
    *,
    providers: Sequence[str] | None = None,
    match_ids: Mapping[str, Sequence[str]] | None = None,
    max_per_provider: int | None = None,
    events_only: bool = False,
):
    """``(refs, load)`` of a staged match dataset: the moved driver's replacement for its pining source (refit
    4.144.0). ``refs`` are the staged units, filtered as `list_match_refs` filters (``providers``,
    ``match_ids`` per provider, the first ``max_per_provider`` per provider in stem order); ``load(ref)`` is the
    `LoadedMatch` of that unit, every file read whole under the read gate. A tracking corpus (``tracking_corpus``)
    gives frames, actions, home team and the SkillCorner report (``reports.parquet``); an SB360 corpus adds the
    visible area (``_visible_area/<stem>.parquet``, declared in each ref's ``files`` so that a job fetches it; a
    unit without it refuses); an events corpus (``events_only``; the shard IS the actions) gives no frames. Every
    unit's home team is ``_home/<stem>.json``; a unit without it refuses."""
    refs = staged_flat_refs(data_root, dataset)
    keep = select_matches(
        [(r.provider, r.game) for r in refs],
        providers=providers,
        match_ids=match_ids,
        max_per_provider=max_per_provider,
    )
    refs = [refs[i] for i in keep]

    area = not events_only and _has_visible_area(data_root, dataset)

    def files(r: StagedRef) -> tuple[str, ...]:
        main = (r.files[0],) if events_only else r.files[:2]
        side = (f"_visible_area/{r.stem}.parquet",) if area else ()
        return (*main, *side, f"_home/{r.stem}.json")

    refs = [dataclasses.replace(r, files=files(r)) for r in refs]
    return refs, lambda ref: staged_load(data_root, dataset, ref, events_only=events_only)


def staged_raw_refs(
    data_root, dataset: str | None, *, provider: str | None = None, roles: Sequence[str] | None = None
) -> list[StagedRef]:
    """Units of a ``raw_files`` dataset (the ``raw_provider`` raw files): one ref per match, its ``files`` the
    match's raw files ``<provider>/<match>/<file>`` -- from the lock's units, or from the local tree's file table
    (``shards/<gen>/<provider>__<match>.parquet``, column ``file``) -- so a stray file is never read. ``provider``
    keeps one provider's matches; ``roles`` keeps only the file of each of those build roles
    (`_raw_build.raw_role_files`), so a job fetches only what its stage reads."""
    rec = _lock_units(dataset)
    units: list[tuple[str, str, tuple[str, ...]]] = []
    if rec is not None:
        units = [(u["stem"], u["source_provider"], tuple(u["files"])) for u in rec["units"]]
    else:
        from scripts._corpus_identity import converter_of

        root = dataset_dir(data_root, dataset)
        shard_root = root / "shards"
        gens = (
            sorted(p.name for p in shard_root.iterdir() if p.is_dir() and not p.name.startswith("."))
            if (shard_root.is_dir())
            else []
        )
        if len(gens) != 1:
            raise ValueError(f"{root}: expected ONE shards/<generation>/ directory, found {gens}")
        for p in sorted((shard_root / gens[0]).glob("*.parquet")):
            names = tuple(sorted(str(f) for f in read_dataset_parquet(p)["file"]))
            units.append((p.stem, converter_of(p.stem.split("__", 1)[0]), names))
    refs = []
    for stem, src, names in sorted(units):
        prov, _, game = stem.partition("__")
        if provider is not None and prov != provider:
            continue
        if roles is not None:
            from scripts._raw_build import raw_role_files

            names = tuple(raw_role_files(prov, names, roles).values())
        refs.append(StagedRef(prov, game, stem, src, tuple(f"{prov}/{game}/{n}" for n in names)))
    return refs


def raw_build_paths(data_root, dataset: str | None, ref: StagedRef, *, roles: Sequence[str]) -> dict[str, Path]:
    """``{role: local path}`` of a raw unit's files for the loader's builders (`scripts._raw_build`), which take
    PATHS: each file is read whole under the read gate and copied (`local_dataset_copy`); the staged file is never
    opened again. Every one of ``roles`` must have a file."""
    from scripts._raw_build import raw_role_files

    chosen = raw_role_files(ref.provider, [f.rsplit("/", 1)[1] for f in ref.files], roles)
    missing = [r for r in roles if r not in chosen]
    if missing:
        raise FileNotFoundError(f"{ref.stem}: no staged raw file for role(s) {missing}")
    root = dataset_dir(data_root, dataset)
    return {role: local_dataset_copy(root / ref.provider / ref.game / name) for role, name in chosen.items()}


def staged_pergame_refs(data_root, dataset: str | None) -> list[StagedRef]:
    """Units of a ``pergame`` dataset: ``<game>/frames.parquet`` (+ ``actions.parquet``/``shots.parquet``).
    Dot-directories are never units (the ``hf download`` ``.cache/`` crash of 4.138.0)."""
    rec = _lock_units(dataset)
    if rec is not None:
        units = [(u["stem"], u["source_provider"]) for u in rec["units"]]
    else:
        root = dataset_dir(data_root, dataset)
        units = [
            (p.name, _first_provider(p / "frames.parquet"))
            for p in sorted(root.iterdir())
            if p.is_dir() and not p.name.startswith(".") and (p / "frames.parquet").is_file()
        ]
    return [
        StagedRef(src, stem, stem, src, (f"{stem}/frames.parquet", f"{stem}/actions.parquet", f"{stem}/shots.parquet"))
        for stem, src in sorted(units)
        if not stem.startswith(".")
    ]


def home_teams(data_root, dataset: str | None) -> dict:
    p = dataset_dir(data_root, dataset) / "home_teams.json"
    return read_dataset_json(p) if p.is_file() else {}
