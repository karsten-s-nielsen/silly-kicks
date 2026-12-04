"""Launch ADR-128 stage-contract jobs on HF Jobs through the typed `huggingface_hub` API.

One image (digest-pinned, decision P1), one flavor (`cpu-upgrade`, INV-4), one in-job environment built
with `uv sync --frozen` from the committed `uv.lock` (INV-6), and an exact-commit checkout verified with
`git rev-parse` (the clone commit is the campaign commit; preflight proved it is pushed and green). Each
job carries labels (`campaign`, `run_key`, `job`, `variant`, `stage`, `shard`, `commit`) so the stateless
controller rebuilds state from `list_jobs(labels=...)`. Storage: the run's bucket prefix is mounted
read-write at /scratch (the store; persists across `attempts`, so a retry resumes); each staged dataset is
mounted read-only at /data/<name> at its pinned revision (or fetched per shard, `access = "download"`);
a mount's reads are bounded by the job-wide dataset read gate (`read_concurrency`, `scripts._dataset_reads`).
The `hf` CLI stays a human tool; nothing here shells out to it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shlex
from collections.abc import Mapping, Sequence
from typing import Any, Final

from scripts._dataset_reads import READ_CAP_ENV
from scripts._thread_pin import DETERMINISTIC_VARS
from scripts.hf_jobs.liveness import DEADLINE_ENV

FLAVOR: Final = "cpu-upgrade"
#: The python of the job image's environment (docker/jobs.Dockerfile): the locked job set, installed at build time.
JOB_PYTHON: Final = "/opt/venv/bin/python"
REPO_URL = "https://github.com/karsten-s-nielsen/silly-kicks"
BUCKET_MOUNT = "/scratch"  # the read-write bucket is mounted here inside every job
#: Where each source bucket of a job's campaign inputs is mounted read-only (refit 4.144.0).
CAMPAIGN_INPUTS_ROOT = "/campaign_inputs"
DATA_MOUNT: Final = "/data"
#: Where a measurement job mounts the calibration dataset (refit spec 8 b; `scripts/hf_jobs/calibration.toml`).
CALIBRATION_MOUNT: Final = "/calibration"
TERMINAL = frozenset({"COMPLETED", "CANCELED", "ERROR", "DELETED"})
#: HFU spec 15.2: the three known per-match converter warnings, raised for the open-data loader, are hidden in a
#: job (case-insensitive message prefix, exact module). Every other warning still prints; local runs are unchanged.
JOB_WARNING_FILTER: Final = ",".join(
    f"ignore:{prefix}:UserWarning:scripts._sb_open_data"
    for prefix in ("Inferred xy_fidelity_version", "Inferred shot_fidelity_version", "StatsBomb")
)
#: HF Jobs rejects a label value (the job `name` is the `name` label) longer than this, or outside this
#: alphabet. Real-HF 400s on the Cycle 1 launches (2026-10-19): `Too big: expected string to have <=100
#: characters at labels.name`, then `Invalid string: must match pattern /^[a-zA-Z0-9_-]*$/ at labels.name`.
LABEL_MAX: Final = 100
LABEL_PATTERN: Final = re.compile(r"[a-zA-Z0-9_-]*")


@dataclasses.dataclass(frozen=True)
class DatasetMount:
    name: str
    repo: str
    revision: str
    access: str  # "mount" | "download" | "open" (StatsBomb open data, fetched per unit, revision-pinned)
    #: A mount's most concurrent whole-file reads per job (`datasets.toml`; the dataset read gate,
    #: `scripts._dataset_reads`). Required for a mount, refused for any other access.
    read_concurrency: int | None = None
    #: An open dataset's staged snapshot (HFU spec 14.7): mounted at ``path``, the job's open-data cache.
    snapshot_repo: str | None = None
    snapshot_revision: str | None = None

    def __post_init__(self) -> None:
        if self.mounted:
            if not isinstance(self.read_concurrency, int) or self.read_concurrency < 1:
                raise ValueError(f"{self.name}: a mounted dataset needs read_concurrency >= 1")
        elif self.read_concurrency is not None:
            raise ValueError(f"{self.name}: read_concurrency applies to a mount only (access={self.access!r})")

    @property
    def mounted(self) -> bool:
        """The job CSI-mounts it: a ``mount`` dataset, or an open dataset's staged snapshot."""
        return self.access == "mount" or self.snapshot_revision is not None

    @property
    def path(self) -> str:
        return f"{DATA_MOUNT}/{self.name}"


@dataclasses.dataclass(frozen=True)
class JobSpec:
    campaign: str
    run_key: str
    job: str
    variant: str
    stages: tuple[str, ...]
    shard: tuple[int, int]
    module: str
    args: tuple[str, ...]
    commit: str
    bucket: str
    workers: int
    inner_workers: int
    cap_bytes: int | None
    peak_rss_bytes: int | None
    timeout_s: int
    attempts: int
    datasets: tuple[DatasetMount, ...]
    extras: tuple[str, ...]
    profile: int | None = None
    shard_keys_path: str | None = None
    #: Units of an inner_parallel stage the job runs at once on its one pool (refit spec 5.1); 1 for any other stage.
    packing: int = 1
    #: The campaign-wide store key of the shared stages (refit spec 5.2), mounted beside the run key's store.
    shared_key: str = ""
    #: The job image by digest (``scripts.hf_jobs.image.job_image_for``, refit spec 5.7); ``launch`` refuses a tag.
    image: str = ""
    extra_env: Mapping[str, str] | None = None
    escalate: bool = False
    #: The finished campaigns' artifacts the job reads (`campaign.CampaignInput`): each source bucket is
    #: mounted read-only and the declarations reach the job in `CAMPAIGN_INPUTS_ENV`.
    campaign_inputs: tuple[Any, ...] = ()
    #: The tag of a keyed job (`keys_tag` of its keys): in its keys file name, its job name, the `tag` label and
    #: the in-job label, so two jobs of one stage that run at once never share them (HFU launch top-up spec §3.4).
    #: Empty for an unkeyed (`download`) job.
    tag: str = ""
    #: A measurement job (refit spec 8 b): it mounts the pinned calibration dataset at `CALIBRATION_MOUNT` and runs the
    #: calibration at its start and its end (`--calibration-source`).
    calibration: bool = False
    #: A candidate launch (refit spec 8 h): ``(commit 1, manifest sha256)``; the job checks the manifest and each record
    #: in ``candidates/<commit 1>/`` of the mounted bucket before it reads them, and records the sha256.
    candidate: tuple[str, str] | None = None


def keys_file_bytes(keys: Sequence[str]) -> bytes:
    """The bytes of a keyed job's keys file (`--shard-keys`): its sorted keys as JSON."""
    return json.dumps(sorted(keys)).encode("utf-8")


def keys_tag(keys: Sequence[str]) -> str:
    """The tag of a keyed job: the first 12 hex characters of the sha256 of its keys file. Two jobs of one stage
    that can run at once hold different keys, so their tags differ (HFU launch top-up spec §3.4)."""
    return hashlib.sha256(keys_file_bytes(keys)).hexdigest()[:12]


def shard_text(labels: Mapping[str, str]) -> str:
    """``<index>of<count>``, plus ``-<tag>`` for a tagged job (a job of a driver before the tag has none)."""
    tag = labels.get("tag")
    return f"{labels['shard']}-{tag}" if tag else labels["shard"]


def label_of(labels: Mapping[str, str]) -> str:
    """The in-job label (`SILLY_KICKS_JOB_LABEL`, stamped on every unit ledger record) rebuilt from a job's
    HF labels; the ledger joins unit records to their job by it."""
    return f"{labels['job']}.{labels['variant']}.{labels['stage']}.{shard_text(labels)}"


def _label(spec: JobSpec) -> str:
    return label_of(labels_for(spec))


def labels_for(spec: JobSpec) -> dict[str, str]:
    """The job labels; a value over the HF limit refuses here, before any job is launched."""
    labels = {
        "campaign": spec.campaign,
        "run_key": spec.run_key,
        "job": spec.job,
        "variant": spec.variant,
        "stage": "-".join(spec.stages),
        "shard": f"{spec.shard[0]}of{spec.shard[1]}",
        "commit": spec.commit,
    }
    if spec.tag:
        labels["tag"] = spec.tag
    _check_label_values(labels)
    return labels


def _check_label_values(labels: Mapping[str, str]) -> None:
    long = {k: len(v) for k, v in labels.items() if len(v) > LABEL_MAX}
    if long:
        raise ValueError(f"HF job label value(s) over {LABEL_MAX} characters: {long}")
    bad = {k: v for k, v in labels.items() if not LABEL_PATTERN.fullmatch(v)}
    if bad:
        raise ValueError(f"HF job label value(s) outside the pattern {LABEL_PATTERN.pattern}: {bad}")


def job_name(spec: JobSpec) -> str:
    """The explicit job name (`run_job(name=)`). Without one, HF derives a name from the command, and the
    launcher's bash command is far over the 100-character limit. The parts join with `--` (HF allows only
    `[a-zA-Z0-9_-]`). Readable when it fits; otherwise a readable prefix plus a digest of the full name, so
    two jobs never share a truncated name."""
    shard = f"{spec.shard[0]}of{spec.shard[1]}" + (f"-{spec.tag}" if spec.tag else "")
    full = "--".join((spec.run_key, spec.variant, "-".join(spec.stages), shard))
    if len(full) > LABEL_MAX:
        digest = hashlib.sha256(full.encode("utf-8")).hexdigest()[:16]
        full = f"{full[: LABEL_MAX - len(digest) - 1]}-{digest}"
    _check_label_values({"name": full})
    return full


def campaign_input_root(bucket: str) -> str:
    """The read-only mount of one source bucket of a job's campaign inputs."""
    return f"{CAMPAIGN_INPUTS_ROOT}/{bucket.replace('/', '__')}"


def campaign_inputs_env(inputs: Sequence[Any]) -> dict[str, str]:
    """``{CAMPAIGN_INPUTS_ENV: <JSON>}`` for a job's declared campaign inputs; ``{}`` for none. The job's
    `read_campaign_artifact` and its stage tokens read it; the controller's ``--plan`` gets the same."""
    import json as _json

    from scripts._driver_sources import CAMPAIGN_INPUTS_ENV

    if not inputs:
        return {}
    decl = [
        {"run_key": c.run_key, "path": c.path, "sha256": c.sha256, "root": campaign_input_root(c.bucket)}
        for c in inputs
    ]
    return {CAMPAIGN_INPUTS_ENV: _json.dumps(decl, sort_keys=True)}


def job_env(spec: JobSpec) -> dict[str, str]:
    from scripts._provenance import IMAGE_ENV, RUN_KEY_ENV

    env = dict(DETERMINISTIC_VARS)
    env.update(
        {
            IMAGE_ENV: spec.image,
            RUN_KEY_ENV: spec.run_key,
            "SILLY_KICKS_JOB_LABEL": _label(spec),
            "SILLY_KICKS_IN_HF_JOB": "1",  # in-job: an unrecorded dataset is an error, never a local guess
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "PYTHONWARNINGS": JOB_WARNING_FILTER,
        }
    )
    for d in spec.datasets:
        if d.access == "open":
            env["SILLY_KICKS_OPEN_DATA_REVISION"] = d.revision
            if d.snapshot_revision is not None:  # the read-only snapshot is the open-data cache (HFU spec 14.7)
                env["SILLY_KICKS_CORPUS_CACHE_DIR"] = d.path
    caps = [d.read_concurrency for d in spec.datasets if d.mounted and d.read_concurrency]
    if caps:  # ONE job-wide gate over every mount: the smallest declared cap (`scripts._dataset_reads`)
        env[READ_CAP_ENV] = str(min(caps))
    env.update(campaign_inputs_env(spec.campaign_inputs))
    env.update(spec.extra_env or {})
    return env


def _run_argv(spec: JobSpec) -> list[str]:
    argv = [
        JOB_PYTHON,
        "-m",
        spec.module,
        *spec.args,
        "--store",
        f"{BUCKET_MOUNT}/{spec.run_key}",
        "--data-root",
        DATA_MOUNT,
    ]
    argv += ["--stages", ",".join(spec.stages)]
    if not spec.shard_keys_path:  # an LPT part names its keys; `--shard` labels it only (Task 5)
        argv += ["--shard", f"{spec.shard[0]}/{spec.shard[1]}"]
    argv += ["--workers", str(spec.workers), "--inner-workers", str(spec.inner_workers)]
    argv += ["--packing", str(spec.packing)]
    if spec.shared_key:
        argv += ["--shared-store", f"{BUCKET_MOUNT}/{spec.shared_key}"]
    if spec.cap_bytes:
        argv += ["--cap-bytes", str(spec.cap_bytes)]
    if spec.peak_rss_bytes:
        argv += ["--peak-rss-bytes", str(spec.peak_rss_bytes)]
    if spec.profile:
        argv += ["--profile", str(spec.profile)]
    if spec.escalate:  # the memory escalation job also runs units deferred by a memory failure
        argv += ["--escalate"]
    if spec.shard_keys_path:
        argv += ["--shard-keys", spec.shard_keys_path]
    if spec.calibration:
        argv += ["--calibration-source", CALIBRATION_MOUNT]
    if spec.candidate is not None:
        commit, sha = spec.candidate
        argv += ["--candidate-source", f"{BUCKET_MOUNT}/candidates/{commit}", "--candidate-commit", commit]
        argv += ["--candidate-manifest", sha]
    return argv


def job_command(spec: JobSpec) -> list[str]:
    """The job's script: check out the exact commit and run it from ``PYTHONPATH`` with the image's environment.
    Nothing is installed at job start (refit spec 5.7): the image holds the locked job set, so an extra is refused."""
    q = shlex.quote
    if spec.extras:
        raise ValueError(f"the job image holds the locked job set; the extra(s) {list(spec.extras)} need a new image")
    lines = [
        "set -euo pipefail",
        # The job deadline, taken before git; every in-job process inherits it (HFU spec §11.4).
        f"export {DEADLINE_ENV}=$(( $(date +%s) + {int(spec.timeout_s)} ))",
        "git init -q /work",
        "cd /work",
        f"git remote add origin {q(REPO_URL)}",
        f"git fetch -q --depth 1 origin {spec.commit}",
        "git checkout -q --detach FETCH_HEAD",
        f'test "$(git rev-parse HEAD)" = "{spec.commit}"',
        "export PYTHONPATH=/work",
    ]
    run = _run_argv(spec)
    for d in spec.datasets:
        if d.access == "download":
            fetch = [
                JOB_PYTHON,
                "-m",
                "scripts.hf_jobs.datasets",
                "fetch",
                d.name,
                "--dest",
                d.path,
                "--module",
                spec.module,
                "--stages",
                ",".join(spec.stages),
                "--shard",
                f"{spec.shard[0]}/{spec.shard[1]}",
                *(["--profile", str(spec.profile)] if spec.profile else []),
                "--store",
                f"{BUCKET_MOUNT}/{spec.run_key}",
                "--data-root",
                DATA_MOUNT,
                "--",
                *spec.args,
            ]
            lines.append(" ".join(q(a) for a in fetch))
    lines.append(" ".join(q(a) for a in run))
    return ["bash", "-c", "\n".join(lines)]


def volumes_for(spec: JobSpec) -> list[Any]:
    from huggingface_hub import Volume

    vols = [Volume(type="bucket", source=spec.bucket, mount_path=BUCKET_MOUNT, read_only=False)]
    for d in spec.datasets:
        if d.access == "mount":
            vols.append(Volume(type="dataset", source=d.repo, mount_path=d.path, revision=d.revision, read_only=True))
        elif d.snapshot_revision is not None:
            vols.append(
                Volume(
                    type="dataset",
                    source=d.snapshot_repo,
                    mount_path=d.path,
                    revision=d.snapshot_revision,
                    read_only=True,
                )
            )
    for bucket in sorted({c.bucket for c in spec.campaign_inputs}):  # each source bucket, read-only
        vols.append(Volume(type="bucket", source=bucket, mount_path=campaign_input_root(bucket), read_only=True))
    if spec.calibration:  # the pinned revision of the reference run's dataset, not a declared dataset
        from scripts.hf_jobs.calibrate import load_pin

        pin = load_pin()
        vols.append(
            Volume(
                type="dataset", source=pin.dataset, mount_path=CALIBRATION_MOUNT, revision=pin.revision, read_only=True
            )
        )
    return vols


def launch(spec: JobSpec, *, api: Any, token: str) -> str:
    """Start ONE job; returns its id. The token rides `secrets` (never the command line). The image is named by
    digest; a tag (which can move) is refused before any spend."""
    from scripts.hf_jobs.image import require_digest

    image = require_digest(spec.image)
    info = api.run_job(
        image=image,
        command=job_command(spec),
        env=job_env(spec),
        secrets={"HF_TOKEN": token},
        flavor=FLAVOR,
        timeout=spec.timeout_s,
        attempts=spec.attempts,
        labels=labels_for(spec),
        volumes=volumes_for(spec),
        name=job_name(spec),
    )
    return info.id


def jobs_for(api: Any, *, campaign: str, commit: str) -> list[Any]:
    return list(api.list_jobs(labels={"campaign": campaign, "commit": commit}))
