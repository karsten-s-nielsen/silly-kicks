"""Preflight (spec 5.4, HFU spec 13.2, HFU fit-units spec C3): seven no-spend checks. `launch` refuses without
a passing report for the same commit and the same campaign-file hash. The report lives in the bucket (the
controller is stateless). Check 8, the launch gate (refit spec 8; owner ruling 110), is not in the report: it reads the
launch's own arguments, so `launch`, `resume` and `--dry-run` run it before the first job (`check_launch_gate`).

Each check prints one ``[preflight]`` line with its elapsed seconds as it finishes; check 6 also prints one line
per instance. No check trains anything: CI's parity tests run every migrated trainer end to end on toy data, and a
local toy run reproduces none of the failures that stop real HF runs (owner decision 2026-11-05)."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import datetime
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from typing import Any

from scripts.hf_jobs.costs import MARGIN, WORST_RATIO, Costs, LoadRecord, MissingCostError, UnitCost

REPORT_REL = "_campaign/{campaign}/{commit7}/preflight.json"
_RUN_JOB_PARAMS = {"image", "command", "env", "secrets", "flavor", "timeout", "attempts", "labels", "volumes", "name"}
#: Concurrent `--plan` subprocesses in check 6. Each is its own Python process: 3.6-19.7 s per instance, 45 s for
#: all 21 at 8 wide (cycle1, measured 2026-11-05).
PLAN_WORKERS = min(8, os.cpu_count() or 1)


@dataclasses.dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def _say(line: str) -> None:
    print(line, flush=True)


def _sh(run, argv: list[str]) -> tuple[int, str]:
    p = run(argv, capture_output=True, text=True, check=False)
    return p.returncode, (p.stdout or "")


#: At most this many changed tracked paths in the check-1 FAIL detail.
_TREE_PATHS_SHOWN = 5


def _controller_identity() -> str:
    """The code identity this controller plans with: the value every ``--plan`` digests (``scripts/_stages.py``)
    and returns as ``code_identity``. One rule, never a second one."""
    from scripts import _provenance

    return _provenance.code_identity(_provenance.git_provenance())


def _tree_detail(commit: str, identity: str, run) -> str:
    """The check-1 FAIL detail when the controller's code identity is not ``commit``."""
    where = f"the driver would plan under {identity[:18]}, the jobs run {commit[:7]}"
    if identity.startswith("dirty-"):
        _rc, status = _sh(run, ["git", "status", "--porcelain", "--untracked-files=no"])
        paths = [line[3:].strip() for line in status.splitlines() if line.strip()]
        shown = ", ".join(paths[:_TREE_PATHS_SHOWN])
        return f"the tree has tracked changes ({len(paths)}): {shown}; {where}; commit or stash them"
    if identity.startswith("unknown-"):
        return f"the code provenance of this tree is unknown (git failed?); {where}"
    return f"the controller's code identity is not the commit; {where}"


def check_ref(commit: str, *, run=subprocess.run, identity: Callable[[], str] = _controller_identity) -> Check:
    """Check 1: the clone commit is local HEAD, the controller plans with it (no tracked edit; spec §19.1), it is
    on a remote branch, and it has a green CI run. The tree test runs before any network call."""
    rc, head = _sh(run, ["git", "rev-parse", "HEAD"])
    if rc or head.strip() != commit:
        return Check("ref", False, f"HEAD {head.strip()[:12]} != campaign commit {commit[:12]}")
    ident = identity()
    if ident != commit:  # HEAD is the commit, but the controller would plan with something else
        return Check("ref", False, _tree_detail(commit, ident, run))
    _sh(run, ["git", "fetch", "-q", "origin"])
    rc, remote = _sh(run, ["git", "branch", "-r", "--contains", commit])
    if rc or not remote.strip():
        return Check("ref", False, f"{commit[:12]} is not on any remote branch (push it first)")
    rc, out = _sh(
        run, ["gh", "run", "list", "--commit", commit, "--json", "status,conclusion,workflowName", "--limit", "50"]
    )
    runs = json.loads(out or "[]") if rc == 0 else []
    green = [
        r
        for r in runs
        if r.get("status") == "completed" and r.get("conclusion") == "success" and r.get("workflowName") == "CI"
    ]
    if not green:
        seen = [(r.get("workflowName"), r.get("conclusion")) for r in runs]
        return Check("ref", False, f"no green CI run for {commit[:12]} (saw {seen})")
    return Check("ref", True, f"{commit[:12]} pushed and CI green")


#: The HF job platform (the job image is python:3.12.14-bookworm on x86_64) for evaluating `uv export` markers.
JOB_MARKER_ENV = {
    "sys_platform": "linux",
    "platform_system": "Linux",
    "platform_machine": "x86_64",
    "os_name": "posix",
    "python_version": "3.12",
    "python_full_version": "3.12.14",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
}
#: The job's install line (`launch.py` `uv sync --frozen ... --extra train ... --group hfjobs`) as an export.
JOB_EXPORT_ARGV = ["uv", "export", "--frozen", "--no-hashes", "--extra", "train", "--group", "hfjobs"]


def check_numba(*, run=subprocess.run) -> Check:
    """Check 3 (HFU spec 13.2): numba is in the job's LOCKED install set on the job platform. A static check of the
    lock, because preflight runs on the controller, where an `import numba` would prove the wrong wheel."""
    from packaging.requirements import InvalidRequirement, Requirement

    rc, out = _sh(run, JOB_EXPORT_ARGV)
    if rc:
        return Check("numba", False, f"`{' '.join(JOB_EXPORT_ARGV)}` failed (rc={rc})")
    for line in out.splitlines():
        text = line.split("#", 1)[0].strip()
        if not text or text.startswith(("-", "\\")):
            continue
        try:
            req = Requirement(text)
        except InvalidRequirement:
            continue
        if req.name.lower() != "numba":
            continue
        if req.marker is None or req.marker.evaluate(JOB_MARKER_ENV):
            return Check("numba", True, f"numba{req.specifier} in the locked job install set (linux cp312)")
    return Check("numba", False, "numba is NOT in the locked job install set for linux cp312 (--extra train)")


def check_lock(commit: str = "HEAD", *, run=subprocess.run, registry_api: Any = None) -> Check:
    """Check 2: `uv lock --check` passes, and the job image of ``commit``'s lock resolves to a digest whose lock
    label equals the sha256 of that commit's ``uv.lock`` (refit spec 5.7: a stale image refuses the launch)."""
    from scripts.hf_jobs import image

    rc, _ = _sh(run, ["uv", "lock", "--check"])
    if rc:
        return Check("lock", False, "uv lock --check failed: uv.lock is stale")
    lock = image.lock_sha256(commit)
    try:
        ref = image.job_image_for(
            lock, compare_verdict=image.compare_verdict(lock), registry_api=registry_api or image.GhcrRegistry()
        )
    except image.StaleImageError as exc:
        return Check("lock", False, f"the job image is stale: {exc}")
    except (OSError, KeyError, ValueError, StopIteration) as exc:
        return Check("lock", False, f"the job image of lock {lock[:16]} did not resolve: {exc}")
    return Check("lock", True, f"uv.lock current; {ref} carries this commit's lock")


def check_api(api: Any) -> Check:
    """Check 4: the pinned `run_job`/`list_jobs` expose the typed parameters; cpu-upgrade is 8 vCPU / 32 GB."""
    params = set(inspect.signature(api.run_job).parameters)
    missing = _RUN_JOB_PARAMS - params
    if missing:
        return Check("api", False, f"run_job lacks {sorted(missing)}")
    if "labels" not in inspect.signature(api.list_jobs).parameters:
        return Check("api", False, "list_jobs lacks labels=")
    hw = [h for h in api.list_jobs_hardware() if getattr(h, "name", None) == "cpu-upgrade"]
    if not hw:
        return Check("api", False, "the flavor catalog lacks cpu-upgrade")
    cpu = int(re.findall(r"\d+", str(hw[0].cpu))[0])
    ram = int(re.findall(r"\d+", str(hw[0].ram))[0])
    if (cpu, ram) != (8, 32):
        return Check(
            "api", False, f"the cpu-upgrade flavor is now {cpu} vCPU / {ram} GB, not 8 / 32: re-plan before spending"
        )
    # the catalog prices per `unit_label` (huggingface_hub JobHardwareInfo: "minute"), never per hour
    cost, unit = getattr(hw[0], "unit_cost_usd", "?"), getattr(hw[0], "unit_label", "?")
    return Check("api", True, f"run_job/list_jobs typed surface present; cpu-upgrade 8 vCPU / 32 GB at ${cost}/{unit}")


def check_datasets(names: list[str], *, api: Any) -> Check:
    """Check 5: every staged dataset is a private repo (ADR-132, fail-closed), exists at its pinned revision and
    matches its lock record."""
    from scripts.hf_jobs.datasets import declared, locked, require_private, staged_repos

    bad = []
    for name in sorted(set(names)):
        d = declared()[name]
        private_bad = []
        for repo in staged_repos(d):
            try:
                require_private(repo, api=api)
            except ValueError as exc:
                private_bad.append(f"{name}: {exc}")
        if private_bad:
            bad.extend(private_bad)
            continue
        try:
            rec = locked(name)
        except KeyError as exc:
            bad.append(str(exc))
            continue
        if d.kind == "statsbomb_open":
            continue  # a commit SHA is immutable; `record` already enumerated it
        try:
            files = set(api.list_repo_files(d.repo, repo_type="dataset", revision=rec["revision"]))
        except Exception as exc:  # reported per dataset, never swallowed
            bad.append(f"{name}: revision {rec['revision'][:12]} unreadable ({exc})")
            continue
        for u in rec["units"]:
            want = (
                f"shards/{rec['generation']}/{u['stem']}.parquet"
                if d.kind == "flat_tc3"
                else f"{u['stem']}/frames.parquet"
            )
            if want not in files:
                bad.append(f"{name}: {want} missing at the pinned revision")
                break
        if d.kind == "flat_tc3" and rec.get("home_teams", True) and "home_teams.json" not in files:
            bad.append(f"{name}: home_teams.json missing")
    return Check("datasets", not bad, "; ".join(bad) or "every dataset matches its lock")


def check_storage(api: Any, *, org: str, limit_bytes: int, headroom_bytes: int) -> Check:
    """Check 7 (HFU fit-units spec C3): the org's private storage leaves ``headroom_bytes`` under ``limit_bytes``.

    Used = the size of every bucket of ``org`` plus ``usedStorage`` of each PRIVATE dataset and model of ``org``
    (launch 7 stopped on the org limit; at the limit HF also refuses the bucket delete, so the cleanup must come
    before the launch). The detail lists the used bytes by repo, largest first. An API error, a repo without a
    size or a listing entry without ``private`` FAILS the check with its reason: a count that cannot be made is
    not a pass. This is a guard computed
    from two API figures; it is not HF's own accounting."""
    try:
        used = storage_used(api, org=org)
    except Exception as exc:
        return Check("storage", False, f"the storage count failed: {type(exc).__name__}: {exc}")
    total = sum(used.values())
    by_repo = ", ".join(f"{name} {size / 1e9:.2f} GB" for name, size in sorted(used.items(), key=lambda kv: -kv[1]))
    detail = (
        f"{total / 1e9:.2f} GB used + {headroom_bytes / 1e9:.0f} GB headroom against a {limit_bytes / 1e9:.0f} GB "
        f"limit: {by_repo}"
    )
    return Check("storage", total + headroom_bytes <= limit_bytes, detail)


def storage_used(api: Any, *, org: str) -> dict[str, int]:
    """The org's private storage by repo: each bucket (``<org>/<bucket>``) and each PRIVATE dataset or model
    (``<repo id> (dataset)`` / ``(model)``). Raises on a repo without a size or without a ``private`` field (a count
    that cannot be made is not a pass). Shared by `check_storage` and `scripts.hf_jobs.storage_budget`."""
    used: dict[str, int] = {}
    for b in api.list_buckets(org):
        used[str(b.id)] = _size(b.id, getattr(b, "size", None))
    for kind, lister, info in (
        ("dataset", api.list_datasets, api.dataset_info),
        ("model", api.list_models, api.model_info),
    ):
        for repo in lister(author=org):
            private = getattr(repo, "private", None)
            if private is None:  # it cannot be classed: counting it as public would fail open
                raise ValueError(f"{repo.id} ({kind}) has no private field in the API answer")
            if private:
                used[f"{repo.id} ({kind})"] = _size(
                    repo.id, getattr(info(repo.id, expand=["usedStorage"]), "used_storage", None)
                )
    return used


def _size(name: Any, value: Any) -> int:
    if value is None:
        raise ValueError(f"{name} has no size in the API answer")
    return int(value)


def _plan_one(inst: Any, run) -> tuple[bool, str, float]:
    """(ok, last stderr line, seconds) for one instance's ``--plan`` in a fresh temp store."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        root = f"{tmp}/{inst.job}"
        argv = [
            sys.executable,
            "-m",
            inst.module,
            *inst.args,
            "--plan",
            "--store",
            f"{root}/s",
            "--data-root",
            f"{root}/d",
        ]
        p = run(argv, capture_output=True, text=True, check=False)
    try:
        ok = p.returncode == 0 and bool(json.loads(p.stdout or "{}").get("stages"))
    except json.JSONDecodeError:
        ok = False
    err = ([ln for ln in (p.stderr or "").splitlines() if ln.strip()] or ["(no stderr)"])[-1]
    return ok, ("" if ok else err), time.monotonic() - t0


def check_plans(
    instances: list[Any], *, run=subprocess.run, workers: int = PLAN_WORKERS, say: Callable[[str], None] = _say
) -> Check:
    """Check 6: every instance's ``--plan`` passes in this environment, with the campaign's own arguments.

    The instances run in parallel (``workers``), each in its own temp store; each prints one line as it ends.
    ``--plan`` is where the 4.138.0 real-HF defects would have shown up without spend: an empty study
    enumeration, missing arms, a dotdir crash.
    """
    bad = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_plan_one, inst, run): inst for inst in instances}
        for fut in concurrent.futures.as_completed(futures):
            inst = futures[fut]
            ok, err, seconds = fut.result()
            name = f"{inst.job}/{inst.variant}"
            say(f"[preflight] plan {name} {'ok' if ok else 'FAILED'} {seconds:.1f}s" + ("" if ok else f": {err}"))
            if not ok:
                bad.append(f"{name}: --plan failed: {err}")
    return Check("plan", not bad, "; ".join(sorted(bad)) or f"every --plan passed ({len(instances)} instances)")


def run_checks(checks: list[tuple[str, Callable[[], Check]]], *, say: Callable[[str], None] = _say) -> list[Check]:
    """Run each check in order and print one timed ``[preflight] <name> ok|FAIL <s>s: <detail>`` line as it ends."""
    out = []
    for name, check in checks:
        t0 = time.monotonic()
        c = check()
        say(f"[preflight] {name} {'ok' if c.ok else 'FAIL'} {time.monotonic() - t0:.1f}s: {c.detail}")
        out.append(c)
    return out


def assemble_report(
    campaign: str,
    commit: str,
    campaign_sha256: str,
    checks: list[Check],
    *,
    now: str | None = None,
    jobs: tuple[str, ...] | None = None,
) -> dict:
    report = {
        "campaign": campaign,
        "commit": commit,
        "campaign_sha256": campaign_sha256,
        "created_at": now or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "checks": [dataclasses.asdict(c) for c in checks],
        "ok": all(c.ok for c in checks),
    }
    if jobs:
        report["jobs"] = list(jobs)  # a selection's report names it; a report without one keeps its bytes
    return report


def report_rel(campaign: str, commit: str, selection: tuple[str, ...] | None) -> str:
    """The report path: today's ``REPORT_REL`` without a selection; one file for each selection beside it, so a later
    preflight of another selection never replaces the report that a running controller reads."""
    rel = REPORT_REL.format(campaign=campaign, commit7=commit[:7])
    if not selection:
        return rel
    digest = hashlib.sha256(",".join(sorted(selection)).encode("utf-8")).hexdigest()[:12]
    return rel.replace("preflight.json", f"preflight-jobs-{digest}.json")


def require_preflight(
    campaign: str, commit: str, campaign_sha256: str, *, store: Any, selection: tuple[str, ...] | None = None
) -> dict:
    """The launch gate: a passing report for THIS commit and THIS campaign-file hash, or refuse. A selection is
    judged on the NEWER of the two reports that apply to it (its own and the full one; a tie keeps its own), so the
    newest preflight for these jobs decides, as the single report does without a selection."""
    raws = [
        store.read_bytes(report_rel(campaign, commit, sel)) for sel in ((selection, None) if selection else (None,))
    ]
    reports = [json.loads(raw) for raw in raws if raw is not None]
    if not reports:
        raise SystemExit(f"no preflight report for {campaign}@{commit[:7]}: run `campaign <file> preflight` first")
    rep = max(reports, key=lambda r: str(r.get("created_at", "")))  # max keeps the first (its own) on a tie
    if rep.get("commit") != commit:
        raise SystemExit(f"preflight report is for commit {rep.get('commit', '?')[:12]}, not {commit[:12]}")
    if rep.get("campaign_sha256") != campaign_sha256:
        raise SystemExit("the campaign file changed since preflight: re-run preflight")
    if not rep.get("ok"):
        raise SystemExit(f"preflight failed: {[c for c in rep['checks'] if not c['ok']]}")
    return rep


# --------------------------------------------------------------------------------- check 8: the launch gate
#: The campaigns that may carry ``sizing = "declared"`` (refit spec 8 h): the check campaigns of step 3a (the HF
#: oracles, the ``xgboost-cpu`` compare, the old tests, the paired timing) and the measurement run. The HF oracles and
#: the paired timing take these names when their campaign files are written.
DECLARED_SIZING_CAMPAIGNS = frozenset(
    {"hf_oracles", "xgb_image_compare", "old_tests", "tf46_refit_measure", "paired_timing"}
)
#: The release and the parity campaign (spec 12): never declared; the parity launch lists its reused stages.
RELEASE_CAMPAIGNS = {"tf46_refit": "release", "cycle1": "parity"}
#: The default of ``--max-jobs``: the load at which the worst ratio 4.87 was measured.
MAX_JOBS = 25
#: The low-load slowdown of the projection (spec 8).
LOW_LOAD = 1.6
#: The name of the cost record in the tree's ``scripts/hf_jobs/`` and in the candidate store (spec 8 h).
COSTS_RECORD = "costs.toml"
#: The gate's line on cancels (spec 8 c): the owner's advance go, given with the gate text.
ADVANCE_GO_LINE = (
    "cancels under the stop rule (spec 8 c) need the owner's advance go: the watch cancels and relaunches only with "
    "--advance-go; without it every cancel is a report"
)
#: Seconds per catalog ``unit_label`` (huggingface_hub `JobHardwareInfo`: "minute").
_SECONDS_PER_UNIT = {"second": 1.0, "minute": 60.0, "hour": 3600.0}


@dataclasses.dataclass(frozen=True)
class GateStage:
    """One stage of one instance at launch, from its plan: its limit, its pending units (None: not known until its
    upstream reduces; the gate then reads the record's units) and whether it is reduced (reused: it computes
    nothing)."""

    instance: str
    job: str
    stage: str
    limit_s: int
    keys: tuple[str, ...] | None = None
    reduced: bool = False
    #: The units per job of a declared campaign's stage (its hand size, owner ruling 114); 0 = not known.
    units_per_job: int = 0
    #: A declared campaign's estimate of the stage's units (``[jobs.units]``, owner ruling 124); 0 = none.
    estimated_units: int = 0
    #: The estimate comes from another tier or variant of the same job (owner ruling 125).
    other_tier: bool = False
    #: The stage runs in ONE job (a measured stop stage, a one-shard instance), whatever its units.
    one_job: bool = False


@dataclasses.dataclass(frozen=True)
class Price:
    """The catalog price of cpu-upgrade: ``unit_cost_usd`` per ``unit_label`` of job time."""

    unit_cost_usd: float
    unit_label: str

    def usd(self, job_seconds: float) -> float | None:
        per = _SECONDS_PER_UNIT.get(self.unit_label)
        return None if per is None else job_seconds / per * self.unit_cost_usd


def catalog_price(api: Any) -> Price | None:
    """The cpu-upgrade price from the flavor catalog (as `check_api` reads it); None when the catalog lacks it."""
    hw = [h for h in api.list_jobs_hardware() if getattr(h, "name", None) == "cpu-upgrade"]
    if not hw or getattr(hw[0], "unit_cost_usd", None) is None or getattr(hw[0], "unit_label", None) is None:
        return None
    return Price(float(hw[0].unit_cost_usd), str(hw[0].unit_label))


def launch_load(max_jobs: int, l_max: int) -> int:
    """``L = min(N, L_max)``: ``N`` is ``--max-jobs``, ``L_max`` the campaign's ``concurrency_cap``
    (ruling 109)."""
    if int(max_jobs) < 1:
        raise ValueError(f"--max-jobs must be at least 1, got {max_jobs}")
    return min(int(max_jobs), int(l_max))


def limits_ratio(costs: Costs, load: int, *, worst_ratio: float = WORST_RATIO) -> float:
    """The ratio of the limits at ``load`` (spec 8 g): the larger of ``worst_ratio`` (4.87, the reference load record)
    and the highest worst ratio of record at any load at or below ``load``. Records are only added, so a new one can
    raise it, never lower it."""
    return max([float(worst_ratio), *(r.worst_ratio for r in costs.loads if r.load <= load)])


def gate_costs(*, candidate: Callable[[str], bytes] | None = None) -> Costs:
    """The cost record the gate reads: the tree's, or, before commit 2, the candidate store's (``candidate`` reads one
    record of the launch's manifest by name; spec 8 h, binds it to the store)."""
    from scripts.hf_jobs.candidates import active_record
    from scripts.hf_jobs.costs import costs_from_bytes, load_costs

    if candidate is None:
        active = active_record(COSTS_RECORD)
        if active is not None:
            return costs_from_bytes(active, where=f"the candidate {COSTS_RECORD}")
        return load_costs()
    return costs_from_bytes(candidate(COSTS_RECORD), where=f"the candidate {COSTS_RECORD}")


def _load_warning(costs: Costs, load: int, unfolded: Sequence[LoadRecord]) -> list[str]:
    """Spec 8 g: one condition, ``L`` above the highest load of record; then each unfolded run at ``L``."""
    highest = max((r.load for r in costs.loads), default=None)
    if highest is not None and load <= highest:
        return []
    lines = [
        f"WARNING: L = {load} is above the highest load of record ({highest}): the load is unmeasured in the "
        "committed cost record"
    ]
    lines += [
        f"unfolded run {r.source} at load {r.load}: worst ratio {r.worst_ratio:.2f}" for r in unfolded if r.load == load
    ]
    return lines


def _spend_cap(campaign: Any, stages: Sequence[GateStage], price: Price | None) -> str:
    """The bound of a declared launch's hand limits: each live stage's jobs (its keys over its units per
    job) x its limit, plus the calibration allowance of each job of a measurement campaign."""
    import math

    from scripts.hf_jobs.driver import calibration_allowance_s

    allowance = calibration_allowance_s() if getattr(campaign, "measurement", False) else 0
    total, unknown, estimated = 0.0, [], []
    for s in stages:
        if s.reduced:
            continue
        if s.one_job:  # one job, whether its units are known or not
            total += s.limit_s + allowance
            continue
        n = len(s.keys) if s.keys is not None else s.estimated_units
        if n <= 0 or s.units_per_job <= 0:
            unknown.append(f"{s.job}/{s.stage}")
            continue
        if s.keys is None:  # owner rulings 124, 125: counted from the generator's 2026-11-17 unit count
            estimated.append(f"{s.job}/{s.stage}" + (" (other tier)" if s.other_tier else ""))
        total += math.ceil(max(1, n) / s.units_per_job) * (s.limit_s + allowance)
    usd = price.usd(total) if price is not None else None
    cost = f", ${usd:.2f}" if usd is not None else ", the catalog price of cpu-upgrade is unknown"
    rest = f"; estimated: {', '.join(estimated)}" if estimated else ""
    rest += f"; not yet counted (units unknown until their upstream reduces): {', '.join(unknown)}" if unknown else ""
    return f"spend cap (hand limits): {total / 3600:.1f} job-hours{cost}{rest}"


def _declared_gate(
    campaign: Any, lines: list[str], stages: Sequence[GateStage] = (), price: Price | None = None
) -> Check:
    name = campaign.name
    if name in RELEASE_CAMPAIGNS:
        return Check(
            "launch_gate",
            False,
            f"{name} is the {RELEASE_CAMPAIGNS[name]} campaign: it takes its limits from the cost record, never "
            'sizing = "declared"',
        )
    if name not in DECLARED_SIZING_CAMPAIGNS:
        return Check(
            "launch_gate",
            False,
            f'{name}: sizing = "declared" belongs to the check campaigns '
            f"({', '.join(sorted(DECLARED_SIZING_CAMPAIGNS))}); this campaign takes its limits from the cost record",
        )
    head = "declared sizing (spec 8 h): each job's limit is set by hand"
    return Check("launch_gate", True, "\n".join([head, *lines, _spend_cap(campaign, stages, price)]))


def check_launch_gate(
    campaign: Any,
    costs: Costs,
    *,
    stages: Sequence[GateStage],
    unfolded: Sequence[LoadRecord] = (),
    max_jobs: int = MAX_JOBS,
    low_load: float = LOW_LOAD,
    worst_ratio: float = WORST_RATIO,
    margin: float = MARGIN,
    l_max: int,
    price: Price | None = None,
) -> Check:
    """Check 8, the launch gate (refit spec 8 a, b, e, f, g, h). It admits a declared-sizing campaign
    only on the check list; otherwise it refuses a format-only record, a stage or unit with no cost entry, and a stage
    whose longest unit's limit cost x the ratio of the limits passes ``margin`` x its limit. It refuses no plan for its
    length. The detail is the text for the owner's go: ``--max-jobs``, ``L`` and the ratio of the limits (with the
    warning of 8 g), the projected wall time, job-hours and cost at ``low_load`` and at that ratio, the critical path,
    the 3 ratios of each stage, the cost of one interruption and, for the parity launch, each job's computed and reused
    stages. A reduced stage computes nothing and needs no entry."""
    load = launch_load(max_jobs, l_max)
    ratio = limits_ratio(costs, load, worst_ratio=worst_ratio)
    lines = [
        f"--max-jobs {max_jobs}, L = {load}, ratio of the limits {ratio:.2f}",
        *_load_warning(costs, load, unfolded),
        ADVANCE_GO_LINE,
    ]
    if campaign.sizing == "declared":
        return _declared_gate(campaign, lines, stages, price)
    if costs.state == "format-only":
        return Check(
            "launch_gate",
            False,
            "the cost record is format-only: before the measurement run writes its entries only a declared-sizing "
            "check campaign launches",
        )
    live = [s for s in stages if not s.reduced]
    refused: list[str] = []
    priced: list[tuple[GateStage, list[tuple[str, UnitCost]]]] = []
    for s in live:
        try:
            st = costs.stage(s.job, s.stage)
            keys = sorted(st.units) if s.keys is None else list(s.keys)
            units = [(k, costs.unit(s.job, s.stage, k)) for k in keys]
        except MissingCostError as exc:
            refused.append(str(exc.args[0]))
            continue
        if units:
            key, worst = max(units, key=lambda kv: kv[1].limit_s)
            need = worst.limit_s * ratio
            if need > margin * s.limit_s:
                refused.append(
                    f"{s.job}/{s.stage}: its longest unit {key!r} ({worst.limit_s:.0f} s) x {ratio:.2f} = {need:.0f} s "
                    f"passes {margin} x its {s.limit_s} s limit ({margin * s.limit_s:.0f} s)"
                )
        priced.append((s, units))
    if refused:
        return Check("launch_gate", False, "\n".join([*dict.fromkeys(refused), *lines]))
    lines += _projection(costs, priced, load=load, low=low_load, ratio=ratio, price=price)
    lines += _interruption(priced, ratio)
    if RELEASE_CAMPAIGNS.get(campaign.name) == "parity":
        lines += _computed_and_reused(stages)
    return Check("launch_gate", True, "\n".join(lines))


def _projection(
    costs: Costs,
    priced: Sequence[tuple[GateStage, list[tuple[str, UnitCost]]]],
    *,
    load: int,
    low: float,
    ratio: float,
    price: Price | None,
) -> list[str]:
    """Spec 8 a: ``W`` is the central costs over each stage's packing (box-seconds at the reference speed). The wall
    time at a ratio r is r x the longest of: the chain of the HPO's instance (the cost record's), the longest unit, and
    the rest of ``W`` packed on the slots of ``L`` that the chain leaves. The job-hours are r x ``W``."""
    work: dict[str, float] = {}
    longest = 0.0
    for s, units in priced:
        packing = max(1, costs.stage(s.job, s.stage).packing)
        work[s.instance] = work.get(s.instance, 0.0) + sum(u.central_s for _k, u in units) / packing
        longest = max([longest, *(u.central_s for _k, u in units)])
    total = sum(work.values())
    hpo = {s.instance: s.job for s, _u in priced if s.stage == "hpo"}
    chain = max((costs.chains.get(job, 0.0) for job in hpo.values()), default=None)
    rest = total - sum(work[i] for i in hpo)
    slots = max(1, load - 1) if chain is not None else max(1, load)

    def wall(r: float) -> float:
        return r * max(chain or 0.0, longest, rest / slots)

    out = [
        f"projection (central costs): wall {wall(low) / 3600:.1f} h at ratio {low:g}, "
        f"{wall(ratio) / 3600:.1f} h at ratio {ratio:.2f}",
        f"job-hours {low * total / 3600:.1f} at {low:g}, {ratio * total / 3600:.1f} at {ratio:.2f}",
    ]
    lo, hi = (price.usd(r * total) if price else None for r in (low, ratio))
    if price is None or lo is None or hi is None:
        out.append("cost: the catalog price of cpu-upgrade is unknown")
    else:
        out.append(f"cost ${lo:.2f} at {low:g}, ${hi:.2f} at {ratio:.2f} (${price.unit_cost_usd}/{price.unit_label})")
    if chain is None:
        out.append("critical path: none (no HPO)")
    else:
        job = next(job for job in hpo.values() if costs.chains.get(job, 0.0) == chain)
        out.append(
            f"critical path: {job} chain {chain:.0f} s ({chain * low / 3600:.1f} h at {low:g}, "
            f"{chain * ratio / 3600:.1f} h at {ratio:.2f})"
        )
    seen: dict[tuple[str, str], str] = {}
    for s, _u in priced:
        st = costs.stage(s.job, s.stage)
        if (s.job, s.stage) in seen or not st.ratios:
            continue
        spread = max(st.ratios) / min(st.ratios) if min(st.ratios) > 0 else float("inf")
        text = f"{s.job}/{s.stage}: {' '.join(f'{r:.2f}' for r in st.ratios)} (spread {spread:.2f}x)"
        seen[(s.job, s.stage)] = text + (f" borrowed from {st.borrowed_from}" if st.borrowed_from else "")
    out.append("ratios per stage: " + "; ".join(seen.values()))
    return out


def _interruption(priced: Sequence[tuple[GateStage, list[tuple[str, UnitCost]]]], ratio: float) -> list[str]:
    """Spec 8 e: a unit restarts from its start, so one fault loses at most the unit's limit cost x the ratio of the
    limits (inside the margin), plus the relaunch; the HPO's own figure is named beside it."""
    worst = [(u.limit_s * ratio, s, k) for s, units in priced for k, u in units]
    if not worst:
        return []
    loss, s, key = max(worst, key=lambda x: x[0])
    out = [f"interruption: up to {loss:.0f} s lost ({s.job}/{s.stage} unit {key!r}) plus its relaunch"]
    hpo = [x for x in worst if x[1].stage == "hpo"]
    if hpo and max(hpo, key=lambda x: x[0]) is not max(worst, key=lambda x: x[0]):
        h_loss, h_s, _k = max(hpo, key=lambda x: x[0])
        out.append(f"interruption of the HPO ({h_s.job}): up to {h_loss:.0f} s lost plus its relaunch")
    return out


def _computed_and_reused(stages: Sequence[GateStage]) -> list[str]:
    """Spec 12 step 10: for the parity launch, each job's computed and reused stages from the dry run."""
    order: dict[str, tuple[list[str], list[str]]] = {}
    for s in stages:
        computed, reused = order.setdefault(s.instance, ([], []))
        (reused if s.reduced else computed).append(s.stage)
    return [
        f"{inst}: computed {', '.join(c) or 'none'}; reused {', '.join(r) or 'none'}" for inst, (c, r) in order.items()
    ]


def candidate_line(manifest_sha256: str, names: Sequence[str]) -> str:
    """The line that names the records a launch reads from the candidate store (refit spec 8 h)."""
    return f"candidate records: manifest {manifest_sha256}: {', '.join(sorted(names))}"


def check_candidates(store: Any, commit: str, *, manifest_sha256: str) -> Check:
    """Beside check 1 (which stays as it is: the tree is clean at the pushed candidate), the records that came from the
    candidate store, each checked against the launch's manifest (`candidates.check_all`)."""
    from scripts.hf_jobs.candidates import CandidateError, check_all

    try:
        names = check_all(store, commit, manifest_sha256=manifest_sha256)
    except CandidateError as exc:
        return Check("candidates", False, str(exc))
    return Check("candidates", True, candidate_line(manifest_sha256, names))
