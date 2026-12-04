"""Write the compact fixture of two saved campaigns for the watch's back-tests (refit spec 8 d).

Inputs (read-only, outside the repo): the saved files of `tf46_refit-d6bb375` (2026-11-20: ``tlogs/jobs_final.json``,
``tlogs/timeouts.json``, ``tlogs/*.log``, ``slogs/*.log``, ``hpo_*.log``) and of `tf46_refit-3ec4b79` (2026-11-17, the
reference day: the ``3ec4b79`` jobs of ``jobs2.json``, ``ref3ec/*.log`` and ``ref3ec/ref.json``), all in one folder.

Output: ``tests/fixtures/campaign_logs/{d6bb375,3ec4b79}.jsonl.gz``, one JSON record per line, times in seconds from
the campaign's first job creation. No HF job id is written (each job is a number in creation order) and no log text
beyond these fields:

- ``job``: the job number, its instance (``<job>-<tier>/<variant>``), stage, created / started / finished times, its HF
  end state and whether it ran into its limit (``timeout``);
- ``progress``: a ``[progress] <kind> <unit> trial k/n ... in <s> s`` line, timed by the optuna trial line before it;
- ``done``: a ``[unit] <stage>/<unit> done in <s> s`` line (its seconds);
- ``alive``: an ``[alive]`` line, timed as the job's start plus its ``up=`` seconds (the start line: the job's start);
- ``ref`` (3ec4b79 only): each reference unit's time at each trial and its unit time (the reference profile).

The gzip stream is written with no name and mtime 0, so a second run reproduces its output byte for byte.

Usage: python scripts/make_campaign_log_fixture.py <saved folder> [--out tests/fixtures/campaign_logs]
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import gzip
import io
import json
import os
import pathlib
import re
import sys
from collections.abc import Iterable, Mapping

OUT = pathlib.Path("tests/fixtures/campaign_logs")
_TRIAL_STAMP = re.compile(r"^\[I (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+\] Trial (\d+) finished")
_PROGRESS = re.compile(r"\[progress\] (\S+) (\S+) trial (\d+)/(\d+) best=\S+ in ([\d.]+) s")
_DONE = re.compile(r"\[unit\] (\S+) done in ([\d.]+) s")
_UP = re.compile(r"\bup=(\d+(?:\.\d+)?)s\b")


def _ts(s: str | None) -> dt.datetime | None:
    return None if s in (None, "None", "") else dt.datetime.fromisoformat(str(s)).replace(tzinfo=None)


def _rel(when: dt.datetime | None, t0: dt.datetime) -> float | None:
    return None if when is None else round((when - t0).total_seconds(), 3)


def _instance(labels: Mapping[str, str]) -> str:
    """``<job>-<tier>/<variant>`` from the run key ``<campaign>-<commit7>-<job>-<tier>``."""
    return str(labels["run_key"]).split("-", 2)[2] + "/" + str(labels["variant"])


def _log_records(path: str, number: int, started: dt.datetime | None, t0: dt.datetime) -> list[dict]:
    out: list[dict] = []
    last: dt.datetime | None = None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = _TRIAL_STAMP.match(line)
        if m:
            last = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            continue
        if line.startswith("[alive]") and started is not None:
            up = _UP.search(line)
            t = started + dt.timedelta(seconds=float(up.group(1))) if up else started
            out.append({"rec": "alive", "job": number, "t": _rel(t, t0)})
            continue
        m = _PROGRESS.search(line)
        if m and last is not None:
            out.append(
                {
                    "rec": "progress",
                    "job": number,
                    "unit": m.group(2),
                    "k": int(m.group(3)),
                    "n": int(m.group(4)),
                    "elapsed": float(m.group(5)),
                    "t": _rel(last, t0),
                }
            )
            continue
        m = _DONE.search(line)
        if m:
            out.append(
                {"rec": "done", "job": number, "unit": m.group(1).split("/", 1)[-1], "seconds": float(m.group(2))}
            )
    return out


def campaign_records(jobs: list[dict], logs: Mapping[str, str], *, timeouts: Iterable[str] = ()) -> list[dict]:
    """The records of one campaign: ``jobs`` (HF job dicts: id, created, started, finished, stage, labels), ``logs``
    (job id -> log path)."""
    created = [c for c in (_ts(j["created"]) for j in jobs) if c is not None]
    if not created:
        raise ValueError("no job of the campaign has a creation time")
    t0 = min(created)
    timed_out = set(timeouts)
    ordered = sorted(jobs, key=lambda j: (str(_ts(j["created"])), j["id"]))
    out: list[dict] = []
    for number, j in enumerate(ordered):
        out.append(
            {
                "rec": "job",
                "job": number,
                "inst": _instance(j["labels"]),
                "stage": str(j["labels"]["stage"]),
                "created": _rel(_ts(j["created"]), t0),
                "started": _rel(_ts(j["started"]), t0),
                "finished": _rel(_ts(j["finished"]), t0),
                "state": str(j.get("stage") or ""),
                "timeout": j["id"] in timed_out,
                "logged": j["id"] in logs,
            }
        )
    for number, j in enumerate(ordered):
        if j["id"] in logs:
            out += _log_records(logs[j["id"]], number, _ts(j["started"]), t0)
    return out


def reference_records(ref: Mapping[str, Mapping]) -> list[dict]:
    """``ref3ec/ref.json``: per ``<inst>|<stage>|<unit>``, its trial times ``t<k>`` and its unit time."""
    out = []
    for key in sorted(ref):
        inst, stage, unit = key.split("|")
        r = ref[key]
        n = r.get("n")
        trials = {int(k[1:]): float(v) for k, v in r.items() if re.fullmatch(r"t\d+", k) and v}
        unit_s = r.get("unit_s") or (trials.get(int(n)) if n else None)
        out.append(
            {
                "rec": "ref",
                "inst": inst,
                "stage": stage,
                "unit": unit,
                "n": n,
                "unit_s": unit_s,
                "trials": {str(k): trials[k] for k in sorted(trials)},
            }
        )
    return out


def write_jsonl_gz(path: pathlib.Path, records: Iterable[dict]) -> None:
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
        gz.write(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())


def _logs_by_job(paths: Iterable[str], job_ids: Iterable[str]) -> dict[str, str]:
    ids = list(job_ids)
    out: dict[str, str] = {}
    for p in sorted(paths):
        b = os.path.basename(p)[:-4]
        jid = next((k for k in ids if k == b or (b.startswith("hpo_") and k.startswith(b[4:]))), None)
        if jid and jid not in out:
            out[jid] = p
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python scripts/make_campaign_log_fixture.py", description=__doc__)
    ap.add_argument("saved", type=pathlib.Path, help="the saved campaign folder (outside the repo)")
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args(argv)
    root = args.saved
    d6 = json.loads((root / "tlogs" / "jobs_final.json").read_text(encoding="utf-8"))
    timeouts = [t["job"] for t in json.loads((root / "tlogs" / "timeouts.json").read_text(encoding="utf-8"))]
    paths = glob.glob(str(root / "slogs" / "*.log")) + glob.glob(str(root / "tlogs" / "*.log"))
    paths += glob.glob(str(root / "hpo_*.log"))
    logs = _logs_by_job(paths, [j["id"] for j in d6])
    write_jsonl_gz(args.out / "d6bb375.jsonl.gz", campaign_records(d6, logs, timeouts=timeouts))
    j2 = json.loads((root / "jobs2.json").read_text(encoding="utf-8"))
    ref_jobs = [j for j in j2 if str((j.get("labels") or {}).get("commit", "")).startswith("3ec4b79")]
    ref_logs = _logs_by_job(glob.glob(str(root / "ref3ec" / "*.log")), [j["id"] for j in ref_jobs])
    ref = json.loads((root / "ref3ec" / "ref.json").read_text(encoding="utf-8"))
    write_jsonl_gz(args.out / "3ec4b79.jsonl.gz", campaign_records(ref_jobs, ref_logs) + reference_records(ref))
    print(f"wrote {args.out}: {len(d6)} + {len(ref_jobs)} jobs, {len(logs)} + {len(ref_logs)} logs", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
