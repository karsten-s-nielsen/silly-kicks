"""`python -m scripts.hf_jobs {campaign,datasets,scaffold} ...` (ADR-128)."""

from __future__ import annotations

import sys


def _record(rest: list[str]) -> int:
    """`datasets record <name>`: measure a staged dataset into the lock, with the launcher's corpus policy. With
    `--match-ids-json` it writes the list of a selection, from the lock alone."""
    import argparse
    import json
    import pathlib

    from scripts.hf_jobs import arm_policy, datasets

    ap = argparse.ArgumentParser(prog="python -m scripts.hf_jobs datasets record")
    ap.add_argument("name")
    ap.add_argument("--match-ids-json", type=pathlib.Path, help="a selection's matches: {provider: [match, ...]}")
    a = ap.parse_args(rest[1:])
    if a.match_ids_json:
        ids = json.loads(a.match_ids_json.read_text(encoding="utf-8"))
        entry = datasets.record_selection(a.name, ids, policy=arm_policy)
    else:
        entry = datasets.record(a.name, policy=arm_policy)
    print(json.dumps({k: v for k, v in entry.items() if k not in ("units", "stems")}, indent=2))
    return 0


def _upload(rest: list[str]) -> int:
    """`datasets upload <name> --from DIR`: a staged folder into its private store, in one commit (owner-gated)."""
    import argparse
    import json
    import pathlib

    from huggingface_hub import HfApi

    from scripts.hf_jobs import stage
    from scripts.hf_jobs.hub_client import HUB_TIMEOUT

    ap = argparse.ArgumentParser(prog="python -m scripts.hf_jobs datasets upload")
    ap.add_argument("name")
    ap.add_argument("--from", dest="folder", type=pathlib.Path, required=True, help="the staged folder")
    ap.add_argument(
        "--i-have-owner-approval",
        dest="approved",
        action="append",
        default=[],
        metavar="REPO",
        help="the repository that the owner approved; without it the command prints what goes in and out, and stops",
    )
    a = ap.parse_args(rest[1:])
    HUB_TIMEOUT["read"] = 900.0  # the client sends the one commit of all files once, and it does not ask again
    got = stage.upload_store(a.name, a.folder, approved=a.approved, api=HfApi())
    print(json.dumps(got | ({"files": len(got["files"])} if "files" in got else {}), indent=2))
    return 1 if got.get("unequal") else 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("campaign", "datasets", "scaffold"):
        print("usage: python -m scripts.hf_jobs {campaign,datasets,scaffold} ...", file=sys.stderr)
        return 2
    cmd, rest = args[0], args[1:]
    from scripts.hf_jobs.hub_client import install_timeouts

    install_timeouts()  # every Hub call of the controller is bounded (HFU spec 13.4)
    if cmd == "campaign":
        from scripts.hf_jobs.driver import main as run  # the minimal driver is the controller (ADR-128)
    elif cmd == "datasets" and rest[:1] == ["record"]:
        run = _record  # ADR-132: the launcher injects the corpus policy; datasets.py stays taxonomy-blind
    elif cmd == "datasets" and rest[:1] == ["upload"]:
        run = _upload
    elif cmd == "datasets":
        from scripts.hf_jobs.datasets import main as run
    else:
        from scripts.hf_jobs.scaffold import main as run
    return int(run(rest) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
