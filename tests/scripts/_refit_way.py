"""The way of a refit after its launch (ADR-130): the result of a fit, `verify`, `adopt`.

`adopt` needs the commit of the launch, so a result that `verify` cannot pass costs a new commit and a new fit. The
parity test of each trainer of a shipped model gives its toy result to :func:`assert_adoptable`, and ``test_adopt.py``
holds that each job has such a test.
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import sys

from scripts._provenance import git_provenance
from scripts.hf_jobs import adopt as A
from scripts.hf_jobs import campaign as C
from scripts.hf_jobs import manifest as M
from scripts.hf_jobs.registry import adapter_for

REPO = pathlib.Path(__file__).resolve().parents[2]

#: The manifest lines that a toy corpus cannot match: its dataset, its matches and its providers.
_CORPUS_LINE = re.compile(r'^(dataset|corpus) = .*\n|^".*(n_games|n_matches|providers|provider_list)" = .*\n', re.M)


def refit_instances(commit: str = "c" * 40) -> list[tuple[C.Campaign, C.Instance]]:
    """Each fit of the campaign file that has an artifact in the manifest, with the campaign of that fit alone."""
    c, man = C.load_campaign(REPO / "scripts/hf_jobs/campaigns/refit.toml"), M.load()
    fits = [i for i in C.instances(c, commit) if A.artifacts_for(i, man)]
    return [(C.select_jobs(c, f"{i.job}-{i.tier}/{i.variant}"), i) for i in fits]


def _run(argv, **kw):
    """The load check runs for real; a toy model has no head-to-head, and a refit only reports that one."""
    if "-c" in argv:
        return subprocess.run([sys.executable, *argv[1:]], **kw)  # noqa: S603 -- the loader call of `load_check`
    return subprocess.CompletedProcess(argv, 1, "", "no head-to-head on toy data")


def _repo(root: pathlib.Path, wheels: list[str]) -> M.Manifest:
    """A git repository with the real manifest (without the corpus lines), cards and bundles of ``wheels``."""
    from tests.scripts.hf_jobs.test_adopt import _git

    shutil.copytree(REPO / "docs/artifacts", root / "docs/artifacts")
    shutil.copytree(REPO / "docs/huggingface/model-cards", root / "docs/huggingface/model-cards")
    for path in wheels:
        shutil.copytree(REPO / path, root / path)
    toml = root / "docs/artifacts/manifest.toml"
    toml.write_text(_CORPUS_LINE.sub("", toml.read_text(encoding="utf-8")), encoding="utf-8")
    for args in (("init", "-q"), ("add", "-A"), ("commit", "-q", "-m", "toy")):
        _git(root, *args)
    return M.load(toml)


def _filled(metrics: dict, shipped: pathlib.Path) -> dict:
    """``metrics`` with the shipped number of each provider that the toy corpus has no match of (the cards show it)."""
    old = json.loads((shipped / "metrics.json").read_text(encoding="utf-8"))
    return {k: {**old.get(k, {}), **v} if "provider" in k and isinstance(v, dict) else v for k, v in metrics.items()}


def assert_adoptable(module: str, out: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """The toy result ``out`` of ``module`` passes `verify` in the mode ``refit`` and `adopt` takes
    it; with one acceptance gate that fails, `verify` refuses it. Real data decides the verdict of each gate, so the
    toy's own verdicts do not count here."""
    commit = git_provenance()["commit"]
    # one metrics.json per artifact: at the top of a flat output, in each folder of a job with more than one bundle
    names = sorted(p.relative_to(out).as_posix() for p in out.rglob("metrics.json"))
    docs = {n: json.loads((out / n).read_text(encoding="utf-8")) for n in names}
    gates = docs[names[0]]["acceptance"]
    assert gates and all(isinstance(v, bool) for v in gates.values())
    assert all(d["acceptance"].keys() == gates.keys() for d in docs.values())
    adapter = adapter_for(module.partition("train_")[2])
    named = adapter.time_sources  # with them stand the rows left out
    assert all(d.get("time_sources") == (named and list(named)) for d in docs.values())
    tier = docs[names[0]].get("shipped_variant")
    c, inst = next((c, i) for c, i in refit_instances(commit) if i.module == module and tier in (None, i.tier))
    for d in docs.values():
        assert d.get("estimated_positions") == adapter.estimates_for(d.get("variant", "default"))
    targets = A.artifacts_for(inst, M.load())
    assert names == sorted({f"{a.output_dir}/metrics.json" if a.output_dir else "metrics.json" for a in targets})
    wheels = [a.path for a in targets if a.kind == "wheel"]
    man = _repo(tmp_path / "repo", wheels)
    if wheels and names == ["metrics.json"]:
        docs = {"metrics.json": _filled(docs["metrics.json"], REPO / wheels[0])}
    staging = tmp_path / "staging"
    fresh = A._artifact_dir(staging, inst.id)
    shutil.copytree(out, fresh)
    A._record_path(staging, inst.id).write_text("{}", encoding="utf-8")

    def verify(**verdicts: bool) -> dict:
        for name, doc in docs.items():
            doc = {**doc, "acceptance": {**dict.fromkeys(gates, True), **verdicts}}
            (fresh / name).write_text(json.dumps(doc), encoding="utf-8")
        row = A._verify_one(inst, 1, 1, commit=commit, staging=staging, man=man, observed={}, run=_run, mode="refit")
        assert row is not None
        return row

    for gate in gates:
        assert verify(**{gate: False})["ok"] is False, gate
    good = verify()
    assert good["ok"] is True, good
    report = {"commit": commit, "campaign": c.name, "mode": "refit", "instances": {inst.id: good}}
    (staging / "verify.json").write_text(json.dumps(report), encoding="utf-8")
    clean = {"commit": commit, "dirty": False, "tree_state": "clean", "dirty_files": []}
    done = A.adopt(c, commit, staging=staging, git=lambda: clean, root=tmp_path / "repo", gate=False)
    assert sorted(done["adopted"]) == sorted(a.id for a in targets)
