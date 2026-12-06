"""ADR-128: the toy corpora are byte-deterministic and use the staged layout an HF job reads."""

from __future__ import annotations

import hashlib
import pathlib

import pytest

from scripts._toy_corpora import TOY_GENERATION, build_flat_corpus, build_pergame_corpus


def _digest(root) -> dict[str, str]:
    files = (p for p in sorted(root.rglob("*")) if p.is_file())
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def test_flat_corpus_is_byte_deterministic_and_staged_shaped(tmp_path):
    a = build_flat_corpus(tmp_path / "a", n_games=3, providers=("skillcorner", "sportec"), seed=4)
    b = build_flat_corpus(tmp_path / "b", n_games=3, providers=("skillcorner", "sportec"), seed=4)
    assert _digest(a) == _digest(b)
    names = set(_digest(a))
    assert f"shards/{TOY_GENERATION}/skillcorner__100.parquet" in names
    assert "_actions/sportec__101.parquet" in names and "home_teams.json" in names
    other = build_flat_corpus(tmp_path / "c", n_games=3, providers=("skillcorner", "sportec"), seed=5)
    assert _digest(other) != _digest(a)


def test_pergame_corpus_is_byte_deterministic(tmp_path):
    a = build_pergame_corpus(tmp_path / "a", n_games=2, provider="gradientsports")
    b = build_pergame_corpus(tmp_path / "b", n_games=2, provider="gradientsports")
    assert _digest(a) == _digest(b)
    assert {"gradientsports-100/frames.parquet", "gradientsports-101/shots.parquet"} <= set(_digest(a))


# ---- fixture fidelity, measured on what the builders WRITE (Reviewer B CCHC-IMPL-15) --------------------


class _LocalFs:
    """`HfFileSystem.open` over a local toy dataset, so the toy is measured by the SAME `measure_id_kinds`
    that measured the staged data into the lock."""

    def __init__(self, root):
        self.root = root

    def open(self, path, mode="rb"):
        rel = path.split("@local/", 1)[1]
        p = self.root / rel
        if not p.is_file():
            raise FileNotFoundError(rel)
        return open(p, mode)


def _toy_rec(root):
    from scripts._driver_sources import staged_flat_refs, staged_pergame_refs

    if (root / "shards").is_dir():
        refs = staged_flat_refs(root.parent, root.name)
        return {"kind": "flat_tc3", "generation": TOY_GENERATION, "units": [{"stem": r.stem} for r in refs]}
    refs = staged_pergame_refs(root.parent, root.name)
    return {"kind": "pergame", "units": [{"stem": r.stem, "source_provider": r.source_provider} for r in refs]}


def _campaign_datasets_by_module() -> dict[str, set[str]]:
    from scripts._toml import load_toml
    from scripts.hf_jobs.registry import spec_for

    out: dict[str, set[str]] = {}
    for job in load_toml(pathlib.Path("scripts/hf_jobs/campaigns/cycle1.toml"))["jobs"]:
        spec = spec_for(job["job"])
        module = getattr(spec, "pipeline", "") or getattr(spec, "module", "")
        out.setdefault(module, set()).add(job["dataset"])
    return out


def _staged_modules() -> list[str]:
    from scripts._toy_corpora import TOY_BUILDERS
    from scripts.hf_jobs import datasets as D

    flat = {n for n, d in D.declared().items() if d.kind != "statsbomb_open"}
    return sorted(m for m, ds in _campaign_datasets_by_module().items() if m in TOY_BUILDERS and ds & flat)


@pytest.mark.parametrize("module", _staged_modules())
def test_every_toy_writes_the_locked_id_kinds_and_mixes_them_where_the_campaign_does(module, tmp_path):
    from scripts._toy_corpora import PROVIDER_ID_KIND, build_toy_for
    from scripts.hf_jobs import datasets as D

    locked = {}
    for name in _campaign_datasets_by_module()[module]:
        locked.update(D.locked(name).get("provider_id_kinds") or {})
    data = build_toy_for(module, tmp_path / "data")
    written: dict[str, str] = {}
    for root in sorted(p for p in data.iterdir() if p.is_dir() and not p.name.startswith(".")):
        written.update(D.measure_id_kinds(root.name, _toy_rec(root), repo="toy", revision="local", fs=_LocalFs(root)))
    assert written, f"{module}: the toy wrote no staged unit"
    for provider, kind in written.items():
        assert kind == PROVIDER_ID_KIND[provider], (module, provider, kind)  # what the builder really wrote
    if len(set(locked.values())) > 1:  # the campaign's data mixes id kinds: the toy must, too
        assert set(written.values()) >= set(locked.values()), (module, written, locked)


def test_the_coordination_toy_writes_each_providers_id_kind_and_mixes_them(tmp_path):
    """The TF-58 corpus holds integer ids (Gradient Sports) beside string ids, so the coordination toy must: on a toy
    of ONE id kind the corpus combine lost no id, and the loss showed only on the full corpus (owner ruling 40). The
    campaign's dataset has no lock record yet, so the expected kinds are `PROVIDER_ID_KIND`'s alone."""
    from scripts._toy_corpora import PROVIDER_ID_KIND, _coordination_toy
    from scripts.hf_jobs import datasets as D

    root = _coordination_toy(tmp_path / "data") / "toycoord"
    written = D.measure_id_kinds("toycoord", _toy_rec(root), repo="toy", revision="local", fs=_LocalFs(root))
    assert written == {p: PROVIDER_ID_KIND[p] for p in ("gradientsports", "idsse", "skillcorner")}
    assert set(written.values()) == {"int", "str"}


#: The toy datasets of RAW provider files: no staged id column to measure (the raw readers type the ids).
_RAW_TOYS = {"toyg1raw", "toys1raw", "toygsraw", "toygdraw"}


@pytest.mark.slow  # every toy builder runs once (ADR-023: expensive and invariant; the slow job runs it)
def test_every_toy_builder_writes_each_providers_id_kind(tmp_path):
    """Owner ruling 64: EVERY toy builder's staged units carry the id types their provider stages
    (`PROVIDER_ID_KIND`), one kind per provider. The gate above reads the modules of one campaign file; the
    coordination toy was outside it, wrote one id type for every provider, and hid an id loss that showed only on the
    full corpus (owner ruling 40). A survey then found four more toys outside it that broke the rule."""
    import re

    from scripts._toy_corpora import PROVIDER_ID_KIND, TOY_BUILDERS
    from scripts.hf_jobs import datasets as D

    wrong: dict[tuple[str, str], object] = {}
    raw: set[str] = set()
    measured = 0
    for key in sorted(TOY_BUILDERS):
        data = TOY_BUILDERS[key](tmp_path / re.sub(r"[^A-Za-z0-9_]", "_", key))
        if not data.is_dir():  # a builder whose toy is its session's environment, not a folder
            continue
        for root in sorted(q for q in data.iterdir() if q.is_dir() and not q.name.startswith((".", "_"))):
            try:
                written = D.measure_id_kinds(root.name, _toy_rec(root), repo="toy", revision="local", fs=_LocalFs(root))
            except ValueError as exc:  # a provider whose id columns are not of ONE kind
                if str(exc).endswith(": []"):
                    raw.add(root.name)  # no id column in any footer
                else:
                    wrong[(key, root.name)] = str(exc)
                continue
            measured += bool(written)
            if bad := {q: k for q, k in written.items() if k != PROVIDER_ID_KIND[q]}:
                wrong[(key, root.name)] = bad
    assert wrong == {}
    assert raw == _RAW_TOYS  # exact: a new raw toy is named here, and none of these gains id columns unseen
    assert measured >= 40  # the gate measured the staged toys (46 datasets when ruling 64 landed), not nothing
