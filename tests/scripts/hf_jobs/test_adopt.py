"""`adopt` (ADR-128 spec 5.7): the five expectations, the ADR-037 guards, the allowlisted diff, rehydration
of a public bundle, idempotence. Fakes only: every side effect is injected or confined to a temp git repo."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from scripts._stages import _dataset_identity
from scripts.hf_jobs import adopt as A
from scripts.hf_jobs import manifest as M
from scripts.hf_jobs.datasets import expected_identity, locked
from scripts.hf_jobs.identity import artifact_identity

C = "c" * 40
MAN = M.load()


def _record(dataset: str, revision: str | None = None) -> dict:
    """A job record whose dataset identity is the form a job writes (`_stages._dataset_identity`)."""
    ident = _dataset_identity({"dataset": dataset}, None)
    assert ident is not None
    if revision:
        ident["revision"] = revision
    return {"token_inputs": {"extract": {"dataset": ident}, "fit": {}}}


def _public_xshot(d: Path, *, commit: str = C, tier: str = "public", digest: dict | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    meta = {"training_commit": commit, "shipped_variant": tier, "provider_list": ["idsse", "skillcorner"]}
    metrics = {
        "shipped_variant": tier,
        "reproducibility": "public",
        **(digest or expected_identity("xshot17", "pergame")),
    }
    (d / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return d


# ---- step 4: exactly the five expectations ----------------------------------------------------------


def test_a_compliant_public_artifact_has_no_violation(tmp_path):
    assert (
        A.expectation_violations(MAN.artifacts["xshot_default"], _public_xshot(tmp_path / "f"), _record("xshot17"), C)
        == []
    )


def test_refuses_a_training_commit_other_than_the_campaign_commit(tmp_path):
    bad = A.expectation_violations(
        MAN.artifacts["xshot_default"], _public_xshot(tmp_path / "f", commit="d" * 40), _record("xshot17"), C
    )
    assert any("training_commit" in v for v in bad)


def test_refuses_a_dataset_revision_other_than_the_pinned_one(tmp_path):
    bad = A.expectation_violations(
        MAN.artifacts["xshot_default"], _public_xshot(tmp_path / "f"), _record("xshot17", "0" * 40), C
    )
    assert any("read dataset xshot17" in v for v in bad)


def test_refuses_a_corpus_digest_or_n_other_than_the_staging_record(tmp_path):
    wrong = {"corpus_match_ids_sha256": "0" * 64, "corpus_n_matches": 17}
    bad = A.expectation_violations(
        MAN.artifacts["xshot_default"], _public_xshot(tmp_path / "f", digest=wrong), _record("xshot17"), C
    )
    assert any("corpus" in v for v in bad)
    wrong_n = {**expected_identity("xshot17", "pergame"), "corpus_n_matches": 16}
    bad = A.expectation_violations(
        MAN.artifacts["xshot_default"], _public_xshot(tmp_path / "g", digest=wrong_n), _record("xshot17"), C
    )
    assert any("corpus" in v for v in bad)


def test_refuses_a_shipped_tier_other_than_the_expected_tier(tmp_path):
    bad = A.expectation_violations(
        MAN.artifacts["xshot_default"], _public_xshot(tmp_path / "f", tier="sc_extended"), _record("xshot17"), C
    )
    assert any("expected shipped arm" in v for v in bad)  # ADR-132: an entry without shipped_arm reads its tier


def test_an_owner_artifact_is_checked_on_the_digest(tmp_path):
    d = tmp_path / "f"
    d.mkdir()
    (d / "metadata.json").write_text(
        json.dumps({"training_commit": C, "shipped_variant": "sc_extended"}), encoding="utf-8"
    )
    m = {"shipped_variant": "sc_extended", **expected_identity("xshot115", "pergame")}
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    a = MAN.artifacts["hub_xshot_sc_extended"]
    assert A.expectation_violations(a, d, _record("xshot115"), C) == []
    m["corpus_n_matches"] = 114
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    assert any("corpus" in v for v in A.expectation_violations(a, d, _record("xshot115"), C))


# ---- step 5: a public bundle is rehydrated AFTER its digest is verified -----------------------------


def test_a_public_bundle_gets_the_locked_public_ids(tmp_path):
    a = MAN.artifacts["xshot_default"]
    fresh = _public_xshot(tmp_path / "f")
    (fresh / "model.json").write_bytes(b"{}")
    A._bundle(a, fresh, tmp_path / "repo")
    m = json.loads((tmp_path / "repo" / a.path / "metrics.json").read_text(encoding="utf-8"))
    assert m["corpus_match_ids"] == locked("xshot17")["public_ids"]
    assert "corpus_match_ids_sha256" not in m
    owner = MAN.artifacts["ghost_default"]
    (fresh / "metrics.json").write_text(
        json.dumps({"corpus_match_ids_sha256": "x", "corpus_n_matches": 179}), encoding="utf-8"
    )
    A._bundle(owner, fresh, tmp_path / "repo")
    assert "corpus_match_ids" not in json.loads(
        (tmp_path / "repo" / owner.path / "metrics.json").read_text(encoding="utf-8")
    )


def test_a_widened_public_bundle_gets_its_dataset_locked_public_ids(tmp_path, monkeypatch):
    # Review B CW-IB-02 (spec 7.1, test 14): `_bundle` rehydrates from the dataset's LOCKED public_ids, not the
    # pinned 17. A widened public arm (here 3 units, GS included) differs from the pin; the default would refuse it.
    from scripts.hf_jobs import datasets as D

    a = MAN.artifacts["xshot_default"]
    widened = [["gradientsports", "3812"], ["idsse", "J03WMX"], ["skillcorner", "1886347"]]
    real_locked = D.locked

    def fake_locked(name):
        return {**real_locked(name), "public_ids": widened} if name == a.dataset else real_locked(name)

    monkeypatch.setattr(D, "locked", fake_locked)
    digest = {"corpus_match_ids_sha256": "d" * 64, "corpus_n_matches": 3}
    fresh = _public_xshot(tmp_path / "f", digest=digest)
    (fresh / "model.json").write_bytes(b"{}")
    A._bundle(a, fresh, tmp_path / "repo")
    m = json.loads((tmp_path / "repo" / a.path / "metrics.json").read_text(encoding="utf-8"))
    assert m["corpus_match_ids"] == widened
    assert "corpus_match_ids_sha256" not in m and "corpus_n_matches" not in m


# ---- guards + the allowlisted diff + idempotence (a temp git repo) ----------------------------------

_TOY_MANIFEST = """# toy manifest
[events.e1]
version = "9.9.9"
adr = "ADR-999"
title = "Toy re-fit"
basis = "on toys"
cite = ""

[[artifacts]]
id = "toy_wheel"
destination = "wheel:silly_kicks/_toy_weights/default"
job = "ghost_gk"
variant = "default"
tier = "owner"
certification = "owner"
training_commit = "{commit}"
commit_field = "metadata.json:training_commit"
refit_event = "e1"

[[artifacts]]
id = "toy_hub"
destination = "hub:silly-kicks/toy-v1"
job = "ghost_gk"
variant = "default"
tier = "owner"
certification = "owner"
training_commit = "{commit}"
commit_field = "metadata.json:training_commit"
refit_event = "e1"
card = "docs/huggingface/model-cards/toy-v1-model-card.md"
wheel_sibling = "toy_wheel"
hub_class = "GhostGkModel"
hub_role = "hf_only"
"""
_INST = "toy-cccccc-ghost_gk-owner/default"


_GIT = shutil.which("git") or "git"


def _git(root: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 -- fixed argv
        [_GIT, "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=root, check=True, capture_output=True
    )


_NOCOMMIT = """
[[artifacts]]
id = "toy_nocommit"
destination = "wheel:silly_kicks/_toy_weights/nocommit"
job = "ghost_gk"
variant = "default"
tier = "owner"
certification = "owner"
"""


def _toy_repo(tmp_path: Path, *, nocommit: bool = False) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    (root / "docs" / "artifacts").mkdir(parents=True)
    text = _TOY_MANIFEST.format(commit="a" * 40) + (_NOCOMMIT if nocommit else "")
    (root / "docs" / "artifacts" / "manifest.toml").write_text(text, encoding="utf-8")
    (root / "docs" / "artifacts" / "observed.json").write_text("{}\n", encoding="utf-8")
    w = root / "silly_kicks" / "_toy_weights" / "default"
    w.mkdir(parents=True)
    (w / "model.npz").write_bytes(b"old")
    (w / "metadata.json").write_text(json.dumps({"training_commit": "a" * 40}), encoding="utf-8")
    if nocommit:
        n = root / "silly_kicks" / "_toy_weights" / "nocommit"
        n.mkdir(parents=True)
        (n / "model.npz").write_bytes(b"old")
    cards = root / "docs" / "huggingface" / "model-cards"
    cards.mkdir(parents=True)
    note = "In silly-kicks 9.9.9 the wheel's bundled `default` was re-fit on toys (`training_commit=aaaaaaa`)."
    refit = "This Hub artifact was last re-fit in silly-kicks 9.9.9 (ADR-999, `training_commit=aaaaaaa`)."
    (cards / "toy-v1-model-card.md").write_text(
        f"# toy\n\n<!-- generated:hub_note -->{note}<!-- /generated:hub_note --> "
        f"<!-- generated:hub_refit -->{refit}<!-- /generated:hub_refit --> Prose.\n",
        encoding="utf-8",
    )
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "toy")
    staging = tmp_path / "staging"
    fresh = staging / _INST
    fresh.mkdir(parents=True)
    (fresh / "model.npz").write_bytes(b"new")
    (fresh / "metadata.json").write_text(json.dumps({"training_commit": C}), encoding="utf-8")
    (fresh / "metrics.json").write_text(json.dumps({"cv_mae_euclidean_mean": 1.1}), encoding="utf-8")
    verify = {
        "commit": C,
        "campaign": "toy",
        "instances": {
            _INST: {
                "ok": True,
                "certification": {"ok": True, "basis": "cv_parity"},
                "artifacts": {
                    "toy_wheel": {"violations": []},
                    "toy_hub": {"violations": []},
                    **({"toy_nocommit": {"violations": []}} if nocommit else {}),
                },
            }
        },
    }
    verify["manifest_sha256"] = A.manifest_sha256(root / "docs" / "artifacts" / "manifest.toml")
    (staging / "verify.json").write_text(json.dumps(verify), encoding="utf-8")
    return root, staging


class _Campaign:
    name = "toy"
    adopt = True  # a campaign that adopts (refit 4.144.0: the attribution run sets False)


def _clean() -> dict:
    return {"commit": C, "dirty": False, "tree_state": "clean", "dirty_files": []}


def test_adopt_refuses_a_dirty_tree_and_a_foreign_head(tmp_path):
    root, staging = _toy_repo(tmp_path)
    dirty = {**_clean(), "dirty": True, "tree_state": "dirty", "dirty_files": ["x.py"]}
    with pytest.raises(A.AdoptionRefusedError, match="clean tree"):
        A.adopt(_Campaign(), C, staging=staging, git=lambda: dirty, root=root, gate=False)  # type: ignore[arg-type]
    with pytest.raises(A.AdoptionRefusedError, match="not the campaign commit"):
        A.adopt(_Campaign(), C, staging=staging, git=lambda: {**_clean(), "commit": "d" * 40}, root=root, gate=False)  # type: ignore[arg-type]


# ---- ADR-132 item 10: the expectation edit -----------------------------------------------------------------------


def _manifest(root: Path) -> Path:
    return root / "docs" / "artifacts" / "manifest.toml"


def _edit(root: Path, staging: Path, old: str, new: str) -> None:
    """Edit the toy manifest in the working tree; verify then ran on the edit (its sha256 goes in verify.json)."""
    text = _manifest(root).read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    _manifest(root).write_text(text.replace(old, new), encoding="utf-8")
    v = json.loads((staging / "verify.json").read_text(encoding="utf-8"))
    v["manifest_sha256"] = A.manifest_sha256(_manifest(root))
    (staging / "verify.json").write_text(json.dumps(v), encoding="utf-8")


def _dirty_manifest() -> dict:
    return {**_clean(), "dirty": True, "tree_state": "dirty", "dirty_files": ["docs/artifacts/manifest.toml"]}


_WHEEL_HEAD = 'id = "toy_wheel"\ndestination = "wheel:silly_kicks/_toy_weights/default"\njob = "ghost_gk"\n'
_EXPECTATION = 'shipped_arm = "sc_extended"\ncorpus = "digest"\nexpect = { shipped_variant = "sc_extended" }\n'
_WHEEL_FIELDS = 'variant = "default"\ntier = "owner"\ncertification = "owner"\n'
_TOY_TEXT = _TOY_MANIFEST.format(commit="a" * 40)
_HUB_ENTRY = _TOY_TEXT[_TOY_TEXT.index('\n[[artifacts]]\nid = "toy_hub"') :]  # the last entry, to its end
_NEW_ENTRY = (
    '\n[[artifacts]]\nid = "toy_new"\ndestination = "wheel:x"\njob = "ghost_gk"\nvariant = "full"\n'
    'tier = "owner"\ncertification = "owner"\n'
)


def test_the_expectation_edit_is_adopted_and_kept(tmp_path):
    root, staging = _toy_repo(tmp_path)
    _edit(root, staging, _WHEEL_HEAD, _WHEEL_HEAD + _EXPECTATION)
    camp: Any = _Campaign()
    A.adopt(camp, C, staging=staging, git=_dirty_manifest, root=root, gate=False, now="2026-10-18T00:00:00+00:00")
    a = M.load(_manifest(root)).artifacts["toy_wheel"]
    assert (a.shipped_arm, a.corpus, dict(a.expect)) == ("sc_extended", "digest", {"shipped_variant": "sc_extended"})
    assert a.training_commit == C


def test_a_certification_and_dataset_edit_is_adopted(tmp_path):
    root, staging = _toy_repo(tmp_path)
    edited = _WHEEL_FIELDS.replace('certification = "owner"', 'certification = "public"\ndataset = "tc3"')
    _edit(root, staging, _WHEEL_HEAD + _WHEEL_FIELDS, _WHEEL_HEAD + edited)
    out = A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]
    assert sorted(out["adopted"]) == ["toy_hub", "toy_wheel"]
    arts = M.load(_manifest(root)).artifacts
    assert (arts["toy_wheel"].certification, arts["toy_wheel"].dataset) == ("public", "tc3")
    assert arts["toy_wheel"].training_commit == C and arts["toy_hub"].training_commit == C


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        (_WHEEL_HEAD + _WHEEL_FIELDS, _WHEEL_HEAD + _WHEEL_FIELDS.replace('"default"', '"full"'), "field"),
        ('title = "Toy re-fit"', 'title = "Another re-fit"', "top-level"),
        ('hub_role = "hf_only"\n', 'hub_role = "hf_only"\n' + _NEW_ENTRY, "artifact list"),
        (_HUB_ENTRY, "", "artifact list"),
        ("# toy manifest\n", "# toy manifest\n" + _HUB_ENTRY.replace("\n", "", 1), "artifact list"),
        (_WHEEL_HEAD + _WHEEL_FIELDS, _WHEEL_HEAD + 'variant = "default"\ntier = "owner"\n', "removed"),
        (_WHEEL_HEAD, _WHEEL_HEAD + 'dataset = "no_such_dataset"\n', "dataset"),
        (_WHEEL_HEAD, _WHEEL_HEAD + 'shipped_arm = "everyone"\n', "domain"),
        (_WHEEL_HEAD, _WHEEL_HEAD + 'corpus = "all"\n', "domain"),
        (_WHEEL_HEAD, _WHEEL_HEAD + 'expect = { shipped_variant = "everyone" }\n', "domain"),
    ],
    ids=[
        "another field",
        "a top-level table",
        "the artifact list",
        "an artifact removed",
        "the artifacts reordered",
        "a removed field",
        "an undeclared dataset",
        "shipped_arm domain",
        "corpus domain",
        "expect domain",
    ],
)
def test_the_expectation_edit_refuses(tmp_path, old, new, match):
    root, staging = _toy_repo(tmp_path)
    if old == "# toy manifest\n":  # the reorder: the hub entry moves in front of the wheel entry
        text = _manifest(root).read_text(encoding="utf-8")
        _manifest(root).write_text(text.replace(_HUB_ENTRY, ""), encoding="utf-8")
    _edit(root, staging, old, new)
    edited = _manifest(root).read_bytes()
    with pytest.raises(A.AdoptionRefusedError, match=match):
        A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]
    assert _manifest(root).read_bytes() == edited  # the refusal leaves the operator's edit as it is


def test_the_expectation_edit_refuses_a_removed_expect_key(tmp_path):
    root, staging = _toy_repo(tmp_path)
    expect = 'expect = { shipped_variant = "public", reproducibility = "public" }\n'
    text = _manifest(root).read_text(encoding="utf-8").replace(_WHEEL_HEAD, _WHEEL_HEAD + expect)
    _manifest(root).write_text(text, encoding="utf-8")
    _git(root, "commit", "-q", "-am", "an entry with expect keys")
    _edit(root, staging, expect, 'expect = { shipped_variant = "public" }\n')
    with pytest.raises(A.AdoptionRefusedError, match="removed"):
        A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]


def test_the_expectation_edit_refuses_an_entry_the_campaign_does_not_produce(tmp_path):
    root, staging = _toy_repo(tmp_path)
    v = json.loads((staging / "verify.json").read_text(encoding="utf-8"))
    del v["instances"][_INST]["artifacts"]["toy_hub"]
    (staging / "verify.json").write_text(json.dumps(v), encoding="utf-8")
    _edit(root, staging, 'hub_role = "hf_only"\n', 'hub_role = "hf_only"\nshipped_arm = "public"\n')
    with pytest.raises(A.AdoptionRefusedError, match="not produced"):
        A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("other", ["docs/artifacts/observed.json", "stray.txt"], ids=["tracked", "untracked"])
def test_the_expectation_edit_refuses_another_changed_path(tmp_path, other):
    root, staging = _toy_repo(tmp_path)
    _edit(root, staging, _WHEEL_HEAD, _WHEEL_HEAD + _EXPECTATION)
    (root / other).write_text('{"mine": 1}\n', encoding="utf-8")
    with pytest.raises(A.AdoptionRefusedError, match="clean"):
        A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("sha", [None, "0" * 64], ids=["missing", "another manifest"])
def test_adopt_refuses_a_verify_json_without_the_manifest_it_checked(tmp_path, sha):
    root, staging = _toy_repo(tmp_path)
    v = json.loads((staging / "verify.json").read_text(encoding="utf-8"))
    v.pop("manifest_sha256")
    if sha is not None:
        v["manifest_sha256"] = sha
    (staging / "verify.json").write_text(json.dumps(v), encoding="utf-8")
    with pytest.raises(A.AdoptionRefusedError, match="manifest_sha256"):
        A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False)  # type: ignore[arg-type]
    assert _porcelain(root) == ""  # the refusal writes nothing


def test_a_write_phase_failure_restores_the_tree_and_keeps_the_edit(tmp_path, monkeypatch):
    root, staging = _toy_repo(tmp_path)
    _edit(root, staging, _WHEEL_HEAD, _WHEEL_HEAD + _EXPECTATION)
    edited = _manifest(root).read_bytes()

    def _fail(*_a, **_k):
        (root / "silly_kicks" / "_toy_weights" / "default" / "model.npz").write_bytes(b"half-written")
        (root / "silly_kicks" / "_toy_weights" / "default" / "new.bin").write_bytes(b"new")  # a file the phase adds
        _manifest(root).write_text("broken", encoding="utf-8")
        raise RuntimeError("write phase failed")

    monkeypatch.setattr(A, "_write_phase", _fail)
    with pytest.raises(RuntimeError, match="write phase failed"):
        A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]
    assert _manifest(root).read_bytes() == edited
    assert (root / "silly_kicks" / "_toy_weights" / "default" / "model.npz").read_bytes() == b"old"
    assert _porcelain(root).splitlines() == [" M docs/artifacts/manifest.toml"]  # the added file is gone too


def test_verify_records_the_manifest_sha256(tmp_path):
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/tf46_refit.toml"))
    (tmp_path / "staging").mkdir()
    rep = A.verify(c, C, staging=tmp_path / "staging", run=lambda *a, **k: None)
    assert rep["manifest_sha256"] == A.manifest_sha256(M.MANIFEST)


def test_the_manifest_sha256_ignores_the_training_commit(tmp_path):
    root, _staging = _toy_repo(tmp_path)
    before = A.manifest_sha256(_manifest(root))
    text = _manifest(root).read_text(encoding="utf-8").replace("a" * 40, "b" * 40)
    _manifest(root).write_text(text, encoding="utf-8")
    assert A.manifest_sha256(_manifest(root)) == before
    _manifest(root).write_text(text.replace('"Toy re-fit"', '"Toy"'), encoding="utf-8")
    assert A.manifest_sha256(_manifest(root)) != before


def test_adopted_artifact_names_its_run_commit(tmp_path):
    """Every adopted artifact names the commit of the run that made it, in the manifest and in its bundle."""
    root, staging = _toy_repo(tmp_path)
    out = A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False, now="2026-10-18T00:00:00+00:00")  # type: ignore[arg-type]
    man = M.load(_manifest(root))
    for aid in out["adopted"]:
        a = man.artifacts[aid]
        assert a.training_commit == C, aid
        if a.kind == "wheel":
            file, _, key = (a.commit_field or "").partition(":")
            assert json.loads((root / a.path / file).read_text(encoding="utf-8"))[key] == C, aid
    assert sorted(out["adopted"]) == ["toy_hub", "toy_wheel"]


def test_adopt_refuses_an_instance_that_did_not_verify(tmp_path):
    root, staging = _toy_repo(tmp_path)
    v = json.loads((staging / "verify.json").read_text(encoding="utf-8"))
    v["instances"][_INST]["ok"] = False
    (staging / "verify.json").write_text(json.dumps(v), encoding="utf-8")
    with pytest.raises(A.AdoptionRefusedError, match="did not verify"):
        A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False)  # type: ignore[arg-type]


def test_adopt_refuses_a_staging_dir_inside_the_repo(tmp_path):
    root, _staging = _toy_repo(tmp_path)
    with pytest.raises(A.AdoptionRefusedError, match="inside the repo"):
        A.adopt(_Campaign(), C, staging=root / "staging", git=_clean, root=root, gate=False)  # type: ignore[arg-type]


def test_adopt_writes_only_allowlisted_paths_and_is_idempotent(tmp_path):
    root, staging = _toy_repo(tmp_path)
    out = A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False, now="2026-10-18T00:00:00+00:00")  # type: ignore[arg-type]
    status = subprocess.run(  # noqa: S603 -- fixed argv
        [_GIT, "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    changed = {line[3:].strip() for line in status.splitlines()}
    assert changed == {
        "silly_kicks/_toy_weights/default/model.npz",
        "silly_kicks/_toy_weights/default/metadata.json",
        "silly_kicks/_toy_weights/default/metrics.json",
        "docs/artifacts/manifest.toml",
        "docs/artifacts/observed.json",
        "docs/huggingface/model-cards/toy-v1-model-card.md",
    }
    assert sorted(out["adopted"]) == ["toy_hub", "toy_wheel"]
    assert out["next"] == "commit gate: owner approval required"
    # spec INV-9 / 5.7 step 6: training_commit is copied from the campaign record AFTER verification; the
    # human-written manifest keeps every other byte
    man = M.load(root / "docs" / "artifacts" / "manifest.toml")
    assert man.artifacts["toy_wheel"].training_commit == C == man.artifacts["toy_hub"].training_commit
    text = (root / "docs" / "artifacts" / "manifest.toml").read_text(encoding="utf-8")
    assert text == _TOY_MANIFEST.format(commit=C)
    card = (root / "docs/huggingface/model-cards/toy-v1-model-card.md").read_text(encoding="utf-8")
    assert f"`training_commit={C[:7]}`" in card and "aaaaaaa" not in card and card.endswith(" Prose.\n")
    observed = json.loads((root / "docs/artifacts/observed.json").read_text(encoding="utf-8"))
    assert set(observed) == {"toy_wheel", "toy_hub"}
    assert observed["toy_wheel"]["campaign"] == "toy@ccccccc"
    assert set(observed["toy_wheel"]) == {"sha256", "metrics_summary", "env", "campaign", "adopted_at"}
    assert (staging / "CHANGELOG-draft.md").is_file()
    # HFU spec 18.3: a re-run over the UNCOMMITTED adoption refuses at the root status and writes nothing
    with pytest.raises(A.AdoptionRefusedError, match="root tree is not clean"):
        A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False)  # type: ignore[arg-type]
    assert _porcelain(root) == status
    # over the committed adoption the write phase is a fixed point (each adopted_at keeps its date)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "adopted")
    again = A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False, now="2026-10-19T00:00:00+00:00")  # type: ignore[arg-type]
    assert again["written"] == []


def test_adopt_fails_on_a_path_outside_the_allowlist(tmp_path, monkeypatch):
    """Anti-vacuity for the ADR-037 diff guard: a stray write is reported."""
    root, staging = _toy_repo(tmp_path)
    real = M.render_card

    def leaky(path, man=None, *, card_id=None):
        (root / "scripts").mkdir(exist_ok=True)
        (root / "scripts" / "stray.py").write_text("x = 1\n", encoding="utf-8")
        return real(path, man, card_id=card_id)

    monkeypatch.setattr(M, "render_card", leaky)
    with pytest.raises(A.AdoptionRefusedError, match="outside the allowlist"):
        A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False)  # type: ignore[arg-type]
    assert _porcelain(root) == ""  # HFU spec 18.3: the refusal rolled every write back, the stray file included


def _porcelain(root: Path) -> str:
    return subprocess.run(  # noqa: S603 -- fixed argv
        [_GIT, "status", "--porcelain", "--untracked-files=all"], cwd=root, capture_output=True, text=True, check=True
    ).stdout


# ---- HFU spec 18.2/18.3: no manifest commit without a commit_field; a refusal leaves the tree as found ----------


def test_adopt_writes_no_manifest_commit_for_an_artifact_without_a_commit_field(tmp_path):
    root, staging = _toy_repo(tmp_path, nocommit=True)
    out = A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False, now="2026-10-18T00:00:00+00:00")  # type: ignore[arg-type]
    assert "toy_nocommit" in out["adopted"]
    text = (root / "docs" / "artifacts" / "manifest.toml").read_text(encoding="utf-8")
    assert text == _TOY_MANIFEST.format(commit=C) + _NOCOMMIT  # its entry unchanged byte for byte
    observed = json.loads((root / "docs/artifacts/observed.json").read_text(encoding="utf-8"))
    assert observed["toy_nocommit"]["campaign"] == "toy@ccccccc"


def _failing_bundle(exc: BaseException):
    def bundle(a, fresh, root):
        d = root / a.path
        (d / "model.npz").write_bytes(b"partial")  # a tracked file changed
        (d / "metadata.json").unlink()  # a tracked file deleted
        (d / "new.bin").write_bytes(b"x")  # a new file
        raise exc

    return bundle


@pytest.mark.parametrize("exc", [RuntimeError("boom"), KeyboardInterrupt()], ids=["error", "keyboard interrupt"])
def test_a_failure_in_the_write_phase_restores_the_tree(tmp_path, monkeypatch, exc):
    root, staging = _toy_repo(tmp_path)
    monkeypatch.setattr(A, "_bundle", _failing_bundle(exc))
    with pytest.raises(type(exc)) as info:
        A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False)  # type: ignore[arg-type]
    assert info.value is exc  # the original exception, unchanged
    assert _porcelain(root) == ""
    w = root / "silly_kicks" / "_toy_weights" / "default"
    assert (w / "model.npz").read_bytes() == b"old" and (w / "metadata.json").is_file() and not (w / "new.bin").exists()


def _pre_existing(root: Path) -> dict[str, bytes]:
    (root / "docs" / "artifacts" / "observed.json").write_text(
        '{"mine": 1}' + "\n", encoding="utf-8"
    )  # uncommitted edit
    (root / "notes.txt").write_text("my work" + "\n", encoding="utf-8")  # an untracked file
    return {p: (root / p).read_bytes() for p in ("docs/artifacts/observed.json", "notes.txt")}


def _dirty() -> dict:
    return {**_clean(), "dirty": True, "tree_state": "dirty", "dirty_files": ["notes.txt"]}


@pytest.mark.parametrize(
    ("git", "match"),
    [(_clean, "root tree is not clean"), (_dirty, "clean tree")],
    ids=["provenance clean, root dirty", "provenance dirty"],
)
def test_an_entry_refusal_keeps_uncommitted_work(tmp_path, git, match):
    root, staging = _toy_repo(tmp_path)
    mine = _pre_existing(root)
    with pytest.raises(A.AdoptionRefusedError, match=match):
        A.adopt(_Campaign(), C, staging=staging, git=git, root=root, gate=False)  # type: ignore[arg-type]
    assert {p: (root / p).read_bytes() for p in mine} == mine


def test_a_failed_restore_names_the_path(tmp_path, monkeypatch):
    root, staging = _toy_repo(tmp_path)
    monkeypatch.setattr(A, "_bundle", _failing_bundle(RuntimeError("boom")))

    def run(argv, **kw):
        if argv[:2] == ["git", "checkout"]:
            raise subprocess.CalledProcessError(1, argv)
        return subprocess.run(argv, **kw)  # noqa: S603 -- the caller's argv

    with pytest.raises(A.AdoptionRollbackError, match=r"model\.npz") as info:
        A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False, run=run)  # type: ignore[arg-type]
    assert isinstance(info.value, A.AdoptionRefusedError) and str(info.value.__cause__) == "boom"
    assert not (root / "silly_kicks" / "_toy_weights" / "default" / "new.bin").exists()  # every path was attempted


def test_an_interrupted_gate_keeps_the_adoption(tmp_path, monkeypatch):
    root, staging = _toy_repo(tmp_path)

    def gate(run, root, tests):
        raise KeyboardInterrupt

    monkeypatch.setattr(A, "_local_gate", gate)
    with pytest.raises(KeyboardInterrupt):
        A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=True)  # type: ignore[arg-type]
    assert "silly_kicks/_toy_weights/default/model.npz" in _porcelain(root)


def test_every_registry_trainer_has_a_loader():
    from scripts.hf_jobs.registry import REGISTRY

    assert set(REGISTRY) == set(A.LOADERS)


# ---- bootstrap_observed (plan Task 20): the observed fields of the artifacts that ship today -------


class _FakeHub:
    """``hf_hub_download`` over an in-memory repo; a missing file raises like the Hub does."""

    def __init__(self, tmp: Path, files: dict[str, bytes]):
        self.tmp, self.files, self.asked = tmp, files, []

    def hf_hub_download(self, *, repo_id: str, filename: str, repo_type: str, revision: str | None = None) -> str:
        from huggingface_hub.errors import EntryNotFoundError

        self.asked.append((repo_id, filename, repo_type))
        self.revisions = [*getattr(self, "revisions", []), revision]
        if filename not in self.files:
            raise EntryNotFoundError(f"{repo_id}/{filename}")
        p = self.tmp / "hub" / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.files[filename])
        return str(p)


def _bootstrap_world(tmp_path: Path, monkeypatch, *, hub_commit: str = "a" * 40) -> tuple[Path, _FakeHub]:
    """The toy repo as the shipped state: its manifest, wheel bundle and observed.json replace the real ones."""
    root, _staging = _toy_repo(tmp_path)
    w = root / "silly_kicks" / "_toy_weights" / "default"
    metrics = {"cv_mae_euclidean_mean": 1.0, "env": {"python": "3.12"}}
    (w / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    toy_manifest = root / "docs" / "artifacts" / "manifest.toml"
    real_load = M.load
    monkeypatch.setattr(M, "load", lambda path=toy_manifest: real_load(path))
    monkeypatch.setattr(M, "REPO_ROOT", root)
    monkeypatch.setattr(M, "OBSERVED", root / "docs" / "artifacts" / "observed.json")
    monkeypatch.setattr(A, "REPO_ROOT", root)
    files = {"metadata.json": json.dumps({"training_commit": hub_commit}).encode(), "SHA256SUMS": b"00  model.json\n"}
    return root, _FakeHub(tmp_path, files)


def test_bootstrap_observed_records_every_shipped_artifact(tmp_path, monkeypatch):
    root, hub = _bootstrap_world(tmp_path, monkeypatch)
    out = A.bootstrap_observed(api=hub, now="2026-10-19T00:00:00+00:00")
    assert set(out) == {"toy_wheel", "toy_hub"}
    wheel = root / "silly_kicks" / "_toy_weights" / "default"
    assert set(out["toy_wheel"]["sha256"]) == {"model.npz", "metadata.json", "metrics.json"}
    assert out["toy_wheel"]["sha256"] == artifact_identity(wheel)["files"]
    assert out["toy_wheel"]["env"] == {"python": "3.12"}
    # the Hub repo is only read; its missing metrics.json is recorded absent, not fatal
    assert sorted(f for _r, f, _t in hub.asked) == ["SHA256SUMS", "metadata.json", "metrics.json"]
    assert all(r == "silly-kicks/toy-v1" and t == "model" for r, _f, t in hub.asked)
    assert out["toy_hub"]["sha256"] == {k: hashlib.sha256(v).hexdigest() for k, v in sorted(hub.files.items())}
    assert out["toy_hub"]["metrics_summary"] == {} and out["toy_hub"]["env"] == {}
    assert {v["campaign"] for v in out.values()} == {"bootstrap (shipped before ADR-128)"}
    assert {v["adopted_at"] for v in out.values()} == {"2026-10-19T00:00:00+00:00"}
    assert json.loads((root / "docs/artifacts/observed.json").read_text(encoding="utf-8")) == out


def test_bootstrap_observed_refuses_a_shipped_artifact_that_misses_its_expectations(tmp_path, monkeypatch):
    root, hub = _bootstrap_world(tmp_path, monkeypatch, hub_commit="d" * 40)
    with pytest.raises(A.AdoptionRefusedError, match=r"toy_hub: metadata\.json:training_commit"):
        A.bootstrap_observed(api=hub, now="2026-10-19T00:00:00+00:00")
    assert (root / "docs/artifacts/observed.json").read_text(encoding="utf-8") == "{}\n"  # nothing written


def test_bootstrap_observed_reads_the_pinned_revision(tmp_path, monkeypatch):
    """Refit 4.144.0: a pinned repository is recorded at its release pin, never at ``main``; one without a
    pin reads as before (no revision)."""
    from silly_kicks.tracking import _ghost_gk
    from silly_kicks.tracking._hub_pins import HubPin

    _root, hub = _bootstrap_world(tmp_path, monkeypatch)
    A.bootstrap_observed(api=hub, write=False)
    assert set(hub.revisions) == {None}
    monkeypatch.setattr(_ghost_gk, "_HUB_PINS", {"silly-kicks/toy-v1": HubPin("p" * 40, "0" * 64)})
    hub.revisions = []
    A.bootstrap_observed(api=hub, write=False)
    assert hub.revisions and set(hub.revisions) == {"p" * 40}


def test_bootstrap_observed_without_write_leaves_the_file_alone(tmp_path, monkeypatch):
    root, hub = _bootstrap_world(tmp_path, monkeypatch)
    assert set(A.bootstrap_observed(api=hub, write=False)) == {"toy_wheel", "toy_hub"}
    assert (root / "docs/artifacts/observed.json").read_text(encoding="utf-8") == "{}\n"


# ---- HFU spec 14.4: the committed side of public CV parity; the pinned public builders --------------------


def test_committed_metrics_without_reference_raises(tmp_path, monkeypatch):
    """A wheel bundle with neither a ``metrics.json`` nor a ``cv_reference`` has no committed CV record."""
    import dataclasses

    (tmp_path / "w").mkdir()
    monkeypatch.setattr(A, "REPO_ROOT", tmp_path)
    a = dataclasses.replace(MAN.artifacts["expected_passing"], destination="wheel:w", cv_reference=None)
    with pytest.raises(A.AdoptionRefusedError, match="expected_passing"):
        A._committed_metrics(a, {})


def test_cv_reference_bare_path_and_key(tmp_path, monkeypatch):
    import dataclasses

    (tmp_path / "ref.json").write_text(json.dumps({"completion": {"ece": 0.5}, "x": 1}), encoding="utf-8")
    (tmp_path / "w").mkdir()
    monkeypatch.setattr(A, "REPO_ROOT", tmp_path)
    base = dataclasses.replace(MAN.artifacts["expected_passing"], destination="wheel:w")
    whole = A._committed_metrics(dataclasses.replace(base, cv_reference="ref.json"), {})
    assert whole == {"completion": {"ece": 0.5}, "x": 1}
    assert A._committed_metrics(dataclasses.replace(base, cv_reference="ref.json:completion"), {}) == {"ece": 0.5}
    (tmp_path / "w" / "metrics.json").write_text(json.dumps({"ece": 0.25}), encoding="utf-8")
    assert A._committed_metrics(dataclasses.replace(base, cv_reference="ref.json"), {}) == {"ece": 0.25}


def test_a_bundle_metrics_is_its_committed_cv_record():
    """HFU spec 18.7: the three artifacts that once named a ``cv_reference`` ship their own ``metrics.json``, which is
    their committed CV record; the shipped prose still matches it."""
    import re

    for aid in ("expected_passing", "match_outcome", "xsuccess"):
        a = MAN.artifacts[aid]
        own = json.loads((Path(a.path) / "metrics.json").read_text(encoding="utf-8"))
        assert A._committed_metrics(a, {}) == own, aid
    ep = A._committed_metrics(MAN.artifacts["expected_passing"], {})
    assert (round(ep["auc"], 3), round(ep["ece"], 3), round(ep["brier"], 3)) == (0.794, 0.006, 0.129)
    card = Path("silly_kicks/xsuccess/weights/MODEL_CARD.md").read_text(encoding="utf-8").splitlines()[17]
    m = re.search(r"AUC (\d\.\d+), Brier (\d\.\d+)", card)
    assert m is not None
    auc, brier = float(m.group(1)), float(m.group(2))
    xs = A._committed_metrics(MAN.artifacts["xsuccess"], {})
    assert (round(xs["auc"], 3), round(xs["brier"], 3)) == (auc, brier) == (0.895, 0.084)
    model = json.loads(Path("silly_kicks/match_outcome/weights/model.json").read_text(encoding="utf-8"))
    assert A._committed_metrics(MAN.artifacts["match_outcome"], {})["rho"] == model["rho"]


def test_bootstrap_observed_unchanged(tmp_path, monkeypatch):
    """bootstrap_observed never reads a ``cv_reference``: a wheel without metrics.json records ``{}``."""
    root, hub = _bootstrap_world(tmp_path, monkeypatch)
    man = root / "docs" / "artifacts" / "manifest.toml"
    text = man.read_text(encoding="utf-8")
    assert text.count('id = "toy_wheel"\n') == 1
    man.write_text(
        text.replace('id = "toy_wheel"\n', 'id = "toy_wheel"\ncv_reference = "ref.json"\n'), encoding="utf-8"
    )
    (root / "ref.json").write_text(json.dumps({"cv_mae_euclidean_mean": 9.0}), encoding="utf-8")
    (root / "silly_kicks" / "_toy_weights" / "default" / "metrics.json").unlink()
    out = A.bootstrap_observed(api=hub, now="2026-10-19T00:00:00+00:00", write=False)
    assert out["toy_wheel"]["metrics_summary"] == {}


def test_coverage_note_for_sb_open():
    rec = locked("sb_open")
    n, k = rec["identity"]["open"]["corpus_n_matches"], len(rec["competitions"])
    head = (
        f"committed artifact records no match ids; faithful-migration evidence: corpus_n_matches {n}, {k} competitions"
    )
    assert A.coverage_note(cv_ok=True) == f"{head}, CV parity ok"
    assert A.coverage_note(cv_ok=False) == f"{head}, CV parity FAIL"
    assert (n, k) == (3961, 80)


def _cycle1_instance(job: str, tier: str = "public", variant: str = "default"):
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/cycle1.toml"))
    return next(i for i in Camp.instances(c, C) if (i.job, i.tier, i.variant) == (job, tier, variant))


def _main_set_rows(path: Path, fresh: Path) -> None:
    """Eval rows and a fresh bundle that read with main's set (refit 4.144.0): the head-to-head's set check
    passes against a committed bundle with no record."""
    import pandas as pd

    from scripts.hf_jobs.headtohead import write_eval_rows

    write_eval_rows(
        pd.DataFrame({"f": [1.0], "_y": [1], "_group": ["a"]}),
        path,
        {"extract": {"params": {"detection_off": "gradientsports,skillcorner"}}},
    )
    (fresh / "metadata.json").write_text(json.dumps({"detection_off": ["gradientsports", "skillcorner"]}), "utf-8")


class _Run:
    """A fake ``subprocess.run`` (the load check): records argv and env, returns 0."""

    def __init__(self):
        self.calls = []

    def __call__(self, argv, **kw):
        import types

        self.calls.append((list(argv), kw.get("env")))
        return types.SimpleNamespace(returncode=0, stderr="", stdout="")


def _headtohead_artifact(staging: Path, fresh: Path, pair: dict, name: str = "h2h") -> None:
    """The retrieved artifact of the head-to-head job that scored ``fresh`` (owner ruling 24): ``pair`` and the sha256
    of each fresh file, in a head-to-head instance folder of ``staging``."""
    d = staging / "h2h-1111111-headtohead-public" / name
    d.mkdir(parents=True)
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(fresh.iterdir()) if f.is_file()}
    (d / "headtohead.json").write_text(json.dumps({**pair, "fresh": files}), encoding="utf-8")


def test_retrieve_saves_eval_rows_for_flat_tc3_public(tmp_path):
    import pandas as pd

    from scripts._stages import FileSet, LocalStore, write_result
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/cycle1.toml"))
    target = _cycle1_instance("xshot_occurrence")
    store = LocalStore(tmp_path / "bucket")
    rows = pd.DataFrame({"f": [1.0, 2.0], "_y": [0, 1], "_group": ["a", "b"]})
    write_result(store, "assemble/g1/_output", FileSet({"metrics.json": b"{}"}))
    write_result(store, "extract/g0/_output", rows)
    store.write_bytes("extract/g0/_inputs.json", b'{"params": {}}')  # every reduced stage records its inputs

    def plan_fn(inst, *, bucket):
        reduced = inst.id == target.id
        return {
            "output": "assemble",
            "stages": [
                {"name": "extract", "generation": "extract/g0", "reduced": reduced, "units": []},
                {"name": "assemble", "generation": "assemble/g1", "reduced": reduced},
            ],
        }

    out = A.retrieve(c, C, staging=tmp_path / "staging", plan_fn=plan_fn, store_fn=lambda _uri: store)
    assert set(out) == {target.id}
    saved = A._eval_rows_path(tmp_path / "staging", target.id)
    pd.testing.assert_frame_equal(pd.read_parquet(saved), rows)
    assert not (out[target.id] / saved.name).exists()  # beside the artifact, never inside it


# ---- HFU spec 14.9: retrieve and verify report progress; counters read in parallel ---------------------------


class _CountingStore:
    """A LocalStore that counts its reads and listings."""

    def __init__(self, root: Path):
        from scripts._stages import LocalStore

        self.inner, self.reads, self.listings = LocalStore(root), [], 0

    def read_bytes(self, rel):
        self.reads.append(rel)
        return self.inner.read_bytes(rel)

    def names(self, rel):
        self.listings += 1
        return self.inner.names(rel)

    def write_bytes(self, rel, data):
        self.inner.write_bytes(rel, data)


def _counter_fixture(tmp_path: Path):
    """12 units: 7 with counters, 2 excluded, 3 with neither (unrecorded)."""
    store = _CountingStore(tmp_path / "s")
    keys = [f"k{i:02d}" for i in range(12)]
    for i, k in enumerate(keys):
        if i < 7:
            store.write_bytes(f"g/{k}.counters.json", json.dumps({"n_events": i + 1, "n_frames": 10 * i}).encode())
        elif i < 9:
            store.write_bytes(f"g/{k}.excluded.json", json.dumps({"reason": "no_data"}).encode())
    return store, {"generation": "g", "units": keys}


def _serial_counters(store, stage) -> dict:
    """The pre-14.9 serial `_counters` (two reads per counter-less unit), the reference the parallel one keeps."""
    from scripts._driver import _merge_counters

    totals: dict = {}
    missing = 0
    gen = stage["generation"]
    for key in sorted(stage.get("units") or []):
        raw = store.read_bytes(f"{gen}/{key}.counters.json")
        if raw is None:
            if store.read_bytes(f"{gen}/{key}.excluded.json") is None:
                missing += 1
            continue
        _merge_counters(totals, json.loads(raw), key)
    return {"totals": totals, "n_counters_unrecorded": missing}


def test_parallel_counters_equal_serial(tmp_path):
    store, stage = _counter_fixture(tmp_path)
    got = A._counters(store, stage, workers=4)
    assert {k: got[k] for k in ("totals", "n_counters_unrecorded")} == _serial_counters(store, stage)
    assert got["n_read"] == 7
    assert got["n_counters_unrecorded"] == 3 and got["totals"]["n_events"] == sum(range(1, 8))


def test_counters_read_count(tmp_path):
    store, stage = _counter_fixture(tmp_path)
    A._counters(store, stage)
    assert store.listings == 1
    assert sorted(store.reads) == [f"g/k{i:02d}.counters.json" for i in range(7)]


# ---- F3: the counters in batches (HFU launch top-up spec §22.2a) ---------------------------------------------


class _BatchStore(_CountingStore):
    """A `_CountingStore` with `read_many`: it records every batch it is given (threads: order not fixed)."""

    def __init__(self, root: Path):
        import threading

        super().__init__(root)
        self.batches: list[tuple[str, ...]] = []
        self.lock = threading.Lock()

    def read_many(self, rels):
        with self.lock:
            self.batches.append(tuple(rels))
        return {r: self.inner.read_bytes(r) for r in rels}


def test_counters_reads_in_batches_of_200(tmp_path):
    keys = [f"k{i:03d}" for i in range(450)]
    store = _BatchStore(tmp_path / "s")
    for i, k in enumerate(keys):
        store.write_bytes(f"g/{k}.counters.json", json.dumps({"n_events": i + 1}).encode())
    stage = {"generation": "g", "units": keys}
    got = A._counters(store, stage, workers=4)
    rels = [f"g/{k}.counters.json" for k in keys]
    assert sorted(store.batches) == sorted([tuple(rels[:200]), tuple(rels[200:400]), tuple(rels[400:])])
    assert store.reads == []  # no read of one file
    assert got["n_read"] == 450 and got["totals"]["n_events"] == sum(range(1, 451))
    one_by_one = A._counters(_CountingStore(tmp_path / "s"), stage)  # no `read_many`: one read for each file
    assert one_by_one["totals"] == got["totals"]


def test_read_many_without_a_batch_read_uses_read_bytes(tmp_path):
    store, _stage = _counter_fixture(tmp_path)  # `_CountingStore` has no `read_many`
    rels = ["g/k00.counters.json", "g/k08.counters.json"]  # k08 is excluded: it has no counters file
    got = A._read_many(store, rels)
    assert store.reads == rels
    assert got == {"g/k00.counters.json": store.inner.read_bytes("g/k00.counters.json"), "g/k08.counters.json": None}


def test_retrieve_reads_a_shared_extract_from_the_campaign_store(tmp_path):
    """A shared stage's generation lives in the campaign-wide store (``inst.shared_key``); retrieve reads the
    extract's output (the eval rows) and counters there, and the instance's own stages from its run key's store."""
    import pandas as pd

    from scripts._stages import FileSet, LocalStore, write_result
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/cycle1.toml"))
    target = _cycle1_instance("xshot_occurrence")
    own, shared = LocalStore(tmp_path / "own"), LocalStore(tmp_path / "shared")
    write_result(own, "assemble/g1/_output", FileSet({"metrics.json": b"{}", "model.json": b"x"}))
    write_result(shared, "extract/g0/_output", pd.DataFrame({"f": [1.0], "_y": [0], "_group": ["a"]}))
    shared.write_bytes("extract/g0/_inputs.json", b'{"params": {}}')  # every reduced stage records its inputs
    shared.write_bytes("extract/g0/u1.counters.json", json.dumps({"n_events": 3}).encode())

    def plan_fn(inst, *, bucket):
        reduced = inst.id == target.id
        return {
            "output": "assemble",
            "stages": [
                {"name": "extract", "generation": "extract/g0", "reduced": reduced, "units": ["u1"], "shared": True},
                {"name": "assemble", "generation": "assemble/g1", "reduced": reduced},
            ],
        }

    def store_fn(uri: str):
        return shared if uri.endswith(target.shared_key) else own

    assert target.shared_key and target.shared_key != target.run_key
    A.retrieve(c, C, staging=tmp_path / "staging", plan_fn=plan_fn, store_fn=store_fn)
    record = json.loads(A._record_path(tmp_path / "staging", target.id).read_text(encoding="utf-8"))
    assert record["counters"]["totals"]["n_events"] == 3  # read from the shared store
    if A._public_staged(target):  # as retrieve decides it
        assert A._eval_rows_path(tmp_path / "staging", target.id).is_file()


def test_retrieve_lines(tmp_path, capsys):
    import pandas as pd

    from scripts._stages import FileSet, LocalStore, write_result
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/cycle1.toml"))
    target = _cycle1_instance("xshot_occurrence")
    store = LocalStore(tmp_path / "bucket")
    write_result(store, "assemble/g1/_output", FileSet({"metrics.json": b"{}", "model.json": b"x" * 1000}))
    write_result(store, "extract/g0/_output", pd.DataFrame({"f": [1.0], "_y": [0], "_group": ["a"]}))
    store.write_bytes("extract/g0/_inputs.json", b'{"params": {}}')  # every reduced stage records its inputs
    store.write_bytes("extract/g0/u1.counters.json", json.dumps({"n_events": 3}).encode())

    def plan_fn(inst, *, bucket):
        reduced = inst.id == target.id
        return {
            "output": "assemble",
            "stages": [
                {"name": "extract", "generation": "extract/g0", "reduced": reduced, "units": ["u1", "u2"]},
                {"name": "assemble", "generation": "assemble/g1", "reduced": reduced},
            ],
        }

    A.retrieve(c, C, staging=tmp_path / "staging", plan_fn=plan_fn, store_fn=lambda _uri: store)
    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("[retrieve] ")]
    n = len(Camp.instances(c, C))
    i = [x.id for x in Camp.instances(c, C)].index(target.id) + 1
    assert len(lines) == 1, lines
    pat = rf"\[retrieve\] {i}/{n} {re.escape(target.id)}: 2 files, \d+\.\d MB, counters 1/2 in \d+\.\d s"
    assert re.fullmatch(pat, lines[0]), lines[0]


def _verify_world(tmp_path, brier: float):
    """One retrieved xsuccess instance (the others have no record): a fresh bundle, its record, a fake run."""
    inst = _cycle1_instance("xsuccess")
    staging = tmp_path / "staging"
    fresh = staging / inst.id
    fresh.mkdir(parents=True)
    (fresh / "metadata.json").write_text(json.dumps({"training_commit": C}), encoding="utf-8")
    metrics = {"brier": brier, "hpo_trials": 30, **expected_identity("sb_open", "open")}
    (fresh / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    A._record_path(staging, inst.id).write_text(json.dumps(_record("sb_open")), encoding="utf-8")
    _headtohead_artifact(staging, fresh, {"committed_ece": 0.5, "fresh_ece": 0.5})
    return inst, staging, _Run()


@pytest.mark.parametrize(("brier", "outcome"), [(0.084, "ok"), (0.2, "FAIL (certification)")])
def test_verify_lines(tmp_path, capsys, brier, outcome):
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/cycle1.toml"))
    inst, staging, run = _verify_world(tmp_path, brier)
    A.verify(c, C, staging=staging, run=run)
    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith("[verify] ")]
    ids = [x.id for x in Camp.instances(c, C)]
    assert len(lines) == 1, lines
    head = rf"\[verify\] {ids.index(inst.id) + 1}/{len(ids)} {re.escape(inst.id)} {re.escape(outcome)} in \d+\.\d s"
    assert re.fullmatch(rf"{head} note=committed artifact records no match ids; .+", lines[0]), lines[0]


def test_certify_passes_the_builds_in_sample_gate(tmp_path):
    """HFU spec 17.3: the xCross default build certifies on CV parity alone (launch-6 figures); xShot keeps the gate."""
    from scripts.hf_jobs.registry import get

    for job, ref_id, want in (("xcross_attempt", "xcross_default", True), ("xshot_occurrence", "xshot_default", False)):
        inst = _cycle1_instance(job)
        fresh = tmp_path / job / inst.id
        fresh.mkdir(parents=True)
        _main_set_rows(A._eval_rows_path(tmp_path / job, inst.id), fresh)
        _headtohead_artifact(tmp_path / job, fresh, {"committed_pr_auc": 0.1753, "fresh_pr_auc": 0.1570})  # > delta
        ref = MAN.artifacts[ref_id]
        committed = A._committed_metrics(ref, {})
        res = A._certify(get(job), inst, ref, fresh, committed, {})
        assert res["ok"] is want, (job, res)


# ---- HFU spec 17.5: retrieve and verify run 4 instances at once; the results stay in instance order ----------


def _reverse_chain(ids: list[str]):
    """A per-instance hook: instance ``ids[k]`` ends only after ``ids[k + 1]`` ended, so the chain ends in reverse
    (it needs ``len(ids)`` concurrent workers; a serial run fails the wait instead of hanging)."""
    import threading

    events = {x: threading.Event() for x in ids}
    ended: list[str] = []

    def turn(inst_id: str) -> bool:
        if inst_id not in events:
            return False
        k = ids.index(inst_id)
        if k + 1 < len(ids):
            assert events[ids[k + 1]].wait(10), f"{inst_id}: the instances did not run concurrently"
        ended.append(inst_id)
        events[inst_id].set()
        return True

    return turn, ended


def _chain_ids(c) -> list[str]:
    from scripts.hf_jobs import campaign as Camp

    ids = [x.id for x in Camp.instances(c, C)]
    return [ids[k] for k in (1, 6, 11, 16)]  # 4 = the worker count


def test_retrieve_keeps_instance_order_when_instances_end_in_reverse(tmp_path, monkeypatch):
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/cycle1.toml"))
    chain = _chain_ids(c)
    turn, ended = _reverse_chain(chain)
    staging = tmp_path / "staging"
    monkeypatch.setattr(A, "_retrieve_one", lambda inst, i, n, **_: staging / inst.id if turn(inst.id) else None)
    out = A.retrieve(c, C, staging=staging, plan_fn=lambda *a, **k: {}, store_fn=lambda _uri: None)
    assert ended == chain[::-1]
    assert list(out) == chain and out[chain[0]] == staging / chain[0]


def test_verify_keeps_instance_order_when_instances_end_in_reverse(tmp_path, monkeypatch):
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/cycle1.toml"))
    chain = _chain_ids(c)
    turn, ended = _reverse_chain(chain)
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(A, "_verify_one", lambda inst, i, n, **_: {"ok": True, "n": i} if turn(inst.id) else None)
    report = A.verify(c, C, staging=staging, run=_Run())
    assert ended == chain[::-1]
    assert list(report["instances"]) == chain
    assert sorted(json.loads((staging / "verify.json").read_text(encoding="utf-8"))["instances"]) == sorted(chain)


def test_adopt_finalizes_the_probe_ids_for_the_wheel_and_the_hub_entry(tmp_path):
    """HFU spec 18.6: ONE finalized copy (<staging>/_final/<instance>) feeds the wheel bundle and the Hub observed
    entry, so both carry canonical probe ids and the observed metrics.json hash is the finalized file's."""
    import hashlib

    root, staging = _toy_repo(tmp_path)
    fresh = staging / _INST
    m = {
        "cv_mae_euclidean_mean": 1.1,
        "probe_sample_matches": [["gradientsports", "gradientsports-10502"]],
        "probe_sample_in_training_folds": {"gradientsports-10502": False},
    }
    (fresh / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False, now="2026-10-18T00:00:00+00:00")  # type: ignore[arg-type]
    wheel = json.loads((root / "silly_kicks/_toy_weights/default/metrics.json").read_text(encoding="utf-8"))
    assert wheel["probe_sample_matches"] == [["gradientsports", "10502"]]
    assert wheel["probe_sample_in_training_folds"] == {"10502": False}
    observed = json.loads((root / "docs/artifacts/observed.json").read_text(encoding="utf-8"))
    assert observed["toy_hub"]["metrics_summary"]["probe_sample_matches"] == [["gradientsports", "10502"]]
    final = staging / "_final" / _INST / "metrics.json"
    assert observed["toy_hub"]["sha256"]["metrics.json"] == hashlib.sha256(final.read_bytes()).hexdigest()
    assert json.loads((fresh / "metrics.json").read_text(encoding="utf-8")) == m  # the staging record is untouched


def test_finalize_rebuilds_the_final_copy(tmp_path):
    """HFU spec 18.6: `_finalize` rebuilds `<staging>/_final/<instance>` on every call (a stray file is gone)."""
    _root, staging = _toy_repo(tmp_path)
    stray = staging / "_final" / _INST / "stray.json"
    stray.parent.mkdir(parents=True)
    stray.write_text("{}", encoding="utf-8")
    final = A._finalize(staging, _INST)
    assert not stray.exists() and sorted(p.name for p in final.iterdir()) == sorted(
        p.name for p in (staging / _INST).iterdir()
    )


# ---- compare_staging (HFU fit-units spec 6 step 3) ---------------------------------------------------

_CA, _CB = "a" * 40, "b" * 40


def _compare_campaign():
    from types import SimpleNamespace

    from scripts.hf_jobs.campaign import CampaignJob

    return SimpleNamespace(
        name="cycle1",
        jobs=(
            CampaignJob("xsuccess", "public", "sb_open", ("default",), None, None),
            CampaignJob("match_outcome_dependence", "public", "sb_open", ("default",), None, None),
            CampaignJob("build_territory_ranking_census", "public", "sb_open", ("default",), None, None),
        ),
    )


def _compare_staging_dir(
    root: Path, commit: str, *, weights: bytes = b"W", census_ok: bool = True, campaign: str = "cycle1"
) -> Path:
    """A toy retrieved staging folder: an xsuccess artifact, a match_outcome artifact (the commit inside
    model.json) and a verify.json with the census row."""
    c7 = commit[:7]
    x = root / f"{campaign}-{c7}-xsuccess-public" / "default"
    x.mkdir(parents=True)
    (x / "model.json").write_bytes(weights)
    (x / "metadata.json").write_text(json.dumps({"training_commit": commit, "feature_names": ["a"]}))
    (x / "SHA256SUMS").write_text(f"{hashlib.sha256(weights).hexdigest()}  model.json\n")
    m = root / f"{campaign}-{c7}-match_outcome_dependence-public" / "default"
    m.mkdir(parents=True)
    (m / "model.json").write_text(json.dumps({"rho": -0.1, "training_commit": commit}))
    (m / "SHA256SUMS").write_text(f"{hashlib.sha256((m / 'model.json').read_bytes()).hexdigest()}  model.json\n")
    census = f"{campaign}-{c7}-build_territory_ranking_census-public/default"
    (root / census).mkdir(parents=True)
    (root / "verify.json").write_text(
        json.dumps(
            {"commit": commit, "instances": {census: {"ok": census_ok, "certification": {"basis": "rebaseline"}}}}
        )
    )
    return root


def test_compare_staging_reports_each_instance(tmp_path):
    """Identical under the rule: provenance differs, and match_outcome holds its commit inside model.json."""
    new = _compare_staging_dir(tmp_path / "new", _CB)
    old = _compare_staging_dir(tmp_path / "old", _CA)
    got = A.compare_staging(_compare_campaign(), staging=new, baselines=[old])
    same = {"identical": True, "differences": [], "baseline": "retrieved"}
    assert got["xsuccess-public/default"] == {**same, "baseline_run_key": f"cycle1-{_CA[:7]}-xsuccess-public"}
    assert got["match_outcome_dependence-public/default"] == {
        **same,
        "baseline_run_key": f"cycle1-{_CA[:7]}-match_outcome_dependence-public",
    }
    assert got["build_territory_ranking_census-public/default"]["census_ok"] is True
    assert list(got) == [
        "xsuccess-public/default",
        "match_outcome_dependence-public/default",
        "build_territory_ranking_census-public/default",
    ]


def test_compare_staging_reports_a_payload_difference(tmp_path):
    new = _compare_staging_dir(tmp_path / "new", _CB, weights=b"X")
    old = _compare_staging_dir(tmp_path / "old", _CA)
    row = A.compare_staging(_compare_campaign(), staging=new, baselines=[old])["xsuccess-public/default"]
    assert row["identical"] is False and any(d.startswith("model.json") for d in row["differences"])


def _adopted_copy(root: Path, commit: str, *, feature_names: list[str]) -> Path:
    """The adopted copy of the toy xsuccess artifact (``<root>/_final/<run_key>/default/``, what `_finalize`
    writes): the retrieved files, with ``feature_names`` in ``metadata.json`` set to the given value."""
    import shutil

    inst = f"cycle1-{commit[:7]}-xsuccess-public/default"
    dst = root / "_final" / inst
    shutil.copytree(root / inst, dst)
    (dst / "metadata.json").write_text(json.dumps({"training_commit": commit, "feature_names": feature_names}))
    return dst


def test_compare_staging_reads_the_adopted_copy_of_the_baseline(tmp_path):
    """The baseline of a parity proof is the SHIPPED form (HFU fit-units spec 6, launch 8): the retrieved files
    of the baseline differ from the new launch, its adopted copy does not. An instance without an adopted copy
    is compared with its retrieved files, and each row names the form."""
    new = _compare_staging_dir(tmp_path / "new", _CB)
    old = _compare_staging_dir(tmp_path / "old", _CA)
    raw = old / f"cycle1-{_CA[:7]}-xsuccess-public" / "default" / "metadata.json"
    raw.write_text(json.dumps({"training_commit": _CA, "feature_names": ["staged-a"]}))
    _adopted_copy(old, _CA, feature_names=["a"])
    got = A.compare_staging(_compare_campaign(), staging=new, baselines=[old])
    assert got["xsuccess-public/default"] == {
        "identical": True,
        "differences": [],
        "baseline": "adopted",
        "baseline_run_key": f"cycle1-{_CA[:7]}-xsuccess-public",
    }
    assert got["match_outcome_dependence-public/default"]["baseline"] == "retrieved"


def test_compare_staging_takes_the_adopted_copy_over_equal_retrieved_files(tmp_path):
    """The other side of the rule: the retrieved files of the baseline equal the new launch, its adopted copy
    does not. The adopted copy is the authority, so the instance is DIFFERENT."""
    new = _compare_staging_dir(tmp_path / "new", _CB)
    old = _compare_staging_dir(tmp_path / "old", _CA)
    _adopted_copy(old, _CA, feature_names=["shipped"])
    row = A.compare_staging(_compare_campaign(), staging=new, baselines=[old])["xsuccess-public/default"]
    assert row["identical"] is False and row["baseline"] == "adopted"
    assert any(d.startswith("metadata.json") for d in row["differences"])


def test_compare_staging_never_reads_the_adopted_copy_of_the_new_side(tmp_path):
    """A job must write the shipped form itself: the new side is always its retrieved files, even when an
    adopted copy of the new launch equals the baseline."""
    new = _compare_staging_dir(tmp_path / "new", _CB)
    old = _compare_staging_dir(tmp_path / "old", _CA)
    raw = new / f"cycle1-{_CB[:7]}-xsuccess-public" / "default" / "metadata.json"
    raw.write_text(json.dumps({"training_commit": _CB, "feature_names": ["staged-a"]}))
    _adopted_copy(new, _CB, feature_names=["a"])
    row = A.compare_staging(_compare_campaign(), staging=new, baselines=[old])["xsuccess-public/default"]
    assert row["identical"] is False and row["baseline"] == "retrieved"


def test_finalize_writes_the_folder_that_compare_reads(tmp_path):
    """`_finalize` and `compare_staging` agree on where the adopted copy is (one path helper)."""
    old = _compare_staging_dir(tmp_path / "old", _CA)
    inst = f"cycle1-{_CA[:7]}-xsuccess-public/default"
    assert A._finalize(old, inst) == A._final_dir(old, inst) == old / "_final" / inst
    new = _compare_staging_dir(tmp_path / "new", _CB)
    row = A.compare_staging(_compare_campaign(), staging=new, baselines=[old])["xsuccess-public/default"]
    assert row == {
        "identical": True,
        "differences": [],
        "baseline": "adopted",
        "baseline_run_key": f"cycle1-{_CA[:7]}-xsuccess-public",
    }


def test_compare_staging_reports_an_instance_in_only_one_folder(tmp_path):
    import shutil

    new = _compare_staging_dir(tmp_path / "new", _CB)
    old = _compare_staging_dir(tmp_path / "old", _CA)
    shutil.rmtree(old / f"cycle1-{_CA[:7]}-xsuccess-public")
    got = A.compare_staging(_compare_campaign(), staging=new, baselines=[old])
    assert got["xsuccess-public/default"] == {
        "identical": False,
        "differences": ["present in only one staging folder"],
    }


def test_compare_staging_refuses_two_run_keys_on_one_side(tmp_path):
    new = _compare_staging_dir(tmp_path / "new", _CB)
    old = _compare_staging_dir(tmp_path / "old", _CA)
    (old / f"cycle1-{'c' * 7}-xsuccess-public" / "default").mkdir(parents=True)
    with pytest.raises(A.AdoptionRefusedError, match="xsuccess-public"):
        A.compare_staging(_compare_campaign(), staging=new, baselines=[old])


@pytest.mark.parametrize("fault", ["no_verify_json", "another_commit", "not_ok"])
def test_compare_staging_census_is_not_ok(tmp_path, fault):
    new = _compare_staging_dir(tmp_path / "new", _CB, census_ok=fault != "not_ok")
    old = _compare_staging_dir(tmp_path / "old", _CA)
    if fault == "no_verify_json":
        (new / "verify.json").unlink()
    elif fault == "another_commit":
        doc = json.loads((new / "verify.json").read_text())
        (new / "verify.json").write_text(json.dumps({**doc, "commit": "d" * 40}))
    got = A.compare_staging(_compare_campaign(), staging=new, baselines=[old])
    assert got["build_territory_ranking_census-public/default"]["census_ok"] is False


def test_compare_staging_finds_a_baseline_of_another_campaign(tmp_path):
    """D2 (HFU launch top-up spec §14.2): an artifact is named by its job, tier and variant; the campaign that
    trained it does not matter on the baseline side."""
    new = _compare_staging_dir(tmp_path / "new", _CB)
    refit = _compare_staging_dir(tmp_path / "refit", _CA, campaign="tf46_refit")
    row = A.compare_staging(_compare_campaign(), staging=new, baselines=[refit])["xsuccess-public/default"]
    assert row == {
        "identical": True,
        "differences": [],
        "baseline": "retrieved",
        "baseline_run_key": f"tf46_refit-{_CA[:7]}-xsuccess-public",
    }


def test_compare_staging_reads_an_instance_from_the_last_baseline_that_holds_it(tmp_path):
    """D3: two baselines both hold xsuccess (the second wins); only the first holds match_outcome."""
    import shutil

    new = _compare_staging_dir(tmp_path / "new", _CB)
    first = _compare_staging_dir(tmp_path / "first", _CA)
    second = _compare_staging_dir(tmp_path / "second", _CA, campaign="tf46_refit")
    shutil.rmtree(second / f"tf46_refit-{_CA[:7]}-match_outcome_dependence-public")
    got = A.compare_staging(_compare_campaign(), staging=new, baselines=[first, second])
    assert got["xsuccess-public/default"]["baseline_run_key"] == f"tf46_refit-{_CA[:7]}-xsuccess-public"
    assert got["match_outcome_dependence-public/default"]["baseline_run_key"] == (
        f"cycle1-{_CA[:7]}-match_outcome_dependence-public"
    )
    assert got["xsuccess-public/default"]["identical"] is True


def test_compare_staging_with_no_baseline_that_holds_the_instance(tmp_path):
    """D4: a difference with no form and no run key."""
    import shutil

    new = _compare_staging_dir(tmp_path / "new", _CB)
    a = _compare_staging_dir(tmp_path / "a", _CA)
    b = _compare_staging_dir(tmp_path / "b", _CA, campaign="tf46_refit")
    shutil.rmtree(a / f"cycle1-{_CA[:7]}-xsuccess-public")
    shutil.rmtree(b / f"tf46_refit-{_CA[:7]}-xsuccess-public")
    row = A.compare_staging(_compare_campaign(), staging=new, baselines=[a, b])["xsuccess-public/default"]
    assert row == {"identical": False, "differences": ["present in only one staging folder"]}


def test_compare_staging_refuses_two_campaigns_of_one_artifact_in_one_baseline(tmp_path):
    """D5: two run keys of one job and tier in one baseline folder are ambiguous."""
    import shutil

    new = _compare_staging_dir(tmp_path / "new", _CB)
    old = _compare_staging_dir(tmp_path / "old", _CA)
    shutil.copytree(old / f"cycle1-{_CA[:7]}-xsuccess-public", old / f"tf46_refit-{_CA[:7]}-xsuccess-public")
    with pytest.raises(A.AdoptionRefusedError, match="xsuccess-public"):
        A.compare_staging(_compare_campaign(), staging=new, baselines=[old])


def test_compare_staging_census_reads_only_the_new_launch(tmp_path):
    """Review Focus 5: several baselines change nothing in the census row (it reads `<new>/verify.json`)."""
    new = _compare_staging_dir(tmp_path / "new", _CB)
    a = _compare_staging_dir(tmp_path / "a", _CA, census_ok=False)
    b = _compare_staging_dir(tmp_path / "b", _CA, campaign="tf46_refit", census_ok=False)
    one = A.compare_staging(_compare_campaign(), staging=new, baselines=[a])
    two = A.compare_staging(_compare_campaign(), staging=new, baselines=[a, b])
    key = "build_territory_ranking_census-public/default"
    assert one[key] == two[key] and two[key]["census_ok"] is True


# ---- one read bound for the whole retrieve (HFU fit-units spec C1) ------------------------------------


class _SlowStore:
    """A LocalStore whose reads and listings take 5 ms and record how many are in flight at once."""

    def __init__(self, root: Path):
        import threading

        from scripts._stages import LocalStore

        self.inner, self.lock, self.in_flight, self.peak = LocalStore(root), threading.Lock(), 0, 0

    def _held(self, fn, rel):
        import time

        with self.lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        try:
            time.sleep(0.005)
            return fn(rel)
        finally:
            with self.lock:
                self.in_flight -= 1

    def read_bytes(self, rel):
        return self._held(self.inner.read_bytes, rel)

    def names(self, rel):
        return self._held(self.inner.names, rel)

    def write_bytes(self, rel, data):
        self.inner.write_bytes(rel, data)


def _bound_world(tmp_path: Path):
    import pandas as pd

    from scripts._stages import FileSet, write_result
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/cycle1.toml"))
    store = _SlowStore(tmp_path / "bucket")
    units = [f"u{i:02d}" for i in range(40)]
    write_result(store.inner, "assemble/g1/_output", FileSet({"metrics.json": b"{}"}))
    write_result(store.inner, "extract/g0/_output", pd.DataFrame({"f": [1.0], "_y": [0], "_group": ["a"]}))
    store.inner.write_bytes("extract/g0/_inputs.json", b'{"params": {}}')  # every reduced stage records its inputs
    for i, u in enumerate(units):
        store.write_bytes(f"extract/g0/{u}.counters.json", json.dumps({"n_events": i + 1}).encode())

    def plan_fn(inst, *, bucket):
        return {
            "output": "assemble",
            "stages": [
                {"name": "extract", "generation": "extract/g0", "reduced": True, "units": units},
                {"name": "assemble", "generation": "assemble/g1", "reduced": True},
            ],
        }

    return c, store, plan_fn


def _records(staging: Path) -> dict:
    return {
        p.relative_to(staging).as_posix(): json.loads(p.read_text())["counters"]
        for p in sorted(staging.rglob("*.record.json"))
    }


def test_retrieve_runs_the_plan_reads_under_the_bound(tmp_path):
    """A `--plan` subprocess reads the store too (spec C1: EVERY store read): it holds one slot."""
    import threading
    import time

    c, store, plan_fn = _bound_world(tmp_path)
    lock, state = threading.Lock(), {"in_flight": 0, "peak": 0}

    def counted_plan(inst, *, bucket):
        with lock:
            state["in_flight"] += 1
            state["peak"] = max(state["peak"], state["in_flight"])
        try:
            time.sleep(0.02)
            return plan_fn(inst, bucket=bucket)
        finally:
            with lock:
                state["in_flight"] -= 1

    A.retrieve(c, C, staging=tmp_path / "s", plan_fn=counted_plan, store_fn=lambda _uri: store, read_workers=2)
    assert 1 <= state["peak"] <= 2, state  # 4 instance workers ran 4 plans at once before
    assert store.peak <= 2


def test_retrieve_never_reads_more_than_eight_at_once(tmp_path):
    c, store, plan_fn = _bound_world(tmp_path)
    A.retrieve(c, C, staging=tmp_path / "s8", plan_fn=plan_fn, store_fn=lambda _uri: store)
    assert 2 <= store.peak <= 8, store.peak  # 4 instances x 8 counter threads gave up to 32 before the bound
    serial = _SlowStore(tmp_path / "bucket")
    A.retrieve(c, C, staging=tmp_path / "s1", plan_fn=plan_fn, store_fn=lambda _uri: serial, read_workers=1)
    assert serial.peak == 1
    assert _records(tmp_path / "s8") == _records(tmp_path / "s1") and len(_records(tmp_path / "s8")) == 21


# ---- F2: retrieve waits out a rate limit (HFU launch top-up spec §22.2) -----------------------------------------

#: The error of run 9b's crashed retrieves (`retrieve_crash429_2.log`): raised by `download_bucket_files`.
_XET_429 = (
    "Previous task error: Rate limited: Request error: HTTP status client error (429 Too Many Requests), "
    "domain: https://huggingface.co/api/buckets/silly-kicks/hf-refit-scratch/xet-read-token"
)


class _FlakyStore:
    """``inner`` whose first ``fails`` calls of ``method`` on ``rel`` raise ``RuntimeError(error)``."""

    def __init__(self, inner, method: str, rel: str, fails: int, error: str = _XET_429) -> None:
        import threading

        self.inner, self.method, self.rel, self.left, self.error = inner, method, rel, fails, error
        self.lock = threading.Lock()

    def _call(self, method: str, rel: str, fn):
        with self.lock:
            fail = method == self.method and rel == self.rel and self.left > 0
            self.left -= fail
        if fail:
            raise RuntimeError(self.error)
        return fn(rel)

    def read_bytes(self, rel):
        return self._call("read_bytes", rel, self.inner.read_bytes)

    def names(self, rel):
        return self._call("names", rel, self.inner.names)

    def write_bytes(self, rel, data):
        self.inner.write_bytes(rel, data)


def _flaky_retrieve(tmp_path, method, rel, fails, error=_XET_429, **kw):
    """One instance at a time (``workers=1``), so a failing call's waits are its own: the waits it slept."""
    c, store, plan_fn = _bound_world(tmp_path)
    slept: list[float] = []
    flaky = _FlakyStore(store, method, rel, fails, error)
    A.retrieve(
        c, C, staging=tmp_path / "s", plan_fn=plan_fn, store_fn=lambda _uri: flaky, workers=1, sleep=slept.append, **kw
    )
    return slept, _records(tmp_path / "s")


def test_retrieve_retries_a_rate_limited_read(tmp_path, capsys):
    """A read that is not a counters batch (`_inputs.json` of a stage): `_BoundedReads.read_bytes` retries it."""
    slept, records = _flaky_retrieve(tmp_path, "read_bytes", "extract/g0/_inputs.json", 2)
    assert slept == [30.0, 60.0]
    assert len(records) == 21 and all(r["totals"] == {"n_events": sum(range(1, 41))} for r in records.values())
    assert "[retrieve] rate-limited (read extract/g0/_inputs.json); retry 1/4 in 30 s" in capsys.readouterr().err


def test_retrieve_retries_a_rate_limited_listing(tmp_path):
    slept, records = _flaky_retrieve(tmp_path, "names", "extract/g0", 1)
    assert slept == [30.0] and len(records) == 21


def test_retrieve_retries_a_rate_limited_plan(tmp_path):
    c, store, plan_fn = _bound_world(tmp_path)
    left, slept = [1], []

    def flaky_plan(inst, *, bucket):
        if left[0]:
            left[0] -= 1
            raise RuntimeError(
                f"{inst.id}: --plan failed (rc=1): huggingface_hub.errors.HfHubHTTPError: 429 Too Many Requests"
            )
        return plan_fn(inst, bucket=bucket)

    A.retrieve(
        c, C, staging=tmp_path / "s", plan_fn=flaky_plan, store_fn=lambda _uri: store, workers=1, sleep=slept.append
    )
    assert slept == [30.0] and len(_records(tmp_path / "s")) == 21


def test_retrieve_raises_when_the_rate_limit_outlasts_the_waits(tmp_path):
    c, store, plan_fn = _bound_world(tmp_path)
    slept: list[float] = []
    flaky = _FlakyStore(store, "read_bytes", "extract/g0/u00.counters.json", 5)  # the first call and 4 retries
    with pytest.raises(RuntimeError, match="429 Too Many Requests"):
        A.retrieve(
            c, C, staging=tmp_path / "s", plan_fn=plan_fn, store_fn=lambda _uri: flaky, workers=1, sleep=slept.append
        )
    assert slept == [30.0, 60.0, 120.0, 240.0]


def test_retrieve_does_not_retry_another_error(tmp_path):
    """A bare "429" is no rate limit: a match id can hold those digits (`test_a_failing_plan`)."""
    error = "KeyError: 'statsbomb__3869429'"
    c, store, plan_fn = _bound_world(tmp_path)
    slept: list[float] = []
    flaky = _FlakyStore(store, "read_bytes", "extract/g0/u00.counters.json", 1, error)
    with pytest.raises(RuntimeError, match="3869429"):
        A.retrieve(
            c, C, staging=tmp_path / "s", plan_fn=plan_fn, store_fn=lambda _uri: flaky, workers=1, sleep=slept.append
        )
    assert slept == []


class _FlakyBatchStore(_FlakyStore):
    """A `_FlakyStore` with `read_many` whose first ``fails`` batches raise the rate-limit error."""

    def read_many(self, rels):
        with self.lock:
            fail = self.method == "read_many" and self.left > 0
            self.left -= fail
        if fail:
            raise RuntimeError(self.error)
        return {r: self.inner.read_bytes(r) for r in rels}


def test_retrieve_retries_a_rate_limited_batch(tmp_path, capsys):
    """HFU launch top-up spec §22.2a: a batch waits out a rate limit as one call."""
    c, store, plan_fn = _bound_world(tmp_path)
    slept: list[float] = []
    flaky = _FlakyBatchStore(store, "read_many", "", 2)
    A.retrieve(
        c, C, staging=tmp_path / "s", plan_fn=plan_fn, store_fn=lambda _uri: flaky, workers=1, sleep=slept.append
    )
    assert slept == [30.0, 60.0]
    records = _records(tmp_path / "s")
    assert len(records) == 21 and all(r["totals"] == {"n_events": sum(range(1, 41))} for r in records.values())
    assert "[retrieve] rate-limited (read_many 40 files); retry 1/4 in 30 s" in capsys.readouterr().err


def test_a_waiting_read_frees_its_slot(tmp_path, monkeypatch):
    """With one slot (``read_workers=1``), a read that waits out a rate limit holds no slot during the wait."""
    import threading

    made: list = []
    real = threading.BoundedSemaphore

    def recording(value=1):
        sem = real(value)
        made.append(sem)
        return sem

    monkeypatch.setattr(threading, "BoundedSemaphore", recording)  # `retrieve` imports threading in its body
    free: list[bool] = []

    def sleep(_s):
        got = made[0].acquire(blocking=False)
        free.append(got)
        if got:
            made[0].release()

    c, store, plan_fn = _bound_world(tmp_path)
    flaky = _FlakyStore(store, "read_bytes", "extract/g0/u00.counters.json", 1)
    A.retrieve(
        c,
        C,
        staging=tmp_path / "s",
        plan_fn=plan_fn,
        store_fn=lambda _uri: flaky,
        workers=1,
        read_workers=1,
        sleep=sleep,
    )
    assert free == [True]


# ---- ADR-130: verify in refit mode ------------------------------------------------------------------------------


def _refit_world(tmp_path, monkeypatch, gates: dict):
    """One retrieved refit instance (xShot, public, default) with a fresh metrics.json carrying ``gates``. The
    committed-model comparison fails, and `_integrity` must not run: refit mode reports one, skips the other."""
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/tf46_refit.toml"))
    inst = next(
        i for i in Camp.instances(c, C) if (i.job, i.tier, i.variant) == ("xshot_occurrence", "public", "default")
    )
    staging = tmp_path / "staging"
    fresh = staging / inst.id
    fresh.mkdir(parents=True)
    (fresh / "metrics.json").write_text(json.dumps({"acceptance": gates}), encoding="utf-8")
    A._record_path(staging, inst.id).write_text(json.dumps({}), encoding="utf-8")

    def _no_integrity(*_a, **_k):
        raise AssertionError("refit mode must not run the _integrity reproduces check")

    monkeypatch.setattr(A, "_integrity", _no_integrity)
    monkeypatch.setattr(A, "_certify", lambda *a, **k: {"ok": False, "reason": "differs from the committed model"})
    monkeypatch.setattr(A, "load_check", lambda *a, **k: None)
    monkeypatch.setattr(A, "expectation_violations", lambda *a, **k: [])
    return c, inst, staging


@pytest.mark.parametrize(
    ("gates", "ok"),
    [
        ({"enough_usable_folds": True, "brier_skill_gt_0": True, "brier_gain_lb95_gt_0": True}, True),
        ({"enough_usable_folds": True, "brier_skill_gt_0": True, "brier_gain_lb95_gt_0": False}, False),
        ({}, False),
    ],
)
def test_refit_mode_passes_an_arm_on_its_own_acceptance_gates(tmp_path, monkeypatch, gates, ok):
    c, inst, staging = _refit_world(tmp_path, monkeypatch, gates)
    row = A._verify_one(
        inst, 1, 1, commit=C, staging=staging, man=MAN, observed={}, run=lambda *a, **k: None, mode=c.mode
    )
    assert row is not None and row["ok"] is ok and "integrity" not in row
    cert = row["certification"]
    assert cert["basis"] == "refit_fresh_acceptance" and cert["acceptance"] == gates
    assert cert["comparison"] == {"ok": False, "reason": "differs from the committed model"}  # reported, not gated


@pytest.mark.parametrize(("mode", "one_sided"), [("retrain", True), ("rematerialize", False)])
def test_retrain_mode_certifies_with_the_one_sided_public_parity(tmp_path, monkeypatch, mode, one_sided):
    """ADR-130: a ``retrain`` instance takes the standing certification with the public CV parity one-sided."""
    _c, inst, staging = _refit_world(tmp_path, monkeypatch, {"enough_usable_folds": True})
    seen: list[bool] = []

    def _certify(*_a, one_sided=False, **_k):
        seen.append(one_sided)
        return {"ok": True, "basis": "public"}

    monkeypatch.setattr(A, "_certify", _certify)
    monkeypatch.setattr(A, "_integrity", lambda *a, **k: {"go": True})
    row = A._verify_one(
        inst, 1, 1, commit=C, staging=staging, man=MAN, observed={}, run=lambda *a, **k: None, mode=mode
    )
    assert seen == [one_sided]
    assert row is not None and row["certification"] == {"ok": True, "basis": "public"}  # no refit acceptance basis


@pytest.mark.parametrize("mode", ["retrain", "rematerialize"])
def test_a_non_refit_mode_still_runs_the_integrity_check(tmp_path, monkeypatch, mode):
    # only a refit skips the integrity gate (it does not reproduce the committed model); every other mode runs it
    _c, inst, staging = _refit_world(tmp_path, monkeypatch, {"enough_usable_folds": True})
    with pytest.raises(AssertionError, match="must not run the _integrity"):
        A._verify_one(inst, 1, 1, commit=C, staging=staging, man=MAN, observed={}, run=lambda *a, **k: None, mode=mode)


# ---- the local gate by path (refit spec 12 step 9) -------------------------------------------------


REPO = Path(__file__).resolve().parents[3]


class _Ran:
    def __init__(self):
        self.argvs: list[list[str]] = []

    def __call__(self, argv, **_kw):
        self.argvs.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


def test_local_gate_never_runs_the_tests_directory(tmp_path):
    """The gate's pytest names test files only: no `tests/` argument and no directory (the full suite is CI's)."""
    ran = _Ran()
    A._local_gate(ran, REPO, ("tests/win_probability/test_bundled.py", "tests/xg/test_model.py"))
    (pytest_argv,) = [a for a in ran.argvs if "pytest" in a]
    paths = [a for a in pytest_argv if a.startswith("tests")]
    assert paths == ["tests/win_probability/test_bundled.py", "tests/xg/test_model.py"]
    assert all(a.endswith(".py") and (REPO / a).is_file() for a in paths)
    assert not any((REPO / a).is_dir() for a in pytest_argv if not a.startswith("-") and "/" in a)
    for word in ("check", "format", "pyright"):  # plus the lint trio
        assert any(word in a for a in ran.argvs), word


def test_local_gate_without_artifact_tests_runs_no_pytest():
    ran = _Ran()
    out = A._local_gate(ran, REPO, ())
    assert not any("pytest" in a for a in ran.argvs) and out["pytest"]["returncode"] == 0
    assert "no artifact test" in out["pytest"]["tail"]


def test_local_gate_runs_each_artifact_test_by_path():
    """The adopted instances' jobs name the files: each job's `artifact_tests`, once, in sorted order."""
    from scripts.hf_jobs.registry import DRIVERS, REGISTRY

    rep = {
        "instances": {
            "tf46_refit-ccccccc-win_probability-public/default": {"ok": True},
            "tf46_refit-ccccccc-receiver_model-public/default": {"ok": True},
            "tf46_refit-ccccccc-cross_definition-public/default": {
                "ok": True,
                "certification": {"basis": "rebaseline"},
            },
            "tf46_refit-ccccccc-xsuccess-public/default": {"ok": True, "role": "control"},  # never adopted
        }
    }
    want = sorted(
        {*REGISTRY["win_probability"].artifact_tests, *REGISTRY["receiver_model"].artifact_tests,
         *DRIVERS["cross_definition"].artifact_tests}
    )  # fmt: skip
    assert A.gate_tests(rep) == tuple(want)


def test_every_registered_job_declares_artifact_tests():
    """Every job that can be adopted (each adopted trainer and each rebaseline driver) names the test files that load or
    read its committed artifact; each is a test file under tests/, never a directory. A check driver and a trainer that
    is never adopted (the library xG) declare none."""
    from scripts.hf_jobs.registry import DRIVERS, REGISTRY

    adopted = {n: s for n, s in REGISTRY.items() if s.adopted}
    adoptable = {**adopted, **{n: d for n, d in DRIVERS.items() if d.certification != "check"}}
    assert len(adoptable) == 11 and set(REGISTRY) - set(adopted) == {"xg"}  # 9 trainers, 2 rebaseline drivers
    for name, spec in adoptable.items():
        assert spec.artifact_tests, name
        for rel in spec.artifact_tests:
            assert rel.startswith("tests/") and rel.endswith(".py") and (REPO / rel).is_file(), (name, rel)
            assert PurePosixPath(rel).name.startswith("test_"), (name, rel)
    assert all(not d.artifact_tests for d in DRIVERS.values() if d.certification == "check")
    assert all(not s.artifact_tests for s in REGISTRY.values() if not s.adopted)


def test_local_gate_refuses_a_directory_or_a_non_test_path():
    """The gate's pytest takes test files by path only."""
    for bad in ("tests/", "tests/scripts", "scripts/hf_jobs/adopt.py"):
        with pytest.raises(ValueError, match="by path"):
            A._local_gate(_Ran(), REPO, (bad,))


@pytest.mark.parametrize(
    ("at_head", "match"),
    [
        ('certification = "legacy"', r"certification = 'legacy' is outside the domain"),
        ('certification = "owner"\ndataset = "unrecorded"', "dataset 'unrecorded' is not locked"),
        ('certification = "owner"\nexpect = { shipped_variant = "everyone" }', "expect.shipped_variant = 'everyone'"),
    ],
    ids=["a value outside its domain", "a dataset with no lock record", "an expect value outside its domain"],
)
def test_expectation_edit_checks_every_present_value_not_only_the_changed_ones(tmp_path, monkeypatch, at_head, match):
    # rule 10: an edited entry's values are read changed or not: a bad value at HEAD is refused even when the edit
    # leaves it as it is
    from scripts.hf_jobs import datasets as D

    real = D.declared
    monkeypatch.setattr(D, "declared", lambda: {**real(), "unrecorded": object()})
    root, staging = _toy_repo(tmp_path)
    text = _manifest(root).read_text(encoding="utf-8")
    bad = _WHEEL_HEAD + _WHEEL_FIELDS.replace('certification = "owner"', at_head)
    _manifest(root).write_text(text.replace(_WHEEL_HEAD + _WHEEL_FIELDS, bad), encoding="utf-8")
    _git(root, "commit", "-q", "-am", "a bad value at HEAD")
    _edit(root, staging, _WHEEL_HEAD, _WHEEL_HEAD + 'shipped_arm = "public"\n')
    with pytest.raises(A.AdoptionRefusedError, match=match):
        A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]


def test_the_manifest_sha256_ignores_comments_and_line_endings(tmp_path):
    root, _staging = _toy_repo(tmp_path)
    before = A.manifest_sha256(_manifest(root))
    text = "# another comment\n" + _manifest(root).read_text(encoding="utf-8")
    _manifest(root).write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    assert A.manifest_sha256(_manifest(root)) == before


def test_expectation_edit_refuses_a_declared_dataset_without_a_record(tmp_path, monkeypatch):
    # rule 10's "locked" half: declared is not enough; `unrecorded` has no lock entry
    from scripts.hf_jobs import datasets as D

    real = D.declared
    monkeypatch.setattr(D, "declared", lambda: {**real(), "unrecorded": object()})
    root, staging = _toy_repo(tmp_path)
    _edit(root, staging, _WHEEL_HEAD, _WHEEL_HEAD + 'dataset = "unrecorded"\n')
    with pytest.raises(A.AdoptionRefusedError, match="dataset 'unrecorded' is not locked"):
        A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]


def test_expectation_edit_refuses_a_manifest_changed_after_verify(tmp_path):
    # the edit (dirty-manifest) path: verify ran on HEAD's manifest, then the manifest changed
    root, staging = _toy_repo(tmp_path)
    text = _manifest(root).read_text(encoding="utf-8")
    _manifest(root).write_text(text.replace(_WHEEL_HEAD, _WHEEL_HEAD + _EXPECTATION), encoding="utf-8")
    with pytest.raises(A.AdoptionRefusedError, match="manifest_sha256"):
        A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]


def test_expectation_edit_second_adopt_refuses_at_the_status(tmp_path):
    root, staging = _toy_repo(tmp_path)
    _edit(root, staging, _WHEEL_HEAD, _WHEEL_HEAD + _EXPECTATION)
    A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]
    status = _porcelain(root)
    with pytest.raises(A.AdoptionRefusedError, match="root tree is not clean"):
        A.adopt(_Campaign(), C, staging=staging, git=_clean, root=root, gate=False)  # type: ignore[arg-type]
    assert _porcelain(root) == status


def test_verify_reads_the_instance_mode(tmp_path, monkeypatch):
    from scripts.hf_jobs import campaign as Camp

    c = Camp.load_campaign(Path("scripts/hf_jobs/campaigns/tf46_refit.toml"))
    want = [(i.id, i.mode) for i in Camp.instances(c, C)]
    assert len({m for _, m in want}) > 1  # non-vacuity: the campaign holds more than one mode
    seen: list[tuple[str, str]] = []

    def _one(inst, *_a, mode, **_k):
        seen.append((inst.id, mode))
        return {"ok": True}

    monkeypatch.setattr(A, "_verify_one", _one)
    (tmp_path / "staging").mkdir()
    A.verify(c, C, staging=tmp_path / "staging", run=_Run())
    assert sorted(seen) == sorted(want)


def test_expectation_edit_refuses_a_deleted_manifest(tmp_path):
    # a root whose only change is a deleted manifest is a refusal, not a FileNotFoundError
    root, staging = _toy_repo(tmp_path)
    _manifest(root).unlink()
    with pytest.raises(A.AdoptionRefusedError, match="the manifest is deleted"):
        A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]
    assert _porcelain(root).splitlines() == [" D docs/artifacts/manifest.toml"]


def test_the_public_arm_edit_of_the_wheel_xshot_and_xcross_entries_is_an_expectation_edit():
    # action-time repair spec 4.8: at the expectation edit the 4 wheel entries take the public arm's 7.1 values;
    # the rule of the expectation edit must accept that edit on the committed manifest
    import copy

    from scripts._toml import load_toml

    head = load_toml(Path("docs/artifacts/manifest.toml"))
    edited, ids = copy.deepcopy(head), []
    for a in edited["artifacts"]:
        if a.get("job") in ("xshot_occurrence", "xcross_attempt") and str(a["destination"]).startswith("wheel:"):
            a.update(shipped_arm="public", certification="public", corpus="public_ids", dataset="xshot187")
            a["expect"] = {**a.get("expect", {}), "metrics.json:shipped_variant": "public"}
            ids.append(a["id"])
    assert len(ids) == 4  # non-vacuity: default + position_only of each
    assert A.expectation_edit_violations(head, edited, ids) == []


def _paired_metrics(staging: Path, inst_id: str, **paired) -> None:
    d = staging / inst_id
    d.mkdir(parents=True)
    paired.setdefault("rule_why", "the paired gate cleared on 5/5 folds")
    (d / "metrics.json").write_text(json.dumps({"candidates": {"paired": paired}}), encoding="utf-8")


def test_rule_notes_read_the_fresh_metrics_of_each_instance(tmp_path):
    _paired_metrics(tmp_path, "xs-run/xshot_occurrence/default", rule_verdict="sc_extended", shipped="public")
    rep = {"instances": {"xs-run/xshot_occurrence/default": {"artifacts": {"xshot_wheel": {}, "xshot_hub": {}}}}}
    want = {"rule_verdict": "sc_extended", "shipped": "public", "rule_why": "the paired gate cleared on 5/5 folds"}
    assert A._rule_notes(tmp_path, rep) == {aid: want for aid in ("xshot_wheel", "xshot_hub")}


def test_rule_notes_skip_an_instance_without_a_paired_record(tmp_path):
    (tmp_path / "ghost-run/ghost_gk/default").mkdir(parents=True)
    (tmp_path / "ghost-run/ghost_gk/default/metrics.json").write_text("{}", encoding="utf-8")
    rep = {"instances": {"ghost-run/ghost_gk/default": {"artifacts": {"ghost_wheel": {}}}}}
    assert A._rule_notes(tmp_path, rep) == {}


def test_draft_names_the_set_aside_verdict_only_where_it_differs():
    # the adoption record reports the paired verdict that the campaign's ship_variant set aside
    from types import SimpleNamespace

    def art(aid):
        return SimpleNamespace(destination="wheel", job="xshot_occurrence", variant="default", tier="public", id=aid,
                               shipped_arm="public", certification="public")  # fmt: skip

    man = SimpleNamespace(artifacts={"a": art("a"), "b": art("b")})
    notes = {
        "a": {"rule_verdict": "sc_extended", "shipped": "public", "rule_why": "cleared"},
        "b": {"rule_verdict": "public", "shipped": "public", "rule_why": "did not clear"},
    }
    draft = A._changelog_draft(man, ["a", "b"], "tf46", "c" * 40, rule_notes=notes)  # type: ignore[arg-type]
    line_a, line_b = [ln for ln in draft.splitlines() if ln.startswith("- `")]
    assert "paired rule chose `sc_extended`" in line_a and "cleared" in line_a
    assert "paired rule" not in line_b


def test_the_expectation_edit_reads_a_file_keyed_expect_value(tmp_path):
    # the committed manifest keys each expect value by its file (`metrics.json:shipped_variant`); the domain applies
    root, staging = _toy_repo(tmp_path)
    _edit(root, staging, _WHEEL_HEAD, _WHEEL_HEAD + 'expect = { "metrics.json:shipped_variant" = "everyone" }\n')
    with pytest.raises(A.AdoptionRefusedError, match="outside the domain"):
        A.adopt(_Campaign(), C, staging=staging, git=_dirty_manifest, root=root, gate=False)  # type: ignore[arg-type]
