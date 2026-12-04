"""Each release pins its Hub models (refit 4.144.0, spec 5.11).

A Hub load (``from_hub(repo_id, *, revision=None)``) of a repository in the module's ``_HUB_PINS`` table takes the
pinned revision and checks the sha256 of the bundle's LF-normalized ``SHA256SUMS`` against the pin
(``IntegrityError`` on a difference). An explicit ``revision`` loads that revision with no digest check; a repository
outside the table loads as before.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from silly_kicks.tracking import _ghost_gk, _ghost_outfield, _xcross_attempt, _xshot_occurrence
from silly_kicks.tracking._hub_pins import HubPin, sums_digest

_MODULES = {
    "XShotOccurrenceModel": (_xshot_occurrence, _xshot_occurrence.XShotOccurrenceModel),
    "XCrossAttemptModel": (_xcross_attempt, _xcross_attempt.XCrossAttemptModel),
    "GhostGkModel": (_ghost_gk, _ghost_gk.GhostGkModel),
    "GhostOutfieldModel": (_ghost_outfield, _ghost_outfield.GhostOutfieldModel),
}


def _bundle(tmp_path: Path, sums: bytes) -> Path:
    d = tmp_path / "snap"
    d.mkdir(exist_ok=True)
    (d / "SHA256SUMS").write_bytes(sums)
    return d


@pytest.fixture(params=sorted(_MODULES))
def wired(request, tmp_path, monkeypatch):
    import huggingface_hub

    module, cls = _MODULES[request.param]
    calls: list[dict] = []
    sums = b"abc  model.json\r\n"  # CRLF on disk: the pin is the digest of the LF-normalized bytes

    def fake_download(**kw):
        calls.append(kw)
        return str(_bundle(tmp_path, sums))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    monkeypatch.setattr(cls, "load", classmethod(lambda c, path, **kw: ("loaded", Path(path))))
    pin = HubPin(revision="r" * 40, sums_sha256=hashlib.sha256(sums.replace(b"\r\n", b"\n")).hexdigest())
    monkeypatch.setattr(module, "_HUB_PINS", {"silly-kicks/test-repo": pin})
    return cls, calls, pin


def test_default_load_takes_the_pin(wired):
    cls, calls, pin = wired
    assert cls.from_hub("silly-kicks/test-repo")[0] == "loaded"
    assert calls == [{"repo_id": "silly-kicks/test-repo", "revision": pin.revision}]


def test_digest_mismatch_raises(wired, monkeypatch):
    cls, _calls, pin = wired
    module = _MODULES[cls.__name__][0]
    monkeypatch.setattr(module, "_HUB_PINS", {"silly-kicks/test-repo": HubPin(pin.revision, "0" * 64)})
    with pytest.raises(Exception, match="SHA256SUMS") as exc:
        cls.from_hub("silly-kicks/test-repo")
    assert type(exc.value).__name__ == "IntegrityError"


def test_explicit_revision_skips_the_pin(wired, monkeypatch):
    cls, calls, pin = wired
    module = _MODULES[cls.__name__][0]
    monkeypatch.setattr(module, "_HUB_PINS", {"silly-kicks/test-repo": HubPin(pin.revision, "0" * 64)})
    cls.from_hub("silly-kicks/test-repo", revision="v4.143.0")  # no digest check: an explicit revision
    assert calls == [{"repo_id": "silly-kicks/test-repo", "revision": "v4.143.0"}]


def test_repository_outside_the_table_loads_as_today(wired):
    cls, calls, _pin = wired
    cls.from_hub("someone/else")
    assert calls == [{"repo_id": "someone/else"}]


def test_every_hub_class_repository_has_a_pin():
    from scripts.hf_jobs import manifest as mf

    for aid, a in mf.load().artifacts.items():
        if not a.hub_class:
            continue
        module, _cls = _MODULES[a.hub_class]
        repo = a.destination.split(":", 1)[1]
        assert repo in module._HUB_PINS, (aid, repo)
        pin = module._HUB_PINS[repo]
        assert len(pin.revision) == 40 and len(pin.sums_sha256) == 64


def test_sums_digest_is_line_ending_free(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"x  y\r\n")
    b.write_bytes(b"x  y\n")
    assert sums_digest(a) == sums_digest(b)
