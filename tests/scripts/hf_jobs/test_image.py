"""The job image by digest (refit spec 5.7): the tag of a lock, the release's variant, the label check."""

from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

from scripts.hf_jobs import image as I

LOCK = "0123456789abcdef" + "f" * 48
DIGEST = "sha256:" + "b" * 64


class _Registry:
    """A registry double: tag or digest reference -> digest, and digest reference -> labels."""

    def __init__(self, tags: dict[str, str], labels: dict[str, dict[str, str]]):
        self.tags, self.label_map, self.asked = tags, labels, []

    def manifest_digest(self, ref: str) -> str:
        self.asked.append(ref)
        return self.tags[ref]

    def labels(self, ref: str) -> dict[str, str]:
        return self.label_map[ref]


def test_resolve_image_reads_the_lock_tag():
    tag_ref = f"{I.REGISTRY}:lock-0123456789abcdef-xgboost"
    reg = _Registry({tag_ref: DIGEST}, {})
    assert I.resolve_image(LOCK, "xgboost", registry_api=reg) == f"{I.REGISTRY}@{DIGEST}"
    assert reg.asked == [tag_ref]
    with pytest.raises(ValueError, match="xgboost"):
        I.resolve_image(LOCK, "xgboost-gpu", registry_api=reg)
    with pytest.raises(ValueError, match="digest"):
        I.resolve_image(LOCK, "xgboost", registry_api=_Registry({tag_ref: "sha256:short"}, {}))


@pytest.mark.parametrize(
    ("verdict", "variant"), [(None, "xgboost"), ("keep xgboost", "xgboost"), ("bitwise", "xgboost-cpu")]
)
def test_the_release_takes_xgboost_cpu_only_on_a_bitwise_compare(verdict, variant):
    reg = _Registry({f"{I.REGISTRY}:lock-0123456789abcdef-{variant}": DIGEST}, {})
    assert I.release_image(LOCK, compare_verdict=verdict, registry_api=reg) == f"{I.REGISTRY}@{DIGEST}"
    assert reg.asked == [f"{I.REGISTRY}:lock-0123456789abcdef-{variant}"]


def test_the_lock_hash_is_the_committed_blob():
    blob = subprocess.run(["git", "show", "HEAD:uv.lock"], capture_output=True, check=True).stdout  # noqa: S607
    assert I.lock_sha256("HEAD") == hashlib.sha256(blob).hexdigest()


def test_job_image_for_refuses_an_image_built_from_another_lock():
    ref = f"{I.REGISTRY}@{DIGEST}"
    tags = {f"{I.REGISTRY}:lock-0123456789abcdef-xgboost": DIGEST}
    good = _Registry(tags, {ref: {I.LOCK_LABEL: LOCK}})
    assert I.job_image_for(LOCK, compare_verdict=None, registry_api=good) == ref
    stale = _Registry(tags, {ref: {I.LOCK_LABEL: "9" * 64}})
    with pytest.raises(I.StaleImageError, match="lock"):
        I.job_image_for(LOCK, compare_verdict=None, registry_api=stale)


def test_require_digest():
    assert I.require_digest(f"{I.REGISTRY}@{DIGEST}") == f"{I.REGISTRY}@{DIGEST}"
    for ref in ("", f"{I.REGISTRY}:latest", f"{I.REGISTRY}@sha256:abc"):
        with pytest.raises(ValueError, match="sha256"):
            I.require_digest(ref)


def test_the_compare_verdict_counts_only_for_its_own_lock(tmp_path):
    path = tmp_path / "image_verdict.json"
    assert I.compare_verdict(LOCK, path=path) is None  # no compare yet: keep xgboost
    path.write_text(json.dumps({"lock_sha256": LOCK, "verdict": "bitwise"}), encoding="utf-8")
    assert I.compare_verdict(LOCK, path=path) == "bitwise"
    assert I.compare_verdict("e" * 64, path=path) is None  # a verdict on another lock says nothing


def test_provenance_records_the_digest(monkeypatch):
    from scripts._provenance import IMAGE_ENV, env_provenance

    ref = f"{I.REGISTRY}@{DIGEST}"
    monkeypatch.setenv(IMAGE_ENV, ref)
    prov = env_provenance()
    assert prov["image"] == ref
    assert "xgboost-cpu" in prov["packages"]  # the CPU image's xgboost distribution is recorded by its own name
