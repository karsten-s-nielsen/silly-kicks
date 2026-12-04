"""The HF job image by digest (refit spec 5.7).

CI (``.github/workflows/job-image.yml``) builds two images from a commit's ``uv.lock`` and tags them
``lock-<first 16 hex of the lock sha256>-<variant>``; each carries the full sha256 in the label
:data:`LOCK_LABEL`. A launch runs the image by digest: :func:`job_image_for` resolves the tag of the launched
commit's lock and refuses an image whose label names another lock. The release takes the ``xgboost-cpu`` variant
only when the compare of every xgboost consumer under both images was bitwise (:func:`compare_verdict`); otherwise
it keeps ``xgboost`` until the owner rules.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import urllib.request
from collections.abc import Mapping
from typing import Any, Protocol

REGISTRY = "ghcr.io/karsten-s-nielsen/silly-kicks-jobs"
LOCK_LABEL = "org.silly-kicks.lock-sha256"
VARIANTS = ("xgboost", "xgboost-cpu")
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
#: The verdict of the xgboost-cpu compare: ``{"lock_sha256": ..., "verdict": "bitwise" | "keep xgboost", ...}``.
VERDICT = REPO_ROOT / "scripts" / "hf_jobs" / "image_verdict.json"
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class StaleImageError(RuntimeError):
    """The image's lock label differs from the sha256 of the launched commit's ``uv.lock``."""


class RegistryApi(Protocol):
    def manifest_digest(self, ref: str) -> str: ...

    def labels(self, ref: str) -> Mapping[str, str]: ...


def lock_sha256(commit: str = "HEAD", *, root: pathlib.Path = REPO_ROOT, run=subprocess.run) -> str:
    """The sha256 of ``uv.lock`` as committed at ``commit``: the bytes the image build hashes on its checkout."""
    blob = run(["git", "show", f"{commit}:uv.lock"], capture_output=True, check=True, cwd=root).stdout
    return hashlib.sha256(blob).hexdigest()


def tag_for(lock: str, variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"the image variant is one of {VARIANTS}, not {variant!r}")
    return f"lock-{lock[:16]}-{variant}"


def require_digest(ref: str) -> str:
    """``ref`` if it names an image by digest (``name@sha256:<64 hex>``), else ValueError: a tag can move."""
    name, at, digest = ref.partition("@")
    if not name or not at or not _DIGEST.fullmatch(digest):
        raise ValueError(f"a job image is named by digest (name@sha256:<64 hex>), not {ref!r}")
    return ref


def resolve_image(lock: str, variant: str, *, registry_api: RegistryApi) -> str:
    """``REGISTRY@sha256:<digest>`` of the image built from ``lock`` in ``variant``."""
    digest = registry_api.manifest_digest(f"{REGISTRY}:{tag_for(lock, variant)}")
    if not _DIGEST.fullmatch(digest):
        raise ValueError(f"the registry gave {digest!r} for {tag_for(lock, variant)}, not a sha256 digest")
    return f"{REGISTRY}@{digest}"


def release_image(lock: str, *, compare_verdict: str | None, registry_api: RegistryApi) -> str:
    """The release's image: ``xgboost-cpu`` only on a bitwise compare, else ``xgboost`` (refit spec 5.7)."""
    variant = "xgboost-cpu" if compare_verdict == "bitwise" else "xgboost"
    return resolve_image(lock, variant, registry_api=registry_api)


def read_image_label(ref: str, *, registry_api: RegistryApi) -> str:
    return str(registry_api.labels(ref).get(LOCK_LABEL, ""))


def job_image_for(
    lock: str, *, compare_verdict: str | None, registry_api: RegistryApi, variant: str | None = None
) -> str:
    """The image of ``lock`` by digest (the release's, or ``variant`` when a job names it), after its label is
    checked against the lock (preflight and launch)."""
    if variant is None:
        ref = release_image(lock, compare_verdict=compare_verdict, registry_api=registry_api)
    else:
        ref = resolve_image(lock, variant, registry_api=registry_api)
    label = read_image_label(ref, registry_api=registry_api)
    if label != lock:
        raise StaleImageError(f"{ref} was built from the lock {label or '(no label)'}, not this commit's lock {lock}")
    return ref


def compare_verdict(lock: str, *, path: pathlib.Path = VERDICT) -> str | None:
    """The xgboost-cpu compare's verdict for ``lock``, or None (no compare, or a compare of another lock). Before
    commit 2 a candidate launch reads the verdict of its manifest (refit spec 8 h)."""
    from scripts.hf_jobs.candidates import active_record

    cand = active_record("image_verdict.json") if path == VERDICT else None
    if cand is not None:
        rec = json.loads(cand)
        return str(rec.get("verdict")) if rec.get("lock_sha256") == lock else None
    if not path.is_file():
        return None
    rec = json.loads(path.read_text(encoding="utf-8"))
    return str(rec.get("verdict")) if rec.get("lock_sha256") == lock else None


class GhcrRegistry:
    """The GitHub Container Registry over the OCI distribution API, with an anonymous pull token (the package is
    public; refit spec 5.7). Reads only."""

    _ACCEPT = ", ".join(
        (
            "application/vnd.oci.image.index.v1+json",
            "application/vnd.oci.image.manifest.v1+json",
            "application/vnd.docker.distribution.manifest.list.v2+json",
            "application/vnd.docker.distribution.manifest.v2+json",
        )
    )

    def __init__(self, timeout_s: float = 30.0) -> None:
        self.timeout_s = timeout_s
        self._token: str | None = None

    @staticmethod
    def _split(ref: str) -> tuple[str, str]:
        name, at, digest = ref.partition("@")
        if at:
            return name.removeprefix("ghcr.io/"), digest
        repo, _, tag = ref.rpartition(":")
        return repo.removeprefix("ghcr.io/"), tag

    def _get(self, url: str, accept: str) -> tuple[bytes, Mapping[str, str]]:
        if self._token is None:
            repo = REGISTRY.removeprefix("ghcr.io/")
            token_url = f"https://ghcr.io/token?scope=repository:{repo}:pull"
            with urllib.request.urlopen(token_url, timeout=self.timeout_s) as resp:  # noqa: S310 -- fixed https URL
                self._token = str(json.load(resp)["token"])
        headers = {"Authorization": f"Bearer {self._token}", "Accept": accept}
        req = urllib.request.Request(url, headers=headers)  # noqa: S310 -- an https URL on the fixed ghcr.io host
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 -- fixed https host
            return resp.read(), dict(resp.headers)

    def manifest_digest(self, ref: str) -> str:
        repo, reference = self._split(ref)
        _body, headers = self._get(f"https://ghcr.io/v2/{repo}/manifests/{reference}", self._ACCEPT)
        return str(headers.get("Docker-Content-Digest") or headers.get("docker-content-digest") or "")

    def labels(self, ref: str) -> Mapping[str, str]:
        repo, reference = self._split(ref)
        body, _ = self._get(f"https://ghcr.io/v2/{repo}/manifests/{reference}", self._ACCEPT)
        manifest: Any = json.loads(body)
        if "manifests" in manifest:  # an index: the linux/amd64 image is the one HF runs
            entry = next(
                m
                for m in manifest["manifests"]
                if m.get("platform", {}).get("os") == "linux" and m.get("platform", {}).get("architecture") == "amd64"
            )
            body, _ = self._get(f"https://ghcr.io/v2/{repo}/manifests/{entry['digest']}", self._ACCEPT)
            manifest = json.loads(body)
        config, _ = self._get(f"https://ghcr.io/v2/{repo}/blobs/{manifest['config']['digest']}", "*/*")
        return dict(json.loads(config).get("config", {}).get("Labels") or {})
