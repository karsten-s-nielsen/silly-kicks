"""The model-only publish guard (`scripts/_hub_publish.upload_model_only`).

Born from the 4.94.0 incident: `upload_folder(artifact_dir)` shipped the trainer's co-located
`_feature_cache/`, `shards/` (raw restricted frames) and `_probe_sample/` to public repos. The guard
uploads a fixed allowlist and fail-closes on any nested repo path afterwards.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts._hub_publish import MODEL_ONLY_ALLOWLIST, publish_model_with_card, upload_model_only


class _Sibling:
    def __init__(self, rfilename: str) -> None:
        self.rfilename = rfilename


class _Info:
    def __init__(self, files: list[str]) -> None:
        self.siblings = [_Sibling(f) for f in files]


class _FakeApi:
    """Records the upload/create calls and returns a controllable file listing from ``model_info``."""

    def __init__(self, repo_files: list[str]) -> None:
        self._files = repo_files
        self.upload_kwargs: dict = {}
        self.created: dict | None = None
        self.staged_files: set[str] = set()

    def create_repo(self, **kwargs) -> None:
        self.created = kwargs

    def create_branch(self, **kwargs) -> None:
        self.branches = [*getattr(self, "branches", []), kwargs]

    def upload_folder(self, **kwargs) -> None:
        self.upload_kwargs = kwargs
        # Capture what was actually staged, when the folder is real (the publish_model_with_card path);
        # the upload_model_only unit tests pass a non-existent "artifact-dir", so guard on is_dir().
        folder = Path(kwargs["folder_path"])
        self.staged_files = {f.name for f in folder.iterdir() if f.is_file()} if folder.is_dir() else set()

    def model_info(self, repo_id: str, revision: str | None = None):
        self.info_revision = revision
        return _Info(self._files)


def test_allowlist_is_model_only_and_excludes_training_internals():
    # The allowlist must cover every model file shape (model.json = xShot/xCross booster;
    # rfcde_weights.npz = ghost-GK; model.npz = ghost-outfield) and the metadata trio -- and nothing
    # that names a training-internal directory.
    assert set(MODEL_ONLY_ALLOWLIST) == {
        "model.json",
        "rfcde_weights.npz",
        "model.npz",
        "metadata.json",
        "metrics.json",
        "SHA256SUMS",
        "README.md",
    }
    assert not any(bad in "".join(MODEL_ONLY_ALLOWLIST) for bad in ("_feature_cache", "shards", "_probe_sample"))


def test_upload_passes_the_allowlist_as_allow_patterns():
    api = _FakeApi(["model.json", "metadata.json", "metrics.json", "SHA256SUMS"])
    upload_model_only(api, "artifact-dir", "silly-kicks/xshot-occurrence-v1", revision="release-4.144.0")
    assert api.upload_kwargs["allow_patterns"] == list(MODEL_ONLY_ALLOWLIST)
    assert api.upload_kwargs["repo_type"] == "model"
    assert api.upload_kwargs["repo_id"] == "silly-kicks/xshot-occurrence-v1"


def test_clean_model_only_repo_passes():
    api = _FakeApi(["model.json", "metadata.json", "metrics.json", "SHA256SUMS", "README.md", ".gitattributes"])
    upload_model_only(
        api, "artifact-dir", "silly-kicks/xcross-attempt-v1", revision="release-4.144.0"
    )  # must not raise


def test_publish_model_with_card_creates_repo_and_stages_card(tmp_path):
    # The shared publish seam every publish_* script uses: it create_repo's (idempotent), and it
    # stages the artifact's model files + the model card AS README.md into the uploaded folder -- so
    # the card can never be silently dropped and a brand-new repo is created rather than erroring.
    art = tmp_path / "artifact"
    art.mkdir()
    (art / "model.npz").write_bytes(b"weights")
    (art / "metadata.json").write_text("{}")
    (art / "SHA256SUMS").write_text("deadbeef  model.npz\n")
    card = tmp_path / "the-card.md"
    card.write_text("# model card\n")

    api = _FakeApi(["model.npz", "metadata.json", "SHA256SUMS", "README.md"])
    publish_model_with_card(
        api, str(art), "silly-kicks/ghost-outfield-v1", model_card=str(card), revision="release-4.144.0"
    )

    assert api.created == {"repo_id": "silly-kicks/ghost-outfield-v1", "repo_type": "model", "exist_ok": True}
    # The card was staged as README.md alongside the model files (not left behind).
    assert "README.md" in api.staged_files
    assert {"model.npz", "metadata.json", "SHA256SUMS"} <= api.staged_files


def test_publish_model_with_card_refuses_missing_card(tmp_path):
    api = _FakeApi([])
    with pytest.raises(SystemExit, match="does not exist"):
        publish_model_with_card(
            api, str(tmp_path), "silly-kicks/x", model_card=str(tmp_path / "nope.md"), revision="release-4.144.0"
        )
    assert api.created is None  # refused BEFORE create_repo / any network


@pytest.mark.parametrize(
    "leaked",
    [
        "shards/gradientsports__10502.parquet",
        "_probe_sample/frames.parquet",
        "_feature_cache/features.parquet",
    ],
)
def test_nested_path_after_upload_fails_closed(leaked):
    api = _FakeApi(["model.json", "metadata.json", "metrics.json", "SHA256SUMS", leaked])
    with pytest.raises(SystemExit) as exc:
        upload_model_only(api, "artifact-dir", "silly-kicks/ghost-gk-v1", revision="release-4.144.0")
    assert "PUBLISH LEAK GUARD" in str(exc.value)
    assert leaked in str(exc.value)


def test_publish_model_with_card_stages_the_card_with_lf_line_endings(tmp_path):
    art = tmp_path / "art"
    art.mkdir()
    (art / "model.npz").write_bytes(b"\x00")
    card = tmp_path / "the-card.md"
    card.write_bytes(b"---\r\nlicense: mit\r\n---\r\n# card\r\n")
    staged: dict = {}

    class _Capture(_FakeApi):
        def upload_folder(self, **kwargs) -> None:
            staged["readme"] = (Path(kwargs["folder_path"]) / "README.md").read_bytes()

    publish_model_with_card(
        _Capture(["model.npz", "README.md"]),
        str(art),
        "silly-kicks/x",
        model_card=str(card),
        revision="release-4.144.0",
    )
    assert staged["readme"] == b"---\nlicense: mit\n---\n# card\n"


# --- refit 4.144.0: a publish writes its release revision, never `main` of a registered repository -------


@pytest.mark.parametrize("revision", ["main", None, ""])
def test_publish_writes_a_tag_never_main(tmp_path, revision):
    art = tmp_path / "art"
    art.mkdir()
    (art / "model.json").write_text("{}")
    card = tmp_path / "card.md"
    card.write_text("# card\n")
    api = _FakeApi(["model.json"])
    with pytest.raises(SystemExit, match=r"release revision|never writes `main`"):
        upload_model_only(api, str(art), "silly-kicks/xshot-occurrence-v1", revision=revision)
    with pytest.raises(SystemExit, match=r"release revision|never writes `main`"):
        publish_model_with_card(
            api, str(art), "silly-kicks/xshot-occurrence-v1", model_card=str(card), revision=revision
        )
    assert api.created is None and not api.upload_kwargs  # refused before any network


def test_publish_uploads_to_its_release_branch(tmp_path):
    art = tmp_path / "art"
    art.mkdir()
    (art / "model.json").write_text("{}")
    card = tmp_path / "card.md"
    card.write_text("# card\n")
    api = _FakeApi(["model.json", "README.md"])
    publish_model_with_card(
        api, str(art), "silly-kicks/xshot-occurrence-v1", model_card=str(card), revision="release-4.144.0"
    )
    assert api.upload_kwargs["revision"] == "release-4.144.0" and api.info_revision == "release-4.144.0"
    assert api.branches[-1]["branch"] == "release-4.144.0"
