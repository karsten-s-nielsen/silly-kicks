"""Fixtures shared by the HF campaign tests."""

from __future__ import annotations

import pytest


@pytest.fixture
def commit2_datasets_mount_by_name(monkeypatch):
    """A committed campaign file can name a dataset that only the commit-2 record declares and stages: the release
    refit stages `tracking_corpus`, `events_corpus` and the other new datasets after commit 1 (refit plan, step 3b).
    A test of a campaign's jobs and instances reads no dataset registry, so an undeclared dataset mounts by its name,
    and a coordination job on one is labelled ``undeclared``; a declared one is read as it is in a launch."""
    import scripts.hf_jobs.campaign as C
    from scripts.hf_jobs.datasets import declared

    mounts, label, known = C._mounts, C._corpus_label, set(declared())
    monkeypatch.setattr(
        C,
        "_mounts",
        lambda names: mounts([n for n in names if n in known]) + tuple(n for n in names if n and n not in known),
    )
    monkeypatch.setattr(C, "_corpus_label", lambda j, args: label(j, args) if j.dataset in known else "undeclared")
