"""The statsbombpy package keeps its open-data URLs in ONE module dict (``statsbombpy.config.OPEN_DATA_PATHS``).

``scripts/_sb_open_data.pin_open_data_revision`` edits that dict in place (``statsbombpy.public`` binds the same
dict), so a test that pins it changes every later statsbombpy call of the process. The autouse guard in
``tests/conftest.py`` restores the dict after each test and fails the test that changed it.
"""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager

import pytest


def open_data_paths() -> MutableMapping[str, str] | None:
    """The live ``statsbombpy.config.OPEN_DATA_PATHS``, or None when statsbombpy is not installed."""
    try:
        from statsbombpy import config  # type: ignore[import-not-found]  # optional: the `hfjobs` group only
    except ImportError:
        return None
    return config.OPEN_DATA_PATHS


def restore_if_leaked(current: MutableMapping[str, str], pristine: dict[str, str]) -> bool:
    """Restore ``current`` to ``pristine`` in place. Returns True when it had changed (a leak)."""
    if dict(current) == pristine:
        return False
    current.clear()
    current.update(pristine)
    return True


def check_no_leak(pristine: dict[str, str] | None, current: MutableMapping[str, str] | None) -> None:
    """Restore the dict and fail the test when it changed. ``None`` (no statsbombpy) has nothing to guard."""
    if pristine is None or current is None:
        return
    if restore_if_leaked(current, pristine):
        pytest.fail(
            "this test changed statsbombpy.config.OPEN_DATA_PATHS and did not restore it: wrap the pin "
            "in tests._statsbombpy_guard.preserved_open_data_paths()",
            pytrace=False,
        )


@contextmanager
def preserved_open_data_paths() -> Iterator[None]:
    """Restore ``statsbombpy.config.OPEN_DATA_PATHS`` in place on exit (a no-op without statsbombpy)."""
    paths = open_data_paths()
    saved = None if paths is None else dict(paths)
    try:
        yield
    finally:
        if paths is not None and saved is not None:
            restore_if_leaked(paths, saved)
