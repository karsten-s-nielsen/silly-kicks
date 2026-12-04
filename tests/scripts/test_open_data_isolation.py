"""statsbombpy's ``config.OPEN_DATA_PATHS`` is a process-global dict that ``pin_open_data_revision`` edits in place.

A test that pins it to a toy server (``test_dataset_read_audit`` runs the open-data stages in-process) must restore
it: ``monkeypatch`` restores the environment, not the dict, and every later statsbombpy call of the process would read
a stopped server. ``tests._statsbombpy_guard.preserved_open_data_paths`` restores it; the autouse guard of
``tests/conftest.py`` fails a test that does not. These tests run on the real statsbombpy dict (the ``hfjobs`` group
installs statsbombpy; elsewhere they skip, and ``tests/test_statsbombpy_guard.py`` covers the guard on a plain dict).
The two tests run in file order: the first pins and restores, the second sees the default paths.
"""

from __future__ import annotations

import pytest

pytest.importorskip("statsbombpy")

_TOY = "http://127.0.0.1:9"


def test_a_pin_inside_the_preserved_block_moves_the_dict_and_restores_it(monkeypatch):
    from statsbombpy import config  # type: ignore[import-not-found]

    import scripts._sb_open_data as O
    from tests._statsbombpy_guard import preserved_open_data_paths

    before = dict(config.OPEN_DATA_PATHS)
    monkeypatch.setenv(O.OPEN_DATA_BASE_ENV, _TOY)
    with preserved_open_data_paths():
        O.pin_open_data_revision("0" * 40)
        assert any(_TOY in u for u in config.OPEN_DATA_PATHS.values())  # non-vacuity: the dict really moved
    assert dict(config.OPEN_DATA_PATHS) == before


def test_b_the_next_test_sees_the_default_paths():
    from statsbombpy import config  # type: ignore[import-not-found]

    assert config.OPEN_DATA_PATHS
    assert not any(_TOY in u for u in config.OPEN_DATA_PATHS.values())


def test_the_guard_fails_a_test_that_leaves_the_pin(monkeypatch):
    from statsbombpy import config  # type: ignore[import-not-found]

    import scripts._sb_open_data as O
    from tests._statsbombpy_guard import check_no_leak

    pristine = dict(config.OPEN_DATA_PATHS)
    monkeypatch.setenv(O.OPEN_DATA_BASE_ENV, _TOY)
    O.pin_open_data_revision("0" * 40)
    with pytest.raises(pytest.fail.Exception, match="OPEN_DATA_PATHS"):
        check_no_leak(pristine, config.OPEN_DATA_PATHS)
    assert dict(config.OPEN_DATA_PATHS) == pristine  # restored in place
