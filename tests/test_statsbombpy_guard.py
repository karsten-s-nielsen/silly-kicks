"""The autouse guard catches a test that leaves ``statsbombpy.config.OPEN_DATA_PATHS`` changed."""

from __future__ import annotations

import pytest

from tests._statsbombpy_guard import check_no_leak

_PRISTINE = {"events": "https://raw.githubusercontent.com/statsbomb/open-data/master/data/events/{match_id}.json"}


def test_a_leaking_test_is_caught_and_the_dict_restored_in_place():
    current = {"events": "http://127.0.0.1:1/data/events/{match_id}.json"}  # a pin the test did not undo
    with pytest.raises(pytest.fail.Exception, match="OPEN_DATA_PATHS"):
        check_no_leak(_PRISTINE, current)
    assert current == _PRISTINE  # restored in place: statsbombpy.public binds the same dict object


def test_a_test_that_restores_the_dict_passes():
    check_no_leak(_PRISTINE, dict(_PRISTINE))


def test_without_statsbombpy_there_is_nothing_to_guard():
    check_no_leak(None, None)


def test_the_guard_runs_for_every_test(request):
    assert "_statsbombpy_open_data_guard" in request.fixturenames
