"""The COMMITTED real StatsBomb 360 slice: its bytes, and the share of the pitch that it shows.

Mirrors ``tests/datasets/sportec/idsse_slice/``. StatsBomb open data is redistributable under the
**StatsBomb Public Data License (non-commercial)** -- see ``tests/datasets/statsbomb/README.md``
and ``NOTICE`` -- so unlike the owner-tier GS corpus a real slice can travel.

**Read with stdlib json, never statsbombpy.** That package is installed in some local envs and
declared nowhere in ``pyproject.toml``, so an ``importorskip``-guarded golden gate would be
vacuously green wherever it is absent -- the fixture-that-never-runs shape. This test cannot skip.

Slice: Women's World Cup 2023, match 3893795, 6 freeze-frames including a Goal Keeper event.
Digests in ``SOURCE_SHA``.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

from silly_kicks.providers.statsbomb import observed_pitch_fraction

_SLICE = pathlib.Path(__file__).resolve().parents[2] / "datasets" / "statsbomb" / "three-sixty"


def _frames_raw() -> list[dict]:
    return json.loads((_SLICE / "frames.json").read_text(encoding="utf-8"))


def test_the_slice_matches_its_recorded_digests():
    """SOURCE_SHA pins the bytes. A silently re-fetched or re-formatted slice changes every
    number downstream of it, and would otherwise do so invisibly."""
    recorded = {}
    for line in (_SLICE / "SOURCE_SHA").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split()
            recorded[name] = digest
    assert recorded, "SOURCE_SHA is empty"
    for name, digest in recorded.items():
        actual = hashlib.sha256((_SLICE / name).read_bytes()).hexdigest()
        assert actual == digest, f"{name} does not match SOURCE_SHA -- the slice was modified"


def test_observed_pitch_fraction_on_real_data_is_a_plausible_camera_view():
    """A broadcast frame sees part of the pitch, not none and not all of it."""
    fracs = [observed_pitch_fraction(r.get("visible_area") or []) for r in _frames_raw()]
    assert all(0.0 < f < 1.0 for f in fracs), f"implausible visible fractions: {fracs}"
