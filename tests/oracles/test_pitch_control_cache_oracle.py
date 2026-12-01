"""Oracle of the pitch-control cache family (refit spec 5.8b and 9): the Spearman kernel's per-frame player extraction
and the cache key equal the reference on EVERY frame of the SkillCorner, Gradient Sports and Sportec fixtures, bit for
bit; and the family's output column (``add_pitch_control``, a shared cache) equals the run with the reference key
patched back in.

Since the merge of main 4.145.0 (refit owner ruling 68) the extraction is main's columnar frame index
(``_index._SpearmanFrameIndex``: its per-frame rows replace ``_spearman._extract_frame_players``, which main deleted).
The oracle reads one index entry per frame and compares it with the reference copy of 6eee84ce's extraction.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.oracles.compare import first_difference
from silly_kicks.tracking.pitch_control import _cache
from silly_kicks.tracking.pitch_control._index import _SpearmanFrameIndex
from silly_kicks.tracking.pitch_control._params import SpearmanParams
from tests.oracles._reference.pitch_control_cache import extract_frame_players_reference, key_reference
from tests.tracking._provider_inputs import load_provider_frames, synthesize_actions

PROVIDERS = ("skillcorner", "gradientsports", "sportec")


@pytest.fixture(
    scope="module", params=[(p, v) for p in PROVIDERS for v in (True, False)], ids=lambda x: f"{x[0]}-v{x[1]}"
)
def frames(request):
    """The fixture frames with derived velocities (the family's input), and raw (the no-velocity extraction)."""
    from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames

    provider, with_velocity = request.param
    raw = load_provider_frames(provider)
    if not with_velocity:
        return raw.drop(columns=[c for c in ("vx", "vy") if c in raw.columns])
    if "vx" in raw.columns and raw["vx"].notna().any():
        return raw
    return derive_velocities(smooth_frames(raw))


def _per_frame(frames):
    for _key, frame in frames.groupby(["game_id", "period_id", "frame_id"], sort=True):
        yield frame


def _extracted(out):
    if out is None:
        return None
    pos, vel, is_gk, pids, teams = out
    return (pos, vel, is_gk, pids, teams.to_numpy(), str(teams.dtype))


def _index_extraction(frame):
    """The frame's player rows as main's columnar index holds them, in the reference's tuple shape (``None`` when
    no player survives the filter, as the reference returns)."""
    index = _SpearmanFrameIndex.from_slices([frame])
    if index.n_rows(0) == 0:
        return None
    rows = index.rows(0)
    return (index.pos[rows], index.vel[rows], index.is_gk[rows], index.player_ids(0), index.team_ids(0))


def test_the_extraction_equals_the_reference_on_every_frame(frames):
    n = 0
    for frame in _per_frame(frames):
        old = _extracted(extract_frame_players_reference(frame))
        new = _extracted(_index_extraction(frame))
        assert first_difference(old, new) is None, (frame["frame_id"].iloc[0], first_difference(old, new))
        n += 1
    assert n > 100  # non-vacuous


@pytest.mark.parametrize(("params", "decompose", "ball"), [(None, False, None), (SpearmanParams(), True, (52.5, 34.0))])
def test_the_cache_key_equals_the_reference_on_every_frame(frames, params, decompose, ball):
    team = frames.loc[~frames["is_ball"].astype(bool), "team_id"].dropna().iloc[0]
    for frame in _per_frame(frames):
        old = key_reference(frame, team, "spearman", params, decompose, ball)
        new = _cache.PitchControlCache._key(frame, team, "spearman", params, decompose, ball)
        assert old == new and [type(v) for v in (old or ())] == [type(v) for v in (new or ())]


def test_the_key_refuses_what_the_reference_refuses(frames):
    two = frames[frames["frame_id"].isin(frames["frame_id"].drop_duplicates().iloc[:2])]
    team = frames["team_id"].dropna().iloc[0]
    assert key_reference(two, team, "spearman", None, False, None) is None
    assert _cache.PitchControlCache._key(two, team, "spearman", None, False, None) is None
    assert _cache.PitchControlCache._key(two.drop(columns=["game_id"]), team, "spearman", None, False, None) is None
    assert _cache.PitchControlCache._key(two, team, "not_a_method", None, False, None) is None  # type: ignore[arg-type]


def test_the_family_output_equals_the_reference_run(frames, monkeypatch):
    from silly_kicks.tracking.features import add_pitch_control
    from silly_kicks.tracking.pitch_control import PitchControlCache

    if "vx" not in frames.columns:
        pytest.skip("the Spearman family needs velocities; the raw variant covers the extraction only")

    actions = synthesize_actions(frames, n_actions=30)
    new = add_pitch_control(actions, frames, pitch_control_cache=PitchControlCache())
    monkeypatch.setattr(_cache.PitchControlCache, "_key", staticmethod(key_reference))
    old = add_pitch_control(actions, frames, pitch_control_cache=PitchControlCache())
    assert first_difference(old, new) is None
    assert new.filter(like="pitch_control").notna().any().any()  # non-vacuous


def test_the_oracle_has_teeth(frames):
    frame = next(f for f in _per_frame(frames) if extract_frame_players_reference(f) is not None)
    old = _extracted(extract_frame_players_reference(frame))
    new = _extracted(_index_extraction(frame))
    assert old is not None and new is not None
    new[0][0, 0] = np.nextafter(new[0][0, 0], np.inf)
    assert first_difference(old, new) is not None
