"""The batched-Kalman oracle at production scale (refit spec 5.8b and 9): every staged match, its RAW frames read
from the pining cache (pining stays off HF; this runs on the DGX), through ``smooth_frames`` + ``derive_velocities``
of the reference (one Kalman call per group and coordinate) and of the library (one batched Kalman per block of
groups), for the Kalman and the savgol smoother (the Kalman always runs for the uncertainty columns).

    python -m scripts.oracles.run_oracle --oracle kalman_ca --dataset <the staged dataset> --data-root <its root> \\
        --store <store> --run-all --workers K --allow-dirty

A unit is one staged match ``<provider>__<match id>``; its raw frames come from ``scripts._loader_pining.load_match``
with the loader's own smoothing step bypassed.
"""

from __future__ import annotations

from unittest import mock

_METHODS = ("kalman", "savgol")


def refs(ctx) -> list[str]:
    from scripts.oracles.tracking_families import refs as staged_refs

    return sorted(r.stem for r in staged_refs(ctx))


def load(ref, ctx) -> tuple:
    """``(unit, raw frames)``: the staged match's frames as the provider parse gives them, before any smoothing."""
    import scripts._loader_pining as lp
    import scripts._raw_build as rb

    provider, _, match_id = str(ref).partition("__")
    (match_ref,) = lp.list_match_refs(providers=[provider], match_ids={provider: [match_id]})
    # The builders call `_preprocess` from their own module (scripts._raw_build, moved out of the loader in refit
    # 4.144.0), so that is where it is replaced.
    with mock.patch.object(rb, "_preprocess", lambda frames, *, with_velocity=True: frames):
        loaded = lp.load_match(match_ref, events_only=False)
    return str(ref), loaded.frames


def _run(smooth, derive, frames) -> dict:
    return {method: derive(smooth(frames, method=method)) for method in _METHODS}


def old(unit, frames) -> dict:
    from tests.oracles._reference.kalman_ca import derive_velocities, smooth_frames

    return _run(smooth_frames, derive_velocities, frames)


def new(unit, frames) -> dict:
    from silly_kicks.tracking.preprocess import derive_velocities, smooth_frames

    return _run(smooth_frames, derive_velocities, frames)
