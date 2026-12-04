"""D1's occlusion source against main's reducers (refit 4.144.0; spec
docs/superpowers/specs/2026-11-23-group-e-map-side-projection-design.md sections 4.3 and 6).

On planted frames whose per-construct records are estimable for both providers -- so each provider's fallback-free
``min_observed_fraction`` is finite and `_thin_providers`' bootstrap RUNS -- `build_derivation` gives the same
``derivation.json`` three ways: main's reducers (the reference copy of 6eee84ce, with the live module's
``weighted_quantile`` patched to main's numpy call), the live code over the frame, and the live code over the units'
blobs and construct-range buckets."""

from __future__ import annotations

import io
import json
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import scripts.derive_coordination_params as live
from scripts import _coordination_projection as cp
from scripts._coordination_corpus import concat_categorical
from silly_kicks.coordination._columns import COORD_METHOD_FAMILIES
from tests.scripts._projection_mutations import invisible_drops

# main's weighted_quantile is the numpy call np.quantile(weights=), numpy >= 2 (spec section 6: the floor leg skips)
_NUMPY_2 = np.lib.NumpyVersion(np.__version__) >= "2.0.0"
pytestmark = pytest.mark.skipif(not _NUMPY_2, reason="numpy 2 is the oracle (weights=)")

_CLEAN = {"commit": "0" * 40, "dirty": False, "tree_state": "clean"}
_PROVIDERS = ("gradientsports", "idsse")


def _units() -> dict[str, pd.DataFrame]:
    """One occlusion frame per match: 16 matches per provider (so every bootstrap draw holds the 5 distinct matches a
    bin needs and the SE is finite), two constructs per family (errors crossing 0.5 x the between-match SD at bin 0.6
    in the odd matches, at 0.9 in the even ones: a resample's value depends on which matches it draws, so the SE is not
    0), the small quantities; `late` exists only in the later provider's units. In the first family, the first
    provider's match 00 has no ``occ_full`` rows and its match 01 no ``occ_err`` rows, so a family's match order
    depends on both quantities (the mutation test)."""
    out = {}
    for pi, prov in enumerate(_PROVIDERS):
        for m in range(16):
            mid, rows = f"{prov[:2]}{m:02d}", []
            for fi, fam in enumerate(COORD_METHOD_FAMILIES):
                for construct in ("a", "b", *(("late",) if pi else ())):
                    base = {"provider": prov, "match_id": mid, "family": fam, "construct": f"{fam}.{construct}",
                            "column": "c", "kind": "linear", "gap_s": None}  # fmt: skip
                    if (pi, m, fi) != (0, 0, 0):
                        rows += [{**base, "quantity": "occ_full", "obs_bin": None, "value": 1.0 + 0.3 * m + 0.05 * w}
                                 for w in range(3)]  # fmt: skip
                    if (pi, m, fi) != (0, 1, 0):
                        rows += [{**base, "quantity": "occ_err", "obs_bin": b, "value": v + 0.001 * m}
                                 for b, v in ((0.3, 2.0), (0.6, 0.05 if m % 2 else 1.5), (0.9, 0.02))]  # fmt: skip
            small = {"provider": prov, "match_id": mid, "family": None, "construct": None, "column": None, "kind": None}
            rows += [{**small, "quantity": "bridge_rmse", "obs_bin": None, "gap_s": g, "value": 0.01 * g}
                     for g in (0.5, 1.0, 2.0)]  # fmt: skip
            rows += [{**small, "quantity": q, "obs_bin": None, "gap_s": None, "value": v}
                     for q, v in (("noise_rms", 0.1), ("gk_rate", 0.2 + 0.01 * m))]  # fmt: skip
            out[f"{prov}__{mid}"] = pd.DataFrame(rows)
    return out


def _round_trip(df: pd.DataFrame) -> pd.DataFrame:
    buf = io.BytesIO()
    df.to_parquet(buf)
    return pd.read_parquet(io.BytesIO(buf.getvalue()))


def _passes_a_b():
    a = pd.DataFrame([{"provider": p, "match_id": f"{p[:2]}{m:02d}", "cutoff_hz": 0.3 + 0.01 * m}
                      for p in _PROVIDERS for m in range(16)])  # fmt: skip
    b = pd.DataFrame(columns=["provider", "match_id", "quantity", "signal", "gap_s", "value", "duration_s"])
    return a, b


def _dumps(d: dict) -> str:
    return json.dumps(d, indent=2, default=str)


#: A fixed witness for the mutation test, not a part of D1's contract. `bootstrap_draws` seeds from the input-contract
#: digest, so without a pin every change of D1's contract draws new resamples. "A declared read matters" claims that
#: one input exists for which the output changes, and one fixed seed proves it. On a seed that moves, the 12 draws can
#: give the same SE by chance: the 4.151.0 merge moved the digest to ccae0773, which hides the drop of match_order's
#: occ_err rows. Measured 2026-12-04: that drop shows on this digest (14f281e9's) and on 7 of 8 other digests.
_WITNESS_DIGEST = "d882e0abc49030f1b8e3fe626b426c31d25a941c5aae521d55c87d88553f6acd"


@pytest.fixture(scope="module")
def derivations():
    from tests.oracles._reference import coordination_d1_reducers as ref

    real = live.input_contract()

    def witness() -> dict:
        return {**real, "digest": _WITNESS_DIGEST}

    units = _units()
    occ_df = concat_categorical([_round_trip(units[k]) for k in sorted(units)])
    a, b = _passes_a_b()
    kw = {"n_boot": 12, "occlusion_width_m": 40.0, "occlusion_n_calibrated": 3}
    with pytest.MonkeyPatch.context() as pin:  # the witness seed on both sides, for the module's whole run
        pin.setattr(live, "input_contract", witness)
        pin.setattr(ref, "input_contract", witness)
        with pytest.MonkeyPatch.context() as mp:  # main's numpy quantile, for the old side only (spec section 6)
            mp.setattr(live, "weighted_quantile", ref.weighted_quantile)
            main = ref.build_derivation(a, b, occ_df, _CLEAN, **kw)
        frame = live.build_derivation(a, b, occ_df, _CLEAN, **kw)
        blobs = cp.unit_blobs({k: _round_trip(cp.blob_unit(f)) for k, f in units.items()})

        def streamed():  # the pipeline's path: the reduce's buckets, then the source over the blobs (reads PROJECTIONS)
            rows, columns = cp.PROJECTIONS["d1_occlusion"]["constructs"]
            buckets = cp.construct_buckets(blobs, n=4, columns=columns, rows=rows)
            return live.build_derivation(a, b, live.OcclusionSource.from_blobs(blobs, buckets), _CLEAN, **kw)

        yield SimpleNamespace(main=main, frame=frame, streamed=streamed(), run=streamed)


def test_the_fixture_runs_every_occlusion_path(derivations):
    main = derivations.main
    se = main["thin_providers"]["min_observed_fraction"]
    assert se and all(np.isfinite(v) for block in se.values() for v in block["se"].values())  # the bootstrap ran
    assert any(v > 0 for block in se.values() for v in block["se"].values())  # and the drawn matches move it
    detail = main["occlusion"]["per_construct"]
    assert any(c["estimable"] for fam in detail.values() for c in fam["constructs"].values())


def test_the_frame_source_equals_mains_reducers(derivations):
    assert _dumps(derivations.frame) == _dumps(derivations.main)


def test_the_streamed_source_equals_mains_reducers(derivations):
    assert _dumps(derivations.streamed) == _dumps(derivations.main)


def _summaries_frames():
    """Planted frames for `_distribution_summaries`: categorical occlusion columns with a family whose every value is
    not finite, NaN and inf values, a NaN family key and a float key with NaN (``gap_s``); object id columns in the
    pass frames; every non-categorical key (``gap_s``, ``signal``) first appears out of sorted order, so main's sorted
    groups are pinned (reviews: the sort of `_groups`)."""
    nan, inf = float("nan"), float("inf")
    occ = pd.DataFrame(
        [(p, f"m{m}", q, fam, g, v)
         for p in _PROVIDERS for m in range(3)
         for q, fam, g, v in (("occ_err", "relative_phase", None, 0.1 * m), ("occ_err", "relative_phase", None, inf),
                              ("occ_err", "spectral", None, nan), ("occ_err", None, None, 0.5),
                              ("occ_full", "relative_phase", None, 1.0 + m), ("bridge_rmse", None, 1.0, 0.3),
                              ("bridge_rmse", None, 0.5, 0.01 * m), ("bridge_rmse", None, nan, 0.2),
                              ("noise_rms", None, None, 0.1))],
        columns=["provider", "match_id", "quantity", "family", "gap_s", "value"],
    ).astype({c: "category" for c in ("provider", "match_id", "quantity", "family")})  # fmt: skip
    a = pd.DataFrame({"provider": ["idsse", "idsse", "gradientsports"], "match_id": ["1", "2", "1"],
                      "cutoff_hz": [0.4, nan, 0.5]})  # fmt: skip
    b = pd.DataFrame({"provider": ["idsse"] * 5, "match_id": ["1", "1", "2", "2", "1"],
                      "quantity": ["boundary_f1", "boundary_f1", "vc_epsilon", "vc_epsilon", "boundary_f1"],
                      "signal": [None, None, "spread", "centroid_x", None], "gap_s": [2.0, nan, None, None, 1.0],
                      "value": [0.7, 0.8, 0.02, 0.03, nan]})  # fmt: skip
    return a, b, occ


def test_the_summaries_equal_mains_on_non_finite_values_and_missing_keys():
    """The summaries read integer codes and masks, and give main's dict (the reference copy's
    `_distribution_summaries` over main's `_summary`)."""
    from tests.oracles._reference import coordination_d1_reducers as ref

    a, b, occ = _summaries_frames()
    assert _dumps(live._distribution_summaries(a, b, occ)) == _dumps(ref._distribution_summaries(a, b, occ))


def test_the_summaries_of_a_quantity_hold_no_copy_of_the_frame():
    """Spec 4.4: over the occlusion summaries frame (about 430M rows in the corpus) the
    summaries hold integer codes and one mask at a time -- no copy of the frame, no string object per row: the peak
    allocation stays under 16 bytes a row (measured: about 12; main's groupby copies: about 130; the quantile's own
    copy back: about 19)."""
    n, rng = 400_000, np.random.default_rng(0)
    families = np.asarray(COORD_METHOD_FAMILIES)
    frame = pd.DataFrame({
        "provider": pd.Categorical(np.where(np.arange(n) % 3, "gradientsports", "idsse")),
        "match_id": pd.Categorical((np.arange(n) % 40).astype(str)),
        "quantity": pd.Categorical(np.where(np.arange(n) % 100, "occ_err", "occ_full")),
        "family": pd.Categorical(families[np.where(rng.random(n) < 0.8, 0, rng.integers(1, len(families), n))]),
        "value": rng.random(n),
    })  # fmt: skip
    tracemalloc.start()
    try:
        live._distribution_summaries(pd.DataFrame(), pd.DataFrame(), frame)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak / n < 16


#: The declared columns whose drop the derivation does not show, each with why (asserted exactly).
_DETERMINED: dict[tuple[str, str, str], str] = {}


def test_every_declared_column_and_row_group_matters(derivations):
    """Spec 6's mutation test on D1's occlusion reads: each declared column and each row group, dropped in turn,
    changes ``derivation.json`` (or fails the read)."""
    invisible = invisible_drops("d1_occlusion", lambda: _dumps(derivations.run()), _dumps(derivations.main))
    assert invisible == set(_DETERMINED)
