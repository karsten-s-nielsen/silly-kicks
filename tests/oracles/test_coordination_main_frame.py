"""The production oracle's combine (`_coordination_production.main_frame`) reads stored units as the toy oracles read
theirs (refit 4.144.0, owner ruling 55).

The toy oracles combine each unit's frame after a plain parquet round trip (`concat_categorical`: the twin of main's
one-share read). The production oracle starts from the STORED blob of a unit, which also holds the unit's stage
seconds, and for D2 takes one variant's rows (main wrote one share per variant)."""

from __future__ import annotations

import io

import pandas as pd

from scripts import _coordination_projection as cp
from scripts._coordination_corpus import UNIT_TIMING, concat_categorical
from tests.oracles._coordination_production import main_frame


def _units() -> dict[str, pd.DataFrame]:
    """Three units with different string values in different first-appearance order, a column only one unit holds,
    a column that is all None in one unit, an extension-dtype column and two variants."""
    out = {}
    for i, signals in enumerate((("spread", "centroid_x"), ("centroid_x", "width"), ("spread",))):
        rows = [{"provider": "idsse", "match_id": f"m{i}", "variant": v, "table": "pair", "signal_a": s,
                 "team_id": None if i == 1 else f"t{i}", "value": float(10 * i + k)}
                for v in ("vc_epsilon=0.5", "base") for k, s in enumerate(signals)]  # fmt: skip
        frame = pd.DataFrame(rows).assign(n_windows=pd.array([i] * len(rows), dtype="Int64"))
        out[f"idsse__m{i}"] = frame.assign(only_here="x") if i == 2 else frame
    return out


def _round_trip(frame: pd.DataFrame) -> pd.DataFrame:
    buf = io.BytesIO()
    frame.to_parquet(buf)
    return pd.read_parquet(io.BytesIO(buf.getvalue()))


def _stored(units) -> list[bytes]:
    """The units' blobs as a pipeline stores them: each long frame with its stage seconds on every row."""
    return cp.unit_blobs({k: cp.blob_unit(f.assign(**{UNIT_TIMING: '{"corpus": 1.0}'})) for k, f in units.items()})


def test_the_stored_units_combine_to_the_toy_oracles_frame():
    units = _units()
    want = concat_categorical([_round_trip(units[k]) for k in sorted(units)])
    got = main_frame(_stored(units))
    pd.testing.assert_frame_equal(got, want)  # values, dtypes, each categorical's category ORDER, column order
    assert UNIT_TIMING not in got.columns and list(want["signal_a"].cat.categories) == ["spread", "centroid_x", "width"]


def test_a_variant_read_is_the_combine_of_that_variants_rows():
    """Main's baseline shares held one variant each: the categories are the values of THAT variant's rows, in their
    first-appearance order (here the other variant's rows come first in every unit)."""
    units = {k: f[~((f["variant"] == "base") & (f["signal_a"] == "spread"))] for k, f in _units().items()}
    want = concat_categorical([_round_trip(f[f["variant"] == "base"]) for _k, f in sorted(units.items())])
    got = main_frame(_stored(units), "base")
    pd.testing.assert_frame_equal(got, want)
    assert set(got["variant"]) == {"base"} and list(got["signal_a"].cat.categories) == ["centroid_x", "width"]
    assert len(got) < len(main_frame(_stored(units)))  # non-vacuity: the filter removed rows
