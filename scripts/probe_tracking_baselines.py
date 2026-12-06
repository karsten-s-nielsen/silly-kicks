"""The per-provider tracking statistics behind the realistic synthetic fixtures (PR-S19; refit 4.144.0).

``tests/datasets/tracking/empirical_probe_baselines.json`` gives the synthetic generators
(``tests/datasets/tracking/<provider>/generate_synthetic.py``, ``_generator_common.inject_realistic_edge_cases``)
their frame rate and the rates of their edge cases: off-pitch player y, NaN ball coordinates, off-pitch ball x.

Sources (refit 4.144.0, owner ruling 13)
----------------------------------------
PR-S19 read the statistics from the Databricks gold mart (Metrica, IDSSE, SkillCorner) and from one local Gradient
Sports file. Neither source is available to this repository's jobs, so this ADR-128 pipeline reads:

- Gradient Sports, IDSSE (key ``sportec``) and SkillCorner: every match of the staged tracking corpus, as canonical
  frames (SPADL metres, 105 x 68);
- Metrica: the committed test dataset ``tests/datasets/tracking/metrica/lakehouse_derived.parquet`` (a slice of the
  same mart table, StatsBomb units, 120 x 80).

Every rate is a fraction of PLAYER rows (one row per player per frame, as the mart was), measured against the
provider's own pitch frame; a ball rate reads the ball of the row's frame (a frame without a ball row counts as a NaN
ball). The percentiles pool per-match histograms of bin width ``BIN`` (0.01 m/s, 0.01 pitch units), so they are exact
to that width and every unit stays small. A value the sources cannot measure (Metrica's native-speed flag) keeps its
declared default (``_DECLARED_DEFAULTS``).

Usage
-----
    python -m scripts.probe_tracking_baselines --run-all --out <dir> [--dataset tracking_corpus]

Writes ``empirical_probe_baselines.json``. It replaces the committed file only after the owner has seen the
differences and the tests that read it (owner ruling 13).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._parquet_bytes import read_parquet_file
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

REPO = Path(__file__).resolve().parents[1]
METRICA_REL = "tests/datasets/tracking/metrica/lakehouse_derived.parquet"

#: The histogram bin width of the speed and distance percentiles.
BIN = 0.01

#: (x length, y width) of each pitch frame: the off-pitch bounds.
_PITCH = {"spadl_105x68": (105.0, 68.0), "statsbomb_120x80": (120.0, 80.0)}

#: The staged provider name -> its key in the JSON (the generators' names).
_JSON_KEY = {"idsse": "sportec"}

#: The four providers the JSON must carry, each measured.
_PROVIDERS = ("metrica", "sportec", "skillcorner", "gradientsports")

#: Values a source cannot measure (PR-S19's documented defaults): Metrica tracking carries no speed of its own.
_DECLARED_DEFAULTS = {
    "metrica": {"frame_rate_p50": 25.0, "speed_native_supplied": False},
    "sportec": {"frame_rate_p50": 25.0, "speed_native_supplied": True},
    "skillcorner": {"frame_rate_p50": 10.0, "speed_native_supplied": False},
    "gradientsports": {"frame_rate_p50": 30.0, "speed_native_supplied": True},
}

_COUNT_COLS = ["provider", "units", "stat", "bin", "n"]
_HISTOGRAMS = ("frame_rate", "period", "speed", "dist")
_COUNTS_SCHEMA = "probe_counts_v1"


def frame_rows(frames: pd.DataFrame) -> pd.DataFrame:
    """One row per player per frame of canonical tracking ``frames``, with the ball of its frame (NaN when the frame
    has no ball row) and whether its speed is the provider's own. Coordinates upcast to float64."""
    is_ball = frames["is_ball"].astype(bool).to_numpy()
    players = frames.loc[~is_ball, ["period_id", "frame_id", "frame_rate", "x", "y", "speed", "speed_source"]]
    ball = (
        frames.loc[is_ball, ["period_id", "frame_id", "x", "y"]]
        .drop_duplicates(["period_id", "frame_id"])
        .rename(columns={"x": "ball_x", "y": "ball_y"})
    )
    rows = players.merge(ball, on=["period_id", "frame_id"], how="left", sort=False)
    return pd.DataFrame(
        {
            "period": rows["period_id"].to_numpy(),
            "frame_rate": rows["frame_rate"].to_numpy(dtype="float64"),
            "x": rows["x"].to_numpy(dtype="float64"),
            "y": rows["y"].to_numpy(dtype="float64"),
            "speed": rows["speed"].to_numpy(dtype="float64"),
            "ball_x": rows["ball_x"].to_numpy(dtype="float64"),
            "ball_y": rows["ball_y"].to_numpy(dtype="float64"),
            "speed_native": rows["speed_source"].astype(str).eq("native").to_numpy(),
        }
    )


def _hist(values: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    v = values[np.isfinite(values)]
    return np.unique(np.floor(np.maximum(v, 0.0) / scale).astype("int64"), return_counts=True)


def row_counts(rows: pd.DataFrame, *, provider: str, units: str, n_matches: int = 1) -> pd.DataFrame:
    """The counts and histograms of one match's player ``rows`` (`frame_rows`, or the Metrica mart slice): long
    form (``provider``, ``units``, ``stat``, ``bin``, ``n``); `pool` sums them over matches."""
    xmax, ymax = _PITCH[units]
    x, y, bx, by, sp = (rows[c].to_numpy(dtype="float64") for c in ("x", "y", "ball_x", "ball_y", "speed"))
    scalars = {
        "match": n_matches,
        "rows": len(rows),
        "nan_x": np.isnan(x).sum(),
        "nan_y": np.isnan(y).sum(),
        "nan_ball_x": np.isnan(bx).sum(),
        "nan_ball_y": np.isnan(by).sum(),
        "nan_speed": np.isnan(sp).sum(),
        "off_x": ((x < 0) | (x > xmax)).sum(),
        "off_y": ((y < 0) | (y > ymax)).sum(),
        "off_ball_x": ((bx < 0) | (bx > xmax)).sum(),
    }
    if "speed_native" in rows.columns:
        scalars["speed_native"] = rows["speed_native"].to_numpy(dtype=bool).sum()
    records = [(stat, 0, int(n)) for stat, n in scalars.items()]
    for stat, values, scale in (
        ("frame_rate", rows["frame_rate"].to_numpy(dtype="float64"), 1e-3),
        ("period", rows["period"].to_numpy(dtype="float64"), 1.0),
        ("speed", sp, BIN),
        ("dist", np.hypot(x - bx, y - by), BIN),
    ):
        bins, ns = _hist(values, scale)
        records += [(stat, int(b), int(n)) for b, n in zip(bins, ns, strict=True)]
    out = pd.DataFrame(records, columns=["stat", "bin", "n"])
    out.insert(0, "units", units)
    out.insert(0, "provider", provider)
    return out.astype({"bin": "int64", "n": "int64"})


def pool(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """The sum of count tables, in sorted (``provider``, ``units``, ``stat``, ``bin``) order."""
    tables = [t for t in tables if len(t)]
    if not tables:
        return pd.DataFrame({c: pd.Series(dtype="int64" if c in ("bin", "n") else "object") for c in _COUNT_COLS})
    keys = ["provider", "units", "stat", "bin"]
    return pd.concat(tables, ignore_index=True).groupby(keys, sort=True, observed=True)["n"].sum().reset_index()


def _pct(counts: pd.DataFrame, stat: str, q: float, scale: float) -> float | None:
    h = counts[counts["stat"] == stat].sort_values("bin")
    if h.empty:
        return None
    cum = h["n"].to_numpy().cumsum()
    i = int(np.searchsorted(cum, q * cum[-1], side="left"))
    return round(float(h["bin"].iloc[i]) * scale, 6)


def provider_stats(counts: pd.DataFrame) -> dict:
    """The JSON entry of ONE provider's pooled counts."""
    (units,) = counts["units"].unique()
    one = counts[~counts["stat"].isin(_HISTOGRAMS)]
    n = dict(zip(one["stat"], one["n"].astype(int), strict=True))
    rows = n["rows"]
    out = {
        "frame_rate_p50": _pct(counts, "frame_rate", 0.5, 1e-3),
        "n_periods": int((counts["stat"] == "period").sum()),
        "nan_rate_x": n["nan_x"] / rows,
        "nan_rate_y": n["nan_y"] / rows,
        "nan_rate_ball_x": n["nan_ball_x"] / rows,
        "nan_rate_ball_y": n["nan_ball_y"] / rows,
        "nan_rate_speed": n["nan_speed"] / rows,
        "speed_ms_p50": _pct(counts, "speed", 0.5, BIN),
        "speed_ms_p99": _pct(counts, "speed", 0.99, BIN),
        "distance_to_ball_p50": _pct(counts, "dist", 0.5, BIN),
        "distance_to_ball_p95": _pct(counts, "dist", 0.95, BIN),
        "off_pitch_x_rate": n["off_x"] / rows,
        "off_pitch_y_rate": n["off_y"] / rows,
        "off_pitch_ball_x_rate": n["off_ball_x"] / rows,
        "n_matches": n["match"],
        "n_rows": rows,
        "units": units,
    }
    if "speed_native" in n:
        out["speed_native_supplied"] = n["speed_native"] / rows >= 0.5
    return out


def metrica_counts() -> pd.DataFrame:
    """The counts of the committed Metrica test dataset (the mart's wide form: the ball as columns of each row)."""
    df = read_parquet_file(REPO / METRICA_REL)
    rows = pd.DataFrame(
        {
            "period": df["period"].to_numpy(),
            "frame_rate": df["frame_rate"].to_numpy(dtype="float64"),
            "x": df["x"].to_numpy(dtype="float64"),
            "y": df["y"].to_numpy(dtype="float64"),
            "speed": df["speed_ms"].to_numpy(dtype="float64"),
            "ball_x": pd.to_numeric(df["ball_x"]).to_numpy(dtype="float64"),
            "ball_y": pd.to_numeric(df["ball_y"]).to_numpy(dtype="float64"),
        }
    )
    return row_counts(rows, provider="metrica", units="statsbomb_120x80", n_matches=int(df["match_id"].nunique()))


def baselines_document(counts: pd.DataFrame, *, dataset: str, prov: dict) -> dict:
    """The JSON of every provider's pooled ``counts``; a provider of `_PROVIDERS` without rows is refused."""
    missing = [p for p in _PROVIDERS if not (counts["provider"] == p).any()]
    if missing:
        raise ValueError(f"no measured rows for {missing}: the JSON must measure all of {list(_PROVIDERS)}")
    providers = {}
    for p in _PROVIDERS:
        entry = provider_stats(counts[counts["provider"] == p])
        for k, v in _DECLARED_DEFAULTS[p].items():
            if entry.get(k) is None:
                entry[k] = v
        entry["source"] = METRICA_REL if p == "metrica" else f"{dataset} (staged tracking corpus)"
        providers[p] = entry
    return {
        "percentile_bin_width": BIN,
        "run_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "providers": providers,
    }


# ---- the ADR-128 pipeline -------------------------------------------------------------------------------------------


def _refs(ctx):
    from scripts._driver_sources import staged_source

    p = ctx.params
    providers = [x for x in p["providers"].split(",") if x]
    return staged_source(
        ctx.data_root, p["dataset"], providers=providers, max_per_provider=p["max_matches_per_provider"]
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref)


def _match_counts(item, ctx) -> pd.DataFrame:
    provider = str(item.provider)
    return row_counts(frame_rows(item.frames), provider=_JSON_KEY.get(provider, provider), units="spadl_105x68")


def _report(key, ctx) -> FileSet:
    doc = baselines_document(
        pool([metrica_counts(), ctx.upstream("frames")]), dataset=ctx.params["dataset"], prov=ctx.prov
    )
    for name, entry in doc["providers"].items():
        print(f"{name}: {entry['n_matches']} matches, {entry['n_rows']} player rows ({entry['units']})")
    return FileSet({"empirical_probe_baselines.json": (json.dumps(doc, indent=2) + "\n").encode("utf-8")})


PIPELINE = Pipeline(
    name="probe_tracking_baselines",
    module="scripts.probe_tracking_baselines",
    params=(
        Param("dataset", str, "tracking_corpus", help="the staged tracking corpus"),
        Param("providers", str, "gradientsports,idsse,skillcorner"),
        Param("max_matches_per_provider", int, None, help="Dev smoke only; a capped run is not a result."),
    ),
    stages=(
        ItemStage(
            name="frames",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_match_counts,
            reduce=lambda r, ctx: pool([r[k] for k in sorted(r)]),
            params=("providers", "max_matches_per_provider"),
            declare=lambda p: {"schema": _COUNTS_SCHEMA, "bin_width": BIN},
            uses_dataset=True,
        ),
        Stage(
            name="report", units=lambda ctx: ["only"], work=_report, needs=("frames",), reduce=lambda r, ctx: r["only"]
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
