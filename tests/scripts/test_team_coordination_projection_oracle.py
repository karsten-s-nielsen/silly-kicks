"""D3's projection oracle, its precondition and its mutation test (refit 4.144.0; spec
docs/superpowers/specs/2026-11-23-group-e-map-side-projection-design.md section 6).

On the toy, the report from the projected path (blob units, lazy table reads, the Tier B projections, construct-range
buckets) equals the report from main's combine (`concat_categorical` over the same units, then `build_report`) value
for value. The units are computed once, with 19 surrogates instead of D3's 199: the surrogate count changes the
numbers both paths read, never how they read them (the toy's passes at 199 surrogates took 16.7 min on a laptop). The
metrics pass reads a richer toy than the pipeline's -- two periods, shots and tackles, one match id for both providers,
a band its short periods resolve -- so every hypothesis is assessable (the precondition); derived units add the unit
shapes the dtype and order rules need."""

from __future__ import annotations

import dataclasses
import io
import json

import numpy as np
import pandas as pd
import pytest

import scripts.validate_team_coordination as d
from scripts import _coordination_projection as cp
from scripts._coordination_corpus import campaign_params, concat_categorical, split_tables
from scripts._coordination_hypotheses import evaluate_hypotheses
from tests.scripts._projection_mutations import invisible_drops

_PROV = {"commit": "c" * 40, "dirty": False, "tree_state": "clean", "tree_hash": "t"}
_WIDTH_M = 20.0
_PROVIDERS = ("skillcorner", "idsse")
#: The metrics pass's band (cycles per minute): two periods of its low edge (40 s) fit the toy's live run (49 s of
#: each 75 s period), so spectral (H4) has median frequencies; the toy's oscillation (4 cpm) sits inside it.
_BAND_CPM = (3.0, 6.0)
#: The statistics each hypothesis gives finite on the full input (spec 6's precondition: no `_has` guard answers).
_FINITE = {
    "H1": ("p_value", "longitudinal_circ_mean_deg"),
    "H2": ("positive_share", "median_abs_lag_s"),
    "H3": ("p_anti_phase", "p_attack_phase"),
    "H4": ("below_ceiling_share", "p_first_gt_second"),
    "H5": ("p_x_gt_y", "tost_p_lower", "tost_p_upper"),
    "H6": ("quartiles_x", "quartiles_y"),
    "H7": ("bc_share", "switch_share", "surrogate_95"),
}


def _round_trip(df: pd.DataFrame) -> pd.DataFrame:
    buf = io.BytesIO()
    df.to_parquet(buf)
    return pd.read_parquet(io.BytesIO(buf.getvalue()))


def _rich_toy(root):
    """The metrics pass's input: per provider one match with the SAME match id (provider-scoped ids collide) and its
    own game id (main's H1 keys hold no provider: it raises on a shared one), two 75 s periods (H4's halves),
    possessions ending in shots and tackles (H3)."""
    from scripts._toy_coordination import make_coordination_actions, make_coordination_match
    from scripts._toy_corpora import stage_match

    for i, provider in enumerate(_PROVIDERS):
        frames = make_coordination_match(seconds=75.0, periods=2, provider=provider, oscillation_cpm=4.0,
                                         dead_intervals=((20.0, 26.0),)).assign(game_id=700 + i)  # fmt: skip
        actions = make_coordination_actions(frames, goals=(36.0, 48.0), restarts=((12.0, "tackle"), (60.0, "tackle")))
        stage_match(root / "toyrich", provider, "700", frames, actions, 1)
    (root / "toyrich" / "exclusions.json").write_text("{}", encoding="utf-8")
    return root


def _shaped(metrics: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Spec 6's unit shapes: a unit that lacks a table (and, a detection gap, one half's ``centroid_y`` pair rows: H1's
    keys hold no match id, so its rows no longer pair by position) and a unit whose long frame holds one table
    (``windows``: also a match with no family rows), each its own match; two providers of which one lacks a table."""
    out = {k: f[f["table"] != "team_sync"] if k.startswith("idsse") else f for k, f in metrics.items()}
    key = min(k for k in metrics if k.startswith("skillcorner"))
    base = metrics[key]
    gap = (base["table"] == "pair") & (base["signal_a"] == "centroid_y") & (base["period_id"] == 2)
    out[f"{key}.lacks_rsi"] = base[(base["table"] != "rsi") & ~gap].assign(match_id="701", game_id="711")
    out[f"{key}.windows_only"] = base[base["table"] == "windows"].assign(match_id="702", game_id="712")
    return out


def _agreeing_match():
    """An IDSSE match whose events and whose ball state each hold ONE dead interval above the stoppage floor (25 s): a
    throw-in 30 s after the row before it, over 26 s of dead ball. Its agreement row holds finite precision, recall
    and IoU (the pipeline toy's dead ball is 6 s: both sides are empty there, and all three are NaN)."""
    from scripts._toy_coordination import make_coordination_actions, make_coordination_match
    from tests.scripts._fake_corpus import make_loaded

    frames = make_coordination_match(seconds=120.0, provider="idsse", dead_intervals=((32.0, 58.0),))
    frames = frames.assign(game_id=720)
    actions = make_coordination_actions(frames, restarts=((60.0, "throw_in"),), possession_every_s=30.0)
    return make_loaded("idsse", "720", frames=frames, actions=actions)


@pytest.fixture(scope="module")
def units(tmp_path_factory):
    from scripts._driver_sources import staged_source
    from scripts._toy_corpora import TOY_BUILDERS

    root = tmp_path_factory.mktemp("data")
    plain = staged_source(TOY_BUILDERS["scripts.validate_team_coordination"](root), "toycoord", providers=_PROVIDERS)
    rich = staged_source(_rich_toy(root), "toyrich", providers=_PROVIDERS)
    params_for, _src = campaign_params({"in_package_params": True})

    def banded(provider):
        return dataclasses.replace(params_for(provider), band_low_cpm=_BAND_CPM[0], band_high_cpm=_BAND_CPM[1])

    out: dict[str, dict[str, pd.DataFrame]] = {"metrics": {}, "stoppage": {}, "occlusion": {}}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(d, "D3_N_SURROGATES", 19)
        refs, load = rich
        for ref in refs:
            out["metrics"][ref.stem] = d.metrics_match(load(ref), params_for=banded)
        refs, load = plain
        for ref in refs:
            m = load(ref)
            out["stoppage"][ref.stem] = d.stoppage_match(m, params_for=params_for)
            out["occlusion"][ref.stem] = d.occlusion_metrics(m, _WIDTH_M, params=params_for(m.provider))
        out["stoppage"]["idsse__720"] = d.stoppage_match(_agreeing_match(), params_for=params_for)
    out["metrics"] = _shaped(out["metrics"])
    return out


def _frames(units) -> dict[str, pd.DataFrame]:
    return {p: concat_categorical([_round_trip(u[k]) for k in sorted(u)]) for p, u in units.items()}


def _blobs(units) -> dict[str, list[bytes]]:
    return {p: cp.unit_blobs({k: _round_trip(cp.blob_unit(f)) for k, f in u.items()}) for p, u in units.items()}


def _dumps(x) -> str:
    return json.dumps(x, sort_keys=True, default=str)


@pytest.mark.slow  # the toy's three passes (ADR-023: expensive and invariant; the slow job runs it)
def test_the_toy_reaches_every_consumer_path(units):
    """Spec 6's precondition, first: on the full input every hypothesis gives finite statistics, the occlusion curves
    report per construct, the stoppage leg has every mode and an agreement row, and the input holds the shapes the
    dtype, order and bucket rules need."""
    frames = _frames(units)
    report = d.build_report(frames["metrics"], frames["stoppage"], frames["occlusion"], _PROV)
    for name, keys in _FINITE.items():
        values = np.asarray([report["hypotheses"][name][k] for k in keys], dtype=float)
        assert np.isfinite(values).all(), (name, report["hypotheses"][name])
    assert report["occlusion"] and all(report["occlusion"].values())
    stop = frames["stoppage"]
    assert {"events", "none", "ball_state"} <= set(stop["stoppage_mode"].astype(str))
    agreement = report["stoppage_leg"]["interval_agreement"]
    assert np.isfinite([agreement[k] for k in ("precision_mean", "recall_mean", "mean_iou")]).all(), agreement
    tables = split_tables(frames["metrics"])
    assert {"shot", "tackle"} <= set(tables["windows"]["terminal_action"].dropna().astype(str))
    assert tables["windows"]["attacking_team_id"].notna().any() and (tables["pair"]["level"] == "dyad").any()
    assert len(tables["rsi_switch_times"]) and len(d.occlusion_buckets(_blobs(units)["occlusion"])) > 1
    occ = frames["occlusion"]
    err = occ[occ["quantity"] == "occ_err"]
    assert err["obs_bin"].nunique() > 1
    estimable = set(err.loc[np.isfinite(err["value"].astype(float)), "construct"].astype(str))
    assert set(occ.loc[occ["quantity"] == "occ_full", "construct"].astype(str)) - estimable
    held = {k: frozenset(u["table"].astype(str)) for k, u in units["metrics"].items()}
    assert any(len(s) == 1 for s in held.values()) and len(set(held.values())) >= 3
    by_provider = [frozenset().union(*(s for k, s in held.items() if k.startswith(p))) for p in _PROVIDERS]
    assert by_provider[0] != by_provider[1]


@pytest.mark.slow  # the toy's three passes (ADR-023: expensive and invariant; the slow job runs it)
def test_the_projected_report_equals_mains_combine(units):
    frames, blobs = _frames(units), _blobs(units)
    want = d.build_report(frames["metrics"], frames["stoppage"], frames["occlusion"], _PROV)
    got = d.report_from_blobs(blobs["metrics"], blobs["stoppage"], d.occlusion_buckets(blobs["occlusion"]), _PROV)
    # as metrics.json is written (no sort_keys): values, NaN, and every key order, nested ones included
    assert json.dumps(got, default=str) == json.dumps(want, default=str)


#: The declared columns whose drop no consumer sees: each is a key that other declared keys of its read determine, in
#: the toy and in the corpus (spec 6's mutation rule meets 4.2's "every column the code names"; the ledger's ruling).
#: Asserted exactly, so a column that starts or stops mattering is a finding.
_ONE_VARIANT = "one variant per read (D3 holds one; D2 reads one member at a time)"
_GAME = "a unit is one match with one game id: match_id and game_id determine each other"
_WINDOW = "a window lies in one period: window_id and period_id determine each other"
_CANONICAL = "H1 reads team-team period rows: one canonical (team_a, team_b) pair per match"
_UNIQUE_GAME = "game ids are unique across providers (main's H1 keys hold no provider and raise on a shared one)"
_HALF_ORDER = (
    "game ids are unique across providers, and a game id is a string since owner ruling 40: its categories stand in "
    "the units' order, as the providers do, so H7's match-halves keep their order (its surrogate draws follow it)"
)
_DETERMINED: dict[tuple[str, str, str], str] = {
    **{
        ("hypotheses", t, "variant"): _ONE_VARIANT
        for t in ("cluster_team", "pair_phase", "rsi_switch_times", "windows")
    },
    **{
        ("hypotheses", t, c): _GAME
        for t in ("cluster_team", "pair_phase", "rsi_switch_times", "spectral", "windows")
        for c in ("game_id", "match_id")
    },
    **{("hypotheses", t, "period_id"): _WINDOW for t in ("cluster_team", "pair_phase", "windows")},
    ("hypotheses", "pair", "window_id"): _WINDOW,
    **{("hypotheses", t, "provider"): _UNIQUE_GAME for t in ("pair_phase", "spectral", "windows")},
    ("hypotheses", "rsi_switch_times", "provider"): _HALF_ORDER,
    **{("hypotheses", "pair", c): _CANONICAL for c in ("team_a_id", "team_b_id")},
}


@pytest.mark.slow  # the toy's three passes (ADR-023: expensive and invariant; the slow job runs it)
def test_every_declared_column_and_row_group_matters(units):
    """Spec 6's mutation test: each declared Tier B column and each row group, dropped in turn, makes the projected
    consumer differ from main's combine (or its read fail); a declared column no mutation shows is a finding."""
    frames, blobs = _frames(units), _blobs(units)
    names, _by_provider = d._table_orders(blobs["metrics"])
    want = {
        "hypotheses": _dumps(evaluate_hypotheses(split_tables(frames["metrics"]))),
        "occlusion_curves": _dumps(d.occlusion_curves(frames["occlusion"])),
        "stoppage_leg": _dumps(d.stoppage_leg(frames["stoppage"])),
    }
    run = {
        "hypotheses": lambda: evaluate_hypotheses(
            d._LazyTables(blobs["metrics"], names, projection=cp.PROJECTIONS["hypotheses"])
        ),
        "occlusion_curves": lambda: d.occlusion_from_buckets(d.occlusion_buckets(blobs["occlusion"])),
        "stoppage_leg": lambda: d.stoppage_leg(
            cp.read_frame(blobs["stoppage"], cp.PROJECTIONS["stoppage_leg"]["stoppage"][1])
        ),
    }
    invisible = set().union(*(invisible_drops(c, lambda c=c: _dumps(run[c]()), want[c]) for c in want))
    assert invisible == set(_DETERMINED)
