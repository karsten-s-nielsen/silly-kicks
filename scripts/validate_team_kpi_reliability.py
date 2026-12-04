"""TF-52 team-KPI reliability study (owner-run, reported-not-gated).

Runs ``compute_team_kpis`` over a PUBLIC event corpus and writes an AGGREGATE, reproducible reliability
report -- it does NOT change any library default (ADR-009). The corpus is public, so the result is
reproducible by anyone; per-match KPI shards are a superset persisted under ``--out/shards`` and are not
committed.

The StatsBomb leg defaults to the ENTIRE open-data manifest (``all_open_competitions()`` -- every public
competition/season, thousands of matches; a single tournament is far too thin for a reliability ICC /
split-half). Public-only is FAIL-CLOSED, corpus-appropriately (NOT the pining corpus's public-match check,
whose 27-match registry cannot represent open data): the StatsBomb leg refuses to run with credentials
set (``assert_statsbomb_open_data_mode``), and the Wyscout leg allowlists the seven public Pappalardo
2019 competitions.

Three legs (each pre-registered, aggregate-only), all wired into the run:
1. Per-KPI reliability: the team-discrimination ICC(1) (a team across its matches is the group) + a
   split-half correlation (odd/even matches per team) + the Type-II (major-axis) slope.
2. Possession-foundation ground truth: ``spadl.add_possessions`` boundary recall / precision / F1 vs the
   provider's NATIVE possession id (StatsBomb open carries one; threaded via ``preserve_native``). The
   KPIs rest on that segmentation, so its fidelity is reported.
3. Per-provider comparability (``--compare a/metrics.json b/metrics.json``): each KPI's reliability is
   compared across providers; a KPI is flagged POOLABLE only where both report finite same-sign ICC
   within a tolerance -- so a KPI is never pooled across providers whose distributions disagree.

An ADR-128 pipeline (refit 4.144.0, the HF move; owner ruling 27): the StatsBomb leg reads the staged open-data
snapshot ``sb_open`` (one unit per match), the Wyscout leg the staged private snapshot of the Pappalardo 2019 release
(one unit per competition: its ``events_<competition>.json`` and ``matches_<competition>.json``, each read whole).
The kernels and both legs are tested on toys (``tests/scripts/test_team_kpi_reliability.py``).

Usage:
    python -m scripts.validate_team_kpi_reliability --run-all --out <out>/statsbomb --provider statsbomb
    python -m scripts.validate_team_kpi_reliability --run-all --out <out>/wyscout --provider wyscout \
        --dataset <the Pappalardo snapshot>
    python -m scripts.validate_team_kpi_reliability --compare <a>/metrics.json <b>/metrics.json --out <out>/cmp
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts._reliability import (  # repo root joined sys.path just above
    _COMPARABILITY_ICC_TOL,
    _MIN_TEAMS,
    compare_providers,
    icc1,
    split_half_reliability,
    type_ii_slope,  # noqa: F401  re-exported: tests import this kernel from the driver's namespace
)
from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main

#: Wyscout ``matchPeriod`` -> SPADL period id (Pappalardo public data set).
_WS_PERIOD = {"1H": 1, "2H": 2, "E1": 3, "E2": 4, "P": 5}

#: The seven PUBLIC Wyscout competitions in the Pappalardo 2019 release (Scientific Data 6:236). The
#: Wyscout leg fails closed if a ``--wyscout-dir`` file names a competition OUTSIDE this set, so a
#: private Wyscout feed can never be stamped ``public`` (the ``events_<Competition>.json`` naming).
_PAPPALARDO_PUBLIC_COMPETITIONS = frozenset(
    {"England", "Italy", "Spain", "Germany", "France", "European_Championship", "World_Cup"}
)


def reduce_reliability(samples: pd.DataFrame, kpis: list[str]) -> dict:
    """Pool the per-(game, team) KPI shards into per-KPI reliability verdicts (the REDUCE over all shards)."""
    if samples.empty:
        return {"n_teams": 0, "n_matches": 0, "per_kpi": {}}
    teams = samples["team_id"].to_numpy()
    out: dict = {}
    for k in kpis:
        if k not in samples.columns:
            continue
        vals = samples[k].to_numpy(dtype="float64", na_value=np.nan)  # a nullable count KPI: <NA> -> NaN (pandas 2.1)
        sh = split_half_reliability(samples, k)
        out[k] = {
            "icc": icc1(vals, teams),
            "split_half_r": sh["r"],
            "n_teams_paired": sh["n_teams"],
            "n_observed": int(np.isfinite(vals).sum()),
        }
    return {
        "n_teams": int(samples["team_id"].nunique()),
        "n_matches": int(samples["game_id"].nunique()),
        "per_kpi": out,
    }


def aggregate_possession_ground_truth(per_match: list[dict]) -> dict:
    """Mean boundary recall / precision / F1 of add_possessions vs native possession id over matches."""
    if not per_match:
        return {"n_matches": 0, "recall_mean": float("nan"), "precision_mean": float("nan"), "f1_mean": float("nan")}
    r = np.array([m["recall"] for m in per_match], dtype="float64")
    p = np.array([m["precision"] for m in per_match], dtype="float64")
    f = np.array([m["f1"] for m in per_match], dtype="float64")
    return {
        "n_matches": len(per_match),
        "recall_mean": float(np.nanmean(r)) if np.isfinite(r).any() else float("nan"),
        "precision_mean": float(np.nanmean(p)) if np.isfinite(p).any() else float("nan"),
        "f1_mean": float(np.nanmean(f)) if np.isfinite(f).any() else float("nan"),
    }


def reduce_possession_ground_truth(samples: pd.DataFrame) -> dict:
    """Aggregate the per-match possession boundary metrics carried on the shards (one per game_id)."""
    if samples.empty or "poss_f1" not in samples.columns:
        return aggregate_possession_ground_truth([])
    per_match = samples.dropna(subset=["poss_f1"]).drop_duplicates("game_id")
    cols = ["poss_recall", "poss_precision", "poss_f1"]
    rows = [
        {"recall": float(rec["poss_recall"]), "precision": float(rec["poss_precision"]), "f1": float(rec["poss_f1"])}
        for rec in per_match[cols].to_dict("records")
    ]
    return aggregate_possession_ground_truth(rows)


def possession_boundary_vs_native(actions: pd.DataFrame, *, native_possession_col: str) -> dict:
    """Boundary metrics of the add_possessions heuristic vs a provider's native possession id (one match).

    Compared over the rows that carry a native possession id (synthesized SPADL rows -- e.g. dribbles --
    carry NaN and are excluded so a NaN never reads as a spurious boundary).
    """
    from silly_kicks.spadl import add_possessions
    from silly_kicks.spadl.utils import boundary_metrics

    if native_possession_col not in actions.columns:
        return {"recall": float("nan"), "precision": float("nan"), "f1": float("nan")}
    ctx = add_possessions(actions)
    both = ctx.assign(_native=actions.loc[ctx.index, native_possession_col].to_numpy()).dropna(subset=["_native"])
    if both.empty:
        return {"recall": float("nan"), "precision": float("nan"), "f1": float("nan")}
    bm = boundary_metrics(heuristic=both["possession_id"], native=both["_native"])
    return {"recall": bm["recall"], "precision": bm["precision"], "f1": bm["f1"]}


def _shape_pappalardo_event(e: dict) -> dict:
    """One raw public-Wyscout (Pappalardo 2019) event -> the ``spadl.wyscout`` input contract. Pure."""
    return {
        "game_id": e["matchId"],
        "event_id": e["id"],
        "period_id": _WS_PERIOD.get(str(e.get("matchPeriod", "")), 1),
        "milliseconds": round(float(e.get("eventSec", 0.0)) * 1000),
        "team_id": e["teamId"],
        "player_id": e.get("playerId"),
        "type_id": e["eventId"],
        "subtype_id": e.get("subEventId"),
        "positions": e.get("positions", []),
        "tags": e.get("tags", []),
    }


def _pappalardo_home_team(match: dict) -> int:
    """Home team id from a Pappalardo ``matches_*.json`` record (``teamsData[tid].side == 'home'``)."""
    for tid, td in match.get("teamsData", {}).items():
        if td.get("side") == "home":
            return int(tid)
    raise ValueError(f"no home side in Pappalardo match {match.get('wyId')}")


# --------------------------------------------------------------------------- the Wyscout snapshot (Pappalardo 2019)
@dataclasses.dataclass(frozen=True)
class PappalardoRef:
    """One unit of the Wyscout leg: a public Pappalardo competition and the matches it keeps. Its two release files
    are read whole (one parse of the competition's events file for all its matches)."""

    competition: str
    match_ids: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str]:
        return ("wyscout", self.competition)

    @property
    def files(self) -> tuple[str, str]:
        return (f"events_{self.competition}.json", f"matches_{self.competition}.json")


def _assert_public_competition(file_name: str, competition: str) -> None:
    if competition not in _PAPPALARDO_PUBLIC_COMPETITIONS:
        raise SystemExit(
            f"{file_name} names competition {competition!r}, which is NOT one of the public "
            f"Pappalardo 2019 competitions {sorted(_PAPPALARDO_PUBLIC_COMPETITIONS)}. This artifact "
            "is public-only; refusing to run over a possibly-private Wyscout feed."
        )


def wyscout_refs(root, *, match_ids=None, max_matches=None) -> list[PappalardoRef]:
    """The Wyscout leg's units, from the snapshot's ``matches_<competition>.json`` files (each read whole under the
    read gate): one per public competition in name order, keeping the pinned ``match_ids`` and at most
    ``max_matches`` in all (competition order, then the matches file's order). A file of a non-public competition
    fails closed."""
    from scripts._driver_sources import read_dataset_json

    wanted = {str(m) for m in match_ids} if match_ids is not None else None
    refs: list[PappalardoRef] = []
    seen = 0
    for f in sorted(Path(root).glob("matches_*.json")):
        competition = f.stem[len("matches_") :]
        _assert_public_competition(f.name, competition)
        ids = [str(m["wyId"]) for m in read_dataset_json(f)]
        ids = [m for m in ids if wanted is None or m in wanted]
        if max_matches is not None:
            ids = ids[: max(max_matches - seen, 0)]
        seen += len(ids)
        if ids:
            refs.append(PappalardoRef(competition, tuple(ids)))
    return refs


def wyscout_competition_actions(events: list[dict], matches: list[dict], *, keep) -> Iterator[tuple[str, pd.DataFrame]]:
    """``(match_id, SPADL actions)`` of each kept match of ONE competition, in the events file's match order: every
    raw event shaped to the ``spadl.wyscout`` input contract (`_shape_pappalardo_event`), then converted. Pure."""
    from silly_kicks.spadl import wyscout as wy_convert

    keep = {str(m) for m in keep}
    by_id = {int(m["wyId"]): m for m in matches}
    by_match: dict[int, list] = defaultdict(list)
    for e in events:
        by_match[int(e["matchId"])].append(e)
    for mid, evs in by_match.items():
        if str(mid) not in keep or mid not in by_id:
            continue
        shaped = pd.DataFrame([_shape_pappalardo_event(e) for e in evs])
        actions, _report = wy_convert.convert_to_actions(shaped, _pappalardo_home_team(by_id[mid]))
        yield str(mid), actions


def _measure_match(item) -> pd.DataFrame:
    """work(item): one match's per-(game, team) KPI samples + the per-match possession-ground-truth."""
    from silly_kicks.team_metrics import compute_team_kpis

    _mid, actions = item
    # StatsBomb open data carries its own pre-shot xG (attached as `xg` by the loader) -> feed it so
    # high_opportunity_shots is measured; Wyscout has none, so xg_column falls back to None.
    xg_column = "xg" if "xg" in actions.columns else None
    samples, _report = compute_team_kpis(actions, xg_column=xg_column)
    if len(samples) and "possession" in actions.columns:
        pm = possession_boundary_vs_native(actions, native_possession_col="possession")
        samples = samples.assign(poss_recall=pm["recall"], poss_precision=pm["precision"], poss_f1=pm["f1"])
    return samples


def compare_main(argv: list[str] | None = None) -> int:
    """``--compare A B ... --out DIR``: the comparability leg, the local join of two or more provider reports
    (``comparison.json``)."""
    from scripts._provenance import git_provenance, require_clean_tree

    ap = argparse.ArgumentParser(description="compare the per-provider KPI reliability reports")
    ap.add_argument("--compare", nargs="+", required=True, help="two+ per-provider metrics.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-dirty", action="store_true", help="permit a dirty tree (dev only; artifact is marked)")
    a = ap.parse_args(argv)
    prov = require_clean_tree(git_provenance(), allow_dirty=a.allow_dirty)
    reports = {}
    for path in a.compare:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        provider = data.get("input_contract", {}).get("provider", Path(path).parent.name)
        reports[provider] = data.get("verdicts", {})
    comparison = compare_providers(reports)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "comparison.json").write_text(
        json.dumps({"run_commit": prov["commit"], "run_tree_dirty": prov["dirty"], "comparison": comparison}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(comparison, indent=2))
    return 0


# ---- the ADR-128 pipeline (refit 4.144.0, the HF move) -------------------------------------------------------------

_REPO = Path(__file__).resolve().parent.parent


def _checkout_json(path: str | None):
    if not path:
        return None
    p = Path(path)
    return json.loads((p if p.is_absolute() else _REPO / p).read_text(encoding="utf-8"))


def _refs_work(key, ctx) -> dict:
    """The units: the Wyscout snapshot's competitions, or the open-data match refs (the FULL manifest unless
    ``--competitions-json`` narrows it); pinned by ``--match-ids-json``, capped by ``--max-matches``."""
    p = ctx.params
    match_ids = _checkout_json(p["match_ids_json"])
    if p["provider"] == "wyscout":
        from scripts._driver_sources import dataset_dir

        refs = wyscout_refs(dataset_dir(ctx.data_root, p["dataset"]), match_ids=match_ids, max_matches=p["max_matches"])
        return {"wyscout": [dataclasses.asdict(r) for r in refs]}
    import scripts._sb_open_data as sbod

    sbod.assert_statsbomb_open_data_mode()  # fail-closed: never pull the private API for a public artifact
    comps = [tuple(c) for c in _checkout_json(p["competitions_json"]) or []] or sbod.all_open_competitions()
    refs = sbod.list_open_data_refs(comps, match_ids=match_ids, max_matches=p["max_matches"])
    return {"statsbomb": [dataclasses.asdict(r) for r in refs]}


def _unit_refs(ctx) -> list:
    r = ctx.upstream("refs")
    if "wyscout" in r:
        return [PappalardoRef(d["competition"], tuple(d["match_ids"])) for d in r["wyscout"]]
    from scripts._sb_open_data import OpenDataRef

    return [OpenDataRef(**d) for d in r["statsbomb"]]


def _load(ref, ctx) -> list[tuple[str, pd.DataFrame]]:
    """A unit's ``(match_id, actions)`` pairs: every kept match of a Wyscout competition, or one open-data match
    with StatsBomb's native possession id kept (the possession ground-truth leg)."""
    if isinstance(ref, PappalardoRef):
        from scripts._driver_sources import dataset_dir, read_dataset_json

        root = dataset_dir(ctx.data_root, ctx.params["dataset"])
        events, matches = (read_dataset_json(root / f) for f in ref.files)
        return list(wyscout_competition_actions(events, matches, keep=ref.match_ids))
    from scripts._open_data_stages import load_open_match

    lm = load_open_match(ref, ctx, preserve_native=("possession",))
    return [(str(lm.match_id), lm.actions)]


def _kpis_work(items, ctx) -> pd.DataFrame:
    parts = [s for s in (_measure_match(it) for it in items) if len(s)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _kpis_reduce(results, ctx) -> pd.DataFrame:
    """Every unit's samples, in the legacy order: one shard per match, globbed sorted by its match id."""
    parts = [results[k] for k in sorted(results) if len(results[k])]
    if not parts:
        return pd.DataFrame()
    samples = pd.concat(parts, ignore_index=True)
    return samples.sort_values("game_id", key=lambda c: c.map(str), kind="stable").reset_index(drop=True)


def _report(key, ctx) -> FileSet:
    from scripts._input_contract import declare_inputs
    from silly_kicks.team_metrics import TEAM_KPI_METRIC_COLUMNS

    samples = ctx.upstream("kpis")
    verdicts = {
        "reliability": reduce_reliability(samples, list(TEAM_KPI_METRIC_COLUMNS)),
        "possession_ground_truth": reduce_possession_ground_truth(samples),
    }
    contract = declare_inputs(
        driver="validate_team_kpi_reliability",
        provider=ctx.params["provider"],
        metric_columns=list(TEAM_KPI_METRIC_COLUMNS),
        min_teams=_MIN_TEAMS,
        comparability_icc_tol=_COMPARABILITY_ICC_TOL,
    )
    report = {
        "run_commit": ctx.prov["commit"],
        "run_tree_dirty": ctx.prov["dirty"],
        "input_contract": contract,
        "verdicts": verdicts,
    }
    print(json.dumps(verdicts, indent=2))
    return FileSet({"metrics.json": json.dumps(report, indent=2).encode("utf-8")})


_SELECTION = ("provider", "competitions_json", "match_ids_json", "max_matches")

PIPELINE = Pipeline(
    name="validate_team_kpi_reliability",
    module="scripts.validate_team_kpi_reliability",
    params=(
        Param("provider", str, "statsbomb", choices=("statsbomb", "wyscout"), help="the public event provider"),
        Param("dataset", str, "sb_open", help="sb_open (StatsBomb) or the Pappalardo snapshot (Wyscout)"),
        Param("competitions_json", str, None, help="a checkout file [[competition_id, season_id], ...] (StatsBomb)"),
        Param("match_ids_json", str, None, help='a checkout file ["<id>", ...] pinning WHICH matches'),
        Param("max_matches", int, None, help="cap the number of matches"),
        Param("cache_dir", str, None, help="raw open-data events cache root (else $SILLY_KICKS_CORPUS_CACHE_DIR)"),
    ),
    stages=(
        Stage(
            name="refs",
            units=lambda ctx: ["only"],
            work=_refs_work,
            reduce=lambda r, ctx: r["only"],
            params=_SELECTION,
            uses_dataset=True,
            # the Wyscout competitions are the snapshot's matches files; open data comes from the snapshot mount
            dataset_files=lambda ctx: ["matches_*.json"] if ctx.params["provider"] == "wyscout" else (),
        ),
        ItemStage(
            name="kpis",
            refs=_unit_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_kpis_work,
            needs=("refs",),
            reduce=_kpis_reduce,
            params=_SELECTION,
            declare=lambda p: {"metric": "team_kpi_reliability", "provider": p["provider"], "schema": "team-kpi-3"},
            uses_dataset=True,
            max_failures=None,  # the legacy for_each recorded a failed match and went on
        ),
        Stage(
            name="report", units=lambda ctx: ["only"], work=_report, needs=("kpis",), reduce=lambda r, ctx: r["only"]
        ),
    ),
    output="report",
)


if __name__ == "__main__":
    # the comparability leg keeps its local CLI; every other invocation is the pipeline
    raise SystemExit(compare_main() if "--compare" in sys.argv[1:] else main(PIPELINE))
