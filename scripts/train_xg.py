"""train_xg: the library xG trainer (the library xG spec, docs/superpowers/specs/2026-11-23-library-xg-model-design.md,
sections 5.3-5.5). An ADR-128 pipeline over StatsBomb open data (``--dataset sb_open``) with the
staged tracking corpus as its second dataset (``--probe-dataset``, the run-time hold-out):

``refs`` (the open-data matches of the committed competitions) -> ``holdout`` (the World Cup 2022 by its release, and
every match that shares its date and a team name with a tracking unit) -> ``shots`` (one unit per fit or evaluation
match: its shot rows) -> ``fit_geometric`` and ``fit_context`` (the shot-context form by the fold rule) -> ``report``.

No weights ship (the owner's decision, spec section 2): the artifact (``geometric/``, ``shot_context/``,
``metrics.json``) stays in the run's private campaign bucket, and a run that uses it declares it as a campaign input.
Each variant's ``model.json`` carries the penalty rate of the fit data.

Usage (owner, on HF through a committed campaign):
    python -m scripts.train_xg --run-all --store <store> --probe-dataset tracking_corpus --out <dir>
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import re
import tempfile
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main
from silly_kicks.spadl._goals import SHOOTOUT_PERIOD, goal_mask

#: The fit population: the men's senior releases of the pinned sb_open snapshot (competition gender male, not
#: youth; generated from the snapshot's competitions.json). The World Cup 2022 is among them and is held out by
#: ``XG_HELD_OUT_COMPETITIONS``.
XG_FIT_COMPETITIONS: tuple[tuple[int, int], ...] = (
    (2, 27),  # Premier League 2015/2016
    (2, 44),  # Premier League 2003/2004
    (7, 27),  # Ligue 1 2015/2016
    (7, 108),  # Ligue 1 2021/2022
    (7, 235),  # Ligue 1 2022/2023
    (9, 27),  # 1. Bundesliga 2015/2016
    (9, 281),  # 1. Bundesliga 2023/2024
    (11, 1),  # La Liga 2017/2018
    (11, 2),  # La Liga 2016/2017
    (11, 4),  # La Liga 2018/2019
    (11, 21),  # La Liga 2009/2010
    (11, 22),  # La Liga 2010/2011
    (11, 23),  # La Liga 2011/2012
    (11, 24),  # La Liga 2012/2013
    (11, 25),  # La Liga 2013/2014
    (11, 26),  # La Liga 2014/2015
    (11, 27),  # La Liga 2015/2016
    (11, 37),  # La Liga 2004/2005
    (11, 38),  # La Liga 2005/2006
    (11, 39),  # La Liga 2006/2007
    (11, 40),  # La Liga 2007/2008
    (11, 41),  # La Liga 2008/2009
    (11, 42),  # La Liga 2019/2020
    (11, 90),  # La Liga 2020/2021
    (11, 278),  # La Liga 1973/1974
    (12, 27),  # Serie A 2015/2016
    (12, 86),  # Serie A 1986/1987
    (16, 1),  # Champions League 2017/2018
    (16, 2),  # Champions League 2016/2017
    (16, 4),  # Champions League 2018/2019
    (16, 21),  # Champions League 2009/2010
    (16, 22),  # Champions League 2010/2011
    (16, 23),  # Champions League 2011/2012
    (16, 24),  # Champions League 2012/2013
    (16, 25),  # Champions League 2013/2014
    (16, 26),  # Champions League 2014/2015
    (16, 27),  # Champions League 2015/2016
    (16, 37),  # Champions League 2004/2005
    (16, 39),  # Champions League 2006/2007
    (16, 41),  # Champions League 2008/2009
    (16, 44),  # Champions League 2003/2004
    (16, 71),  # Champions League 1971/1972
    (16, 76),  # Champions League 1999/2000
    (16, 276),  # Champions League 1970/1971
    (16, 277),  # Champions League 1972/1973
    (35, 75),  # UEFA Europa League 1988/1989
    (43, 3),  # FIFA World Cup 2018
    (43, 51),  # FIFA World Cup 1974
    (43, 54),  # FIFA World Cup 1986
    (43, 55),  # FIFA World Cup 1990
    (43, 106),  # FIFA World Cup 2022
    (43, 269),  # FIFA World Cup 1958
    (43, 270),  # FIFA World Cup 1962
    (43, 272),  # FIFA World Cup 1970
    (44, 107),  # Major League Soccer 2023
    (55, 43),  # UEFA Euro 2020
    (55, 282),  # UEFA Euro 2024
    (81, 48),  # Liga Profesional 1997/1998
    (81, 275),  # Liga Profesional 1981
    (87, 84),  # Copa del Rey 1983/1984
    (87, 268),  # Copa del Rey 1982/1983
    (87, 279),  # Copa del Rey 1977/1978
    (116, 68),  # North American League 1977
    (223, 282),  # Copa America 2024
    (1238, 108),  # Indian Super league 2021/2022
    (1267, 107),  # African Cup of Nations 2023
)

#: The men's historic group of the per-group report: the releases of the population whose season starts before 2000
#: (the snapshot holds no season that starts in 2000-2002). Every other release of the population is men's recent.
XG_HISTORIC_COMPETITIONS: tuple[tuple[int, int], ...] = (
    (11, 278),  # La Liga 1973/1974
    (12, 86),  # Serie A 1986/1987
    (16, 71),  # Champions League 1971/1972
    (16, 76),  # Champions League 1999/2000
    (16, 276),  # Champions League 1970/1971
    (16, 277),  # Champions League 1972/1973
    (35, 75),  # UEFA Europa League 1988/1989
    (43, 51),  # FIFA World Cup 1974
    (43, 54),  # FIFA World Cup 1986
    (43, 55),  # FIFA World Cup 1990
    (43, 269),  # FIFA World Cup 1958
    (43, 270),  # FIFA World Cup 1962
    (43, 272),  # FIFA World Cup 1970
    (81, 48),  # Liga Profesional 1997/1998
    (81, 275),  # Liga Profesional 1981
    (87, 84),  # Copa del Rey 1983/1984
    (87, 268),  # Copa del Rey 1982/1983
    (87, 279),  # Copa del Rey 1977/1978
    (116, 68),  # North American League 1977
)

#: The women's releases of the snapshot: never fit (every serve population of the tracking corpus is men's football),
#: scored by the fitted models for the per-group report.
XG_WOMENS_COMPETITIONS: tuple[tuple[int, int], ...] = (
    (37, 4),  # FA Women's Super League 2018/2019
    (37, 42),  # FA Women's Super League 2019/2020
    (37, 90),  # FA Women's Super League 2020/2021
    (37, 281),  # FA Women's Super League 2023/2024
    (49, 3),  # NWSL 2018
    (49, 107),  # NWSL 2023
    (53, 106),  # UEFA Women's Euro 2022
    (53, 315),  # UEFA Women's Euro 2025
    (72, 30),  # Women's World Cup 2019
    (72, 107),  # Women's World Cup 2023
    (131, 281),  # Serie A Women 2023/2024
    (135, 281),  # Frauen Bundesliga 2023/2024
    (182, 281),  # Liga F 2023/2024
)

#: Held out of the fit by competition and season: the World Cup 2022, the xT-GK authorising cohort and the
#: serve-path check of the validation.
XG_HELD_OUT_COMPETITIONS: tuple[tuple[int, int], ...] = ((43, 106),)

#: The folds of every cross-validation of the trainer, by match.
XG_CV_FOLDS = 5

#: Tokens left out of a team name before comparing (club-form suffixes and prefixes).
_GENERIC_TOKENS = frozenset({"fc", "cf", "afc", "sc", "ac", "club", "cd", "ud", "sd"})

#: Normalised spellings of one club, to one name. Seeded with the variants of the pining manifests against the sb_open
#: snapshot (DGX probe, 2026-11-28). The rule is conservative: a near miss holds out one match too many; a miss that
#: this table does not cover shows in the report's same-date list.
TEAM_NAME_ALIASES: dict[str, str] = {
    "1 koln": "koln",
    "bayer 04 leverkusen": "bayer leverkusen",
    "bayern munchen": "bayern munich",
    "betis balompie": "real betis",
    "real betis balompie": "real betis",
}

_SHOT_TYPES = ("shot", "shot_freekick", "shot_penalty")
_MEN = ("men_recent", "men_historic")
_GROUPS = (*_MEN, "women")


def _declared(_params: Mapping[str, Any]) -> dict:
    """The committed constants every stage's numbers depend on (they join the tokens)."""
    return {
        "fit_competitions": [list(c) for c in XG_FIT_COMPETITIONS],
        "historic": [list(c) for c in XG_HISTORIC_COMPETITIONS],
        "womens": [list(c) for c in XG_WOMENS_COMPETITIONS],
        "held_out": [list(c) for c in XG_HELD_OUT_COMPETITIONS],
        "aliases": dict(sorted(TEAM_NAME_ALIASES.items())),
        "generic_tokens": sorted(_GENERIC_TOKENS),
        "cv_folds": XG_CV_FOLDS,
    }


# ---------------------------------------------------------------------------------------------- population, hold-out
def competition_group(competition_id: int, season_id: int) -> str | None:
    """``men_recent``, ``men_historic`` or ``women`` for a release of a group; ``None`` for any other release."""
    pair = (int(competition_id), int(season_id))
    if pair in XG_WOMENS_COMPETITIONS:
        return "women"
    if pair in XG_HISTORIC_COMPETITIONS:
        return "men_historic"
    if pair in XG_FIT_COMPETITIONS:
        return "men_recent"
    return None


def normalise_team_name(name: str) -> str:
    """A team name for comparison: accents folded, case folded, punctuation and the club-form tokens left out, then
    mapped through ``TEAM_NAME_ALIASES``. ``""`` stays ``""``."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii").casefold()
    key = " ".join(t for t in re.split(r"[^a-z0-9]+", text) if t and t not in _GENERIC_TOKENS)
    return TEAM_NAME_ALIASES.get(key, key)


def _names(rec: Mapping[str, Any]) -> set[str]:
    return {normalise_team_name(rec.get(k) or "") for k in ("home_team_name", "away_team_name")} - {""}


def _spelled(rec: Mapping[str, Any]) -> list[str]:
    """The home and away names as the record spells them (before `normalise_team_name`)."""
    return [str(rec.get("home_team_name") or ""), str(rec.get("away_team_name") or "")]


def hold_out(refs: Sequence[Mapping[str, Any]], units: Sequence[Mapping[str, Any]]) -> dict:
    """The fit and evaluation matches of ``refs`` (open-data refs with their date and team names) after the hold-out
    (spec 5.4).

    A ref of a release in no group is left out. A ref of ``XG_HELD_OUT_COMPETITIONS`` is held out by its release. A ref
    that shares its date and at least one normalised team name with a tracking unit (``units``: each unit's ``stem``
    and its ``_home`` record's date and names) is held out by the tracking corpus; a ref that shares only the date is
    listed in ``same_date`` and stays (each entry with the date, the ``sb_open`` names and each unit's names as the
    sources spell them, so the owner can read the misses of the alias table). A unit without a date holds out nothing
    and is listed in ``units_without_meta``. ``tracking_units`` lists every unit the hold-out could judge (a unit with a
    date): the xT-GK cohort refuses a unit outside it, so a unit without a date (its match could be in the fit) is
    refused there. Every list is in match-id (or stem) order."""
    on_date: dict[str, list[tuple[str, set[str]]]] = collections.defaultdict(list)
    spelled = {str(u["stem"]): _spelled(u) for u in units}
    without_meta = []
    for unit in sorted(units, key=lambda u: str(u["stem"])):
        date = str(unit.get("match_date") or "")[:10]
        if not date:
            without_meta.append(str(unit["stem"]))
            continue
        on_date[date].append((str(unit["stem"]), _names(unit)))
    fit, evaluation, held, same_date, comps = [], [], [], [], set()
    for ref in sorted(refs, key=lambda r: str(r["match_id"])):
        group = competition_group(ref["competition_id"], ref["season_id"])
        if group is None:
            continue
        mid, pair = str(ref["match_id"]), (int(ref["competition_id"]), int(ref["season_id"]))
        if pair in XG_HELD_OUT_COMPETITIONS:
            held.append({"match_id": mid, "reason": "competition", "units": []})
            continue
        date = str(ref.get("match_date") or "")[:10]
        units_on_date = on_date.get(date, []) if date else []
        names = _names(ref)
        common = sorted(stem for stem, unit_names in units_on_date if unit_names & names)
        if common:
            held.append({"match_id": mid, "reason": "tracking", "units": common})
            continue
        if units_on_date:
            same_date.append(
                {
                    "match_id": mid,
                    "match_date": date,
                    "sb_open_teams": _spelled(ref),
                    "units": [{"stem": s, "teams": spelled[s]} for s in sorted(stem for stem, _ in units_on_date)],
                }
            )
        if group == "women":
            evaluation.append(mid)
        else:
            fit.append(mid)
            comps.add(pair)
    return {
        "fit": fit,
        "evaluation": evaluation,
        "fit_competitions": [list(c) for c in sorted(comps)],
        "held_out": held,
        "same_date": same_date,
        "units_without_meta": without_meta,
        "tracking_units": sorted(stem for date_units in on_date.values() for stem, _ in date_units),
    }


# ---------------------------------------------------------------------------------------------- shot rows
def _features(variant: str) -> tuple[str, ...]:
    from silly_kicks.xg import XG_CONTEXT_FEATURES, XG_GEOMETRIC_FEATURES

    return {"geometric": XG_GEOMETRIC_FEATURES, "shot_context": XG_CONTEXT_FEATURES}[variant]


def _raw_fields(event: Mapping[str, Any] | None) -> tuple[str, int]:
    """``(raw_kind, raw_goal)`` of one raw shot event: read from the raw event only, never from SPADL."""
    if event is None:
        return "none", 0
    shot = event.get("shot") or {}
    kind = (
        "shootout"
        if event.get("period") == SHOOTOUT_PERIOD  # StatsBomb's raw period 5, the period SPADL keeps
        else ("penalty" if (shot.get("type") or {}).get("name") == "Penalty" else "open")
    )
    return kind, int((shot.get("outcome") or {}).get("name") == "Goal")


def shot_rows(actions: pd.DataFrame, events: list[dict], *, match_id: str, group: str) -> pd.DataFrame:
    """One row per SPADL shot of one match: ``kind`` (``open``, ``penalty``, or ``shootout`` for period 5), the SPADL
    label ``goal``, the shot-context features (the scene features NaN where the freeze frame gives no usable scene),
    and, from the raw shot event of the same id, ``raw_kind`` and ``raw_goal``: the second, independent count of spec
    section 7."""
    from silly_kicks.providers.statsbomb import parse_shot_freeze_frames
    from silly_kicks.spadl import config as spadlconfig
    from silly_kicks.xg import XG_CONTEXT_FEATURES, shot_scenes_from_freeze_frames
    from silly_kicks.xg._features import context_features

    shot_ids = [spadlconfig.actiontype_id[n] for n in _SHOT_TYPES]
    shots = actions[actions["type_id"].isin(shot_ids)]
    feats = context_features(shots, shot_scenes_from_freeze_frames(actions, parse_shot_freeze_frames(events)))
    period = shots["period_id"].to_numpy()
    penalty = (shots["type_id"] == spadlconfig.actiontype_id["shot_penalty"]).to_numpy()
    raw_by_id = {str(e["id"]): e for e in events if (e.get("type") or {}).get("name") == "Shot"}
    raw = [_raw_fields(raw_by_id.get(str(i))) for i in shots["original_event_id"]]
    out = pd.DataFrame(
        {
            "match_id": str(match_id),
            "action_id": shots["action_id"].to_numpy(dtype=np.int64),
            "original_event_id": shots["original_event_id"].astype(str).to_numpy(),
            "group": group,
            "kind": np.where(period == SHOOTOUT_PERIOD, "shootout", np.where(penalty, "penalty", "open")),
            "goal": goal_mask(shots).to_numpy().astype(np.int8),  # the library goal rule (ADR-138)
        }
    )
    for c in XG_CONTEXT_FEATURES:
        out[c] = feats[c].to_numpy(dtype=np.float64)
    out["raw_kind"] = [r[0] for r in raw]
    out["raw_goal"] = np.asarray([r[1] for r in raw], dtype=np.int8)
    return out


def fit_rows(rows: pd.DataFrame, variant: str) -> pd.DataFrame:
    """The rows a variant fits on: open-play shots (no penalty, no shoot-out shot) whose features are all finite. For
    the shot-context variant these are the shots whose freeze frame has a keeper (spec 5.4)."""
    feats = list(_features(variant))
    finite = np.isfinite(rows[feats].to_numpy(dtype=np.float64)).all(axis=1)
    return rows[(rows["kind"] == "open").to_numpy() & finite]


def independent_goal_count(rows: pd.DataFrame, variant: str) -> int:
    """The goals among a variant's fit shots counted a second way (spec section 7): over the same usable shots (all the
    variant's features finite), with the play type and the outcome read from the raw shot event alone, never from the
    SPADL label. A label that takes in an own goal, a penalty or a shoot-out shot then breaks the equality with
    ``n_positive``; a goal with no usable scene (for example from behind the goal line) is out of both counts."""
    feats = list(_features(variant))
    usable = np.isfinite(rows[feats].to_numpy(dtype=np.float64)).all(axis=1)
    keep = usable & (rows["raw_kind"] == "open").to_numpy()
    return int(rows.loc[keep, "raw_goal"].sum())


def penalty_rate(rows: pd.DataFrame) -> dict:
    """The penalty conversion rate of the fit data: the in-match penalties (``kind == "penalty"``, periods 1-4)
    of the men's fit matches, and its two counts. A fit population without a penalty is refused."""
    pens = rows[rows["group"].isin(_MEN).to_numpy() & (rows["kind"] == "penalty").to_numpy()]
    if pens.empty:
        raise ValueError("the fit population holds no penalty: the penalty rate is undefined")
    n, goals = len(pens), int(pens["goal"].sum())
    return {"rate": goals / n, "n_penalties": n, "n_goals": goals}


# ---------------------------------------------------------------------------------------------- folds, forms, fits
def match_folds(match_ids: Iterable[Any], k: int = XG_CV_FOLDS) -> dict[str, int]:
    """Round-robin folds over the sorted distinct match ids (deterministic, by match)."""
    return {m: i % k for i, m in enumerate(sorted({str(m) for m in match_ids}))}


def boosted_wins(d: Sequence[float]) -> bool:
    """The fold rule: the boosted form wins only when the mean of the per-fold log-loss gains ``d`` (logistic
    minus boosted) exceeds their fold-to-fold spread (sample standard deviation). Fewer than two folds: no spread, the
    simpler form stays."""
    gains = np.asarray(d, dtype=np.float64)
    if gains.size < 2:
        return False
    return bool(gains.mean() > gains.std(ddof=1))


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _fold_of(data: pd.DataFrame, folds: Mapping[str, int]) -> np.ndarray:
    fold = data["match_id"].astype(str).map(folds).to_numpy()
    if len({int(f) for f in fold}) < XG_CV_FOLDS:
        raise ValueError(f"the fit rows span fewer than {XG_CV_FOLDS} folds: too few matches to cross-validate")
    return fold


#: The fits of the form comparison, each on the same shot-context rows and folds: the two shot-context forms, and the
#: geometric variant (the bar of the validation: the shot-context variant against the geometric one).
_COMPARED = (("shot_context", "logistic"), ("shot_context", "boosted"), ("geometric", "logistic"))


def compare_forms(rows: pd.DataFrame, folds: Mapping[str, int]) -> dict:
    """The shot-context form comparison: the logistic and the boosted form on the same shot-context fit rows and
    the same folds; per fold the test log-loss of each form and of the geometric variant on the same rows (the
    validation's bar); ``d`` the per-fold gains of the boosted form; ``form`` by `boosted_wins`."""
    from silly_kicks.xg import XGModel

    data = fit_rows(rows, "shot_context")
    fold = _fold_of(data, folds)
    per_fold, gains = [], []
    for k in range(XG_CV_FOLDS):
        train, test = data[fold != k], data[fold == k]
        loss = {}
        for variant, form in _COMPARED:
            model = XGModel(variant).fit(train, train["goal"], form=form)
            loss[form if variant == "shot_context" else variant] = _log_loss(
                test["goal"].to_numpy(), model.predict_proba(test)
            )
        per_fold.append({"fold": k, "n_test": len(test), **loss})
        gains.append(loss["logistic"] - loss["boosted"])
    return {"folds": per_fold, "d": gains, "form": "boosted" if boosted_wins(gains) else "logistic"}


def _model_files(model) -> dict[str, bytes]:
    """The artifact files ``XGModel.save`` writes, read back as bytes (a unit result holds bytes, not a directory)."""
    with tempfile.TemporaryDirectory() as d:
        model.save(d)
        return {p.name: p.read_bytes() for p in sorted(Path(d).iterdir())}


def fit_variant(rows: pd.DataFrame, variant: str, *, form: str, comparison: Mapping | None = None) -> FileSet:
    """One variant's fit on the men's fit rows: the out-of-fold predictions (``XG_CV_FOLDS`` folds by match), the full
    model (carrying the penalty rate) and its predictions for the women's rows. Files: the model's own
    (``model.json``, ``SHA256SUMS``, ``booster.json`` for the boosted form), ``predictions.json`` and ``fit.json``."""
    from silly_kicks.xg import XGModel

    data = fit_rows(rows[rows["group"].isin(_MEN).to_numpy()], variant)
    fold = _fold_of(data, match_folds(data["match_id"]))
    oof = np.full(len(data), np.nan)
    for k in range(XG_CV_FOLDS):
        test = fold == k
        model = XGModel(variant).fit(data[~test], data["goal"][~test], form=form)
        oof[test] = model.predict_proba(data[test])
    skill, n_usable = _skill_block(data, oof, fold)
    full = XGModel(variant, penalty_rate=penalty_rate(rows)["rate"]).fit(data, data["goal"], form=form)
    women = fit_rows(rows[(rows["group"] == "women").to_numpy()], variant)
    preds = {
        "fit": {
            "match_id": data["match_id"].astype(str).tolist(),
            "action_id": [int(a) for a in data["action_id"]],
            "group": data["group"].tolist(),
            "goal": [int(g) for g in data["goal"]],
            "fold": [int(f) for f in fold],
            "p": [float(p) for p in oof],
        },
        "women": {
            "match_id": women["match_id"].astype(str).tolist(),
            "action_id": [int(a) for a in women["action_id"]],
            "goal": [int(g) for g in women["goal"]],
            "p": [float(p) for p in full.predict_proba(women)] if len(women) else [],
        },
    }
    meta = {"variant": variant, "form": form, "comparison": dict(comparison) if comparison is not None else None}
    meta |= {"skill": skill, "n_usable_folds": n_usable}
    return FileSet(
        {
            **_model_files(full),
            "predictions.json": json.dumps(preds, sort_keys=True).encode("utf-8"),
            "fit.json": json.dumps(meta, sort_keys=True).encode("utf-8"),
        }
    )


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _skill_block(data: pd.DataFrame, oof: np.ndarray, fold: np.ndarray) -> tuple[dict, int]:
    """The ADR-131 ``skill`` block of a variant's out-of-fold predictions (each fold's matches held out of its fit)
    and its usable folds (a test fold with both a goal and a miss): the reference forecast is each row's training
    folds' goal rate; the one provider is StatsBomb (`provider_skill`). `skill_gates` of the validation reads it."""
    from silly_kicks.tracking._artifact_integrity import forecast_skill, provider_skill

    y = data["goal"].to_numpy(dtype=np.int64)
    groups = data["match_id"].astype(str).to_numpy()
    ref = np.empty(len(y), dtype=np.float64)
    usable = 0
    for k in range(XG_CV_FOLDS):
        test = fold == k
        ref[test] = y[~test].mean()
        usable += int(0 < y[test].sum() < test.sum())
    skill = dict(forecast_skill(y, oof, ref, fold, groups, nested=False))
    skill["by_provider"] = provider_skill(y, oof, ref, np.full(len(y), "statsbomb"), groups, fold)
    return _jsonable(skill), usable


# ---------------------------------------------------------------------------------------------- report
def _skill(y: npt.ArrayLike, p: npt.ArrayLike, base_rate: float) -> dict:
    from sklearn.metrics import roc_auc_score

    y_arr, p_arr = np.asarray(y, dtype=np.int64), np.asarray(p, dtype=np.float64)
    n = int(y_arr.size)
    out: dict[str, Any] = {"n": n, "n_goals": int(y_arr.sum())}
    if n == 0:
        return {**out, "log_loss": None, "brier": None, "auc": None, "base_rate_log_loss": None}
    out["log_loss"] = _log_loss(y_arr, p_arr)
    out["brier"] = float(np.mean((p_arr - y_arr) ** 2))
    out["auc"] = float(roc_auc_score(y_arr, p_arr)) if 0 < y_arr.sum() < n else None
    out["base_rate_log_loss"] = _log_loss(y_arr, np.full(n, base_rate))
    return out


def _variant_report(rows: pd.DataFrame, variant: str, fs: FileSet) -> dict:
    from sklearn.metrics import average_precision_score

    preds = json.loads(fs.files["predictions.json"])
    meta = json.loads(fs.files["fit.json"])
    fit, women = preds["fit"], preds["women"]
    y, p, groups = np.asarray(fit["goal"]), np.asarray(fit["p"]), np.asarray(fit["group"], dtype=object)
    n_rows, n_pos = int(y.size), int(y.sum())
    rate = n_pos / n_rows if n_rows else float("nan")
    skill = {g: _skill(y[groups == g], p[groups == g], rate) for g in _MEN}
    skill["women"] = _skill(women["goal"], women["p"], rate)
    model_files = {k: v for k, v in fs.files.items() if k not in ("predictions.json", "fit.json")}
    return {
        "form": meta["form"],
        "form_comparison": meta["comparison"],
        "n_rows": n_rows,
        "n_positive": n_pos,
        "independent_goal_count": independent_goal_count(rows[rows["group"].isin(_MEN).to_numpy()], variant),
        "positive_rate": rate,
        "pr_auc": float(average_precision_score(y, p)) if 0 < n_pos < n_rows else None,
        "skill_by_group": skill,
        "skill": meta["skill"],
        "n_usable_folds": meta["n_usable_folds"],
        "artifact": {"sha256": {k: hashlib.sha256(v).hexdigest() for k, v in sorted(model_files.items())}},
    }


def build_report(
    rows: pd.DataFrame, holdout: Mapping[str, Any], fits: Mapping[str, FileSet], *, prov, fit_data=None
) -> dict:
    """``metrics.json``: the fit population (``fit_match_ids``, ``fit_competitions``, the held-out list and the
    same-date list, by public sb_open id; the tracking units the hold-out read), the penalty rate and its two counts,
    and per variant its form, skill per competition group (out-of-fold for the men's groups; the full model for the
    women's), the reproduction inputs (``n_rows``, ``n_positive``, the independent goal count, ``pr_auc``,
    ``positive_rate``) and its artifact checksums; ``fit_data`` is the open-data identity of the fit (the ``refs``
    stage's dataset: name, repo, revision), which each xT-GK output's provenance records."""
    return {
        "training_commit": prov["commit"],
        "run_tree_dirty": prov["dirty"],
        "corpus": "statsbomb-open",
        "fit_data": fit_data,
        "cv_folds": XG_CV_FOLDS,
        "fit_match_ids": list(holdout["fit"]),
        "fit_competitions": list(holdout["fit_competitions"]),
        "evaluation_match_ids": list(holdout["evaluation"]),
        "held_out": list(holdout["held_out"]),
        "same_date": list(holdout["same_date"]),
        "units_without_meta": list(holdout["units_without_meta"]),
        "tracking_units": list(holdout["tracking_units"]),
        "penalty": penalty_rate(rows),
        "variants": {v: _variant_report(rows, v, fs) for v, fs in sorted(fits.items())},
    }


# ---------------------------------------------------------------------------------------------- pipeline
_PARAMS = (
    Param("dataset", str, "sb_open", help="the staged StatsBomb open-data dataset (scripts/hf_jobs/datasets.toml)"),
    Param("probe_dataset", str, required=True, help="the staged tracking corpus: its _home records give the hold-out"),
    Param("max_matches", int, None, help="cap the listed open-data matches (a smoke run)"),
    Param("cache_dir", str, None, help="raw open-data events cache root (else $SILLY_KICKS_CORPUS_CACHE_DIR)"),
)


def _refs_work(key, ctx) -> dict:
    import scripts._sb_open_data as sbod

    sbod.assert_statsbomb_open_data_mode()  # fail-closed: public open data only
    wanted = set(XG_FIT_COMPETITIONS) | set(XG_WOMENS_COMPETITIONS)
    comps = sorted(c for c in sbod.all_open_competitions() if c in wanted)
    refs = sbod.list_open_data_refs(comps, max_matches=ctx.params["max_matches"])
    return {"refs": [dataclasses.asdict(r) for r in sorted(refs, key=lambda r: str(r.match_id))]}


def _holdout_work(key, ctx) -> dict:
    from scripts._driver_sources import dataset_dir, staged_match_meta

    home = dataset_dir(ctx.data_root, ctx.params["probe_dataset"]) / "_home"
    stems = sorted(p.stem for p in home.glob("*.json")) if home.is_dir() else []
    units = [{"stem": s, **(staged_match_meta(ctx.data_root, ctx.params["probe_dataset"], s) or {})} for s in stems]
    return {**hold_out(ctx.upstream("refs")["refs"], units), "n_units": len(units)}


def _shot_refs(ctx):
    from scripts._sb_open_data import OpenDataRef

    holdout = ctx.upstream("holdout")
    keep = set(holdout["fit"]) | set(holdout["evaluation"])
    return [OpenDataRef(**d) for d in ctx.upstream("refs")["refs"] if str(d["match_id"]) in keep]


def _load_match(ref, ctx):
    """Resume-before-download: the executor calls this only for a pending unit (ADR-052 D14)."""
    import scripts._sb_open_data as sbod
    from scripts._driver_sources import resolve_cache_dir

    events = sbod.load_open_data_events(ref, cache_dir=resolve_cache_dir(ctx.params["cache_dir"]))
    return ref, events, sbod.open_data_actions(events, ref.match_id, ref.home_team_id)


def _shots_work(item, ctx) -> pd.DataFrame:
    ref, events, actions = item
    group = competition_group(ref.competition_id, ref.season_id)
    return shot_rows(actions, events, match_id=str(ref.match_id), group=str(group))


def _concat(results, ctx) -> pd.DataFrame:
    from scripts._stages import combine_frames

    return combine_frames([results[k] for k in sorted(results)], ids=("match_id",))


def _fit_context_work(key, ctx) -> FileSet:
    rows = ctx.upstream("shots")
    data = fit_rows(rows[rows["group"].isin(_MEN).to_numpy()], "shot_context")
    comparison = compare_forms(data, match_folds(data["match_id"]))
    return fit_variant(rows, "shot_context", form=comparison["form"], comparison=comparison)


def _report_work(key, ctx) -> FileSet:
    rows = ctx.upstream("shots")
    fits = {"geometric": ctx.upstream("fit_geometric"), "shot_context": ctx.upstream("fit_context")}
    fit_data = dict(ctx.token_inputs["refs"].get("dataset") or {}) or None  # the sb_open identity the refs read
    report = build_report(rows, ctx.upstream("holdout"), fits, prov=ctx.prov, fit_data=fit_data)
    files = {
        f"{variant}/{name}": body
        for variant, fs in fits.items()
        for name, body in fs.files.items()
        if name not in ("predictions.json", "fit.json")
    }
    files["metrics.json"] = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return FileSet(files)


def _one(results, ctx):
    return results["only"]


PIPELINE = Pipeline(
    name="xg",
    module="scripts.train_xg",
    params=_PARAMS,
    stages=(
        Stage(
            name="refs",
            units=lambda ctx: ["only"],
            work=_refs_work,
            reduce=_one,
            params=("max_matches",),
            declare=_declared,
            uses_dataset=True,
            dataset_files=lambda ctx: (),  # open data over HTTP / the mounted snapshot: no dataset file
        ),
        Stage(
            name="holdout",
            units=lambda ctx: ["only"],
            work=_holdout_work,
            needs=("refs",),
            reduce=_one,
            declare=_declared,
            uses_dataset=True,
            dataset_param="probe_dataset",
            dataset_files=lambda ctx: ("_home/*.json",),
        ),
        ItemStage(
            name="shots",
            refs=_shot_refs,
            key=lambda ref: ref.key,
            load=_load_match,
            work=_shots_work,
            needs=("refs", "holdout"),
            reduce=_concat,
            uses_dataset=True,
        ),
        Stage(
            name="fit_geometric",
            units=lambda ctx: ["only"],
            work=lambda key, ctx: fit_variant(ctx.upstream("shots"), "geometric", form="logistic"),
            needs=("shots",),
            reduce=_one,
        ),
        Stage(
            name="fit_context",
            units=lambda ctx: ["only"],
            work=_fit_context_work,
            needs=("shots",),
            reduce=_one,
        ),
        Stage(
            name="report",
            units=lambda ctx: ["only"],
            work=_report_work,
            needs=("holdout", "shots", "fit_geometric", "fit_context"),
            reduce=_one,
        ),
    ),
    output="report",
)

if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
