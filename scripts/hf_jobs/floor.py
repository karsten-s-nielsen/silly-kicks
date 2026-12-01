"""No-regression quality floor (pure). Compares the head-to-head committed vs fresh scalar; the bulk
re-fit must not silently lower the bar. Fail-closed: a missing or NaN value BLOCKS, never silently passes.

ADR-128 (spec 5.5): `certify` applies the tier's certification policy single-sourced in the registry --
``public`` = in-sample parity (the head-to-head pair) AND two-sided CV parity on the registry ``cv_metric``
(HFU spec 14.4); ``owner`` = one-sided CV parity with the registry ``delta``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd


def regression_check(committed_value: float, fresh_value: float, *, direction: str, delta: float) -> tuple[bool, dict]:
    if math.isnan(committed_value) or math.isnan(fresh_value):
        return (
            False,
            {
                "regressed": True,
                "reason": "nan",
                "committed": committed_value,
                "fresh": fresh_value,
                "delta": delta,
                "direction": direction,
            },
        )
    if direction == "lower_better":
        regressed = fresh_value > committed_value + delta
    elif direction == "higher_better":
        regressed = fresh_value < committed_value - delta
    else:
        raise ValueError(f"unknown direction {direction!r}")
    detail = {
        "committed": committed_value,
        "fresh": fresh_value,
        "delta": delta,
        "direction": direction,
        "regressed": regressed,
    }
    return (not regressed, detail)


def read_pair(run_metrics: dict, metric: str) -> tuple[float, float]:
    # KeyError is intended: an absent head-to-head pair is a hard failure, never a pass.
    return float(run_metrics[f"committed_{metric}"]), float(run_metrics[f"fresh_{metric}"])


def evaluate_spec(spec, run_metrics: dict) -> tuple[bool, dict]:
    committed_value, fresh_value = read_pair(run_metrics, spec.primary_metric)
    return regression_check(committed_value, fresh_value, direction=spec.metric_direction, delta=spec.delta)


#: Public CV parity: ``|fresh - committed| <= PUBLIC_CV_REL_TOL * |committed|`` (the ADR-126
#: ``rel_tol``). A trainer whose CV metric is a fitted parameter sets ``cv_tolerance``, an absolute bound.
PUBLIC_CV_REL_TOL = 0.05


def cv_parity(
    spec, *, fresh_metrics: Mapping[str, Any], committed_metrics: Mapping[str, Any], one_sided: bool = False
) -> tuple[bool, dict]:
    """Public CV parity on the registry ``cv_metric`` (HFU spec 14.4): relative ``PUBLIC_CV_REL_TOL``, or the
    absolute ``spec.cv_tolerance``. Two-sided by default. ``one_sided`` (a ``retrain`` job, ADR-130): only a
    worsening beyond the relative band fails, in the registry ``metric_direction``; a spec with ``cv_tolerance``
    (a fitted parameter, where no direction is better) stays two-sided. Fail-closed: a missing value raises
    KeyError, a NaN fails."""
    if not spec.cv_metric:
        raise ValueError(f"{spec.name}: public certification needs a registry cv_metric")
    committed, fresh = _dotted(committed_metrics, spec.cv_metric), _dotted(fresh_metrics, spec.cv_metric)
    bound = spec.cv_tolerance if spec.cv_tolerance is not None else PUBLIC_CV_REL_TOL * abs(committed)
    two_sided = not one_sided or spec.cv_tolerance is not None
    if two_sided:
        change = abs(fresh - committed)
    elif spec.metric_direction == "lower_better":
        change = fresh - committed
    elif spec.metric_direction == "higher_better":
        change = committed - fresh
    else:
        raise ValueError(f"{spec.name}: unknown direction {spec.metric_direction!r}")
    ok = not (math.isnan(committed) or math.isnan(fresh)) and change <= bound
    tol = {"abs_tol": spec.cv_tolerance} if spec.cv_tolerance is not None else {"rel_tol": PUBLIC_CV_REL_TOL}
    sided = "two" if two_sided else "one"
    return ok, {"metric": spec.cv_metric, "committed": committed, "fresh": fresh, **tol, "sided": sided, "ok": ok}


def _dotted(metrics: Mapping[str, Any], path: str) -> float:
    """The value at a dotted ``path`` in a ``metrics.json`` dict (``{shipped_variant}`` is filled from the
    same dict). KeyError when absent: a missing metric is a hard failure, never a pass."""
    cur: Any = metrics
    for part in path.format(shipped_variant=metrics.get("shipped_variant", "")).split("."):
        cur = cur[part]
    return float(cur)


def certify(
    spec,
    tier: str,
    *,
    fresh_metrics: Mapping[str, Any],
    committed_metrics: Mapping[str, Any],
    headtohead: Mapping[str, Any] | None = None,
    in_sample_gate: bool = True,
    cv_one_sided: bool = False,
) -> tuple[bool, dict]:
    """Certify a fresh artifact under the tier's policy (ADR-128 spec 5.5, single-sourced in the registry).

    ``public``: in-sample parity, the head-to-head pair (`evaluate_spec`; KeyError when absent), AND
    :func:`cv_parity`; the detail holds both. ``in_sample_gate=False`` (a build without a parameter match, HFU
    spec 17.3): the head-to-head is recorded with ``"gated": false`` and only CV parity decides. ``cv_one_sided``
    (a ``retrain`` job, ADR-130): the public CV parity fails only a worsening (:func:`cv_parity`).
    ``owner``: CV parity -- the registry ``cv_metric`` read from BOTH ``metrics.json`` files, with the
    registry ``delta`` and direction (the head-to-head is a diagnostic only). ``rebaseline`` is the identity
    comparison of `scripts.hf_jobs.identity` (decisions P3, P15), not a quality floor, so it is refused here.
    """
    basis = spec.certification_for(tier)
    if basis == "public":
        ok_h, h2h = evaluate_spec(spec, dict(headtohead or {}))
        ok_cv, cv = cv_parity(
            spec, fresh_metrics=fresh_metrics, committed_metrics=committed_metrics, one_sided=cv_one_sided
        )
        in_sample = {**h2h, "basis": "in_sample_parity", "gated": in_sample_gate}
        detail = {"basis": "public", "in_sample_parity": in_sample, "cv_parity": cv}
        return (ok_h or not in_sample_gate) and ok_cv, detail
    if basis == "owner":
        if not spec.cv_metric:
            raise ValueError(f"{spec.name}: owner certification needs a registry cv_metric")
        ok, detail = regression_check(
            _dotted(committed_metrics, spec.cv_metric),
            _dotted(fresh_metrics, spec.cv_metric),
            direction=spec.metric_direction,
            delta=spec.delta,
        )
        return ok, {**detail, "basis": "cv_parity", "metric": spec.cv_metric}
    raise ValueError(f"{spec.name}/{tier}: certification {basis!r} is an identity comparison (identity.compare)")


# ---- the retrain gates under the detected-row filter (refit 4.144.0, spec 5.10) --------------------------------------

#: The row key of an out-of-fold table: the match and the row's ordinal within the match's extract rows. A G fit and
#: its control read the same staged rows in the same order, so the key joins them; the G fit of a trainer whose target
#: is a position drops the undetected rows, so their join is the common rows of gate B.
OOF_KEYS: tuple[str, ...] = ("match", "row")


class GateStopError(RuntimeError):
    """A failed retrain gate: a STOP and a report. The message names every failed gate."""


@dataclasses.dataclass(frozen=True)
class CvOutput:
    """One fit's out-of-fold outputs (refit 4.144.0): its run key, the sha256 of the retrieved table, and one row
    per held-out row -- the :data:`OOF_KEYS`, ``provider``, ``y`` (the label) and ``p`` (the held-out prediction)."""

    run_key: str
    sha256: str
    rows: pd.DataFrame


def _oof_metric(spec) -> tuple[Callable[[np.ndarray, np.ndarray], float], str]:
    """Gate B's metric: the registry's head-to-head metric (``primary_metric``) over held-out ``(y, p)``."""
    from scripts.hf_jobs.headtohead import log_loss_metric, pr_auc

    metrics: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {"pr_auc": pr_auc, "log_loss": log_loss_metric}
    if spec.primary_metric not in metrics:
        raise ValueError(f"{spec.name}: gate B has no out-of-fold metric for {spec.primary_metric!r}")
    return metrics[spec.primary_metric], spec.primary_metric


def common_rows(fits: Mapping[str, CvOutput]) -> dict[str, pd.DataFrame]:
    """Each fit's rows restricted to the rows every fit scored (inner join on :data:`OOF_KEYS`), in one order.
    Refuses an empty intersection: a gate on no common row is no gate."""
    keys = list(OOF_KEYS)
    common = None
    for f in fits.values():
        k = f.rows[keys].drop_duplicates()
        common = k if common is None else common.merge(k, on=keys, how="inner")
    if common is None or common.empty:
        raise ValueError(f"no common held-out rows across {sorted(fits)}: the fits do not share an extract")
    common = common.sort_values(keys, kind="stable").reset_index(drop=True)
    return {n: common.merge(f.rows, on=keys, how="left", validate="one_to_one") for n, f in fits.items()}


def gate_a(
    spec, tier: str, *, control_metrics: Mapping[str, Any], committed_metrics: Mapping[str, Any], **kw: Any
) -> tuple[bool, dict]:
    """Gate A: the control against the prior bundle, as declared, on the rows as today -- the standing certification
    (:func:`certify`) applied to the control's metrics. It proves that the rest of the release keeps parity."""
    return certify(spec, tier, fresh_metrics=control_metrics, committed_metrics=committed_metrics, **kw)


def gate_b(spec, g: CvOutput, control: CvOutput) -> tuple[bool, dict]:
    """Gate B: the G fit against its control, as declared (the registry ``delta`` and direction), both scored by their
    own out-of-fold outputs on the same held-out rows (:func:`common_rows`)."""
    fn, name = _oof_metric(spec)
    rows = common_rows({"g": g, "control": control})
    values = {k: fn(r["y"].to_numpy(), r["p"].to_numpy()) for k, r in rows.items()}
    ok, detail = regression_check(values["control"], values["g"], direction=spec.metric_direction, delta=spec.delta)
    return ok, {
        **detail,
        "basis": "gate_b",
        "metric": name,
        "n_rows": len(rows["g"]),
        "g": {"run_key": g.run_key, "sha256": g.sha256, "value": values["g"]},
        "control": {"run_key": control.run_key, "sha256": control.sha256, "value": values["control"]},
    }


def gate_b_cv(spec, *, g_metrics: Mapping[str, Any], control_metrics: Mapping[str, Any]) -> tuple[bool, dict]:
    """Gate B of an arm the owner's CV parity certifies (ghost-GK, ghost-outfield, receiver, the ``sc_extended``
    arms): the CV metrics compared, each fit's on its own rows, with the registry ``delta`` and direction."""
    ok, detail = regression_check(
        _dotted(control_metrics, spec.cv_metric),
        _dotted(g_metrics, spec.cv_metric),
        direction=spec.metric_direction,
        delta=spec.delta,
    )
    return ok, {**detail, "basis": "gate_b_cv", "metric": spec.cv_metric}


def r25(spec, *, control_metrics: Mapping[str, Any], record_metrics: Mapping[str, Any]) -> tuple[bool, dict]:
    """The rebaseline rule, on the control: its difference to the record passes only inside the declared
    tolerance (two-sided). The G fit's difference is judged by gate B, never here."""
    ok, detail = cv_parity(spec, fresh_metrics=control_metrics, committed_metrics=record_metrics, one_sided=False)
    return ok, {**detail, "basis": "r25"}


def r10(cv: CvOutput, *, spec=None, n_boot: int = 1000, seed: int = 0) -> dict[str, dict]:
    """The per-provider match-bootstrap bound of one fit's out-of-fold metric: a report, never a gate. Per
    provider: the value, the 2.5 / 97.5 % bounds over ``n_boot`` resamples of its matches, and the match count."""
    from scripts.hf_jobs.headtohead import pr_auc

    fn = _oof_metric(spec)[0] if spec is not None else pr_auc
    rng = np.random.default_rng(seed)
    out: dict[str, dict] = {}
    for prov, rows in sorted(cv.rows.groupby("provider"), key=lambda kv: str(kv[0])):
        by_match: dict[Any, pd.DataFrame] = dict(list(rows.groupby("match")))  # one key type per provider
        names = sorted(by_match)
        boots = []
        for _ in range(n_boot):
            pick = pd.concat([by_match[names[i]] for i in rng.integers(0, len(names), len(names))])
            if pick["y"].nunique() == 2:
                boots.append(fn(pick["y"].to_numpy(), pick["p"].to_numpy()))
        value = fn(rows["y"].to_numpy(), rows["p"].to_numpy()) if rows["y"].nunique() == 2 else float("nan")
        lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (np.nan, np.nan)
        out[str(prov)] = {"value": float(value), "lo": lo, "hi": hi, "n_matches": len(names)}
    return out


def require_gates(results: Mapping[str, tuple[bool, Mapping[str, Any]]]) -> None:
    """Every gate passes, or a :class:`GateStopError` names the failed ones with their details."""
    failed = {name: dict(d) for name, (ok, d) in results.items() if not ok}
    if failed:
        raise GateStopError(f"STOP: gate(s) {sorted(failed)} failed: {failed}")


#: The four fits of one xShot / xCross instance: G (every rule on), the control (every rule off), and the
#: attribution run's two single-provider fits -- ``gs_only`` (``detection_off = [skillcorner]``: only Gradient
#: Sports' rules on) and ``sc_only`` (``detection_off = [gradientsports]``).
ATTRIBUTION_FITS: tuple[str, ...] = ("g", "control", "gs_only", "sc_only")


def attribution_table(fits: Mapping[str, CvOutput], *, spec) -> pd.DataFrame:
    """Each provider's own effect: the four fits' values on gate B's held-out rows with gate B's metric,
    then ``gs_effect`` = gs_only - control, ``sc_effect`` = sc_only - control and ``interaction`` = g - gs_only -
    sc_only + control. Recomputes no fit; names each fit's run key and sha256; refuses a missing fit."""
    missing = [f for f in ATTRIBUTION_FITS if f not in fits]
    if missing:
        raise ValueError(f"attribution needs the fits {list(ATTRIBUTION_FITS)}; missing {missing}")
    fn, name = _oof_metric(spec)
    base = common_rows({"g": fits["g"], "control": fits["control"]})["g"][list(OOF_KEYS)]
    rows = []
    v: dict[str, float] = {}
    for f in ATTRIBUTION_FITS:
        r = base.merge(fits[f].rows, on=list(OOF_KEYS), how="left", validate="one_to_one")
        if r["p"].isna().any():
            raise ValueError(f"attribution: fit {f!r} ({fits[f].run_key}) lacks rows of gate B's common rows")
        v[f] = fn(r["y"].to_numpy(), r["p"].to_numpy())
        rows.append({"fit": f, "run_key": fits[f].run_key, "sha256": fits[f].sha256, "value": v[f], "n_rows": len(r)})
    derived = {
        "gs_effect": v["gs_only"] - v["control"],
        "sc_effect": v["sc_only"] - v["control"],
        "interaction": v["g"] - v["gs_only"] - v["sc_only"] + v["control"],
    }
    rows += [{"fit": k, "run_key": None, "sha256": None, "value": x, "n_rows": len(base)} for k, x in derived.items()]
    return pd.DataFrame(rows).assign(metric=name)
