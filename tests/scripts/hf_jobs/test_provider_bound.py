"""The per-provider match-bootstrap bound: a report beside the per-provider skill, never a gate (ADR-132 item 5).

A thin provider (7 IDSSE matches) has a wide bound; the report shows that uncertainty to the reader. The skill gates
read the point skills only. The reference here resamples whole matches directly (it concatenates the drawn matches'
rows), so it checks the library's weighted form against an independent computation.
"""

from __future__ import annotations

import numpy as np
import pytest

from silly_kicks.tracking._artifact_integrity import (
    SKILL_BOOTSTRAP_DRAWS,
    SKILL_BOOTSTRAP_SEED,
    SKILL_LEVEL,
    SKILL_LOG_CLIP,
    SKILL_LOWER_PERCENTILE,
    provider_skill,
    skill_gates,
)


def _two_providers(seed: int = 3):
    """Synthetic out-of-fold predictions and labels of two providers (9 and 4 matches), bare game ids."""
    rng = np.random.default_rng(seed)
    providers, groups, ps, rs = [], [], [], []
    for prov, games in (("skillcorner", [f"s{g}" for g in range(9)]), ("idsse", [f"J{g}" for g in range(4)])):
        for g in games:
            n = int(rng.integers(20, 60))
            providers += [prov] * n
            groups += [g] * n
            ps += rng.uniform(0.02, 0.6, n).tolist()
            rs += [0.15] * n
    p = np.array(ps)
    y = (rng.random(len(p)) < p).astype(int)
    fold = np.array([hash(g) % 3 for g in groups])
    return y, p, np.array(rs), np.array(providers), np.array(groups), fold


def _reference(y: np.ndarray, p: np.ndarray, r: np.ndarray, groups: np.ndarray) -> dict:
    """The bound by direct resampling of whole matches (rows concatenated per draw)."""
    labels = np.unique(groups.astype(str))
    rows = {g: np.flatnonzero(groups == g) for g in labels}
    pc = np.clip(p, SKILL_LOG_CLIP, 1 - SKILL_LOG_CLIP)
    rc = np.clip(r, SKILL_LOG_CLIP, 1 - SKILL_LOG_CLIP)
    brier_gain_row = (y - r) ** 2 - (y - p) ** 2
    ll_gain_row = -(y * np.log(rc) + (1 - y) * np.log(1 - rc)) + (y * np.log(pc) + (1 - y) * np.log(1 - pc))
    rng = np.random.default_rng(SKILL_BOOTSTRAP_SEED)
    brier, ll = [], []
    for _ in range(SKILL_BOOTSTRAP_DRAWS):
        drawn = np.concatenate([rows[labels[i]] for i in rng.integers(0, len(labels), len(labels))])
        brier.append(brier_gain_row[drawn].mean())
        ll.append(ll_gain_row[drawn].mean())
    brier_a, ll_a = np.array(brier), np.array(ll)
    return {
        "brier_gain_lb": float(np.percentile(brier_a, SKILL_LOWER_PERCENTILE)),
        "log_loss_gain_lb": float(np.percentile(ll_a, SKILL_LOWER_PERCENTILE)),
        "frac_brier_gain_le_0": float(np.mean(brier_a <= 0)),
        "frac_log_loss_gain_le_0": float(np.mean(ll_a <= 0)),
    }


def test_provider_bound_matches_a_reference_computation():
    y, p, r, providers, groups, fold = _two_providers()
    by = provider_skill(y, p, r, providers, groups, fold)
    for prov in ("skillcorner", "idsse"):
        sel = providers == prov
        boot = by[prov]["bootstrap"]
        assert {k: boot[k] for k in ("unit", "draws", "seed", "level")} == {
            "unit": "match",
            "draws": SKILL_BOOTSTRAP_DRAWS,
            "seed": SKILL_BOOTSTRAP_SEED,
            "level": SKILL_LEVEL,
        }
        want = _reference(y[sel], p[sel], r[sel], groups[sel])  # a fresh generator per provider
        for key, value in want.items():
            assert boot[key] == pytest.approx(value, abs=1e-9), (prov, key)
        assert by[prov]["n_matches"] == len(set(groups[sel].tolist()))  # the cluster count beside the bound


def test_skill_gates_do_not_read_the_provider_bound():
    y, p, r, providers, groups, fold = _two_providers()
    by = provider_skill(y, p, r, providers, groups, fold)
    metrics = {"n_usable_folds": 3, "skill": {"brier_skill": 0.1, "log_loss_skill": 0.1, "by_provider": by}}
    before = skill_gates(metrics)
    for entry in by.values():
        entry["bootstrap"] = {"brier_gain_lb": -1.0, "log_loss_gain_lb": -1.0}  # a hopeless bound
    assert skill_gates(metrics) == before
