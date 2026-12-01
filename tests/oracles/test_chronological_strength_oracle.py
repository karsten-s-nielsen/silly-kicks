"""Oracle of the chronological strength (refit spec 5.8): ``chronological_strength`` without ``iterrows`` over the
date blocks equals the reference bit for bit -- the same keys in the same order and of the same Python types, the same
values -- on the trainer's leakage fixture, synthetic corpora with shared dates (same-date matches see only earlier
dates), integer and string game ids, and a three-team match. Production scale: every open-data release
(``scripts/oracles/chronological_strength.py``, HF).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from scripts.train_win_probability import chronological_strength
from tests.oracles._reference.chronological_strength import chronological_strength_reference


def _corpora():
    from tests.scripts.test_train_win_probability import _pooled, _synthetic_corpus

    yield "leakage-lo", _pooled(0.2)
    yield "leakage-hi", _pooled(3.0)
    yield "synthetic-6", _synthetic_corpus(6)
    big = _synthetic_corpus(24)
    big["match_date"] = [f"2020-01-{1 + int(g[1:]) // 3:02d}" for g in big["game_id"]]  # three matches per date
    yield "shared-dates", big
    yield "int-game-ids", big.assign(game_id=big["game_id"].str[1:].astype("int64"))
    rng = np.random.default_rng(4)
    yield "shuffled", big.iloc[rng.permutation(len(big))].reset_index(drop=True)
    three = _synthetic_corpus(4)
    extra = three[three["game_id"] == "m1"].assign(team_id=3)  # a third team in one match (no single opponent)
    yield "three-teams", pd.concat([three, extra], ignore_index=True)


def _same(a: dict, b: dict) -> bool:
    keys_a = [tuple(type(x) for x in k) + k for k in a]
    keys_b = [tuple(type(x) for x in k) + k for k in b]
    return keys_a == keys_b and all(a[k] == b[k] and type(a[k]) is type(b[k]) for k in a)


@pytest.mark.parametrize(("name", "pooled"), list(_corpora()), ids=lambda v: v if isinstance(v, str) else "")
def test_the_strength_equals_the_reference(name, pooled):
    old = chronological_strength_reference(pooled)
    new = chronological_strength(pooled)
    assert _same(old, new), name
    assert any(v != 0.0 for v in new.values()) or name.startswith("leakage")  # non-vacuous


def test_the_strength_builds_no_row_series(monkeypatch):
    from tests.scripts.test_train_win_probability import _synthetic_corpus

    real = pd.DataFrame.iterrows

    def refuse(self):  # the strength lives in the library since 4.149.0 (the trainer's name is an alias)
        if sys._getframe(1).f_code.co_filename.replace("\\", "/").endswith("win_probability/_training.py"):
            raise AssertionError("chronological_strength built a Series per row (iterrows)")
        return real(self)

    monkeypatch.setattr(pd.DataFrame, "iterrows", refuse)
    assert chronological_strength(_synthetic_corpus(6))


def test_the_oracle_has_teeth():
    from tests.scripts.test_train_win_probability import _synthetic_corpus

    pooled = _synthetic_corpus(6)
    new = chronological_strength(pooled)
    key = list(new)[-1]
    new[key] = float(np.nextafter(new[key], np.inf))
    assert not _same(chronological_strength_reference(pooled), new)
