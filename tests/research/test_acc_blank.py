"""`acc_blank` (spec r15 section 8, "the blank frame features"): `run_tracking_features` with its default families on
each stage match with an unmeasured row; per added column, the ``placeholder`` / ``order_only`` rows whose value is not
missing (0 for every family column; the pointer columns by value; the keeper-identity columns keep theirs)."""

from __future__ import annotations

import json

import pandas as pd

from scripts._toy_corpora import build_flat_corpus
from tests.research._atr_fixtures import atr, run

M = atr("acc_blank")


def _stage(root, *, placeholder: bool = True):
    build_flat_corpus(root, n_games=2, providers=("skillcorner", "gradientsports"))
    for p in (root / "_actions").glob("*.parquet"):
        a = pd.read_parquet(p)
        ts = ["event"] * len(a)
        if placeholder and p.stem.startswith("skillcorner"):
            ts[0] = "placeholder"  # one unmeasured row: the producer must blank its family values
        a["time_source"] = pd.array(ts, dtype="string")
        a.to_parquet(p, index=False)
    return root


def test_a_match_without_an_unmeasured_row_is_listed_and_not_run(tmp_path):
    root = _stage(tmp_path / "stage")
    a = pd.read_parquet(next((root / "_actions").glob("gradientsports__*.parquet")))
    r = M.match_result(a, None, "gradientsports__101.parquet", home=1, xt=None)
    assert r["n_unmeasured"] == 0 and r["cols"] == {} and r["skipped"] == "producer not run: no unmeasured row"


def test_the_pipeline_counts_zero_on_a_blanked_stage(tmp_path):
    data = tmp_path / "data"
    _stage(data / "stage")
    out = run("acc_blank", tmp_path, data, ["--dataset", "stage"])
    values = json.loads((out / "acc_blank.json").read_text(encoding="utf-8"))
    assert values["total"] == 0
    sc = next(v for k, v in values["matches"].items() if k.startswith("skillcorner"))
    assert sc["n_unmeasured"] == 1 and sc["cols"]
    text = (out / "acc_blank.out").read_text(encoding="utf-8")
    assert "BLANK total non-missing family/pointer values on unmeasured rows (must 0): 0" in text


def test_an_unblanked_producer_is_counted(tmp_path, monkeypatch):
    from silly_kicks.tracking import _run_features

    root = _stage(tmp_path / "stage")
    stem = next(p.stem for p in (root / "_actions").glob("skillcorner__*.parquet"))
    a = pd.read_parquet(root / "_actions" / f"{stem}.parquet")
    fr = pd.read_parquet(next((root / "shards").glob(f"*/{stem}.parquet")))
    monkeypatch.setattr(_run_features, "_blank_unmeasured_rows", lambda enriched, *, added: enriched)  # the defect
    r = M.match_result(a, fr, f"{stem}.parquet", home=1, xt=M.fit_xt([a]))
    assert sum(bad for _dtype, bad in r["cols"].values()) > 0
