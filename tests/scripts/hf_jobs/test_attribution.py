"""The attribution command (refit 4.144.0, spec 5.10).

``python -m scripts.hf_jobs campaign <attribution toml> attribution --staging DIR --release <release toml>`` reads
the retrieved out-of-fold tables of the four fits of each xShot / xCross instance -- the release campaign's G fit and
control, the attribution campaign's GS-only and SkillCorner-only fits -- recomputes nothing, and writes one
``attribution.json`` per instance: each fit's value on gate B's held-out rows with gate B's metric, each provider's
own effect, the interaction, the run keys and sha256s.
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.hf_jobs import adopt as A


def _inst(run_key, *, detection_off=(), control=""):
    return SimpleNamespace(
        job="xshot_occurrence", tier="public", variant="default", run_key=run_key,
        detection_off=detection_off, control=control,
    )  # fmt: skip


_RELEASE = [
    _inst("rel-x-public", control="rel-x-public-off-gradientsports+skillcorner"),
    _inst("rel-x-public-off-gradientsports+skillcorner", detection_off=("gradientsports", "skillcorner")),
]
_ATT = [
    _inst("att-x-public-off-gradientsports", detection_off=("gradientsports",)),
    _inst("att-x-public-off-skillcorner", detection_off=("skillcorner",)),
]


def _write(staging, run_key, good):
    y = (np.arange(16) % 4 == 0).astype(int)
    d = staging / "a" / f"{run_key}__default"
    d.mkdir(parents=True)
    rows = pd.DataFrame({"arm": "public", "fold": 0, "match": [f"m{i % 4}" for i in range(16)]})
    rows = rows.assign(
        row=rows.groupby("match").cumcount(), provider="skillcorner", y=y, p=np.where(y == 1, good, 1 - good)
    )
    buf = io.BytesIO()
    rows.to_parquet(buf, index=False)
    (d / "cv_oof.parquet").write_bytes(buf.getvalue())
    (d / "metrics.json").write_text(json.dumps({"shipped_variant": "public"}), encoding="utf-8")


@pytest.fixture
def staged(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "_artifact_dir", lambda staging, inst_id: staging / "a" / inst_id.replace("/", "__"))
    spec = SimpleNamespace(
        name="xshot_occurrence", primary_metric="pr_auc", metric_direction="higher_better", delta=0.02,
        certification_for=lambda arm: "public",
    )  # fmt: skip
    monkeypatch.setattr(A, "_spec_for", lambda job: spec)
    for rk, good in (
        ("rel-x-public", 0.9),
        ("rel-x-public-off-gradientsports+skillcorner", 0.6),
        ("att-x-public-off-skillcorner", 0.8),  # only Gradient Sports' rules on: gs_only
        ("att-x-public-off-gradientsports", 0.7),  # only SkillCorner's rules on: sc_only
    ):
        _write(tmp_path, rk, good)
    return tmp_path


def test_attribution_writes_one_file_per_instance(staged):
    out = A.attribution(_RELEASE, _ATT, staging=staged)
    assert list(out) == ["xshot_occurrence/public/default"]
    doc = json.loads(out["xshot_occurrence/public/default"].read_text(encoding="utf-8"))
    fits = {r["fit"]: r for r in doc["rows"]}
    assert fits["g"]["run_key"] == "rel-x-public" and fits["gs_only"]["run_key"] == "att-x-public-off-skillcorner"
    assert all(len(fits[f]["sha256"]) == 64 for f in ("g", "control", "gs_only", "sc_only"))
    assert fits["interaction"]["value"] == pytest.approx(
        fits["g"]["value"] - fits["gs_only"]["value"] - fits["sc_only"]["value"] + fits["control"]["value"]
    )
    assert doc["metric"] == "pr_auc"


def test_attribution_refuses_a_missing_fit(staged):
    with pytest.raises(A.AdoptionRefusedError, match="sc_only"):
        A.attribution(_RELEASE, _ATT[1:], staging=staged)


def test_the_command_is_in_the_closed_list():
    from scripts.hf_jobs import driver

    with pytest.raises(SystemExit):
        driver.main(["scripts/hf_jobs/campaigns/tf46_attribution.toml", "attribution"])  # needs --staging/--release
