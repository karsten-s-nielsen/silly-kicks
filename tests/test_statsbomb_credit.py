"""Every shipped model fit on StatsBomb open data credits StatsBomb as its licence asks (owner ruling 22, 2026-11-23).

The StatsBomb Public Data User Agreement (clause 1.4) and the open-data README ask any publication of analysis
formed from the data to state StatsBomb as the source and to show the StatsBomb logo. The credit is ONE generated
card region (`data_credit`: `scripts.hf_jobs.credits`, rendered by `scripts.hf_jobs.manifest`) on the card of every
artifact whose manifest dataset is StatsBomb data; NOTICE names every such model and links the logo; each StatsBomb
trainer's card renderer emits the region, so a re-fit keeps it. The population is DERIVED from the manifest and
asserted exactly (ADR-056).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts.hf_jobs import credits as K
from scripts.hf_jobs import manifest as M

MAN = M.load()
_FIT = sorted(a.id for a in MAN.artifacts.values() if a.dataset in K.STATSBOMB_DATASETS)


def _card_of(a: M.Artifact) -> Path | None:
    """The artifact's card: its manifest card, else the MODEL_CARD.md beside its wheel weights (None when absent)."""
    if a.card:
        return Path(a.card)
    if a.kind == "wheel":
        p = Path(a.path) / "MODEL_CARD.md"
        return p if p.is_file() else None
    return None


def _regions(text: str, name: str) -> list[str]:
    return [content for n, content in M.REGION.findall(text) if n == name]


def test_the_statsbomb_fit_population_is_derived_and_exact():
    """Anti-rot: a new model fit on StatsBomb data joins this set (and needs the credit), a renamed one fails."""
    assert _FIT == [
        "expected_passing",
        "hub_xsuccess",
        "match_outcome",
        "receiver_default",
        "win_probability",
        "xsuccess",
    ]


@pytest.mark.parametrize("artifact_id", _FIT)
def test_every_statsbomb_fit_card_carries_the_fresh_credit(artifact_id):
    a = MAN.artifacts[artifact_id]
    card = _card_of(a)
    if card is None:
        pytest.skip(f"{artifact_id} has no card: NOTICE credits it (test_notice_credits_every_statsbomb_fit_model)")
    text = card.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert _regions(text, "data_credit") == [M.render_region("data_credit", str(card).replace("\\", "/"), MAN)]


def test_a_statsbomb_fit_card_requires_the_credit_region():
    """The regions gate (`tests/test_card_regions.py`) then refuses a StatsBomb-fit card without it."""
    assert "data_credit" in M.required_regions("silly_kicks/tracking/_receiver_weights/default/MODEL_CARD.md", MAN)
    assert "data_credit" in M.required_regions("silly_kicks/xsuccess/weights/MODEL_CARD.md", MAN)
    assert "data_credit" not in M.required_regions(
        "docs/huggingface/model-cards/ghost-gk-v1-model-card.md", MAN
    )  # tracking data of other providers: no StatsBomb credit


def test_the_credit_states_the_source_and_links_the_logo():
    credit = M.render_region("data_credit", "silly_kicks/xsuccess/weights/MODEL_CARD.md", MAN)
    assert "StatsBomb Open Data" in credit and "StatsBomb Public Data User Agreement" in credit
    assert f"]({K.STATSBOMB_LOGO_URL})" in credit
    # the logo lives in StatsBomb's own repository at a pinned revision: no copy of the brand asset ships here
    assert re.fullmatch(
        r"https://raw\.githubusercontent\.com/statsbomb/open-data/[0-9a-f]{40}/img/.+\.png", K.STATSBOMB_LOGO_URL
    )


def test_notice_credits_every_statsbomb_fit_model():
    notice = Path("NOTICE").read_text(encoding="utf-8")
    assert K.STATSBOMB_LOGO_URL in notice
    for artifact_id in _FIT:
        a = MAN.artifacts[artifact_id]
        if a.kind == "wheel":
            assert a.path in notice, f"NOTICE does not name {a.path}"


@pytest.mark.parametrize(
    ("module", "weights"),
    [
        ("scripts.train_xsuccess", "silly_kicks/xsuccess/weights"),
        ("scripts.train_win_probability", "silly_kicks/win_probability/weights"),
        ("scripts.train_pass_completion", "silly_kicks/expected_passing/weights"),
    ],
)
def test_each_statsbomb_trainer_renders_the_credit(module, weights):
    """A re-fit keeps the credit: the trainer's card renderer emits the region, fresh."""
    import importlib

    render = importlib.import_module(module).render_model_card
    metrics = json.loads((Path(weights) / "metrics.json").read_text(encoding="utf-8"))
    text = render(metrics)
    assert _regions(text, "data_credit") == [M.render_region("data_credit", f"{weights}/MODEL_CARD.md", MAN)]
