"""The texts after the library xG (the library xG spec, section 5.7): no text of the library, its scripts or its
context docs says the library ships no xG model, and the two models fit on StatsBomb's xG name the xG they were fit
on."""

from __future__ import annotations

import inspect
import pathlib
import re

_ROOT = pathlib.Path(__file__).resolve().parents[1]

#: The old claim in its forms ("ships no xG model", "ships no xG/PSxG", "no xG model shipped", "ships none").
_NO_XG = re.compile(r"ships\s+(?:no|NO)\s+xG|no xG model")


def _texts() -> list[pathlib.Path]:
    files = [*(_ROOT / "silly_kicks").rglob("*.py"), *(_ROOT / "silly_kicks").rglob("*.md")]
    files += [*(_ROOT / "scripts").rglob("*.py"), *(_ROOT / "docs" / "context").glob("*.md")]
    return sorted(p for p in files if "__pycache__" not in p.parts)


def test_no_text_says_the_library_ships_no_xg_model():
    hits = []
    for path in _texts():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _NO_XG.search(line):
                hits.append(f"{path.relative_to(_ROOT)}:{n}: {line.strip()[:100]}")
    assert not hits, hits
    assert len(_texts()) > 100  # non-vacuity: the scan sees the library, the scripts and the docs


def test_statsbomb_xg_models_name_their_xg():
    from scripts.train_win_probability import render_model_card
    from silly_kicks.match_outcome._dependence import DependenceModel
    from silly_kicks.win_probability._model import WinProbabilityModel

    for text in (
        inspect.getdoc(DependenceModel) or "",
        inspect.getdoc(WinProbabilityModel) or "",
        (_ROOT / "silly_kicks" / "win_probability" / "weights" / "MODEL_CARD.md").read_text(encoding="utf-8"),
        render_model_card({}),
    ):
        assert "statsbomb_xg" in text and "xg_column" in text, text[:200]


def test_notice_credits_statsbomb_for_the_xg_fit():
    """The xG trainer fits on StatsBomb Open Data: NOTICE states the source and the logo rule for what is published."""
    notice = (_ROOT / "NOTICE").read_text(encoding="utf-8")
    block = notice[notice.index("The library xG (silly_kicks.xg)") :][:600]
    assert "scripts/train_xg.py" in block and "StatsBomb" in block and "logo" in block and "clause 1.4" in block


def test_the_xg_memo_credits_statsbomb():
    """The memo of the xG fit publishes analysis of StatsBomb open data: it carries the one generated credit (the
    source stated as StatsBomb and the logo, clause 1.4) and names what the number does not measure."""
    from scripts.hf_jobs.credits import credit_region

    memo = (_ROOT / "docs" / "research" / "xg_model" / "README.md").read_text(encoding="utf-8")
    assert credit_region() in memo
    assert "## What the number does not measure" in memo
