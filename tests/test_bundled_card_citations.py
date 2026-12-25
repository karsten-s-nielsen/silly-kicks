"""Every file that a bundled model card cites exists beside the card (HFU fit-units spec C6), and every commit that it
names is the commit of its own fit (ADR-128).

The defect this guards against: the xsuccess and expected_passing cards cited ``metrics.json`` while their
bundles held none (fixed in 4.140.0, when the launch-7 adoption shipped the files). No gate looked at a cited
file. The population is every ``MODEL_CARD.md`` under ``silly_kicks/``, derived from the tree and asserted
exactly (ADR-056): a card is the thing that cites, so a weights directory without a card has nothing to check.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.repo_guard

_ROOT = Path(__file__).resolve().parents[1]

#: The bundled cards of 4.140.0. A new bundle with a card must be added here (the population test fails first).
_EXPECTED_CARDS: tuple[str, ...] = (
    "silly_kicks/corners/_routine_weights/default/MODEL_CARD.md",
    "silly_kicks/corners/_run_zone_weights/default/MODEL_CARD.md",
    "silly_kicks/expected_passing/weights/MODEL_CARD.md",
    "silly_kicks/tracking/_receiver_weights/default/MODEL_CARD.md",
    "silly_kicks/win_probability/weights/MODEL_CARD.md",
    "silly_kicks/xsuccess/weights/MODEL_CARD.md",
    "silly_kicks/xtgk/_retention_weights/default/MODEL_CARD.md",
    "silly_kicks/xtgk/_retention_weights/skillcorner/MODEL_CARD.md",
)

#: A back-ticked token that is a bare bundle file name: ``SHA256SUMS`` or a name with a bundle extension.
_CITED = re.compile(r"`((?:SHA256SUMS)|(?:[A-Za-z0-9_.-]+\.(?:json|npz|md)))`")

#: A commit in a card: 40 digits, or the 7 digits after ``_commit=`` in a generated provenance line. The revision in an
#: address of the StatsBomb open data is no commit of this repository.
_COMMIT = re.compile(r"(?<!statsbomb/open-data/)\b[0-9a-f]{40}\b|(?<=_commit=)[0-9a-f]{7}\b")

#: ``{card posix path: {file name: reason}}``: a name that a card cites from ANOTHER place. Empty today.
_CITED_ELSEWHERE: dict[str, dict[str, str]] = {}


def _cards() -> list[Path]:
    return sorted((_ROOT / "silly_kicks").rglob("MODEL_CARD.md"))


def _rel(card: Path) -> str:
    return card.relative_to(_ROOT).as_posix()


def missing_citations(card: Path) -> set[str]:
    """The bundle file names that ``card`` cites and that do not exist beside it."""
    cited = set(_CITED.findall(card.read_text(encoding="utf-8")))
    return {name for name in cited if not (card.parent / name).is_file()}


def foreign_commits(card: Path) -> set[str]:
    """The commits that ``card`` names and that did not make its weights, by the ``metrics.json`` beside it."""
    record = json.loads((card.parent / "metrics.json").read_text(encoding="utf-8"))
    own = record.get("training_commit") or record["run_commit"]
    return {name for name in _COMMIT.findall(card.read_text(encoding="utf-8")) if not own.startswith(name)}


def test_the_card_population_is_exact():
    assert [_rel(c) for c in _cards()] == sorted(_EXPECTED_CARDS)


@pytest.mark.parametrize("card", _EXPECTED_CARDS)
def test_every_cited_file_exists(card):
    assert missing_citations(_ROOT / card) <= set(_CITED_ELSEWHERE.get(card, {}))


@pytest.mark.parametrize("card", _EXPECTED_CARDS)
def test_a_card_names_no_commit_but_its_own(card):
    assert foreign_commits(_ROOT / card) == set()


def test_no_stale_exemption():
    for card, names in _CITED_ELSEWHERE.items():
        assert set(names) <= missing_citations(_ROOT / card), f"{card}: an exemption that the card no longer needs"


def test_the_gate_reads_real_citations():
    """Non-vacuity: the scan finds cited files in the real cards (six of the eight cite at least one)."""
    cited = {c: set(_CITED.findall((_ROOT / c).read_text(encoding="utf-8"))) for c in _EXPECTED_CARDS}
    assert "metrics.json" in cited["silly_kicks/xsuccess/weights/MODEL_CARD.md"]
    assert "metrics.json" in cited["silly_kicks/expected_passing/weights/MODEL_CARD.md"]
    assert sum(bool(v) for v in cited.values()) >= 6
    named = {c for c in _EXPECTED_CARDS if _COMMIT.search((_ROOT / c).read_text(encoding="utf-8"))}
    assert {c for c in _EXPECTED_CARDS if "_retention_weights" not in c} == named


def test_a_card_that_cites_a_missing_file_fails(tmp_path):
    """Detection: the 4.139 defect shape, a card that cites `metrics.json` in a bundle without one."""
    card = tmp_path / "MODEL_CARD.md"
    card.write_text("Per-type reliability is in `metrics.json`; the weights are `model.json`.\n", encoding="utf-8")
    (tmp_path / "model.json").write_text("{}", encoding="utf-8")
    assert missing_citations(card) == {"metrics.json"}
    (tmp_path / "metrics.json").write_text("{}", encoding="utf-8")
    assert missing_citations(card) == set()


def test_a_card_with_the_commit_of_another_fit_fails(tmp_path):
    """Detection: a foreign commit is found in each of the two forms, and the card's own commit is not."""
    own, other = "a1" * 20, "b2" * 20
    (tmp_path / "metrics.json").write_text(json.dumps({"run_commit": own}), encoding="utf-8")
    card = tmp_path / "MODEL_CARD.md"
    card.write_text(f"Trained at `{own}`. `run_commit={own[:7]}`\n", encoding="utf-8")
    assert foreign_commits(card) == set()
    card.write_text(f"Trained at `{other}`. `run_commit={other[:7]}`, `{own}`\n", encoding="utf-8")
    assert foreign_commits(card) == {other, other[:7]}


def test_the_address_of_the_open_data_is_no_commit_of_a_fit(tmp_path):
    """The credit links the logo at the revision of the data. The same digits outside of that address are refused."""
    revision = "c3" * 20
    (tmp_path / "metrics.json").write_text(json.dumps({"run_commit": "a1" * 20}), encoding="utf-8")
    card, address = tmp_path / "MODEL_CARD.md", f"https://raw.githubusercontent.com/statsbomb/open-data/{revision}/img"
    card.write_text(f"![StatsBomb]({address})\n", encoding="utf-8")
    assert foreign_commits(card) == set()
    card.write_text(f"![StatsBomb]({address})\nTrained at `{revision}`\n", encoding="utf-8")
    assert foreign_commits(card) == {revision}
