"""The closed ghost-GK spread study's harness is a frozen record (an owner ruling; refit spec section 10).

Twelve scripts (`01_build_queries.py` to `11_unseen_only_prod.py`, and `13_backend_compare.py`) and the twelve logs of
`docs/research/ghost_gk_spread_aggregates/harness/` are retired as the record of a closed study: the named exception to
the move rule (they do not move to the HF pipelines). Each one's sha256 is pinned here, so an edit fails this test; the
five `12_prod_probe*.py` scripts (and their `_probes.py`) are in the move set, so they are not pinned. The pins are of
the content with its line ends normalized to LF (a Windows checkout writes CRLF), after the one edit of this cycle that
touched the scripts: the action-time repair's `<repo>` placeholder for a local path."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

pytestmark = pytest.mark.repo_guard

HARNESS = Path("docs/research/ghost_gk_spread_aggregates/harness")

FROZEN = {
    "01_build_queries.py": "1738b2032e0f26bd792488ba50a69982e8ca3e42b186f8ff243bd7b825138b31",
    "02_ground_truth_36k.py": "2341fb89056b595f13ae77193b5acf27b29c05eb4c00392d6bffef19ab46e750",
    "03_score.py": "cf69264449ffcdb225c2525f857f83fa6bc6a61e9391937d29d85fa3e43e11f8",
    "04_score_loso_c.py": "c3c5f4a88a3b4e58a2ccf6460d9705b6bcef871cc0bc1e6335af2bc7e0f8ee13",
    "05_score_loso_constant.py": "61eef4849266eb3b0106336ac8356cec3247d5ba1fea888d10b6d7a8fe8a253f",
    "06_seen_unseen.py": "7d3b1ec19cc563badf13de3680975464fc31b66f4b3b268d4ee43b699b07f642",
    "07_verify_ground_truth.py": "82808cdb511c3f2fd97228b373a2661b987ad0998bb836f56ca737f87e03abea",
    "08_ground_truth_prod.py": "13b08c92b1efd5e03cc8ef9e8f1073563df49f0a28255e730edb653f980fe068",
    "09_assemble_prod.py": "def2b433350eeb506a8cecff187878df11eeeabb6059cfc74e08c03391a86b4b",
    "10_collisions_prod.py": "5d9e31db5871ba5d940c33e59d7702b3eb354f94a366c655ee1d33b7211b328f",
    "11_unseen_only_prod.py": "259fb1c37369923fc0b5e22fd16a647529bc89fa10414fe00e7c005a7a832547",
    "13_backend_compare.py": "db989be73fb54606d1bb2ff0e4d53c1c0097241f6c119f8ad2ff9692bb144844",
    "logs/36k_backend_compare.log": "875ab162336da6ac19ad7f1135da84d572854e06ca002b8411e3bfdda0306e81",
    "logs/36k_ground_truth.log": "53a0f1b903bea5c88e534b5ea43fa5806a3ea3e960764f39f3b882bb573004c0",
    "logs/36k_score.log": "dd5e37c3ccc7b60ca176cbedf56ac7d9aa5251404b9c4f852ccc7f5f2340a178",
    "logs/36k_score_loso_c.log": "9075ee4ef69bcc6567d4745034de3841f0c16d291ee09a768f18e27331adae9f",
    "logs/36k_score_loso_constant.log": "8dd2c4d033b324923457c484f28fea8aaac523fe67cb9c390d1fdfe3110ddaf2",
    "logs/36k_seen_unseen.log": "32cbe0371135fcbdd3fa2d31c724c1ffa56f444b66ada6c71f67b512eee5d535",
    "logs/36k_verify.log": "e6650c027d4855f519c7445dea532dd17be7a9d023ab3b49687ec30836d68dc1",
    "logs/prod_probe1.log": "b233f78a33281aeb5acee223175f086015955eb86ff787f8c8ac108aa4e88416",
    "logs/prod_probe2.log": "c075c7a03ef24e55fd58323c0ad47d4a7b2f4e87ea191a8f3fee10baf0db5e14",
    "logs/prod_probe3.log": "64e1ae493250aa83916dad43a436d72822d73c251a2690d1c343ea7d8a824595",
    "logs/prod_probe4.log": "a39f1cbcdb9a81b4bbc31467130a215e8decf329a07239cfb85dc7492dfb8fe3",
    "logs/prod_probe5.log": "5e66b4bc0af3ad022e68df6cadea9865c63560f1f2da658061834e19c66b4290",
}
NOT_FROZEN = {f"12_prod_probe{i}.py" for i in range(1, 6)} | {"_probes.py", "FROZEN.md"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_the_frozen_set_is_the_24_files_of_o14():
    assert len(FROZEN) == 24
    assert sum(name.endswith(".py") for name in FROZEN) == 12 and sum(name.endswith(".log") for name in FROZEN) == 12


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_frozen_harness_files_are_unchanged(name):
    assert _sha(HARNESS / name) == FROZEN[name], f"{name} is part of the frozen record: it must not change"


def test_every_harness_file_is_frozen_or_moved():
    """A new file in the harness is a decision: frozen (pinned here) or moved (named in NOT_FROZEN)."""
    present = {
        p.relative_to(HARNESS).as_posix() for p in HARNESS.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    }
    assert present == set(FROZEN) | NOT_FROZEN


def test_frozen_md_names_o14_and_every_frozen_file():
    text = (HARNESS / "FROZEN.md").read_text(encoding="utf-8")
    assert "Frozen record" in text
    missing = [name for name in FROZEN if name not in text]
    assert not missing, f"FROZEN.md does not name {missing}"
