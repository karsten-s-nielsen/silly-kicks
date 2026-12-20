"""A script that reads an upload back from the Hub reads it at ``main``, not at the commit that the library pins.

The library reads each repo of ``silly_kicks._hub_revisions.HUB_REVISIONS`` at its pinned commit. A read-back after an
upload must load the new upload, so each such call names ``revision="main"``. ``scripts/hf_jobs/adopt.py`` writes its
call as text for a subprocess; ``test_post_verify_uses_from_hub_with_a_hub_class`` reads that text.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.repo_guard

_REPO = Path(__file__).resolve().parents[2]
#: The scripts that read a model back from the Hub through a ``.from_hub(`` call.
_READ_BACK_SCRIPTS = (
    "scripts/publish_ghost_gk.py",
    "scripts/publish_ghost_outfield.py",
    "scripts/publish_xcross_attempt.py",
    "scripts/publish_xshot_occurrence.py",
    "scripts/validate_hub_variants.py",
)


def _from_hub_calls(tree: ast.AST) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_hub"
    ]


def _reads_main(call: ast.Call) -> bool:
    return any(
        k.arg == "revision" and isinstance(k.value, ast.Constant) and k.value.value == "main" for k in call.keywords
    )


def _not_at_main(source: str) -> list[str]:
    """The ``.from_hub(`` calls of ``source`` that do not pass ``revision="main"``, as their source text."""
    tree = ast.parse(source)
    return [ast.get_source_segment(source, call) or "" for call in _from_hub_calls(tree) if not _reads_main(call)]


@pytest.mark.parametrize("path", _READ_BACK_SCRIPTS, ids=lambda p: Path(p).name)
def test_a_script_reads_an_upload_back_at_main(path):
    source = (_REPO / path).read_text(encoding="utf-8")
    assert _from_hub_calls(ast.parse(source)), f"{path} holds no `.from_hub(` call"
    assert _not_at_main(source) == []


def test_the_check_finds_a_read_back_with_no_revision():
    source = "back = M.from_hub(repo_id)\nkept = M.from_hub(repo_id, revision='main')\n"
    assert _not_at_main(source) == ["M.from_hub(repo_id)"]
