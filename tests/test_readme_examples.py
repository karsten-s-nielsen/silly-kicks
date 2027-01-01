"""Each Python example of README.md runs from its first line, in the root of a clone."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.repo_guard

_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLES = re.findall(r"^```python\n(.*?)^```", (_ROOT / "README.md").read_text(encoding="utf-8"), re.M | re.S)


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize("example", _EXAMPLES, ids=range(len(_EXAMPLES)))
def test_an_example_runs_from_its_first_line(example, monkeypatch):
    monkeypatch.chdir(_ROOT)
    exec(compile(example, "README.md", "exec"), {"__name__": "example"})  # noqa: S102 -- our own README


def test_one_example_shows_tracking_data():
    assert any("silly_kicks.tracking" in example for example in _EXAMPLES)
