"""The power driver must not stamp a clean SHA on numbers derived from an unidentified upstream table.

AGENTS.md states the rule directly: an artifact whose inputs came from another driver needs
provenance on BOTH, or the clean SHA on the downstream metrics launders the upstream input.

Since refit 4.144.0 the arm-values table is a declared CAMPAIGN INPUT (``[[jobs.campaign_inputs]]``): the artifact
of a finished campaign run (launched from a committed campaign file), named by run key and path and read through
`read_campaign_artifact`, which checks its sha256. ``upstream_provenance.arm_values`` records that identity; the
old reader of manifests beside a local file (`_upstream_provenance`) is gone with the local file.
"""

from __future__ import annotations

import pandas as pd
import pytest

import scripts.run_signoff_power as mod  # bare import: tests/scripts/ has NO __init__.py

_DECLARED = {"bucket": "ns/b", "run_key": "gkdv_arm_values-abc1234", "path": "out/arm_values_delta_das.parquet",
             "sha256": "0" * 64}  # fmt: skip


def _declare(monkeypatch, tmp_path, inputs):
    import scripts._driver_sources as sources

    table = tmp_path / "arm_values_delta_das.parquet"
    pd.DataFrame({"keeper_key": ["k1"], "arm_value": [0.5]}).to_parquet(table)
    seen = []

    def read(run_key, path, *, sha256):
        seen.append((run_key, path, sha256))
        return table

    monkeypatch.setattr(sources, "declared_campaign_inputs", lambda: list(inputs))
    monkeypatch.setattr(sources, "read_campaign_artifact", read)
    return seen


def test_the_arm_values_input_is_read_through_its_checked_identity_and_RECORDED(monkeypatch, tmp_path):
    seen = _declare(monkeypatch, tmp_path, [_DECLARED])
    table, identity = mod._arm_values("arm_values_delta_das.parquet")
    assert list(table["arm_value"]) == [0.5]
    assert seen == [(_DECLARED["run_key"], _DECLARED["path"], _DECLARED["sha256"])]  # the sha256 is checked
    assert identity == {"run_key": _DECLARED["run_key"], "path": _DECLARED["path"], "sha256": _DECLARED["sha256"]}


def test_an_UNDECLARED_arm_values_input_is_refused(monkeypatch, tmp_path):
    """No campaign input of that name: the run refuses rather than read an unidentified table."""
    _declare(monkeypatch, tmp_path, [])
    with pytest.raises(ValueError, match="declares 0 campaign inputs"):
        mod._arm_values("arm_values_delta_das.parquet")


def test_an_AMBIGUOUS_arm_values_input_is_refused(monkeypatch, tmp_path):
    """Two declared inputs ending in the same name: the identity would be a guess, so the run refuses."""
    other = {**_DECLARED, "run_key": "gkdv_arm_values-def5678"}
    _declare(monkeypatch, tmp_path, [_DECLARED, other])
    with pytest.raises(ValueError, match="declares 2 campaign inputs"):
        mod._arm_values("arm_values_delta_das.parquet")
