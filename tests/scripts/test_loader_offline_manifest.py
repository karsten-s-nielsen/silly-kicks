"""Offline-manifest mode for the pining loader: enumeration from a STAGED manifest, no token/network.

This is what lets an air-gapped run (e.g. an HF Job over a staged corpus) list matches with zero pining
token and zero network -- the fix for receiver_model's head-to-head re-fit.
"""

import io
import json

import pytest

from scripts import _loader_pining as lp
from scripts._loader_pining import PINING_MANIFEST_ENV, _list_matches


def test_list_matches_reads_staged_manifest_offline(tmp_path, monkeypatch):
    (tmp_path / "statsbomb").mkdir()
    (tmp_path / "statsbomb" / "matches.json").write_text(
        json.dumps({"matches": [{"id": "3986784", "visibility": "private", "artifacts": {}}]})
    )
    monkeypatch.setenv(PINING_MANIFEST_ENV, str(tmp_path))
    # A deliberately bogus base_url: offline mode must NOT touch the network. A real call would raise.
    out = _list_matches("statsbomb", "unused-token", "http://127.0.0.1:0/bogus")
    assert out == [{"id": "3986784", "visibility": "private", "artifacts": {}}]


def test_list_matches_offline_missing_manifest_is_loud(tmp_path, monkeypatch):
    monkeypatch.setenv(PINING_MANIFEST_ENV, str(tmp_path))  # dir exists, provider file absent
    with pytest.raises(FileNotFoundError, match="offline pining manifest for 'statsbomb'"):
        _list_matches("statsbomb", "unused", "http://unused")


def test_a_test_with_no_e2e_marker_has_no_token_and_no_match_server():
    """The guard of ``tests/conftest.py``. Without it, a replacement of the reader that misses fetches real matches."""
    assert (lp._resolve_token(None), lp._base_url()) == (lp._PUBLIC_TOKEN, "http://127.0.0.1:9")


LISTED = [
    {"id": "1", "visibility": "private", "artifacts": {"events": "e.json"}},
    {"id": "2", "visibility": "public", "artifacts": {}},
]


@pytest.fixture
def network(monkeypatch):
    """The API with its two matches. ``network.close()`` makes each later request an error."""

    class Network:
        def close(self):
            monkeypatch.setattr(lp.urllib.request, "urlopen", self._closed)

        def _closed(self, *_args, **_kwargs):
            raise AssertionError("a request to the network")

    monkeypatch.delenv(PINING_MANIFEST_ENV, raising=False)
    answer = json.dumps({"matches": LISTED, "count": 2}).encode()
    monkeypatch.setattr(lp.urllib.request, "urlopen", lambda _request, timeout: io.BytesIO(answer))
    return Network()


def _refs(cache, wanted=("1",)):
    refs = lp.list_match_refs(
        providers=["p"], match_ids={"p": list(wanted)}, token="t", base_url="http://unused", cache_dir=cache
    )
    return [(ref.key, ref.artifacts) for ref in refs]


def test_the_list_of_a_provider_stays_beside_its_raw_files(network, tmp_path):
    _refs(tmp_path)  # one match is asked for, and the whole list stays
    assert json.loads((tmp_path / "p" / "matches.json").read_text(encoding="utf-8")) == {"matches": LISTED}
    assert [f.name for f in (tmp_path / "p").iterdir()] == ["matches.json"]


def test_a_run_with_no_network_reads_the_list_that_the_loader_kept(network, tmp_path, monkeypatch):
    listed = _refs(tmp_path, ("1", "2"))
    network.close()
    monkeypatch.setenv(PINING_MANIFEST_ENV, str(tmp_path))
    assert _refs(tmp_path, ("1", "2")) == listed == [(("p", "1"), {"events": "e.json"}), (("p", "2"), {})]


def test_a_list_is_kept_only_when_a_cache_folder_is_given(network, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _refs(None) == [(("p", "1"), {"events": "e.json"})]
    assert list(tmp_path.iterdir()) == []


def test_a_run_with_no_network_writes_no_list(network, tmp_path, monkeypatch):
    lists, cache = tmp_path / "lists", tmp_path / "cache"
    _refs(lists)
    network.close()
    monkeypatch.setenv(PINING_MANIFEST_ENV, str(lists))
    _refs(cache)
    assert not cache.exists()
