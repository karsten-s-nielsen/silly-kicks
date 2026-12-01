"""The data-test source seam (refit 4.144.0, owner ruling 72): where an e2e test gets its real matches.

In the data-test job (`scripts/hf_jobs/test_campaign.py`) the staged datasets are mounted under one root, given in
``SILLY_KICKS_STAGED_DATA_ROOT``, each under its canonical name: the tracking corpus, the SB360 corpus and the raw
provider files. With that root set, every function here reads the staged data through the dataset read gate
(`scripts/_driver_sources.py`). Without it -- a workstation or a DGX run with the pining token -- each function is the
pining loader's own call, as the tests made it before this seam. One seam, so a test never chooses its source.

The staged datasets are the pining corpus staged privately: the same matches, built by the same loader at
the staging commit.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Iterator, Mapping, Sequence

#: The data-test job's root of the mounted staged datasets.
ROOT_ENV = "SILLY_KICKS_STAGED_DATA_ROOT"
#: The canonical dataset names under the root (scripts/hf_jobs/campaigns/data_tests.toml mounts them).
TRACKING = "tracking_corpus"
SB360 = "sb360_corpus"
RAW = "raw_provider"
PINING_TOKEN_ENV = "PINING_FOR_THE_DATA_TOKEN"  # noqa: S105 -- the variable NAME, not a token


def staged_root() -> str | None:
    """The staged data root of the data-test job, or None outside it."""
    return os.environ.get(ROOT_ENV) or None


def unavailable() -> str | None:
    """Why no real data is reachable (the skip reason), or None when the staged root or the pining token is set."""
    if staged_root() or os.environ.get(PINING_TOKEN_ENV):
        return None
    return f"no real data: neither {ROOT_ENV} (the data-test job) nor {PINING_TOKEN_ENV} (pining) is set"


def load_matches(
    *,
    providers: Sequence[str],
    match_ids: Mapping[str, Sequence[str]] | None = None,
    max_per_provider: int | None = None,
    tracking_limit: int | None = None,
    token: str | None = None,
) -> Iterator[tuple]:
    """``(provider, match_id, actions, frames, home_team_id)`` per match: the staged tracking corpus (the first
    ``max_per_provider`` per provider in stem order, as the pining listing selects), or
    `_loader_pining.load_matches` (``token``, e.g. pining's public token, applies there only)."""
    root = staged_root()
    if root is None:
        from scripts._loader_pining import load_matches as pining

        yield from pining(
            providers=list(providers),
            match_ids=None if match_ids is None else {k: list(v) for k, v in match_ids.items()},
            max_per_provider=max_per_provider,
            tracking_limit=tracking_limit,
            token=token,
        )
        return
    from scripts._driver_sources import staged_load, staged_source

    refs, _load = staged_source(
        root, TRACKING, providers=providers, match_ids=match_ids, max_per_provider=max_per_provider
    )
    for ref in refs:
        m = staged_load(root, TRACKING, ref, tracking_limit=tracking_limit)
        yield m.provider, m.match_id, m.actions, m.frames, m.home_team_id


def load_match(provider: str, match_id: str, *, tracking_limit: int | None = None):
    """One match as a `LoadedMatch` (frames included): the staged tracking corpus, or the pining listing + build."""
    root = staged_root()
    if root is None:
        from scripts._loader_pining import list_match_refs
        from scripts._loader_pining import load_match as pining

        refs = list_match_refs(providers=[provider], match_ids={provider: [str(match_id)]})
        if not refs:
            raise LookupError(f"pining lists no {provider} match {match_id}")
        return pining(refs[0], events_only=False, tracking_limit=tracking_limit)
    from scripts._driver_sources import staged_load, staged_source

    refs, _load = staged_source(root, TRACKING, providers=[provider], match_ids={provider: [str(match_id)]})
    if not refs:
        raise LookupError(f"no staged {provider} match {match_id} in {TRACKING}")
    return staged_load(root, TRACKING, refs[0], tracking_limit=tracking_limit)


def load_statsbomb_matches(*, max_matches: int | None = None) -> Iterator[tuple]:
    """``(provider, match_id, actions, frames, home_team_id, visible_area)`` per SB360 match: the staged SB360 corpus,
    or `_loader_pining.load_statsbomb_matches` (the licensed corpus)."""
    root = staged_root()
    if root is None:
        from scripts._loader_pining import load_statsbomb_matches as pining

        yield from pining(max_matches=max_matches)
        return
    from scripts._driver_sources import staged_source

    refs, load = staged_source(root, SB360, providers=["statsbomb"])
    for ref in refs[:max_matches] if max_matches is not None else refs:
        m = load(ref)
        yield m.provider, m.match_id, m.actions, m.frames, m.home_team_id, m.visible_area


def raw_files(
    provider: str, *, match_id: str | None = None, roles: Sequence[str]
) -> tuple[str, dict[str, pathlib.Path]] | None:
    """``(match_id, {role: local path})`` of one staged raw match with a file for every role in ``roles`` (the given
    match, else the first in stem order); None outside the data-test job, where the test takes its own pining
    download. A raw match without every role is refused (LookupError)."""
    root = staged_root()
    if root is None:
        return None
    from scripts._driver_sources import raw_build_paths, staged_raw_refs
    from scripts._raw_build import raw_role_files

    for ref in staged_raw_refs(root, RAW, provider=provider):
        if match_id is not None and ref.game != str(match_id):
            continue
        names = [f.rsplit("/", 1)[1] for f in ref.files]
        if len(raw_role_files(provider, names, roles)) == len(roles):
            return ref.game, raw_build_paths(root, RAW, ref, roles=roles)
        if match_id is not None:
            break
    raise LookupError(f"no staged raw {provider} match{'' if match_id is None else ' ' + match_id} with {list(roles)}")


def raw_json(provider: str, match_id: str, role: str):
    """One match's raw JSON ``role`` file (e.g. the Gradient Sports ``events``), decoded: the staged raw file in the
    data-test job (`raw_files`), or the pining download with the owner token elsewhere (owner ruling 79)."""
    import json

    staged = raw_files(provider, match_id=str(match_id), roles=(role,))
    if staged is not None:
        return json.loads(staged[1][role].read_text(encoding="utf-8"))
    import tempfile

    from scripts import _loader_pining as loader

    with tempfile.TemporaryDirectory() as tmp:
        path = loader._download_to_temp(
            provider, str(match_id), role, loader._resolve_token(None), loader._base_url(), pathlib.Path(tmp)
        )
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
