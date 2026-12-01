"""The DFL position-parse oracle at production scale (refit spec 5.8b and 9): every idsse match of the pining cache,
parsed by the reference and by the live ``parse_dfl_tracking``. It runs on the DGX (the pining cache stays off HF):

    python -m scripts.oracles.run_oracle --oracle dfl_positions --dataset idsse --data-root ~/pining_cache \\
        --store <store> --run-all

A unit is one match folder ``<data-root>/idsse/<DFL match id>/`` holding ``idsse_<id>_tracking.xml`` and
``idsse_<id>_metadata.xml`` (the pining cache layout).
"""

from __future__ import annotations

from pathlib import Path


def _files(folder: Path) -> tuple[Path, Path]:
    return folder / f"idsse_{folder.name}_tracking.xml", folder / f"idsse_{folder.name}_metadata.xml"


def refs(ctx) -> list[str]:
    from scripts._driver_sources import dataset_dir

    root = dataset_dir(ctx.data_root, ctx.params["dataset"])
    return sorted(p.name for p in root.iterdir() if p.is_dir() and all(f.is_file() for f in _files(p)))


def load(ref, ctx) -> tuple:
    """``(unit, positions path, match info, bare match id)``."""
    from scripts._driver_sources import dataset_dir
    from silly_kicks.providers.sportec import parse_dfl_match_info

    positions, info = _files(dataset_dir(ctx.data_root, ctx.params["dataset"]) / str(ref))
    return str(ref), str(positions), parse_dfl_match_info(str(info)), str(ref).removeprefix("DFL-MAT-")


def old(unit, positions, match_info, match_id):
    from tests.oracles._reference.dfl_positions import parse_dfl_tracking_reference

    return parse_dfl_tracking_reference(positions, match_info=match_info, match_id=match_id)


def new(unit, positions, match_info, match_id):
    from silly_kicks.providers.sportec import parse_dfl_tracking

    return parse_dfl_tracking(positions, match_info=match_info, match_id=match_id)
