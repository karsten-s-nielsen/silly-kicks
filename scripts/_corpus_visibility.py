"""Shared consume-time corpus-visibility pre-flight for the ghost-GK trainer.

Single source for the "a detection-aware shard must not have discarded its ``visibility`` flag" rule
at consume time (``docs/PRIVATE_CONSUMERS.md``). The build-time guard
(``materialize_tc3_frames._guard_provider_frames``) is the primary defense, but a corpus can predate it
or be hand-assembled, so the trainer re-checks here before the expensive extraction. Kept out of
``train_ghost_gk.py`` so the check is importable and unit-testable without loading the trainer's argparse
surface; ``train_ghost_gk`` re-imports it under the same name (the re-import is load-bearing, spec 7.1).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    import pandas as pd


def validate_corpus_visibility(provider_by_path: dict[Path, str]) -> None:
    """Fail BEFORE extraction on a detection-aware shard whose ``visibility`` was discarded.

    The build-time guard (``materialize_tc3_frames._guard_provider_frames``) is the primary defense,
    but a corpus can predate it or be hand-assembled, so the trainer re-checks at consume time -- the
    same class of pre-flight as :func:`validate_corpus_providers`, one stage earlier than the per-frame
    :func:`keeper_detection_mask` (which fires only after the expensive extraction).

    Reads parquet ``null_count`` METADATA (zero data pages) for EVERY detection-aware shard, so a
    MIXED corpus (one tail-kloppy shard among good ones) is caught, not just a systematic one. Raises
    the shared remedy message (rebuild via ``silly_kicks.bridge``); also raises if a detection-aware
    shard dropped the ``visibility`` column entirely (M2, consume side). A shard whose statistics are
    unavailable falls back to reading the one column.
    """
    from silly_kicks.tracking import DETECTION_AWARE_PROVIDERS

    for path, provider in provider_by_path.items():
        if provider not in DETECTION_AWARE_PROVIDERS:
            continue
        _check_shard_visibility(path, provider)


def _raise_discarded(path: Path, provider: str, visibility: pd.Series | None = None) -> NoReturn:
    """Raise the library's detection-discarded error (``tracking.assert_detection_aware_visibility``) for one shard,
    the shard's name first. ``visibility`` is the all-null column when it was read; the statistics path reads no
    column and passes none (an empty series raises the same error). Every caller's provider is detection-aware."""
    import pandas as pd

    from silly_kicks.tracking import assert_detection_aware_visibility

    try:
        assert_detection_aware_visibility(
            pd.Series([], dtype=object) if visibility is None else visibility, provider=provider
        )
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    raise AssertionError(f"{path.name}: provider {provider!r} is not detection-aware")


def _check_shard_visibility(path: Path, provider: str) -> None:
    """One detection-aware shard, under the dataset read gate (`scripts._dataset_reads`): the footer read
    holds a slot, and the no-statistics fallback reads the whole file."""
    import pyarrow.parquet as pq

    from scripts import _dataset_reads
    from scripts._parquet_bytes import table_from_parquet_bytes

    with _dataset_reads.read_slot():
        pf = pq.ParquetFile(path)
        if "visibility" not in pf.schema_arrow.names:
            raise ValueError(
                f"{path.name}: provider {provider!r} carries a detection flag, but the shard has NO "
                "`visibility` column -- the pipeline dropped it. Build these frames with "
                f"silly_kicks.ingest.{provider} and silly_kicks.bridge.to_frames instead (ADR-069)."
            )
        meta = pf.metadata
        num_rows = meta.num_rows
        if num_rows == 0:
            return  # an empty shard is not a discarded-flag signal
        # Flat tc3 schema: arrow field order == parquet leaf-column order.
        col_idx = pf.schema_arrow.names.index("visibility")
        null_count = 0
        stats_ok = True
        for rg in range(meta.num_row_groups):
            stats = meta.row_group(rg).column(col_idx).statistics
            nc = getattr(stats, "null_count", None) if stats is not None else None
            if nc is None:
                stats_ok = False
                break
            null_count += nc
        if not stats_ok:
            # No usable metadata -> read the one column and decide honestly (rare path). From the WHOLE file
            # (one sequential read, this slot reused), never a range read on a mounted path.
            vis = (
                table_from_parquet_bytes(_dataset_reads.read_bytes(path), columns=["visibility"])
                .column("visibility")
                .to_pandas()
            )
            if vis.isna().all():
                _raise_discarded(path, provider, vis)
            return
        if null_count == num_rows:  # the statistics say all null: the column itself is not read
            _raise_discarded(path, provider)
