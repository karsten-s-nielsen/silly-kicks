"""The checks on the files of a trained tracking model that each ``save`` and ``load`` makes (ADR-016)."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

from silly_kicks.tracking import _geometry as _geo


def _sha256(file: Path) -> str:
    """The hash of ``file``. A JSON file counts with LF line ends, so its hash is the same on each platform."""
    raw = file.read_bytes()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n") if file.suffix == ".json" else raw).hexdigest()


def write_sums(path: Path, names: Sequence[str]) -> None:
    """Write ``SHA256SUMS`` for the files ``names`` of the folder ``path``."""
    with open(path / "SHA256SUMS", "w", newline="\n") as f:
        f.writelines(f"{_sha256(path / name)}  {name}\n" for name in names)


def verify_sums(path: Path, error_cls: type[Exception]) -> None:
    """Refuse a folder with no ``SHA256SUMS``, or with a file that its line does not match."""
    sums = path / "SHA256SUMS"
    if not sums.exists():
        raise error_cls(f"SHA256SUMS not found in {path}")
    for line in filter(None, map(str.strip, sums.read_text().splitlines())):
        expected, name = line.split("  ", 1)
        if (actual := _sha256(path / name)) != expected:
            raise error_cls(f"Integrity check failed for {name}: expected {expected}, got {actual}")


def require_same_pitch(metadata: Mapping, error_cls: type[Exception]) -> None:
    """Refuse a model that was trained on another pitch size: each goal-relative feature would be wrong.

    An artifact from before ADR-050 records no size and passes.
    """
    length, width = metadata.get("pitch_length"), metadata.get("pitch_width")
    if length is not None and (length != _geo.PITCH_LENGTH or width != _geo.PITCH_WIDTH):
        raise error_cls(
            f"Pitch-dimension mismatch: model trained on {length}x{width} m, library is "
            f"{_geo.PITCH_LENGTH}x{_geo.PITCH_WIDTH} m. Goal-relative features would be skewed; "
            "refusing to load (retrain required)."
        )
