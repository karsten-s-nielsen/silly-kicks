"""The SkillCorner Open Data snapshot: A-League 2024/25, MIT licence (owner ruling 27, refit 4.144.0).

A staged private HF snapshot of the public SkillCorner Open Data at a pinned git commit, in the repository's layout:
``matches.json`` (the listing) and, per match, ``matches/<id>/<id>_match.json``, ``<id>_dynamic_events.csv`` and
``<id>_tracking_extrapolated.jsonl``. Every file is read whole under the dataset read gate. Every match of the
snapshot is public, so the listing is the public tier the research scripts cite (before, they took the matches the
pining API marked ``visibility == "public"``).
"""

from __future__ import annotations

import dataclasses
import io
from pathlib import Path

import pandas as pd

#: The tracking columns the research reads.
TRK_COLS = ("frame", "period", "ball_data", "possession", "player_data")


def _trk_schema():
    import pyarrow as pa

    return pa.schema(
        [
            ("frame", pa.int64()),
            ("period", pa.int64()),
            (
                "ball_data",
                pa.struct([("x", pa.float64()), ("y", pa.float64()), ("z", pa.float64()), ("is_detected", pa.bool_())]),
            ),
            ("possession", pa.struct([("player_id", pa.int64()), ("group", pa.string())])),
            (
                "player_data",
                pa.list_(
                    pa.struct(
                        [
                            ("x", pa.float64()),
                            ("y", pa.float64()),
                            ("player_id", pa.int64()),
                            ("is_detected", pa.bool_()),
                        ]
                    )
                ),
            ),
        ]
    )


@dataclasses.dataclass(frozen=True)
class ScOpenRef:
    """One match of the snapshot and its place in the listing (``index`` 0 is the first match)."""

    match_id: int
    index: int

    @property
    def key(self) -> tuple[str, str]:
        return ("skillcorner", str(self.match_id))

    @property
    def files(self) -> tuple[str, str, str]:
        m = self.match_id
        return (
            f"matches/{m}/{m}_match.json",
            f"matches/{m}/{m}_dynamic_events.csv",
            f"matches/{m}/{m}_tracking_extrapolated.jsonl",
        )


def snapshot_refs(root) -> list[ScOpenRef]:
    """Every match of the snapshot's ``matches.json``, in its order."""
    from scripts._driver_sources import read_dataset_json

    return [ScOpenRef(int(m["id"]), i) for i, m in enumerate(read_dataset_json(Path(root) / "matches.json"))]


def load_snapshot_match(root, ref: ScOpenRef):
    """``(meta, dynamic events, tracking table)`` of one match: the tracking JSONL parsed with the explicit schema
    (fields beyond it ignored) and projected to `TRK_COLS`. A gzipped tracking file is refused."""
    import pyarrow.json as pj

    from scripts._driver_sources import read_dataset_bytes, read_dataset_json

    root = Path(root)
    meta = read_dataset_json(root / ref.files[0])
    ev = pd.read_csv(io.BytesIO(read_dataset_bytes(root / ref.files[1])), low_memory=False)
    raw = read_dataset_bytes(root / ref.files[2])
    if raw[:2] == b"\x1f\x8b":
        raise RuntimeError(f"{ref.match_id}: gzipped tracking not handled")
    table = pj.read_json(
        io.BytesIO(raw),
        read_options=pj.ReadOptions(block_size=1 << 24),
        parse_options=pj.ParseOptions(explicit_schema=_trk_schema(), unexpected_field_behavior="ignore"),
    )
    return meta, ev, table.select(list(TRK_COLS))


# ---- the shared stages of the research pipelines -------------------------------------------------------------------


def refs_work(key, ctx) -> dict:
    from scripts._driver_sources import dataset_dir

    refs = snapshot_refs(dataset_dir(ctx.data_root, ctx.params["dataset"]))
    return {"refs": [dataclasses.asdict(r) for r in refs]}


def unit_refs(ctx) -> list[ScOpenRef]:
    return [ScOpenRef(**d) for d in ctx.upstream("refs")["refs"]]


def dataset_root(ctx) -> Path:
    from scripts._driver_sources import dataset_dir

    return dataset_dir(ctx.data_root, ctx.params["dataset"])


def unit_row(contribution: dict) -> pd.DataFrame:
    """A match unit's result as the one-row table an ItemStage stores: its listing index and its contribution as
    exact JSON (floats round-trip by repr)."""
    import json

    return pd.DataFrame({"index": [int(contribution["index"])], "payload": [json.dumps(contribution)]})


def units_in_order(results) -> list[dict]:
    """Every match unit's contribution, in listing order (the reduce of the research pipelines)."""
    import json

    rows = [results[k] for k in results if len(results[k])]
    return [json.loads(p) for t in sorted(rows, key=lambda t: int(t["index"].iloc[0])) for p in t["payload"]]
