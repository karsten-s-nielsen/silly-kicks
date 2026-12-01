"""The research re-runs read the models that commit 3 adopts (refit 4.144.0).

A re-run records, in its output's input contract (``input_contract.models``, `scripts._research_models`), each model
file it read: the model name, the file, its sha256 and the file's adopted path in the repository
(``adopted_path``). `check(research_outputs, adopted_tree)` compares each recorded file with the adopted one:
byte-equal, except ``metrics.json``, compared field by field without the fields ``adopt`` rewrites
(`ADOPT_WRITTEN_METRICS`). Exit code 1 on any mismatch; the release checks run it before the model commit.

    python -m scripts.hf_jobs.check_research_models <research outputs dir> <adopted tree>
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

#: The ``metrics.json`` fields ``adopt`` rewrites when it adopts a bundle: ``_finalize``
#: (`scripts._corpus_identity.canonical_probe_ids`: the probe sample's canonical ids) and ``_bundle``
#: (`scripts._corpus.rehydrate_public_corpus_ids`: a public bundle's explicit corpus ids). Every other field of the
#: re-run's file must equal the adopted one.
ADOPT_WRITTEN_METRICS = ("corpus_match_ids", "probe_sample_matches", "probe_sample_in_training_folds")


@dataclasses.dataclass(frozen=True)
class Mismatch:
    output: str
    model: str
    adopted_path: str
    reason: str


def metrics_equal_but_adopt_fields(fresh: dict, adopted: dict) -> bool:
    """True when the two ``metrics.json`` documents are equal apart from `ADOPT_WRITTEN_METRICS`."""

    def strip(d: dict) -> dict:
        return {k: v for k, v in d.items() if k not in ADOPT_WRITTEN_METRICS}

    return strip(fresh) == strip(adopted)


def _recorded(research_outputs: Path) -> list[tuple[Path, dict]]:
    """Every (output file, model record) a research output's input contract names."""
    out = []
    for f in sorted(research_outputs.rglob("*.json")):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        models = (doc.get("input_contract") or {}).get("models") if isinstance(doc, dict) else None
        for rec in models or []:
            if isinstance(rec, dict) and rec.get("sha256") not in (None, "bundled"):  # a name-only entry: no re-run
                out.append((f, rec))
    return out


def check(research_outputs: Path, adopted_tree: Path) -> list[Mismatch]:
    """The recorded model files that the adopted tree does not hold (see the module docstring)."""
    mismatches: list[Mismatch] = []
    for f, rec in _recorded(Path(research_outputs)):
        path = rec.get("adopted_path")
        if not path:
            mismatches.append(Mismatch(str(f), rec["model"], "", f"{rec.get('file')}: no adopted_path recorded"))
            continue
        adopted = Path(adopted_tree) / path
        if not adopted.is_file():
            mismatches.append(Mismatch(str(f), rec["model"], path, "absent from the adopted tree"))
            continue
        data = adopted.read_bytes()
        if hashlib.sha256(data).hexdigest() == rec["sha256"]:
            continue
        if adopted.name == "metrics.json" and "metrics" in rec:  # the re-run kept the fresh document
            if metrics_equal_but_adopt_fields(rec["metrics"], json.loads(data)):
                continue
        mismatches.append(Mismatch(str(f), rec["model"], path, "the adopted file differs from the one the re-run read"))
    return mismatches


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(__doc__)
        return 2
    found = check(Path(args[0]), Path(args[1]))
    for m in found:
        print(f"MISMATCH {m.adopted_path or '?'} ({m.model}, from {m.output}): {m.reason}")
    print(f"{len(found)} mismatch(es)")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
