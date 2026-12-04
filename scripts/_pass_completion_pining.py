"""Owner-tier cross-check of the pass-completion trainer (TF-54b) on the staged EVENTS corpus.

The weights it writes are NOT guaranteed public or redistributable (the corpus is the owner-tier pining
``statsbomb`` provider, a PRIVATE women's corpus -- not the public men's WC2022 the bundled default uses), so they
MUST NOT be bundled or published.

An ADR-128 pipeline (refit 4.144.0, the HF move): it reads the staged ``events_corpus`` (the pining corpus staged
once, events only), never the pining client: one unit per match (its finite-coordinate pass rows), then the fit
(``train_pass_completion.fit_bundle``: the out-of-fold metrics, the pooled fit, the model files and the card). The
module keeps its name: the campaign rows and the staging roster name it. Usage:
  python -m scripts._pass_completion_pining --dataset events_corpus [--providers statsbomb] \
      [--max-per-provider N] [--match-ids-json FILE] --run-all --out <DIR>
"""

from __future__ import annotations

import json
import pathlib
import warnings

import pandas as pd

from scripts._stages import FileSet, ItemStage, Param, Pipeline, Stage, main


def _providers(params) -> list[str]:
    return [p for p in str(params["providers"]).split(",") if p]


def _pin(params) -> dict | None:
    """The ``--match-ids-json`` pin, ``{provider: [ids]}`` (None: every staged match of the providers)."""
    pin = params["match_ids_json"]
    return json.loads(pathlib.Path(pin).read_text(encoding="utf-8")) if pin else None


def _refs(ctx):
    from scripts._driver_sources import staged_source

    # EVENTS ONLY: PassCompletionModel is event-only, and the events corpus's shard IS the actions.
    return staged_source(
        ctx.data_root,
        ctx.params["dataset"],
        providers=_providers(ctx.params),
        match_ids=_pin(ctx.params),
        max_per_provider=ctx.params["max_per_provider"],
        events_only=True,
    )[0]


def _load(ref, ctx):
    from scripts._driver_sources import staged_load

    return staged_load(ctx.data_root, ctx.params["dataset"], ref, events_only=True)


def _work(item, ctx) -> pd.DataFrame:
    from scripts.train_pass_completion import pass_rows_for_match

    return pass_rows_for_match(item.actions, item.match_id)


def _reduce(results, ctx) -> pd.DataFrame:
    """The per-match pass rows in sorted key order."""
    from scripts._stages import combine_frames
    from scripts.train_pass_completion import _SHARD_COLUMNS

    frames = [results[k] for k in sorted(results)]
    return combine_frames(frames, ids=("game_id",)) if frames else pd.DataFrame(columns=_SHARD_COLUMNS)


def _fit(key, ctx) -> FileSet:
    from scripts._partition import pipeline_manifest_fields
    from scripts.train_pass_completion import fit_bundle

    # Footgun guard: these weights are NOT guaranteed public. The bundled default must be
    # public-corpus-trained (the redistributability contract), so name the trap loudly here.
    warnings.warn(
        "Training on the owner-tier events corpus: these weights are NOT guaranteed public/redistributable and "
        "MUST NOT be bundled or published. The pining 'statsbomb' provider is a PRIVATE women's corpus, not the "
        "public men's WC2022 the bundled default uses -- train the default with scripts.train_pass_completion.",
        stacklevel=2,
    )
    label = "pining:" + ",".join(_providers(ctx.params))  # the corpus's origin: the staged pining corpus
    return FileSet(
        fit_bundle(
            ctx.upstream("extract"), prov=dict(ctx.prov), corpus_label=label,
            extra=pipeline_manifest_fields(ctx, "extract"),
        )
    )  # fmt: skip


def _declare(params) -> dict:
    from silly_kicks.expected_passing import PASS_COMPLETION_TRAINING  # the public record (S215)

    return {
        "model": "PassCompletionModel",
        "feature_names": list(PASS_COMPLETION_TRAINING.feature_names),
        # The pin's CONTENT, not only its path: a rewritten pin file under the same path is a new selection.
        "match_ids": {k: sorted(map(str, v)) for k, v in sorted((_pin(params) or {}).items())},
    }


PIPELINE = Pipeline(
    name="pass_completion_events",
    module="scripts._pass_completion_pining",
    params=(
        Param("dataset", str, required=True, help="the staged events corpus (scripts/hf_jobs/datasets.toml)"),
        Param("providers", str, "statsbomb", help="comma-separated providers"),
        Param("max_per_provider", int, None, help="the first N matches per provider (stem order)"),
        Param("match_ids_json", str, None, help='JSON {"statsbomb": ["3869685", ...]} pinning the matches'),
    ),
    stages=(
        ItemStage(
            name="extract",
            refs=_refs,
            key=lambda ref: ref.key,
            load=_load,
            work=_work,
            reduce=_reduce,
            # The selection joins the token: the stage's reduce (the pooled pass rows) is reused whenever it matches.
            params=("providers", "max_per_provider", "match_ids_json"),
            declare=_declare,
            uses_dataset=True,
        ),
        Stage(
            name="fit",
            units=lambda ctx: ["only"],
            work=_fit,
            needs=("extract",),
            params=("providers", "max_per_provider", "match_ids_json"),
            reduce=lambda r, ctx: r["only"],
        ),
    ),
    output="fit",
)


if __name__ == "__main__":
    raise SystemExit(main(PIPELINE))
