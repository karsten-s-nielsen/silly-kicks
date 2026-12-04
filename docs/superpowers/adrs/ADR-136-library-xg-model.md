# ADR-136: The library ships open xG logic, not fitted weights

| Field | Value |
|---|---|
| **Date** | 2026-11-28 |
| **Status** | Accepted |
| **Deciders** | Karsten |

## Context

xT-GK v2 rewards its possession value with a calibrated per-shot xG (ADR-036). Until this release the xG came from the
lakehouse mart `fct_shot_xg` through an injected `xg_column`, and the library said that it ships no xG model. The owner
ruled that xT-GK reads no Databricks source (the library xG spec, decision X1), so the four xT-GK entry points needed an
xG that the repository can produce. The owner chose a library xG in two variants: a geometric variant that serves
events, and a shot-context variant that serves StatsBomb freeze frames and tracking frames (decision X2).

The only open fit data with shot freeze frames is StatsBomb open data. Its user agreement allows non-commercial use and
asks that published analysis states StatsBomb as the source and shows its logo (clause 1.4). The owner read the terms
and ruled "Repeatable logic, no shipped weights" (owner ruling 18, decision X6): the library ships the xG code and the
trainer pipeline; a fitted artifact stays in the private campaign bucket of the run that fitted it.

## Decision

`silly_kicks.xg` ships the xG logic: the shot scene (`shot_scenes_from_freeze_frames`, `shot_scenes_from_frames`), the
features, the model class `XGModel` (logistic or boosted, parameters-only and pickle-free, a fail-closed `load`), and
the enricher `add_xg` / `compute_xg`. No fitted weights ship: there is no default model, no `from_variant` and no Hub
repository. `scripts/train_xg.py` fits both variants on the men's senior StatsBomb open data, holds out the World Cup
2022 and every match of the staged tracking corpus, and writes the artifact to its run's private bucket. A run that uses
a model declares it as a campaign input, by run key, path and sha256.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Keep the injected lakehouse xG | no new code | a Databricks source for xT-GK | the owner ruled no Databricks source (X1) |
| B. Ship fitted weights | callers get an xG at once | redistributes a fit on StatsBomb data; weights gates, cards and Hub upkeep | the owner ruled no shipped weights after the terms (X6) |
| C. Ship the logic, fit privately (chosen) | repeatable from public code and public data; no redistributed fit | a caller fits before scoring | — |

## Consequences

### Positive

- xT-GK reads a library xG: `scripts/build_xtgk_cohort.py` scores the cohort with `add_xg` and the four entry points
  read its runs; no xT-GK script imports the Databricks loader.
- The xG is repeatable from the code: a second, independent `train_xg` run reproduces `n_rows` and `n_positive`
  exactly and `pr_auc` and `positive_rate` within the ADR-126 relative delta, and the per-shot label band checks the
  label against an independent count of the raw events (`scripts/validate_xg.py`). These replace the ADR-126 ship gate,
  because nothing ships.
- A penalty gets the penalty conversion rate of the fit data (a constant stored in the artifact); a shoot-out penalty
  gets the same constant.

### Negative

- A caller must fit a model before `add_xg` can score: the library has no default xG.
- The shot-context variant has no score where a shot has no usable scene (no freeze frame with a keeper, or an
  undetected keeper on a detection-aware provider). Its `xg` is NaN there, and the xT-GK reward leaves such a shot out
  of the cell count and the sum (owner ruling 16).
- Outputs of the two bundled models fit on StatsBomb's own xG (the dependence model and the win-probability model)
  differ when another xG, the library's among them, is passed as `xg_column`. Their docstrings and the win-probability
  model card say so.

### Neutral

- ADR-036: its "silly-kicks deliberately does not ship an xG" is amended for the logic (scene, features, model class,
  enricher, trainer). The `xg_column` port stays, and `add_xg` is now a library source for it. No fitted weights ship.
- ADR-085: the port pattern stays. The library gains a source for the xG that the caller fits; the PSxG stays injected
  (the library ships no PSxG model).
- ADR-110 (the library ships raw primitives) is cited, not amended: the xG is a primitive of the library; a fit is the
  caller's.

## Related

- **Specs:** `docs/superpowers/specs/2026-11-23-library-xg-model-design.md`
- **ADRs:** amends ADR-036 (the xG it does not ship) and ADR-085 (the xG source of its port); cites ADR-110, ADR-126,
  ADR-131
- **External references:** the StatsBomb Public Data User Agreement (clause 1.4); `NOTICE`

## Notes

The validation memo with the measured numbers, the artifact's checksums and its run key is
`docs/research/xg_model/README.md`, written from the research runs of the release.
