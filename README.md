# Silly Kicks

![The Modern SPADL Analyst vs The Chief SPADL Evaluator & Classifier](https://raw.githubusercontent.com/karsten-s-nielsen/silly-kicks/main/assets/silly-kicks.jpg)
<sup>Comic by NanoBanana &mdash; inspired by Monty Python's <em>Ministry of Silly Walks</em></sup>

[![CI](https://github.com/karsten-s-nielsen/silly-kicks/actions/workflows/ci.yml/badge.svg)](https://github.com/karsten-s-nielsen/silly-kicks/actions/workflows/ci.yml)

*The Ministry requires that all football actions be properly classified and valued.*

**silly-kicks** is a Python library for objectively quantifying the impact of
individual actions performed by football players using event stream data.

It is an independently maintained successor to
[socceraction](https://github.com/ML-KULeuven/socceraction), originally
developed by Tom Decroos and Pieter Robberechts at KU Leuven. Built under the
MIT license with full attribution preserved.

## Features

- **SPADL** -- Soccer Player Action Description Language: a unified schema for
  on-ball actions with dedicated DataFrame converters for StatsBomb, Wyscout,
  Opta, Sportec / IDSSE Bundesliga, Metrica Sports, Gradient Sports, and SkillCorner
  — plus a kloppy gateway for raw-provider-data consumers (StatsBomb, Sportec, Metrica)
- **Tracking** -- 20-column long-form per-frame schema parallel to SPADL. The frames of
  Sportec / IDSSE Bundesliga, Gradient Sports and SkillCorner come from the typed tables
  of the ingest readers (`silly_kicks.bridge.to_frames`, ADR-145). Metrica has a native
  adapter, and a kloppy gateway (Metrica + SkillCorner) serves raw-TrackingDataset
  consumers. Key capabilities: action-to-frame linkage,
  frame preprocessing (smoothing, interpolation, velocities), GK identification,
  defensive-line geometry, ball-carrier inference, and 40+ tracking-aware
  action-context features for HybridVAEP integration including pitch control
  (Spearman / Fernández-Bornn / Voronoi), GK influence primitives (GKDV
  Layer 1), pressure (three published methods), pre-shot GK position/angles,
  pre-action movement, off-ball runs, line-break detection (threshold + Ward
  clustering), and team shape envelope. Full feature inventory in the
  [CHANGELOG](CHANGELOG.md).
- **VAEP** -- Valuing Actions by Estimating Probabilities: a framework for
  quantifying the value of individual actions
- **Atomic SPADL** -- continuous (non-discretized) action representation
- **xT** -- Expected Threat with a pluggable transition family (Singh counts /
  KDE-smoothed) and value iteration on a variable-resolution grid, plus a
  held-out transition-NLL evaluator
- **xT-GK** -- goalkeeper-distribution value: `xtgk/` is a pressure-stratified possession-value
  surface `V(z, p)` and the metric built on it (v2; v1 is retired, ADR-121)
- **GKDV** -- GK Deterrent Value: counterfactual valuation of keeper *positioning*
  against a league-average "ghost" keeper in the same frame state
- **Causal** -- a propensity-score matching harness (ATT/ATNT with Abadie-Imbens standard errors)
  used to validate feature claims rather than assert them. Adds **no new dependency** -- pure
  numpy/scikit-learn, no R -- which is not the same as dependency-free
- **Feature glossary** -- a machine-readable registry of every derived column the
  library emits, CI-gated for completeness and linked to `NOTICE` attributions
- **Providers** -- raw-data parse ports (bytes → bronze → converter input). **Two** so far:
  Sportec/DFL (behind the `[parse-dfl]` extra), and StatsBomb lineups → keeper appearances, with the
  direction and the seen area of the SB360 records (no extra)
- **Ingest** -- one typed format at ingestion: `read_<provider>_match` reads DFL, Gradient Sports,
  SkillCorner, StatsBomb and Wyscout files into typed Arrow tables (Wyscout also has
  `read_wyscout_matches`); each table passes four checks (schema, code domain, key and id form)
  before it is returned (ADR-142). pyarrow is a core dependency
- **Calibration** -- an Optuna harness that *recommends* tuned defaults and never
  changes library constants

## Installation

```bash
pip install silly-kicks
```

Requires Python 3.10 or later.

With optional provider support:

```bash
pip install "silly-kicks[kloppy,xgboost]"
```

## Quick Start

The examples read one public match that this repository holds (SkillCorner Open Data).
Run them from the root of a clone. Each example runs on its own, with no token and no
download.

```python
from silly_kicks.bridge import to_actions, to_frames
from silly_kicks.ingest.skillcorner import read_skillcorner_match
from silly_kicks.spadl import add_names
from silly_kicks.tracking.features import add_action_context

folder = "tests/datasets/skillcorner/open_1886347/1886347_"
match = read_skillcorner_match(
    folder + "match.json",
    folder + "tracking_extrapolated_cut.jsonl",
    events_path=folder + "dynamic_events.csv",
)

# Events: one row for each action, with the names of its type, result and body part
actions = add_names(to_actions(match.tables))
print(actions[["time_seconds", "player_id", "type_name", "result_name"]].head())

# Tracking: this file holds the first 10 minutes of each period
early = actions[actions["time_seconds"] < 600]
early = add_action_context(early, to_frames(match.tables))
# Meters to the nearest opponent: at 1 the player is under pressure, at 10 the player is free
print(early[["type_name", "nearest_defender_distance"]].dropna().head())
```

## VAEP Workflow

The full pipeline: convert provider events to SPADL, train a VAEP model, and
rate individual actions.

```python
from silly_kicks.bridge import to_actions
from silly_kicks.ingest.skillcorner import read_skillcorner_match
from silly_kicks.vaep import VAEP

# 1. Convert provider events to SPADL
folder = "tests/datasets/skillcorner/open_1886347/1886347_"
match = read_skillcorner_match(
    folder + "match.json",
    folder + "tracking_extrapolated_cut.jsonl",
    events_path=folder + "dynamic_events.csv",
)
actions = to_actions(match.tables)
game = match.tables["metadata"].to_pandas().iloc[0]

# 2. Train a VAEP model. One match shows the steps; a useful model needs many matches
# (needs the extra: pip install "silly-kicks[xgboost]")
model = VAEP(nb_prev_actions=3)
features = model.compute_features(game, actions)
labels = model.compute_labels(game, actions)
model.fit(features, labels, learner="xgboost", random_state=42)

# 3. Rate actions
# vaep_value above 0: the action helped the team. Below 0: it hurt the team
ratings = model.rate(game, actions)
print(ratings[["offensive_value", "defensive_value", "vaep_value"]].head())
```

### Hybrid-VAEP

Standard VAEP includes the action's result (success/fail) as a feature, which
creates information leakage. HybridVAEP removes result information from the
current action while preserving it for previous actions.

```python
from silly_kicks.vaep import HybridVAEP

# HybridVAEP removes result leakage from current-action features
model = HybridVAEP(nb_prev_actions=3)
# Same fit/rate API as standard VAEP
```

### Multi-Provider Support

All converters share the same output schema, so downstream code works
identically regardless of the data provider. A reader takes the files of a provider,
and `silly_kicks.bridge.to_actions` makes the actions. A converter takes a table that
you hold.

| Provider | Reader of the files | Converter of a table |
|---|---|---|
| StatsBomb | `silly_kicks.ingest.statsbomb` | `silly_kicks.spadl.statsbomb` |
| Wyscout | `silly_kicks.ingest.wyscout` | `silly_kicks.spadl.wyscout` |
| SkillCorner | `silly_kicks.ingest.skillcorner` | `silly_kicks.spadl.skillcorner` |
| Gradient Sports | `silly_kicks.ingest.gradientsports` | `silly_kicks.spadl.gradientsports` |
| Sportec / DFL | `silly_kicks.ingest.dfl` | `silly_kicks.spadl.sportec` |
| Opta, Metrica | | `silly_kicks.spadl.opta`, `silly_kicks.spadl.metrica` |

## Architecture

Open [`docs/c4/architecture.html`](docs/c4/architecture.html) in a browser to explore the C4 architecture diagrams (System Context, Containers).

## Attribution

This project incorporates academic methodologies from the soccer-analytics
literature. See [NOTICE](NOTICE) for full bibliographic citations and
third-party library acknowledgements.

silly-kicks builds on the foundational research by the KU Leuven Machine
Learning Research Group. If you use this library in academic work, please cite
the original papers:

```bibtex
@inproceedings{Decroos2019VAEP,
  title     = {Actions Speak Louder than Goals: Valuing Player Actions in Soccer},
  author    = {Tom Decroos and Lotte Bransen and Jan Van Haaren and Jesse Davis},
  booktitle = {Proceedings of the 25th ACM SIGKDD International Conference
               on Knowledge Discovery \& Data Mining},
  pages     = {1851--1861},
  year      = {2019},
  doi       = {10.1145/3292500.3330758}
}

@inproceedings{Decroos2020AtomicSPADL,
  title     = {Interpretable Prediction of Goals in Soccer},
  author    = {Tom Decroos and Jesse Davis},
  booktitle = {Proceedings of the AAAI-20 Workshop on Artificial Intelligence
               in Team Sports},
  year      = {2020}
}
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, coding standards,
and PR process. Open items and planned work are tracked in [TODO.md](TODO.md).

## License

MIT License. See [LICENSE](LICENSE) for details.
