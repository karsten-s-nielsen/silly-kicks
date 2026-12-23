# ADR-149: Each release reads the Hub commit that it was tested with

| Field | Value |
|---|---|
| **Date** | 2026-12-19 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen (owner): pin the Hub revision from this release on. The supervisor of the cycle: the order of the uploads and the commit that holds the new ids. |
| **Amends** | none |

## Context

The library loads seven models from the Hugging Face Hub with `from_hub()`. Up to 4.159.0, each read took the newest
commit of the repo (`main`). So an upload changed the weights of every installed release, with no change of the
installed code. A release that was tested with one set of weights served another set after the next refit, and its
feature contract (ADR-050) could not see it when the columns stayed the same.

A refit of this cycle fits each of the seven models again, on new frames and new DFL times. Each upload would reach
every installed release through `main`.

## Decision

Each `from_hub()` of the library reads the Hub commit that the release names for its repo. A caller's `revision` wins.
A repo that the release does not name reads `main`.

### The map

The private module `silly_kicks/_hub_revisions.py` holds:

- `HUB_REVISIONS`: a read-only map from a repo id to a 40-character commit id. It holds the nine repos that a
  `from_hub` of the library loads: `ghost-gk-v1`, `ghost-gk-sweeper-v1`, `ghost-gk-sweeper-position-only-v1`,
  `ghost-outfield-v1`, `ghost-outfield-position-only-v1`, `xcross-attempt-v1`, `xcross-attempt-position-only-v1`,
  `xshot-occurrence-v1` and `xshot-occurrence-position-only-v1` (each under `silly-kicks/`).
- `revision_for(repo_id, revision=None)`: the caller's `revision`, else the pinned commit, else `None` (`main`).

The four `from_hub` (`GhostGkModel`, `XCrossAttemptModel`, `XShotOccurrenceModel`, `GhostOutfieldModel`) pass
`revision_for(repo_id, revision)` to their download. `GhostOutfieldModel.from_hub` had the keyword already; its default
changes from `main` to the pin.

The two xShot repos joined the map on 2026-12-22, because `from_variant` names their models again (ADR-146, the note of
that day).
One `hub:` repo of the manifest stays out of the map, with its reason in the test: `silly-kicks/xsuccess-v1` (no Hub
read of the library loads it). It reads `main`.

### The read-back of an upload

A script that reads an upload back must read the new weights. With the pin it would load the pinned, old commit and
pass on the wrong weights. So each such read passes `revision="main"`: the four `scripts/publish_*.py`, the check after
an upload in `scripts/hf_jobs/adopt.py`, and `scripts/validate_hub_variants.py`. `tests/scripts/test_hub_read_back.py`
finds each `from_hub` call of these scripts and fails a read-back with no revision.

### The order of the uploads and the commit

1. The release's code commit holds the map at the heads that its tests read.
2. A refit uploads each model first. Each upload is the owner's gate.
3. After the last upload, one `HfApi().model_info(repo)` read per repo gives its new head.
4. The commit that holds the new weights holds the map with the new ids. So the release reads exactly the weights that
   its gates checked.

If an upload is made a second time after a review finding, its repo gets a new head, and the map takes the head of the
last upload. An older head stays on the Hub, and no release names it.

### The test of the map

`tests/test_hub_revisions.py` keeps the map equal to the live `hub:` repos of `docs/artifacts/manifest.toml` less the
one with a reason. It reads the manifest by lines, because `tomllib` is in Python 3.11 and later and the package
supports 3.10. Each library read is tested to pass the pin, and a caller's `revision` is tested to win.

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Keep reading `main` | no map to keep | an upload changes the weights of every installed release | a release must serve the weights that it was tested with |
| B. A new repo for each refit | no pin needed | the repo names change at each refit; the cards and the readers move | more names, the same effect as a pin |
| C. A pin in each `from_hub` default, written by hand | no new module | seven places to change at each refit; no single test of the set | one map is one place and one test |
| D. One private map, a caller's revision first (chosen) | one place; a test keeps it equal to the manifest; a caller can still read `main` | the map changes with each refit commit | — |

## Consequences

### Positive

- An upload does not change the weights of an installed release.
- The commit of the weights is part of the release, as the bundled weights are.

### Negative

- The map changes with each refit. A refit commit that forgets it serves the old weights; the order above and the test
  keep the two in step.
- **A pinned commit must stay on the Hub.** A squash of a repo's history or a delete of a repo makes each pinned read
  fail loud (the commit is not found). It does not change the weights in silence.

### Neutral

- 4.159.0 and older keep reading `main`, so an upload still reaches them. Each upload gate question says so.

## Related

- **Specs:** `docs/superpowers/specs/2026-12-18-bridge-repairs-actions-times-design.md`
- **ADRs:** ADR-011, ADR-050, ADR-088 (the publish seam)
- **Code:** `silly_kicks/_hub_revisions.py`
- **Tests:** `tests/test_hub_revisions.py`, `tests/scripts/test_hub_read_back.py`,
  `tests/scripts/hf_jobs/test_publish_verify.py`
