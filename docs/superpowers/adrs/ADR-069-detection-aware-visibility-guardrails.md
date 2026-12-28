# ADR-069: Detection-aware provider visibility guardrails

| Field | Value |
|---|---|
| **Date** | 2026-08-24 |
| **Status** | Accepted |
| **Deciders** | Karsten Nielsen |
| **Amended by** | ADR-146 (2026-12-17): Gradient Sports is a detection-aware provider too; the two amendments below of 2026-12-19 and 2026-12-22: the two sweeper variants train on estimated keepers |

## Context

The ghost-GK model trains keeper *detection*, so its labels are valid only where the keeper was
actually observed. SkillCorner is the one bundled provider carrying a per-player detection flag
(`_DETECTION_AWARE_PROVIDERS = {"skillcorner"}`); every other bundled provider is fully observed by
construction (`_FULLY_OBSERVED_PROVIDERS = {"gradientsports", "sportec", "idsse", "metrica"}`). The
**native** `tracking.skillcorner` builder preserves the flag as `visibility`; the **kloppy** gateway
hard-codes `visibility=None`, which the contract treats as "detection discarded" — reading it as
"observed" would train ghost-GK on interpolator output (~80% of SkillCorner keeper positions are
extrapolated). `keeper_detection_mask` already encodes the rule (a detection-aware provider whose
`visibility` is entirely null RAISES; spec 4.3) and it is correct — it is what *caught* the bad data.

The rule fired **per-frame, inside the corpus pass**. During the position-only cycle a `clean_cache`
held 10 SkillCorner games, all kloppy-built (all-null `visibility`), grouped at corpus positions
72–81; the ghost run reached them last, `keeper_detection_mask` raised on each, and `for_each`'s
3-consecutive-failure backstop aborted at absolute game 74/81 — an hour in, with an ordering-dependent
message. The pre-flight `validate_corpus_providers` validated provider *classification* but not that a
detection-aware provider's frames actually *carry* visibility, so a stale/kloppy corpus passed the
pre-flight and failed deep in extraction.

## Decision

A **visibility-usability contract for detection-aware providers**, enforced at two layers around one
shared rule, failing **loud** with the native-rebuild remedy — never silently excluding. The taxonomy
+ rule move to a neutral private module `tracking/_provider_visibility.py`; `keeper_detection_mask`,
the tc3 materializer (build-time, Layer 1), and the ghost trainer (consume-time pre-flight, Layer 2)
all route through it.

- **Shared rule** `assert_detection_aware_visibility(visibility, *, provider)` — raises iff
  `provider in _DETECTION_AWARE_PROVIDERS and visibility.isna().all()` (empty raises too, matching the
  original `keeper_detection_mask` semantics — no `len()` guard). `keeper_detection_mask` delegates;
  the raise trigger and returned mask are preserved, only the message is unified (provider-generic,
  since it is now surfaced from three sites where a `keeper_detection_mask:` prefix would mislead).
- **Layer 1 (build-time):** `materialize_tc3_frames._guard_provider_frames(frames, provider)`, called
  by `_work` before it returns frames, so a detection-discarding shard is never written. Requires the
  `visibility` column present (a dropped column is a discarding regression too) and non-all-null.
- **Layer 2 (consume-time):** `train_ghost_gk.validate_corpus_visibility(provider_by_path)`, called in
  the discovery pre-flight after `validate_corpus_providers`, reads parquet `null_count` **metadata**
  (zero data pages) for **every** detection-aware shard — so a MIXED corpus (one tail-kloppy shard)
  is caught, not just a systematic one. Provider is resolved from `source_provider` (the flat
  `for_each` generation has no `{provider}/` path segment).

**Module placement (the neutral home).** "Which providers carry a detection flag" is a property of
provider DATA, not of the ghost model — Layer 1 is the tell, since a general tc3 builder is not
ghost-specific. This repo already ruled on this shape: 4.53.0 promoted `_id_compat` out of `tracking/`
because "a mandatory seam is public API by definition — the underscore was a false signal"
(`docs/PRIVATE_CONSUMERS.md`). The move is a **true clean break via a module alias**: `_ghost_gk` does
`from . import _provider_visibility as _pv` and references `_pv.*`, so no moved name enters
`_ghost_gk`'s namespace and `_ghost_gk.validate_provider` genuinely fails (a bare
`from ._provider_visibility import validate_provider, _FULLY_OBSERVED_PROVIDERS` would transitively
re-export those two — the shim the move claims to avoid — while `_DETECTION_AWARE_PROVIDERS` broke: an
asymmetric half-clean break). A negative test pins that `_ghost_gk` exposes none of the four moved
names. Private, not public/top-level: every consumer is tracking-adjacent (YAGNI; promotion follows
the id_compat path only if an external consumer appears).

## Alternatives considered

| Option | Pros | Cons | Why rejected |
|---|---|---|---|
| A. Keep the taxonomy in `_ghost_gk.py`, import it into the materializer | Smaller change | A general tc3 builder imports from a ghost-private module — the exact layering smell 4.53.0 wrote an ADR to kill; and `keeper_detection_mask` consuming two moved names makes the break asymmetric | Re-introduces the shape id_compat removed |
| B. Sample one detection-aware shard per provider | Cheap | Misses a MIXED corpus (a tail-kloppy rebuild slips past) | Superseded by reading every shard's `null_count` — same cost class, complete |
| C. Pre-flight only (no build-time Layer 1) | One place | Misses a future materializer regression that writes poisoned shards | The build layer is one shared call and stops the poison at the source |
| D. Exclude-and-count the bad shards | No crash | Trains on a quietly-truncated corpus while reporting success (the ADR-043 "all-NaN is indistinguishable" trap) | Silent truncation is the failure this exists to prevent |
| E. **Two layers + one shared rule in a neutral module (chosen)** | Fails loud at build AND consume; catches mixed; single source; correct ownership | A new private module to maintain; a metadata read per detection-aware shard at pre-flight | — |

## Consequences

### Positive

- A kloppy/stale detection-aware corpus now fails **immediately** — at materialize (Layer 1, the
  poison never becomes a shard) and at the trainer pre-flight (Layer 2, before extraction) — instead
  of an hour into a run via the `for_each` abort.
- Layer 2's `null_count`-metadata scan of every shard catches a MIXED corpus, closing the tail-kloppy
  gap a systematic-only check would miss.
- Single source for the provider visibility taxonomy + rule, with correct ownership (provider-data,
  not ghost-model) and a genuine clean break (no transitive re-export).

### Negative

- A new private module (`tracking/_provider_visibility.py`) to maintain, and 3 in-repo import sites
  migrated (clean break, no shim).
- Layer 2 opens each detection-aware shard's metadata at pre-flight (metadata-only; a read fallback
  only if statistics are absent).

### Neutral

- The `keeper_detection_mask` all-null message loses its `keeper_detection_mask:` prefix (unified,
  provider-generic). No existing test pinned the prefix (`match` strings were `discarded|null`,
  `skillcorner`, `unknown` — all preserved).
- **No model change, no retrain trigger.** The native path already carries a real `visibility`, so
  both layers are no-ops on every currently-bundled corpus; they fire only on a detection-discarding
  builder (a future revert).

## Related

- **Specs:** `docs/superpowers/specs/2026-08-24-detection-aware-visibility-guardrails-design.md`
- **Plans:** `docs/superpowers/plans/2026-08-24-detection-aware-visibility-guardrails.md`
- **ADRs:** ADR-038 (SkillCorner visibility gating / the kloppy `visibility=None`); ADR-043 (an
  all-NaN column is indistinguishable downstream — fail loud, don't degrade); the 4.53.0 `_id_compat`
  promotion precedent (`docs/PRIVATE_CONSUMERS.md`).
- **In-repo consumers:** `docs/PRIVATE_CONSUMERS.md` (new `tracking/_provider_visibility.py` entry).

## Notes

The parquet `null_count` path was verified on a real native SkillCorner shard: `visibility` is arrow
`bool` / pandas `object` and its nulls are real parquet nulls (metadata `null_count` 46962 of
1,080,126 = the observed 4.3%), not float-NaN — so the metadata read is reliable. Should a future
producer store `visibility` as float, the read fallback still decides correctly; re-check the metadata
path then.

## Amendment (2026-12-06, refactor cycle 3a, PR-S219): the detection-aware provider set is public

- The set is public as `silly_kicks.tracking.DETECTION_AWARE_PROVIDERS` (owner ruling 9.8), so a training script reads
  the library's own set, never a copy of it. The private name `_DETECTION_AWARE_PROVIDERS` is deleted, with no alias,
  and every reference reads the public name. The text above that names `_DETECTION_AWARE_PROVIDERS` describes the same
  set under its old name.
- The refusal of an unclassified provider names the public set: "unclassified provider ...: add it to
  DETECTION_AWARE_PROVIDERS or ...".

## Amendment (2026-12-19): the sweeper variants train on keepers who are not seen

The rule of `keeper_detection_mask` changes for the two sweeper variants of the ghost-GK alone (`sweeper`,
`sweeper_position_only`). The extract stage of `scripts/train_ghost_gk.py` keeps each row with its seen flag (the value of
`keeper_detection_mask`) and skips a match only when it has no row. A variant that is no sweeper filters to the seen rows
first, so its matrix and its folds do not change. A sweeper adds each row whose keeper is not seen (an estimated
position of Gradient Sports or SkillCorner) to the training side of each fold; such a row leaves a fold when its game
(or its keeper, with `--keeper-grouped`) is held out. The held-out score and the cross-validation score of every variant
read the seen rows alone. `metrics.json` records `n_unseen_training_rows`. ADR-050 (the shared `validate_provider`) does
not change.

## Amendment (2026-12-22, bridge cycle 3, the owner's decisions 109 and 110): the test of the estimated keepers

**The decision.** The two sweeper variants train on the seen rows and on every row whose keeper is not seen, of Gradient
Sports and of SkillCorner. Decision 84 had named the Gradient Sports rows alone, because its test (2026-12-17) held no
other. The owner asked for a test first (decision 109) and then chose the rows of both providers (decision 110). The
context above refuses SkillCorner's estimated positions as labels. That stays the rule for every variant that is no
sweeper.

**The question of the test.** Does a sweeper that also trains on the estimated SkillCorner keepers do better or worse on
keepers that the camera saw?

**The arms.** 179 matches (64 Gradient Sports, 108 SkillCorner, 7 DFL), the trainer's own rows, folds and settings:

| Arm | Training rows | `sweeper` | `sweeper_position_only` |
|---|---|---|---|
| a | the seen rows | 337,951 | 338,340 |
| b | a, and the Gradient Sports rows that are not seen | 784,401 (+446,450) | 786,558 (+448,218) |
| c | b, and the SkillCorner rows that are not seen | 1,554,964 (+770,563) | 1,557,217 (+770,659) |

Each arm had three splits of five folds by match (seeds 42, 43 and 44). The arms of a split have the same held-out rows,
and those are seen keepers alone.

**The main numbers.** The mean distance in metres; c minus b with the 95% range over whole matches. A negative
difference says that c is better.

| Held-out rows | Variant | a | b | c | c minus b | Range | Reading |
|---|---|---|---|---|---|---|---|
| DFL above 30 m (7 matches) | `sweeper` | 2.456 | 1.992 | 1.872 | -0.120 | -0.177 to -0.078 | c clearly better |
| DFL above 30 m (7 matches) | `sweeper_position_only` | 2.477 | 1.994 | 1.853 | -0.141 | -0.229 to -0.069 | c clearly better |
| SkillCorner, all distances (108) | `sweeper` | 1.131 | 1.160 | 1.164 | +0.004 | +0.002 to +0.007 | level |
| SkillCorner, all distances (108) | `sweeper_position_only` | 1.182 | 1.201 | 1.208 | +0.006 | +0.004 to +0.009 | level |

Above 30 m arm c is better in each of the 7 matches and in each split, for both variants. On the seen Gradient Sports
keepers it is worse by 0.009 m and 0.007 m.

**The reading rule** was fixed before the fits. "Clearly better" or "clearly worse" needs a difference over the limit
(0.10 m above 30 m, 0.05 m for the SkillCorner rows), a range on one side of 0, the same sign in each split, and above
30 m the same sign in at least 6 of the 7 matches. "Level" is a difference inside the limit.

**The checks.** Arm c gave the same numbers as the finished cross-validation unit of the campaign run on the same rows
(difference 0.0). Four units of the trainer's own `cv` stage gave the same numbers as the test script (0.0).

**The released fit.** The sweepers of 4.150.0 (`training_commit` `6771c1d`) trained on the seen SkillCorner rows, the DFL
rows and the Gradient Sports rows, estimated keepers among them (`n_detected` 184,717 and `n_samples` 1,048,834 in
`silly_kicks/tracking/_ghost_gk_weights/sweeper/metrics.json`; at that time Gradient Sports counted as fully observed). So
arm b has the row recipe of the released fit, and arm c is new. The recipe is the same and the row count is not: the
released fit had 864,117 DFL and Gradient Sports rows (derived), and arm b has 599,882, which is 264,235 fewer. The rule
of ADR-143 point 7 takes 255,616 of them, counted on the training frames of 4.159.0: a sample whose needed row has no
position is left out of training. In 252,090 of these the ball of a Gradient Sports frame has no position. The training
data of 4.160.0 has 557 fewer rows than that of 4.159.0. The cause of the last 8,062 is not checked.

**The limits.**
- Seven DFL matches carry the reading above 30 m, and the three splits use the same seven.
- The low end of each range there is under the limit of 0.10 m, so a true gain under 0.10 m is possible.
- About half of the training rows of a sweeper are positions that SkillCorner estimated. Above 30 m they are 34,684 of
  43,964 training rows (`sweeper`). Gradient Sports has no row above 30 m.
- No arm has a score where the camera did not see the keeper: no measured position exists there.

**The files** (DGX `nc/sw109/`): the plan `sweep3_plan.md` (`6799ea596f3fe7ed`), the script `sweep3.py`
(`2c6cddff1ead1df5`), the results `out/read3.json` (`ff088fbb8679b4b6`) and `out/check.json` (`503667db9dbfea33`), and the
count of the released rows, `out/gap.json` (`1b7bbbbd63d6a5d1`). They hold counts and means alone.

## Amendment (2026-12-27, the owner's ruling of 2026-12-07): each output keeps the estimated keeper, with a mark

This record refuses an estimated keeper as a training label of the ghost. The keeper filters of the metrics took the same
rule for a value: no camera saw the keeper, so no value. That ends. A metric reads the place that the provider estimated,
and a column says so for each row (ADR-109, the amendment of the same day). The rule for the training rows of the ghosts
does not change, and neither do the two refusals of frames with no flag at all.

Each trainer whose rows can hold such a player says in `metrics.json` what it does with them
(`docs/howto/compute-pipelines.md`).
