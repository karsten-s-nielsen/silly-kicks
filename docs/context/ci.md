# CI, testing internals & gate discipline

> On-demand class-2 context (ADR-102-style store). The current terse RULES live in `AGENTS.md`; this file holds the WHY / history / measurement. See the spec `docs/superpowers/specs/2026-09-24-agents-md-restructure-design.md`.

- **Every `add_*` carries an SB360 freeze-frame verdict, and the OBSERVATION is locked while the ADJUDICATION is not (ADR-053).** `tests/sb360/` runs each aggregator on a paired fixture -- Leg A built by the real `snapshot_to_tracking_frames`, Leg B velocity-bearing with identical positions at the linked frame -- and records a per-COLUMN, per-AXIS verdict. CI re-derives the machine observation (`identical`/`differs`/`all_nan`/`partial_nan`/`no_signal`/`raises_a`) and asserts it; the human adjudication (`works`/`silent_degrade`/`differs_by_design`/`honest_nan`/`not_exercised`/`raises`) carries a mandatory rationale and is NOT locked, because a machine cannot tell *fabricated* from *legitimately different* -- pitch control at zero velocity is a valid positional model, a fitted model silently imputing the features it was trained on is not (`add_ghost_gk` WAS that case: the extractor yields NaN and the HGBR routes it down a LEARNED missing-value branch, which is not a zero-fill -- the verdict was right while the first-recorded mechanism was wrong, which is exactly why the adjudication stays reviewable). **REPAIRED: the ghost path now REFUSES on the velocity marker at the shared serving seam `_serve_positions_core`, so all three public entry points inherit it, and the audit re-derives to ZERO `silent_degrade` -- the positions moved to `honest_nan` by rule, not by hand-edit.** The example survives as the case that motivated the split, not as a live defect. Locking the verdict instead was tried and rejected: it pins the key set while the content rots. A new `add_*` must register or CI fails. Registry regenerable via `tests/sb360/_regenerate.py` + `_adjudicate.py` (round-trip verified byte-identical). **Boundary entry points outside `tracking.__all__` (xtgk v2 `compute_xt_gk_v2` / the three `gkdv` arms / `spadl.add_restart_coordinates`) ALSO carry SB360 verdicts + a per-entry `verdict_provenance` (`substantive`/`structural`); `UNAUDITABLE_BOUNDARY` is EMPTY (ADR-053 amendment, 4.88.0).** The `test_boundary_entries_declare_admissible_provenance` gate LOCKS the frame-blind half (`works` -> `structural`, e.g. `compute_xt_gk_v2` -- a value that cannot move across the velocity legs was not substantively handled) and AUTHOR-ASSERTS the observationally-ambiguous `honest_nan` half (self-refusal vs inherited-refusal both produce `all_nan`, so gkdv's `structural` is forced only to carry a rationale, not a token). A new boundary entry must register + declare provenance or CI fails; `honest_nan`/inherited entries (gkdv) inherit the ADR-054 ghost-serving refusal and the arms' intrinsic zero-velocity behaviour stays out of scope.

- **Detection lands BEFORE the fix, and every registry gate carries an anti-rot meta-assertion (ADR-051).** A gate written after its own repair arrives green and is never observed failing, so the mirror gates above were landed RED -- enumerating all 33 aggregators before a single fix existed. Both pin their registry to `tracking.__all__` in BOTH directions, so a new `add_*` must register or CI fails. Corollary to Gate A's blindness (see the ADR-028 bullet): a clean Gate A reading is NOT evidence about identity-keyed direction -- one such reading was withdrawn on exactly that ground.


```bash
python -m pytest tests/ -m "not e2e" -v --tb=short
```

e2e tests require dataset fixtures not committed to the repo. Tests with
fixtures committed to the repo should not be marked e2e — they run in
the regular suite.

**Lint at the CI scope, never `.`** — `python -m ruff check silly_kicks/ tests/ scripts/` and
`python -m ruff format --check silly_kicks/ tests/ scripts/`, matching `ci.yml`. `ruff check .`
walks `.venv/` and `calibration_runs/` and reports ~234 vendored errors that are not the repo's,
which is enough noise to hide the real ones. `pyright` runs **bare** (config-driven include), and
neither tool is on PATH — use `python -m`.

CI **duration-shards** the bulk suite across parallel jobs via `pytest-split` (ADR-074)
(`--splits 12 --group ${{ matrix.shard }}`, matrix `os × python × shard[1..12]`), each shard on its
own runner (the `xdist -n auto` memory-kill on the 4-core/7GB runners is why intra-job parallelism
was reverted — sharding gives the parallelism without the shared-memory contention). The split is
balanced by the committed **`.test_durations`**; **without it pytest-split's count-mode split is
NON-DETERMINISTIC (measured: shard sizes drift run-to-run and can under-cover), so `.test_durations`
is committed.** The committed file is **CI-MEASURED** (a local `--store-durations` mis-balances — CI
is ~2× local and per-py-version relative timings differ; measured: a local-durations shard ran 11:26
vs 5:50 on CI, whereas the CI-measured file balances the shards evenly).
**To regenerate:** download the `test-durations-blended` artifact of a CI run of the tree and commit it
as `.test_durations`. Every sharded step (`test` and `slow`) runs with `--store-durations
--clean-durations` and uploads its own slice (pytest-split reads the committed file to split, then writes
only that shard's tests at session end). The next step moves the slice aside and restores the committed
file with `git checkout`: each later `--splits` step (the `--co` node-ID lists of `shard-reconcile`) reads
`.test_durations` again and must split as the run did. The `durations-merge` job (`scripts/merge_test_durations.py`)
blends the slices LEG-AWARE -- the maximum over the matrix legs for a matrix test (windows binds, ~2.4x
ubuntu), the slow job's value for a `@slow` test (the slow job runs ubuntu) -- and refuses a missing
slice (a cancelled shard) or one equal to the committed file (a shard killed before its session end),
with no artifact. It runs when a shard is red too, because a stale `.test_durations` is what reddens one.
No serial capture job is necessary: the last one ran 2 h on ubuntu and over 3.5 h on windows. Regenerate
when `test_ci_durations_coverage_wired` asks or a shard drifts toward budget. The file of 4.155.0 is the
ubuntu capture alone (owner's word, 2026-12-12); the next refresh from `durations-merge` brings back the
leg-aware blend. Each job's leg is flattened; ubuntu matrix shards run uneven but far under budget --
acceptable, the runtime `shard-reconcile` job still proves completeness. Wiring:
`test_ci_durations_merge_wired`.
`-p no:randomly` pins collection order (a shuffle plugin would break the partition;
`tests/test_ci_shard_wiring.py` bans it). Coverage is proved two ways: the static
`tests/test_ci_shard_wiring.py` (contiguous `1..N`, `--splits == N`, `-p no:randomly`, numba-cache
key covers all `@njit` files) and the runtime `shard-reconcile` job (node-ID `union == full ∧
pairwise-disjoint`, per leg). Benchmark *measurements* run single-threaded in a **standalone**
`benchmark` job (off the shard critical path). Windows is the binding leg (undivided ~1:49 install);
numba (`NUMBA_CACHE_DIR` + `actions/cache`) + pip caching are prioritized there. There are no
wall-clock `assert ms < budget` perf tests — performance regressions are guarded by **deterministic
structural guards** (call-count spies; `tests/_perf_structural.py` + the `*_perf_budget.py` files).

**The repository guards run once, by path, at the end of a build (owner ruling 2026-12-05).** A repository guard
reads the repository (its files, its CI, its docs), not the library's behaviour, so a change can turn one red that the
changed test files do not show. A guard file carries `pytestmark = pytest.mark.repo_guard` (47 files). A test function
or method that reads source text, in a file without that module marker, carries `@pytest.mark.repo_guard` at the
function (the data-repairs L1a guard set: 162 functions in 87 files; 134 files in all).
`tests/test_repo_guard_marker_wired.py` holds both marker sets equal to their rules in both directions. The module rule:
a name pattern (case-exact), or a repository-scan token with no import of repository code, or its declared list. The
function rule: a source-text read (`inspect.getsource(`, a `*.py` glob, `_driver_sources`, or a file read with
source-path evidence) in the test or a helper that it calls, or its declared list. At the end of a build, before the
reviews, the builder lists the marked files and runs them by path (`-m repo_guard` alone would collect the whole tree;
with the file list it runs the marked tests of a function-marked file only). `--untracked` finds a new guard before its
commit:

```bash
git grep -l --untracked -E "^(pytestmark = .*\b| *@pytest\.mark\.)repo_guard\b" -- ":(glob)tests/**/test_*.py" > D:/Temp/<task>/repo_guards.txt
python -m pytest $(cat D:/Temp/<task>/repo_guards.txt) -m "repo_guard and not e2e" -p no:randomly --tb=short
```

**No script imports a private library name, except a declared pair (cycle 3a, PR-S219; ADR-140).**
`tests/scripts/test_no_private_library_import.py` (a repository guard) reads every `import` and `from ... import`
statement under `scripts/` with `ast.parse`, inside functions too. A statement counts when its qualified name
(`module.name` for a `from` import, `module` for a plain import) is under `silly_kicks` and has a part after the root
that starts with an underscore. A docstring or a comment is not a statement, so it never counts.
- The found (file, name) pairs must equal `DECLARED` in both directions. A found pair that is not declared fails, so a
  declared file cannot add a private import. A declared pair that is not found fails (anti-rot), so the list only
  shrinks.
- `DECLARED` is a table of 264 pairs in 59 files. Each file has a reason: D1's internals, the legacy Databricks
  loader, the frozen 4.139 shape-graph gate, an input-contract record, a module-existence probe, or a validation,
  research, publish or fixture script outside the training layer. The training layer declares none: a script that
  needs a library internal gets a public port in the library. `DECLARED_CEILING` equals the table's size (an `==`
  check), and a diff that removes a pair lowers it, so a removed pair cannot come back.
- **String paths (Q8 (a), the owner's ruling).** The guard also reads every `str` literal that is not a module, class
  or function docstring. A `silly_kicks` dotted path in it (`module.name`, or `module:Class` read as `module.Class`)
  with a private part is a pair in the same declared set: an `importlib` target, a `module:Class` string or an
  input-contract record reaches a private module as surely as an import. The named limit: an f-string is not read, and
  a `+`-joined string is read part by part.
- The guard imports only the standard library and `pytest`, so the marker rule selects it by its text.

**CI's pandas-major span is DECLARED, not inherited (ADR-057).** Since 4.151.0 two legs run a declared
pandas-2 set (the owner's rulings of 2026-12-03): `ubuntu-3.10` pins the floor, exactly pandas 2.3.3 and
numpy 1.26.4, the lakehouse's versions, and pyarrow 14.0.0, the declared floor of the core ingestion format
(ADR-142; the owner's ruling of 2026-12-15); `ubuntu-3.12.14` installs `uv.lock` with `uv sync --locked`, the lock
and extras of the training jobs (`scripts/hf_jobs/launch.py` installs with `--frozen` behind the preflight's
`uv lock --check`), so it runs their set, and a stale lock fails the leg. The 3.12 legs float:
`pyproject.toml` pins `pandas>=2.3.3,!=3.0.4` with **no upper bound**, so they resolve pandas 3. Python 3.11
stays declared in `pyproject.toml` and no leg runs it. Before 4.151.0 the span was
ACCIDENTAL (pip's per-interpreter resolve), and could have vanished with no diff and no signal (this repo has one
measured instance of that class: DAS going silently all-NaN on pandas 3). It is now asserted by a
PAIR, because a test running in one leg cannot observe another: `tests/test_ci_pandas_span_wired.py`
pins that the **resolved leg set** still spans both majors (the floor and lock legs by declaration, the floating
legs by the 3.11 boundary) — parsing os × python-version
**minus `exclude` plus `include`**, never the axis, since `exclude` is the pruning mechanism already
in use and excluding a leg collapses the span while leaving its version in the axis — and a
`pandas-span` job (`needs: test`) asserts the union of each leg's recorded major covers both. Assert
the SPAN on the floating legs, never their versions. The floor pins are the ruled exception: a test holds
them, and the lock leg's pandas major; `uv.lock` itself is the training set, written once. **A `.to_numpy()` result you intend to MUTATE needs
`copy=True`** — under pandas 3's copy-on-write it is a READ-ONLY view when no dtype conversion is
required, so `arr[mask] = x` raises `ValueError: assignment destination is read-only`; pandas 2
returned a writable array, which means a full local suite on the 3.10 leg passes and sees nothing
(measured: 48 failures on 3.11, 0 locally, 4.80.0). Sweep this by PREDICATE, not by patching the
line that failed — an AST search for "a `to_numpy()` result later subscript-assigned" finds every
site repo-wide, and there are four. **Never assert a dtype literal across pandas
majors** — assert the behaviour (that `id_compat` comparisons still match), which is what made the
two-cycle-old `snapshot_to_tracking_frames` question finally answerable.

**A TYPING input is pinned; a BEHAVIOURAL input is not (4.80.0).** The lint job exact-pins
`ruff`, `pyright`, `pandas-stubs` **and `numpy`** -- numpy ships inline types, so it decides what
pyright REPORTS exactly as pandas-stubs does, and leaving it floating made the gate's verdict a
function of resolution luck (measured: main resolved 2.5.2 then DOWNGRADED to 2.4.6, so a PR whose
diff could not reach the three offending files went red while main stayed green). **Pin it on the
LAST install that can move it** -- the tools line runs first, but `pip install -e ".[test]"`
re-resolves, so a pin above it is decorative. The TEST matrix stays UNPINNED on purpose: there,
floating numpy/pandas is ADR-057's span and is what catches real breakage. Both halves are pinned
by `tests/test_ci_lint_pins_wired.py`, including the asymmetry, so "tidying" the jobs into
consistency fails CI rather than silently deleting the coverage.

**The BUILD BACKEND is bounded and the PUBLISHER's validator is pinned — the pair, or neither works
(4.79.0).** Same shape as the span above, and it bit within hours of that ADR landing: every Action
in `.github/workflows/` is SHA-pinned while `[build-system] requires` was `["hatchling"]` with **no
upper bound**, so the artifact's `Metadata-Version` was a function of WALL-CLOCK TIME. hatchling
1.32.0 (2026-08-11 05:03Z) moved 2.4 → 2.5; `v4.78.0` built at 01:39Z and published, `v4.79.0` built
at 12:56Z and was REFUSED by the publisher's pinned `packaging==25.0`, whose valid set stops at 2.4
— **green build, green CI, failed upload, no diff between the two runs.** Fix BOTH sides and bump
FORWARD (`gh-action-pypi-publish` v1.14.2 = `packaging==26.2` + `twine==7.0.0`): metadata 2.5 is
legitimate, and pinning the backend below it only defers the failure. Bounded (`>=1.27,<2`), never
pinned — the point is that a backend release lands in a DIFF instead of in a failed publish.
`tests/test_ci_publish_guard_wired.py` rejects any unbounded `[build-system]` requirement; because a
bound-checker passes vacuously if its predicate says yes to everything, a companion test pins that
the predicate rejects the exact `"hatchling"` string that broke this release. **The durable rule: a
pinned consumer and a floating producer are one dependency, and pinning only the half you control is
not a pin.** Corollary for diagnosis: I first argued v1.14.2 wouldn't help because its RELEASE DATE
predates hatchling 1.32.0 — the wrong lens entirely; what decides it is the validator version the
action pins, which is readable in seconds from `requirements/runtime.txt` at that tag.

**Doctests: CI executes `--doctest-modules` on the PUBLIC surface only** (`pytest --doctest-modules
silly_kicks/ --ignore-glob="*/_[!_]*.py"`, every leg; PR-S124, wiring guarded by
`tests/test_ci_doctest_wired.py`). The glob skips single-underscore
private modules while KEEPING dunder `__init__.py`; private-module examples are kept CORRECT (the
whole-package sweep is clean) but are NOT executed in CI, to bound wall-clock — the initial
enforcement scope. Most public examples are the canonical indented RST **literal block** (the honest
form for anything needing a real match's `actions`/`frames`/`xt` — no docstring can conjure them);
`tests/test_public_api_examples.py::_has_real_example` accepts a ≥4-space-indented non-`>>>` line in
the Examples section as a REAL example, so converting a failing `>>> f(actions, ...)` doctest to a
literal block satisfies BOTH the doctest run (nothing to execute) and the Examples gate. Genuinely
self-contained examples stay executable `>>>` doctests. Do NOT reintroduce `>>> f(x)  # doctest: +SKIP`
filler — the gate's `_demonstrates_something` rejects it (the 4.53.0 tightening).

**`@pytest.mark.slow` = expensive AND platform/interpreter-INVARIANT** (does-it-run train-script
smokes, same-run internal-consistency/parity, calibration cache-equivalence). These run **once in a
dedicated `slow` job** (`ubuntu-3.12`, `pytest -m "slow and not e2e" --splits 2`), decoupled from the
`test` matrix so no leg is structurally heavier by the ~37%-of-runtime slow tail; every `test` leg runs
the same `-m "not e2e and not slow"` (2026-09-25 slow-decouple, ADR-023 amendment). Do **NOT** mark
version-sensitive tests `slow` (golden-hash / snapshot / absolute-numeric — e.g. `test_golden_*`) — they
must stay on all legs (OS + interpreter axes), as must cheap behavioral-contract guards
(dup-`action_id`, id-dtype-invariance, orientation/roster). The split is guarded by
`tests/test_ci_slow_gating_wired.py`, and the `non-slow ⊎ slow == not-e2e` conservation cross-check
(the proof decoupling dropped nothing) by `tests/test_ci_slow_reconcile_wired.py`. Decision: ADR-023.

**The DAS reference leg has a contract job against its pinned oracle** (`das-reference-contract`). The
parity driver's reference leg (`scripts/_das_reference_leg.py`) depends on facts about accessible-space
2.0.15 that the unit tests can only fake: its result shapes, its carrier offside, its pairing of carriers
with frames by row order, and its id handling.
The job installs the dev-only `das-reference` extra (in THIS job only; the native engine needs no
library, ADR-107) and runs `tests/scripts/test_das_reference_contract.py`: the real library on small
synthetic scenes must reproduce native DAS within the golden bound, with negative controls showing the
carrier scene really exercises offside and the out-of-order scene really mispairs carriers unsorted. The module skips everywhere else; the job's
`SK_REQUIRE_DAS_REFERENCE=1` turns a missing library into a failure, and
`tests/test_ci_das_reference_contract_wired.py` pins the job, the flag, and the oracle's absence from
every other job. It runs in parallel, off the critical path.

**T7 of the ingest format has its own job** (`spark-types`, ADR-142). T7 checks that Spark SQL reads each
declared table's types exactly. Spark is no dependency of the library, so the job installs Java 17 (temurin) and
`pyspark==4.0.1`, the version that the format design measured, in THIS job only. It runs `tests/ingest/test_spark_types.py`,
which skips everywhere else. The job's `SK_REQUIRE_SPARK=1` turns a missing `pyspark` or Java into a failure, and
`tests/test_ci_spark_types_wired.py` pins the job, the flag, the pin, and the absence of `pyspark` from every other
job.

**Claims about a gate's behaviour must quote the assertion body, not its registration.**
A gate's registry (`ENTRIES`, `PURITY_ENTRIES`, `AGGREGATORS` -- computed from `tests/tracking/_add_star_catalogue.py`
-- `_PUBLIC_MODULE_FILES`, `_EXHAUSTIVE_EMITTED`) tells you *whether* a helper is exercised — never *what is asserted
about it*. Two PR-S119 review errors came from this, one on each side: a reviewer read the
liveness gate's registration and concluded a partially-`pd.NA` column would fail, when
`test_aggregator_columns_live` asserts only
`not out[c].notna().any()` (100%-null), and its non-constant check is
float-dtype-gated so non-numeric columns are exempt entirely; and a plan asserted the
synthetic reachability grid was exactly y-symmetric and that symmetrizing it would cost
"≤ 1 ulp", when neither had been run (measured: 4.44e-16 across 3752/6400 cells). Same
failure mode both times — adjacent evidence substituted for the executed thing. **Rule: any
claim that a test passes or fails, or that a numeric property holds, carries either the
quoted assertion body or a pasted measurement.** Registration proves coverage; only the
assertion proves behaviour. Corollary for tolerances: measure at the scale you assert at —
grid-level float noise does not transfer to a derived area (a 3.3e-16 relative grid
asymmetry is not a 1e-12 absolute bound on an m² quantity).

- **statsbombpy in every collecting job (4.152.0, PR-S218; owner rulings 2026-12-01 and 2026-12-04).** The test job installs it at `uv.lock`'s version (`uv pip install`, and the lock leg's `--group hfjobs`), as the slow job does, so the open-data tests run on every leg (they skip at import without it). `tests/test_ci_statsbombpy_wired.py` pins the version to the lock.
