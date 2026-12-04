"""The equivalence harness of the HF move (refit 4.144.0; owner rulings of 2026-11-22).

Each moved entry point is compared with its CURRENT main on one fixture:

- the fixture is a staged tree (the layout of the dataset the pipeline reads) built from the committed toy-corpus
  generators or the committed real fixtures (`toy_tracking`, ...);
- BEFORE the conversion, the current main runs once on that tree through a fake pining source (`fake_pining`: the
  pining client serves the staged units), and its output is committed as the golden under ``tests/scripts/goldens/
  <entry point>/`` with a ``RECORD.json`` that names the fixture, the command and the tree it ran from
  (`write_golden`);
- the pipeline test runs the converted pipeline on the same tree and compares each output file with the golden
  (`assert_matches_golden`; JSON by value, the run's provenance keys left out).
"""

from __future__ import annotations

import contextlib
import json
import math
import pathlib
import re
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pandas as pd

GOLDENS = pathlib.Path(__file__).parent / "goldens"
#: The keys of an output's provenance: they name the run, not its result.
PROVENANCE_KEYS = frozenset(
    {"run_commit", "run_tree_dirty", "run_tree_state", "generation", "platform", "machine", "dirty_files"}
)


# ---- the fake pining source (the current main's side) ---------------------------------------------------------------


@contextlib.contextmanager
def fake_pining(data_root: pathlib.Path, dataset: str) -> Iterator[None]:
    """The pining client serves the staged units of ``data_root/dataset`` for the duration: `pining_source`,
    `list_match_refs`, `load_match`, `load_matches` and the events-only loader read the staged tree."""
    import scripts._events_admission as ea
    import scripts._loader_pining as lp
    from scripts._driver_sources import LoadedMatch, dataset_dir, read_dataset_json, read_dataset_parquet, staged_source

    root = dataset_dir(data_root, dataset)
    # An events corpus has no `_actions/`: its shard IS the actions (the events-only load); a tracking corpus's
    # events-only load is its full load without the frames.
    events_corpus = not (root / "_actions").is_dir()
    # A tracking corpus records a match that its tracking load EXCLUDED (the SkillCorner S1 geometry gate) as a
    # marker beside the shards. The pining listing still lists such a match, its events still load, and its full
    # load raises `MatchExcluded` with the marker's details.
    marker = ".excluded.json"
    excluded = {
        p.name[: -len(marker)]: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((root / "shards").glob(f"*/*{marker}"))
    }

    def _refs(providers=None, match_ids=None, max_per_provider=None, **_kw):
        """The listed matches as pining `MatchRef`s (the staged fields plus ``match_id``): the staged units and the
        excluded matches, filtered as `staged_source` filters (the first ``max_per_provider`` per provider in stem
        order)."""
        import types

        units = {r.stem: r for r in staged_source(data_root, dataset)[0]}
        out, seen = [], {}
        for stem in sorted(set(units) | set(excluded)):
            provider, _, game = stem.partition("__")
            if providers is not None and provider not in set(providers):
                continue
            if match_ids is not None and game not in {str(m) for m in match_ids.get(provider, ())}:
                continue
            if max_per_provider is not None and seen.get(provider, 0) >= max_per_provider:
                continue
            seen[provider] = seen.get(provider, 0) + 1
            unit = units.get(stem)
            out.append(
                types.SimpleNamespace(
                    key=(provider, game),
                    provider=provider,
                    match_id=game,
                    game=game,
                    stem=stem,
                    source_provider=unit.source_provider if unit is not None else provider,
                    files=unit.files if unit is not None else (),
                )
            )
        return out

    def _load(ref, events_only=False, **_kw):
        if events_only:
            return _events(ref)
        if ref.stem in excluded:
            rec = excluded[ref.stem]
            raise lp.MatchExcluded(str(rec.get("reason", "")), details=rec.get("details") or {})
        return staged_source(data_root, dataset)[1](ref)

    def _events(ref):
        if events_corpus:
            return staged_source(data_root, dataset, events_only=True)[1](ref)
        if ref.stem in excluded:  # no frames were staged: the actions and the home record alone
            home = read_dataset_json(root / "_home" / f"{ref.stem}.json")["home_team_id"]
            actions = read_dataset_parquet(root / "_actions" / f"{ref.stem}.parquet")
            return LoadedMatch(ref.provider, ref.game, actions, None, home, None, None)
        m = staged_source(data_root, dataset)[1](ref)
        return m._replace(frames=None, visible_area=None, report=None)

    def _manifest(provider, *_a, **_kw):
        """The pining manifest of ``provider`` (`_list_matches`): the order the toy gives (``_manifest.json``),
        else the listed matches in stem order; each entry with the date and team names its staged ``_home`` record
        carries (the manifest's ``date`` / ``home`` / ``away``, recorded at staging), when it carries them."""
        order = root / "_manifest.json"
        if order.is_file():
            ids = list(json.loads(order.read_text(encoding="utf-8")).get(provider, []))
        else:
            ids = [r.match_id for r in _refs([provider])]
        fields = (("date", "match_date"), ("home", "home_team_name"), ("away", "away_team_name"))
        out = []
        for i in ids:
            rec_path = root / "_home" / f"{provider}__{i}.json"
            rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else {}
            out.append({"id": i, **{k: rec[f] for k, f in fields if f in rec}})
        return out

    def _visibility(providers, *, token=None, base_url=None):
        """The pining manifest's per-match visibility (`match_visibility`): what each staged unit's ``_home`` record
        carries (recorded at staging); a unit without it is absent, which the caller reads as private."""
        out = {}
        for r in _refs(providers):
            rec_path = root / "_home" / f"{r.stem}.json"
            rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else {}
            if rec.get("visibility"):
                out[(r.provider, r.match_id)] = str(rec["visibility"])
        return out

    def _pining_source(providers, *, match_ids=None, max_per_provider=None, **_kw):
        return _refs(providers, match_ids, max_per_provider), (lambda ref: _load(ref))

    def _load_matches(*, providers, match_ids=None, max_per_provider=None, **_kw):
        for r in _refs(providers, match_ids, max_per_provider):
            m = _load(r)
            yield m.provider, m.match_id, m.actions, m.frames, m.home_team_id

    def _events_only_loader(refs, *_a, **_kw):
        # The staged corpus was loaded with its tracking (the SkillCorner S1 gate ran at staging), so no admission
        # artifact is consulted: the record of a run that requested no unmeasured match.
        return (lambda ref: _events(ref)), ea.AdmissionRecord(digest=None, unmeasured_admitted=())

    import importlib
    import sys

    # A script run as `python scripts/<name>.py` imports the loader by its BARE name (`from _loader_pining import`),
    # which is a second module object: scripts/ goes on the path and both objects are patched.
    scripts_dir = str(pathlib.Path(lp.__file__).parent)
    sys.path.insert(0, scripts_dir)
    bare_lp, bare_ea = importlib.import_module("_loader_pining"), importlib.import_module("_events_admission")
    patches = {}
    for loader, admission in ((lp, ea), (bare_lp, bare_ea)):
        patches |= {
            (loader, "pining_source"): _pining_source,
            (loader, "list_match_refs"): _refs,
            (loader, "load_match"): _load,
            (loader, "load_matches"): _load_matches,
            (loader, "_list_matches"): _manifest,
            (loader, "_resolve_token"): lambda token=None: "toy-token",
            (loader, "_base_url"): lambda: "toy://pining",
            (loader, "match_visibility"): _visibility,
            (admission, "events_only_loader"): _events_only_loader,
        }
    saved = {k: getattr(*k) for k in patches}
    try:
        for (mod, name), fn in patches.items():
            setattr(mod, name, fn)
        yield
    finally:
        sys.path.remove(scripts_dir)
        for (mod, name), fn in saved.items():
            setattr(mod, name, fn)


def run_current_main(
    module: str, argv: Sequence[str], data_root: pathlib.Path, dataset: str, *, stdout: pathlib.Path | None = None
) -> None:
    """The entry point's current main on the staged tree, in process, through the fake pining source: the module runs
    as ``__main__`` (its own argument parsing included); ``stdout`` captures what it prints."""
    import io
    import runpy
    import sys

    saved = sys.argv
    sys.argv = [module, *argv]
    buf = io.StringIO()
    try:
        with fake_pining(data_root, dataset), contextlib.redirect_stdout(buf):
            runpy.run_module(module, run_name="__main__", alter_sys=False)
    except SystemExit as exc:  # a main that ends `raise SystemExit(main())`: 0 is success, anything else is not
        if exc.code not in (0, None):
            raise RuntimeError(f"{module}: the current main exited {exc.code!r}; no golden from a failed run") from exc
    finally:
        sys.argv = saved
    if stdout is not None:
        import re

        progress = re.compile(r"^\s*\[\d+/\d+\] ")  # the corpus walker's per-item progress lines (run times)
        lines = [ln for ln in buf.getvalue().splitlines() if not progress.match(ln)]
        stdout.parent.mkdir(parents=True, exist_ok=True)
        stdout.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# ---- goldens --------------------------------------------------------------------------------------------------------


def _head() -> str:
    git = ["git", "rev-parse", "HEAD"]
    return subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603


def write_golden(
    name: str,
    out_dir: pathlib.Path,
    files: Sequence[str],
    record: Mapping[str, Any],
    *,
    alias: Mapping[str, str] | None = None,
    pipeline_names: Mapping[str, str] | None = None,
) -> pathlib.Path:
    """Copy ``files`` of the current main's ``out_dir`` into ``goldens/<name>/`` (each under its ``alias`` name when
    given) with ``RECORD.json``. A golden path the repository ignores is refused: it would never be committed."""
    import hashlib
    import shutil

    alias = dict(alias or {})
    dest = GOLDENS / name
    dest.mkdir(parents=True, exist_ok=True)
    digests = {}
    for f in files:
        target = dest / alias.get(f, f)
        ignored = subprocess.run(["git", "check-ignore", "-q", str(target)], check=False)  # noqa: S603, S607
        if ignored.returncode == 0:
            raise ValueError(f"{target}: the repository ignores this path; give the golden an alias name")
        shutil.copyfile(out_dir / f, target)
        digests[f] = hashlib.sha256(target.read_bytes()).hexdigest()
    import platform

    rec = {**record, "made_from_tree": _head(), "made_with": "the entry point's current main, before its conversion",
           "made_on_machine": platform.machine(), "files": digests, "golden_names": alias,
           "pipeline_names": dict(pipeline_names or {})}  # fmt: skip
    (dest / "RECORD.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def _strip(obj: Any, ignore: frozenset[str] = frozenset()) -> Any:
    if isinstance(obj, dict):
        return {k: _strip(v, ignore) for k, v in obj.items() if k not in PROVENANCE_KEYS | ignore}
    if isinstance(obj, list):
        return [_strip(v, ignore) for v in obj]
    return obj


#: The relative tolerance of every FLOAT in a golden compare (owner ruling 2026-11-23, "Tolerance 1e-12 for floats"):
#: the bar for a last-bit difference between CPU types. The platform's math functions (hypot, arctan2, exp) are
#: not correctly rounded on every CPU, so the same libraries give neighbouring float64 values on aarch64 and x86
#: (measured on the xShot directional fixture: max relative difference 2.2e-16). A change of behaviour moves a
#: value by orders of magnitude more. Integers, strings, row counts and keys stay exact. One value, pinned by
#: `tests/scripts/test_moved_harness_compare.py`; an entry's own ``rtol`` (owner-ruled) can only be wider.
CPU_LAST_BIT_RTOL = 1e-12

#: A float in printed text: digits with a decimal point or an exponent, not part of a word or a dotted version.
_FLOAT_TOKEN = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")


def _floats_close(a: float, b: float, rtol: float) -> bool:
    return math.isclose(a, b, rel_tol=rtol, abs_tol=0.0) or (math.isnan(a) and math.isnan(b))


def assert_frames_match(golden: pd.DataFrame, got: pd.DataFrame, *, rtol: float = 0.0) -> None:
    """Two tables are the same: the same columns, order, dtypes and rows; a float column within the CPU last-bit
    bar (or the wider owner-ruled ``rtol``), RELATIVE only (no absolute tolerance: a small value is not passed
    for being small); every other column exactly."""
    tol = max(rtol, CPU_LAST_BIT_RTOL)
    assert list(golden.columns) == list(got.columns), f"columns {list(golden.columns)} != {list(got.columns)}"
    floats = [c for c in golden.columns if pd.api.types.is_float_dtype(golden[c].dtype)]
    others = [c for c in golden.columns if c not in floats]
    pd.testing.assert_frame_equal(golden[others], got[others], check_exact=True)
    pd.testing.assert_frame_equal(golden[floats], got[floats], check_exact=False, rtol=tol, atol=0.0)


def _lines_match(a: str, b: str, rtol: float) -> bool:
    """Two printed lines are the same: identical text around their floats, and each float within ``rtol``."""
    if a == b:
        return True
    fa, fb = _FLOAT_TOKEN.findall(a), _FLOAT_TOKEN.findall(b)
    if len(fa) != len(fb) or _FLOAT_TOKEN.sub("#", a) != _FLOAT_TOKEN.sub("#", b):
        return False
    return all(_floats_close(float(x), float(y), rtol) for x, y in zip(fa, fb, strict=True))


def assert_matches_golden(
    name: str,
    out_dir: pathlib.Path,
    *,
    rtol: float = 0.0,
    ignore: Sequence[str] = (),
    ignore_lines: Sequence[str] = (),
) -> None:
    """Each golden file of ``name`` equals the pipeline's output file: JSON by value (the provenance keys left out),
    parquet frame by frame, any other file line by line. The bar (refit spec section 9: the
    author sets no tolerance; both values are the OWNER's, rulings of 2026-11-23): a float compares at
    `CPU_LAST_BIT_RTOL`, and everything else exactly, in the environment that made the goldens: the exact ``uv.lock`` at
    Python 3.12, where the CI ``goldens`` job runs these tests (a stored output does not hold across library versions,
    `tests/test_ci_golden_job_wired.py`). ``rtol`` is the wider tolerance of an entry whose difference between
    environments is a float from an iterative fit (1e-9), with its cause recorded in its `_moved_goldens.Entry`."""
    tol = max(rtol, CPU_LAST_BIT_RTOL)
    rec = json.loads((GOLDENS / name / "RECORD.json").read_text(encoding="utf-8"))

    def same(a, b, where):
        if isinstance(a, dict) and isinstance(b, dict):
            assert set(a) == set(b), f"{where}: keys {sorted(set(a) ^ set(b))}"
            for k in a:
                same(a[k], b[k], f"{where}.{k}")
        elif isinstance(a, list) and isinstance(b, list):
            assert len(a) == len(b), f"{where}: length {len(a)} != {len(b)}"
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                same(x, y, f"{where}[{i}]")
        elif isinstance(a, float) or isinstance(b, float):
            # a number against a missing value (or any other type) is a difference, reported with its place
            assert isinstance(a, (int, float)) and isinstance(b, (int, float)), f"{where}: {a!r} != {b!r}"
            assert _floats_close(a, b, tol), f"{where}: {a} != {b}"
        else:
            assert a == b, f"{where}: {a!r} != {b!r}"

    for f in rec["files"]:
        golden = GOLDENS / name / rec.get("golden_names", {}).get(f, f)
        got = out_dir / rec.get("pipeline_names", {}).get(f, f)
        assert got.is_file(), f"{name}: the pipeline wrote no {f}"
        if f.endswith(".json"):
            skip = frozenset(ignore)
            same(
                _strip(json.loads(golden.read_text("utf-8")), skip), _strip(json.loads(got.read_text("utf-8")), skip), f
            )
        elif f.endswith(".parquet"):
            assert_frames_match(pd.read_parquet(golden), pd.read_parquet(got), rtol=rtol)
        else:  # a text file (what the main printed): line ends normalized, the ``ignore_lines`` left out
            drop = [re.compile(p) for p in ignore_lines]
            norm = [
                [ln for ln in x.read_text(encoding="utf-8").splitlines() if not any(d.search(ln) for d in drop)]
                for x in (golden, got)
            ]
            same_lines = len(norm[0]) == len(norm[1]) and all(
                _lines_match(a, b, tol) for a, b in zip(norm[0], norm[1], strict=True)
            )
            assert same_lines, f"{name}: {f} differs"
