"""F1b (ADR-106) — frame-coordinate reads upcast to float64 at the compute boundary.

Tracking-frame coordinates are stored float32 (memory), but every compute path upcasts the coord slice
to float64 at its kernel boundary so the ONLY numeric drift is the deterministic storage-rounding
(~1e-5 m) and the numba `@njit` kernels keep their float64 signatures (the ADR-076 bit-identity
contract; separately guarded by the numba-parity gates). This gate pins the pattern forward: a
coordinate column read into numpy via ``.to_numpy()`` / ``.values`` inside a tracking kernel must
declare ``dtype=...float64`` (or be exempt-with-reason), so a future kernel cannot silently compute in
float32.

Scope + known limit: the gate covers the ``df[[...coord...]].to_numpy()`` / ``.values`` read idiom (the
class that admits a silent float32 compute). It does NOT prove exhaustiveness over every conceivable
float32-compute path (e.g. arithmetic on a float32 Series before ``to_numpy``); the numba-parity gates
(ADR-076) are the correctness backstop for the boundary that actually matters. Cite this gate as covering
its idiom, not the whole defect class (the AGENTS.md completeness-by-enumeration lesson).
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.repo_guard

_COORD_LITERALS = {"x", "y", "z", "x_smoothed", "y_smoothed"}
_KERNEL_DIRS = (
    Path("silly_kicks/tracking"),
    Path("silly_kicks/tracking/pitch_control"),
    Path("silly_kicks/tracking/preprocess"),
    Path("silly_kicks/coordination"),
    Path("silly_kicks/coordination/_kernels"),  # nested; non-recursive glob needs it explicit (TF-58)
)

# (module_path, reason). A coord read that legitimately need not upcast (e.g. it is immediately
# astype'd, or the values are non-numeric). Empty today; grows only with a stated reason.
_UPCAST_EXEMPT: dict[str, str] = {}

# (module_path, function) -> reason. A narrower exemption: only the reads inside the named function, so every other
# read of the module stays gated.
_GHOST_STORED_DTYPE = (
    "the shared ghost-GK feature kernel `_ghost_feature_row` takes x/y in their STORED dtype by design (refit 4.144.0, "
    "the hot-spot work): main computed some ghost features as float32 Series arithmetic (the line width "
    "`Series.max() - Series.min()`, now `_value_range`), and the refactor is bit-identical to main (its oracle, "
    "tests/oracles/_reference/ghost_gk_features.py). An upcast here would change the features, i.e. retrain-level."
)
_UPCAST_EXEMPT_FUNCTIONS: dict[tuple[str, str], str] = {
    ("silly_kicks/tracking/_ghost_gk.py", "extract_ghost_gk_features"): _GHOST_STORED_DTYPE,
    ("silly_kicks/tracking/_ghost_gk.py", "_extract_all_ghost_gk_features"): _GHOST_STORED_DTYPE,
}


def _exempt_lines(tree: ast.AST, rel: str) -> set[int]:
    """The lines of the functions ``_UPCAST_EXEMPT_FUNCTIONS`` names in module ``rel``."""
    names = {fn for (mod, fn) in _UPCAST_EXEMPT_FUNCTIONS if mod == rel}
    return {
        line
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name in names
        for line in range(n.lineno, (n.end_lineno or n.lineno) + 1)
    }


def _kernel_files() -> list[Path]:
    out: list[Path] = []
    for d in _KERNEL_DIRS:
        out.extend(p for p in d.glob("*.py") if not p.name.startswith("__"))
    # dedupe: every glob is *.py non-recursive, so nested entries (pitch_control, preprocess,
    # coordination/_kernels) never overlap their parent dir's files -- set() is belt-and-braces.
    return sorted(set(out))


def _slice_is_coord(node: ast.AST) -> bool:
    """True iff the subscript slice references a coord column literal (a List of str Constants)."""
    sl = node.slice if isinstance(node, ast.Subscript) else None
    if isinstance(sl, ast.List):
        names = {e.value for e in sl.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
        return bool(names & _COORD_LITERALS)
    if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
        return sl.value in _COORD_LITERALS
    return False


def _bare_coord_reads(tree: ast.AST) -> list[int]:
    """Line numbers of coord `.to_numpy()`(no dtype) / `.values` reads on a coord subscript."""
    bad: list[int] = []
    for node in ast.walk(tree):
        # `<coord-subscript>.to_numpy()` with NO dtype -- neither a positional dtype
        # (`.to_numpy(float)`) nor a `dtype=` keyword. A bare `.to_numpy()` yields the float32 storage
        # dtype and computes in float32.
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to_numpy"
            and isinstance(node.func.value, ast.Subscript)
            and _slice_is_coord(node.func.value)
            and not node.args  # a positional first arg IS the dtype (`.to_numpy(float)`)
            and not any(kw.arg == "dtype" for kw in node.keywords)
        ):
            bad.append(node.lineno)
        # `<coord-subscript>.values`
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "values"
            and isinstance(node.value, ast.Subscript)
            and _slice_is_coord(node.value)
        ):
            bad.append(node.lineno)
    return bad


def test_frame_coord_reads_upcast_to_float64():
    violations: dict[str, list[int]] = {}
    for path in _kernel_files():
        rel = path.as_posix()
        if rel in _UPCAST_EXEMPT:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        exempt = _exempt_lines(tree, rel)
        lines = [line for line in _bare_coord_reads(tree) if line not in exempt]
        if lines:
            violations[rel] = lines
    assert not violations, (
        "float32 frame coords read into numpy without a float64 upcast "
        f"(add dtype='float64' to .to_numpy(), or use .to_numpy(dtype='float64') instead of .values): "
        f"{violations}"
    )


def test_upcast_exempt_paths_exist():
    # anti-rot: an exemption for a deleted/renamed file is a silent hole.
    for rel in _UPCAST_EXEMPT:
        assert Path(rel).is_file(), rel


def test_each_exempt_function_exists_and_still_reads_a_bare_coordinate():
    """Anti-rot for the function exemptions: the function exists in its module, and it still holds a bare read (an
    exemption with nothing left to exempt is stale and must go)."""
    for rel, fn in _UPCAST_EXEMPT_FUNCTIONS:
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        spans = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn]
        assert len(spans) == 1, (rel, fn)
        lines = range(spans[0].lineno, (spans[0].end_lineno or spans[0].lineno) + 1)
        assert any(line in lines for line in _bare_coord_reads(tree)), (rel, fn)
