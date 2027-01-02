"""The population gate for the readers of a keeper's place (ADR-109; the ADR-056 rule "derive the population from the
code, assert it EXACTLY").

A keeper whom no camera saw has a place that the provider estimated. A reader takes that place and says so with a mark
(a ``*_reads_estimate`` column), or it leaves the row out. A reader that does neither gives a value that nobody can tell
from a seen one. This test derives, from the source, each production module that touches a keeper-row token. Each one
asks whether the keeper was seen (``_READERS``), or it stands in ``_OUT_OF_SCOPE`` with its reason. Both lists are
exact.

Limit: the scan finds a literal token. It does not see a consumer behind a shared resolver, such as the kernels of
``pre_shot_gk_*``, which read ``ctx.defending_gk_rows``: ``tracking/utils.py`` puts the mark on those rows, and the test
of each such value holds its mark.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import silly_kicks

_PKG_ROOT = Path(silly_kicks.__file__).parent

# The keeper-row tokens whose readers must ask whether the keeper was seen, or be exempt.
_KEEPER_TOKENS = ("is_goalkeeper", "defending_gk_player_id", "_resolve_a_keeper_id")

# A module ASKS iff it names one of the functions of the rule, or a mark.
_SEEN_SYMBOLS = (
    "keeper_detected",
    "resolve_keeper_xy",
    "detection_aware_provider",
    "detected_mask",
    "seen_rows",
    "reads_estimate",
)

# Each module of the population that asks. Exact: a new one comes in with its test, and one that stops asking is red.
_READERS = {
    "atomic/tracking/features.py",
    "coordination/_signals.py",
    "corners/_keeper.py",
    "feature_glossary.py",
    "gk_decision/_reconstruct.py",
    "gkdv/_engine.py",
    "gkdv/_probe.py",
    "restdefense/_compute.py",
    "restdefense/_counterfactual.py",
    "restdefense/_danger.py",
    "restdefense/_probe.py",
    "restdefense/_structure.py",
    "tracking/_ghost_gk.py",
    "tracking/_ghost_outfield.py",
    "tracking/_gk_geometry.py",
    "tracking/_provider_visibility.py",
    "tracking/_visibility.py",
    "tracking/features.py",
    "tracking/utils.py",
    "xg/_features.py",
}

# Out-of-scope allowlist: a keeper-token module that legitimately does NOT ask, each with its reason.
# Keyed by path relative to the silly_kicks package root (POSIX). Derived from the TF-64 keeper-
# position-reader classification; every entry is either an exclusion-only use (the keeper is filtered
# OUT, never read), an identity/presence resolver (resolves WHO, never consumes x/y), a build/parse/
# schema site, a physics-over-all-players surface (detection handled at corpus admission), a
# model training-target, a published-faithful feature set, or a docstring-only mention.
_OUT_OF_SCOPE: dict[str, str] = {
    # -- exclusion-only: `~is_goalkeeper` builds an outfield-only pool; keeper position never read --
    "coordination/_gaps.py": "exclusion-only: the error of a gap is that of outfield players",
    "positioning/_compute.py": "exclusion-only: keeper filtered out of the movable candidate pool",
    "tracking/_cover_shadows.py": "exclusion-only: keeper excluded from blocker/receiver pools",
    "tracking/_defensive_line.py": "exclusion-only: defensive line is outfield-only",
    "tracking/_line_breaking.py": "exclusion-only: non-ball non-GK unit",
    "tracking/_off_ball_runs.py": "exclusion-only: outfield runs",
    "tracking/_opponent_resolution.py": "exclusion-only: opponents are non-GK",
    "tracking/_player_influence.py": "exclusion-only: outfield player influence",
    "tracking/_receiver.py": "exclusion-only: opponent outfield receivers",
    "tracking/_structural_pass.py": "exclusion-only: defenders = opponent outfield",
    "tracking/_team_shape.py": "exclusion-only: team shape is outfield-only",
    "tracking/_collective.py": "opt-in include_goalkeeper, default-excludes; TF-31/44 collective variables",
    "tracking/defensive_credit/_line_break_signal.py": "exclusion-only: ~is_goalkeeper",
    "tracking/defensive_credit/_resolution.py": "exclusion-only: non-GK opponents",
    # -- identity / presence resolvers: resolve WHO the keeper is, never consume x/y as a metric --
    "keeper_identity.py": "identity resolver: resolves player_id/rung, never reads x/y",
    "tracking/_gk_resolve.py": "identity + resolve_defended_goals orientation primitive (ADR-055)",
    "tracking/_run_features.py": "orchestration docstring; wires the pre_shot_gk_* family, which gives the mark",
    "shot_stopping/_compute.py": "event-derived: pre-stamped defending_gk_player_id + psxg, no frame read",
    "spadl/utils.py": "keeper identity from keeper actions, both twins; add_pre_shot_gk_* gives the mark",
    # -- build / parse / schema / fixture: derive or declare the flag, no metric compute --
    "bridge.py": "build-time flag from the typed players table (ADR-145)",
    "providers/gradientsports/appearances.py": "roster classification at parse time",
    "reflection.py": "reflection-kind registry entry",
    "tracking/_chirality.py": "synthetic probe-frame construction",
    "tracking/_feature_contract.py": "synthetic fixture construction",
    "tracking/_gk_identification.py": "DERIVES the is_goalkeeper flag (frame construction)",
    "tracking/_snapshot.py": "frame construction from provider snapshot",
    "tracking/frame_checks.py": "counts the keepers of each team; it reads no keeper position (ADR-145)",
    "tracking/gradientsports.py": "build-time flag derivation",
    "tracking/kloppy.py": "build-time frame conversion",
    "tracking/metrica.py": "build-time frame conversion",
    "tracking/schema.py": "schema dtype/domain declaration",
    "vaep/feature_framework.py": "empty-frame schema for xfn column discovery; no row data",
    # -- physics over ALL players (keeper is one of 22; detection handled at corpus admission) --
    "tracking/_das_pack.py": "DAS native physics input port; all-player simulation (ADR-107)",
    # the shape graph reads is_goalkeeper only to EXCLUDE keepers from its outfield selection (tracking-batch W5.2)
    "tracking/_shape_graph.py": "shape graph: keepers excluded from the outfield selection; no keeper position read",
    # the spearman player extraction moved from _spearman.py into the columnar frame index (tracking-batch W2)
    "tracking/pitch_control/_index.py": "pitch-control physics; keeper is one simulated player (TF-7)",
    # -- model training targets / validation harnesses (keeper position is the TARGET, not an input) --
    "tracking/_model_eval.py": "ghost-GK substitution-delta validation harness, not a production metric",
    # -- orientation primitive --
    "tracking/direction.py": "orientation primitive: keeper median x fixes whole-frame orientation (ADR-029)",
    "ingest/_anchor.py": "ingestion orientation check: the home keepers' median x per period (ADR-142)",
    # -- ingestion format (ADR-142): the native keeper flag set at build time, and its schema declaration --
    "ingest/dfl/_map.py": "build-time flag from the provider's playing position",
    "ingest/gradientsports/_map.py": "build-time flag from the provider's roster position",
    "ingest/skillcorner/_map.py": "build-time flag from the provider's role acronym",
    "ingest/statsbomb/_map.py": "build-time flag from the provider's lineup positions",
    "ingest/wyscout/_map.py": "build-time flag from the provider's main role",
    "ingest/schema.py": "schema declaration of the is_goalkeeper flag columns",
    # -- published-faithful feature sets (GK block is part of the paper's established contract) --
    "tracking/_xshot_occurrence.py": "xShot (Anzer & Bauer) faithful 27-feature set; GK is published contract",
    "tracking/_xcross_attempt.py": "xCross faithful feature set; GK block is the published contract",
    "tracking/_two_arm_model.py": "the shared body of xShot and xCross; asks only if the keeper row has a position",
    # -- opt-in, default-exclude (not an E7 pre_shot metric) --
    "tracking/_packing.py": "TF-49 opt-in include_gk, default-excludes; no default xfns",
    "coordination/_compute.py": "TF-58 opt-in include_goalkeeper per family (cluster incl. GK by Duarte's method)",
    # -- counting primitive: gating is delegated to the (gated) caller's include_gk flag --
    "restdefense/_counting.py": "count_goalside primitive; the gated caller (_structure.py) decides include_gk",
}


def _module_text_outside_docstrings(path: Path) -> tuple[str, bool]:
    """Return (scannable source with module/func/class docstrings blanked, parsed_ok)."""
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src, False
    # Blank out docstrings so a required-columns docstring mention is not a false reader.
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                ds = node.body[0]
                for ln in range(ds.lineno - 1, ds.end_lineno or ds.lineno):
                    lines[ln] = ""
    return "\n".join(lines), True


def _keeper_token_modules() -> dict[str, str]:
    """DERIVE the population: production modules whose non-docstring source references a keeper
    token. Returns {relpath: text}."""
    out: dict[str, str] = {}
    for path in sorted(_PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        text, _ok = _module_text_outside_docstrings(path)
        if any(tok in text for tok in _KEEPER_TOKENS):
            out[path.relative_to(_PKG_ROOT).as_posix()] = text
    return out


def _asks(text: str) -> bool:
    text = text.lower()  # the constant of a column of a mark has its name in capitals
    return any(sym in text for sym in _SEEN_SYMBOLS)


@pytest.mark.repo_guard
def test_every_keeper_position_reader_asks_or_is_allowlisted():
    """Each derived keeper-token module asks whether the keeper was seen, or has its reason in the list."""
    population = _keeper_token_modules()
    offenders = [rel for rel, text in population.items() if not _asks(text) and rel not in _OUT_OF_SCOPE]
    assert not offenders, (
        "reader(s) of a keeper's place that do not say if the place is an estimate -- give the value a mark (see "
        f"resolve_keeper_xy / keeper_detected) or add a reasoned _OUT_OF_SCOPE entry: {offenders}"
    )


@pytest.mark.repo_guard
def test_the_list_of_the_readers_is_exact():
    assert {rel for rel, text in _keeper_token_modules().items() if _asks(text)} == _READERS


@pytest.mark.repo_guard
def test_allowlist_has_no_stale_entries():
    """Both-directions (ADR-056): every _OUT_OF_SCOPE entry is still in the derived population, and
    still does not ask (a module that asks must not sit in the exemption list)."""
    population = _keeper_token_modules()
    stale = [rel for rel in _OUT_OF_SCOPE if rel not in population]
    assert not stale, f"stale _OUT_OF_SCOPE entries no longer in the population: {stale}"
    wrongly_listed = [rel for rel in _OUT_OF_SCOPE if rel in population and _asks(population[rel])]
    assert not wrongly_listed, (
        f"these _OUT_OF_SCOPE modules now ask whether the keeper was seen -- drop them from the list: {wrongly_listed}"
    )


def test_the_gate_catches_an_unmarked_reader_plant():
    """Non-vacuity (ADR-056): a synthetic reader of a keeper's place with no mark and no entry is flagged."""
    plant = "df = frames[frames['is_goalkeeper']]\ngx = df.iloc[0]['x']\n"
    assert any(tok in plant for tok in _KEEPER_TOKENS) and not _asks(plant)
    assert "plant_module.py" not in _OUT_OF_SCOPE
