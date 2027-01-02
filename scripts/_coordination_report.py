"""The pages of the coordination run: ``report.md``, and ``camera_error.md`` with the measured error of each metric
under a broadcast camera."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from scripts import _coordination_thresholds as thr
from scripts._coordination_bars import DECILES

#: What each hypothesis says, and its verdict in the first run (October 2026, release 4.129.0). They are words here and
#: no read of the committed results, so a later run with the same numbers gives the same page.
_HYPOTHESES = {
    "H1": (
        "The centres of the two teams move in step, more steadily along the pitch than across (Bourbousson 2010)",
        True,
    ),
    "H2": ("The spreads of the two teams grow and shrink together, with a short lag (Moura 2016)", True),
    "H3": (
        "Early in a possession that ends in a shot, the teams are more often in anti-phase, and the attack alone "
        "changes more often, than before a tackle (Moura 2016)",
        False,
    ),
    "H4": ("The area and the spread of a team change slowly, and more slowly in the second half (Moura 2013)", False),
    "H5": (
        "The players of a team move in step more along the pitch than across, and equally with and without the ball "
        "(Duarte 2013)",
        True,
    ),
    "H6": ("How often two players are near in phase (Folgado 2014)", None),
    "H7": (
        "The difference between the stretches of the two teams has two states, and it changes sides after a change of "
        "possession (Bourbousson 2010)",
        False,
    ),
}
_VERDICT = {None: "descriptive", True: "PASS", False: "FAIL"}
_CELLS = (*map(str, DECILES), "halves")
_UNITS = (
    (r"_deg$", ", degrees"),
    (r"_m$", ", m"),
    (r"_s$", ", s"),
    (r"_cpm$", ", cycles a minute"),
    (r"_min$", ", a minute"),
)
_TERMS = (
    "- **Of**: the level, the signals and the axis that the metric reads.",
    "- **from 0.4**: the possessions in which the camera saw 0.4 of the signal or more, and less than 0.5.",
    "- **Error**: the middle distance between the value under the camera and the value with each player in view.",
    "- **Spread**: how much the true values differ between the rows. The rule of the bar asks for an error of at most "
    "half of the spread, and for an angle also of a fixed size.",
    "- **Bar**: the library gives a value where the camera saw at least this share of the signal. 1.0 asks for all.",
    "- **Signed error**: how far the camera moves the mean, from the bar up. A dash stands at a bar of 1.0.",
    "- **At rest**: the part of the rows whose true value stands at an end of its range, and how often the camera "
    "gives the same value there.",
    "- **One match out**: the lowest and the highest bar when one match is left out.",
)
_READ = (
    "A cell gives the middle error and the spread of the rows beside it. A dash means that fewer than five matches "
    "have a row to judge. A bin that is empty with and without the camera is no measured agreement of a value. Read "
    "the error of the other rows."
)
_RELIABILITY = (
    "> A column has one construct for each level, pair of signals and axis. So the median is not the reliability of",
    "> the column. 1 means that each team, player or pair has the same value in both halves of a match. 0 means that",
    "> the value in one half says nothing about the other half. Between them, the number is the share of the spread",
    "> that lies between the teams, players or pairs. For angles that spread widely, a number between 0 and 1 reads",
    "> lower than for a length.",
    f"> `unmeasurable`: fewer than {thr.RELIABILITY_MIN_N_GROUPS} teams, players or pairs have two values, the angles "
    "have no main direction, or the 95%",
    f"> interval is missing or wider than {2 * thr.RELIABILITY_MAX_CI_HALFWIDTH:g}. No other value takes its place.",
)


def _number(x: float | None) -> str:
    return "-" if x is None else f"{x:.3g}"


def _name(construct: str) -> tuple[str, str]:
    """The metric with its unit, and the signals and the axis that it reads."""
    column, *rest = (part.partition("=")[2] for part in construct.split("|"))
    unit = next((unit for pattern, unit in _UNITS if re.search(pattern, column)), "")
    return f"`{column}`{unit}", ", ".join(rest)


def _line(construct: str, bar: float, own: Mapping[str, Any]) -> str:
    cells = (own["cells"].get(at, {}) for at in _CELLS)
    errors = [f"{_number(c['error'])} of {_number(c['spread'])}" if "error" in c else "-" for c in cells]
    rest = f"{own['rest']:.0%}" + ("" if own["rest_agreed"] is None else f", agrees on {own['rest_agreed']:.0%}")
    return "| " + " | ".join([*_name(construct), *errors, str(bar), _number(own["signed"]), rest]) + " |"


def _entry(construct: str, bar: Mapping[str, Any], own: Mapping[str, Any]) -> str:
    """One entry below 1.0: what the lowest tenth that it opens rests on, and each higher bar that fails for a match."""
    cell = bar["rows"][str(bar["bar"])]
    low, high = cell["interval"]
    failed = [
        d for d, m in bar["matches"].items() if float(d) > bar["bar"] and m.get("error", 0.0) > m.get("limit", 0.0)
    ]
    says = [f"{at} fails for a match" for at in failed]
    if own.get("sign_right") is not None:
        says.append(f"the sign is right in {own['sign_right']:.0%}")
    numbers = (f"{_number(cell['error'])} ({_number(low)} to {_number(high)})", _number(cell["spread"]))
    counts = (str(cell["rows"]), str(cell["matches"]), "{} to {}".format(*bar["one_match_out"]))
    return "| " + " | ".join([*_name(construct), str(bar["bar"]), *numbers, *counts, "; ".join(says) or "-"]) + " |"


def render_camera_error(derivation: Mapping[str, Any]) -> str:
    """``camera_error.md``: for each camera a table with a line for each construct, and one of the entries below 1.0."""
    lines = ["# The measured error of the coordination metrics under a broadcast camera", "", *_TERMS, ""]
    for provider, camera in derivation["cameras"].items():
        width = camera["width"]
        if width["width_m"] is None:
            lines += [f"## {provider}: no camera test", "", f"No width: {width['why']}. Each bar is 1.0.", ""]
            continue
        lines += [
            f"## {provider}: a camera of {width['width_m']:.1f} m that sees {width['share']:.1%} of the outfield",
            "",
            f"Its parameters: filter {camera['cutoff_hz']:.2f} Hz, {camera['analysis_hz']:g} samples a second, "
            f"a gap of {camera['max_detection_gap_s']:g} s ends a run.",
            "",
            _READ,
            "",
        ]
        heads = ["Metric", "Of", *(f"from {d}" for d in DECILES), "Whole halves", "Bar", "Signed error", "At rest"]
        bars, measured = camera["bars"], camera["measured"]
        for family in sorted({b["family"] for b in bars.values()}):
            lines += [f"### {family}", "", "| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
            lines += [_line(c, bars[c]["bar"], measured[c]) for c in sorted(bars) if bars[c]["family"] == family]
            lines.append("")
        heads = ["Metric", "Of", "Bar", "Error (95%)", "Spread", "Rows", "Matches", "One match out", "Beside it"]
        lines += [
            f"### Each entry below 1.0, {provider}",
            "",
            "| " + " | ".join(heads) + " |",
            "|" + "---|" * len(heads),
        ]
        lines += [_entry(c, bars[c], measured[c]) for c in sorted(bars) if bars[c]["bar"] in DECILES]
        lines.append("")
    return "\n".join(lines) + "\n"


def render_report(report: Mapping[str, Any]) -> str:
    """``report.md``: the metrics report for a reader, and the first page to read. It names no commit: a later run with
    the same numbers gives the same bytes."""
    lines = ["# TF-58 team coordination -- D3 validation", ""]
    lines.append(f"Gated hypotheses pass: **{report['gated_pass']}** (H6 is descriptive).")
    lines.append("")
    lines.append("## Hypotheses (recorded findings; nothing dropped)")
    lines += ["", "| Hypothesis | What it says | October 2026 | This run |", "|---|---|---|---|"]
    lines += [
        f"| {h} | {says} | {_VERDICT[old]} | {_VERDICT[report['hypotheses'][h]['pass']]} |"
        for h, (says, old) in _HYPOTHESES.items()
    ]
    lines += [
        "",
        "PASS: these matches show it. FAIL: they do not, or too few rows have a value. Descriptive: no verdict.",
    ]
    rest = report["halves_with_a_value"]
    says = ", ".join(f"{n['halves']} halves of {n['matches']} matches of {name}" for name, n in sorted(rest.items()))
    few = [f"{n['matches']} matches do not tell teams apart." for n in rest.values() if len(rest) == 1]
    lines += ["", " ".join([f"They rest on {says or 'no half with a value'}.", *few]), ""]
    lines.append("## Reliability per column (DESCRIPTIVE: median + range across the column's constructs)")
    lines += ["", *_RELIABILITY, ""]
    summary = report.get("column_summary", {})
    for col in sorted(summary):
        s = summary[col]
        med = s["reliability_median"]
        med_str = f"{med:.2f}" if med is not None else "n/a"
        rng = (
            f"[{s['reliability_min']:.2f}, {s['reliability_max']:.2f}]" if s["reliability_min"] is not None else "[n/a]"
        )
        lines.append(
            f"- `{col}`: median {med_str} {rng} over {s['n_measured']}/{s['n_constructs']} measured constructs"
            f" ({s['n_unmeasurable']} unmeasurable)"
        )
    lines.append("")
    lines.append("## Honesty (bounds on what these reliabilities mean)")
    for line in report.get("honesty", []):
        lines.append(f"- {line}")
    lines.append("")
    lines.append(
        f"Metric columns with no value, or with one value in all rows: {report['liveness']['n_dead']}. `metrics.json` "
        "names them (`liveness`, `dead`)."
    )
    return "\n".join(lines) + "\n"
