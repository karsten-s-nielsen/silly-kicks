"""``report.md``, the page of the coordination run."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def render_report(report: Mapping[str, Any]) -> str:
    """``report.md``: the metrics report for a reader, and the first page to read. It names no commit: a later run with
    the same numbers gives the same bytes."""
    lines = ["# TF-58 team coordination -- D3 validation", ""]
    lines.append(f"Gated hypotheses pass: **{report['gated_pass']}** (H6 is descriptive).")
    lines.append("")
    lines.append("## Hypotheses (recorded findings; nothing dropped)")
    for h in ("H1", "H2", "H3", "H4", "H5", "H6", "H7"):
        res = report["hypotheses"].get(h, {})
        verdict = "descriptive" if res.get("pass") is None else ("PASS" if res.get("pass") else "FAIL")
        lines.append(f"- **{h}**: {verdict}")
    lines.append("")
    lines.append("## Reliability per column (DESCRIPTIVE: median + range across the column's constructs)")
    lines.append("")
    lines.append("> Not the column's reliability -- each column spans many constructs (A-09). An `unmeasurable`")
    lines.append("> cell is terminal and is never pooled up a level to rescue power.")
    lines.append("")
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
    lines.append(f"Dead metric columns: {report['liveness']['n_dead']}.")
    return "\n".join(lines) + "\n"
