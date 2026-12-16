"""The table of the README: one line for each match, from the JSON files of compare.py.

Usage: python -I -B table.py OUT_FOLDER
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HEAD = (
    "Match | Actions | Rows that both sides have | New ball rows with no position | New rows of an absent player | "
    "Rows that only 4.157.0 has | Links that change | Feature columns that change | Corners / that change | "
    "Other functions that change | With the causes taken out | Store"
)
ORDER = ("gradientsports", "idsse", "skillcorner")
OWN_COLUMN = ("links", "corners", "features")


def line(result: dict) -> list:
    frames, functions = result["frames"], result["functions"]

    def changed(name: str) -> dict:
        return functions[name].get("release", {}).get("tables", {})

    features = "not run"
    if "features" in functions:
        features = len(changed("features").get("", {"changed": {}})["changed"])
    others = [name for name, diff in functions.items() if name not in OWN_COLUMN and "release" in diff]
    corners = result["corners"]
    proof = result["proof_frames"]["ok"] and not result["proof_faults"]
    return [
        f"{result['provider']} {result['match']}",
        f"{result['actions']:,}",
        f"{frames['rows_of_both']:,}",
        f"{frames['new_rows_of_a_ball_with_no_position']:,}",
        f"{frames['new_rows_of_an_absent_player']:,}",
        f"{frames['only_released_player_with_no_position']:,}",
        sum(len(t["changed"]) for t in changed("links").values()),
        features,
        f"{corners['corners']} / {corners.get('corners_with_any_change', 0)}",
        f"{len(others)} of {len(functions) - sum(name in functions for name in OWN_COLUMN)}",
        "equal" if proof else "DIFFERS",
        "equal" if result["store"]["ok"] else "DIFFERS",
    ]


def main() -> None:
    results = [json.loads(p.read_text(encoding="utf-8")) for p in Path(sys.argv[1]).glob("*.json")]
    results.sort(key=lambda r: (ORDER.index(r["provider"]), r["match"]))
    print(f"| {HEAD} |\n|---{'|---:' * HEAD.count('|')}|")
    for result in results:
        print("| " + " | ".join(map(str, line(result))) + " |")


if __name__ == "__main__":
    main()
