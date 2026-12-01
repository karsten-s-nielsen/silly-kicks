"""Deterministic synthetic match for the TF-58 coordination suite (Tasks 15-18): single-sourced in
`scripts._toy_coordination` (refit 4.144.0), which the coordination pipelines' toy corpora also build from."""

from scripts._toy_coordination import make_coordination_actions, make_coordination_match

__all__ = ["make_coordination_actions", "make_coordination_match"]
