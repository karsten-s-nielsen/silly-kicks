"""The digest of the SkillCorner S1 event-verdict listing (refit 4.144.0).

ONE function for the Task-0 producer (`scripts/build_skillcorner_s1_event_validity.py`, an HF pipeline) and the
admission reader (`scripts/_events_admission.py`, which imports the pining loader). A leaf module, so that the
producer's import closure does not reach the pining client (the I1 visibility-blind gate); `_events_admission`
re-exports the name.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping


def listing_digest(matches: Mapping[str, Mapping[str, object]]) -> str:
    """A stable digest of the verdict listing -- single-sourced by the Task-0 producer and the admission reader.

    Over the sorted ``(key, status, event_verdict)`` triples, so a regenerated artifact whose verdicts
    changed gets a new digest (which joins the pass's ``token_inputs``), and a tampered listing fails
    the load-time check.
    """
    h = hashlib.sha256()
    for key in sorted(matches):
        rec = matches[key]
        h.update(f"{key}\x1f{rec.get('status')}\x1f{rec.get('event_verdict')}\x1e".encode())
    return h.hexdigest()
