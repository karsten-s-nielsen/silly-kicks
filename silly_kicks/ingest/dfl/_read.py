"""The DFL file read: the only I/O of the DFL adapter (ADR-142).

Each reader turns one DFL XML file into plain records of source text, with no type and no rule applied. The pure
map (:mod:`silly_kicks.ingest.dfl._map`) gives each value its kind.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET  # nosemgrep: use-defused-xml  # the provider's own delivery files
from dataclasses import dataclass, field
from pathlib import Path

from silly_kicks.ingest.dfl._errors import DflFileError

__all__ = [
    "DflEventRecord",
    "DflFrameSet",
    "DflMatchInformation",
    "DflPositions",
    "read_events",
    "read_match_information",
    "read_positions",
]


@dataclass(frozen=True)
class DflEventRecord:
    """One ``<Event>`` element of a DFL events file.

    Attributes:
        index: The record's position among the ``<Event>`` elements of its file, from 0.
        type: The tag of the event type element (the ``<Event>``'s one child); ``None`` where it has none.
        attributes: Each attribute path (``Event@EventId``, ``Play/Pass@Direction``, ...) and its source text.
        bare_elements: The paths of the elements under the event type element that hold no attribute.
    """

    index: int
    type: str | None
    attributes: dict[str, str]
    bare_elements: tuple[str, ...] = ()

    def as_record(self) -> dict[str, object]:
        """The whole record, for ``left_out``."""
        return {
            "type": self.type,
            "attributes": self.attributes,
            "bare_elements": list(self.bare_elements),
        }


@dataclass(frozen=True)
class DflEvents:
    """A DFL events file: its request id, its event records in file order, each child of the root that is not an
    ``<Event>`` (its place among the root's children, and the element whole; none is declared), and the root's tag
    and attributes (``root``)."""

    request_id: str | None
    records: tuple[DflEventRecord, ...]
    undeclared_elements: tuple[tuple[int, dict[str, object]], ...] = ()
    root: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DflFrameSet:
    """One ``<FrameSet>`` of a DFL positions file: its attributes and the columns of its ``<Frame>`` elements.

    Attributes:
        attributes: The FrameSet's attributes (``GameSection``, ``MatchId``, ``TeamId``, ``PersonId``).
        frames: Each ``<Frame>`` attribute name and its source texts, one per frame in file order (``None`` where
            a frame does not hold the attribute).
        n_frames: The number of ``<Frame>`` elements.
        frame_children: Per frame index, each child element of that ``<Frame>`` whole (no declared frame has one).
        children: Each child element of the FrameSet that is not a ``<Frame>``, whole (none is declared).
    """

    attributes: dict[str, str]
    frames: dict[str, list[str | None]]
    n_frames: int
    frame_children: dict[int, list[dict[str, object]]] = field(default_factory=dict)
    children: list[dict[str, object]] = field(default_factory=list)


def mixed_text(element: ET.Element) -> str:
    """The non-whitespace text of an element: its text and the tail of each child, stripped.

    At an element's ``end`` event of ``iterparse`` its text and each child's tail are set, also for a child that
    was cleared. No held DFL element has such text.
    """
    parts = [element.text or ""]
    parts.extend(child.tail or "" for child in element)
    return "".join(parts).strip()


def element_head(element: ET.Element) -> dict[str, object]:
    """An element's tag, attributes and text, without its children: the record of a file-level element."""
    record: dict[str, object] = {"element": element.tag, "attributes": dict(element.attrib)}
    text = mixed_text(element)
    if text:
        record["text"] = text
    return record


def element_record(element: ET.Element) -> dict[str, object]:
    """One XML element whole, as a JSON-ready mapping: its tag, attributes, text and child elements."""
    record = element_head(element)
    if len(element):
        record["children"] = [element_record(child) for child in element]
    return record


def _release(element: ET.Element) -> None:
    """Free a read element's content but keep its tail: the tail is text of its parent (:func:`mixed_text`)."""
    tail = element.tail
    element.clear()
    element.tail = tail


def _frame_text(frame: ET.Element) -> dict[str, str]:
    """A frame's attributes, with its non-whitespace text as the attribute ``#text`` (no declared frame has one)."""
    text = mixed_text(frame)
    return {**frame.attrib, "#text": text} if text else frame.attrib


_ROOT = "PutDataRequest"


def _check_root(element: ET.Element, source: str, path: str | Path) -> None:
    """A file whose root is not ``PutDataRequest`` is not a DFL delivery: a damaged file."""
    if element.tag != _ROOT:
        raise DflFileError(source, "root", element.tag, f"is the root, not {_ROOT}: not a DFL delivery", str(path))


@dataclass(frozen=True)
class DflMatchInformation:
    """A DFL match information file, as source text.

    Attributes:
        general: The ``<General>`` attributes.
        environment: The ``<Environment>`` attributes.
        teams: Per ``<Team>``: its attributes and the attributes of each of its ``<Player>`` elements.
        document: The whole file, root first (:func:`element_record`).
    """

    general: dict[str, str]
    environment: dict[str, str]
    teams: tuple[tuple[dict[str, str], tuple[dict[str, str], ...]], ...] = field(default=())
    document: dict[str, object] = field(default_factory=dict)


def _walk(element: ET.Element, path: str, attributes: dict[str, str], bare: list[str], record: str) -> None:
    if element.attrib:
        for name, value in element.attrib.items():
            key = f"{path}@{name}"
            if key in attributes:
                raise DflFileError("dfl_events", record, key, "occurs twice in one record")
            attributes[key] = value
    else:
        bare.append(path)
    text = mixed_text(element)
    if text:  # no declared path: the record goes whole to left_out as well
        attributes[f"{path}#text"] = text
    for child in element:
        _walk(child, f"{path}/{child.tag}", attributes, bare, record)


def read_events(path: str | Path) -> DflEvents:
    """Read a DFL events file (``PutDataRequest`` of ``<Event>`` elements).

    Raises:
        DflFileError: for a file whose root is not ``PutDataRequest``, a file with no ``PutDataRequest@RequestId``, an
            ``<Event>`` with more than one child, or one attribute path twice in one record.
    """
    request_id: str | None = None
    root: dict[str, object] = {}
    records: list[DflEventRecord] = []
    undeclared: list[tuple[int, dict[str, object]]] = []
    depth = n_root_children = 0
    for parse_event, element in ET.iterparse(str(path), events=("start", "end")):  # noqa: S314
        if parse_event == "start":
            depth += 1
            if depth == 1:
                _check_root(element, "dfl_events", path)
                request_id = element.get("RequestId")
            elif depth == 2:
                n_root_children += 1
            continue
        depth -= 1
        if depth == 0:
            root = element_head(element)
            continue
        if depth == 1 and element.tag != "Event":
            undeclared.append((n_root_children - 1, element_record(element)))
            _release(element)
            continue
        if element.tag != "Event" or depth != 1:
            continue
        record = f"Event {len(records)}"
        children = list(element)
        if len(children) > 1:
            raise DflFileError("dfl_events", record, "Event", f"has {len(children)} type elements", str(path))
        attributes = {f"Event@{name}": value for name, value in element.attrib.items()}
        if children:
            text = "".join([element.text or "", children[0].tail or ""]).strip()
        else:
            text = (element.text or "").strip()
        if text:  # no declared path: the record goes whole to left_out as well
            attributes["Event#text"] = text
        bare: list[str] = []
        event_type = None
        if children:
            event_type = children[0].tag
            try:
                _walk(children[0], event_type, attributes, bare, record)
            except DflFileError as error:
                raise error.in_file(path) from None
        records.append(DflEventRecord(len(records), event_type, attributes, tuple(bare)))
        _release(element)
    if not request_id:
        raise DflFileError("dfl_events", "PutDataRequest", "RequestId", "has no value", str(path))
    return DflEvents(request_id, tuple(records), tuple(undeclared), root)


@dataclass(frozen=True)
class DflPositions:
    """A DFL positions file, as source text.

    Attributes:
        framesets: The FrameSets in file order.
        undeclared_elements: Each child of the root that is not ``<Positions>`` (its place among the root's
            children, and the element whole; none is declared).
        positions_children: Each child of ``<Positions>`` that is not a ``<FrameSet>`` (its place among the children
            of ``<Positions>``, and the element whole); the pitch-size ``<MetaData>`` is one.
        root: The root's tag, attributes and text.
        positions: Each ``<Positions>`` element's place among the root's children, and its tag, attributes and text.
    """

    framesets: tuple[DflFrameSet, ...]
    undeclared_elements: tuple[tuple[int, dict[str, object]], ...] = ()
    positions_children: tuple[tuple[int, dict[str, object]], ...] = ()
    root: dict[str, object] = field(default_factory=dict)
    positions: tuple[tuple[int, dict[str, object]], ...] = ()


def read_positions(path: str | Path) -> DflPositions:
    """Read a DFL positions file: each ``<FrameSet>`` of ``<Positions>`` with its frames as columns of source text.

    The text of a frame or a FrameSet (none is declared) is kept as its attribute ``#text``.

    Raises:
        DflFileError: for a file whose root is not ``PutDataRequest``.
    """
    framesets: list[DflFrameSet] = []
    undeclared: list[tuple[int, dict[str, object]]] = []
    positions_children: list[tuple[int, dict[str, object]]] = []
    root: dict[str, object] = {}
    positions: list[tuple[int, dict[str, object]]] = []
    depth = n_root_children = n_positions_children = 0
    in_positions = False
    for parse_event, element in ET.iterparse(str(path), events=("start", "end")):  # noqa: S314
        if parse_event == "start":
            depth += 1
            if depth == 1:
                _check_root(element, "dfl_positions", path)
            elif depth == 2:
                n_root_children += 1
                in_positions = element.tag == "Positions"
            elif depth == 3 and in_positions:
                n_positions_children += 1
            continue
        depth -= 1
        if depth == 0:
            root = element_head(element)
            continue
        if depth == 1:
            if element.tag != "Positions":
                undeclared.append((n_root_children - 1, element_record(element)))
                _release(element)
            else:
                positions.append((n_root_children - 1, element_head(element)))
            in_positions = False
            continue
        if depth != 2 or not in_positions:
            continue
        if element.tag != "FrameSet":
            positions_children.append((n_positions_children - 1, element_record(element)))
            _release(element)
            continue
        frame_elements = [child for child in element if child.tag == "Frame"]
        frames = [
            frame.attrib if not ((frame.text and not frame.text.isspace()) or len(frame)) else _frame_text(frame)
            for frame in frame_elements
        ]
        names = sorted({name for frame in frames for name in frame})
        columns: dict[str, list[str | None]] = {name: [frame.get(name) for frame in frames] for name in names}
        frame_children = {
            i: [element_record(child) for child in frame] for i, frame in enumerate(frame_elements) if len(frame)
        }
        children = [element_record(child) for child in element if child.tag != "Frame"]
        attributes = dict(element.attrib)
        text = mixed_text(element)
        if text:  # no declared attribute: the FrameSet's left_out row holds it
            attributes["#text"] = text
        framesets.append(DflFrameSet(attributes, columns, len(frames), frame_children, children))
        _release(element)
    return DflPositions(tuple(framesets), tuple(undeclared), tuple(positions_children), root, tuple(positions))


def read_match_information(path: str | Path) -> DflMatchInformation:
    """Read a DFL match information file (``<MatchInformation>``).

    Raises:
        DflFileError: for a file whose root is not ``PutDataRequest``, or with no ``<General>``.
    """
    root = ET.parse(str(path)).getroot()  # noqa: S314
    _check_root(root, "dfl_match_information", path)
    general = root.find(".//General")
    environment = root.find(".//Environment")
    if general is None:
        raise DflFileError("dfl_match_information", "MatchInformation", "General", "is absent", str(path))
    teams = tuple(
        (dict(team.attrib), tuple(dict(player.attrib) for player in team.iter("Player"))) for team in root.iter("Team")
    )
    return DflMatchInformation(
        general=dict(general.attrib),
        environment={} if environment is None else dict(environment.attrib),
        teams=teams,
        document=element_record(root),
    )
