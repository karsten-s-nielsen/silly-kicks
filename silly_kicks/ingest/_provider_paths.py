"""The shared parts of a provider event table that is declared by path (ADR-142): one column per leaf path of a
nested event record, typed by its measured kind, and the event key that names its ``events`` row.

The StatsBomb and Gradient Sports adapters declare their event paths as :data:`EventPath` entries (generated from the
measured kinds) and flatten each record with :func:`flatten`.
"""

from __future__ import annotations

from collections.abc import Container, Mapping

import pyarrow as pa

from silly_kicks.ingest.schema import IdForm, Kind, column, common_tables, field_kind

__all__ = ["EventPath", "event_key_columns", "flatten", "given_name", "path_column"]

EventPath = tuple[str, Kind, IdForm | None, bool]
"""One declared path: its name (the column name), its kind, its id form (ids only) and whether it holds a list."""


def given_name(name: str, kind: Kind) -> str:
    """The column name of a provider path: the path, or the path with the suffix ``_given`` where a common table has
    a column of that name with another kind (one name has one kind in the format).

    Examples:
        >>> given_name("sequence", Kind.REAL), given_name("sequence", Kind.COUNT), given_name("pass.length", Kind.REAL)
        ('sequence_given', 'sequence', 'pass.length')
    """
    kinds = {field_kind(field) for table in common_tables() for field in table.schema if field.name == name}
    return f"{name}_given" if kinds - {kind} else name


def path_column(name: str, kind: Kind, form: IdForm | None, is_list: bool) -> pa.Field:
    """The nullable column of one declared path, named by :func:`given_name`.

    Examples:
        >>> path_column("pass.length", Kind.REAL, None, False).type
        DataType(double)
    """
    return column(given_name(name, kind), kind, nullable=True, id_form=form, is_list=is_list)


def event_key_columns() -> list[pa.Field]:
    """The key of a provider event table: ``game_id``, ``event_id`` and ``copy_index``, as the key of ``events``.

    Examples:
        >>> [field.name for field in event_key_columns()]
        ['game_id', 'event_id', 'copy_index']
    """
    return [
        column("game_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER),
        column("event_id", Kind.ID, nullable=False, id_form=IdForm.BY_PROVIDER),
        column("copy_index", Kind.COUNT, nullable=False),
    ]


def flatten(
    value: object,
    prefix: str,
    leaves: dict[str, object],
    lists: dict[str, object],
    child_lists: Container[str],
) -> None:
    """Flatten a nested record by path: each leaf value into ``leaves`` (a list of values is one leaf), and each
    path named in ``child_lists`` (a list of objects with its own table) into ``lists``, unread.

    Examples:
        >>> leaves, lists = {}, {}
        >>> flatten({"a": {"b": 1}, "c": [2, 3], "d": [{"e": 4}]}, "", leaves, lists, {"d"})
        >>> leaves, lists
        ({'a.b': 1, 'c': [2, 3]}, {'d': [{'e': 4}]})
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            flatten(item, f"{prefix}.{key}" if prefix else str(key), leaves, lists, child_lists)
    elif prefix in child_lists:
        lists[prefix] = value
    else:
        leaves[prefix] = value
