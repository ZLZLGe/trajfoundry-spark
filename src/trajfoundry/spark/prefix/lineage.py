"""Merge contributor evidence on task-local disk, indexed by final representative."""

from ...json_codec import dumps, loads
from ..bounded import BoundedBuildLimitError


def _location(origin):
    offset = origin.get("source_byte_offset")
    if offset is not None and (type(offset) is not int or offset < 0):
        raise ValueError("invalid raw source byte offset")
    return origin["source_ref"], -1 if offset is None else offset


def _combine(previous, current):
    for field in ("sha256", "captured_at"):
        if previous.get(field, "") != current.get(field, ""):
            raise ValueError("conflicting immutable lineage source")
    previous["reason_codes"] = sorted(
        set(previous.get("reason_codes", ())) | set(current.get("reason_codes", ()))
    )
    severity = {None: -1, "pass": 0, "quarantined": 1, "excluded": 2}
    disposition = max(
        (previous.get("disposition"), current.get("disposition")),
        key=severity.__getitem__,
    )
    if disposition is not None:
        previous["disposition"] = disposition
    return previous


class LineageIndex:
    def __init__(self, db):
        self.db = db
        db.execute(
            "CREATE TABLE sources(target TEXT, source TEXT, offset INTEGER, data BLOB, "
            "PRIMARY KEY(target,source,offset)) WITHOUT ROWID"
        )

    def add(self, target, origins):
        for origin in origins:
            key = (target, *_location(origin))
            row = self.db.execute(
                "SELECT data FROM sources WHERE target=? AND source=? AND offset=?", key
            ).fetchone()
            value = _combine(loads(row[0]), origin) if row else origin
            self.db.execute(
                "INSERT OR REPLACE INTO sources VALUES (?,?,?,?)",
                (*key, dumps(value, sort_keys=True)),
            )

    def read(self, target, payload_size, max_root_bytes):
        # A single output and its lineage must fit the existing root budget.
        # Check on disk, before materializing the complete tuple for the writer.
        size, count = self.db.execute(
            "SELECT coalesce(sum(length(data)+1),0),count(*) FROM sources WHERE target=?",
            (target,),
        ).fetchone()
        if not count:
            raise ValueError("retained trajectory has no lineage")
        if payload_size + size > max_root_bytes:
            raise BoundedBuildLimitError(
                "merged trajectory and lineage exceed max_root_bytes"
            )
        return tuple(
            loads(data)
            for (data,) in self.db.execute(
                "SELECT data FROM sources WHERE target=? ORDER BY source,offset",
                (target,),
            )
        )
