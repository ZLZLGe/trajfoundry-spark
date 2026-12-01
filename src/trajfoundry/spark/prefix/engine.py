"""Sorted prefix scan with disk-backed pending records and transitive receipts."""

from __future__ import annotations

import json
import pickle
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import zstandard

from .projection import Projection, covers, digest


@dataclass
class Record:
    reference: dict
    projection: Projection

    @property
    def key(self):
        return (
            digest(self.projection.scope),
            self.projection.vector,
            -self.reference.get("bytes", 0),
            self.reference["id"],
            self.projection.mergeable,
        )


class PrefixScan:
    """The active path contains only row IDs, never full trajectory payloads."""

    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=OFF")
        self.db.execute("PRAGMA synchronous=OFF")
        self.db.execute("PRAGMA temp_store=FILE")
        self.db.execute(
            "CREATE TABLE records (id INTEGER PRIMARY KEY, ref TEXT, projection INTEGER, parent INTEGER, "
            "scope BLOB, vector BLOB, size_order INTEGER, name TEXT UNIQUE, eligible INTEGER, "
            "response_id TEXT NOT NULL)"
        )
        self.db.execute("CREATE INDEX records_parent ON records(parent)")
        # Projected transcripts may exceed SQLite's per-BLOB limit. Keep only
        # offsets in the ordered index, with independent compressed frames.
        self.payloads = tempfile.TemporaryFile(dir=path.parent)  # noqa: SIM115 - owned by close()
        self.compressor = zstandard.ZstdCompressor(level=1)
        self.decompressor = zstandard.ZstdDecompressor()
        self.active: dict[int, list[int]] = {}
        self.encountered: dict[int, Counter[str | None]] = {}
        self.last_vector = b""
        self.last_scope = b""

    def close(self):
        self.payloads.close()
        self.db.close()

    def load(self, row_id: int) -> Projection:
        (offset,) = self.db.execute(
            "SELECT projection FROM records WHERE id=?", (row_id,)
        ).fetchone()
        self.payloads.seek(offset)
        with self.decompressor.stream_reader(self.payloads, closefd=False) as stream:
            return pickle.load(stream)

    def add(self, record: Record):
        # Sort the compact comparison key once on local disk. Repeating the
        # entire message-hash vector on every network block can dwarf a long transcript.
        offset = self.payloads.seek(0, 2)
        if record.projection.mergeable:
            with self.compressor.stream_writer(self.payloads, closefd=False) as stream:
                pickle.dump(record.projection, stream, protocol=5)
        self.db.execute(
            "INSERT INTO records(ref,projection,scope,vector,size_order,name,eligible,response_id) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (
                json.dumps(record.reference, ensure_ascii=False),
                offset,
                *record.key,
                record.projection.response_id,
            ),
        )

    def _match(self, row_id, scope_hash, vector, response_id):
        if scope_hash != self.last_scope:
            self.active.clear()
            self.encountered.clear()
        else:
            limit = min(len(self.last_vector), len(vector))
            common = 0
            while (
                common < limit
                and self.last_vector[common : common + 32]
                == vector[common : common + 32]
            ):
                common += 32
            for entries in (self.active, self.encountered):
                for length in list(entries):
                    if length > common:
                        del entries[length]
        self.last_scope, self.last_vector = scope_hash, vector
        witnesses = self.encountered.setdefault(len(vector), Counter())
        witnesses[None] += 1
        if response_id:
            witnesses[response_id] += 1
        if not self.active:
            self.active[len(vector)] = [row_id]
            return
        p = self.load(row_id)
        # Prefer an already retained representative for equal transcripts when
        # it contains everything in the new record. Otherwise the richer one wins.
        for candidate in self.active.get(len(p.vector), []):
            previous = self.load(candidate)
            if covers(p, previous):
                self.db.execute(
                    "UPDATE records SET parent=? WHERE id=?", (candidate, row_id)
                )
                return
        for length in sorted(self.active):
            candidates = self.active[length]
            if (
                p.history_length is not None
                and self.encountered[length][p.previous_response_id or None] != 1
            ):
                # Removing a witness for an earlier sibling does not resolve
                # ambiguity for another capture in the same history.
                continue
            remaining = []
            for candidate in candidates:
                previous = self.load(candidate)
                if covers(previous, p) and not (
                    p.previous_response_id
                    and self.db.execute(
                        "SELECT 1 FROM records WHERE parent=? LIMIT 1", (candidate,)
                    ).fetchone()
                ):
                    self.db.execute(
                        "UPDATE records SET parent=? WHERE id=?", (row_id, candidate)
                    )
                else:
                    remaining.append(candidate)
            if remaining:
                self.active[length] = remaining
            else:
                del self.active[length]
        self.active.setdefault(len(p.vector), []).append(row_id)

    def results(self) -> Iterator[dict]:
        # Isolated records are never candidates or witnesses. The ordering of
        # all eligible records is precisely Record.key from the published scan.
        for row_id, scope, vector, response_id in self.db.execute(
            "SELECT id,scope,vector,response_id FROM records WHERE eligible=1 "
            "ORDER BY scope,vector,size_order,name"
        ):
            self._match(row_id, scope, vector, response_id)
        self.db.commit()
        for row_id, ref, parent in self.db.execute(
            "SELECT id,ref,parent FROM records ORDER BY id"
        ):
            reference = json.loads(ref)
            if parent is None:
                yield {"status": "kept", "record": reference}
                continue
            seen = {row_id}
            while True:
                if parent in seen:
                    raise RuntimeError("Internal coverage cycle")
                next_parent, target = self.db.execute(
                    "SELECT parent,ref FROM records WHERE id=?", (parent,)
                ).fetchone()
                if next_parent is None:
                    break
                seen.add(parent)
                parent = next_parent
            short, long = self.load(row_id), self.load(parent)
            # Verify transitive witness against the actual final retained record.
            if not covers(short, long):
                raise RuntimeError(
                    "Final retained record does not cover removed record"
                )
            # Flatten the whole visited chain. Replaying a long session should
            # not walk the same suffix once for every historical prefix.
            self.db.executemany(
                "UPDATE records SET parent=? WHERE id=?",
                ((parent, child) for child in seen),
            )
            yield {
                "status": "removed",
                "record": reference,
                "retained": json.loads(target),
                "reason": "equal"
                if len(short.tokens) == len(long.tokens)
                else "prefix",
            }
