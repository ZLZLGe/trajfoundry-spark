"""Pack complete normalized JSONL records from shared executor spools."""

from __future__ import annotations

import hashlib
import tempfile
from contextlib import ExitStack
from pathlib import Path

from ..json_codec import dumps, loads
from .storage import create_output_store

TARGET_BYTES = 1_000_000_000
FORMAT = "trajectory-jsonl-shards-v1"
_BUFFER = 4 * 1024 * 1024


class ShardPlan:
    """Consume record descriptors in partition/offset order, spilling shard plans."""

    def __init__(self, work: Path, target: int = TARGET_BYTES):
        self.work = work
        self.target = target
        self.shards = []
        self.file = None
        self.plan_hash = hashlib.sha256()

    def close(self):
        if self.file is not None:
            self.file.close()
            self.shards[-1]["plan_sha256"] = self.plan_hash.hexdigest()
            self.file = None

    def add(self, bundle, offset, description):
        size = description.bytes
        if not size or type(offset) is not int or offset < 0:
            raise ValueError("invalid staged trajectory length or offset")
        if self.file is None or self.shards[-1]["bytes"] + size > self.target:
            self.close()
            name = f"part-{len(self.shards):06d}.jsonl"
            self.plan_hash = hashlib.sha256()
            self.file = (self.work / (name + ".plan")).open("xb")
            self.shards.append({"path": name, "bytes": 0, "record_count": 0})
        row = [bundle, offset, size, description.sha256]
        encoded = dumps(row) + b"\n"
        self.file.write(encoded)
        self.plan_hash.update(encoded)
        self.shards[-1]["bytes"] += size
        self.shards[-1]["record_count"] += 1


def publish_shards(shards, *, work, store_options):
    """Verify each original line while copying, then read back the S3 object."""
    store = create_output_store(**store_options)
    work = Path(work)
    try:
        for shard in shards:
            count = size = 0
            plan_hash = hashlib.sha256()
            with tempfile.TemporaryDirectory(prefix="trajfoundry-shard-") as tmp:
                path = Path(tmp) / shard["path"]
                with (
                    path.open("wb") as destination,
                    (work / (shard["path"] + ".plan")).open("rb") as plan,
                    ExitStack() as sources,
                ):
                    previous = None
                    for line in plan:
                        plan_hash.update(line)
                        bundle, offset, remaining, expected = loads(line)
                        if (
                            type(remaining) is not int
                            or remaining <= 0
                            or type(offset) is not int
                            or offset < 0
                        ):
                            raise ValueError("invalid trajectory range in shard plan")
                        if bundle != previous:
                            if Path(bundle).name != bundle:
                                raise ValueError("invalid spool filename")
                            sources.close()
                            source = sources.enter_context((work / bundle).open("rb"))
                            previous = bundle
                        source.seek(offset)
                        digest = hashlib.sha256()
                        size += remaining
                        while remaining:
                            block = source.read(min(_BUFFER, remaining))
                            if not block:
                                raise OSError("truncated trajectory spool")
                            remaining -= len(block)
                            if block.count(b"\n") != int(remaining == 0) or (
                                not remaining and not block.endswith(b"\n")
                            ):
                                raise ValueError("expected one complete JSONL row")
                            digest.update(block)
                            destination.write(block)
                        if digest.hexdigest() != expected:
                            raise ValueError("trajectory bytes changed before packing")
                        count += 1
                if plan_hash.hexdigest() != shard["plan_sha256"]:
                    raise ValueError(
                        "shard plan changed after the Driver verified trajectory identities"
                    )
                if (count, size) != (shard["record_count"], shard["bytes"]):
                    raise ValueError("shard layout differs from its plan")
                desc = store.put_file(shard["path"], path)
                store.verify(desc)
                yield {**desc.manifest_entry(), "record_count": count}
    finally:
        store.client.close()
