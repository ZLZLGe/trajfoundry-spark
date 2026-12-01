"""Clean normalized artifacts before publication and number the surviving branches."""

from __future__ import annotations

import pickle
import re
import tempfile
import time
from collections import Counter
from contextlib import closing
from dataclasses import replace
from datetime import date
from itertools import groupby
from pathlib import Path
from urllib.parse import urlsplit

import zstandard

from ...canonical import trajectory_id
from ...export import decode_session_filename
from ...json_codec import loads
from ...output_contract import parse_trajectory_record
from ..build import BuiltTrajectory, _set_sub_session_id
from ..output import serialize_trajectory
from ..sort import repartition_and_sort
from .engine import PrefixScan, Record
from .lineage import LineageIndex
from .projection import Policy, digest, identity, project
from .verification import raw_covers

POLICY = Policy(extra_information="messages_only")
# Keep Spark shuffle/spill frames bounded even for a single very large trajectory.
_BLOCK_BYTES = 256 * 1024
_EVENT, _DECISION, _BODY = range(3)


def business_date(input_uri):
    parts = urlsplit(input_uri).path.rstrip("/").split("/")
    # The scheduler uses dt=YYYY-MM-DD, or a trailing bare date for Boyue.
    # An arbitrary parent that happens to look like a date is not evidence.
    days = {part[3:] for part in parts if part.startswith("dt=")}
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", parts[-1]):
        days.add(parts[-1])
    if len(days) == 1:
        value = days.pop()
        try:
            if date.fromisoformat(value).isoformat() == value:
                return value
        except ValueError:
            pass
    return ""


def _bucket(key):
    return key[0]


def _family_partition(key):
    from pyspark.rdd import portable_hash

    return portable_hash(key[:2])


def _record(artifact, dataset, day):
    node = loads(artifact.payload)
    projection = project(
        node,
        dataset,
        day,
        POLICY,
        history_length=artifact.history_length,
        response_id=artifact.response_id,
        previous_response_id=artifact.previous_response_id,
        replay_protocol=artifact.replay_protocol,
    )
    if artifact.protect_from_prefix:
        projection = replace(
            projection, mergeable=False, isolation_reason="linked_subagent_parent"
        )
    if not day and not identity(node["metadata"].get("session_id")):
        projection = replace(
            projection, mergeable=False, isolation_reason="unknown_business_date"
        )
    return Record(
        {
            "id": artifact.filename,
            "bytes": len(artifact.payload),
            "dataset": dataset,
            "date": day,
            "trajectory_id": artifact.trajectory_id,
            "history_length": artifact.history_length,
            "response_id": artifact.response_id,
            "previous_response_id": artifact.previous_response_id,
            "replay_protocol": artifact.replay_protocol,
        },
        projection,
    )


def _comparison_bucket(order, partitions):
    # Isolated records cannot cover another record. Every eligible pair
    # shares its scope and its first two comparison tokens.
    routing = order[0] + order[1][:64] if order[4] else order[3].encode()
    return int.from_bytes(digest(routing)[:8], "big") % partitions


def _blocks(artifact):
    with tempfile.SpooledTemporaryFile(max_size=_BLOCK_BYTES) as packed:
        with zstandard.ZstdCompressor(level=1, write_checksum=True).stream_writer(
            packed, closefd=False
        ) as stream:
            pickle.dump(artifact, stream, protocol=5)
        packed.seek(0)
        while block := packed.read(_BLOCK_BYTES):
            yield block


def _unpack(file, offset):
    file.seek(offset)
    with zstandard.ZstdDecompressor().stream_reader(file, closefd=False) as stream:
        return pickle.load(stream)


def _append_blocks(file, rows):
    offset = file.seek(0, 2)
    for expected, (key, block) in enumerate(rows):
        if key[-1] != expected:
            raise ValueError("missing or duplicate normalized artifact block")
        file.write(block)
    return offset


def _encode_partition(index, events, dataset, day, partitions):
    count = size = 0
    for kind, value in events:
        if kind != "trajectory":
            yield (index % partitions, _EVENT, (), 0), (kind, value)
            continue
        order = _record(value, dataset, day).key
        bucket = _comparison_bucket(order, partitions)
        for i, block in enumerate(_blocks(value)):
            yield (bucket, _BODY, value.filename, i), block
            size += len(block)
        count += 1
    yield (
        (index % partitions, _EVENT, (), 0),
        ("counts", {"prefix_candidates": count, "prefix_shuffle_bytes": size}),
    )


def _scan_partition(index, rows, dataset, day, partitions, max_root_bytes):
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="trajfoundry-prefix-") as directory:
        path = Path(directory)
        with (
            closing(PrefixScan(path / "scan.sqlite")) as scan,
            tempfile.TemporaryFile(dir=path) as archive,
        ):
            sources = LineageIndex(scan.db)
            scan.db.execute("CREATE TABLE kept(name TEXT PRIMARY KEY, offset INTEGER)")
            for (_, lane, name), blocks in groupby(rows, key=lambda pair: pair[0][:3]):
                if lane == _EVENT:
                    for _, event in blocks:
                        yield (index, _EVENT, "", 0), event
                    continue
                offset = _append_blocks(archive, blocks)
                artifact = _unpack(archive, offset)
                record = _record(artifact, dataset, day)
                if (
                    artifact.filename != name
                    or _comparison_bucket(record.key, partitions) != index
                ):
                    raise ValueError("normalized artifact changed during shuffle")
                record.reference["offset"] = offset
                scan.add(record)
                del artifact, record

            verified = 0
            cached_target = cached_node = None
            for decision in scan.results():
                ref = decision["record"]
                target = decision.get("retained", ref)
                artifact = _unpack(archive, ref["offset"])
                if decision["status"] == "kept":
                    scan.db.execute(
                        "INSERT INTO kept VALUES(?,?)", (ref["id"], ref["offset"])
                    )
                    reason = "kept"
                else:
                    if cached_target == target["offset"]:
                        witness_node = cached_node
                    else:
                        witness_node = loads(_unpack(archive, target["offset"]).payload)
                        if target["bytes"] <= 8 * 1024**2:
                            cached_target, cached_node = target["offset"], witness_node
                    if not raw_covers(
                        loads(artifact.payload), witness_node, ref, target, POLICY
                    ):
                        raise ValueError(
                            "final representative failed independent raw prefix verification"
                        )
                    del witness_node
                    reason = decision["reason"]
                    verified += 1
                sources.add(target["id"], artifact.origins)
                yield (
                    (index, _DECISION, ref["id"], 0),
                    (ref["trajectory_id"], target["id"], reason),
                )
                del artifact

            if scan.db.execute(
                "SELECT target FROM sources EXCEPT SELECT name FROM kept LIMIT 1"
            ).fetchone():
                raise ValueError("lineage references a discarded representative")
            scan.db.commit()
            for name, offset in scan.db.execute(
                "SELECT name,offset FROM kept ORDER BY name"
            ):
                artifact = _unpack(archive, offset)
                origins = sources.read(name, len(artifact.payload), max_root_bytes)
                for i, block in enumerate(_blocks(replace(artifact, origins=origins))):
                    yield (index, _BODY, name, i), block
                del artifact, origins
            scratch = (
                archive.seek(0, 2)
                + scan.payloads.seek(0, 2)
                + (path / "scan.sqlite").stat().st_size
            )
            yield (
                (index, _EVENT, "", 0),
                (
                    "counts",
                    {
                        "prefix_verified_removed": verified,
                        "prefix_scratch_bytes": scratch,
                        "prefix_scan_millis": round(
                            (time.monotonic() - started) * 1000
                        ),
                    },
                ),
            )


def scan_artifacts(artifacts, *, dataset, day, partitions, max_root_bytes):
    """Return partitioned diagnostics, decisions and bounded blocks of retained artifacts."""
    frames = artifacts.mapPartitionsWithIndex(
        lambda index, events: _encode_partition(index, events, dataset, day, partitions)
    )
    ordered = repartition_and_sort(
        frames, num_partitions=partitions, partition_func=_bucket
    )
    return ordered.mapPartitionsWithIndex(
        lambda index, rows: _scan_partition(
            index, rows, dataset, day, partitions, max_root_bytes
        ),
        preservesPartitioning=True,
    )


def _ranking_keys(rows):
    for (bucket, lane, name, _), value in rows:
        if lane != _DECISION:
            continue
        identifier, _target, reason = value
        # Both original paths and semantic IDs must be unique, including
        # removed inputs. A merge must not conceal a corrupt candidate set.
        yield (0, identifier, 0), None
        if name.startswith("no_session_id_"):
            family, original = name, 0
            kind = 1
        else:
            family, original = decode_session_filename(name)
            kind = 2
        yield (kind, family, original), (bucket, name, reason == "kept")


def _assign_numbers(rows):
    for (kind, _family), group in groupby(rows, key=lambda pair: pair[0][:2]):
        previous = None
        number = 0
        for key, value in group:
            original = key[2]
            if previous == original:
                raise ValueError("duplicate candidate trajectory identity or filename")
            previous = original
            if kind == 0:
                continue
            bucket, name, kept = value
            if kept:
                yield (bucket, _BODY, name, -1), number
                number += 1


def _numbered_partition(rows):
    counts = Counter()
    for (_, lane, name), group in groupby(rows, key=lambda pair: pair[0][:3]):
        if lane == _EVENT:
            for _, event in group:
                yield event
        elif lane == _DECISION:
            for _, (_, _, reason) in group:
                field = (
                    "prefix_kept" if reason == "kept" else "prefix_removed_" + reason
                )
                counts[field] += 1
        else:
            key, number = next(group)
            if key[-1] != -1 or type(number) is not int:
                raise ValueError("missing retained branch number")
            with tempfile.SpooledTemporaryFile(max_size=_BLOCK_BYTES) as packed:
                _append_blocks(packed, group)  # noqa: B031 - continue after rank header
                artifact = _unpack(packed, 0)
            if artifact.filename != name:
                raise ValueError("branch assignment references another artifact")
            node = parse_trajectory_record(loads(artifact.payload))
            _set_sub_session_id(node, number)
            if trajectory_id(node) != artifact.trajectory_id:
                raise ValueError(
                    "branch numbering changed semantic trajectory identity"
                )
            yield (
                "trajectory",
                BuiltTrajectory(
                    node,
                    artifact.origins,
                    artifact.parent,
                    artifact.protect_from_prefix,
                    artifact.history_length,
                    artifact.response_id,
                    artifact.previous_response_id,
                    artifact.replay_protocol,
                ),
            )
    yield "counts", dict(counts)


def number_survivors(scanned, partitions):
    """Shuffle only rank metadata by session, then return it to each artifact's partition."""
    ranking = repartition_and_sort(
        scanned.mapPartitions(_ranking_keys),
        num_partitions=partitions,
        partition_func=_family_partition,
    )
    numbers = ranking.mapPartitions(_assign_numbers).partitionBy(partitions, _bucket)
    # Both parents have the original physical bucket partitioner. Spark can
    # union them in place; the local merge sorts ranks (-1) before body blocks.
    numbers = numbers._reserialize(scanned._jrdd_deserializer)
    joined = repartition_and_sort(
        scanned.union(numbers), num_partitions=partitions, partition_func=_bucket
    )
    return joined.mapPartitions(_numbered_partition)


def clean_trajectories(
    built, *, dataset, input_uri, partitions, max_root_bytes, max_bytes, cleanup
):
    from pyspark import StorageLevel
    from pyspark.serializers import BatchedSerializer, CPickleSerializer

    def serialize(rows):
        for kind, value in rows:
            if kind == "trajectory":
                value = serialize_trajectory(
                    value.node,
                    value.origins,
                    max_bytes=max_bytes,
                    parent=value.parent,
                    protect_from_prefix=value.protect_from_prefix,
                    history_length=value.history_length,
                    response_id=value.response_id,
                    previous_response_id=value.previous_response_id,
                    replay_protocol=value.replay_protocol,
                )
            yield kind, value

    scanned = (
        scan_artifacts(
            built.mapPartitions(serialize),
            dataset=dataset,
            day=business_date(input_uri),
            partitions=partitions,
            max_root_bytes=max_root_bytes,
        )
        ._reserialize(BatchedSerializer(CPickleSerializer(), 1))
        .persist(StorageLevel.DISK_ONLY)
    )
    cleanup.append(scanned)
    return number_survivors(scanned, partitions)
