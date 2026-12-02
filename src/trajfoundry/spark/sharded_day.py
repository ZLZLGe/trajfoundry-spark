"""Publish a verified daily shard set, then register it in the dataset manifest."""

from __future__ import annotations

import hashlib
import re
import tempfile
from contextlib import ExitStack, closing, contextmanager
from datetime import date
from functools import partial
from pathlib import Path

from botocore.exceptions import ClientError

from ..credentials import load_s3_credentials
from ..json_codec import dumps, loads
from ..s3 import S3Location, parse_s3_uri
from .backfill import shared_lock
from .output import SparkObjectDescription
from .shards import FORMAT, TARGET_BYTES, ShardPlan, publish_shards
from .source import (
    _listed_objects,
    inventory_fingerprint,
    inventory_item,
    merge_inventory,
)
from .storage import S3OutputStore

_TOKENPLAN_ROOT = "s3://agent-trajectory/lakehouse/token-plan/"
_PACKED_V012_ROOT = _TOKENPLAN_ROOT + "normalized/v012/"
_PACKED_V012_SOURCE = _TOKENPLAN_ROOT + "normalized/v011/"
_PACKED_V012_RUN = "tokenplan-v012-pack1gb-20261119"


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _locations(config):
    output = parse_s3_uri(config.output_uri)
    parent, sep, tail = output.prefix.rstrip("/").rpartition("/")
    if not sep or not tail.startswith("dt="):
        raise ValueError("sharded output requires a dataset root and dt=YYYY-MM-DD")
    day = tail[3:]
    if date.fromisoformat(day).isoformat() != day:
        raise ValueError("invalid sharded business date")
    source = parse_s3_uri(config.input_uri)
    source_root, sep, suffix = source.prefix.rstrip("/").rpartition("/")
    if not sep or suffix != (day if config.input_format == "boyue" else tail):
        raise ValueError("input and output business dates differ")
    if source.bucket == output.bucket and (
        output.prefix.startswith(source.prefix)
        or source.prefix.startswith(output.prefix)
    ):
        raise ValueError("input and output locations overlap")
    return (
        day,
        S3Location(output.bucket, parent + "/"),
        S3Location(source.bucket, source_root + "/"),
    )


def _client(config, factory, credentials_path):
    options = (
        {"credentials": load_s3_credentials(credentials_path)}
        if credentials_path
        else {}
    )
    return factory(
        config.endpoint_url or "https://s3.amazonaws.com", config.region_name, **options
    )


def _read_manifest(store, *, packed_v012_root=False, published_sha256=None):
    key = store.location.key("manifest.json")
    try:
        obj = store.client.get_object(Bucket=store.location.bucket, Key=key)
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        if code in {
            "NoSuchKey",
            "NotFound",
            "404",
            "AccessDenied",
            "Forbidden",
            "403",
        } and store._missing_key_confirmed_by_listing(key):
            return None
        raise
    with closing(obj["Body"]) as stream:
        payload = stream.read()
    digest = _digest(payload)
    metadata = obj.get("Metadata", {})
    owned = metadata.get("tf-owner") == store.output_owner
    if packed_v012_root and not metadata.get("tf-owner"):
        owned = metadata.get("pack-run") == _PACKED_V012_RUN
    if published_sha256 is not None:
        # For a registered day, the verified root pins the exact published bytes.
        owned = digest == published_sha256
    if metadata.get("sha256") != digest or not owned:
        raise ValueError("existing manifest has unexpected ownership or bytes")
    if obj.get("ContentLength") != len(payload):
        raise ValueError("existing manifest length differs")
    document = loads(payload)
    if not isinstance(document, dict):
        raise TypeError("expected a JSON manifest object")
    return document, digest


def _common(source, rows, size):
    return {
        "source": source,
        "format": FORMAT,
        "status": "SUCCEEDED",
        "target_shard_bytes": TARGET_BYTES,
        "record_count": rows,
        "total_bytes": size,
    }


def _check_files(store, daily, *, committed):
    files = daily["files"]
    total = rows = 0
    for i, entry in enumerate(files):
        n, size = entry["record_count"], entry["bytes"]
        if (
            entry["path"] != f"part-{i:06d}.jsonl"
            or type(n) is not int
            or type(size) is not int
            or not 0 < n <= size
            or (size > TARGET_BYTES and n != 1)
        ):
            raise ValueError("invalid daily trajectory shard")
        total += size
        rows += n
    if (daily["record_count"], daily["total_bytes"]) != (rows, total) or daily[
        "lineage"
    ]["path"] != "lineage.jsonl":
        raise ValueError("daily shard or lineage totals differ")
    counts = daily["counts"]
    prefix = daily["prefix_deduplication"]
    if (
        counts["accepted"] + counts["quarantined_trajectories"] != rows
        or prefix["kept"] != rows
        or prefix["verified_removed"]
        != prefix["removed_equal"] + prefix["removed_prefix"]
        or prefix["candidates"] != rows + prefix["verified_removed"]
    ):
        raise ValueError(
            "daily prefix or normalization counts differ from shard totals"
        )
    expected = {entry["path"] for entry in [*files, daily["lineage"]]}
    if committed:
        expected.add("manifest.json")
    if set(store.iter_output_names()) != expected:
        raise ValueError("daily S3 inventory differs from verified shard set")


def _verify_existing(store, daily):
    # The payloads were read back before publication. Check the immutable receipts
    # and actual stored bytes again when reusing an already published date.
    for entry in [*daily["files"], daily["lineage"]]:
        desc = SparkObjectDescription(entry["path"], entry["sha256"], entry["bytes"])
        head = store.client.head_object(
            Bucket=store.location.bucket, Key=store.location.key(desc.path)
        )
        if (
            head.get("ContentLength") != desc.bytes
            or head.get("Metadata", {}).get("tf-owner") != store.output_owner
            or head.get("Metadata", {}).get("sha256") != desc.sha256
        ):
            raise ValueError("existing output metadata differs from the daily manifest")
        store.verify(desc)


def _indexed_partitions(root, source_uri):
    if root is None:
        return {}
    doc, _ = root
    parts = doc["partitions"]
    if type(parts) is not list:
        raise TypeError("invalid dataset partitions")
    dates = {}
    for part in parts:
        day = part["date"]
        if (
            date.fromisoformat(day).isoformat() != day
            or day in dates
            or part["path"] != f"dt={day}/manifest.json"
            or not re.fullmatch(r"[0-9a-f]{64}", part["sha256"])
            or any(
                type(part[k]) is not int or part[k] < 0
                for k in ("record_count", "total_bytes", "shard_count")
            )
        ):
            raise ValueError("invalid dataset partition receipt")
        dates[day] = part
    expected = _common(
        source_uri,
        sum(r["record_count"] for r in parts),
        sum(r["total_bytes"] for r in parts),
    )
    if any(doc.get(k) != v for k, v in expected.items()):
        raise ValueError("dataset manifest totals or format differ")
    return dates


class ShardedDay:
    def __init__(
        self, config, day, root, source_root, output_client, workspace, factory
    ):
        self.config, self.day = config, day
        self.workspace, self.factory = workspace, factory
        self.packed_v012 = (
            config.input_format == "tokenplan"
            and root.uri == _PACKED_V012_ROOT
            and source_root.uri == _TOKENPLAN_ROOT + "masked-raw/v002/"
        )
        self.index_source = _PACKED_V012_SOURCE if self.packed_v012 else source_root.uri
        self.root = S3OutputStore(
            root.uri,
            output_client,
            output_owner=_digest((FORMAT + root.uri).encode()),
            allow_existing_output=True,
        )
        self.previous = None

    def _read_root(self):
        root = _read_manifest(self.root, packed_v012_root=self.packed_v012)
        if self.packed_v012 and root is None:
            raise ValueError("TokenPlan v012 requires its existing root manifest")
        return root

    def _receipt(self, daily, digest):
        return {
            "date": self.day,
            "path": f"dt={self.day}/manifest.json",
            "sha256": digest,
            "record_count": daily["record_count"],
            "total_bytes": daily["total_bytes"],
            "shard_count": len(daily["files"]),
        }

    def skip_registered_v012(self):
        if not self.packed_v012:
            return False
        indexed = _indexed_partitions(self._read_root(), self.index_source)
        registered = indexed.get(self.day)
        if registered is None:
            return False
        store = S3OutputStore(self.config.output_uri, self.root.client)
        prior = _read_manifest(store, published_sha256=registered["sha256"])
        if prior is None:
            raise ValueError("dataset references a missing daily manifest")
        daily, digest = prior
        sources = {
            f"{self.index_source}dt={self.day}/",
            self.config.input_uri,
        }
        if (
            self._receipt(daily, digest) != registered
            or daily.get("source") not in sources
            or daily.get("format") != FORMAT
            or daily.get("status") != "SUCCEEDED"
            or daily.get("target_shard_bytes") != TARGET_BYTES
        ):
            raise ValueError("registered TokenPlan v012 day has inconsistent metadata")
        self.previous = self._skip_result("skipped_existing")
        return True

    def _skip_result(self, status):
        return {
            "status": status,
            "output_uri": self.config.output_uri,
            "output_backend": "s3",
            "input_files": 0,
            "trajectories": 0,
        }

    def register(self, daily, digest):
        # Date locks protect payloads. The dataset-wide lock serializes only the
        # read/merge/write of the root, including recovery after a Driver crash.
        with shared_lock(
            self.workspace / (self.root.output_owner + ".lock"), blocking=True
        ):
            previous = self._read_root()
            indexed = _indexed_partitions(previous, self.index_source)
            entry = self._receipt(daily, digest)
            if self.day in indexed:
                if indexed[self.day] != entry:
                    raise ValueError("root already references different daily data")
                return
            indexed[self.day] = entry
            parts = [indexed[d] for d in sorted(indexed)]
            root = _common(
                self.index_source,
                sum(p["record_count"] for p in parts),
                sum(p["total_bytes"] for p in parts),
            )
            root["partitions"] = parts
            if self.packed_v012:
                # Keep the historical pack source on the root. Each daily
                # manifest records the source for that date.
                payload = dumps(previous[0] | root, sort_keys=True) + b"\n"
                desc = SparkObjectDescription(
                    "manifest.json", _digest(payload), len(payload)
                )
                self.root.client.put_object(
                    Bucket=self.root.location.bucket,
                    Key=self.root.location.key(desc.path),
                    Body=payload,
                    ContentType="application/json",
                    Metadata={
                        "sha256": desc.sha256,
                        "pack-run": _PACKED_V012_RUN,
                        "tf-owner": self.root.output_owner,
                    },
                )
            else:
                desc = self.root.put_bytes(
                    "manifest.json",
                    dumps(root, sort_keys=True) + b"\n",
                    content_type="application/json",
                )
            self.root.verify(desc)

    def prepare(self, inventory, config_hash, owner):
        self.store = S3OutputStore(
            self.config.output_uri, self.root.client, output_owner=owner
        )
        prior = _read_manifest(self.store)
        # A missing public date must never be silently replaced under an existing index.
        indexed = _indexed_partitions(self._read_root(), self.index_source)
        if prior is None and self.day in indexed:
            raise ValueError("dataset references a missing daily manifest")
        self.fingerprint = inventory_fingerprint(inventory)
        self.config_hash = config_hash
        if prior:
            daily, digest = prior
            if (
                daily.get("input_inventory_sha256") != self.fingerprint
                or daily.get("config_hash") != config_hash
                or any(
                    daily.get(k) != v
                    for k, v in _common(
                        self.config.input_uri,
                        daily["record_count"],
                        daily["total_bytes"],
                    ).items()
                )
            ):
                raise ValueError(
                    "completed date has different input or normalization configuration"
                )
            _check_files(self.store, daily, committed=True)
            _verify_existing(self.store, daily)
            self.register(daily, digest)
            self.previous = self.result(daily, digest) | {"status": "reused"}
            return
        for name in self.store.iter_output_names():
            if not re.fullmatch(r"part-[0-9]{6,}\.jsonl|lineage\.jsonl", name):
                raise FileExistsError("unexpected object in incomplete daily output")
            key = self.store.location.key(name)
            head = self.store.client.head_object(
                Bucket=self.store.location.bucket, Key=key
            )
            if (
                head.get("Metadata", {}).get("tf-owner") != self.store.output_owner
                or not inventory[1]
            ):
                raise FileExistsError(
                    "incomplete daily output belongs to a different attempt"
                )
        if not inventory[1]:
            self.previous = self._skip_result("skipped_empty")

    def result(self, daily, digest):
        counts = daily["counts"]
        return {
            "output_uri": self.config.output_uri,
            "output_backend": "s3",
            "manifest_sha256": digest,
            "input_files": counts["input_files"],
            "skipped_inputs": counts["skipped_inputs"],
            "quarantined_records": counts["quarantined_records"],
            "accepted": counts["accepted"],
            "quarantined_trajectories": counts["quarantined_trajectories"],
            "trajectories": daily["record_count"],
            "verified_trajectory_objects": daily["record_count"],
            "output_objects": len(daily["files"]) + 2,
            "shard_count": len(daily["files"]),
            "prefix_deduplication": daily["prefix_deduplication"],
        }

    def merge_lineage(self, entries):
        # Stream ordered executor files directly on the shared mount. A large
        # date's lineage need not fit twice in the Driver's private scratch.
        stage = self.work / "stage"
        merged = hashlib.sha256()
        size = 0
        with (stage / "lineage.jsonl").open("xb") as destination:
            for entry in entries:
                description = SparkObjectDescription(
                    entry["path"], entry["sha256"], entry["bytes"]
                )
                part_hash = hashlib.sha256()
                part_size = 0
                with (stage / description.path).open("rb") as source:
                    while block := source.read(4 * 1024 * 1024):
                        part_hash.update(block)
                        merged.update(block)
                        destination.write(block)
                        part_size += len(block)
                if (part_size, part_hash.hexdigest()) != (
                    description.bytes,
                    description.sha256,
                ):
                    raise ValueError("lineage part changed before publication")
                size += part_size
        return SparkObjectDescription("lineage.jsonl", merged.hexdigest(), size)

    def finish(self, context, counts, prefix_stats, lineage, verify_input):
        self.plan.close()
        cfg = self.config
        options = {
            "output_uri": cfg.output_uri,
            "endpoint_url": cfg.endpoint_url,
            "region_name": cfg.region_name,
            "output_credentials_path": cfg.output_credentials_path,
            "output_owner": self.store.output_owner,
            "client_factory": self.factory,
        }
        plans = self.plan.shards
        files = []
        if plans:
            files = (
                context.parallelize(
                    plans, min(len(plans), max(1, context.defaultParallelism))
                )
                .mapPartitions(
                    partial(publish_shards, work=str(self.work), store_options=options)
                )
                .collect()
            )
        if [(f["path"], f["bytes"], f["record_count"]) for f in files] != [
            (p["path"], p["bytes"], p["record_count"]) for p in plans
        ]:
            raise ValueError("published shard receipts differ from plan")
        desc = self.store.put_file(
            "lineage.jsonl", self.work / "stage" / "lineage.jsonl"
        )
        if desc != lineage:
            raise ValueError("lineage changed during sharded publication")
        self.store.verify(desc)
        daily = _common(
            cfg.input_uri, prefix_stats["kept"], sum(f["bytes"] for f in files)
        )
        daily.update(
            files=files,
            lineage=desc.manifest_entry(),
            counts=counts,
            prefix_deduplication=prefix_stats,
            input_inventory_sha256=self.fingerprint,
            config_hash=self.config_hash,
        )
        _check_files(self.store, daily, committed=False)
        verify_input()
        manifest = self.store.put_bytes(
            "manifest.json",
            dumps(daily, sort_keys=True) + b"\n",
            content_type="application/json",
        )
        self.store.verify(manifest)
        self.register(daily, manifest.sha256)
        return self.result(daily, manifest.sha256)


@contextmanager
def open_day(config, factory, config_hash):
    day, root, source_root = _locations(config)
    workspace = Path(config.shard_workspace)
    workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
    day_lock = _digest(parse_s3_uri(config.output_uri).uri.encode())
    with ExitStack() as stack:
        stack.enter_context(
            shared_lock(workspace / (day_lock + ".lock"), blocking=True)
        )
        output = stack.enter_context(
            closing(_client(config, factory, config.output_credentials_path))
        )
        pub = ShardedDay(config, day, root, source_root, output, workspace, factory)
        if pub.skip_registered_v012():
            yield pub
            return
        client = stack.enter_context(
            closing(_client(config, factory, config.input_credentials_path))
        )
        loc = parse_s3_uri(config.input_uri)
        value = (0, 0, 0)
        for shard in [None] if config.auto_prefix_shards else config.prefix_shards:
            for item in _listed_objects(
                client, loc, shard, config.input_format, check_pages=True
            ):
                value = merge_inventory(value, inventory_item(item))
        fingerprint = inventory_fingerprint(value)
        if (
            config.input_inventory_sha256
            and config.input_inventory_sha256 != fingerprint
        ):
            raise ValueError("input inventory differs from the requested fingerprint")
        owner = _digest(dumps([day_lock, config_hash, fingerprint]))
        pub.prepare(value, config_hash, owner)
        if pub.previous is None:
            pub.work = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="publish-", dir=workspace)
                )
            )
            pub.plan = ShardPlan(pub.work)
            stack.callback(pub.plan.close)
        yield pub
