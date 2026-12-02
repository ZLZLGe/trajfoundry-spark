import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from threading import Barrier

import pytest
from botocore.exceptions import ClientError

from trajfoundry.spark.config import SparkNormalizeConfig
from trajfoundry.spark.output import SparkObjectDescription
from trajfoundry.spark.sharded_day import open_day
from trajfoundry.spark.shards import TARGET_BYTES, ShardPlan, publish_shards


class MemoryS3:
    def __init__(self):
        self.objects = {}
        self.fail = None

    def factory(self, *_args):
        return self

    def close(self):
        pass

    def put_object(self, *, Key, Body, Metadata=None, **_options):
        if self.fail == Key:
            raise OSError("injected S3 write failure")
        data = Body if isinstance(Body, bytes) else Body.read()
        self.objects[Key] = (data, Metadata or {})

    def head_object(self, *, Key, **_options):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "HeadObject")
        data, meta = self.objects[Key]
        return {"ContentLength": len(data), "Metadata": meta}

    def get_object(self, *, Key, **options):
        head = self.head_object(Key=Key, **options)
        return {**head, "Body": io.BytesIO(self.objects[Key][0])}

    def list_objects_v2(self, *, Prefix, MaxKeys=1000, **_options):
        entries = [
            {"Key": key, "Size": len(data), "ETag": digest(data)}
            for key, (data, _) in list(self.objects.items())
            if key.startswith(Prefix)
        ]
        return {
            "ResponseMetadata": {"HTTPStatusCode": 200},
            "Prefix": Prefix,
            "IsTruncated": len(entries) > MaxKeys,
            "Contents": entries[:MaxKeys],
            "KeyCount": min(MaxKeys, len(entries)),
        }

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"
        return self

    def paginate(self, **options):
        yield self.list_objects_v2(**options)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def config(work, day="2026-01-01"):
    return SparkNormalizeConfig(
        input_uri=f"s3://bucket/raw/dt={day}/",
        output_uri=f"s3://bucket/out/dt={day}/",
        input_format="tokenplan",
        shard_workspace=str(work),
        auto_prefix_shards=True,
    )


def seed(client, day="2026-01-01", data=b"input"):
    client.put_object(Key=f"raw/dt={day}/user/req_input.json", Body=data)


def add_record(day, row):
    path = day.work / "bundle"
    with path.open("ab") as f:
        offset = f.tell()
        f.write(row)
    day.plan.add(
        path.name,
        offset,
        SparkObjectDescription("trajectory.jsonl", digest(row), len(row)),
    )


class InlineContext:
    defaultParallelism = 2

    def parallelize(self, values, n):
        assert n > 0
        self.values = values
        return self

    def mapPartitions(self, fn):
        self.values = list(fn(iter(self.values)))
        return self

    def collect(self):
        return self.values


def finish(day, check=lambda: None):
    row = b'{"trajectory":1}\n'
    add_record(day, row)
    stage = day.work / "stage"
    stage.mkdir()
    lineage = day.merge_lineage([])
    counts = {
        "input_files": 1,
        "accepted": 1,
        "quarantined_trajectories": 0,
        "skipped_inputs": 0,
        "quarantined_records": 0,
    }
    prefix = {
        "candidates": 1,
        "kept": 1,
        "removed_equal": 0,
        "removed_prefix": 0,
        "verified_removed": 0,
    }
    return day.finish(InlineContext(), counts, prefix, lineage, check)


def test_whole_record_boundary_and_cross_bundle_bytes(tmp_path):
    # Includes a split exactly at the limit, a single oversized UTF-8 row and a tail.
    records = [b"{}\n", b"[]\n", '"轨迹"\n'.encode(), b"{}\n"]
    plan = ShardPlan(tmp_path, target=6)
    for i, row in enumerate(records):
        bundle = tmp_path / str(i // 2)
        with bundle.open("ab") as f:
            offset = f.tell()
            f.write(row)
        plan.add(
            bundle.name, offset, SparkObjectDescription("r", digest(row), len(row))
        )
    plan.close()
    assert [s["record_count"] for s in plan.shards] == [2, 1, 1]
    client = MemoryS3()
    opts = {"output_uri": "s3://bucket/out/", "client_factory": client.factory}
    receipts = list(publish_shards(plan.shards, work=str(tmp_path), store_options=opts))
    assert [client.objects["out/" + r["path"]][0] for r in receipts] == [
        records[0] + records[1],
        records[2],
        records[3],
    ]
    (tmp_path / "1").write_bytes(b"bad")
    with pytest.raises(OSError, match="truncated"):
        list(publish_shards(plan.shards[1:], work=str(tmp_path), store_options=opts))


def test_decimal_gigabyte_plan(tmp_path):
    plan = ShardPlan(tmp_path)
    for i, size in enumerate([TARGET_BYTES - 1, 1, TARGET_BYTES + 1, 1]):
        plan.add("bundle", i, SparkObjectDescription("r", "a" * 64, size))
    plan.close()
    assert [(s["bytes"], s["record_count"]) for s in plan.shards] == [
        (1_000_000_000, 2),
        (1_000_000_001, 1),
        (1, 1),
    ]


@pytest.mark.parametrize(
    "form,suffix",
    [
        ("tokenplan", "dt=2026-01-01"),
        ("boyue", "2026-01-01"),
        ("deepinfra", "dt=2026-01-01"),
        ("freerouter", "dt=2026-01-01"),
    ],
)
def test_missing_marker_only_and_zero_byte_days(tmp_path, form, suffix):
    client = MemoryS3()
    cfg = replace(
        config(tmp_path), input_uri=f"s3://bucket/raw/{suffix}/", input_format=form
    )
    for name in (
        None,
        "ignored/",
        "manifest.json",
        {
            "boyue": "u/raw.json",
            "deepinfra": "u/part.parquet",
            "tokenplan": "u/req_1.json",
            "freerouter": "u/r.json",
        }[form],
    ):
        if name:
            client.put_object(
                Key=f"raw/{suffix}/{name}",
                Body=b"{}" if name == "manifest.json" else b"",
            )
        with open_day(cfg, client.factory, "v1") as day:
            assert day.previous["status"] == "skipped_empty"
    assert not any(key.startswith("out/") for key in client.objects)


@pytest.mark.parametrize(
    "failure",
    [
        "out/dt=2026-01-01/lineage.jsonl",
        "out/dt=2026-01-01/manifest.json",
        "out/manifest.json",
    ],
)
def test_interrupted_publish_recovers_without_duplicate_date(tmp_path, failure):
    client = MemoryS3()
    seed(client)
    cfg = config(tmp_path)
    client.fail = failure
    with (
        pytest.raises(OSError, match="injected"),
        open_day(cfg, client.factory, "v1") as day,
    ):
        finish(day)
    assert "out/manifest.json" not in client.objects
    assert ("out/dt=2026-01-01/manifest.json" in client.objects) == (
        failure == "out/manifest.json"
    )
    client.fail = None
    with open_day(cfg, client.factory, "v1") as day:
        if day.previous is None:
            finish(day)
    expected = dict(client.objects)
    with open_day(cfg, client.factory, "v1") as day:
        assert day.previous["status"] == "reused"
    assert client.objects == expected
    doc = json.loads(client.objects["out/manifest.json"][0])
    assert len(doc["partitions"]) == doc["record_count"] == 1
    with pytest.raises(ValueError), open_day(cfg, client.factory, "different-code"):
        pass
    seed(client, data=b"new")
    with pytest.raises(ValueError), open_day(cfg, client.factory, "v1"):
        pass


def test_two_date_drivers_merge_root(tmp_path):
    client = MemoryS3()
    barrier = Barrier(2)
    dates = ["2026-01-02", "2026-01-01"]
    for date in dates:
        seed(client, date)

    def run(date):
        with open_day(config(tmp_path, date), client.factory, "v1") as day:
            finish(day, partial(barrier.wait, timeout=5))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, dates))
    root = json.loads(client.objects["out/manifest.json"][0])
    assert [p["date"] for p in root["partitions"]] == sorted(dates)
    assert root["record_count"] == 2


def test_failed_source_check_or_foreign_output_never_publishes(tmp_path):
    client = MemoryS3()
    cfg = config(tmp_path)
    seed(client)

    def changed():
        raise RuntimeError("input changed")

    with (
        pytest.raises(RuntimeError, match="input changed"),
        open_day(cfg, client.factory, "v1") as day,
    ):
        finish(day, changed)
    assert not any(k.endswith("manifest.json") for k in client.objects)
    client.put_object(Key="out/dt=2026-01-01/part-000000.jsonl", Body=b"foreign")
    with pytest.raises(FileExistsError), open_day(cfg, client.factory, "v1"):
        pass
    assert client.objects["out/dt=2026-01-01/part-000000.jsonl"][0] == b"foreign"


def test_unconfirmed_listing_is_not_an_empty_day(tmp_path, monkeypatch):
    client = MemoryS3()
    monkeypatch.setattr(client, "paginate", lambda **kwargs: iter([{}]))
    with pytest.raises(OSError), open_day(config(tmp_path), client.factory, "v1"):
        pass


def test_reordered_valid_spool_rows_cannot_commit(tmp_path):
    plan = ShardPlan(tmp_path)
    for i, data in enumerate((b"{}\n", b"[]\n")):
        (tmp_path / str(i)).write_bytes(data)
        plan.add(str(i), 0, SparkObjectDescription("r", digest(data), len(data)))
    plan.close()
    f = tmp_path / "part-000000.jsonl.plan"
    f.write_bytes(b"".join(reversed(f.read_bytes().splitlines(keepends=True))))
    client = MemoryS3()
    with pytest.raises(ValueError, match="plan changed"):
        list(
            publish_shards(
                plan.shards,
                work=tmp_path,
                store_options={
                    "output_uri": "s3://bucket/out/",
                    "client_factory": client.factory,
                },
            )
        )
    assert not client.objects


def test_completed_date_rechecks_stored_rows_and_root_receipts(tmp_path):
    client = MemoryS3()
    cfg = config(tmp_path)
    seed(client)
    with open_day(cfg, client.factory, "v1") as day:
        finish(day)
    key = "out/dt=2026-01-01/part-000000.jsonl"
    payload, metadata = client.objects[key]
    before = client.objects["out/manifest.json"]
    client.objects[key] = (b"X" * len(payload), metadata)
    with (
        pytest.raises(ValueError, match="hash or size"),
        open_day(cfg, client.factory, "v1"),
    ):
        pass
    assert client.objects["out/manifest.json"] == before
    del client.objects["out/dt=2026-01-01/manifest.json"]
    with (
        pytest.raises(ValueError, match="missing daily manifest"),
        open_day(cfg, client.factory, "v1"),
    ):
        pass


def test_same_day_drivers_serialize_and_reuse(tmp_path):
    barrier = Barrier(2)
    client = MemoryS3()
    seed(client)

    def run(_):
        barrier.wait(timeout=5)
        with open_day(config(tmp_path), client.factory, "v1") as day:
            if day.previous is not None:
                return day.previous["status"]
            finish(day)
            return "written"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(run, range(2))) == ["reused", "written"]


_TOKENPLAN_URI = "s3://agent-trajectory/lakehouse/token-plan/"
_TOKENPLAN_KEY = "lakehouse/token-plan/"
_V012_KEY = _TOKENPLAN_KEY + "normalized/v012/"


def packed_v012_config(work, day):
    return replace(
        config(work, day),
        input_uri=f"{_TOKENPLAN_URI}masked-raw/v002/dt={day}/",
        output_uri=f"{_TOKENPLAN_URI}normalized/v012/dt={day}/",
    )


def install_packed_v012(client):
    day = "2026-11-15"
    source = _TOKENPLAN_URI + "normalized/v011/"
    manifest = f"dt={day}/manifest.json"
    former_daily = {
        "source": source + f"dt={day}/",
        "format": "trajectory-jsonl-shards-v1",
        "status": "SUCCEEDED",
        "target_shard_bytes": TARGET_BYTES,
        "record_count": 0,
        "total_bytes": 0,
        "files": [],
        "lineage": {"path": "lineage.jsonl", "bytes": 0, "sha256": digest(b"")},
    }
    daily_payload = json.dumps(former_daily).encode()
    root = {
        **{
            key: value
            for key, value in former_daily.items()
            if key not in {"files", "lineage"}
        },
        "source": source,
        "partitions": [
            {
                "date": day,
                "path": manifest,
                "sha256": digest(daily_payload),
                "record_count": 0,
                "total_bytes": 0,
                "shard_count": 0,
            }
        ],
    }
    for key, content in (
        (manifest, daily_payload),
        ("manifest.json", json.dumps(root).encode()),
    ):
        client.put_object(
            Key=_V012_KEY + key,
            Body=content,
            Metadata={
                "pack-run": "tokenplan-v012-pack1gb-20261119",
                "sha256": digest(content),
            },
        )
    return root, day


def test_packed_v012_appends_without_rewriting_an_existing_day(tmp_path, monkeypatch):
    client = MemoryS3()
    old_root, old_day = install_packed_v012(client)
    old_manifest_key = f"{_V012_KEY}dt={old_day}/manifest.json"
    old_manifest = client.objects[old_manifest_key]
    original_list = client.list_objects_v2

    def list_new_input_only(*, Prefix, **kwargs):
        assert f"dt={old_day}/" not in Prefix
        return original_list(Prefix=Prefix, **kwargs)

    monkeypatch.setattr(client, "list_objects_v2", list_new_input_only)
    with open_day(packed_v012_config(tmp_path, old_day), client.factory, "v2") as pub:
        assert pub.previous["status"] == "skipped_existing"
    day = "2026-11-16"
    cfg = packed_v012_config(tmp_path, day)
    snapshot = dict(client.objects)
    with open_day(cfg, client.factory, "v2") as pub:
        assert pub.previous["status"] == "skipped_empty"
    assert client.objects == snapshot

    client.put_object(
        Key=f"{_TOKENPLAN_KEY}masked-raw/v002/dt={day}/u/req_1.json", Body=b"raw"
    )
    client.fail = _V012_KEY + "manifest.json"
    with pytest.raises(OSError, match="injected"):
        with open_day(cfg, client.factory, "v2") as pub:
            finish(pub)
    assert json.loads(client.objects[client.fail][0]) == old_root
    assert f"{_V012_KEY}dt={day}/manifest.json" in client.objects
    client.fail = None
    with open_day(cfg, client.factory, "v2") as pub:
        result = pub.previous
        assert result["status"] == "reused"
    payload, metadata = client.objects[_V012_KEY + "manifest.json"]
    updated_root = json.loads(payload)
    assert metadata["sha256"] == digest(payload)
    assert updated_root["source"] == old_root["source"]
    assert updated_root["partitions"][0] == old_root["partitions"][0]
    receipt = updated_root["partitions"][1]
    assert receipt["date"] == day and receipt["sha256"] == result["manifest_sha256"]
    assert (
        json.loads(client.objects[_V012_KEY + receipt["path"]][0])["source"]
        == cfg.input_uri
    )
    assert client.objects[old_manifest_key] == old_manifest
    published = dict(client.objects)
    with open_day(cfg, client.factory, "v3") as pub:
        assert pub.previous["status"] == "skipped_existing"
    assert client.objects == published


def test_packed_v012_rejects_an_indexed_day_with_changed_daily_bytes(tmp_path):
    client = MemoryS3()
    _, old_day = install_packed_v012(client)
    key = f"{_V012_KEY}dt={old_day}/manifest.json"
    payload, metadata = client.objects[key]
    changed = payload + b"\n"
    client.put_object(
        Key=key, Body=changed, Metadata={**metadata, "sha256": digest(changed)}
    )
    with pytest.raises(ValueError, match="unexpected ownership or bytes"):
        with open_day(packed_v012_config(tmp_path, old_day), client.factory, "v2"):
            pytest.fail("inconsistent day was accepted")
