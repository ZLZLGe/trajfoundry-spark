"""Regression boundaries of the published prefix policy and dense Spark filenames."""

import json
import sqlite3
from copy import deepcopy
from functools import partial

import pytest

from trajfoundry.export import decode_session_filename
from trajfoundry.models import Message
from trajfoundry.spark import job
from trajfoundry.spark.bounded import BoundedBuildLimitError
from trajfoundry.spark.build import _set_sub_session_id, build_scope
from trajfoundry.spark.config import SparkNormalizeConfig
from trajfoundry.spark.manifest import DiskManifestAccumulator
from trajfoundry.spark.output import SparkObjectDescription, serialize_trajectory
from trajfoundry.spark.prefix import job as prefix
from trajfoundry.spark.prefix.lineage import LineageIndex
from trajfoundry.spark.prefix.projection import covers, project
from trajfoundry.spark.prefix.verification import raw_covers
from trajfoundry.validation import validate_output

from .test_spark_adapters import _tokenplan_envelope
from .test_spark_build import _snapshot
from .test_spark_job import LocalObjectStore, synthetic_reader
from .test_spark_job import local_spark as local_spark  # noqa: PLC0414 - pytest fixture
from .test_subagents import assistant, snapshot, spawn, user

DAY = "2026-08-26"


def _replay(call_id):
    return {
        "model": "m",
        "harness": "cli",
        "metadata": {"session_id": "s"},
        "messages": [
            {
                "role": "system",
                "content": "x-anthropic-billing-header: cc_version=1; cc_entrypoint=cli; cch=abc;",
            },
            {"role": "user", "content": "show"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "function": {"name": "read", "arguments": {"file": "example"}},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "name": "read", "content": "ok"},
            {"role": "assistant", "content": "done", "reasoning_content": ""},
        ],
    }


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "file",
        "result",
        "binding",
        "reasoning_turn",
        "masked_identity",
        "preamble",
    ],
)
def test_published_rules_and_independent_witness_agree(change):
    a, b = _replay("first"), _replay("replayed")
    a["tools"], b["tools"] = [{"name": "old"}], [{"name": "new"}]
    if change == "preamble":
        for n in (a, b):
            n["messages"][0]["content"] = (
                "You are Claude Code, Anthropic's official CLI for Claude.\n\n"
                + n["messages"][0]["content"]
            )
    b["messages"][0]["content"] = b["messages"][0]["content"].replace("abc", "def")
    a["messages"][-1].update(content="done \n", reasoning_content="thinking")
    a["messages"].append({"role": "assistant", "content": ""})
    b["messages"].extend(
        [{"role": "user", "content": "more"}, {"role": "assistant", "content": "next"}]
    )
    if change == "file":
        b["messages"][2]["tool_calls"][0]["function"]["arguments"]["file"] = "<MASK>"
    elif change == "result":
        b["messages"][3]["content"] = "different"
    elif change == "binding":
        b["messages"][3]["tool_call_id"] = "unresolved"
    elif change == "reasoning_turn":
        a["messages"][-1]["reasoning_content"] = "only thought"
    elif change == "masked_identity":
        a["normalization_audit"] = {"issues": [{"code": "metadata_session_id_masked"}]}
    original = deepcopy((a, b))
    ref = {"dataset": "sample", "date": DAY}
    expected = change in ("none", "preamble")
    assert (
        covers(
            project(a, "sample", DAY, prefix.POLICY),
            project(b, "sample", DAY, prefix.POLICY),
        )
        is expected
    )
    assert raw_covers(a, b, ref, ref, prefix.POLICY) is expected
    assert (a, b) == original


def _artifact(number, history, reply, *, model="m"):
    snap = _snapshot(f"user/req_{number}.json")
    snap.session_id, snap.model, snap.history, snap.response = (
        "real/session",
        model,
        history,
        [assistant(reply)],
    )
    item = build_scope([snap])[0]
    _set_sub_session_id(item.node, number)
    return serialize_trajectory(item.node, item.origins)


def _scan(artifacts, date=DAY):
    events = [("trajectory", item) for item in artifacts]
    frames = sorted(
        prefix._encode_partition(0, events, "tokenplan", date, 1),
        key=lambda row: row[0],
    )
    return list(prefix._scan_partition(0, frames, "tokenplan", date, 1, 2**30))


def test_dense_numeric_order_and_final_witness_across_branches_and_models(monkeypatch):
    monkeypatch.setattr(
        prefix, "_BLOCK_BYTES", 50
    )  # Force multi-block spill and reassembly.
    a = [user("first")]
    b = [*a, assistant("ok"), user("more")]
    c = [*b, assistant("more"), user("last")]
    artifacts = [
        _artifact(1, a, "ok"),
        _artifact(3, b, "more"),
        _artifact(14, c, "left"),
        _artifact(8, c, "right"),
        _artifact(20, a, "ok", model="other"),
    ]
    scanned = _scan(reversed(artifacts))
    decisions = {key[2]: v[1:] for key, v in scanned if key[1] == prefix._DECISION}
    final_names = {artifacts[i].filename for i in (2, 3, 4)}
    assert {
        name for name, (_, reason) in decisions.items() if reason == "kept"
    } == final_names
    assert all(target in final_names for target, _ in decisions.values())
    numbers = prefix._assign_numbers(sorted(prefix._ranking_keys(scanned)))
    numbered = prefix._numbered_partition(
        sorted([*scanned, *numbers], key=lambda pair: pair[0])
    )
    output = {
        item.node.metadata.source_file: serialize_trajectory(item.node, item.origins)
        for kind, item in numbered
        if kind == "trajectory"
    }
    for original, expected in ((8, 0), (14, 1), (20, 2)):
        artifact = output[f"req_{original}.json"]
        assert decode_session_filename(artifact.filename) == ("real/session", expected)
        source = next(
            x for x in artifacts if x.representative == artifact.representative
        )
        assert artifact.trajectory_id == source.trajectory_id
        assert {o["source_ref"] for o in artifact.origins} == {
            x.origins[0]["source_ref"]
            for x in artifacts
            if decisions[x.filename][0] == source.filename
        }


def test_equal_transcripts_use_original_bytes_before_renumbering():
    artifacts = []
    for number, thought in [(2, "old"), (22, "the longer original reasoning")]:
        snap = _snapshot(f"r{number}.json")
        snap.response = [
            Message(role="assistant", content="reply", reasoning_content=thought)
        ]
        item = build_scope([snap])[0]
        _set_sub_session_id(item.node, number)
        artifacts.append(serialize_trajectory(item.node, item.origins))
    scanned = _scan(artifacts)
    decisions = {
        key[2]: value[1:] for key, value in scanned if key[1] == prefix._DECISION
    }
    assert decisions[artifacts[0].filename] == (artifacts[1].filename, "equal")
    numbers = prefix._assign_numbers(sorted(prefix._ranking_keys(scanned)))
    [kept] = [
        v
        for k, v in prefix._numbered_partition(
            sorted([*scanned, *numbers], key=lambda kv: kv[0])
        )
        if k == "trajectory"
    ]
    assert kept.node.messages[-1].reasoning_content == "the longer original reasoning"
    assert kept.node.metadata.sub_session_id == 0
    assert (
        serialize_trajectory(kept.node, kept.origins).trajectory_id
        == artifacts[1].trajectory_id
    )
    assert len(kept.origins) == 2


def test_nested_child_inherits_the_final_number():
    call = assistant(calls=[spawn("spawn-1", "child")])
    event = snapshot(
        "parent-event",
        thread="main",
        turn="1",
        history=[user("delegate")],
        response=[call],
    )
    leaf = snapshot(
        "parent-leaf",
        thread="main",
        turn="2",
        history=[
            user("delegate"),
            call,
            Message(
                role="tool",
                tool_call_id="spawn-1",
                name="spawn_agent",
                content="started",
            ),
        ],
        response=[assistant("done")],
    )
    child = snapshot(
        "agent",
        thread="child",
        turn="c1",
        history=[user("subtask")],
        response=[assistant("answer")],
        parent_thread="main",
        parent_turn="1",
        forked_from="main",
        marker='{"spawn_call_id":"spawn-1","task_name":"child"}',
    )
    [built] = build_scope((event, leaf, child))
    _set_sub_session_id(built.node, 15)
    artifact = serialize_trajectory(built.node, built.origins)
    scanned = _scan([artifact])
    numbers = prefix._assign_numbers(sorted(prefix._ranking_keys(scanned)))
    [final] = [
        v
        for k, v in prefix._numbered_partition(
            sorted([*scanned, *numbers], key=lambda kv: kv[0])
        )
        if k == "trajectory"
    ]
    assert (
        final.node.metadata.sub_session_id
        == final.node.sub_agent_trajectory["spawn-1"].metadata.sub_session_id
        == 0
    )
    assert (
        serialize_trajectory(final.node, final.origins).trajectory_id
        == artifact.trajectory_id
    )


def test_raw_witness_rejection_and_duplicate_source_fail_closed(monkeypatch):
    items = [
        _artifact(1, [user("q")], "done"),
        _artifact(4, [user("q"), assistant("done"), user("more")], "done"),
    ]
    monkeypatch.setattr(prefix, "raw_covers", lambda *_: False)
    with pytest.raises(ValueError, match="independent raw prefix verification"):
        _scan(items)
    with sqlite3.connect(":memory:") as db:
        index = LineageIndex(db)
        origin = dict(items[0].origins[0])
        index.add(
            "final",
            [origin, dict(origin, reason_codes=["other"], disposition="excluded")],
        )
        merged = index.read("final", 2, 10000)
        assert (
            len(merged) == 1
            and merged[0]["disposition"] == "excluded"
            and "other" in merged[0]["reason_codes"]
        )
        with pytest.raises(BoundedBuildLimitError, match="max_root_bytes"):
            index.read("final", 2, 10)
        with pytest.raises(ValueError, match="conflicting immutable lineage"):
            index.add("final", [dict(origin, sha256="9" * 64)])


def test_numbered_manifest_rejects_gaps_and_sessionless_names(tmp_path):
    with DiskManifestAccumulator(
        tmp_path / "inventory",
        input_root="x",
        input_format="tokenplan",
        config_hash="x",
    ) as db:
        for n in (0, 2):
            db.add_object(
                SparkObjectDescription(f"s_sub_{n}.jsonl", "f" * 64, 12), str(n)
            )
        with pytest.raises(ValueError, match="nonconsecutive"):
            db.validate_dense_branches()
        db.add_object(SparkObjectDescription("s_sub_1.jsonl", "a" * 64, 12), "1")
        db.validate_dense_branches()
        db.add_object(
            SparkObjectDescription("no_session_id_wrong_sub_1.jsonl", "a" * 64, 12),
            "bad",
        )
        with pytest.raises(ValueError, match="sessionless"):
            db.validate_dense_branches()


def test_s3_retry_preserves_existing_branch_evidence(local_spark, tmp_path):
    output = tmp_path / "fake" / "out"
    raw = _tokenplan_envelope(session_id="real-session")
    records = [("u/req_1.json", json.dumps(raw).encode())]
    config = SparkNormalizeConfig(
        "s3://fake/input/dt=2026-08-26/",
        "s3://fake/out/",
        prefix_shards=("u/",),
        allow_existing_output=True,
    )

    def run():
        return job.run_spark_job(
            config,
            spark=local_spark,
            source_reader=partial(synthetic_reader, records=records),
            client_factory=partial(LocalObjectStore, str(tmp_path)),
        )

    first = run()
    paths = ["real-session_sub_0.jsonl", "lineage.jsonl"]
    expected = {name: (output / name).read_bytes() for name in paths}
    assert run()["prefix_deduplication"] == first["prefix_deduplication"]
    assert {name: (output / name).read_bytes() for name in paths} == expected
    assert validate_output(output).valid

    # An incomplete attempt may have used the old sparse branch numbering.
    (output / "manifest.json").unlink()
    stale = output / "real-session_sub_14.jsonl"
    stale.write_bytes(b"old branch")
    (output / "lineage.jsonl").write_bytes(b"old lineage")
    with pytest.raises(FileExistsError, match="real-session_sub_14"):
        run()
    assert stale.read_bytes() == b"old branch"
    assert (output / "lineage.jsonl").read_bytes() == b"old lineage"
    assert not (output / "manifest.json").exists()


@pytest.mark.parametrize(
    "path,expected",
    [
        ("x/dt=2026-08-26/u/", DAY),
        ("x/2026-08-26/", DAY),
        ("2026-08-26/not-a-partition/", ""),
        ("dt=2026-13-32/", ""),
        ("dt=2026-08-26/dt=2026-08-27/", ""),
    ],
)
def test_business_date_requires_unambiguous_partition(path, expected):
    assert prefix.business_date("s3://bucket/" + path) == expected


def _cross_chunk_records():
    records = []
    for idx in range(2):
        raw = _tokenplan_envelope(session_id="")
        raw["metadata"].update(
            source_user_id="alice",
            request_id=f"r-{idx}",
            received_at_ms=1000 * idx + 1,
            completed_at_ms=1000 * idx + 42,
        )
        if idx:
            raw["client_request"]["capture"]["body"]["messages"].extend(
                [
                    {"role": "assistant", "content": "done"},
                    {"role": "user", "content": "continue"},
                ]
            )
        records.append((f"alice/req_{idx}.json", json.dumps(raw).encode()))
    return records


@pytest.mark.parametrize("dated,expected", [(True, 1), (False, 2)])
def test_sessionless_across_build_chunks_from_raw(
    local_spark, tmp_path, dated, expected
):
    records = _cross_chunk_records()
    out = tmp_path / "output"
    result = job.run_spark_job(
        SparkNormalizeConfig(
            "s3://bucket/input/" + ("dt=" + DAY + "/" if dated else ""),
            str(out),
            shuffle_partitions=4,
            prefix_shards=("alice/",),
        ),
        spark=local_spark,
        source_reader=partial(synthetic_reader, records=records),
    )
    assert result["performance"]["sessionless_chunks"] == 2
    assert result["prefix_deduplication"] == {
        "candidates": 2,
        "kept": expected,
        "removed_equal": 0,
        "removed_prefix": 2 - expected,
        "verified_removed": 2 - expected,
    }
    lines = [
        json.loads(line) for line in (out / "lineage.jsonl").read_bytes().splitlines()
    ]
    assert {x["source_ref"] for line in lines for x in line["origins"]} == {
        name for name, _ in records
    }
    assert len(list(out.glob("no_session_id_*_sub_0.jsonl"))) == expected
    assert validate_output(out).valid


@pytest.mark.parametrize("failure", ["witness", "upload"])
def test_prefix_failure_prevents_manifest(local_spark, tmp_path, monkeypatch, failure):
    class FailedUpload(LocalObjectStore):
        def put_object(self, *, Bucket, Key, Body, **kwargs):
            if Key.endswith("_sub_0.jsonl"):
                raise OSError("injected trajectory upload failure")
            return super().put_object(Bucket=Bucket, Key=Key, Body=Body, **kwargs)

    def reject_witness(*args):
        # This function runs in the Spark worker's Python process.
        from unittest.mock import patch

        from trajfoundry.spark.prefix import job as worker_prefix

        with patch.object(worker_prefix, "raw_covers", return_value=False):
            yield from worker_prefix._scan_partition(*args)

    client = LocalObjectStore
    if failure == "witness":
        monkeypatch.setattr(prefix, "_scan_partition", reject_witness)
        message = "failed independent raw prefix verification"
    else:
        client = FailedUpload
        message = "injected trajectory upload failure"
    with pytest.raises(Exception, match=message):
        job.run_spark_job(
            SparkNormalizeConfig(
                f"s3://fake/input/dt={DAY}/",
                "s3://fake/out/",
                shuffle_partitions=4,
                prefix_shards=("alice/",),
            ),
            spark=local_spark,
            source_reader=partial(synthetic_reader, records=_cross_chunk_records()),
            client_factory=partial(client, str(tmp_path)),
        )
    assert not (tmp_path / "fake" / "out" / "manifest.json").exists()
