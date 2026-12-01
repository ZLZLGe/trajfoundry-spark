from __future__ import annotations

import json
from dataclasses import replace

import pytest

from trajfoundry.canonical import trajectory_id
from trajfoundry.models import (
    CaptureReplayEvidence,
    CompactionEvidence,
    Message,
    Snapshot,
    ToolDefinition,
)
from trajfoundry.spark.adapters import parse_payload
from trajfoundry.spark.component_plan import (
    component_key,
    merge_summaries,
    summarize_snapshot,
)
from trajfoundry.spark.output import parent_spawn_exists, serialize_trajectory
from trajfoundry.spark.prefix import job as prefix
from trajfoundry.spark.replay import build_verified_scope

from .test_spark_adapters import _tokenplan_envelope
from .test_subagents import assistant, snapshot, spawn, user

DAY = "2026-10-05"


def _publish(items):
    def records():
        for item in items:
            yield (
                "trajectory",
                serialize_trajectory(
                    item.node,
                    item.origins,
                    parent=item.parent,
                    protect_from_prefix=item.protect_from_prefix,
                    history_length=item.history_length,
                    response_id=item.response_id,
                    previous_response_id=item.previous_response_id,
                    replay_protocol=item.replay_protocol,
                ),
            )

    frames = sorted(
        prefix._encode_partition(0, records(), "tokenplan", DAY, 1),
        key=lambda row: row[0],
    )
    scanned = list(prefix._scan_partition(0, frames, "tokenplan", DAY, 1, 32 * 1024**2))
    ranks = prefix._assign_numbers(sorted(prefix._ranking_keys(scanned)))
    return [
        value
        for kind, value in prefix._numbered_partition(
            sorted([*scanned, *ranks], key=lambda row: row[0])
        )
        if kind == "trajectory"
    ]


def _thinking(content, text, signature):
    return assistant(content).model_copy(
        update={
            "reasoning_content": text,
            "reasoning_details": [
                {"type": "thinking", "thinking": text, "signature": signature}
            ],
        }
    )


def _capture(name, time, **kwargs):
    kwargs.setdefault("thread", "main")
    kwargs.setdefault("turn", name)
    source = snapshot(name, **kwargs)
    source.captured_at = time
    source.request_id = name
    return source


def test_independent_thinking_survives_raw_and_publish_dedup():
    prompt = user("question")
    a = _thinking("answer", "first reasoning", "sig-a")
    b = _thinking("answer", "second reasoning", "sig-b")
    first = _capture("first", "1", history=[prompt], response=[a])
    second = _capture("second", "2", history=[prompt], response=[b])
    last = _capture(
        "last",
        "3",
        history=[prompt, b, user("follow-up")],
        response=[assistant("done")],
    )

    items = list(build_verified_scope([last, second, first], day=DAY, in_memory=True))
    assert len(items) == 2
    assert items == list(
        build_verified_scope([first, second, last], day=DAY, in_memory=False)
    )
    final = _publish(items)
    assert len(final) == 2
    by_reply = {row.node.messages[1].reasoning_content: row for row in final}
    assert {item["source_ref"] for item in by_reply[a.reasoning_content].origins} == {
        first.source_path
    }
    assert {item["source_ref"] for item in by_reply[b.reasoning_content].origins} == {
        second.source_path,
        last.source_path,
    }


def test_empty_response_replay_does_not_allow_publish_to_join_independent_generation():
    first = _capture(
        "first", "1", history=[user("question")], response=[assistant("answer")]
    )
    second = first.model_copy(
        update={
            "source_path": "second.json",
            "request_id": "second",
            "captured_at": "2",
        }
    )
    items = list(build_verified_scope([first, second], day=DAY, in_memory=False))
    assert len(items) == 2
    assert len({trajectory_id(item.node) for item in items}) == 2
    assert len(_publish(items)) == 2


def test_independent_generations_keep_canonical_quality_issue_order():
    first = _capture("first", "1", history=[user("question")], response=[assistant()])
    second = _capture("second", "2", history=first.history, response=first.response)
    rows = _publish(
        list(build_verified_scope([second, first], day=DAY, in_memory=True))
    )
    assert len(rows) == 2
    for row in rows:
        audit = row.node.normalization_audit
        assert "no_final_assistant_turn" in audit.reason_codes
    assert (
        sum(
            issue.code == "independent_generation"
            for row in rows
            for issue in row.node.normalization_audit.issues
        )
        == 1
    )


def test_compacted_child_keeps_verified_link_through_final_publication():
    start = _capture(
        "spawn",
        "1",
        thread="main",
        turn="parent-turn",
        history=[user("delegate")],
        response=[assistant(calls=[spawn("call", "child")])],
    )
    start.tools = [ToolDefinition(name="spawn_agent")]
    original = _capture(
        "child",
        "2",
        thread="child",
        parent_thread="main",
        parent_turn="parent-turn",
        marker='{"spawn_call_id":"call","task_name":"child"}',
        history=[user("initial")],
        response=[assistant("answer")],
    )
    compaction = CompactionEvidence(kind="codex", context_hash="context", window="1")
    continued = _capture(
        "continued",
        "3",
        thread="child",
        history=[user("compaction summary")],
        response=[assistant("continued answer")],
    )
    continued.replay_evidence = CaptureReplayEvidence(compaction=compaction)

    items = list(
        build_verified_scope([continued, start, original], day=DAY, in_memory=False)
    )
    final = _publish(items)
    root = next(item for item in final if item.parent is None)
    child = next(item for item in final if item.parent is not None)
    assert root.node.sub_agent_trajectory["call"].is_post_compaction is False
    assert child.node.is_post_compaction is True
    assert child.node.completeness_tag == "linked_subagent_segment"
    assert child.parent.trajectory_id == trajectory_id(root.node)
    assert child.parent.path == []
    assert parent_spawn_exists(root.node, child.parent)
    assert {origin["source_ref"] for origin in root.origins} == {
        start.source_path,
        original.source_path,
    }
    assert {origin["source_ref"] for origin in child.origins} == {continued.source_path}


def test_compaction_requires_evidence_and_separate_windows():
    history = [user("context")]
    original = _capture(
        "original", "1", history=history, response=[assistant("initial")]
    )
    compressed = _capture(
        "compressed", "2", history=history, response=[assistant("same")]
    )
    later = _capture("later", "4", history=history, response=[assistant("same")])
    auxiliary = _capture(
        "aux", "3", history=[user("side question")], response=[assistant("side answer")]
    )
    for item, window in ((compressed, "1"), (later, "2")):
        item.replay_evidence = CaptureReplayEvidence(
            compaction=CompactionEvidence(
                kind="codex", context_hash="same", window=window
            )
        )
    rows = _publish(
        list(
            build_verified_scope(
                [original, compressed, auxiliary, later], day=DAY, in_memory=True
            )
        )
    )
    indexed = {row.node.source: row.node for row in rows}
    assert not indexed["original.json"].is_post_compaction
    assert not indexed["aux.json"].is_post_compaction
    assert indexed["compressed.json"].is_post_compaction
    assert indexed["later.json"].is_post_compaction
    assert trajectory_id(indexed["compressed.json"]) != trajectory_id(
        indexed["later.json"]
    )


@pytest.mark.parametrize("field", ["model", "harness", "instructions"])
def test_replay_stays_in_its_model_and_harness_context(field):
    prompt = user("question")
    original = assistant("answer").model_copy(
        update={"reasoning_content": "original thought"}
    )
    first = _capture("first", "1", history=[prompt], response=[original])
    last = _capture(
        "last",
        "2",
        history=[prompt, assistant("answer"), user("continue")],
        response=[assistant("done")],
    )
    setattr(last, field, "different")
    rows = _publish(list(build_verified_scope([last, first], day=DAY, in_memory=True)))
    assert len(rows) == 2
    assert {row.node.messages[1].reasoning_content for row in rows} == {
        "",
        "original thought",
    }


def test_exact_replay_retains_distinct_nonblank_reasoning_text():
    prompt = user("question")
    prior = assistant("answer").model_copy(update={"reasoning_content": "none"})
    replay = prior.model_copy(update={"reasoning_content": "unknown"})
    first = _capture("first", "1", history=[prompt], response=[prior])
    last = _capture("last", "2", history=[prompt, replay], response=[assistant("done")])
    rows = list(build_verified_scope([last, first], day=DAY, in_memory=False))
    assert {row.node.messages[1].reasoning_content for row in _publish(rows)} == {
        "none",
        "unknown",
    }


def test_opaque_response_reasoning_requires_a_retained_copy():
    prompt = user("question")
    original = assistant("answer").model_copy(
        update={
            "reasoning": {
                "type": "reasoning",
                "id": "rs-1",
                "encrypted_content": "opaque",
            }
        }
    )
    first = _capture("first", "1", history=[prompt], response=[original])
    last = _capture(
        "last",
        "2",
        history=[prompt, assistant("answer"), user("more")],
        response=[assistant("done")],
    )
    assert (
        len(
            _publish(list(build_verified_scope([last, first], day=DAY, in_memory=True)))
        )
        == 2
    )


def test_replayed_signature_survives_cleaned_position_alignment():
    call = spawn("original-call", "child").model_copy(deep=True)
    call.function.name = "Read"
    signed = _thinking("", "look up the file", "sig-a").model_copy(
        update={"tool_calls": [call]}
    )
    history = [user("question"), assistant("intro"), user("please read")]
    first = _capture("first", "1", history=history, response=[signed])
    last = _capture(
        "last",
        "2",
        history=[
            *history[:2],
            assistant(),
            history[-1],
            assistant(calls=[call]),
            Message(role="tool", name="Read", tool_call_id=call.id, content="found"),
        ],
        response=[assistant("done")],
    )
    for item in (first, last):
        item.session_id = ""
        item.sessionless_chunk_id = "a" * 64
        item.user_id = "known-user"
        item.provider, item.operation = "anthropic", "messages"
        item.tools = [ToolDefinition(name="Read")]
    summary = merge_summaries(summarize_snapshot(first), summarize_snapshot(last))
    assert component_key(first, summary) == component_key(last, summary)
    [row] = _publish(
        list(build_verified_scope([last, first], day=DAY, in_memory=False))
    )
    assert len(row.origins) == 2
    assert row.node.messages[3] == signed


def test_reused_window_cannot_assign_an_unrelated_compression_segment():
    history = [user("question")]
    first = _capture("first", "1", history=history, response=[assistant("start")])
    second = _capture(
        "second", "2", history=history, response=[assistant("second segment")]
    )
    third = _capture(
        "third", "3", history=history, response=[assistant("third segment")]
    )
    last = _capture(
        "last", "4", history=history, response=[assistant("no explicit history")]
    )
    second.replay_evidence = CaptureReplayEvidence(
        compaction=CompactionEvidence(kind="codex", context_hash="c1", window="reused")
    )
    third.replay_evidence = CaptureReplayEvidence(
        compaction=CompactionEvidence(kind="codex", context_hash="c2", window="reused")
    )
    last.replay_evidence = CaptureReplayEvidence(
        compaction=CompactionEvidence(window="reused")
    )
    results = list(
        build_verified_scope([last, third, second, first], day=DAY, in_memory=True)
    )
    assert {row.node.source: row.node.is_post_compaction for row in results} == {
        "first.json": False,
        "second.json": True,
        "third.json": True,
        "last.json": False,
    }


def _byte_chunk(number, history, reply, *, previous=""):
    item = _capture(
        f"req{number}",
        f"2026-10-05T10:00:0{number}Z",
        history=history,
        response=[assistant(reply)],
    )
    item.session_id = ""
    item.user_id = "user"
    item.sessionless_chunk_id = str(number) * 64
    if previous:
        item.replay_evidence = CaptureReplayEvidence(
            response_id=f"resp{number}", previous_response_id=previous
        )
    else:
        item.replay_evidence = CaptureReplayEvidence(response_id=f"resp{number}")
    return next(build_verified_scope([item], day=DAY, in_memory=False))


def test_publication_cannot_choose_between_independent_chunk_replies():
    history = [user("question")]
    first = _byte_chunk(1, history, "answer")
    second = _byte_chunk(2, history, "answer")
    last = _byte_chunk(3, [*history, assistant("answer"), user("follow-up")], "done")
    assert len(_publish([first, second, last])) == 3


def test_explicit_response_reference_cannot_become_a_wrong_transitive_witness():
    history = [user("question")]
    followup = [*history, assistant("answer"), user("follow-up")]
    first = _byte_chunk(1, history, "answer")
    second = _byte_chunk(2, followup, "continue")
    last = _byte_chunk(
        3, [*followup, assistant("continue"), user("another")], "done", previous="resp2"
    )
    rows = _publish([first, second, last])
    assert {row.node.source: len(row.origins) for row in rows} == {
        "req2.json": 2,
        "req3.json": 1,
    }


def test_compaction_child_with_ambiguous_spawn_stays_orphan():
    call = spawn("duplicate-call", "child")
    parent = _capture(
        "start",
        "1",
        turn="parent-turn",
        history=[user("delegate")],
        response=[assistant(calls=[call, call])],
    )
    child = _capture(
        "child",
        "2",
        thread="child",
        parent_thread="main",
        parent_turn="parent-turn",
        marker='{"spawn_call_id":"duplicate-call","task_name":"child"}',
        history=[user("compaction summary")],
        response=[assistant("answer")],
    )
    child.replay_evidence = CaptureReplayEvidence(
        compaction=CompactionEvidence(kind="codex", context_hash="summary")
    )
    rows = _publish(
        list(build_verified_scope([child, parent], day=DAY, in_memory=False))
    )
    assert len(rows) == 2
    assert all(row.parent is None for row in rows)
    orphan = next(row.node for row in rows if row.node.source == "child.json")
    assert orphan.is_post_compaction is True
    assert orphan.completeness_tag == "orphan_sub"


def test_publication_ambiguity_includes_generations_from_the_same_chunk():
    history = [user("question")]
    first = _capture(
        "first", "2026-10-05T10:00:01Z", history=history, response=[assistant("answer")]
    )
    second = _capture(
        "second", "2026-10-05T10:00:02Z", history=history, response=first.response
    )
    for item, identifier in ((first, "resp1"), (second, "resp2")):
        item.session_id = ""
        item.user_id = "user"
        item.sessionless_chunk_id = "1" * 64
        item.replay_evidence = CaptureReplayEvidence(response_id=identifier)
    built = list(build_verified_scope([first, second], day=DAY, in_memory=False))
    follow_up = [*history, assistant("answer"), user("follow-up")]
    last = _byte_chunk(3, follow_up, "done")
    assert len(_publish([*built, last])) == 3
    last = _byte_chunk(3, follow_up, "done", previous="resp2")
    assert {
        row.node.source: {o["source_ref"] for o in row.origins}
        for row in _publish([*built, last])
    } == {
        "first.json": {first.source_path},
        "req3.json": {second.source_path, "/req3.json"},
    }


def test_publication_respects_raw_replay_protocol_scope():
    history = [user("question")]
    first = _byte_chunk(1, history, "answer")
    last = _byte_chunk(2, [*history, assistant("answer"), user("follow-up")], "done")
    assert len(_publish([first, last])) == 1
    last = replace(last, replay_protocol="freerouter:openai:chat_completions")
    assert len(_publish([first, last])) == 2


def test_identical_spawn_ids_are_routed_independently_per_owner():
    records = []
    for owner in ("a", "b"):
        parent = _capture(
            f"parent-{owner}",
            "1",
            turn="parent-turn",
            history=[user("delegate")],
            response=[assistant(calls=[spawn("same-id", owner)])],
        )
        child = _capture(
            f"child-{owner}",
            "2",
            thread="child",
            parent_thread="main",
            parent_turn="parent-turn",
            marker=f'{{"spawn_call_id":"same-id","task_name":"{owner}"}}',
            history=[user("continue")],
            response=[assistant("answer")],
        )
        parent.replay_evidence = CaptureReplayEvidence(owner=owner)
        child.replay_evidence = CaptureReplayEvidence(
            owner=owner,
            compaction=CompactionEvidence(kind="codex", context_hash="summary"),
        )
        records.extend((child, parent))
    rows = _publish(list(build_verified_scope(records, day=DAY, in_memory=False)))
    roots = {
        trajectory_id(row.node): row.node.source for row in rows if row.parent is None
    }
    assert len(rows) == 4
    assert {
        row.node.source: roots[row.parent.trajectory_id]
        for row in rows
        if row.parent is not None
    } == {"child-a.json": "parent-a.json", "child-b.json": "parent-b.json"}


def test_compacted_grandchild_references_nested_parent_path():
    root = _capture(
        "root",
        "1",
        turn="root-turn",
        history=[user("delegate")],
        response=[assistant(calls=[spawn("outer", "child")])],
    )
    middle = _capture(
        "middle",
        "2",
        thread="child",
        turn="child-turn",
        parent_thread="main",
        parent_turn="root-turn",
        marker='{"spawn_call_id":"outer","task_name":"child"}',
        history=[user("delegate again")],
        response=[assistant(calls=[spawn("inner", "grandchild")])],
    )
    end = _capture(
        "end",
        "3",
        thread="grandchild",
        parent_thread="child",
        parent_turn="child-turn",
        marker='{"spawn_call_id":"inner","task_name":"grandchild"}',
        history=[user("continue")],
        response=[assistant("answer")],
    )
    end.replay_evidence = CaptureReplayEvidence(
        compaction=CompactionEvidence(kind="codex", context_hash="summary"),
    )
    rows = _publish(
        list(build_verified_scope([end, middle, root], day=DAY, in_memory=True))
    )
    parent = next(row for row in rows if row.parent is None)
    linked = next(row for row in rows if row.parent is not None)
    assert len(rows) == 2
    assert linked.parent.path == ["outer"]
    assert linked.parent.spawn_call_id == "inner"
    assert linked.parent.trajectory_id == trajectory_id(parent.node)
    assert parent_spawn_exists(parent.node, linked.parent)


def test_ambiguous_window_cannot_rejoin_pre_compaction_history():
    prompt = [user("initial")]
    initial = _capture("initial", "1", history=prompt, response=[assistant("answer")])
    compressed = [
        _capture(
            f"segment{i}",
            str(i),
            history=[user(f"summary {i}")],
            response=[assistant("done")],
        )
        for i in (2, 3)
    ]
    for item in compressed:
        item.replay_evidence = CaptureReplayEvidence(
            compaction=CompactionEvidence(
                kind="codex", context_hash=item.request_id, window="same"
            )
        )
    ambiguous = _capture(
        "ambiguous",
        "4",
        history=[*prompt, assistant("answer"), user("more")],
        response=[assistant("done")],
    )
    ambiguous.replay_evidence = CaptureReplayEvidence(
        compaction=CompactionEvidence(window="same")
    )
    rows = _publish(
        list(
            build_verified_scope(
                [*compressed, ambiguous, initial], day=DAY, in_memory=False
            )
        )
    )
    assert len(rows) == 4
    assert (
        next(
            row for row in rows if row.node.source == "ambiguous.json"
        ).node.is_post_compaction
        is False
    )


def test_replay_chronology_normalizes_offset_before_matching():
    prompt = [user("question")]
    generated_later = _capture(
        "later",
        "2026-10-05T11:00:02+00:00",
        history=prompt,
        response=[assistant("answer")],
    )
    generated_first = _capture(
        "first",
        "2026-10-05T18:00:00+07:00",
        history=[*prompt, assistant("answer"), user("more")],
        response=[assistant("done")],
    )
    rows = _publish(
        list(
            build_verified_scope(
                [generated_later, generated_first], day=DAY, in_memory=True
            )
        )
    )
    assert len(rows) == 2
    assert all(len(row.origins) == 1 for row in rows)


def test_separate_compaction_windows_stay_distinct_across_chunks():
    prompt = [user("summary")]
    first = _capture(
        "first",
        "2026-10-05T00:00:01Z",
        history=prompt,
        response=[assistant("answer")],
    )
    last = _capture(
        "last",
        "2026-10-05T00:00:02Z",
        history=[*prompt, assistant("answer"), user("more")],
        response=[assistant("done")],
    )
    for index, item in enumerate((first, last), 1):
        item.session_id = ""
        item.user_id = "user"
        item.sessionless_chunk_id = str(index) * 64
        item.replay_evidence = CaptureReplayEvidence(
            compaction=CompactionEvidence(
                kind="codex", context_hash="similar-summary", window=str(index)
            )
        )
    built = [
        next(build_verified_scope([item], day=DAY, in_memory=True))
        for item in (first, last)
    ]
    rows = _publish(built)
    assert len(rows) == 2
    assert all(row.node.is_post_compaction and len(row.origins) == 1 for row in rows)


def test_exact_archive_copies_share_one_replay_witness_and_keep_both_origins():
    raw = _tokenplan_envelope(session_id="session")
    raw["client_response"]["capture"]["body"]["id"] = "msg-first"
    copies = []
    for source in ("one.json", "two.json"):
        raw["metadata"]["archive_copy"] = source
        row = parse_payload(source, json.dumps(raw).encode(), input_format="tokenplan")
        copies.append(Snapshot.model_validate_json(row.snapshot_json))
    assert copies[0].source_sha256 != copies[1].source_sha256
    assert copies[0].replay_evidence.archive_body_sha256
    assert copies[0].replay_evidence == copies[1].replay_evidence

    raw["metadata"].update(request_id="next", received_at_ms=2000, completed_at_ms=2300)
    raw["client_request"]["capture"]["body"]["messages"].extend(
        [
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "what next?"},
        ]
    )
    raw["client_response"]["capture"]["body"]["id"] = "msg-last"
    row = parse_payload("last.json", json.dumps(raw).encode(), input_format="tokenplan")
    last = Snapshot.model_validate_json(row.snapshot_json)
    [built] = _publish(
        list(build_verified_scope([last, *copies], day=DAY, in_memory=False))
    )
    assert built.node.source == "last.json"
    assert {item["source_ref"] for item in built.origins} == {
        "one.json",
        "two.json",
        "last.json",
    }

    # An archive with different raw content is never identified as an alias.
    copies[1].replay_evidence.archive_body_sha256 = "f" * 64
    built = _publish(
        list(build_verified_scope([last, *copies], day=DAY, in_memory=True))
    )
    assert len(built) == 3 and all(len(item.origins) == 1 for item in built)


def test_publication_removal_does_not_resolve_sibling_witness_ambiguity():
    history = [user("question")]
    first = _byte_chunk(1, history, "same")
    second = _byte_chunk(2, history, "same")
    replay = [*history, assistant("same")]
    confirmed = _byte_chunk(3, [*replay, user("c4")], "done", previous="resp1")
    ambiguous = _byte_chunk(4, [*replay, user("descendant")], "done")
    rows = _publish([first, second, confirmed, ambiguous])
    assert {
        row.node.source: {o["source_ref"] for o in row.origins} for row in rows
    } == {
        "req2.json": {"/req2.json"},
        "req3.json": {"/req1.json", "/req3.json"},
        "req4.json": {"/req4.json"},
    }
