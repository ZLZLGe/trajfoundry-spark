from __future__ import annotations

import json

import pytest

from trajfoundry.models import Snapshot
from trajfoundry.pipeline import _eligible
from trajfoundry.spark.adapters import parse_payload


def _capture(endpoint, request, response, *, input_format="freerouter"):
    archive = {
        "path": endpoint,
        "request_body": request,
        "response_body": response,
        "status_code": 200,
    }
    result = parse_payload(
        "request.json", json.dumps(archive).encode(), input_format=input_format
    )
    return Snapshot.model_validate_json(result.snapshot_json)


def _chat_chunk(identifier, delta, finish=None):
    return {
        "id": identifier,
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "finish_reason": finish, "delta": delta}],
    }


def _chat_frames(chunks):
    return [{"seq": i, "data": chunk} for i, chunk in enumerate(chunks)]


def _chat_request(**fields):
    return {
        "messages": [{"role": "user", "content": "question"}],
        "stream": True,
        **fields,
    }


def test_freerouter_chat_archive_reconstructs_reply_without_done_and_keeps_schema_issue():
    frames = _chat_frames(
        [
            _chat_chunk("first", {"content": "an"}),
            _chat_chunk("first", {"content": "swer"}, "stop"),
            {
                "id": "first",
                "object": "chat.completion.chunk",
                "choices": [],
                "usage": {},
            },
        ]
    )
    snap = _capture(
        "/v1/chat/completions",
        _chat_request(tools=[{"type": "function", "name": "read", "parameters": []}]),
        frames,
    )
    assert _eligible(snap)
    assert snap.response[0].content == "answer"
    assert snap.tools[0].name == "read"
    assert "invalid_tool_schema" in {issue.code for issue in snap.issues}


@pytest.mark.parametrize(
    "failure",
    ["missing_stop", "mixed", "late_content", "gap", "missing_start", "missing_id"],
)
def test_freerouter_chat_archive_rejects_incomplete_or_mixed_stream(failure):
    chunks = [_chat_chunk("first", {"content": "a"}, "stop")]
    if failure == "missing_stop":
        chunks = [_chat_chunk("first", {"content": "a"})]
    elif failure == "mixed":
        chunks.insert(0, _chat_chunk("second", {"content": "b"}))
    elif failure == "late_content":
        chunks.append(_chat_chunk("first", {"content": "b"}))
    if failure == "missing_id":
        del chunks[0]["id"]
    frames = _chat_frames(chunks)
    if failure == "missing_start":
        frames[0]["seq"] = 2
    if failure == "gap":
        frames.append({"seq": 2, "data": "[DONE]"})
    snap = _capture("/v1/chat/completions", _chat_request(), frames)
    assert not _eligible(snap)
    assert "incomplete_sse" in {issue.code for issue in snap.issues}


def test_raw_chat_requires_done_data_frame():
    chunk = _chat_chunk("first", {"content": "answer"}, "stop")
    wire = f"data: {json.dumps(chunk)}\n\n"
    assert not _eligible(
        _capture("/v1/chat/completions", _chat_request(), wire + ": [DONE]")
    )
    assert _eligible(
        _capture("/v1/chat/completions", _chat_request(), wire + "data: [DONE]\n\n")
    )


def test_responses_cannot_reuse_history_if_terminal_body_is_missing():
    user = {"role": "user", "content": "question"}
    old = {"role": "assistant", "content": "old answer"}
    snap = _capture(
        "/v1/responses",
        {"input": [user, old], "stream": True},
        [{"type": "response.completed"}],
    )
    assert not _eligible(snap)
    assert not snap.response
    assert "invalid_sse_terminal_response" in {issue.code for issue in snap.issues}


def _anthropic_stream(reason):
    return [
        {"type": "message_start", "message": {"role": "assistant", "content": []}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": "answer"},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": reason}},
        {"type": "message_stop"},
    ]


@pytest.mark.parametrize(
    "reason, eligible",
    [("end_turn", True), (None, False), ("model_context_window_exceeded", False)],
)
def test_anthropic_stream_has_a_valid_stop_reason(reason, eligible):
    request = {"stream": True, "messages": [{"role": "user", "content": "question"}]}
    snap = _capture("/v1/messages", request, _anthropic_stream(reason))
    assert _eligible(snap) is eligible


def test_anthropic_text_prefill_and_explicit_tool_error_round_trip():
    request = {
        "messages": [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call", "name": "read", "input": {}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call",
                        "content": "result",
                        "is_error": False,
                    }
                ],
            },
            {"role": "assistant", "content": "prefix "},
        ]
    }
    body = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "answer"}],
    }
    snap = _capture("/v1/messages", request, body)
    assert snap.history[-1].role == "tool"
    assert snap.history[-1].is_error is False
    assert snap.response[0].content == "prefix answer"
