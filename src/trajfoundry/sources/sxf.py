"""Adapters for SXF JSONL capture envelopes.

SXF stores one raw API capture per JSONL row.  Responses and Chat Completions
responses are commonly encoded as Server-Sent Events (SSE) text, while the
normal provider adapters consume decoded event objects or a final completion
object.  This module deliberately keeps the transport adaptation separate from
the provider semantics so the existing prefix aggregation and quality gates
remain the single source of truth.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from io import StringIO
from typing import Any


class SXFError(ValueError):
    """Raised when an SXF envelope or transport body cannot be adapted."""


_RAW_SCHEMA = "tap_raw_capture_record.v1"
_IDENTITY_HEADER_ALIASES = {
    "session-id": "session_id",
    "session_id": "session_id",
    "thread-id": "thread_id",
    "thread_id": "thread_id",
    "turn-id": "turn_id",
    "turn_id": "turn_id",
    "parent-thread-id": "parent_thread_id",
    "parent_thread_id": "parent_thread_id",
    "parent-turn-id": "parent_turn_id",
    "parent_turn_id": "parent_turn_id",
    "forked-from-thread-id": "forked_from_thread_id",
    "forked_from_thread_id": "forked_from_thread_id",
}
_PROMOTED_IDENTITY_FIELDS = (
    "session_id",
    "thread_id",
    "turn_id",
    "parent_thread_id",
    "parent_turn_id",
    "forked_from_thread_id",
)


def _header_scalar(value: Any) -> Any:
    """Unwrap the singleton-list representation used by SXF headers."""

    if isinstance(value, list):
        if len(value) == 1:
            return value[0]
        return value
    return value


def sanitize_identity_headers(value: Any) -> dict[str, Any]:
    """Keep only identity-related request headers and flatten their values.

    Header values in the raw SXF envelope are usually arrays.  Provider
    identity extraction expects semantic scalar values, and no other headers
    should be carried into the normalization pipeline.
    """

    if not isinstance(value, Mapping):
        return {}
    result: dict[str, Any] = {}
    for raw_key, raw_value in value.items():
        key = str(raw_key).strip().lower()
        if key == "x-codex-turn-metadata":
            result[key] = _header_scalar(raw_value)
            continue
        if key in {
            "x-codex-parent-thread-id",
            "x-openai-subagent",
            "x-claude-code-session-id",
        }:
            result[key] = _header_scalar(raw_value)
            continue
        canonical = _IDENTITY_HEADER_ALIASES.get(key)
        if canonical is not None:
            result[canonical] = _header_scalar(raw_value)
    return result


def _json_loads(value: str, *, path: str) -> Any:
    try:
        return json.loads(value)
    except (TypeError, ValueError) as error:
        raise SXFError(f"{path} is not valid JSON") from error


def _sse_field(line: str) -> tuple[str, str] | None:
    if line.startswith(":"):
        return None
    if ":" not in line:
        return (line, "")
    name, value = line.split(":", 1)
    value = value.removeprefix(" ")
    return name, value


def parse_sse_events(
    text: str, *, allow_done: bool = False, require_done: bool = False
) -> list[dict[str, Any]]:
    """Decode an SSE body into JSON event objects.

    SSE data may span multiple ``data:`` lines.  Comment-only keepalives and
    transport fields such as ``id``/``retry`` are ignored.  ``[DONE]`` is a
    Chat Completions marker and is not returned as an event.
    """

    if not isinstance(text, str):
        raise SXFError("SSE body must be text")

    events: list[dict[str, Any]] = []
    event_name: str | None = None
    data_lines: list[str] = []
    saw_done = False

    def flush() -> None:
        nonlocal event_name, data_lines, saw_done
        if not data_lines:
            event_name = None
            data_lines = []
            return
        payload = "\n".join(data_lines)
        data_lines = []
        current_event = event_name
        event_name = None
        if require_done and saw_done:
            raise SXFError("data after the Chat Completions end marker")
        if payload.strip() == "[DONE]":
            if not allow_done:
                raise SXFError("unexpected [DONE] marker in Responses SSE")
            saw_done = True
            return
        decoded = _json_loads(payload, path="response_body SSE data")
        values: list[Any]
        if isinstance(decoded, list):
            values = decoded
        else:
            values = [decoded]
        for value in values:
            if not isinstance(value, Mapping):
                raise SXFError("SSE data must decode to an object")
            event = dict(value)
            if current_event is not None:
                event_type = event.get("type")
                if event_type is not None and event_type != current_event:
                    raise SXFError(
                        "SSE event name does not match the event object's type"
                    )
                if event_type is None:
                    event["type"] = current_event
            events.append(event)

    # SSE has CR, LF and CRLF line endings. Unicode line separators can
    # occur literally inside a quoted JSON string in a data field.
    for raw_line in StringIO(text, newline=None):
        line = raw_line.removesuffix("\n")
        if line == "":
            flush()
            continue
        field = _sse_field(line)
        if field is None:
            continue
        name, value = field
        if name == "event":
            event_name = value
        elif name == "data":
            data_lines.append(value)
        # id/retry and unknown extension fields are transport metadata.
    flush()
    if require_done and not saw_done:
        raise SXFError("Chat Completions SSE stream is missing [DONE]")
    return events


def _looks_like_sse(text: str) -> bool:
    return any(
        line.startswith(("event:", "data:", ":"))
        for line in StringIO(text, newline=None)
    )


def _chat_content(fragments: list[Any]) -> str | list[Any]:
    if all(isinstance(fragment, str) for fragment in fragments):
        return "".join(fragments)
    parts = []
    for fragment in fragments:
        if isinstance(fragment, list):
            parts.extend(fragment)
        else:
            parts.append({"type": "text", "text": fragment})
    return parts


def _chat_reasoning_details(fragments: list[Any]) -> list[Any]:
    """Join deltas with a declared block identity; keep anonymous blocks in wire order."""
    blocks: list[dict[str, Any]] = []
    pieces: list[dict[str, list[str]]] = []
    indexed: dict[tuple[str, int | str], int] = {}
    invalid = []
    payload_fields = {"text", "summary", "thinking", "data", "signature"}
    for fragment in fragments:
        if not isinstance(fragment, dict):
            invalid.append(fragment)
            continue
        index, identifier = fragment.get("index"), fragment.get("id")
        keys = []
        if isinstance(identifier, str) and identifier:
            keys.append(("id", identifier))
        if type(index) is int and index >= 0:
            keys.append(("index", index))
        # Some providers interleave multiple IDs at the same index.
        position = next((indexed[key] for key in keys if key in indexed), None)
        block = blocks[position] if position is not None else {}
        same_id = bool(identifier) and block.get("id") == identifier
        if position is None or any(
            field not in payload_fields
            and not (field == "index" and same_id)
            and value is not None
            and block.get(field) is not None
            and block[field] != value
            for field, value in fragment.items()
        ):
            position = len(blocks)
            block = {}
            blocks.append(block)
            pieces.append({})
        chunks = pieces[position]
        for key in keys:
            indexed[key] = position
        for field, value in fragment.items():
            if value is None or (field == "index" and block.get(field) is not None):
                block.setdefault(field, value)
            elif field in payload_fields and isinstance(value, str):
                chunks.setdefault(field, []).append(value)
            else:
                chunks.pop(field, None)
                block[field] = value
    for block, chunks in zip(blocks, pieces, strict=True):
        block.update((field, "".join(parts)) for field, parts in chunks.items())
    if all(type(block.get("index")) is int for block in blocks):
        blocks.sort(key=lambda block: block["index"])
    # The provider adapter reports malformed optional blocks without dropping the reply.
    return [*blocks, *invalid]


def aggregate_chat_event_archive(frames: list[Any]) -> dict[str, Any]:
    """Reassemble FreeRouter's sequenced archive of Chat Completions frames."""
    events = []
    last_seq = None
    saw_done = False
    for frame in frames:
        if not isinstance(frame, Mapping) or type(frame.get("seq")) is not int:
            raise SXFError("Chat Completions archive requires sequenced frames")
        seq = frame["seq"]
        if last_seq is None and seq not in (0, 1):
            raise SXFError("Chat Completions archive is missing its initial frame")
        if last_seq is not None and seq != last_seq + 1:
            raise SXFError("Chat Completions archive frame sequence is not contiguous")
        last_seq = seq
        if saw_done:
            raise SXFError("Chat Completions archive contains frames after [DONE]")
        data = frame.get("data")
        if isinstance(data, str):
            if data.strip() == "[DONE]":
                saw_done = True
                continue
            data = _json_loads(data, path="response_body frame data")
        if not isinstance(data, Mapping):
            raise SXFError("Chat Completions archive frame data must be an object")
        if data.get("choices"):
            identifier = data.get("id")
            if not isinstance(identifier, str) or not identifier.strip():
                raise SXFError("Chat Completions archive chunk has no completion ID")
        events.append(data)
    return _aggregate_chat_events(events, strict=True)


def _aggregate_chat_chunks(text: str, *, strict: bool = False) -> dict[str, Any]:
    events = parse_sse_events(text, allow_done=True, require_done=strict)
    if not strict and not text.rstrip().endswith("[DONE]"):
        raise SXFError("Chat Completions SSE stream is missing [DONE]")
    return _aggregate_chat_events(events, strict=strict)


def _aggregate_chat_events(
    events: list[Mapping[str, Any]], *, strict: bool
) -> dict[str, Any]:
    if strict and any(
        event.get("error") is not None or event.get("type") == "error"
        for event in events
    ):
        raise SXFError("Chat Completions SSE stream contains an error")
    chunks = [
        event for event in events if event.get("object") == "chat.completion.chunk"
    ]
    if not chunks:
        raise SXFError("Chat Completions SSE stream contains no completion chunks")

    first = chunks[0]
    choices: dict[int, dict[str, Any]] = {}
    completion_id = ""
    for chunk in events if strict else chunks:
        identifier = chunk.get("id")
        if strict and isinstance(identifier, str) and identifier:
            if completion_id and completion_id != identifier:
                raise SXFError("Chat Completions SSE mixes completion IDs")
            completion_id = identifier
        raw_choices = chunk.get("choices", [])
        if not isinstance(raw_choices, list):
            raise SXFError("Chat Completions chunk choices must be an array")
        if strict:
            if not raw_choices and isinstance(chunk.get("usage"), Mapping):
                continue
            if chunk.get("object") != "chat.completion.chunk":
                raise SXFError("unexpected Chat Completions stream frame")
            if any(state["finish_reason"] is not None for state in choices.values()):
                raise SXFError(
                    "Chat Completions stream has content after the finish frame"
                )
        for fallback_index, raw_choice in enumerate(raw_choices):
            if not isinstance(raw_choice, Mapping):
                raise SXFError("Chat Completions chunk choice must be an object")
            index = raw_choice.get("index", fallback_index)
            if not isinstance(index, int) or index < 0:
                raise SXFError(
                    "Chat Completions chunk choice index must be non-negative"
                )
            state = choices.setdefault(
                index,
                {
                    "role": "assistant",
                    "content": [],
                    "refusal": [],
                    "reasoning_content": [],
                    "reasoning": [],
                    "reasoning_details": [],
                    "tool_calls": {},
                    "finish_reason": None,
                },
            )
            delta = raw_choice.get("delta", {})
            if not isinstance(delta, Mapping):
                raise SXFError("Chat Completions chunk delta must be an object")
            role = delta.get("role")
            if isinstance(role, str) and role:
                state["role"] = role
            content = delta.get("content")
            if isinstance(content, (str, list)):
                state["content"].append(content)
            for field in ("refusal", "reasoning_content", "reasoning"):
                value = delta.get(field)
                if isinstance(value, str):
                    state[field].append(value)
            details = delta.get("reasoning_details")
            if details is not None:
                state["reasoning_details"].extend(
                    details if isinstance(details, list) else [details]
                )
            raw_tool_calls = delta.get("tool_calls")
            if raw_tool_calls is not None:
                if not isinstance(raw_tool_calls, list):
                    raise SXFError("Chat Completions delta tool_calls must be an array")
                for call_fallback, raw_call in enumerate(raw_tool_calls):
                    if not isinstance(raw_call, Mapping):
                        raise SXFError(
                            "Chat Completions tool call delta must be an object"
                        )
                    call_index = raw_call.get("index", call_fallback)
                    if not isinstance(call_index, int) or call_index < 0:
                        raise SXFError(
                            "Chat Completions tool call index must be non-negative"
                        )
                    call = state["tool_calls"].setdefault(
                        call_index,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    for key in ("id", "type"):
                        value = raw_call.get(key)
                        if isinstance(value, str) and value:
                            call[key] = value
                    function = raw_call.get("function")
                    if isinstance(function, Mapping):
                        name = function.get("name")
                        if isinstance(name, str):
                            call["function"]["name"] += name
                        arguments = function.get("arguments")
                        if isinstance(arguments, str):
                            call["function"]["arguments"] += arguments
            finish_reason = raw_choice.get("finish_reason")
            if finish_reason is not None:
                state["finish_reason"] = finish_reason

    if strict and (
        set(choices) != {0}
        or choices[0]["finish_reason"]
        not in ("stop", "tool_calls", "length", "content_filter")
    ):
        raise SXFError(
            "Chat Completions stream requires one choice with a valid finish reason"
        )
    final_choices: list[dict[str, Any]] = []
    for index in sorted(choices):
        state = choices[index]
        message: dict[str, Any] = {
            "role": state["role"],
            "content": _chat_content(state["content"]),
        }
        for field in ("refusal", "reasoning_content", "reasoning"):
            value = "".join(state[field])
            if value:
                message[field] = value
        if state["reasoning_details"]:
            message["reasoning_details"] = _chat_reasoning_details(
                state["reasoning_details"]
            )
        tool_calls = [
            call
            for _, call in sorted(state["tool_calls"].items())
            if call.get("id") or call.get("function", {}).get("name")
        ]
        if tool_calls:
            message["tool_calls"] = tool_calls
        final_choices.append(
            {
                "index": index,
                "message": message,
                "finish_reason": state["finish_reason"],
            }
        )

    result: dict[str, Any] = {
        "id": completion_id or first.get("id", ""),
        "object": "chat.completion",
        "created": first.get("created", 0),
        "model": first.get("model", ""),
        "choices": final_choices,
    }
    for chunk in reversed(events if strict else chunks):
        usage = chunk.get("usage")
        if isinstance(usage, Mapping):
            result["usage"] = dict(usage)
            break
    return result


def normalize_response_body(
    path: str, body: Any, *, strict_streams: bool = False
) -> Any:
    """Convert captured raw response text to provider-parser input."""

    if not isinstance(body, str):
        return body
    if not _looks_like_sse(body):
        try:
            return _json_loads(body, path="response_body")
        except SXFError:
            # Let the SSE parser produce a more useful error for malformed
            # event framing; both outcomes are quarantined by the pipeline.
            return body
    endpoint = path.split("?", 1)[0].rstrip("/")
    if endpoint in {"/v1/chat/completions", "/chat/completions"}:
        return _aggregate_chat_chunks(body, strict=strict_streams)
    return parse_sse_events(body)


def adapt_sxf_envelope(capture: Mapping[str, Any]) -> dict[str, Any]:
    """Map either observed SXF envelope variant to a common capture shape."""

    if not isinstance(capture, Mapping):
        raise SXFError("SXF capture root must be an object")

    if capture.get("schema") == _RAW_SCHEMA:
        result = dict(capture)
        started = capture.get("started_at")
        completed = capture.get("completed_at")
        result["captured_at"] = (
            started
            if isinstance(started, str)
            else completed
            if isinstance(completed, str)
            else ""
        )
        capture_id = capture.get("capture_id")
        if isinstance(capture_id, str) and capture_id:
            result["request_id"] = capture_id
        identity_headers = sanitize_identity_headers(capture.get("request_headers"))
        result["request_headers"] = identity_headers
        # The provider adapters intentionally read only a small, explicit
        # request-header allowlist.  SXF's Session-Id/Thread-Id headers are
        # semantic identity, not credentials, so expose scalar values at the
        # capture boundary where every provider can apply the normal fallback
        # and conflict checks.  Multi-valued headers remain unpromoted rather
        # than guessing which identity is authoritative.
        for field in _PROMOTED_IDENTITY_FIELDS:
            value = identity_headers.get(field)
            if isinstance(value, str) and value:
                result.setdefault(field, value)
    elif isinstance(capture.get("capture_meta"), Mapping):
        meta = dict(capture["capture_meta"])
        result = {
            "path": capture.get("path", ""),
            "method": capture.get("method", "POST"),
            "model": capture.get("model", ""),
            "request_body": capture.get("request_body"),
            "response_body": capture.get("response_body"),
            "status_code": meta.get("status_code"),
            "captured_at": capture.get("created_at", ""),
            "session_id": capture.get("conversation_session_id", ""),
            "user_id": capture.get("user_id", ""),
            "request_headers": {},
        }
        agent_kind = meta.get("agent_kind")
        if isinstance(agent_kind, str) and agent_kind:
            request = result.get("request_body")
            if isinstance(request, Mapping):
                request_copy = dict(request)
                metadata = request_copy.get("metadata")
                metadata_copy = dict(metadata) if isinstance(metadata, Mapping) else {}
                metadata_copy.setdefault("harness", agent_kind)
                request_copy["metadata"] = metadata_copy
                result["request_body"] = request_copy
    else:
        raise SXFError("unrecognized SXF envelope")

    endpoint = result.get("path")
    if not isinstance(endpoint, str) or not endpoint:
        raise SXFError("SXF envelope has no API path")
    result["response_body"] = normalize_response_body(
        endpoint, result.get("response_body")
    )
    return result


__all__ = [
    "SXFError",
    "adapt_sxf_envelope",
    "normalize_response_body",
    "parse_sse_events",
    "sanitize_identity_headers",
]
