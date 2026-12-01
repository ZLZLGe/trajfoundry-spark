"""Read explicit replay and compaction facts before normalizing the transcript."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from typing import Any

from ..canonical import canonical_json
from ..models import CaptureReplayEvidence, Snapshot
from ..pipeline import _UNUSABLE_REPLAY_IDS
from ..sources.deepinfra import _decoded_mapping, _header_scalar
from .compaction import compaction_evidence
from .prefix.projection import identity

_HEADERS = {
    "x-codex-window-id",
    "x-codex-turn-metadata",
    "x-claude-code-agent-id",
    "x-claude-code-session-id",
}


def _headers(archive: Mapping, capture: Mapping) -> dict[str, Any]:
    request = archive.get("request", archive.get("client_request"))
    headers: dict[str, Any] = {}
    for fields in (
        capture.get("request_headers"),
        archive.get("user_headers"),
        request.get("headers") if isinstance(request, Mapping) else None,
    ):
        if isinstance(fields, Mapping):
            for name, value in fields.items():
                if isinstance(name, str) and (key := name.lower()) in _HEADERS:
                    headers.setdefault(key, value)
    return headers


def _response_id(body: object, operation: str) -> str:
    if value := _decoded_mapping(body):
        return identity(value.get("id"))
    if not isinstance(body, list):
        return ""
    target, field = (
        ("response.completed", "response")
        if operation == "responses"
        else ("message_start", "message")
    )
    for frame in reversed(body) if operation == "responses" else body:
        if not isinstance(frame, Mapping):
            continue
        event = _decoded_mapping(frame.get("data", frame))
        if event and event.get("type") == target:
            value = event.get(field)
            if isinstance(value, Mapping):
                return identity(value.get("id"))
    return ""


def _archive_body_digest(archive: Mapping, source_name: str) -> str:
    if source_name == "tokenplan":
        bodies = [
            archive[side]["capture"]["body"]
            for side in ("client_request", "client_response")
        ]
    elif source_name == "deepinfra":
        bodies = [archive[side].get("body") for side in ("request", "response")]
    else:
        bodies = [archive.get("request_body"), archive.get("response_body")]
    return sha256(canonical_json(bodies)).hexdigest()


def read_replay_evidence(
    archive: Mapping, capture: Mapping, snapshot: Snapshot
) -> CaptureReplayEvidence | None:
    request = _decoded_mapping(capture.get("request_body")) or {}
    headers = _headers(archive, capture)
    compaction = compaction_evidence(request, headers, operation=snapshot.operation)
    owner = ""
    access = archive.get("access_log")
    if snapshot.source_name == "deepinfra" and isinstance(access, Mapping):
        project, key_id = (access.get(name) for name in ("project", "key_id"))
        values = [
            str(value) if type(value) in {str, int} else ""
            for value in (project, key_id)
        ]
        if any(values):
            owner = sha256(canonical_json(values)).hexdigest()
    claude_agent_id = ""
    if (
        snapshot.operation == "messages"
        and snapshot.session_id
        and identity(_header_scalar(headers.get("x-claude-code-session-id")))
        == snapshot.session_id
    ):
        identifier = identity(_header_scalar(headers.get("x-claude-code-agent-id")))
        if identifier != snapshot.session_id:
            claude_agent_id = identifier
    previous = (
        identity(request.get("previous_response_id"))
        if snapshot.operation == "responses"
        else ""
    )
    response = _response_id(capture.get("response_body"), snapshot.operation)
    if compaction == type(compaction)() and not (
        owner or claude_agent_id or previous or response
    ):
        return None
    stable_ids = all(
        identity(value)
        and value.strip().lower() not in _UNUSABLE_REPLAY_IDS
        and not value.strip().startswith(("<", "missing:", "missing-"))
        for value in (snapshot.request_id, response)
    )
    return CaptureReplayEvidence(
        response_id=response,
        previous_response_id=previous,
        owner=owner,
        claude_agent_id=claude_agent_id,
        compaction=compaction,
        archive_body_sha256=_archive_body_digest(archive, snapshot.source_name)
        if stable_ids and snapshot.wire_complete
        else "",
    )
