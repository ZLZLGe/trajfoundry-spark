"""Evidence of a request using compacted context, extracted before projection."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from hashlib import sha256
from typing import Any

from ..models import CompactionEvidence
from ..sources.deepinfra import _decoded_mapping, _header_scalar

CODEX_CONTINUATION = (
    "Another language model started to solve this problem and produced a summary of its "
    "thinking process. You also have access to the state of the tools that were used by "
    "that language model. Use this to build on the work that has already been done and "
    "avoid duplicating work. Here is the summary produced by the other language model, "
    "use the information in this summary to assist with your own analysis:"
)
CODEX_CHECKPOINT = (
    "You are performing a CONTEXT CHECKPOINT COMPACTION. "
    "Create a handoff summary for another LLM that will resume the task."
)
CLAUDE_CONTINUATION = "This session is being continued from a previous conversation that ran out of context."
_CLAUDE_SUMMARY_INTRO = (
    "The summary below covers the earlier portion of the conversation."
)
_CLAUDE_ALTERNATE_INTRO = "The conversation is summarized below:"
_CLAUDE_PREAMBLE_TAG = re.compile(
    r"<(/?)(system-reminder|tools-used-before-summary)>\s*"
)
PI_CONTINUATION = "The conversation history before this point was compacted into the following summary:"
COMPACTION_TYPES = ("compaction", "context_compaction", "compaction_summary")


def _fingerprint(value: object) -> str:
    material = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return sha256(material.encode("ascii")).hexdigest()


def structured_context_fingerprint(item: Mapping[str, Any]) -> str:
    """Match the content reused at continuation, independent of frame metadata."""
    for field in ("encrypted_content", "content", "summary"):
        value = item.get(field)
        if value:
            return _fingerprint([field, value])
    return _fingerprint(
        {
            name: value
            for name, value in item.items()
            if name not in {"type", "provider_type", "status"}
        }
    )


def _text_parts(content: object) -> Iterator[str | None]:
    """Yield text in order, with a boundary for each non-text block."""
    if isinstance(content, str):
        yield content
    elif isinstance(content, list):
        for part in content:
            if (
                isinstance(part, Mapping)
                and part.get("type") in ("input_text", "text")
                and isinstance(part.get("text"), str)
            ):
                yield part["text"]
            else:
                yield None


def _after_claude_preamble(text: str) -> str:
    offset = 0
    while opening := _CLAUDE_PREAMBLE_TAG.match(text, offset):
        if opening[1]:
            break
        tags = [opening[2]]
        for tag in _CLAUDE_PREAMBLE_TAG.finditer(text, opening.end()):
            if not tag[1]:
                tags.append(tag[2])
            elif tags[-1] != tag[2]:
                return text[offset:]
            else:
                tags.pop()
                if not tags:
                    offset = tag.end()
                    break
        else:
            break
    return text[offset:]


def _claude_context(text: str, *, allow_preamble: bool) -> str:
    body = text[len(CLAUDE_CONTINUATION) :].lstrip()
    intro = _CLAUDE_SUMMARY_INTRO
    if allow_preamble and body.startswith(_CLAUDE_ALTERNATE_INTRO):
        intro = _CLAUDE_ALTERNATE_INTRO
    body = body.removeprefix(intro).lstrip()
    summary = _after_claude_preamble(body) if allow_preamble else body
    if (
        summary.startswith("Summary:") and summary.removeprefix("Summary:").strip()
    ) or (
        summary.startswith("<summary>")
        and (end := summary.find("</summary>")) > len("<summary>")
        and summary[len("<summary>") : end].strip()
    ):
        # Keep the legacy hash for a summary that already used the standard form.
        prefix = text[: len(text) - len(body)]
        return prefix.replace(_CLAUDE_ALTERNATE_INTRO, _CLAUDE_SUMMARY_INTRO) + summary
    return ""


def _continuation(
    text: str,
    *,
    first_user: bool,
    claude_opening: bool,
    claude_message_opening: bool = False,
) -> tuple[str, str] | None:
    text = text.strip()
    if text.startswith(CODEX_CONTINUATION) and text[len(CODEX_CONTINUATION) :].strip():
        return "codex", text
    if text.startswith(CLAUDE_CONTINUATION):
        # Some captures retain earlier user messages before the full summary.
        standard_intro = text[len(CLAUDE_CONTINUATION) :].lstrip()
        if (
            first_user
            or claude_opening
            or (
                claude_message_opening
                and standard_intro.startswith(_CLAUDE_SUMMARY_INTRO)
            )
        ) and (context := _claude_context(text, allow_preamble=claude_opening)):
            return "claude_code", context
    if text.startswith(PI_CONTINUATION):
        body = text[len(PI_CONTINUATION) :].strip()
        if (
            body.startswith("<summary>")
            and body.endswith("</summary>")
            and body[9:-10].strip()
        ):
            return "pi", text
    return None


def _window(headers: Mapping[str, Any], metadata: Mapping[str, Any]) -> str:
    value = headers.get("x-codex-window-id", metadata.get("x-codex-window-id"))
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, str) and value.strip():
        return value
    number = metadata.get("window_number")
    return str(number) if type(number) is int and number >= 0 else ""


def compaction_evidence(
    request: Mapping[str, Any],
    headers: Mapping[str, Any],
    *,
    operation: str,
) -> CompactionEvidence:
    metadata = _decoded_mapping(request.get("metadata")) or {}
    client = _decoded_mapping(request.get("client_metadata")) or {}
    turn_metadata = (
        _decoded_mapping(client.get("x-codex-turn-metadata"))
        or _decoded_mapping(metadata.get("x-codex-turn-metadata"))
        or _decoded_mapping(_header_scalar(headers.get("x-codex-turn-metadata")))
        or {}
    )
    window = _window(headers, {**metadata, **client, **turn_metadata})
    if turn_metadata.get("request_kind") == "compaction":
        return CompactionEvidence(window=window, summary_request=True)

    history = request.get("input" if operation == "responses" else "messages")
    found: tuple[str, object] | None = None
    first_user = True
    claude_opening = True
    initial_user_history = True
    last_user_text = ""
    if isinstance(history, list):
        for message in history:
            if not isinstance(message, Mapping):
                claude_opening = initial_user_history = False
                continue
            if operation == "responses" and message.get("type") in COMPACTION_TYPES:
                found = "responses_compaction", message
            content = message.get("content")
            if operation == "messages" and isinstance(content, list):
                for part in content:
                    if isinstance(part, Mapping) and part.get("type") == "compaction":
                        found = "anthropic_compaction", part
            role = message.get("role")
            if role != "user":
                if role not in ("system", "developer"):
                    claude_opening = initial_user_history = False
                continue
            claude_message_opening = initial_user_history
            texts = []
            for part in _text_parts(content):
                if part is None:
                    claude_opening = initial_user_history = claude_message_opening = (
                        False
                    )
                    continue
                texts.append(part)
                if continuation := _continuation(
                    part,
                    first_user=first_user,
                    claude_opening=claude_opening,
                    claude_message_opening=claude_message_opening,
                ):
                    found = continuation
                if claude_opening or claude_message_opening:
                    text = part.strip()
                    preamble = bool(text) and not _after_claude_preamble(text)
                    claude_opening &= preamble
                    claude_message_opening &= preamble
            last_user_text = "\n".join(texts).strip()
            if not texts:
                claude_opening = initial_user_history = False
            first_user = False
    elif isinstance(history, str):
        found = _continuation(history, first_user=True, claude_opening=True)
    if last_user_text.startswith(CODEX_CHECKPOINT) and "Include:" in last_user_text:
        return CompactionEvidence(window=window, summary_request=True)

    explicit = metadata.get("compaction")
    confirmation = _decoded_mapping(explicit) or {}
    if found is None and (explicit is True or confirmation.get("confirmed") is True):
        found = "explicit_metadata", explicit
    if found is None:
        return CompactionEvidence(window=window)
    kind, value = found
    context_hash = (
        structured_context_fingerprint(value)
        if kind in {"responses_compaction", "anthropic_compaction"}
        else _fingerprint(value)
    )
    return CompactionEvidence(kind, context_hash, window)
