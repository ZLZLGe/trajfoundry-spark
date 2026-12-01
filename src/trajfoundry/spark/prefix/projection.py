"""Comparison-only projections. Never use a projection as an output trajectory."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ...canonical import canonical_json as canonical

PREFIX_RULES = (
    "billing_cch",
    "assistant_trailing_space",
    "tool_id_alpha",
    "empty_assistant",
    "claude_preamble_cch",
)


def digest(value: bytes) -> bytes:
    return hashlib.sha256(value).digest()


@dataclass(frozen=True)
class Policy:
    rules: tuple[str, ...] = PREFIX_RULES
    anonymous_min_messages: int | None = None
    anonymous_min_chars: int | None = None
    extra_information: str = "tools_only"

    def __post_init__(self):
        if set(self.rules).difference(PREFIX_RULES):
            raise ValueError("Unknown prefix comparison rule")
        if self.extra_information not in {
            "messages_only",
            "tools_only",
            "preserve_all",
        }:
            raise ValueError("Unknown extra-information policy")

    @property
    def legacy_anonymous_limits(self) -> tuple[int, int] | None:
        # Old receipts stored numeric limits and implicitly required a tool result.
        if self.anonymous_min_messages is None and self.anonymous_min_chars is None:
            return None
        return (
            6 if self.anonymous_min_messages is None else self.anonymous_min_messages,
            1024 if self.anonymous_min_chars is None else self.anonymous_min_chars,
        )


@dataclass(frozen=True)
class Projection:
    scope: bytes
    tokens: tuple[bytes, ...]
    vector: bytes
    guard: bytes
    assets: dict[str, tuple[bytes, ...]]
    changes: tuple[str, ...]
    mergeable: bool
    isolation_reason: str
    message_positions: tuple[int, ...] = ()
    reasoning: tuple[tuple[str, str, str], ...] = ()
    history_length: int | None = None
    response_id: str = ""
    previous_response_id: str = ""
    build_chunk: str = ""
    verified_at: str = ""


DERIVED = {
    "total_rounds",
    "total_tool_calls",
    "total_tokens",
    "reasoning_total_tokens",
    "tool_counts",
    "completeness",
    "completeness_tag",
    "tool_defs_tag",
    "missing_tool_defs",
    "tool_call_tag",
    "tool_call_check",
    "normalization_audit",
    "termination",
}
PROVENANCE = {"source", "metadata"}
ASSETS = {"tools", "multimodal_file_mapping", "server_tool_calls", "agent_messages"}
METADATA_PROVENANCE = {
    "source_file",
    "source_name",
    "source_type",
    "specific_source",
    "line_no",
    "created_at",
    "model",
    "user_id",
    "end_user_id",
    "session_id",
    "sessionless_chunk_id",
    "sub_session_id",
}
SENTINELS = {"", "no_session_id", "no_user_id", "null", "none", "unknown"}
BILLING_CCH = re.compile(
    r"\A(x-anthropic-billing-header:[^\n]*?\bcch=)[0-9a-fA-F]+(?=;)"
)
CLAUDE_PREAMBLE = "You are Claude Code, Anthropic's official CLI for Claude."
PREAMBLE_BILLING_LINE = re.compile(
    r"x-anthropic-billing-header: cc_version=[0-9][A-Za-z0-9._+-]*; "
    r"cc_entrypoint=[A-Za-z0-9_-]+; cch=[0-9a-fA-F]+;[ \t\r]*"
)


def normalize_header(text: str, policy: Policy, changes: set[str]) -> str:
    if "billing_cch" in policy.rules:
        normalized = BILLING_CCH.sub(r"\g<1><volatile-cch>", text)
        if normalized != text:
            changes.add("billing_cch")
        text = normalized
    if "claude_preamble_cch" in policy.rules and text.startswith(CLAUDE_PREAMBLE):
        preamble, separator, tail = text.partition("\n\n")
        first_line = tail.partition("\n")[0]
        if (
            separator
            and "```" not in preamble
            and "~~~" not in preamble
            and "x-anthropic-billing-header:" not in preamble
            and PREAMBLE_BILLING_LINE.fullmatch(first_line)
        ):
            normalized = BILLING_CCH.sub(r"\g<1><volatile-cch>", tail)
            if normalized != tail:
                changes.add("claude_preamble_cch")
            text = preamble + separator + normalized
    return text


def identity(value: Any) -> str:
    if not isinstance(value, str) or value.strip().lower() in SENTINELS:
        return ""
    if value.startswith("<") and value.endswith(">"):
        return ""
    return value


def project(
    node: dict[str, Any],
    dataset: str,
    date: str,
    policy: Policy,
    *,
    track_positions: bool = False,
    history_length: int | None = None,
    response_id: str = "",
    previous_response_id: str = "",
    replay_protocol: str = "",
) -> Projection:
    if not isinstance(node, dict) or not isinstance(node.get("messages"), list):
        raise TypeError("Expected a normalized object with a messages array")
    md = node.get("metadata") or {}
    if not isinstance(md, dict):
        raise TypeError("metadata must be an object")
    session, user, end_user = (
        identity(md.get(k)) for k in ("session_id", "user_id", "end_user_id")
    )
    scope = [dataset, node.get("model", ""), node.get("harness", ""), user, end_user]
    scope += ["session", session] if session else ["sessionless", date]
    tokens = []
    positions = []
    reasoning = []
    history_tokens = 0
    verified = "is_post_compaction" in node
    if verified:
        scope.extend(("verified_replay", replay_protocol))
        audit = node.get("normalization_audit") or {}
        scope.extend(
            sorted(
                [issue["code"], issue["detail"]]
                for issue in audit.get("issues", ())
                if issue.get("stage") == "aggregation"
                and issue.get("code")
                in {
                    "compaction_segment",
                    "aggregation_scope",
                }
            )
        )
    changes: set[str] = set()
    roles: Counter[str] = Counter()
    isolation = ""
    bindings: dict[str, tuple[int, str]] = {}
    call_position = 0
    seen_visible_assistant = False
    for index, message in enumerate(node["messages"]):
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise TypeError("Expected normalized messages with string content")
        role = message.get("role")
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            raise ValueError("Unsupported normalized message role")
        roles[role] += 1
        # Same baseline as the archive normalizer: response reasoning envelopes
        # are not stable across replay. All other message fields are compared.
        value = {
            k: v
            for k, v in message.items()
            if k not in {"reasoning_content", "reasoning_details", "reasoning"}
        }
        if role in {"system", "developer"}:
            value["content"] = normalize_header(value["content"], policy, changes)
        if role == "assistant" and "assistant_trailing_space" in policy.rules:
            trimmed = value["content"].rstrip(" \t\r\n")
            if trimmed != value["content"]:
                changes.add("assistant_trailing_space")
            value["content"] = trimmed
        if role == "assistant" and not value.get("tool_calls"):
            value.pop("tool_calls", None)
        if role == "assistant":
            if value["content"] or value.get("tool_calls"):
                seen_visible_assistant = True
            elif (
                "empty_assistant" in policy.rules
                and seen_visible_assistant
                and set(message)
                <= {
                    "role",
                    "content",
                    "tool_calls",
                    "reasoning_content",
                    "reasoning_details",
                    "reasoning",
                }
                and not any(
                    message.get(k)
                    for k in ("reasoning_content", "reasoning_details", "reasoning")
                )
            ):
                # Replay may omit an entirely empty assistant envelope. Keep
                # leading empty responses, reasoning-only turns, media and
                # unknown extensions. Only the comparison sequence changes.
                changes.add("empty_assistant")
                continue
        if "tool_id_alpha" in policy.rules:
            if role == "assistant" and value.get("tool_calls"):
                calls = []
                for call in value["tool_calls"]:
                    identifier = call.get("id")
                    if (
                        not isinstance(identifier, str)
                        or not identifier
                        or identifier in bindings
                    ):
                        isolation = "ambiguous_tool_binding"
                    else:
                        bindings[identifier] = (
                            call_position,
                            call.get("function", {}).get("name", ""),
                        )
                    calls.append(dict(call, id=["call-position", call_position]))
                    call_position += 1
                value["tool_calls"] = calls
                changes.add("tool_id_alpha")
            elif role == "tool":
                identifier = value.get("tool_call_id")
                if identifier not in bindings:
                    isolation = "unresolved_tool_binding"
                else:
                    position, name = bindings[identifier]
                    if value.get("name", "") != name:
                        isolation = "tool_name_binding_mismatch"
                    value["tool_call_id"] = ["call-position", position]
                    changes.add("tool_id_alpha")
        tokens.append(canonical(value))
        if history_length is not None and index < history_length:
            history_tokens += 1
        if verified:
            reasoning.append(reasoning_fingerprints(message))
        if track_positions:
            positions.append(index)
    if not roles["user"] or not roles["assistant"]:
        isolation = "no_user_assistant_exchange"
    limits = policy.legacy_anonymous_limits
    if limits is not None and not (session or user or end_user):
        min_messages, min_chars = limits
        if (
            not roles["tool"]
            or len(node["messages"]) < min_messages
            or sum(
                len(m["content"])
                for m in node["messages"]
                if m["role"] in {"user", "assistant", "tool"}
            )
            < min_chars
        ):
            isolation = "anonymous_insufficient_history"
    audit = node.get("normalization_audit") or {}
    for issue in audit.get("issues", []):
        if issue.get("code") in {
            "metadata_session_id_masked",
            "metadata_user_id_masked",
        }:
            isolation = "redacted_identity"
    build_chunk = ""
    verified_at = ""
    if verified and history_length is not None:
        from ..byte_plan import record_order_key

        build_chunk = identity(md.get("sessionless_chunk_id"))
        verified_at = record_order_key(md.get("created_at", ""), "", "")[1]
        # A whole session and each byte chunk already ran the raw replay check.
        # Publication can bridge separate chunks with recorded chronology.
        if (
            session
            or not (user or end_user)
            or not build_chunk
            or not verified_at
            or history_tokens >= len(tokens)
        ):
            isolation = "no_cross_chunk_replay"
    guard = {}
    if verified:
        guard = {
            "instructions": node.get("instructions", ""),
            "compaction_items": node.get("compaction_items", []),
            "sub_agent_trajectory": node.get("sub_agent_trajectory", {}),
            "sub_agent_relay_mounts": node.get("sub_agent_relay_mounts", {}),
        }
    if policy.extra_information == "preserve_all":
        guard = {
            k: v
            for k, v in node.items()
            if k not in DERIVED | PROVENANCE | ASSETS | {"messages"}
        }
        if isinstance(guard.get("instructions"), str):
            guard["instructions"] = normalize_header(
                guard["instructions"], policy, changes
            )
        guard["metadata_extra"] = {
            k: v for k, v in md.items() if k not in METADATA_PROVENANCE
        }
        guard["is_subagent"] = bool((node.get("completeness") or {}).get("is_subagent"))
    assets = {}
    fields = (
        ASSETS
        if verified or policy.extra_information == "preserve_all"
        else {"tools"}
        if policy.extra_information == "tools_only"
        else set()
    )
    for field in fields:
        items = node.get(field) or []
        if not isinstance(items, list):
            raise TypeError(f"{field} must be an array")
        assets[field] = tuple(canonical(item) for item in items)
    return Projection(
        canonical(scope),
        tuple(tokens),
        b"".join(digest(t) for t in tokens),
        canonical(guard),
        assets,
        tuple(sorted(changes)),
        not isolation,
        isolation,
        tuple(positions),
        tuple(reasoning),
        history_tokens if history_length is not None else None,
        response_id,
        previous_response_id,
        build_chunk,
        verified_at,
    )


def reasoning_fingerprints(message: dict[str, Any]) -> tuple[str, str, str]:
    fields = tuple(
        digest(canonical(value)).hex() if value else ""
        for value in (
            message.get("reasoning_content"),
            message.get("reasoning"),
            message.get("reasoning_details"),
        )
    )
    return fields


def covers(short: Projection, long: Projection) -> bool:
    """Require exact projected prefix bytes and the selected auxiliary checks."""
    if not short.mergeable or not long.mergeable or short.scope != long.scope:
        return False
    if (
        not short.tokens
        or len(short.tokens) > len(long.tokens)
        or short.guard != long.guard
    ):
        return False
    if short.tokens != long.tokens[: len(short.tokens)]:
        return False
    if long.history_length is not None and (
        len(short.tokens) > long.history_length
        or not short.build_chunk
        or short.build_chunk == long.build_chunk
        or not short.verified_at < long.verified_at
        or (
            long.previous_response_id and short.response_id != long.previous_response_id
        )
    ):
        return False
    if (
        short.reasoning
        and long.reasoning
        and any(
            any(
                before and before != after
                for before, after in zip(first, later, strict=True)
            )
            for first, later in zip(short.reasoning, long.reasoning)
        )
    ):
        return False
    return all(
        not (Counter(values) - Counter(long.assets[field]))
        for field, values in short.assets.items()
    )
