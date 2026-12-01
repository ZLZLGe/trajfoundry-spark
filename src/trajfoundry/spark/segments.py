"""Assignment of a request to an Agent's compression segment."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from hashlib import sha256

from ..canonical import canonical_json
from ..models import AuditIssue, CompactionEvidence, Snapshot

LINKAGE_FIELDS = (
    "parent_thread_id",
    "parent_turn_id",
    "forked_from_thread_id",
    "subagent_marker",
)


def agent_linkage(snapshot: Snapshot) -> tuple[str, ...]:
    return tuple(getattr(snapshot, name) for name in LINKAGE_FIELDS)


def agent_scope(thread: str, request_id: str, linkage: tuple[str, ...]) -> str:
    if thread.startswith("__isolated_subagent__:"):
        thread = f"isolated:{request_id}"
    return canonical_json([thread, *linkage]).decode()


def agent_identity(snapshot: Snapshot) -> str:
    return agent_scope(snapshot.thread_id, snapshot.request_id, agent_linkage(snapshot))


@dataclass(frozen=True, slots=True)
class Segment:
    identifier: str = ""
    previous_request_id: str = ""
    context_hash: str = ""
    unresolved: bool = False

    @classmethod
    def from_evidence(cls, evidence: CompactionEvidence) -> Segment:
        identifier = evidence.context_hash
        if identifier and evidence.window:
            identifier = sha256(
                canonical_json([identifier, evidence.window])
            ).hexdigest()
        return cls(identifier, context_hash=evidence.context_hash)


@dataclass(slots=True)
class AgentSegments:
    current: Segment = field(default_factory=Segment)
    previous_request_id: str = ""
    by_context: dict[str, dict[str, Segment]] = field(default_factory=dict)
    by_window: dict[str, Segment | None] = field(default_factory=dict)

    def assign(
        self,
        request_id: str,
        evidence: CompactionEvidence,
        *,
        previous_response: Segment | None = None,
    ) -> Segment:
        """Assign chronological requests, retaining older segments on replay."""
        context = evidence.context_hash
        if evidence.kind == "explicit_metadata":
            # A repeated boolean marker is not a unique compression payload.
            # With a window, different windows provide distinct boundaries.
            context = f"metadata:{evidence.window or context}"
        if context:
            observed = self.by_context.setdefault(context, {})
            if evidence.window:
                segment = observed.get(evidence.window)
            elif (
                previous_response is not None and previous_response in observed.values()
            ):
                segment = previous_response
            else:
                possible = set(observed.values())
                if len(possible) > 1:
                    return Segment(
                        sha256(canonical_json([context, request_id])).hexdigest(),
                        context_hash=evidence.context_hash,
                    )
                segment = next(iter(possible), None)
            if segment is None:
                # A new explicit window proves a distinct boundary even when
                # the generated summary or opaque context bytes are identical.
                identifier = Segment.from_evidence(evidence).identifier
                segment = Segment(
                    identifier, self.previous_request_id, evidence.context_hash
                )
                self.current = segment
            if evidence.window or not observed:
                observed[evidence.window] = segment
        else:
            # Independent requests can share the same session and Agent.
            window_segment = self.by_window.get(evidence.window)
            if (
                window_segment
                and previous_response
                and window_segment != previous_response
            ) or (
                evidence.window in self.by_window
                and window_segment is None
                and previous_response is None
            ):
                return Segment(unresolved=True)
            segment = window_segment or previous_response or Segment()
        if evidence.window and (segment == self.current or segment.identifier):
            existing = self.by_window.setdefault(evidence.window, segment)
            if existing != segment:
                self.by_window[evidence.window] = None
        if segment == self.current:
            self.previous_request_id = request_id
        return segment


def _replay_owner(snapshot: Snapshot) -> str:
    return snapshot.replay_evidence.owner if snapshot.replay_evidence else ""


def _known_identity(snapshot: Snapshot) -> tuple[str, str, str]:
    return _replay_owner(snapshot), snapshot.user_id, snapshot.end_user_id


def _genuine_thread(snapshot: Snapshot) -> str:
    thread = snapshot.thread_id
    if thread == snapshot.session_id or thread.startswith("__isolated_subagent__:"):
        return ""
    return thread


@dataclass(slots=True)
class _ChildLink:
    fields: tuple[str, ...] = ("", "", "", "")
    confirmed: bool = False
    conflict: bool = False

    def observe(self, snapshot: Snapshot) -> None:
        values = agent_linkage(snapshot)
        self.confirmed |= bool(
            snapshot.parent_thread_id
            and snapshot.parent_thread_id != snapshot.thread_id
            and snapshot.parent_turn_id
            and snapshot.subagent_marker
        )
        self.conflict |= any(
            a and b and a != b for a, b in zip(self.fields, values, strict=True)
        )
        self.fields = tuple(a or b for a, b in zip(self.fields, values, strict=True))


_CLAUDE_AGENT_RESULT = re.compile(
    r"^agentId: (?P<agent>[A-Za-z0-9_-]{1,128}) \([^\r\n]{0,128}"
    r"Use SendMessage with to: '(?P=agent)',[^\r\n]{0,128}"
    r"to continue this agent\.\)[ \t]*\r?$",
    re.MULTILINE,
)


def _completed_claude_agents(snapshot: Snapshot) -> Iterator[str]:
    if (
        snapshot.operation != "messages"
        or not snapshot.session_id
        or not snapshot.thread_id
    ):
        return
    calls = set()
    for message in snapshot.history:
        if message.role == "assistant":
            calls.update(
                call.id
                for call in message.tool_calls or ()
                if call.function.name == "Agent"
            )
        elif (
            message.role == "tool"
            and message.name == "Agent"
            and message.is_error is not True
            and message.tool_call_id in calls
        ):
            yield from (
                match["agent"]
                for match in _CLAUDE_AGENT_RESULT.finditer(message.content)
            )


def assign_segments(
    snapshots: Callable[[], Iterator[Snapshot]], budget
) -> Iterator[Snapshot]:
    """Assign request segments using observed identity across the complete Spark scope."""
    children: dict[tuple, _ChildLink] = {}
    claude_parents: dict[tuple, set[str]] = {}
    for snapshot in snapshots():
        if not snapshot.session_id or not snapshot.wire_complete:
            continue
        namespace = (*_known_identity(snapshot), snapshot.session_id)
        if (thread := _genuine_thread(snapshot)) and any(agent_linkage(snapshot)):
            key = (*namespace, thread)
            if key not in children:
                budget.add(
                    1024
                    + sum(len(value) * 4 for value in (*key, *agent_linkage(snapshot)))
                )
                children[key] = _ChildLink()
            children[key].observe(snapshot)
        for agent in _completed_claude_agents(snapshot):
            if agent in (snapshot.thread_id, snapshot.session_id):
                continue
            registered = claude_parents.setdefault((*namespace, agent), set())
            if snapshot.thread_id not in registered:
                budget.add(512 + (len(snapshot.thread_id) + len(agent)) * 4)
                registered.add(snapshot.thread_id)

    segments: dict[tuple, AgentSegments] = {}
    responses: dict[tuple, Segment | None] = {}
    for snapshot in snapshots():
        evidence = snapshot.replay_evidence
        namespace = (*_known_identity(snapshot), snapshot.session_id)
        thread = _genuine_thread(snapshot)
        link = (
            children.get((*namespace, thread))
            if snapshot.session_id and thread
            else None
        )
        if link is not None:
            if link.conflict:
                snapshot.issues.append(
                    AuditIssue(
                        code="conflicting_child_thread_linkage",
                        stage="aggregation",
                        path="/metadata",
                        detail="requests in the same child thread disagree on parent linkage",
                    )
                )
            elif link.confirmed:
                for field, value in zip(LINKAGE_FIELDS, link.fields, strict=True):
                    setattr(snapshot, field, value)
        if evidence and evidence.claude_agent_id and not any(agent_linkage(snapshot)):
            child = evidence.claude_agent_id
            parents = claude_parents.get((*namespace, child), set())
            if len(parents) == 1 and (not thread or thread == child):
                snapshot.thread_id = child
                snapshot.parent_thread_id = next(iter(parents))
                snapshot.subagent_marker = child

        if evidence is not None and snapshot.wire_complete:
            compaction = evidence.compaction
            segment = Segment.from_evidence(compaction)
            if snapshot.session_id or (snapshot.user_id and _genuine_thread(snapshot)):
                key = (*namespace, agent_identity(snapshot))
                previous = responses.get((*key, evidence.previous_response_id))
                if compaction.context_hash or compaction.window or previous:
                    if key not in segments:
                        budget.add(512 + sum(len(value) * 4 for value in key))
                        segments[key] = AgentSegments()
                    state = segments[key]
                    if compaction.context_hash or (
                        compaction.window and compaction.window not in state.by_window
                    ):
                        budget.add(
                            256
                            + len(compaction.context_hash)
                            + len(compaction.window) * 4
                        )
                    segment = state.assign(
                        snapshot.request_id, compaction, previous_response=previous
                    )
                if evidence.response_id and not compaction.summary_request:
                    response_key = (*key, evidence.response_id)
                    if response_key not in responses:
                        budget.add(256 + len(evidence.response_id) * 4)
                        responses[response_key] = (
                            None if segment.unresolved else segment
                        )
                    else:
                        responses[response_key] = None
            evidence.segment = segment.identifier
            evidence.unresolved_compaction = segment.unresolved
        yield snapshot
