"""Verify raw response replays before sharing Spark lineage."""

from __future__ import annotations

import pickle
import tempfile
from bisect import bisect_left
from contextlib import closing
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from ..canonical import canonical_json, trajectory_id
from ..models import (
    AuditIssue,
    Message,
    ParentTrajectoryReference,
    Severity,
    Snapshot,
    TrajectoryNode,
)
from ..pipeline import _eligible, _replay_tool_call_ids
from ..quality import _is_derived_audit_issue, enrich_trajectory
from ..streaming import message_prefix_token
from ..tool_names import is_spawn_tool_name
from .bounded import _STABLE, BoundedBuildLimits, _Budget, _DiskScope, _Progress
from .build import BuiltTrajectory
from .byte_plan import record_order_key
from .output import parent_spawn_exists
from .prefix.projection import Policy, identity, project
from .segments import agent_identity, assign_segments

_POLICY = Policy(extra_information="messages_only")


@dataclass(frozen=True, slots=True)
class _View:
    scope: bytes
    tokens: tuple[bytes, ...]
    positions: tuple[int, ...]
    history_count: int
    cleaned: bool


@dataclass(frozen=True, slots=True)
class _Reasoning:
    text: bytes = b""
    item_ids: frozenset[bytes] = frozenset()
    blocks: bytes = b""
    original_text: bool = False
    block_call_ids: tuple[str, ...] = ()


def _reasoning(message: Message, *, original: bool, provider: str) -> _Reasoning:
    text = message.reasoning_content or ""
    items = message.reasoning_details or [message.reasoning]
    ids = frozenset(
        sha256(value.encode()).digest()
        for item in items
        if isinstance(item, dict)
        and item.get("type") == "reasoning"
        and (value := identity(item.get("id")))
    )
    has_blocks = bool(message.reasoning_details or message.reasoning)
    return _Reasoning(
        sha256(text.encode()).digest() if text.strip() else b"",
        ids,
        sha256(canonical_json([message.reasoning, message.reasoning_details])).digest()
        if has_blocks
        else b"",
        original and bool(text.strip()),
        _replay_tool_call_ids(message)
        if original
        and provider == "anthropic"
        and message.reasoning_details
        and not message.reasoning
        else (),
    )


def _spawn_ids(message: Message) -> tuple[str, ...]:
    return tuple(
        call.id
        for call in message.tool_calls or ()
        if is_spawn_tool_name(call.function.name)
    )


@dataclass(slots=True)
class _Match:
    path: str
    # Prefer stable item/call IDs, then matching reasoning text.
    confidence: tuple[bool, bool]
    alignment: dict[int, int] | None
    inherited: dict[int, _Reasoning]


def _verify(
    earlier: Snapshot,
    earlier_view: _View,
    current: Snapshot,
    view: _View,
    original: dict[int, _Reasoning],
    replayed: dict[int, _Reasoning],
) -> _Match | None:
    count = len(earlier_view.tokens)
    if (
        not 0 < count <= view.history_count
        or earlier_view.scope != view.scope
        or earlier_view.tokens != view.tokens[:count]
    ):
        return None

    stable_id_match = reasoning_match = False
    earlier_messages = [*earlier.history, *earlier.response]
    positions = view.positions[:count]
    inherited: dict[int, _Reasoning] = {}
    alignment = None if earlier_view.positions == positions else {}
    has_identity = bool(current.session_id or current.user_id or current.end_user_id)
    for left, right in zip(earlier_view.positions, positions, strict=True):
        message = earlier_messages[left]
        if message.role != "assistant":
            continue
        replay = current.history[right]
        if _spawn_ids(message) != _spawn_ids(replay):
            return None
        if alignment is not None:
            alignment[left] = right
        own_reply = left >= len(earlier.history)
        before = original.get(left, _Reasoning())
        after = replayed.get(right, _Reasoning())
        replay_calls = _replay_tool_call_ids(replay)
        same_calls = bool(
            replay_calls and replay_calls == _replay_tool_call_ids(message)
        )
        same_item = bool(before.item_ids & after.item_ids)
        if (
            before.text
            and before.text != after.text
            and (after.text or not (before.original_text and has_identity))
        ):
            return None
        if (
            before.blocks
            and before.blocks != after.blocks
            and (
                after.blocks
                or not (replay_calls and before.block_call_ids == replay_calls)
            )
        ):
            return None
        if own_reply and before.text and before.text == after.text:
            reasoning_match = True
        if own_reply and (same_item or same_calls):
            stable_id_match = True
        if before.text or before.blocks:
            inherited[right] = _Reasoning(
                before.text or after.text,
                before.item_ids or after.item_ids,
                before.blocks or after.blocks,
                before.original_text,
                before.block_call_ids,
            )
    return _Match(
        earlier.source_path, (stable_id_match, reasoning_match), alignment, inherited
    )


class VerifiedReplayScope(_DiskScope):
    """Disk-backed continuation links between individual admitted captures."""

    preserve_thinking_blocks = True

    def __init__(self, database, limits, *, day: str, in_memory: bool):
        super().__init__(database, limits, in_memory=in_memory)
        self.day = day
        self.db.executescript("""
            CREATE TABLE replay_order(path TEXT PRIMARY KEY, sort_time TEXT NOT NULL);
            CREATE TABLE aliases(
                path TEXT PRIMARY KEY, original TEXT NOT NULL,
                captured_at TEXT NOT NULL, source_sha256 TEXT NOT NULL
            );
            CREATE INDEX aliases_original ON aliases(original);
            CREATE TABLE replay_parents(
                child TEXT PRIMARY KEY, parent TEXT NOT NULL, alignment BLOB
            );
            CREATE INDEX replay_parents_parent ON replay_parents(parent);
            CREATE TABLE replay_endpoints(
                scope BLOB, depth INTEGER, digest BLOB, source_path TEXT,
                PRIMARY KEY(scope,depth,digest,source_path)
            ) WITHOUT ROWID;
            CREATE TABLE replay_depths(
                scope BLOB, depth INTEGER, PRIMARY KEY(scope,depth)
            ) WITHOUT ROWID;
            CREATE TABLE replay_evidence(
                source_path TEXT PRIMARY KEY, response_id TEXT, reasoning BLOB
            );
            CREATE TABLE continued_children(
                child INTEGER PRIMARY KEY, parent INTEGER NOT NULL, spawn_call_id TEXT NOT NULL
            );
            CREATE TABLE output_roots(
                idx INTEGER PRIMARY KEY, identifier TEXT NOT NULL, history_length INTEGER NOT NULL,
                response_id TEXT NOT NULL, previous_response_id TEXT NOT NULL,
                replay_protocol TEXT NOT NULL
            );
            CREATE INDEX output_root_id ON output_roots(identifier);
            CREATE TABLE parent_references(child_id TEXT PRIMARY KEY, root_id TEXT NOT NULL, reference BLOB);
            CREATE INDEX referenced_root ON parent_references(root_id);
        """)

    def _context_key(self, snapshot: Snapshot) -> tuple[str, ...]:
        evidence = snapshot.replay_evidence
        return (
            snapshot.source_name,
            snapshot.user_id,
            snapshot.end_user_id,
            evidence.owner if evidence else "",
            evidence.segment if evidence else "",
            snapshot.source_path if evidence and evidence.unresolved_compaction else "",
            agent_identity(snapshot) if snapshot.session_id else "",
        )

    def _compatibility_key(self, snapshot: Snapshot):
        scope, opaque_context = super()._compatibility_key(snapshot)
        identified = snapshot.replay_evidence and snapshot.replay_evidence.segment
        return (
            scope,
            self._context_key(snapshot),
            b"" if identified else opaque_context,
            snapshot.model,
            snapshot.harness,
            snapshot.instructions,
            snapshot.provider,
            snapshot.operation,
        )

    def _view(self, snapshot: Snapshot, *, cleaned: bool) -> _View | None:
        if any(
            issue.code in {"metadata_session_id_masked", "metadata_user_id_masked"}
            for issue in snapshot.issues
        ):
            return None
        messages = [*snapshot.history, *snapshot.response]
        scope = pickle.dumps(self._compatibility_key(snapshot), protocol=5)
        if not cleaned:
            return _View(
                b"raw" + scope,
                tuple(message_prefix_token(message) for message in messages),
                tuple(range(len(messages))),
                len(snapshot.history),
                cleaned=False,
            )
        projected = project(
            {
                "messages": [
                    message.model_dump(mode="json", exclude_none=True)
                    for message in messages
                ],
            },
            "",
            self.day,
            _POLICY,
            track_positions=True,
        )
        if not projected.mergeable:
            return None
        return _View(
            b"cleaned" + scope,
            projected.tokens,
            projected.message_positions,
            bisect_left(projected.message_positions, len(snapshot.history)),
            cleaned=True,
        )

    def _prefixes(self, view: _View):
        scope = sha256(view.scope).digest()
        depths = {
            depth
            for (depth,) in self.db.execute(
                "SELECT depth FROM replay_depths WHERE scope=? AND depth<=?",
                (scope, view.history_count),
            )
        }
        digest = sha256()
        matches = []
        for depth, token in enumerate(view.tokens, 1):
            digest.update(len(token).to_bytes(8, "big"))
            digest.update(token)
            if depth in depths:
                matches.append(
                    (view.positions[depth - 1], view, scope, depth, digest.digest())
                )
        return matches, (scope, len(view.tokens), digest.digest())

    def _find_parent(
        self, reference: str, snapshot: Snapshot, prefixes, reasoning
    ) -> _Match | None:
        for _, positions in groupby(
            sorted(prefixes, key=itemgetter(0), reverse=True), key=itemgetter(0)
        ):
            best = None
            ambiguous = False
            for _, view, scope, depth, digest in positions:
                for path, evidence in self.db.execute(
                    "SELECT source_path,reasoning "
                    "FROM replay_endpoints JOIN replay_evidence USING(source_path) "
                    "WHERE scope=? AND depth=? AND digest=? AND (?='' OR response_id=?)",
                    (scope, depth, digest, reference, reference),
                ):
                    earlier = self.snapshot(
                        path,
                        _Budget(self.limits.max_snapshot_bytes + 512, "prefix witness"),
                    )
                    earlier_view = self._view(earlier, cleaned=view.cleaned)
                    if earlier_view is None:
                        continue
                    match = _verify(
                        earlier,
                        earlier_view,
                        snapshot,
                        view,
                        pickle.loads(self.decompressor.decompress(evidence)),
                        reasoning,
                    )
                    if match is None:
                        continue
                    if best is None or match.confidence > best.confidence:
                        best, ambiguous = match, False
                    elif match.confidence == best.confidence:
                        if match.path != best.path:
                            ambiguous = True
                        elif match.alignment is None:
                            best = match
            if best is not None and not ambiguous:
                return best
        return None

    def index(self) -> None:
        progress = _Progress("verified-prefix")
        records = self.db.execute(
            "SELECT source_path FROM captures JOIN replay_order ON captures.source_path=replay_order.path "
            "WHERE eligible=1 ORDER BY replay_order.sort_time," + _STABLE
        )
        for count, (path,) in enumerate(records, 1):
            snapshot = self.snapshot(
                path, _Budget(self.limits.max_snapshot_bytes + 512, "prefix capture")
            )
            reasoning = {
                index: evidence
                for index, message in enumerate((*snapshot.history, *snapshot.response))
                if message.role == "assistant"
                and (
                    (
                        evidence := _reasoning(
                            message,
                            original=index >= len(snapshot.history),
                            provider=snapshot.provider,
                        )
                    ).text
                    or evidence.blocks
                )
            }
            prefixes, endpoints = [], []
            for cleaned in (False, True):
                view = self._view(snapshot, cleaned=cleaned)
                if view is not None and len(view.tokens) > view.history_count:
                    probes, endpoint = self._prefixes(view)
                    prefixes.extend(probes)
                    endpoints.append(endpoint)
            evidence = snapshot.replay_evidence
            reference = evidence.previous_response_id if evidence else ""
            match = self._find_parent(reference, snapshot, prefixes, reasoning)
            if match is not None:
                self.db.execute(
                    "INSERT INTO replay_parents VALUES(?,?,?)",
                    (
                        path,
                        match.path,
                        pickle.dumps(match.alignment)
                        if match.alignment is not None
                        else None,
                    ),
                )
                # A later replay may omit reasoning that was present in an
                # earlier source. Keep that evidence while verifying descendants.
                reasoning.update(match.inherited)
            self.db.execute(
                "INSERT INTO replay_evidence VALUES(?,?,?)",
                (
                    path,
                    evidence.response_id if evidence else "",
                    self.compressor.compress(pickle.dumps(reasoning)),
                ),
            )
            self.db.executemany(
                "INSERT OR IGNORE INTO replay_depths VALUES(?,?)",
                ((scope, depth) for scope, depth, _ in endpoints),
            )
            self.db.executemany(
                "INSERT INTO replay_endpoints VALUES(?,?,?,?)",
                ((*endpoint, path) for endpoint in endpoints),
            )
            if count % 1000 == 0:
                self.db.commit()
            progress.tick(count)
        self.db.commit()

    def _contribution_ctes(self) -> str:
        return (
            "paths(path) AS (SELECT path FROM members UNION "
            "SELECT parent FROM paths JOIN replay_parents ON child=path) "
        )

    def _leaf_contributors(self, leaf, budget, *, flat_key=None):
        path = leaf.source_path
        positions = None
        while True:
            snapshot, replies = self._contributor(path, budget)
            if positions is not None:
                replies = [
                    replace(reply, position=positions[reply.position])
                    for reply in replies
                    if reply.position in positions
                ]
            yield snapshot, replies
            edge = self.db.execute(
                "SELECT parent,alignment FROM replay_parents WHERE child=?", (path,)
            ).fetchone()
            if edge is None:
                break
            path, alignment = edge
            if alignment is not None:
                budget.add(len(alignment) * 4)
                step = pickle.loads(alignment)
                positions = (
                    step
                    if positions is None
                    else {
                        earlier: positions[later]
                        for earlier, later in step.items()
                        if later in positions
                    }
                )

    def _leaf_sources(self):
        return self.db.execute(
            "SELECT source_path FROM captures WHERE eligible=1 "
            "AND NOT EXISTS (SELECT 1 FROM replay_parents WHERE parent=captures.source_path) "
            f"ORDER BY {_STABLE}"
        )

    def _flat_key(self, leaf, candidate):
        # Keep independently generated leaves through Agent routing. The
        # publication identity separately guards equal-content generations.
        return leaf.source_path

    def _prepare_node(self, node, leaf):
        context = self._context_key(leaf)
        evidence = leaf.replay_evidence
        segment = evidence.segment if evidence else ""
        node.is_post_compaction = bool(segment)
        scope = (
            evidence.owner if evidence else "",
            agent_identity(leaf)
            if leaf.session_id and leaf.thread_id != leaf.session_id
            else "",
        )
        if evidence and evidence.unresolved_compaction:
            scope = (*scope, leaf.source_path)
        if any(scope):
            self._add_identity_issue(
                node, "aggregation_scope", (leaf.source_name, scope)
            )
        if segment:
            self._add_identity_issue(
                node,
                "compaction_segment",
                (self.day, context, leaf.session_id, leaf.thread_id),
            )
        return node

    @staticmethod
    def _add_identity_issue(node, code, identity_fields):
        fingerprint = sha256(canonical_json(identity_fields)).hexdigest()
        issues = node.normalization_audit.issues
        position = next(
            (i for i, issue in enumerate(issues) if _is_derived_audit_issue(issue)),
            len(issues),
        )
        issues.insert(
            position,
            AuditIssue(
                code=code,
                stage="aggregation",
                severity=Severity.WARNING,
                path="/metadata",
                detail=fingerprint,
            ),
        )

    def _parent_has_source(self, leaf, event):
        # The spawn belongs to the segment whose verified lineage contains the
        # original launch. A later replay of that call is insufficient evidence.
        matches = sum(
            call_id == event.spawn_call_id
            for message in (*leaf.history, *leaf.response)
            for call_id in _spawn_ids(message)
        )
        if matches != 1:
            return False
        sources = set(event.source_paths or (event.source_path,))
        (key,) = self.db.execute(
            "SELECT flat_key FROM flats WHERE source_path=?", (leaf.source_path,)
        ).fetchone()
        return any(path in sources for (path,) in self.paths(flat_key=key))

    def plan(self) -> None:
        def owner(snapshot):
            facts = snapshot.replay_evidence
            return (
                snapshot.source_name,
                snapshot.user_id,
                snapshot.end_user_id,
                facts.owner if facts else "",
            )

        def child_segment(snapshot):
            facts = snapshot.replay_evidence
            return facts.segment if facts else ""

        super().plan(
            routing_namespace=owner,
            child_context=child_segment,
            parent_match=self._parent_has_source,
        )
        budget = _Budget(self.limits.max_routing_bytes, "linked child segments")
        for child, parent, call_id, child_path in self.db.execute(
            "SELECT child,parent,call_id,c.source_path FROM edges "
            "JOIN plan c ON c.idx=child ORDER BY child"
        ):
            facts = self.snapshot(
                child_path,
                budget=_Budget(self.limits.max_snapshot_bytes + 512, "child segment"),
                metadata=True,
            ).replay_evidence
            if facts is not None and facts.segment:
                budget.add(384 + len(call_id) * 4)
                self.db.execute(
                    "INSERT INTO continued_children VALUES(?,?,?)",
                    (child, parent, call_id),
                )
        self.db.execute(
            "DELETE FROM edges WHERE child IN (SELECT child FROM continued_children)"
        )
        self.db.execute(
            "UPDATE plan SET root_order=idx WHERE idx IN (SELECT child FROM continued_children)"
        )
        self.db.commit()

    def _prepare_root(self, index, node, orphan):
        linked = bool(
            self.db.execute(
                "SELECT 1 FROM continued_children WHERE child=?", (index,)
            ).fetchone()
        )
        if linked:
            node.completeness_tag = "linked_subagent_segment"
        return enrich_trajectory(node, top_level=True, is_subagent=linked or orphan)

    def _output_identity(self, index, node, representative):
        identifier = trajectory_id(node)
        if self.db.execute(
            "SELECT 1 FROM output_roots WHERE identifier=?", (identifier,)
        ).fetchone():
            self._add_identity_issue(
                node,
                "independent_generation",
                (
                    self.day,
                    representative.request_id,
                    representative.captured_at,
                    representative.source_sha256,
                ),
            )
            identifier = trajectory_id(node)
            if self.db.execute(
                "SELECT 1 FROM output_roots WHERE identifier=?", (identifier,)
            ).fetchone():
                self._add_identity_issue(
                    node, "independent_generation", (representative.source_path,)
                )
                identifier = trajectory_id(node)
        facts = representative.replay_evidence
        self.db.execute(
            "INSERT INTO output_roots VALUES(?,?,?,?,?,?)",
            (
                index,
                identifier,
                max(0, len(node.messages) - len(representative.response)),
                facts.response_id if facts else "",
                facts.previous_response_id if facts else "",
                f"{representative.source_name}:{representative.provider}:{representative.operation}",
            ),
        )
        return identifier

    def store_roots(self) -> None:
        super().store_roots()
        self.db.execute(
            "INSERT INTO origins SELECT identifier,path,aliases.captured_at,source_sha256,"
            "disposition,reason_codes FROM origins JOIN aliases ON origins.source_path=aliases.original"
        )
        for child, parent, call_id in self.db.execute(
            "SELECT child,parent,spawn_call_id FROM continued_children ORDER BY child"
        ):
            path = []
            root = parent
            while edge := self.db.execute(
                "SELECT parent,call_id FROM edges WHERE child=?", (root,)
            ).fetchone():
                root, call = edge
                path.append(call)
            path.reverse()
            entry = self.db.execute(
                "SELECT r.identifier,o.payload,o.raw_bytes FROM output_roots r JOIN outputs o USING(identifier) WHERE r.idx=?",
                (root,),
            ).fetchone()
            if entry is None:
                raise ValueError("verified child segment has no published parent root")
            root_id, payload, nbytes = entry
            _Budget(self.limits.max_root_bytes, "parent trajectory").add(nbytes)
            node = TrajectoryNode.model_validate_json(
                self.decompressor.decompress(payload)
            )
            (child_id,) = self.db.execute(
                "SELECT identifier FROM output_roots WHERE idx=?", (child,)
            ).fetchone()
            parent_ref = ParentTrajectoryReference(
                trajectory_id=root_id, path=path, spawn_call_id=call_id
            )
            if not parent_spawn_exists(node, parent_ref):
                raise ValueError(
                    "verified child segment references a missing or ambiguous parent spawn"
                )
            self.db.execute(
                "INSERT INTO parent_references VALUES(?,?,?)",
                (child_id, root_id, parent_ref.model_dump_json()),
            )
        self.db.commit()

    def _built_trajectory(self, identifier, node, origins):
        row = self.db.execute(
            "SELECT history_length,response_id,previous_response_id,replay_protocol "
            "FROM output_roots WHERE identifier=?",
            (identifier,),
        ).fetchone()
        history_length, response_id, previous_response_id, replay_protocol = row
        found = self.db.execute(
            "SELECT reference FROM parent_references WHERE child_id=?", (identifier,)
        ).fetchone()
        protected = bool(
            found
            or self.db.execute(
                "SELECT 1 FROM parent_references WHERE root_id=?", (identifier,)
            ).fetchone()
        )
        return BuiltTrajectory(
            node,
            origins,
            ParentTrajectoryReference.model_validate_json(found[0]) if found else None,
            protect_from_prefix=protected,
            history_length=history_length,
            response_id=response_id,
            previous_response_id=previous_response_id,
            replay_protocol=replay_protocol,
        )

    def ingest(self, snapshots) -> None:
        self.db.execute(
            "CREATE TABLE incoming(path TEXT PRIMARY KEY, sort_time TEXT, captured_at TEXT, "
            "turn_id TEXT, request_id TEXT, source_sha256 TEXT, payload BLOB, archive_key BLOB)"
        )
        for snapshot in snapshots:
            payload, size = self.encode(snapshot)
            _Budget(self.limits.max_snapshot_bytes, "snapshot").add(size)
            facts = snapshot.replay_evidence
            archive_key = None
            if facts and facts.archive_body_sha256 and _eligible(snapshot):
                # The raw bodies, recorded IDs and normalized context must all agree.
                span = snapshot.model_dump_json(
                    exclude={"source_path", "source_sha256"}
                )
                archive_key = sha256(span.encode()).digest()
            self.db.execute(
                "INSERT OR REPLACE INTO incoming VALUES(?,?,?,?,?,?,?,?)",
                (
                    snapshot.source_path,
                    record_order_key(snapshot.captured_at, "", "")[1],
                    snapshot.captured_at,
                    snapshot.turn_id,
                    snapshot.request_id,
                    snapshot.source_sha256,
                    payload,
                    archive_key,
                ),
            )
        self.db.execute(
            "INSERT INTO aliases SELECT path,original,captured_at,source_sha256 FROM incoming "
            "JOIN (SELECT archive_key,MIN(path) AS original FROM incoming "
            "WHERE archive_key IS NOT NULL GROUP BY archive_key HAVING COUNT(*) > 1) "
            "USING(archive_key) WHERE path!=original"
        )
        self.db.commit()

        def sorted_snapshots():
            for (payload,) in self.db.execute(
                "SELECT payload FROM incoming WHERE path NOT IN (SELECT path FROM aliases) "
                "ORDER BY sort_time,captured_at,turn_id,request_id,path,source_sha256"
            ):
                yield Snapshot.model_validate_json(
                    self.decompressor.decompress(payload)
                )

        super().ingest(
            assign_segments(
                sorted_snapshots,
                _Budget(self.limits.max_routing_bytes, "compaction and Agent evidence"),
            )
        )
        self.db.execute("INSERT INTO replay_order SELECT path,sort_time FROM incoming")
        self.db.execute("DROP TABLE incoming")


def build_verified_scope(
    snapshots, *, day: str, in_memory: bool, limits: BoundedBuildLimits | None = None
):
    with (
        tempfile.TemporaryDirectory(prefix="trajfoundry-verified-scope-") as scratch,
        closing(
            VerifiedReplayScope(
                Path(scratch) / "scope.sqlite",
                limits or BoundedBuildLimits(),
                day=day,
                in_memory=in_memory,
            )
        ) as scope,
    ):
        scope.ingest(snapshots)
        scope.index()
        scope.flatten()
        scope.plan()
        scope.store_roots()
        yield from scope.outputs()
