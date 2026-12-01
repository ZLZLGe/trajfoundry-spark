from __future__ import annotations

from trajfoundry.canonical import trajectory_id
from trajfoundry.models import (
    FunctionCall,
    Message,
    Metadata,
    ToolCall,
    ToolDefinition,
    TrajectoryNode,
)
from trajfoundry.output_contract import parse_trajectory_record, project_trajectory
from trajfoundry.quality import (
    enrich_trajectory,
    is_strict_sample,
    validate_derived_fields,
)


def _assistant(content="", reasoning="", **fields):
    return Message(
        role="assistant", content=content, reasoning_content=reasoning, **fields
    )


def _node(messages, tools=None, post_compaction=False):
    return TrajectoryNode(
        messages=messages,
        tools=tools or [],
        source="test.json",
        metadata=Metadata(source_file="test.json", session_id="session", user_id="user"),
        is_post_compaction=post_compaction,
    )


def test_spark_quality_removes_empty_interiors_and_keeps_opaque_or_visible_reasoning():
    prompt = Message(role="user", content="question")
    signed = _assistant(
        reasoning_details=[{"type": "redacted_thinking", "data": "value"}]
    )
    node = enrich_trajectory(
        _node(
            [
                prompt,
                _assistant(),
                signed,
                _assistant(reasoning="think"),
                _assistant("answer"),
            ]
        )
    )
    assert node.messages == [
        prompt,
        signed,
        _assistant(reasoning="think"),
        _assistant("answer"),
    ]
    assert node.total_rounds == 3
    assert node.normalization_audit.reason_codes == ["reasoning_only_assistant_turn"]
    assert [issue.path for issue in node.normalization_audit.issues] == [
        "/messages/1",
        "/messages/2",
    ]
    validate_derived_fields(parse_trajectory_record(project_trajectory(node)))


def test_spark_quality_flags_opening_and_final_without_changing_legacy_identity():
    messages = [
        _assistant("history"),
        Message(role="user", content="question"),
        _assistant(reasoning="tail"),
    ]
    old = enrich_trajectory(_node(messages, post_compaction=None))
    new = enrich_trajectory(_node(messages))
    assert trajectory_id(old) == trajectory_id(new)
    assert old.normalization_audit.tag == "pass"
    assert new.normalization_audit.reason_codes == [
        "missing_opening_context",
        "no_final_assistant_turn",
    ]
    assert new.completeness.no_final_assistant_turn
    for node in (old, new):
        validate_derived_fields(parse_trajectory_record(project_trajectory(node)))


def test_spark_quality_preserves_explicitly_open_tool_schema():
    call = ToolCall(
        id="call",
        type="function",
        function=FunctionCall(name="read", arguments={"extra": 1}),
    )
    tool = ToolDefinition(
        name="read",
        parameters={"type": "object", "properties": {}, "additionalProperties": True},
    )
    messages = [
        Message(role="user", content="question"),
        _assistant(tool_calls=[call]),
        Message(role="tool", name="read", tool_call_id="call", content="result"),
        _assistant("answer"),
    ]
    old = enrich_trajectory(_node(messages, [tool], post_compaction=None))
    new = enrich_trajectory(_node(messages, [tool]))
    assert old.tool_call_check.extra_arg_calls == 1
    assert new.tool_call_check.extra_arg_calls == 0
    assert is_strict_sample(new)
