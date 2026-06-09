"""
Unit tests for parser.py - event parsing and Claude SSE event building.
"""
import json
import pytest

from parser import (
    parse_event_data,
    parse_sse_line,
    build_claude_sse_event,
    build_claude_message_start_event,
    build_claude_content_block_start_event,
    build_claude_content_block_delta_event,
    build_claude_content_block_stop_event,
    build_claude_ping_event,
    build_claude_message_stop_event,
    build_claude_tool_use_start_event,
    build_claude_tool_use_input_delta_event,
    parse_amazonq_event,
)
from models import (
    MessageStart,
    ContentBlockStart,
    ContentBlockDelta,
    ContentBlockStop,
    MessageStop,
    CodeWhispererToolUse,
    AssistantResponseEnd,
)


class TestParseEventData:
    """Tests for parse_event_data."""

    def test_invalid_json(self):
        assert parse_event_data("not json") is None

    def test_non_dict_json(self):
        assert parse_event_data('"just a string"') is None
        assert parse_event_data("[1,2,3]") is None

    def test_message_start_event(self):
        data = json.dumps({
            "type": "message_start",
            "message": {
                "id": "conv-123",
                "role": "assistant"
            }
        })
        result = parse_event_data(data)
        assert isinstance(result, MessageStart)
        assert result.message.conversationId == "conv-123"
        assert result.message.role == "assistant"

    def test_message_start_with_conversationId(self):
        data = json.dumps({
            "type": "message_start",
            "message": {
                "conversationId": "conv-456",
                "role": "assistant"
            }
        })
        result = parse_event_data(data)
        assert isinstance(result, MessageStart)
        assert result.message.conversationId == "conv-456"

    def test_message_start_no_id(self):
        data = json.dumps({
            "type": "message_start",
            "message": {}
        })
        result = parse_event_data(data)
        # No conversationId => should not match
        assert result is None

    def test_content_block_start(self):
        data = json.dumps({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text"}
        })
        result = parse_event_data(data)
        assert isinstance(result, ContentBlockStart)
        assert result.index == 0
        assert result.content_block.type == "text"

    def test_content_block_delta(self):
        data = json.dumps({
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "Hello"}
        })
        result = parse_event_data(data)
        assert isinstance(result, ContentBlockDelta)
        assert result.index == 1
        assert result.delta.text == "Hello"
        assert result.delta.type == "text_delta"

    def test_content_block_delta_empty_text(self):
        data = json.dumps({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": ""}
        })
        result = parse_event_data(data)
        assert isinstance(result, ContentBlockDelta)
        assert result.delta.text == ""

    def test_content_block_delta_no_text(self):
        data = json.dumps({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta"}
        })
        result = parse_event_data(data)
        # text is None => should not match
        assert result is None

    def test_content_block_stop(self):
        data = json.dumps({
            "type": "content_block_stop",
            "index": 2
        })
        result = parse_event_data(data)
        assert isinstance(result, ContentBlockStop)
        assert result.index == 2

    def test_message_stop_with_usage(self):
        data = json.dumps({
            "type": "message_stop",
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 20}
        })
        result = parse_event_data(data)
        assert isinstance(result, MessageStop)
        assert result.stop_reason == "end_turn"
        assert result.usage.input_tokens == 10
        assert result.usage.output_tokens == 20

    def test_message_stop_without_usage(self):
        data = json.dumps({
            "type": "message_stop",
            "stop_reason": "max_tokens"
        })
        result = parse_event_data(data)
        assert isinstance(result, MessageStop)
        assert result.stop_reason == "max_tokens"
        assert result.usage is None

    def test_tool_use_event(self):
        data = json.dumps({
            "toolUseId": "tool-1",
            "name": "calculator",
            "input": {"expression": "2+2"}
        })
        result = parse_event_data(data)
        assert isinstance(result, CodeWhispererToolUse)
        assert result.toolUseId == "tool-1"
        assert result.name == "calculator"
        assert result.input == {"expression": "2+2"}

    def test_unknown_event_type(self):
        data = json.dumps({"type": "unknown_event", "foo": "bar"})
        result = parse_event_data(data)
        assert result is None

    def test_no_matching_pattern(self):
        data = json.dumps({"random": "data"})
        result = parse_event_data(data)
        assert result is None


class TestParseSseLine:
    """Tests for parse_sse_line."""

    def test_empty_line(self):
        assert parse_sse_line("") is None

    def test_comment_line(self):
        assert parse_sse_line(": this is a comment") is None

    def test_data_line(self):
        result = parse_sse_line('data: {"hello": "world"}')
        assert result == '{"hello": "world"}'

    def test_data_line_with_spaces(self):
        result = parse_sse_line("data:   some data  ")
        assert result == "some data"

    def test_non_data_line(self):
        assert parse_sse_line("event: message_start") is None

    def test_whitespace_only(self):
        assert parse_sse_line("   ") is None


class TestBuildClaudeEvents:
    """Tests for Claude SSE event building functions."""

    def test_build_claude_sse_event(self):
        result = build_claude_sse_event("ping", {"type": "ping"})
        assert result.startswith("event: ping\n")
        assert "data: " in result
        assert result.endswith("\n\n")
        # Verify the data is valid JSON
        data_line = result.split("\n")[1]
        payload = json.loads(data_line.replace("data: ", ""))
        assert payload == {"type": "ping"}

    def test_build_message_start_event(self):
        result = build_claude_message_start_event("conv-123", "claude-3.5-sonnet")
        assert "event: message_start" in result
        data_line = result.split("\n")[1]
        payload = json.loads(data_line.replace("data: ", ""))
        assert payload["type"] == "message_start"
        assert payload["message"]["id"] == "conv-123"
        assert payload["message"]["model"] == "claude-3.5-sonnet"
        assert payload["message"]["role"] == "assistant"

    def test_build_content_block_start_event(self):
        result = build_claude_content_block_start_event(0)
        assert "event: content_block_start" in result
        data_line = result.split("\n")[1]
        payload = json.loads(data_line.replace("data: ", ""))
        assert payload["index"] == 0
        assert payload["content_block"]["type"] == "text"

    def test_build_content_block_delta_event(self):
        result = build_claude_content_block_delta_event(1, "Hello world")
        assert "event: content_block_delta" in result
        data_line = result.split("\n")[1]
        payload = json.loads(data_line.replace("data: ", ""))
        assert payload["index"] == 1
        assert payload["delta"]["text"] == "Hello world"
        assert payload["delta"]["type"] == "text_delta"

    def test_build_content_block_stop_event(self):
        result = build_claude_content_block_stop_event(2)
        assert "event: content_block_stop" in result
        data_line = result.split("\n")[1]
        payload = json.loads(data_line.replace("data: ", ""))
        assert payload["index"] == 2

    def test_build_ping_event(self):
        result = build_claude_ping_event()
        assert "event: ping" in result
        data_line = result.split("\n")[1]
        payload = json.loads(data_line.replace("data: ", ""))
        assert payload["type"] == "ping"

    def test_build_message_stop_event(self):
        result = build_claude_message_stop_event(100, 50, "end_turn")
        # Should contain both message_delta and message_stop events
        assert "event: message_delta" in result
        assert "event: message_stop" in result
        # Parse both events
        parts = result.split("event: ")
        # parts[0] is empty, parts[1] is message_delta, parts[2] is message_stop
        delta_data = parts[1].split("\n")[1]
        delta_payload = json.loads(delta_data.replace("data: ", ""))
        assert delta_payload["delta"]["stop_reason"] == "end_turn"
        assert delta_payload["usage"]["input_tokens"] == 100
        assert delta_payload["usage"]["output_tokens"] == 50

    def test_build_message_stop_event_default_reason(self):
        result = build_claude_message_stop_event(0, 0)
        assert "end_turn" in result

    def test_build_tool_use_start_event(self):
        result = build_claude_tool_use_start_event(1, "tool-abc", "get_weather")
        assert "event: content_block_start" in result
        data_line = result.split("\n")[1]
        payload = json.loads(data_line.replace("data: ", ""))
        assert payload["index"] == 1
        assert payload["content_block"]["type"] == "tool_use"
        assert payload["content_block"]["id"] == "tool-abc"
        assert payload["content_block"]["name"] == "get_weather"

    def test_build_tool_use_input_delta_event(self):
        result = build_claude_tool_use_input_delta_event(1, '{"city":"NYC"}')
        assert "event: content_block_delta" in result
        data_line = result.split("\n")[1]
        payload = json.loads(data_line.replace("data: ", ""))
        assert payload["index"] == 1
        assert payload["delta"]["type"] == "input_json_delta"
        assert payload["delta"]["partial_json"] == '{"city":"NYC"}'


class TestParseAmazonqEvent:
    """Tests for parse_amazonq_event."""

    def test_empty_event(self):
        assert parse_amazonq_event({}) is None

    def test_no_event_type(self):
        assert parse_amazonq_event({"payload": {"content": "hi"}}) is None

    def test_no_payload(self):
        assert parse_amazonq_event({"event_type": "assistantResponseEvent"}) is None

    def test_initial_response_event(self):
        event_info = {
            "event_type": "initial-response",
            "payload": {"conversationId": "conv-789"}
        }
        result = parse_amazonq_event(event_info)
        assert isinstance(result, MessageStart)
        assert result.message.conversationId == "conv-789"
        assert result.message.role == "assistant"

    def test_initial_response_no_conversation_id(self):
        event_info = {
            "event_type": "initial-response",
            "payload": {"conversationId": ""}
        }
        result = parse_amazonq_event(event_info)
        assert isinstance(result, MessageStart)
        # Should generate a UUID when conversationId is empty
        assert len(result.message.conversationId) > 0
        assert result.message.conversationId != ""

    def test_assistant_response_text(self):
        event_info = {
            "event_type": "assistantResponseEvent",
            "payload": {"content": "Hello!"}
        }
        result = parse_amazonq_event(event_info)
        assert isinstance(result, ContentBlockDelta)
        assert result.delta.text == "Hello!"
        assert result.delta.type == "text_delta"
        assert result.index == 0

    def test_assistant_response_with_tool_uses(self):
        event_info = {
            "event_type": "assistantResponseEvent",
            "payload": {
                "content": "",
                "toolUses": [
                    {"toolUseId": "t1", "name": "calc", "input": {}}
                ]
            }
        }
        result = parse_amazonq_event(event_info)
        assert isinstance(result, AssistantResponseEnd)
        assert len(result.tool_uses) == 1

    def test_assistant_response_empty(self):
        event_info = {
            "event_type": "assistantResponseEvent",
            "payload": {"content": ""}
        }
        result = parse_amazonq_event(event_info)
        # Empty content and no toolUses
        assert result is None

    def test_unknown_event_type(self):
        event_info = {
            "event_type": "unknownEvent",
            "payload": {"data": "value"}
        }
        result = parse_amazonq_event(event_info)
        assert result is None
