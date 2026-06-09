"""
Unit tests for event_stream_parser.py - AWS Event Stream binary parsing.
"""
import struct
import json
import asyncio
from typing import AsyncIterator

import pytest

from event_stream_parser import (
    EventStreamParser,
    extract_event_info,
    parse_text_stream_line,
)


def build_event_stream_message(headers: dict, payload: dict) -> bytes:
    """
    Helper to build a valid AWS Event Stream message for testing.

    Format:
    - Prelude: total_length (4B) + headers_length (4B) + prelude_crc (4B)
    - Headers: encoded key-value pairs
    - Payload: JSON bytes
    - Message CRC: 4 bytes
    """
    # Encode headers
    headers_bytes = b""
    for name, value in headers.items():
        name_encoded = name.encode("utf-8")
        value_encoded = value.encode("utf-8")
        # name_length (1B) + name + value_type (1B, 7=string) + value_length (2B) + value
        headers_bytes += struct.pack("B", len(name_encoded))
        headers_bytes += name_encoded
        headers_bytes += struct.pack("B", 7)  # string type
        headers_bytes += struct.pack(">H", len(value_encoded))
        headers_bytes += value_encoded

    # Encode payload
    payload_bytes = json.dumps(payload).encode("utf-8")

    # Calculate lengths
    headers_length = len(headers_bytes)
    # total = prelude(12) + headers + payload + message_crc(4)
    total_length = 12 + headers_length + len(payload_bytes) + 4

    # Build message
    prelude = struct.pack(">I", total_length)
    prelude += struct.pack(">I", headers_length)
    prelude += struct.pack(">I", 0)  # prelude CRC (dummy)

    message = prelude + headers_bytes + payload_bytes
    message += struct.pack(">I", 0)  # message CRC (dummy)

    return message


class TestEventStreamParserHeaders:
    """Tests for EventStreamParser.parse_headers."""

    def test_empty_headers(self):
        result = EventStreamParser.parse_headers(b"")
        assert result == {}

    def test_single_string_header(self):
        name = b":event-type"
        value = b"assistantResponseEvent"
        data = struct.pack("B", len(name)) + name
        data += struct.pack("B", 7)  # string type
        data += struct.pack(">H", len(value)) + value
        result = EventStreamParser.parse_headers(data)
        assert result[":event-type"] == "assistantResponseEvent"

    def test_multiple_headers(self):
        headers_data = b""
        for name_str, value_str in [
            (":event-type", "testEvent"),
            (":content-type", "application/json"),
        ]:
            name = name_str.encode("utf-8")
            value = value_str.encode("utf-8")
            headers_data += struct.pack("B", len(name)) + name
            headers_data += struct.pack("B", 7)
            headers_data += struct.pack(">H", len(value)) + value

        result = EventStreamParser.parse_headers(headers_data)
        assert result[":event-type"] == "testEvent"
        assert result[":content-type"] == "application/json"

    def test_truncated_header_name(self):
        # name_length says 10 but only 3 bytes follow
        data = struct.pack("B", 10) + b"abc"
        result = EventStreamParser.parse_headers(data)
        assert result == {}

    def test_non_string_value_type(self):
        name = b"key"
        value = b"\x01\x02"
        data = struct.pack("B", len(name)) + name
        data += struct.pack("B", 5)  # non-string type
        data += struct.pack(">H", len(value)) + value
        result = EventStreamParser.parse_headers(data)
        # Should still store as bytes
        assert "key" in result
        assert result["key"] == value


class TestEventStreamParserMessage:
    """Tests for EventStreamParser.parse_message."""

    def test_too_short_data(self):
        result = EventStreamParser.parse_message(b"\x00" * 10)
        assert result is None

    def test_valid_message(self):
        headers = {":event-type": "assistantResponseEvent", ":content-type": "application/json"}
        payload = {"content": "Hello world"}
        message_bytes = build_event_stream_message(headers, payload)

        result = EventStreamParser.parse_message(message_bytes)
        assert result is not None
        assert result["headers"][":event-type"] == "assistantResponseEvent"
        assert result["payload"]["content"] == "Hello world"

    def test_incomplete_message(self):
        headers = {":event-type": "test"}
        payload = {"data": "value"}
        message_bytes = build_event_stream_message(headers, payload)
        # Truncate the message
        truncated = message_bytes[:10]
        result = EventStreamParser.parse_message(truncated)
        assert result is None

    def test_message_with_empty_payload(self):
        headers = {":event-type": "ping"}
        # Build a message with no payload content
        headers_bytes = b""
        for name, value in headers.items():
            name_encoded = name.encode("utf-8")
            value_encoded = value.encode("utf-8")
            headers_bytes += struct.pack("B", len(name_encoded))
            headers_bytes += name_encoded
            headers_bytes += struct.pack("B", 7)
            headers_bytes += struct.pack(">H", len(value_encoded))
            headers_bytes += value_encoded

        headers_length = len(headers_bytes)
        total_length = 12 + headers_length + 0 + 4  # no payload

        prelude = struct.pack(">I", total_length)
        prelude += struct.pack(">I", headers_length)
        prelude += struct.pack(">I", 0)

        message = prelude + headers_bytes + struct.pack(">I", 0)
        result = EventStreamParser.parse_message(message)
        assert result is not None
        assert result["payload"] is None


class TestEventStreamParserStream:
    """Tests for EventStreamParser.parse_stream (async)."""

    @pytest.mark.asyncio
    async def test_parse_stream_single_message(self):
        headers = {":event-type": "assistantResponseEvent"}
        payload = {"content": "chunk1"}
        message_bytes = build_event_stream_message(headers, payload)

        async def byte_stream():
            yield message_bytes

        events = []
        async for event in EventStreamParser.parse_stream(byte_stream()):
            events.append(event)

        assert len(events) == 1
        assert events[0]["headers"][":event-type"] == "assistantResponseEvent"
        assert events[0]["payload"]["content"] == "chunk1"

    @pytest.mark.asyncio
    async def test_parse_stream_multiple_messages(self):
        msg1 = build_event_stream_message(
            {":event-type": "initial-response"},
            {"conversationId": "c1"}
        )
        msg2 = build_event_stream_message(
            {":event-type": "assistantResponseEvent"},
            {"content": "Hello"}
        )
        combined = msg1 + msg2

        async def byte_stream():
            yield combined

        events = []
        async for event in EventStreamParser.parse_stream(byte_stream()):
            events.append(event)

        assert len(events) == 2

    @pytest.mark.asyncio
    async def test_parse_stream_chunked_delivery(self):
        headers = {":event-type": "assistantResponseEvent"}
        payload = {"content": "split delivery"}
        message_bytes = build_event_stream_message(headers, payload)

        # Split into small chunks
        chunk_size = 5

        async def byte_stream():
            for i in range(0, len(message_bytes), chunk_size):
                yield message_bytes[i:i + chunk_size]

        events = []
        async for event in EventStreamParser.parse_stream(byte_stream()):
            events.append(event)

        assert len(events) == 1
        assert events[0]["payload"]["content"] == "split delivery"


class TestExtractEventInfo:
    """Tests for extract_event_info."""

    def test_normal_event(self):
        message = {
            "headers": {
                ":event-type": "assistantResponseEvent",
                ":content-type": "application/json",
                ":message-type": "event"
            },
            "payload": {"content": "test"}
        }
        result = extract_event_info(message)
        assert result["event_type"] == "assistantResponseEvent"
        assert result["content_type"] == "application/json"
        assert result["message_type"] == "event"
        assert result["payload"] == {"content": "test"}

    def test_alternative_header_names(self):
        message = {
            "headers": {
                "event-type": "testEvent",
                "content-type": "text/plain",
                "message-type": "event"
            },
            "payload": {"data": "val"}
        }
        result = extract_event_info(message)
        assert result["event_type"] == "testEvent"
        assert result["content_type"] == "text/plain"

    def test_missing_headers(self):
        message = {"headers": {}, "payload": None}
        result = extract_event_info(message)
        assert result["event_type"] is None
        assert result["content_type"] is None
        assert result["payload"] is None


class TestParseTextStreamLine:
    """Tests for parse_text_stream_line."""

    def test_empty_line(self):
        assert parse_text_stream_line("") is None

    def test_whitespace_only(self):
        assert parse_text_stream_line("   ") is None

    def test_valid_json_line(self):
        result = parse_text_stream_line('{"content": "hello"}')
        assert result == {"content": "hello"}

    def test_invalid_json_line(self):
        result = parse_text_stream_line("{not valid json}")
        assert result is None

    def test_non_json_text(self):
        result = parse_text_stream_line("some random text")
        assert result is None

    def test_json_with_leading_whitespace(self):
        result = parse_text_stream_line('  {"key": "val"}  ')
        assert result == {"key": "val"}
