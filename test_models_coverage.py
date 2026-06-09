"""
Unit tests for models.py - dataclass definitions and helper functions.
"""
import pytest

from models import (
    ClaudeTextContent,
    ClaudeImageContent,
    ClaudeMessage,
    ClaudeTool,
    ClaudeRequest,
    EnvState,
    ToolSpecification,
    Tool,
    UserInputMessageContext,
    UserInputMessage,
    CurrentMessage,
    ConversationState,
    CodeWhispererRequest,
    Message,
    ContentBlock,
    Delta,
    Usage,
    MessageStart,
    ContentBlockStart,
    ContentBlockDelta,
    ContentBlockStop,
    MessageStop,
    AssistantResponseEnd,
    CodeWhispererToolUse,
    claude_tool_to_codewhisperer_tool,
    extract_text_from_claude_content,
)


class TestClaudeDataclasses:
    """Tests for Claude API dataclasses."""

    def test_claude_text_content(self):
        c = ClaudeTextContent(text="hello")
        assert c.type == "text"
        assert c.text == "hello"

    def test_claude_image_content(self):
        src = {"type": "base64", "media_type": "image/png", "data": "abc"}
        c = ClaudeImageContent(source=src)
        assert c.type == "image"
        assert c.source["media_type"] == "image/png"

    def test_claude_message(self):
        msg = ClaudeMessage(role="user", content="Hi")
        assert msg.role == "user"
        assert msg.content == "Hi"

    def test_claude_tool(self):
        t = ClaudeTool(
            name="search",
            description="Search the web",
            input_schema={"type": "object", "properties": {"q": {"type": "string"}}}
        )
        assert t.name == "search"
        assert t.description == "Search the web"

    def test_claude_request_defaults(self):
        msg = ClaudeMessage(role="user", content="test")
        req = ClaudeRequest(model="claude-3.5-sonnet", messages=[msg])
        assert req.max_tokens == 4096
        assert req.stream is True
        assert req.temperature is None
        assert req.tools is None
        assert req.system is None


class TestCodeWhispererDataclasses:
    """Tests for CodeWhisperer / Amazon Q dataclasses."""

    def test_env_state(self):
        env = EnvState(operatingSystem="linux", currentWorkingDirectory="/home")
        assert env.operatingSystem == "linux"

    def test_tool_specification(self):
        spec = ToolSpecification(
            name="calc",
            description="Calculator",
            inputSchema={"json": {"type": "object"}}
        )
        assert spec.name == "calc"

    def test_conversation_state(self):
        env = EnvState(operatingSystem="linux", currentWorkingDirectory="/")
        ctx = UserInputMessageContext(envState=env, tools=[])
        user_msg = UserInputMessage(content="hello", userInputMessageContext=ctx)
        current = CurrentMessage(userInputMessage=user_msg)
        state = ConversationState(
            conversationId="c1",
            history=[],
            currentMessage=current
        )
        assert state.chatTriggerType == "MANUAL"
        assert state.conversationId == "c1"

    def test_codewhisperer_request(self):
        env = EnvState(operatingSystem="linux", currentWorkingDirectory="/")
        ctx = UserInputMessageContext(envState=env, tools=[])
        user_msg = UserInputMessage(content="test", userInputMessageContext=ctx)
        current = CurrentMessage(userInputMessage=user_msg)
        state = ConversationState(conversationId="c1", history=[], currentMessage=current)
        req = CodeWhispererRequest(conversationState=state)
        assert req.profileArn is None


class TestEventDataclasses:
    """Tests for event-related dataclasses."""

    def test_message_start(self):
        msg = Message(conversationId="conv-1", role="assistant")
        event = MessageStart(message=msg)
        assert event.type == "message_start"
        assert event.message.conversationId == "conv-1"

    def test_content_block_start(self):
        cb = ContentBlock(type="text")
        event = ContentBlockStart(index=0, content_block=cb)
        assert event.type == "content_block_start"

    def test_content_block_delta(self):
        d = Delta(type="text_delta", text="world")
        event = ContentBlockDelta(index=1, delta=d)
        assert event.type == "content_block_delta"
        assert event.delta.text == "world"

    def test_content_block_stop(self):
        event = ContentBlockStop(index=3)
        assert event.type == "content_block_stop"
        assert event.index == 3

    def test_message_stop(self):
        usage = Usage(input_tokens=5, output_tokens=10)
        event = MessageStop(stop_reason="end_turn", usage=usage)
        assert event.type == "message_stop"
        assert event.usage.output_tokens == 10

    def test_assistant_response_end(self):
        tools = [{"toolUseId": "t1", "name": "fn", "input": {}}]
        event = AssistantResponseEnd(tool_uses=tools, message_id="m1")
        assert event.type == "assistant_response_end"
        assert len(event.tool_uses) == 1

    def test_codewhisperer_tool_use(self):
        event = CodeWhispererToolUse(toolUseId="t2", name="shell", input={"cmd": "ls"})
        assert event.toolUseId == "t2"
        assert event.name == "shell"


class TestClaudeToolToCodeWhispererTool:
    """Tests for claude_tool_to_codewhisperer_tool."""

    def test_normal_tool_conversion(self):
        claude_tool = ClaudeTool(
            name="search",
            description="Search the internet",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}}
        )
        result = claude_tool_to_codewhisperer_tool(claude_tool)
        assert isinstance(result, Tool)
        assert result.toolSpecification.name == "search"
        assert result.toolSpecification.description == "Search the internet"
        assert result.toolSpecification.inputSchema == {
            "json": {"type": "object", "properties": {"query": {"type": "string"}}}
        }

    def test_long_description_truncation(self):
        long_desc = "A" * 11000
        claude_tool = ClaudeTool(
            name="big_tool",
            description=long_desc,
            input_schema={"type": "object"}
        )
        result = claude_tool_to_codewhisperer_tool(claude_tool)
        assert len(result.toolSpecification.description) < 11000
        assert "TOOL DOCUMENTATION" in result.toolSpecification.description

    def test_exact_limit_description(self):
        desc = "B" * 10240
        claude_tool = ClaudeTool(name="t", description=desc, input_schema={})
        result = claude_tool_to_codewhisperer_tool(claude_tool)
        # Exactly at limit (> 10240 is the condition), so NOT truncated
        assert result.toolSpecification.description == desc

    def test_just_over_limit_description(self):
        desc = "B" * 10241
        claude_tool = ClaudeTool(name="t", description=desc, input_schema={})
        result = claude_tool_to_codewhisperer_tool(claude_tool)
        # Just over limit should be truncated
        assert "TOOL DOCUMENTATION" in result.toolSpecification.description

    def test_below_limit_description(self):
        desc = "C" * 100
        claude_tool = ClaudeTool(name="t", description=desc, input_schema={})
        result = claude_tool_to_codewhisperer_tool(claude_tool)
        assert result.toolSpecification.description == desc


class TestExtractTextFromClaudeContent:
    """Tests for extract_text_from_claude_content."""

    def test_string_content(self):
        result = extract_text_from_claude_content("Hello world")
        assert result == "Hello world"

    def test_list_with_text_blocks(self):
        content = [
            ClaudeTextContent(text="Part 1"),
            ClaudeTextContent(text="Part 2"),
        ]
        result = extract_text_from_claude_content(content)
        assert "Part 1" in result
        assert "Part 2" in result

    def test_list_with_dict_text_blocks(self):
        content = [
            {"type": "text", "text": "Dict text 1"},
            {"type": "text", "text": "Dict text 2"},
        ]
        result = extract_text_from_claude_content(content)
        assert "Dict text 1" in result
        assert "Dict text 2" in result

    def test_list_with_base64_image(self):
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png"}}
        ]
        result = extract_text_from_claude_content(content)
        assert "[Image: image/png]" in result

    def test_list_with_url_image(self):
        content = [
            {"type": "image", "source": {"type": "url", "url": "https://example.com/img.jpg"}}
        ]
        result = extract_text_from_claude_content(content)
        assert "[Image: https://example.com/img.jpg]" in result

    def test_empty_list(self):
        result = extract_text_from_claude_content([])
        assert result == ""

    def test_non_string_non_list(self):
        result = extract_text_from_claude_content(123)
        assert result == ""

    def test_mixed_content(self):
        content = [
            {"type": "text", "text": "Check this:"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg"}},
            {"type": "text", "text": "End."},
        ]
        result = extract_text_from_claude_content(content)
        assert "Check this:" in result
        assert "[Image: image/jpeg]" in result
        assert "End." in result
